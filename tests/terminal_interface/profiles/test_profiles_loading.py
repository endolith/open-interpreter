"""Smoke tests for the profile-loading pipeline.

``classic/develop`` ports a large set of profile defaults and renames profile
files; these tests pin the end-to-end load path (file -> dict -> applied to a
real ``OpenInterpreter``) so the port trips loudly if a profile stops loading.

The module computes its storage paths from ``oi_dir`` at import time, so each
test redirects ``profiles.profile_dir`` / ``profiles.oi_dir`` to a temp
directory and writes the profile files itself.
"""

import json

import pytest
import requests
from unittest import mock

from interpreter.core.core import OpenInterpreter
from interpreter.terminal_interface.profiles import profiles


def _point_profiles_at(tmp_path, monkeypatch):
    """Redirect the profiles module's storage paths to a fresh temp dir."""
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(profiles, "oi_dir", str(tmp_path))
    monkeypatch.setattr(profiles, "profile_dir", str(profile_dir))
    return profile_dir


def test_profile_loads_yaml_and_applies_to_interpreter(tmp_path, monkeypatch):
    """profile() reads a local YAML file and applies it to a real interpreter."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "myprofile.yaml").write_text(
        "version: 0.2.5\nllm:\n  temperature: 0.7\n"
    )

    interpreter = OpenInterpreter()
    result = profiles.profile(interpreter, "myprofile.yaml")

    assert result is interpreter
    assert interpreter.llm.temperature == 0.7


def test_profile_python_script_runs_with_bootstrap_stripped(tmp_path, monkeypatch):
    """A .py profile executes with the `interpreter` bootstrap lines removed."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "script.py").write_text(
        "from interpreter import interpreter\n"
        "interpreter = OpenInterpreter()\n"
        "interpreter.verbose = True\n"
    )

    interpreter = OpenInterpreter()
    profiles.profile(interpreter, "script.py")

    assert interpreter.verbose is True


def test_profile_default_shorthand_loads_local_default(tmp_path, monkeypatch):
    """profile("default") resolves to the user's local default.yaml."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.yaml").write_text("version: 0.2.5\noffline: True\n")

    interpreter = OpenInterpreter()
    profiles.profile(interpreter, "default")

    assert interpreter.offline is True


def test_explicit_default_shorthand_ignores_default_json(tmp_path, monkeypatch):
    """`--profile default` keeps resolving to default.yaml when only default.json
    exists: automatic discovery applies to a bare launch, not to an explicitly
    named profile, whose behavior must stay unchanged."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.json").write_text(
        '{"version": "0.2.5", "llm": {"temperature": 0.9}}'
    )

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", return_value="n"):
        profiles.profile(interpreter, "default")

    assert (profile_dir / "default.yaml").exists()
    assert interpreter.llm.temperature != 0.9


def test_stamp_failure_leaves_default_json_intact(tmp_path, monkeypatch):
    """A failed version stamp must not truncate the user's default.json.

    The helper serializes to a sibling temp file and replaces the original only
    after the write succeeds, so a disk-full or serialization error leaves the
    previous file (and no temp litter) behind.
    """
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    path = profile_dir / "default.json"
    original = '{"version": "0.0.1", "llm": {"temperature": 0.35}}'
    path.write_text(original)

    def fail_to_serialize(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(profiles.json, "dump", fail_to_serialize)
    with pytest.raises(OSError):
        profiles._stamp_default_json_version(str(path))

    assert path.read_text() == original
    assert sorted(p.name for p in profile_dir.iterdir()) == ["default.json"]


def test_bare_launch_uses_default_json_when_no_yaml(tmp_path, monkeypatch):
    """A bare launch (profile(None)) loads default.json when it is the user's
    only default profile, instead of ignoring it and creating default.yaml."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.json").write_text('{"llm": {"temperature": 0.35}}')
    # The version probe looks at real platformdirs locations, so isolate it
    # from any legacy config directory on the test host.
    monkeypatch.setattr(profiles, "determine_user_version", lambda: None)

    interpreter = OpenInterpreter()
    profiles.profile(interpreter, None)

    assert interpreter.llm.temperature == 0.35
    assert not (profile_dir / "default.yaml").exists()


def test_bare_launch_uses_default_python_when_no_yaml_or_json(tmp_path, monkeypatch):
    """A bare launch runs default.py when it is the user's only default profile."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.py").write_text("interpreter.verbose = True\n")
    # The version probe looks at real platformdirs locations, so isolate it
    # from any legacy config directory on the test host.
    monkeypatch.setattr(profiles, "determine_user_version", lambda: None)

    interpreter = OpenInterpreter()
    profiles.profile(interpreter, None)

    assert interpreter.verbose is True
    assert not (profile_dir / "default.yaml").exists()


def test_bare_launch_prefers_default_yaml_over_other_defaults(tmp_path, monkeypatch):
    """When several default profiles exist, default.yaml still wins, matching
    the documented default and the historical behavior."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.yaml").write_text("version: 0.2.5\noffline: True\n")
    (profile_dir / "default.json").write_text(
        '{"offline": false, "llm": {"temperature": 0.9}}'
    )

    interpreter = OpenInterpreter()
    profiles.profile(interpreter, None)

    assert interpreter.offline is True


def test_bare_launch_creates_default_yaml_when_none_exists(tmp_path, monkeypatch):
    """With no default profile at all, a bare launch still creates default.yaml
    (the historical behavior) instead of raising."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)

    interpreter = OpenInterpreter()
    # apply_profile may ask to migrate the freshly copied packaged default
    # when the environment reports an old user version; declining is harmless.
    with mock.patch("builtins.input", return_value="n"):
        profiles.profile(interpreter, None)

    assert (profile_dir / "default.yaml").exists()


def test_unversioned_default_yaml_still_offers_migration(tmp_path, monkeypatch):
    """A legacy default.yaml without a version must still be offered migration.

    Stamping the version onto every default profile would make an old
    default.yaml look current, skipping the migration that rewrites legacy
    settings and copies saved conversations.
    """
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.yaml").write_text("offline: True\n")
    asked = []

    def decline(prompt):
        asked.append(prompt)
        return "n"

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", decline):
        profiles.profile(interpreter, None)

    assert asked, "legacy default.yaml was not offered migration"


def test_stale_default_json_version_is_updated_when_migration_accepted(
    tmp_path, monkeypatch
):
    """Accepting the migration prompt for default.json persists the current
    version, so the next bare launch does not ask again.

    The migration only rewrites default.yaml, which is why an outdated
    default.json used to prompt on every launch.
    """
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.json").write_text(
        '{"version": "0.0.1", "llm": {"temperature": 0.35}}'
    )
    monkeypatch.setattr(profiles, "determine_user_version", lambda: None)

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", return_value="y"), mock.patch.object(
        profiles, "migrate_user_app_directory"
    ) as migrate:
        profiles.profile(interpreter, None)

    migrate.assert_called_once()
    saved = json.loads((profile_dir / "default.json").read_text())
    assert saved["version"] == profiles.OI_VERSION
    assert saved["llm"]["temperature"] == 0.35


def test_migration_that_replaces_default_json_applies_reread_settings(
    tmp_path, monkeypatch
):
    """Accepting the migration applies the migrated file, not the pre-migration
    copy that was loaded before the legacy profile replaced default.json."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.json").write_text(
        '{"version": "0.0.1", "llm": {"temperature": 0.35}}'
    )
    monkeypatch.setattr(profiles, "determine_user_version", lambda: None)

    def replace_with_legacy_copy():
        (profile_dir / "default.json").write_text('{"llm": {"temperature": 0.8}}')

    monkeypatch.setattr(profiles, "migrate_user_app_directory", replace_with_legacy_copy)

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", return_value="y"):
        profiles.profile(interpreter, None)

    assert interpreter.llm.temperature == 0.8
    saved = json.loads((profile_dir / "default.json").read_text())
    assert saved["version"] == profiles.OI_VERSION
    assert saved["llm"]["temperature"] == 0.8


@pytest.mark.parametrize("answer", ["y", "n"])
def test_remote_unversioned_json_never_writes_a_local_file(
    tmp_path, monkeypatch, answer
):
    """A remote default.json is not a local file, so recording the version must
    not try to open the URL path for either migration answer."""
    _point_profiles_at(tmp_path, monkeypatch)
    monkeypatch.setattr(profiles, "determine_user_version", lambda: None)
    response = mock.Mock(text='{"llm": {"temperature": 0.35}}')

    with mock.patch.object(
        profiles.requests, "get", return_value=response
    ), mock.patch.object(profiles, "migrate_user_app_directory"), mock.patch(
        "builtins.input", return_value=answer
    ):
        interpreter = OpenInterpreter()
        result = profiles.profile(interpreter, "https://example.com/default.json")

    assert result is interpreter


def test_unversioned_default_json_with_legacy_state_still_offers_migration(
    tmp_path, monkeypatch
):
    """An unversioned default.json must not be stamped current while a legacy
    config directory is pending: the migration prompt is what copies the old
    conversations into the new directory.
    """
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.json").write_text('{"llm": {"temperature": 0.35}}')
    monkeypatch.setattr(profiles, "determine_user_version", lambda: "0.2.0")
    asked = []

    def decline(prompt):
        asked.append(prompt)
        return "n"

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", decline):
        profiles.profile(interpreter, None)

    assert asked, "legacy state pending but default.json was stamped current"
    saved = json.loads((profile_dir / "default.json").read_text())
    assert saved["version"] == profiles.OI_VERSION


def test_unversioned_default_json_with_legacy_state_migrates_on_accept(
    tmp_path, monkeypatch
):
    """Accepting the migration for an unversioned default.json runs the
    directory migration and records the version so the prompt is not repeated.
    """
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.json").write_text('{"llm": {"temperature": 0.35}}')
    monkeypatch.setattr(profiles, "determine_user_version", lambda: "0.2.0")

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", return_value="y"), mock.patch.object(
        profiles, "migrate_user_app_directory"
    ) as migrate:
        profiles.profile(interpreter, None)

    migrate.assert_called_once()
    saved = json.loads((profile_dir / "default.json").read_text())
    assert saved["version"] == profiles.OI_VERSION


@pytest.mark.parametrize("answer", ["y", "n"])
def test_python_default_migration_answer_is_remembered(
    tmp_path, monkeypatch, answer
):
    """Answering the migration offer for default.py records it in a sidecar.

    A Python profile has no version trailer, so without the sidecar a bare
    default.py launch would offer migration on every launch. get_profile also
    stamps Python profiles as current, so without the gate it would never
    offer at all. Both answers must persist.
    """
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.py").write_text("interpreter.verbose = True\n")
    monkeypatch.setattr(profiles, "determine_user_version", lambda: "0.2.0")
    asked = []

    def answer_prompt(prompt):
        asked.append(prompt)
        return answer

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", answer_prompt), mock.patch.object(
        profiles, "migrate_user_app_directory"
    ):
        profiles.profile(interpreter, None)

    assert asked, "default.py with legacy state was not offered migration"
    assert interpreter.verbose is True
    assert (profile_dir / profiles._DEFAULT_PY_MIGRATION_ACK).exists()

    # A second launch must not ask again now that the answer is recorded.
    second = OpenInterpreter()
    with mock.patch(
        "builtins.input", side_effect=AssertionError("asked to migrate again")
    ):
        profiles.profile(second, None)

    assert second.verbose is True


def test_declining_migration_does_not_rewrite_explicitly_named_json_profile(
    tmp_path, monkeypatch
):
    """Declining the offer leaves an explicitly named JSON profile untouched.

    The stamp used to test endswith("default.json"), which also matched
    mydefault.json and rewrote a file that is not the user default.
    """
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    custom = profile_dir / "mydefault.json"
    original = '{"version": "0.0.1", "llm": {"temperature": 0.35}}'
    custom.write_text(original)

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", return_value="n"):
        profiles.profile(interpreter, "mydefault.json")

    assert custom.read_text() == original


def test_explicitly_selected_default_json_outside_profile_dir_is_not_stamped(
    tmp_path, monkeypatch
):
    """A file named default.json outside profile_dir is not the user default.

    Stamping it would rewrite a deliberately selected file on a declined
    migration, not just the user's default profile.
    """
    _point_profiles_at(tmp_path, monkeypatch)
    external_dir = tmp_path / "elsewhere"
    external_dir.mkdir()
    external = external_dir / "default.json"
    original = '{"version": "0.0.1", "llm": {"temperature": 0.35}}'
    external.write_text(original)

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", return_value="n"):
        profiles.profile(interpreter, str(external))

    assert external.read_text() == original


def test_migration_replacement_start_script_runs_from_effective_profile(
    tmp_path, monkeypatch
):
    """The effective profile's start_script runs, not the pre-migration copy.

    start_script executed before the migration ran, so a legacy replacement
    file's setup never took effect and the old copy's script ran instead.
    """
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.json").write_text(
        '{"version": "0.0.1", "start_script": "interpreter.verbose = True"}'
    )
    monkeypatch.setattr(profiles, "determine_user_version", lambda: None)

    def replace_with_legacy_copy():
        (profile_dir / "default.json").write_text(
            '{"start_script": "interpreter.offline = True"}'
        )

    monkeypatch.setattr(profiles, "migrate_user_app_directory", replace_with_legacy_copy)

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", return_value="y"):
        profiles.profile(interpreter, None)

    assert interpreter.offline is True
    assert interpreter.verbose is False


def test_profile_reserved_default_name_renames_custom_file(tmp_path, monkeypatch):
    """A user file at a reserved default profile name is renamed to
    {name}_custom.yaml so the packaged default is loaded instead."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "fast.yaml").write_text("version: 0.2.5\noffline: True\n")

    interpreter = OpenInterpreter()
    profiles.profile(interpreter, "fast.yaml")

    assert not (profile_dir / "fast.yaml").exists()
    assert (profile_dir / "fast_custom.yaml").exists()
    # The packaged fast.yaml default is loaded, not the renamed custom file.
    assert interpreter.llm.model == "gpt-4o-mini"


def test_shipped_profile_applies_without_a_migration_prompt(tmp_path, monkeypatch):
    """Selecting a packaged profile applies it without asking to migrate.

    snowpark.yml ships without a version trailer, which made apply_profile
    mistake the packaged file for a stale user file: every launch prompted to
    migrate, and the natural "n" answer skipped the profile entirely while the
    user believed it was active.
    """
    _point_profiles_at(tmp_path, monkeypatch)

    interpreter = OpenInterpreter()
    with mock.patch("builtins.input", side_effect=AssertionError("asked to migrate")):
        profiles.profile(interpreter, "snowpark")

    assert "Snowflake" in interpreter.custom_instructions


def test_get_profile_loads_json(tmp_path, monkeypatch):
    """get_profile() parses .json profiles into a dict."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "thing.json").write_text('{"llm": {"temperature": 0.2}}')

    loaded = profiles.get_profile("thing.json", str(profile_dir / "thing.json"))

    assert loaded == {"llm": {"temperature": 0.2}}


def test_write_key_to_profile_inserts_before_version_line(tmp_path, monkeypatch):
    """write_key_to_profile() adds a key just above the version trailer so the
    file stays a valid profile."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    default_path = profile_dir / "default.yaml"
    default_path.write_text("offline: False\n\nversion: 0.2.5  # Profile version\n")
    monkeypatch.setattr(profiles, "user_default_profile_path", str(default_path))

    profiles.write_key_to_profile("auto_run", True)

    content = default_path.read_text()
    assert "auto_run: True" in content
    assert content.index("auto_run") < content.index("version: 0.2.5")
    assert content.endswith("version: 0.2.5  # Profile version\n")


def test_profile_missing_file_raises(tmp_path, monkeypatch):
    """profile() propagates the remote fetch error when a non-default profile is
    missing locally (the local file doesn't exist, so get_profile fetches it)."""
    _point_profiles_at(tmp_path, monkeypatch)

    response = mock.Mock()
    response.raise_for_status.side_effect = requests.exceptions.HTTPError(
        "404 Client Error: Not Found for url: nonexistent.yaml"
    )
    monkeypatch.setattr(
        profiles.requests, "get", mock.Mock(return_value=response)
    )

    interpreter = OpenInterpreter()
    with pytest.raises(requests.exceptions.HTTPError, match="Not Found"):
        profiles.profile(interpreter, "nonexistent.yaml")
