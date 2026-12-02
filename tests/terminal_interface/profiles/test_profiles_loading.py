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


def test_bare_launch_uses_default_json_when_no_yaml(tmp_path, monkeypatch):
    """A bare launch (profile(None)) loads default.json when it is the user's
    only default profile, instead of ignoring it and creating default.yaml."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.json").write_text('{"llm": {"temperature": 0.35}}')

    interpreter = OpenInterpreter()
    profiles.profile(interpreter, None)

    assert interpreter.llm.temperature == 0.35
    assert not (profile_dir / "default.yaml").exists()


def test_bare_launch_uses_default_python_when_no_yaml_or_json(tmp_path, monkeypatch):
    """A bare launch runs default.py when it is the user's only default profile."""
    profile_dir = _point_profiles_at(tmp_path, monkeypatch)
    (profile_dir / "default.py").write_text("interpreter.verbose = True\n")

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
