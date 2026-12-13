"""Extended unit tests for the profiles module.

``classic/develop`` rewrites profiles.py (+133 lines) and renames profile
defaults, so these tests pin the pure-logic paths that the loading smoke
tests do not reach: migration, reset, version detection, URL shortcut
resolution, and the AST bootstrap stripper. All paths are exercised without
real kernels, LLMs, or network access (requests is mocked).
"""

import ast
import builtins
import contextlib
import os
import shutil
from unittest import mock

import pytest
import requests
import yaml

from interpreter.core.core import OpenInterpreter
from interpreter.terminal_interface.profiles import profiles


@pytest.fixture
def profile_env(tmp_path, monkeypatch):
    """Redirect the profiles module's storage paths to a temp dir and return
    the paths plus the defaults dir."""
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir(exist_ok=True)
    defaults_dir = tmp_path / "defaults"
    defaults_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(profiles, "oi_dir", str(tmp_path))
    monkeypatch.setattr(profiles, "profile_dir", str(profile_dir))
    monkeypatch.setattr(profiles, "oi_default_profiles_path", str(defaults_dir))
    # Keep the default legacy locations absent so a developer's real
    # ~/.config/Open Interpreter* directory cannot be migrated into the temp
    # directory. Tests that need legacy paths override this later.
    monkeypatch.setattr(
        profiles.platformdirs,
        "user_config_dir",
        lambda name, *args, **kwargs: str(tmp_path / "platform_config" / name),
    )
    return {"profile_dir": str(profile_dir), "defaults_dir": str(defaults_dir)}


def _set_defaults(defaults_dir, files, monkeypatch):
    """Write default profile files into the defaults dir and point the module at them."""
    for name, content in files.items():
        with open(os.path.join(defaults_dir, name), "w") as f:
            f.write(content)
    monkeypatch.setattr(
        profiles, "default_profiles_paths",
        [os.path.join(defaults_dir, name) for name in files],
    )
    monkeypatch.setattr(profiles, "default_profiles_names", list(files))


def _make_legacy_020_directory(tmp_path, monkeypatch, conversations=False):
    """Create a fake 0.2.0 config dir and point platformdirs at it.

    ``migrate_user_app_directory()`` finds the legacy location through
    ``platformdirs.user_config_dir``. The pre-0.2.0 directory is kept absent,
    otherwise ``determine_user_version()`` would report that older version
    instead of 0.2.0.
    """
    legacy_dir = tmp_path / "Open Interpreter Terminal"
    legacy_dir.mkdir()
    (legacy_dir / "config.yaml").write_text("model: gpt-4\n")
    if conversations:
        (legacy_dir / "conversations").mkdir()
        (legacy_dir / "conversations" / "conv.json").write_text("{}")

    def fake_user_config_dir(name, *args, **kwargs):
        if name == "Open Interpreter Terminal":
            return str(legacy_dir)
        return str(tmp_path / "Open Interpreter")

    monkeypatch.setattr(profiles.platformdirs, "user_config_dir", fake_user_config_dir)
    return legacy_dir


@contextlib.contextmanager
def _ascii_default_encoding(monkeypatch):
    """Make ``open()`` default to ASCII, as on a non-UTF-8 system.

    Python's UTF-8 mode makes even a C locale decode UTF-8, so patching
    ``locale`` cannot reproduce the failure. Wrapping ``builtins.open``
    models a platform whose locale encoding is ASCII while leaving calls that
    pass ``encoding=`` explicitly untouched.
    """
    real_open = builtins.open

    def ascii_open(file, mode="r", *args, **kwargs):
        # open(file, mode, buffering, encoding, ...): a positional encoding is
        # args[1], so only inject when the caller supplied neither form.
        if "b" not in mode and "encoding" not in kwargs and len(args) < 2:
            kwargs["encoding"] = "ascii"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", ascii_open)
    yield


# ---------------------------------------------------------------------------
# get_profile: URL shortcuts and remote fetch
# ---------------------------------------------------------------------------


def test_get_profile_i_com_shortcut_probes_extensions(profile_env):
    """i.com/ URLs are rewritten to openinterpreter.com and the extension is
    probed (.json, then .py) until a non-404 response is found."""
    tried = []

    def fake_get(url, **kwargs):
        tried.append(url)
        if url.endswith(".json"):
            response = mock.Mock()
            response.raise_for_status.side_effect = requests.exceptions.HTTPError(
                "404"
            )
            return response
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.text = "interpreter.verbose = True"
        return response

    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.requests.get",
        side_effect=fake_get,
    ):
        result = profiles.get_profile(
            "i.com/foo", os.path.join(profile_env["profile_dir"], "i.com/foo")
        )

    assert tried[0] == "https://openinterpreter.com/profiles/foo.json"
    assert tried[1] == "https://openinterpreter.com/profiles/foo.py"
    assert result == {"start_script": "interpreter.verbose = True", "version": "0.2.5"}


def test_get_profile_fetches_python_url(profile_env):
    """A remote .py URL profile is fetched and returned as a start_script."""
    response = mock.Mock()
    response.raise_for_status.return_value = None
    response.text = "interpreter.offline = True"
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.requests.get",
        return_value=response,
    ):
        result = profiles.get_profile(
            "https://example.com/p.py", os.path.join(profile_env["profile_dir"], "p.py")
        )
    assert result == {"start_script": "interpreter.offline = True", "version": "0.2.5"}


def test_get_profile_fetches_yaml_url(profile_env):
    """A remote .yaml URL profile is parsed with yaml.safe_load."""
    response = mock.Mock()
    response.raise_for_status.return_value = None
    response.text = "offline: True"
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.requests.get",
        return_value=response,
    ):
        result = profiles.get_profile(
            "https://example.com/p.yaml",
            os.path.join(profile_env["profile_dir"], "p.yaml"),
        )
    assert result == {"offline": True}


def test_get_profile_unknown_extension_raises(profile_env):
    """A remote profile with an unsupported extension raises a descriptive error."""
    response = mock.Mock()
    response.raise_for_status.return_value = None
    response.text = "stuff"
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.requests.get",
        return_value=response,
    ):
        with pytest.raises(Exception, match="not found"):
            profiles.get_profile(
                "https://example.com/p.xyz",
                os.path.join(profile_env["profile_dir"], "p.xyz"),
            )


def test_get_profile_fetches_json_url(profile_env):
    """A remote .json URL profile is parsed with json.loads."""
    response = mock.Mock()
    response.raise_for_status.return_value = None
    response.text = '{"offline": true}'
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.requests.get",
        return_value=response,
    ):
        result = profiles.get_profile(
            "https://example.com/p.json",
            os.path.join(profile_env["profile_dir"], "p.json"),
        )
    assert result == {"offline": True}


def test_profile_default_resets_and_retries_when_missing(profile_env, monkeypatch):
    """profile('default') resets the default profile and retries when the local
    file is missing (get_profile fails once)."""
    _set_defaults(
        profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch
    )
    calls = {"n": 0}

    def flaky(name, path):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception("boom")
        return {"version": "0.2.5", "offline": True}

    interpreter = mock.Mock()
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.get_profile",
        side_effect=flaky,
    ):
        profiles.profile(interpreter, "default")
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# RemoveInterpreter AST stripper
# ---------------------------------------------------------------------------


def test_remove_interpreter_strips_import_from():
    """RemoveInterpreter removes `from interpreter import interpreter`."""
    tree = profiles.RemoveInterpreter().visit(
        ast.parse("from interpreter import interpreter\nimport os")
    )
    assert [type(n) for n in tree.body] == [ast.Import]


def test_remove_interpreter_strips_bootstrap_assign():
    """RemoveInterpreter removes `interpreter = OpenInterpreter()` but keeps
    other assignments."""
    tree = profiles.RemoveInterpreter().visit(
        ast.parse("interpreter = OpenInterpreter()\nx = 1")
    )
    assert ast.unparse(tree) == "x = 1"


def test_remove_interpreter_keeps_unrelated_import_from():
    """RemoveInterpreter keeps `from interpreter import something_else` and
    imports from other modules."""
    tree = profiles.RemoveInterpreter().visit(
        ast.parse("from interpreter import something_else\nfrom os import path")
    )
    assert len(tree.body) == 2


# ---------------------------------------------------------------------------
# apply_profile: migration prompt, version rewrite, system message FYI
# ---------------------------------------------------------------------------


def test_apply_profile_skips_migration_on_no(profile_env):
    """apply_profile() with a version mismatch and a 'n' answer skips loading
    and appends the version trailer."""
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(path, "w") as f:
        f.write("version: 0.2.0\n")
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="n"):
        result = profiles.apply_profile(
            interpreter, {"version": "0.2.0", "llm": {"model": "x"}}, path
        )
    assert result is interpreter
    assert "version: 0.2.5" in open(path).read()


def test_apply_profile_migrates_and_rewrites_gpt4(profile_env):
    """apply_profile() with 'y' migrates the app directory and rewrites a
    gpt-4 default.yaml to gpt-4.1."""
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(path, "w") as f:
        f.write("version: 0.2.0\nllm:\n  model: gpt-4\n")
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ) as migrate:
        result = profiles.apply_profile(
            interpreter, {"version": "0.2.0", "llm": {"model": "gpt-4"}}, path
        )
    assert migrate.called
    assert result.llm.model == "gpt-4.1"
    assert "gpt-4.1" in open(path).read()


def test_apply_profile_skips_default_yaml_rewrite_for_other_file(profile_env):
    """apply_profile() migrates but does not rewrite the file for non-default
    profile paths."""
    path = os.path.join(profile_env["profile_dir"], "other.yaml")
    with open(path, "w") as f:
        f.write("version: 0.2.0\n")
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        profiles.apply_profile(
            interpreter, {"version": "0.2.0", "llm": {"model": "gpt-4"}}, path
        )
    # The non-default file keeps its old version text.
    assert "version: 0.2.0" in open(path).read()


def test_apply_profile_rewrites_gpt4_turbo_preview(profile_env):
    """apply_profile() rewrites gpt-4-turbo-preview to gpt-4.1 in default.yaml."""
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(path, "w") as f:
        f.write("version: 0.2.0\nllm:\n  model: gpt-4-turbo-preview\n")
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        result = profiles.apply_profile(
            interpreter,
            {"version": "0.2.0", "llm": {"model": "gpt-4-turbo-preview"}},
            path,
        )
    assert result.llm.model == "gpt-4.1"
    assert "gpt-4.1" in open(path).read()


@pytest.mark.parametrize("old_model", ["gpt-4", "gpt-4-turbo-preview"])
def test_apply_profile_model_rewrite_ignores_custom_instructions(
    profile_env, old_model
):
    """Migrating a default profile must rewrite only ``llm.model``.

    A whole-file ``str.replace`` also rewrote the same fragment inside
    ``custom_instructions`` ("Use gpt-4o only" became "Use gpt-4.1o only")
    and persisted that to disk. The non-ASCII text before ``llm`` also
    verifies the rewrite splices by YAML character offsets rather than a byte
    index.
    """
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    instructions = f"Use {old_model}o only, never {old_model} — naïve ☃"
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            "version: 0.2.0\n"
            f"custom_instructions: {instructions}\n"
            "llm:\n"
            f"  model: {old_model}\n"
        )
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        result = profiles.apply_profile(
            interpreter,
            {"version": "0.2.0", "llm": {"model": old_model}},
            path,
        )

    assert result.llm.model == "gpt-4.1"
    text = open(path, encoding="utf-8").read()
    assert f"custom_instructions: {instructions}\n" in text
    assert "  model: gpt-4.1\n" in text
    assert f"  model: {old_model}\n" not in text


def test_apply_profile_model_rewrite_preserves_yaml_aliases(profile_env):
    """Rewriting an aliased ``llm.model`` must not corrupt the alias target.

    ``yaml.compose`` resolves ``model: *shared`` to the anchored node in
    ``custom_instructions``, so the model value's marks point at the anchor
    definition. Splicing there rewrote ``custom_instructions`` and left
    ``*shared`` undefined, so the migrated profile could not be loaded again.
    The rewrite must replace the alias token at its use site instead.
    """
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            "version: 0.2.0\n"
            'custom_instructions: &shared "gpt-4"\n'
            "llm:\n"
            "  model: *shared\n"
        )
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        result = profiles.apply_profile(
            interpreter,
            {"version": "0.2.0", "llm": {"model": "gpt-4"}},
            path,
        )

    assert result.llm.model == "gpt-4.1"
    text = open(path, encoding="utf-8").read()
    assert 'custom_instructions: &shared "gpt-4"\n' in text
    assert "  model: gpt-4.1\n" in text
    loaded = yaml.safe_load(text)
    assert loaded["llm"]["model"] == "gpt-4.1"
    assert loaded["custom_instructions"] == "gpt-4"


def test_apply_profile_model_rewrite_keeps_a_model_anchor(profile_env):
    """An anchor on ``llm.model`` must keep its name and update its scalar.

    ``yaml.compose`` reports the anchor token inside the model node's span, so
    splicing at the value's start would drop ``&shared`` and leave aliases that
    reference it undefined. The rewrite keeps the anchor token and replaces
    only the scalar it defines, so both the model and its aliases see the new
    value.
    """
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            "version: 0.2.0\n"
            "llm:\n"
            '  model: &shared "gpt-4"\n'
            "  api_base: *shared\n"
        )
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        result = profiles.apply_profile(
            interpreter,
            {"version": "0.2.0", "llm": {"model": "gpt-4", "api_base": "gpt-4"}},
            path,
        )

    assert result.llm.model == "gpt-4.1"
    text = open(path, encoding="utf-8").read()
    assert "  model: &shared gpt-4.1\n" in text
    assert "  api_base: *shared\n" in text
    loaded = yaml.safe_load(text)
    assert loaded["llm"]["model"] == "gpt-4.1"
    assert loaded["llm"]["api_base"] == "gpt-4.1"


@pytest.mark.parametrize(
    "text",
    [
        "- gpt-4\n- gpt-4.1\n",
        "llm: gpt-4\n",
        "llm:\n  model: gpt-3.5\n",
    ],
    ids=["root-not-a-mapping", "llm-not-a-mapping", "model-does-not-match"],
)
def test_replace_llm_model_leaves_unrelated_yaml_alone(text):
    """The rewrite is a no-op unless a matching ``llm.model`` scalar exists.

    A profile can be a list, put ``llm`` behind a scalar, or name a different
    model than the one being migrated from; each guard must return the text
    untouched rather than raising or rewriting something else.
    """
    assert profiles._replace_llm_model(text, "gpt-4", "gpt-4.1") == text


def test_apply_profile_warns_on_system_message(profile_env):
    """apply_profile() displays an FYI when the profile overrides system_message."""
    path = os.path.join(profile_env["profile_dir"], "p.yaml")
    interpreter = mock.Mock()
    with mock.patch("interpreter.terminal_interface.profiles.profiles.time.sleep"):
        profiles.apply_profile(
            interpreter, {"version": "0.2.5", "system_message": "custom"}, path
        )
    assert interpreter.display_message.call_count >= 2


def test_apply_profile_filters_computer_languages(profile_env):
    """apply_profile() filters computer.languages to the requested names and
    drops the languages key without error (regression test for #225)."""
    path = os.path.join(profile_env["profile_dir"], "p.yaml")
    interpreter = mock.Mock()
    interpreter.computer.languages = [
        mock.Mock(name="python"),
        mock.Mock(name="javascript"),
    ]
    interpreter.computer.languages[0].name = "python"
    interpreter.computer.languages[1].name = "javascript"
    with mock.patch("interpreter.terminal_interface.profiles.profiles.time.sleep"):
        profiles.apply_profile(
            interpreter,
            {"version": "0.2.5", "computer": {"languages": ["javascript"]}},
            path,
        )
    assert [l.name for l in interpreter.computer.languages] == ["javascript"]


def test_apply_profile_raises_when_llm_not_dict(profile_env):
    """apply_profile() rejects a malformed llm section with a clear error.

    The model rewrite reads profile['llm']['model'], so a non-mapping used to
    fail deep inside the migration with a confusing exception; it must still
    raise rather than silently skip the rewrite, but with an explicit message.
    """
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(path, "w") as f:
        f.write("version: 0.2.0\n")
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        with pytest.raises(TypeError, match="'llm' must be a mapping"):
            profiles.apply_profile(
                interpreter, {"version": "0.2.0", "llm": "not-a-dict"}, path
            )


@pytest.mark.parametrize(
    ("yaml_text", "python_value"),
    [("null", None), ("false", False), ("[]", [])],
)
def test_apply_profile_rejects_false_valued_llm_before_writing(
    profile_env, yaml_text, python_value
):
    """llm: null/false/[] must raise before the migrated file is rewritten.

    ``profile.get("llm") or {}`` used to hide these values from the mapping
    check while ``profile["llm"]`` kept them, so apply_profile_to_object then
    replaced ``interpreter.llm`` with None/False/[]. The file must stay
    untouched when the profile is rejected.
    """
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    original = f"version: 0.2.0\nllm: {yaml_text}\n"
    with open(path, "w") as f:
        f.write(original)
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        with pytest.raises(TypeError, match="'llm' must be a mapping"):
            profiles.apply_profile(
                interpreter, {"version": "0.2.0", "llm": python_value}, path
            )

    assert open(path).read() == original


def test_apply_profile_rejects_invalid_llm_before_legacy_migration_writes(profile_env):
    """A non-mapping llm is rejected before migrate_profile rewrites the file.

    A versionless default.yaml can combine ``llm: false`` with a flat legacy
    key such as ``local:``. The migration branch used to call migrate_profile
    first, which rewrites the file in place, and only validate llm afterwards,
    so a profile that was rejected had already been modified on disk.
    """
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    original = "llm: false\nlocal: false\n"
    with open(path, "w") as f:
        f.write(original)
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        with pytest.raises(TypeError, match="'llm' must be a mapping"):
            profiles.apply_profile(
                interpreter, {"llm": False, "local": False}, path
            )

    assert open(path).read() == original


def test_apply_profile_rejects_invalid_llm_for_current_version_profiles(profile_env):
    """A profile needing no migration still must not replace interpreter.llm
    with a non-mapping value."""
    path = os.path.join(profile_env["profile_dir"], "p.yaml")
    with pytest.raises(TypeError, match="'llm' must be a mapping"):
        profiles.apply_profile(
            mock.Mock(), {"version": profiles.OI_VERSION, "llm": None}, path
        )


def test_apply_profile_converts_flat_legacy_settings_before_versioning(profile_env):
    """A versionless default.yaml in the pre-0.2.0 flat layout is converted
    before it is marked current, so its model reaches interpreter.llm.model.

    Stamping the version first would leave ``model`` at the top level, where
    apply_profile_to_object sets an unused ``interpreter.model``; later launches
    then skip migration because the file already declares the current version.
    """
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(path, "w") as f:
        f.write("model: my-local-model\n")
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        result = profiles.apply_profile(
            interpreter, {"model": "my-local-model"}, path
        )

    saved = yaml.safe_load(open(path))
    assert result is interpreter
    assert saved["llm"]["model"] == "my-local-model"
    assert "model" not in saved
    assert saved["version"] == profiles.OI_VERSION
    assert interpreter.llm.model == "my-local-model"


# ---------------------------------------------------------------------------
# apply_profile_to_object
# ---------------------------------------------------------------------------


def test_apply_profile_to_object_sets_nested_and_flat():
    """apply_profile_to_object() recurses into nested dicts and sets flat keys."""
    interpreter = mock.Mock()
    interpreter.llm = mock.Mock()
    profiles.apply_profile_to_object(
        interpreter, {"llm": {"temperature": 0.7}, "auto_run": False}
    )
    assert interpreter.llm.temperature == 0.7
    assert interpreter.auto_run is False


def test_apply_profile_to_object_skips_wtf_key():
    """apply_profile_to_object() skips the special 'wtf' key."""
    interpreter = mock.Mock(spec=[])
    profiles.apply_profile_to_object(interpreter, {"wtf": {"x": 1}})
    assert not hasattr(interpreter, "wtf")


# ---------------------------------------------------------------------------
# open_storage_dir
# ---------------------------------------------------------------------------


def test_open_storage_dir_uses_xdg_open_on_linux():
    """open_storage_dir() uses xdg-open on Linux."""
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.platform.system",
        return_value="Linux",
    ), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.subprocess.call"
    ) as subprocess_call:
        profiles.open_storage_dir("profiles")
    assert subprocess_call.call_args[0][0][0] == "xdg-open"


def test_open_storage_dir_falls_back_to_open():
    """open_storage_dir() falls back to `open` when xdg-open is missing."""
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.platform.system",
        return_value="Linux",
    ), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.subprocess.call",
        side_effect=[FileNotFoundError, None],
    ) as subprocess_call:
        profiles.open_storage_dir("profiles")
    assert subprocess_call.call_args_list[1][0][0][0] == "open"


def test_open_storage_dir_uses_startfile_on_windows():
    """open_storage_dir() uses os.startfile on Windows."""
    fake_os = mock.MagicMock()
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.platform.system",
        return_value="Windows",
    ), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.os", fake_os
    ):
        profiles.open_storage_dir("profiles")
    assert fake_os.startfile.called


# ---------------------------------------------------------------------------
# reset_profile
# ---------------------------------------------------------------------------


def test_reset_profile_creates_default_file(profile_env, monkeypatch):
    """reset_profile() copies the packaged default into an empty profiles dir."""
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    profiles.reset_profile("default.yaml")
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    assert os.path.exists(target)
    assert "offline: True" in open(target).read()


def test_reset_profile_rejects_unknown_name(profile_env, monkeypatch):
    """reset_profile() raises for a name that is not a packaged default."""
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    with pytest.raises(ValueError, match="not a default profile"):
        profiles.reset_profile("nope.yaml")


def test_reset_profile_skips_non_default_yaml(profile_env, monkeypatch):
    """reset_profile() only resets default.yaml, ignoring other defaults."""
    _set_defaults(
        profile_env["defaults_dir"],
        {"default.yaml": "offline: True\n", "fast.yaml": "model: gpt\n"},
        monkeypatch,
    )
    profiles.reset_profile("fast.yaml")
    # Only default.yaml is copied; fast.yaml is a python-package profile.
    assert not os.path.exists(
        os.path.join(profile_env["profile_dir"], "fast.yaml")
    )


def test_reset_profile_without_a_name_resets_default_yaml(profile_env, monkeypatch):
    """reset_profile() with no name resets the default profiles.

    `interpreter --reset_profile` passes no name, which arrives here as None.
    That used to skip every packaged file, so the form the help text documents
    ("run --reset_profile without an argument to reset all default profiles")
    silently reset nothing. default.yaml is the only default that lives in the
    user's profiles directory; the rest are read from the package.
    """
    _set_defaults(
        profile_env["defaults_dir"],
        {"default.yaml": "offline: True\n", "fast.yaml": "model: gpt\n"},
        monkeypatch,
    )
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("auto_run: True\n")
    with mock.patch("builtins.input", return_value="y") as prompt, mock.patch(
        "interpreter.terminal_interface.profiles.profiles.send2trash.send2trash",
        mock.Mock(),
    ):
        profiles.reset_profile()
    assert prompt.called
    content = open(target).read()
    assert content.startswith("offline: True")
    assert yaml.safe_load(content)["version"] == profiles.OI_VERSION
    assert not os.path.exists(os.path.join(profile_env["profile_dir"], "fast.yaml"))


def test_reset_profile_interactive_no(profile_env, monkeypatch):
    """reset_profile() does not overwrite when the user answers 'n'."""
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("auto_run: True\n")
    with mock.patch("builtins.input", return_value="n"):
        profiles.reset_profile("default.yaml")
    assert open(target).read().strip() == "auto_run: True"


def test_reset_profile_interactive_yes_trashes_and_copies(profile_env, monkeypatch):
    """reset_profile() moves the old file to trash and copies the default on 'y'."""
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("auto_run: True\n")
    trashed = []
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.send2trash.send2trash",
        side_effect=lambda p: trashed.append(p),
    ):
        profiles.reset_profile("default.yaml")
    assert trashed and os.path.basename(trashed[0]) == "default.yaml"
    content = open(target).read()
    assert content.startswith("offline: True")
    assert yaml.safe_load(content)["version"] == profiles.OI_VERSION


def test_reset_profile_versions_the_copy_so_the_next_launch_does_not_prompt(profile_env, monkeypatch):
    """A reset default.yaml must load silently next launch instead of prompting.

    The shipped default.yaml has no version key, so copying it verbatim left
    the reset file unversioned and answering the migration prompt crashed
    (KeyError: 'version'). Regression test for #294.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("auto_run: True\n")
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.send2trash.send2trash"
    ):
        profiles.reset_profile("default.yaml")

    loaded = yaml.safe_load(open(target))
    assert loaded["version"] == profiles.OI_VERSION
    with mock.patch("builtins.input") as prompt:
        profiles.apply_profile(mock.Mock(), loaded, target)
    assert not prompt.called, "the migrated profile must not prompt again"


def test_reset_profile_does_not_duplicate_an_existing_version_line(profile_env, monkeypatch):
    """A packaged default that already declares a version keeps exactly one.

    reset_profile() appends the trailer unconditionally in the normal case; if
    a future default.yaml ships its own version line, appending again would
    create a duplicate YAML key.
    """
    _set_defaults(
        profile_env["defaults_dir"],
        {
            "default.yaml": f"offline: True\nversion: {profiles.OI_VERSION}\n"
        },
        monkeypatch,
    )
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.send2trash.send2trash"
    ):
        profiles.reset_profile("default.yaml")

    lines = [line for line in open(target) if line.startswith("version:")]
    assert len(lines) == 1
    assert yaml.safe_load(open(target))["version"] == profiles.OI_VERSION


def test_reset_profile_migrates_legacy_directory_before_stamping(profile_env, monkeypatch):
    """A reset must migrate pre-0.2.0/0.2.0 data before the copy is versioned.

    Stamping the copied default with the current version makes apply_profile
    skip its migration prompt, and that prompt holds the only call to
    migrate_user_app_directory(). Migrating first keeps legacy profiles and
    conversations visible after a reset (#294).
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    migrate = mock.Mock()

    def migrate_before_the_copy():
        # The migration must see a versionless (or absent) default, otherwise
        # determine_user_version() reports the new version and skips it.
        assert not os.path.exists(target) or "version:" not in open(target).read()
        migrate()

    monkeypatch.setattr(profiles, "determine_user_version", lambda: "0.2.0")
    monkeypatch.setattr(profiles, "migrate_user_app_directory", migrate_before_the_copy)
    profiles.reset_profile("default.yaml")

    migrate.assert_called_once_with()
    assert yaml.safe_load(open(target))["version"] == profiles.OI_VERSION


def test_reset_profile_skips_legacy_migration_without_a_legacy_directory(profile_env, monkeypatch):
    """A fresh install must not run the legacy migration, so no prompt appears.

    When neither the pre-0.2.0 nor the 0.2.0 directory exists,
    determine_user_version() returns None; the reset then only stamps the
    copied default and the next launch loads it silently.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    migrate = mock.Mock()
    monkeypatch.setattr(profiles, "determine_user_version", lambda: None)
    monkeypatch.setattr(profiles, "migrate_user_app_directory", migrate)
    profiles.reset_profile("default.yaml")

    assert not migrate.called
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    assert yaml.safe_load(open(target))["version"] == profiles.OI_VERSION


def test_reset_profile_migrates_a_legacy_config_into_a_new_profile_dir(
    profile_env, monkeypatch, tmp_path
):
    """A reset must keep the migrated legacy settings, not overwrite them.

    ``migrate_app_directory`` writes the legacy ``config.yaml`` to
    ``profiles/default.yaml``, so it needs the profile directory to exist.
    Copying the packaged default afterwards would discard the settings the
    migration just converted; automatic creation keeps the migrated file and
    still lands the legacy conversations next to it.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    _make_legacy_020_directory(tmp_path, monkeypatch, conversations=True)
    shutil.rmtree(profile_env["profile_dir"])

    profiles.reset_profile("default.yaml")

    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    loaded = yaml.safe_load(open(target))
    assert loaded["version"] == profiles.OI_VERSION
    assert loaded["llm"]["model"] == "gpt-4"
    assert "offline" not in loaded
    assert os.path.exists(os.path.join(str(tmp_path), "conversations", "conv.json"))


def test_reset_profile_trashes_the_original_before_migrating(profile_env, monkeypatch, tmp_path):
    """An accepted reset must put the user's original default in the trash.

    The legacy migration rewrites ``profiles/default.yaml`` from the old
    ``config.yaml``. Trashing after migrating would leave the recoverable copy
    holding the converted legacy settings instead of the file the user had.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    _make_legacy_020_directory(tmp_path, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("auto_run: True\n")
    trashed = []

    def fake_send2trash(path):
        trashed.append(open(path).read())
        os.remove(path)

    monkeypatch.setattr(profiles.send2trash, "send2trash", fake_send2trash)
    with mock.patch("builtins.input", return_value="y"):
        profiles.reset_profile("default.yaml")

    assert trashed == ["auto_run: True\n"]
    loaded = yaml.safe_load(open(target))
    assert loaded["version"] == profiles.OI_VERSION
    assert loaded["offline"] is True


@pytest.mark.parametrize(
    "legacy_config, expected_error",
    [
        ("model: [unclosed\n", yaml.YAMLError),
        ("42\n", AttributeError),
    ],
)
def test_reset_profile_restores_the_original_when_the_legacy_migration_fails(
    profile_env, monkeypatch, tmp_path, legacy_config, expected_error
):
    """A failed legacy migration must not leave the user without a default profile.

    An accepted reset trashes default.yaml before migrating the legacy
    config.yaml into it. A malformed or non-mapping legacy file makes the
    migration raise (yaml.safe_load() or profile.items()), and without a
    restore the reset ends with no profiles/default.yaml at all. The original
    bytes must come back so the next launch still has a profile and can retry
    the migration, and no version marker may be written so the retry happens.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    legacy_dir = _make_legacy_020_directory(tmp_path, monkeypatch)
    (legacy_dir / "config.yaml").write_text(legacy_config)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    original = "auto_run: True\n"
    with open(target, "w") as f:
        f.write(original)
    trashed = []

    def fake_send2trash(path):
        trashed.append(open(path).read())
        os.remove(path)

    monkeypatch.setattr(profiles.send2trash, "send2trash", fake_send2trash)
    with mock.patch("builtins.input", return_value="y"):
        with pytest.raises(expected_error):
            profiles.reset_profile("default.yaml")

    assert trashed == [original]
    assert open(target).read() == original
    # The unversioned restore keeps the legacy directory looking unmigrated,
    # so determine_user_version() and the next reset still attempt it.
    assert profiles.determine_user_version() == "0.2.0"
    assert not any(
        line.strip().startswith("version:") for line in open(target)
    )


def test_reset_profile_retries_the_legacy_migration_after_a_failure(
    profile_env, monkeypatch, tmp_path
):
    """After a failed migration the user can fix the legacy file and retry.

    Restoring the unversioned original is what makes the retry possible:
    determine_user_version() falls back to the legacy directory again, so a
    second accepted reset runs the migration instead of copying the packaged
    default over an unmigrated install.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    legacy_dir = _make_legacy_020_directory(tmp_path, monkeypatch)
    (legacy_dir / "config.yaml").write_text("model: [unclosed\n")
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("auto_run: True\n")
    moved = []

    def fake_send2trash(path):
        moved.append(path)
        os.remove(path)

    monkeypatch.setattr(profiles.send2trash, "send2trash", fake_send2trash)
    with mock.patch("builtins.input", return_value="y"):
        with pytest.raises(yaml.YAMLError):
            profiles.reset_profile("default.yaml")

        (legacy_dir / "config.yaml").write_text("model: gpt-4\n")
        profiles.reset_profile("default.yaml")

    assert len(moved) == 2
    loaded = yaml.safe_load(open(target))
    assert loaded["version"] == profiles.OI_VERSION
    assert loaded["offline"] is True
    assert profiles.determine_user_version() == profiles.OI_VERSION


def test_reset_profile_leaves_an_unreadable_default_untouched_when_migration_is_pending(
    profile_env, monkeypatch, tmp_path, capsys
):
    """A reset must not trash a default it cannot snapshot while migration is pending.

    The legacy migration writes a versioned profiles/default.yaml from the
    legacy profiles/default.yaml before it can fail on a malformed
    config.yaml. If the user's original had already been trashed without a
    snapshot, that versioned file would survive, the original could not be
    restored, and its version marker would make the next launch skip the
    retry. The reset therefore refuses to touch a file it cannot read.
    """
    if os.name != "posix" or getattr(os, "geteuid", lambda: 1)() == 0:
        pytest.skip("requires POSIX non-root read permissions")
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    legacy_dir = _make_legacy_020_directory(tmp_path, monkeypatch)
    (legacy_dir / "profiles").mkdir()
    (legacy_dir / "profiles" / "default.yaml").write_text("model: gpt-4\n")
    (legacy_dir / "config.yaml").write_text("model: [unclosed\n")
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    original = "auto_run: True\n"
    with open(target, "w") as f:
        f.write(original)
    os.chmod(target, 0o000)
    trashed = []

    def fake_send2trash(path):
        trashed.append(os.path.basename(path))
        os.remove(path)

    monkeypatch.setattr(profiles.send2trash, "send2trash", fake_send2trash)
    with mock.patch("builtins.input", return_value="y"):
        profiles.reset_profile("default.yaml")

    assert trashed == []
    assert "could not be read" in capsys.readouterr().out
    assert profiles.determine_user_version() == "0.2.0"
    os.chmod(target, 0o644)
    assert open(target).read() == original


def test_reset_profile_discards_a_default_created_by_a_failed_migration(
    profile_env, monkeypatch, tmp_path
):
    """A failed migration must not publish a default that suppresses the retry.

    When profiles/default.yaml is absent, migrate_app_directory() converts the
    legacy profiles/default.yaml first and stamps it with the current version
    before it can raise on a malformed config.yaml. That partial file would
    make the next launch see a current profile and skip the migration, leaving
    the legacy conversations behind. The reset must remove the file it created
    and retry after the user repairs the legacy config.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    legacy_dir = _make_legacy_020_directory(tmp_path, monkeypatch, conversations=True)
    (legacy_dir / "profiles").mkdir()
    (legacy_dir / "profiles" / "default.yaml").write_text("model: gpt-4\n")
    (legacy_dir / "config.yaml").write_text("model: [unclosed\n")
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    assert not os.path.exists(target)

    with pytest.raises(yaml.YAMLError):
        profiles.reset_profile("default.yaml")

    assert not os.path.exists(target)
    assert profiles.determine_user_version() == "0.2.0"

    (legacy_dir / "config.yaml").write_text("model: gpt-4\n")
    profiles.reset_profile("default.yaml")

    loaded = yaml.safe_load(open(target))
    assert loaded["version"] == profiles.OI_VERSION
    assert loaded["llm"]["model"] == "gpt-4"
    assert os.path.exists(os.path.join(str(tmp_path), "conversations", "conv.json"))


def test_reset_profile_does_not_migrate_when_the_reset_is_declined(
    profile_env, monkeypatch, tmp_path
):
    """Answering 'n' to the reset prompt must leave the existing default intact.

    ``migrate_app_directory`` overwrites ``profiles/default.yaml`` with the
    legacy ``config.yaml``, so a migration run before the prompt would destroy
    the file the user just chose to keep.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    _make_legacy_020_directory(tmp_path, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("offline: True\n")

    with mock.patch("builtins.input", return_value="n"):
        profiles.reset_profile("default.yaml")

    assert open(target).read() == "offline: True\n"


def test_apply_profile_migrates_an_unversioned_default_without_crashing(profile_env):
    """A versionless default.yaml must gain the trailer instead of raising
    KeyError: 'version' when the user accepts the migration (#294)."""
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(path, "w") as f:
        f.write("offline: True\n")
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        result = profiles.apply_profile(interpreter, {"offline": True}, path)

    assert result is interpreter
    assert yaml.safe_load(open(path))["version"] == profiles.OI_VERSION


def test_apply_profile_uses_the_migrated_default_after_directory_migration(
    profile_env, monkeypatch, tmp_path
):
    """A directory migration that replaces default.yaml must update the profile
    used for this launch (#294).

    ``migrate_user_app_directory`` converts the legacy ``config.yaml`` into
    ``profiles/default.yaml``. Keeping the profile read before the prompt
    would append a second ``version`` key and apply the pre-migration settings,
    leaving the migrated model unused.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    _make_legacy_020_directory(tmp_path, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("offline: True\n")
    interpreter = mock.Mock()

    with mock.patch("builtins.input", return_value="y"):
        result = profiles.apply_profile(interpreter, {"offline": True}, target)

    assert result is interpreter
    assert interpreter.llm.model == "gpt-4.1"
    text = open(target).read()
    version_lines = [line for line in text.splitlines() if line.strip().startswith("version:")]
    assert len(version_lines) == 1
    loaded = yaml.safe_load(text)
    assert "offline" not in loaded
    assert loaded["llm"]["model"] == "gpt-4.1"


def test_reset_profile_skips_migration_for_a_current_default(
    profile_env, monkeypatch, tmp_path
):
    """An accepted reset must not migrate when default.yaml is already current.

    Trashing the file first removes the version marker that
    ``determine_user_version`` reads, so a retained legacy directory would
    report as unmigrated and the migration would overwrite same-named profiles
    and conversations in the user's current directory.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    legacy_dir = _make_legacy_020_directory(tmp_path, monkeypatch, conversations=True)
    (legacy_dir / "profiles").mkdir()
    (legacy_dir / "profiles" / "mine.yaml").write_text("llm:\n  model: gpt-3.5\n")
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write(f"offline: False\nversion: {profiles.OI_VERSION}\n")
    with open(os.path.join(profile_env["profile_dir"], "mine.yaml"), "w") as f:
        f.write("llm:\n  model: gpt-4\n")
    conversations = os.path.join(str(tmp_path), "conversations")
    os.makedirs(conversations, exist_ok=True)
    with open(os.path.join(conversations, "conv.json"), "w") as f:
        f.write('{"mine": true}')

    monkeypatch.setattr(profiles.send2trash, "send2trash", os.remove)
    with mock.patch("builtins.input", return_value="y"):
        profiles.reset_profile("default.yaml")

    assert yaml.safe_load(open(os.path.join(profile_env["profile_dir"], "mine.yaml")))["llm"]["model"] == "gpt-4"
    assert open(os.path.join(conversations, "conv.json")).read() == '{"mine": true}'
    loaded = yaml.safe_load(open(target))
    assert loaded["offline"] is True
    assert loaded["version"] == profiles.OI_VERSION


def test_reset_profile_keeps_current_conversations_on_ascii_locale(
    profile_env, monkeypatch, tmp_path
):
    """A non-UTF-8 locale must not make reset_profile migrate over current data.

    ``determine_user_version`` read default.yaml with the locale encoding. A
    UnicodeDecodeError was swallowed, the current profile looked versionless,
    and the pending legacy migration then copied the old conversations
    directory over the user's current one (``dirs_exist_ok=True`` overwrites
    same-named files). The reset must treat the profile as current and leave
    the current conversations alone.
    """
    _set_defaults(
        profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch
    )
    legacy_dir = _make_legacy_020_directory(tmp_path, monkeypatch, conversations=True)
    (legacy_dir / "conversations" / "conv.json").write_text('{"legacy": true}')
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w", encoding="utf-8") as f:
        f.write("custom_instructions: Grüße — naïve ☃\nversion: 0.2.5\n")
    conversations = os.path.join(str(tmp_path), "conversations")
    os.makedirs(conversations, exist_ok=True)
    with open(os.path.join(conversations, "conv.json"), "w", encoding="utf-8") as f:
        f.write('{"current": true}')

    monkeypatch.setattr(profiles.send2trash, "send2trash", os.remove)
    with _ascii_default_encoding(monkeypatch):
        with mock.patch("builtins.input", return_value="y"):
            profiles.reset_profile("default.yaml")

    assert (
        open(os.path.join(conversations, "conv.json"), encoding="utf-8").read()
        == '{"current": true}'
    )
    loaded = yaml.safe_load(open(target, encoding="utf-8"))
    assert loaded["version"] == profiles.OI_VERSION


def test_determine_user_version_uses_utf8_on_ascii_locale(
    profile_env, monkeypatch
):
    """Version detection must decode default.yaml as UTF-8 regardless of locale.

    The unencoded ``open()`` raised UnicodeDecodeError on a non-UTF-8 system.
    The error was swallowed and the profile reported as versionless, which is
    what let reset_profile run the legacy migration over a current install.
    """
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w", encoding="utf-8") as f:
        f.write("custom_instructions: Grüße — naïve ☃\nversion: 0.2.5\n")

    with _ascii_default_encoding(monkeypatch):
        assert profiles.determine_user_version() == "0.2.5"


def test_append_profile_version_flag_uses_utf8_on_ascii_locale(
    profile_env, monkeypatch
):
    """The version trailer must not depend on the locale encoding.

    Reading the copied profile with the locale encoding raised
    UnicodeDecodeError on non-ASCII content before the trailer was appended.
    """
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write("custom_instructions: Grüße — naïve ☃\n")

    with _ascii_default_encoding(monkeypatch):
        profiles._append_profile_version_flag(path)

    text = open(path, encoding="utf-8").read()
    assert text.startswith("custom_instructions: Grüße — naïve ☃\n")
    assert f"version: {profiles.OI_VERSION}" in text


def test_determine_user_version_treats_an_empty_default_as_versionless(
    profile_env, monkeypatch, tmp_path
):
    """An empty default.yaml must not raise TypeError in determine_user_version.

    ``yaml.safe_load`` returns None for an empty file, and ``"version" in None``
    raises. The reset path reads this before trashing the file.
    """
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    open(target, "w").close()
    assert profiles.determine_user_version() is None

    _make_legacy_020_directory(tmp_path, monkeypatch)
    assert profiles.determine_user_version() == "0.2.0"


def test_reset_profile_tolerates_a_malformed_default(profile_env, monkeypatch):
    """An accepted reset must not abort when default.yaml is unparsable.

    ``determine_user_version`` parses the file ``reset_profile`` is about to
    trash; a ``yaml.YAMLError`` escaping from there aborts the reset after the
    file is lost but before the packaged default is written. A malformed
    profile carries no version marker, so the reset must proceed.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("version: [unclosed\n")
    trashed = []

    def fake_send2trash(path):
        trashed.append(open(path).read())
        os.remove(path)

    monkeypatch.setattr(profiles.send2trash, "send2trash", fake_send2trash)
    with mock.patch("builtins.input", return_value="y"):
        profiles.reset_profile("default.yaml")

    assert trashed == ["version: [unclosed\n"]
    loaded = yaml.safe_load(open(target))
    assert loaded["offline"] is True
    assert loaded["version"] == profiles.OI_VERSION


def test_reset_profile_tolerates_a_non_mapping_default(profile_env, monkeypatch, tmp_path):
    """A scalar default.yaml must reset instead of raising TypeError.

    ``yaml.safe_load`` returns 42 for a file containing ``42``, and
    ``"version" in 42`` raises TypeError before the reset can trash the file.
    A non-mapping profile has no version marker, so an unmigrated directory
    must still be migrated before the packaged default is written.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("42\n")
    _make_legacy_020_directory(tmp_path, monkeypatch, conversations=True)
    assert profiles.determine_user_version() == "0.2.0"
    trashed = []

    def fake_send2trash(path):
        trashed.append(open(path).read())
        os.remove(path)

    monkeypatch.setattr(profiles.send2trash, "send2trash", fake_send2trash)
    with mock.patch("builtins.input", return_value="y"):
        profiles.reset_profile("default.yaml")

    assert trashed == ["42\n"]
    assert os.path.exists(os.path.join(str(tmp_path), "conversations", "conv.json"))
    loaded = yaml.safe_load(open(target))
    assert loaded["offline"] is True
    assert loaded["version"] == profiles.OI_VERSION


def test_reset_profile_tolerates_an_undecodable_default(profile_env, monkeypatch):
    """An accepted reset must not abort on a default.yaml that cannot be decoded.

    ``reset_profile`` reads the current file before prompting to compare it
    with the shipped historical profiles; a UnicodeDecodeError there stopped
    the reset before the prompt. Undecodable bytes cannot match a historical
    profile, so they count as an unknown user profile and the reset proceeds.
    """
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "wb") as f:
        f.write(b"auto_run: \xff\xfe\n")
    trashed = []

    def fake_send2trash(path):
        trashed.append(os.path.basename(path))
        os.remove(path)

    monkeypatch.setattr(profiles.send2trash, "send2trash", fake_send2trash)
    with mock.patch("builtins.input", return_value="y") as prompt:
        profiles.reset_profile("default.yaml")

    assert prompt.called
    assert trashed == ["default.yaml"]
    loaded = yaml.safe_load(open(target))
    assert loaded["offline"] is True
    assert loaded["version"] == profiles.OI_VERSION


def test_reset_profile_tolerates_an_unreadable_default(profile_env, monkeypatch):
    """An accepted reset must not abort when reading default.yaml is denied.

    The pre-prompt read raised PermissionError, aborting before the prompt and
    leaving the profile untouched. An unreadable file cannot match a historical
    profile, so the reset must prompt and replace it. POSIX permissions are
    required: Windows ignores the mode bits for reads, and root can still open a
    mode-000 file.
    """
    if os.name != "posix" or getattr(os, "geteuid", lambda: 1)() == 0:
        pytest.skip("requires POSIX non-root read permissions")
    _set_defaults(profile_env["defaults_dir"], {"default.yaml": "offline: True\n"}, monkeypatch)
    target = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(target, "w") as f:
        f.write("auto_run: True\n")
    os.chmod(target, 0o000)
    trashed = []

    def fake_send2trash(path):
        trashed.append(os.path.basename(path))
        os.remove(path)

    monkeypatch.setattr(profiles.send2trash, "send2trash", fake_send2trash)
    with mock.patch("builtins.input", return_value="y") as prompt:
        profiles.reset_profile("default.yaml")

    assert prompt.called
    assert trashed == ["default.yaml"]
    loaded = yaml.safe_load(open(target))
    assert loaded["offline"] is True
    assert loaded["version"] == profiles.OI_VERSION


def test_apply_profile_migration_preserves_non_ascii_custom_instructions(profile_env):
    """The migration branch must read and rewrite profiles as UTF-8.

    The reloads and text rewrite added to the migration branch used the
    locale encoding, while get_profile() reads UTF-8. On a non-UTF-8 locale a
    profile with non-ASCII custom instructions either raised
    UnicodeDecodeError before the rewrite or wrote the text back in another
    encoding.
    """
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    instructions = "Grüße — naïve ☃"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"custom_instructions: {instructions}\nversion: 0.2.4\n")
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        profiles.apply_profile(
            interpreter,
            {"custom_instructions": instructions, "version": "0.2.4"},
            path,
        )

    text = open(path, encoding="utf-8").read()
    assert instructions in text
    assert f"version: {profiles.OI_VERSION}" in text


def test_apply_profile_migrates_a_versioned_profile_without_an_llm_section(profile_env):
    """An old default.yaml with no llm section must migrate without
    KeyError: 'llm' (previously raised from the gpt-4 model rewrite)."""
    path = os.path.join(profile_env["profile_dir"], "default.yaml")
    with open(path, "w") as f:
        f.write("custom_instructions: hi\nversion: 0.2.4\n")
    interpreter = mock.Mock()
    with mock.patch("builtins.input", return_value="y"), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_user_app_directory"
    ):
        result = profiles.apply_profile(
            interpreter, {"custom_instructions": "hi", "version": "0.2.4"}, path
        )

    assert result is interpreter
    assert f"version: {profiles.OI_VERSION}" in open(path).read()


def test_reset_profile_creates_directories_when_missing(tmp_path, monkeypatch):
    """reset_profile() makes the profiles dir (and oi_dir) when they are absent."""
    oi_dir = tmp_path / "oi"
    profile_dir = oi_dir / "profiles"
    monkeypatch.setattr(profiles, "oi_dir", str(oi_dir))
    monkeypatch.setattr(profiles, "profile_dir", str(profile_dir))
    defaults_dir = tmp_path / "defaults"
    defaults_dir.mkdir()
    _set_defaults(
        str(defaults_dir), {"default.yaml": "offline: True\n"}, monkeypatch
    )
    profiles.reset_profile("default.yaml")
    assert profile_dir.exists()
    assert (profile_dir / "default.yaml").exists()


def test_reset_profile_resets_known_historical_profile(tmp_path, monkeypatch):
    """reset_profile() copies the default without prompting when the current
    file is a known historical profile."""
    oi_dir = tmp_path / "oi"
    profile_dir = oi_dir / "profiles"
    profile_dir.mkdir(parents=True)
    monkeypatch.setattr(profiles, "oi_dir", str(oi_dir))
    monkeypatch.setattr(profiles, "profile_dir", str(profile_dir))
    defaults_dir = tmp_path / "defaults"
    defaults_dir.mkdir()
    _set_defaults(
        str(defaults_dir), {"default.yaml": "offline: True\n"}, monkeypatch
    )
    historical = "old known profile content"
    monkeypatch.setattr(profiles, "historical_profiles", [historical])
    target = profile_dir / "default.yaml"
    target.write_text(historical)
    profiles.reset_profile("default.yaml")
    content = target.read_text()
    assert content.startswith("offline: True")
    assert yaml.safe_load(content)["version"] == profiles.OI_VERSION


# ---------------------------------------------------------------------------
# get_default_profile
# ---------------------------------------------------------------------------


def test_get_default_profile_yaml(profile_env, monkeypatch):
    """get_default_profile() parses the packaged .yaml default and stamps the
    package version onto it, so apply_profile never mistakes it for a stale
    user file."""
    _set_defaults(profile_env["defaults_dir"], {"fast.yaml": "model: gpt\n"}, monkeypatch)
    assert profiles.get_default_profile("fast.yaml") == {
        "model": "gpt",
        "version": profiles.OI_VERSION,
    }


def test_get_default_profile_python(profile_env, monkeypatch):
    """get_default_profile() strips bootstrap from a packaged .py default."""
    _set_defaults(
        profile_env["defaults_dir"],
        {
            "script.py": "from interpreter import interpreter\n"
            "interpreter = OpenInterpreter()\n"
            "interpreter.verbose = True\n"
        },
        monkeypatch,
    )
    result = profiles.get_default_profile("script.py")
    assert result["version"] == "0.2.5"
    assert "verbose" in result["start_script"]
    assert "interpreter = OpenInterpreter()" not in result["start_script"]


def test_get_default_profile_json(profile_env, monkeypatch):
    """get_default_profile() parses a packaged .json default and stamps the
    package version onto it, as it does for every other packaged format."""
    _set_defaults(
        profile_env["defaults_dir"], {"fast.json": '{"model": "gpt"}\n'}, monkeypatch
    )
    assert profiles.get_default_profile("fast.json") == {
        "model": "gpt",
        "version": profiles.OI_VERSION,
    }


# ---------------------------------------------------------------------------
# determine_user_version
# ---------------------------------------------------------------------------


def test_determine_user_version_reads_profile(profile_env):
    """determine_user_version() returns the version key from default.yaml."""
    os.makedirs(os.path.join(profile_env["profile_dir"]), exist_ok=True)
    with open(
        os.path.join(profile_env["profile_dir"], "default.yaml"), "w"
    ) as f:
        f.write("version: 0.2.5\n")
    assert profiles.determine_user_version() == "0.2.5"


def test_determine_user_version_old_dirs(tmp_path, monkeypatch):
    """determine_user_version() detects legacy config directories."""
    monkeypatch.setattr(profiles, "oi_dir", str(tmp_path / "oi"))
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.platformdirs.user_config_dir",
        side_effect=lambda name: os.path.join(str(tmp_path), name),
    ):
        os.makedirs(os.path.join(str(tmp_path), "Open Interpreter"))
        assert profiles.determine_user_version() == "pre_0.2.0"

    monkeypatch.setattr(profiles, "oi_dir", str(tmp_path / "oi"))
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.platformdirs.user_config_dir",
        side_effect=lambda name: os.path.join(str(tmp_path), name),
    ):
        os.makedirs(os.path.join(str(tmp_path), "Open Interpreter Terminal"))
        assert profiles.determine_user_version() == "0.2.0"


def test_determine_user_version_none(tmp_path, monkeypatch):
    """determine_user_version() returns None when no directory exists."""
    monkeypatch.setattr(profiles, "oi_dir", str(tmp_path / "oi"))
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.platformdirs.user_config_dir",
        side_effect=lambda name: os.path.join(str(tmp_path), name),
    ):
        assert profiles.determine_user_version() is None


# ---------------------------------------------------------------------------
# migrate_profile
# ---------------------------------------------------------------------------


def test_migrate_profile_writes_comment_wrapper(profile_env):
    """migrate_profile() writes a comment-wrapped profile with the version trailer."""
    old = os.path.join(profile_env["profile_dir"], "old.yaml")
    new = os.path.join(profile_env["profile_dir"], "new.yaml")
    with open(old, "w") as f:
        f.write("model: gpt-4\n")
    profiles.migrate_profile(old, new)
    content = open(new).read()
    assert "### OPEN INTERPRETER PROFILE" in content
    assert "version: 0.2.5" in content
    assert "model: gpt-4" in content


def test_migrate_profile_reformats_dotted_keys(profile_env):
    """migrate_profile() nests dotted keys into a dict structure."""
    old = os.path.join(profile_env["profile_dir"], "old.yaml")
    new = os.path.join(profile_env["profile_dir"], "new.yaml")
    with open(old, "w") as f:
        f.write("llm.temperature: 0.7\nllm.model: gpt-4\n")
    profiles.migrate_profile(old, new)
    content = open(new).read()
    assert "temperature: 0.7" in content


def _old_system_messages():
    """Extract the old_system_messages list from migrate_profile's source so the
    migration tests exercise the real literals instead of duplicating them."""
    import ast
    import inspect

    src = inspect.getsource(profiles.migrate_profile)
    for node in ast.walk(ast.parse(src)):
        if (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == "old_system_messages"
        ):
            return [ast.literal_eval(element) for element in node.value.elts]
    raise AssertionError("old_system_messages not found in migrate_profile")


def _write_yaml_multiline(path, key, value):
    """Write a YAML file with `key: |` and the value as an indented block."""
    indented = "\n".join("  " + line for line in value.split("\n"))
    with open(path, "w") as f:
        f.write(f"{key}: |\n{indented}\n")


def test_migrate_profile_drops_exact_old_system_message(profile_env):
    """migrate_profile() deletes a system_message that exactly matches a known
    old default (after normalization)."""
    old = os.path.join(profile_env["profile_dir"], "old.yaml")
    new = os.path.join(profile_env["profile_dir"], "new.yaml")
    _write_yaml_multiline(old, "system_message", _old_system_messages()[9])
    profiles.migrate_profile(old, new)
    # The old system message must be gone from the profile body.
    body = open(new).read().split("# Be sure to remove")[0]
    assert "system_message" not in body


def test_migrate_profile_extracts_custom_instructions(profile_env):
    """migrate_profile() turns the tail of a prefixed old system message into
    custom_instructions."""
    old = os.path.join(profile_env["profile_dir"], "old.yaml")
    new = os.path.join(profile_env["profile_dir"], "new.yaml")
    _write_yaml_multiline(old, "system_message", _old_system_messages()[9] + " Always be brief.")
    profiles.migrate_profile(old, new)
    body = open(new).read().split("# Be sure to remove")[0]
    assert "custom_instructions" in body
    assert "Always be brief." in body
    assert "system_message" not in body


def test_migrate_profile_keeps_custom_system_message(profile_env):
    """migrate_profile() leaves a custom system_message untouched when it is not
    a known old default."""
    old = os.path.join(profile_env["profile_dir"], "old.yaml")
    new = os.path.join(profile_env["profile_dir"], "new.yaml")
    with open(old, "w") as f:
        f.write("system_message: 'totally custom'\n")
    profiles.migrate_profile(old, new)
    body = open(new).read().split("# Be sure to remove")[0]
    assert "system_message" in body
    assert "totally custom" in body


# ---------------------------------------------------------------------------
# migrate_app_directory / migrate_user_app_directory
# ---------------------------------------------------------------------------


def test_migrate_app_directory_copies_and_migrates(profile_env):
    """migrate_app_directory() copies profiles, conversations, and config.yaml."""
    old_dir = os.path.join(profile_env["profile_dir"], "..", "old")
    os.makedirs(os.path.join(old_dir, "profiles"))
    os.makedirs(os.path.join(old_dir, "conversations"))
    with open(os.path.join(old_dir, "profiles", "custom.yaml"), "w") as f:
        f.write("model: gpt-4\n")
    with open(os.path.join(old_dir, "profiles", "notes.txt"), "w") as f:
        f.write("plain text\n")
    with open(os.path.join(old_dir, "conversations", "conv.json"), "w") as f:
        f.write("{}")
    with open(os.path.join(old_dir, "config.yaml"), "w") as f:
        f.write("model: gpt-4\n")
    new_dir = os.path.join(profile_env["profile_dir"], "new")
    os.makedirs(new_dir)
    profiles.migrate_app_directory(old_dir, new_dir, os.path.join(new_dir, "profiles"))
    new_profiles = os.path.join(new_dir, "profiles")
    assert "custom.yaml" in os.listdir(new_profiles)
    assert "default.yaml" in os.listdir(new_profiles)
    assert "notes.txt" in os.listdir(new_profiles)
    assert os.path.exists(os.path.join(new_dir, "conversations", "conv.json"))


def test_migrate_app_directory_appends_missing_version(tmp_path):
    """migrate_app_directory() appends a version trailer to migrated yaml files
    that have none."""
    old_dir = tmp_path / "old"
    os.makedirs(old_dir / "profiles")
    with open(old_dir / "profiles" / "nover.yaml", "w") as f:
        f.write("model: gpt-4\n")
    new_dir = tmp_path / "new"
    os.makedirs(new_dir)
    profiles.migrate_app_directory(
        str(old_dir), str(new_dir), str(new_dir / "profiles")
    )
    migrated = (new_dir / "profiles" / "nover.yaml").read_text()
    # migrate_profile writes the comment wrapper which always includes a version.
    assert "version: 0.2.5" in migrated


def test_migrate_app_directory_appends_version_when_migration_omits_it(tmp_path, monkeypatch):
    """The post-migration guard appends a version trailer to any yaml that
    still lacks one (e.g. a profile that bypassed migrate_profile)."""
    old_dir = tmp_path / "old"
    os.makedirs(old_dir / "profiles")
    with open(old_dir / "profiles" / "bare.yaml", "w") as f:
        f.write("model: gpt-4\n")

    # Simulate a migration that copied the file verbatim without adding a version.
    monkeypatch.setattr(
        profiles,
        "migrate_profile",
        lambda old_path, new_path: open(new_path, "w").write(open(old_path).read()),
    )
    new_dir = tmp_path / "new"
    os.makedirs(new_dir)
    profiles.migrate_app_directory(
        str(old_dir), str(new_dir), str(new_dir / "profiles")
    )
    migrated = (new_dir / "profiles" / "bare.yaml").read_text()
    assert "version: 0.2.1" in migrated


def test_migrate_user_app_directory_pre_020(profile_env):
    """migrate_user_app_directory() migrates from the pre-0.2.0 directory."""
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.determine_user_version",
        return_value="pre_0.2.0",
    ), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_app_directory"
    ) as migrate:
        profiles.migrate_user_app_directory()
    assert migrate.call_args[0][0].endswith("Open Interpreter")


def test_migrate_user_app_directory_020(profile_env):
    """migrate_user_app_directory() migrates from the 0.2.0 directory."""
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.determine_user_version",
        return_value="0.2.0",
    ), mock.patch(
        "interpreter.terminal_interface.profiles.profiles.migrate_app_directory"
    ) as migrate:
        profiles.migrate_user_app_directory()
    assert migrate.call_args[0][0].endswith("Open Interpreter Terminal")


# ---------------------------------------------------------------------------
# write_key_to_profile
# ---------------------------------------------------------------------------


def test_write_key_to_profile_fails_silently_on_missing_file(profile_env):
    """write_key_to_profile() swallows errors when the default profile is missing."""
    with mock.patch(
        "interpreter.terminal_interface.profiles.profiles.user_default_profile_path",
        os.path.join(profile_env["profile_dir"], "missing.yaml"),
    ):
        profiles.write_key_to_profile("auto_run", True)  # should not raise
