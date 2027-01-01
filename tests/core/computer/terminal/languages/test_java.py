import os

import pytest
from unittest import mock

from interpreter.core.computer.terminal.languages.java import (
    Java,
    _effective_launcher_classpath,
    _expand_java_argument_files,
    _java_launch_environment,
    _launcher_classpath_with_staging,
    _quote_java_env_value,
    _split_java_options,
    preprocess_java,
)

_VALID_CLASS = "class Hello { public static void main(String[] args) {} }"


def _argfile_option(path, *, nested=False):
    """Quote a generated @argfile path for the matching Java parser."""
    value = str(path)
    if nested:
        value = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'@"{value}"'


def test_preprocess_java_adds_markers():
    """preprocess_java() injects active-line and end-of-execution markers into Java code."""
    code = preprocess_java("System.out.println(1);")
    assert "##active_line1##" in code
    assert "##end_of_execution##" in code


def test_java_run_without_class_yields_error():
    """Java.run() reports missing class definition when source has no class."""
    java = Java()
    chunks = list(java.run("not a class"))
    assert "No class definition found" in chunks[0]["content"]


def test_java_run_compilation_error_cleans_up_java_file(tmp_path, monkeypatch):
    """Java.run() removes the .java source file after a compilation failure."""
    monkeypatch.chdir(tmp_path)
    java = Java()

    compile_proc = mock.Mock()
    compile_proc.communicate.return_value = ("", "syntax error")
    compile_proc.returncode = 1

    with mock.patch(
        "interpreter.core.computer.terminal.languages.java.subprocess.Popen",
        return_value=compile_proc,
    ) as popen:
        chunks = list(java.run(_VALID_CLASS))

    assert "Compilation Error" in chunks[0]["content"]
    command = popen.call_args.args[0]
    workdir, source_path = command[2], command[3]
    assert source_path.endswith("Hello.java")
    assert not os.path.exists(source_path)
    assert not os.path.exists(workdir)
    assert not (tmp_path / "Hello.java").exists()


def test_java_run_finally_removes_java_and_class_files(tmp_path):
    """Java.run() finally block removes both .java and .class files after compile errors."""
    java = Java()
    workdir = {}

    compile_proc = mock.Mock()
    compile_proc.communicate.return_value = ("", "syntax error")
    compile_proc.returncode = 1

    def popen(cmd, **kwargs):
        workdir["path"] = cmd[2]
        source = cmd[3]
        assert os.path.exists(source)
        with open(os.path.join(cmd[2], "Hello.class"), "wb") as f:
            f.write(b"fake")
        return compile_proc

    with mock.patch(
        "interpreter.core.computer.terminal.languages.java.subprocess.Popen",
        side_effect=popen,
    ):
        chunks = list(java.run(_VALID_CLASS))

    assert "Compilation Error" in chunks[0]["content"]
    assert not os.path.exists(workdir["path"])
    assert not (tmp_path / "Hello.java").exists()
    assert not (tmp_path / "Hello.class").exists()


def test_java_run_success_cleans_up_after_execution(tmp_path):
    """Java.run() deletes its private source and class files after execution."""
    import queue
    import threading

    java = Java()
    java.output_queue = queue.Queue()
    java.done = threading.Event()
    java.done.set()

    compile_proc = mock.Mock()
    compile_proc.communicate.return_value = ("", "")
    compile_proc.returncode = 0

    run_proc = mock.Mock()
    run_proc.stdout = mock.Mock()
    run_proc.stderr = mock.Mock()
    run_proc.wait.return_value = None
    workdir = {}

    def popen_side_effect(cmd, **kwargs):
        if cmd[0] == "javac":
            workdir["path"] = cmd[2]
            with open(os.path.join(cmd[2], "Hello.class"), "wb") as f:
                f.write(b"fake")
            return compile_proc
        workdir["classpath"] = cmd[2]
        return run_proc

    with mock.patch.dict(
        os.environ,
        {"CLASSPATH": "existing.jar", "JDK_JAVA_OPTIONS": "", "JAVA_TOOL_OPTIONS": ""},
    ):
        with mock.patch(
            "interpreter.core.computer.terminal.languages.java.subprocess.Popen",
            side_effect=popen_side_effect,
        ):
            with mock.patch(
                "interpreter.core.computer.terminal.languages.java.threading.Thread"
            ) as thread_cls:
                thread_cls.return_value.start = mock.Mock()
                thread_cls.return_value.join = mock.Mock()
                list(java.run(_VALID_CLASS))

    assert workdir["classpath"] == (
        workdir["path"] + os.pathsep + "existing.jar"
    )
    assert not os.path.exists(workdir["path"])
    assert not (tmp_path / "Hello.java").exists()
    assert not (tmp_path / "Hello.class").exists()


def test_java_line_postprocessor_strips_whitespace():
    """Java line_postprocessor trims leading and trailing whitespace from output lines."""
    java = Java()
    assert java.line_postprocessor("  output  ") == "output"


def test_java_detect_active_line():
    """Java detect_active_line() parses ##active_lineN## markers and ignores plain text."""
    java = Java()
    assert java.detect_active_line("##active_line2##") == 2
    assert java.detect_active_line("plain") is None


def test_java_begin_run_rejects_revoked_compile_dispatch(tmp_path, monkeypatch):
    """Java.begin_run writes no source or files when staging is denied."""
    monkeypatch.chdir(tmp_path)
    java = Java()

    class RevokedAdmission:
        def run_if_current(self, callback):
            return False

        def dispatch(self, callback):
            return False

    with mock.patch(
        "interpreter.core.computer.terminal.languages.java.tempfile.TemporaryDirectory"
    ) as temporary_directory:
        assert list(java.begin_run(_VALID_CLASS, RevokedAdmission())) == []
    temporary_directory.assert_not_called()
    assert not (tmp_path / "Hello.java").exists()


def test_java_begin_run_rejects_revoked_run_dispatch(tmp_path, monkeypatch):
    """Java.begin_run cleans only its own workdir when the JVM launch is revoked."""
    monkeypatch.chdir(tmp_path)
    java = Java()
    compile_proc = mock.Mock()
    compile_proc.communicate.return_value = ("", "")
    compile_proc.returncode = 0
    workdir = {}

    class RevokeAfterCompile:
        def run_if_current(self, callback):
            callback()
            return True

        def dispatch(self, callback):
            return False

    def popen(cmd, **kwargs):
        workdir["path"] = cmd[2]
        return compile_proc

    with mock.patch(
        "interpreter.core.computer.terminal.languages.java.subprocess.Popen",
        side_effect=popen,
    ) as popen_mock:
        assert list(java.begin_run(_VALID_CLASS, RevokeAfterCompile())) == []

    assert popen_mock.call_count == 1
    assert not os.path.exists(workdir["path"])
    assert not (tmp_path / "Hello.java").exists()
    assert not (tmp_path / "Hello.class").exists()


def test_java_preprocess_code_delegates_to_preprocess_java():
    """Java.preprocess_code() applies the Java marker transformation."""
    assert Java().preprocess_code("int x = 1;") == preprocess_java("int x = 1;")


def test_java_run_reports_unexpected_staging_failure():
    """An unexpected staging failure becomes a console traceback instead of escaping."""
    java = Java()
    with mock.patch(
        "interpreter.core.computer.terminal.languages.java.tempfile.TemporaryDirectory",
        side_effect=OSError("staging unavailable"),
    ):
        chunks = list(java.run(_VALID_CLASS))
    assert chunks[0]["format"] == "output"
    assert "staging unavailable" in chunks[0]["content"]


def test_java_run_stops_when_compile_spawn_is_revoked():
    """A revoked admission returning no compile process exits without spawning JVM."""
    java = Java()
    calls = []

    class Admission:
        def run_if_current(self, callback):
            calls.append("check")
            if len(calls) == 1:
                callback()
                return True
            return False

    assert list(java._run(_VALID_CLASS, Admission())) == []
    assert calls == ["check", "check"]


def test_java_staging_directory_avoids_classpath_separator(monkeypatch, tmp_path):
    """Staging picks a path representable as a single Java classpath entry."""
    import tempfile

    from interpreter.core.computer.terminal.languages import java as java_module

    unsafe = str(tmp_path / f"build{os.pathsep}cache")
    monkeypatch.setenv("TMPDIR", unsafe)
    monkeypatch.delenv("TEMP", raising=False)
    monkeypatch.delenv("TMP", raising=False)
    monkeypatch.setattr(java_module.tempfile, "gettempdir", lambda: unsafe)
    real_temporary = tempfile.TemporaryDirectory
    requested_dirs = []

    def tracked_temporary(*args, **kwargs):
        requested_dirs.append(kwargs.get("dir"))
        return real_temporary(*args, **kwargs)

    monkeypatch.setattr(
        java_module.tempfile, "TemporaryDirectory", tracked_temporary
    )
    directory = java_module._create_java_staging_directory()
    try:
        assert os.pathsep not in os.path.abspath(directory.name)
        assert requested_dirs
        assert all(
            requested is None or os.pathsep not in os.path.abspath(requested)
            for requested in requested_dirs
        )
    finally:
        directory.cleanup()


@pytest.mark.skipif(os.name == "nt", reason="Windows Java paths use Unicode")
def test_java_staging_uses_ascii_fallback_for_unrepresentable_locale_path(
    tmp_path, monkeypatch
):
    """A C-locale Java launcher cannot receive a non-ASCII staging classpath."""
    from interpreter.core.computer.terminal.languages import java as java_module

    nonascii = tmp_path / "café"
    nonascii.mkdir()
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("TMPDIR", str(nonascii))
    monkeypatch.delenv("TEMP", raising=False)
    monkeypatch.delenv("TMP", raising=False)
    monkeypatch.setattr(java_module.tempfile, "gettempdir", lambda: str(nonascii))

    directory = java_module._create_java_staging_directory()
    try:
        absolute = os.path.abspath(directory.name)
        absolute.encode("ascii")
        assert os.pathsep not in absolute
    finally:
        directory.cleanup()


@pytest.mark.skipif(os.name == "nt", reason="Windows Java paths use Unicode")
def test_java_launcher_path_encoding_uses_c_locale_when_locale_env_unset(monkeypatch):
    """No locale variables means the child C locale, not Python's UTF-8 mode."""
    from interpreter.core.computer.terminal.languages import java as java_module

    for name in ("LC_ALL", "LC_CTYPE", "LANG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        java_module.locale, "getpreferredencoding", lambda *_args, **_kwargs: "utf-8"
    )

    assert java_module._java_launcher_path_encoding() == "ascii"


def test_available_posix_locales_handles_probe_timeout(monkeypatch):
    """A locale probe timeout returns unknown availability and reaps the child."""
    import subprocess

    from interpreter.core.computer.terminal.languages import java as java_module

    process = mock.Mock()
    process.communicate.side_effect = subprocess.TimeoutExpired(["locale", "-a"], 5)
    monkeypatch.setattr(
        java_module, "_LOCALE_PROBE_POPEN", mock.Mock(return_value=process)
    )
    java_module._available_posix_locales.cache_clear()
    try:
        assert java_module._available_posix_locales() is None
    finally:
        java_module._available_posix_locales.cache_clear()
    process.kill.assert_called_once_with()
    process.wait.assert_called_once_with()


def test_available_posix_locales_handles_missing_probe(monkeypatch):
    """A missing locale executable is reported as unknown availability."""
    from interpreter.core.computer.terminal.languages import java as java_module

    monkeypatch.setattr(
        java_module, "_LOCALE_PROBE_POPEN", mock.Mock(side_effect=OSError("missing"))
    )
    java_module._available_posix_locales.cache_clear()
    try:
        assert java_module._available_posix_locales() is None
    finally:
        java_module._available_posix_locales.cache_clear()


def test_available_posix_locales_handles_failed_probe_exit(monkeypatch):
    """A failing locale tool is treated as unknown rather than an empty locale set."""
    from interpreter.core.computer.terminal.languages import java as java_module

    process = mock.Mock()
    process.communicate.return_value = ("", "")
    process.returncode = 2
    monkeypatch.setattr(
        java_module, "_LOCALE_PROBE_POPEN", mock.Mock(return_value=process)
    )
    java_module._available_posix_locales.cache_clear()
    try:
        assert java_module._available_posix_locales() is None
    finally:
        java_module._available_posix_locales.cache_clear()


def test_posix_locale_is_available_handles_c_locale_and_unknown_probe(monkeypatch):
    """C/POSIX are always available and an unknown probe keeps existing behavior."""
    from interpreter.core.computer.terminal.languages import java as java_module

    assert java_module._posix_locale_is_available("C") is True
    assert java_module._posix_locale_is_available("POSIX") is True
    monkeypatch.setattr(
        java_module, "_available_posix_locales", lambda: None
    )
    assert java_module._posix_locale_is_available("missing.UTF-8") is True


@pytest.mark.skipif(os.name == "nt", reason="Windows Java paths use Unicode")
def test_java_staging_ignores_unavailable_utf8_locale(tmp_path, monkeypatch):
    """An uninstalled requested locale falls back to the C launcher encoding."""
    from interpreter.core.computer.terminal.languages import java as java_module

    nonascii = tmp_path / "café"
    nonascii.mkdir()
    monkeypatch.setenv("LC_ALL", "open-interpreter-missing.UTF-8")
    monkeypatch.setenv("TMPDIR", str(nonascii))
    monkeypatch.delenv("TEMP", raising=False)
    monkeypatch.delenv("TMP", raising=False)
    monkeypatch.setattr(java_module.tempfile, "gettempdir", lambda: str(nonascii))

    assert java_module._java_launcher_path_encoding() == "ascii"
    directory = java_module._create_java_staging_directory()
    try:
        absolute = os.path.abspath(directory.name)
        absolute.encode("ascii")
        assert os.pathsep not in absolute
    finally:
        directory.cleanup()


def test_java_staging_rejects_unrepresentable_final_fallback(monkeypatch, tmp_path):
    """The implicit TemporaryDirectory fallback is checked for launcher encoding too."""
    from types import SimpleNamespace as NS

    from interpreter.core.computer.terminal.languages import java as java_module

    nonascii = str(tmp_path / "café")
    proxy = NS(
        name="posix",
        pathsep=os.pathsep,
        environ={"TMPDIR": nonascii, "LC_ALL": "C"},
        getcwd=lambda: nonascii,
        path=os.path,
    )
    cleaned = []

    def temporary(*_args, **_kwargs):
        return NS(name=os.path.join(nonascii, "oi-java-fallback"), cleanup=lambda: cleaned.append(True))

    monkeypatch.setattr(java_module, "os", proxy)
    monkeypatch.setattr(
        java_module,
        "tempfile",
        NS(gettempdir=lambda: nonascii, TemporaryDirectory=temporary),
    )

    with pytest.raises(RuntimeError, match="single classpath entry"):
        java_module._create_java_staging_directory()
    assert len(cleaned) == 2


def test_effective_launcher_classpath_prefers_jdk_java_options(monkeypatch):
    """JDK_JAVA_OPTIONS classpath forms override CLASSPATH like the launcher."""
    monkeypatch.setenv(
        "JDK_JAVA_OPTIONS",
        '-Dname="two words" --class-path "/tmp/with space/a.jar" -cp tail.jar',
    )
    monkeypatch.setenv("CLASSPATH", "fallback.jar")

    assert _effective_launcher_classpath() == "tail.jar"

    monkeypatch.setenv("JDK_JAVA_OPTIONS", '-classpath="/tmp/attached.jar"')
    assert _effective_launcher_classpath() == "/tmp/attached.jar"


def test_effective_launcher_classpath_honors_jdk_classpath_property(monkeypatch):
    """JDK_JAVA_OPTIONS -Djava.class.path overrides unset CLASSPATH in option order."""
    monkeypatch.delenv("CLASSPATH", raising=False)
    override = "runtime-deps" + os.pathsep + "."
    monkeypatch.setenv("JDK_JAVA_OPTIONS", f"-Djava.class.path={override}")
    assert _effective_launcher_classpath() == override

    monkeypatch.setenv(
        "JDK_JAVA_OPTIONS",
        "-Djava.class.path=property.jar -cp option.jar",
    )
    assert _effective_launcher_classpath() == "option.jar"

    monkeypatch.setenv(
        "JDK_JAVA_OPTIONS",
        "-cp option.jar -Djava.class.path=property.jar",
    )
    assert _effective_launcher_classpath() == "property.jar"


def test_effective_launcher_classpath_honors_java_tool_options_property(monkeypatch):
    """JAVA_TOOL_OPTIONS classpath property applies only when JDK options are silent."""
    monkeypatch.delenv("JDK_JAVA_OPTIONS", raising=False)
    monkeypatch.delenv("CLASSPATH", raising=False)
    override = "tool-deps" + os.pathsep + "."
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", f"-Djava.class.path={override}")
    assert _effective_launcher_classpath() == override

    monkeypatch.setenv("JAVA_TOOL_OPTIONS", "-cp tool.jar -Djava.class.path=last.jar")
    assert _effective_launcher_classpath() == "last.jar"

    monkeypatch.setenv("JDK_JAVA_OPTIONS", "-Djava.class.path=jdk.jar")
    assert _effective_launcher_classpath() == "jdk.jar"


def test_java_run_preserves_jdk_classpath_property_with_staging(tmp_path, monkeypatch):
    """A JDK_JAVA_OPTIONS classpath property keeps its entries after staging."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("_JAVA_OPTIONS", raising=False)
    monkeypatch.delenv("CLASSPATH", raising=False)
    override = "runtime-deps" + os.pathsep + "."
    monkeypatch.setenv("JDK_JAVA_OPTIONS", f"-Djava.class.path={override}")
    java = Java()
    seen = []

    def popen_side_effect(cmd, **kwargs):
        seen.append((cmd, kwargs.get("env")))
        if cmd[0] == "javac":
            with open(os.path.join(cmd[2], "Hello.class"), "wb") as file:
                file.write(b"fake")
            compile_proc = mock.Mock()
            compile_proc.communicate.return_value = ("", "")
            compile_proc.returncode = 0
            return compile_proc
        run_proc = mock.Mock()
        run_proc.stdout = mock.Mock()
        run_proc.stderr = mock.Mock()
        run_proc.wait.return_value = None
        return run_proc

    with mock.patch(
        "interpreter.core.computer.terminal.languages.java.subprocess.Popen",
        side_effect=popen_side_effect,
    ), mock.patch(
        "interpreter.core.computer.terminal.languages.java.threading.Thread"
    ) as thread_cls:
        thread_cls.return_value.start = mock.Mock()
        thread_cls.return_value.join = mock.Mock()
        list(java.run(_VALID_CLASS))

    run_cmd, run_env = seen[1]
    staging = run_cmd[2].split(os.pathsep)[0]
    assert run_cmd[2] == os.pathsep.join([staging, override])
    assert run_env is None


def test_launcher_classpath_neutralizes_wildcards_from_property(monkeypatch):
    """Property wildcard-looking entries stay literal when passed through -cp."""
    monkeypatch.delenv("CLASSPATH", raising=False)
    monkeypatch.delenv("JAVA_TOOL_OPTIONS", raising=False)
    override = "runtime-deps/*" + os.pathsep + "."
    monkeypatch.setenv("JDK_JAVA_OPTIONS", f"-Djava.class.path={override}")
    assert _launcher_classpath_with_staging("/stage") == os.pathsep.join(
        ["/stage", "runtime-deps/*" + os.sep + ".", "."]
    )

    monkeypatch.delenv("JDK_JAVA_OPTIONS", raising=False)
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", f"-Djava.class.path={override}")
    assert _launcher_classpath_with_staging("/stage") == os.pathsep.join(
        ["/stage", "runtime-deps/*" + os.sep + ".", "."]
    )


def test_launcher_classpath_preserves_wildcards_from_cp_and_classpath(monkeypatch):
    """Explicit -cp and CLASSPATH wildcards keep launcher expansion semantics."""
    monkeypatch.delenv("JAVA_TOOL_OPTIONS", raising=False)
    monkeypatch.delenv("CLASSPATH", raising=False)
    monkeypatch.setenv("JDK_JAVA_OPTIONS", f"-cp lib/*{os.pathsep}.")
    expected = os.pathsep.join(["/stage", "lib/*", "."])
    assert _launcher_classpath_with_staging("/stage") == expected

    monkeypatch.delenv("JDK_JAVA_OPTIONS", raising=False)
    monkeypatch.setenv("CLASSPATH", f"lib/*{os.pathsep}.")
    assert _launcher_classpath_with_staging("/stage") == expected


def test_effective_launcher_classpath_falls_back_to_classpath_and_cwd(monkeypatch):
    """Without launcher options, CLASSPATH and then the working directory apply."""
    monkeypatch.delenv("JDK_JAVA_OPTIONS", raising=False)
    monkeypatch.delenv("JAVA_TOOL_OPTIONS", raising=False)
    monkeypatch.setenv("CLASSPATH", "fallback.jar")
    assert _effective_launcher_classpath() == "fallback.jar"

    monkeypatch.delenv("CLASSPATH")
    assert _effective_launcher_classpath() == os.curdir


def test_effective_launcher_classpath_prefers_classpath_over_tool_options(
    monkeypatch,
):
    """A nonempty CLASSPATH beats a JAVA_TOOL_OPTIONS classpath property."""
    monkeypatch.delenv("JDK_JAVA_OPTIONS", raising=False)
    monkeypatch.setenv("CLASSPATH", "environment.jar")
    monkeypatch.setenv(
        "JAVA_TOOL_OPTIONS", "-Djava.class.path=tool-options.jar"
    )

    assert _effective_launcher_classpath() == "environment.jar"

    monkeypatch.delenv("CLASSPATH")
    assert _effective_launcher_classpath() == "tool-options.jar"


def test_java_option_whitespace_is_ascii_only(tmp_path, monkeypatch):
    """The launcher keeps Unicode whitespace inside options instead of splitting."""
    classpath = "lib\u00a0dir"
    assert _split_java_options(f"-cp {classpath}", argfile=False) == [
        "-cp",
        classpath,
    ]
    assert _split_java_options(f"-cp {classpath}", argfile=True) == [
        "-cp",
        classpath,
    ]

    monkeypatch.delenv("CLASSPATH", raising=False)
    monkeypatch.delenv("JAVA_TOOL_OPTIONS", raising=False)
    monkeypatch.setenv("JDK_JAVA_OPTIONS", f"-Djava.class.path={classpath}")
    assert _effective_launcher_classpath() == classpath

    argfile = tmp_path / "options.args"
    argfile.write_text(f"-cp {classpath}\n", encoding="utf-8")
    monkeypatch.setenv("JDK_JAVA_OPTIONS", _argfile_option(argfile))
    assert _effective_launcher_classpath() == classpath


def test_jdk_options_fallback_and_compact_classpath(monkeypatch):
    """Malformed JDK options fall back to splitting and honor compact -cp."""
    monkeypatch.setenv("JDK_JAVA_OPTIONS", '-cpfoo "unterminated')
    assert _effective_launcher_classpath() == "foo"


def test_java_staging_directory_skips_bad_candidates_and_cleans_entries(monkeypatch):
    """Staging rejects path-separator candidates and cleans unusable directories."""
    import tempfile
    from types import SimpleNamespace as NS

    import interpreter.core.computer.terminal.languages.java as java_module

    real_os = os
    monkeypatch.setattr(
        java_module,
        "os",
        NS(
            name="posix",
            pathsep="|",
            environ=real_os.environ,
            path=real_os.path,
            getcwd=lambda: "safe-root",
            abspath=real_os.path.abspath,
        ),
    )
    monkeypatch.setenv("TMPDIR", "bad|entry")
    monkeypatch.delenv("TEMP", raising=False)
    monkeypatch.delenv("TMP", raising=False)
    monkeypatch.setattr(
        tempfile, "gettempdir", mock.Mock(side_effect=RuntimeError("no temp"))
    )
    cleaned = []
    good = NS(name="good-dir", cleanup=mock.Mock())
    responses = [
        NS(name="bad|dir", cleanup=lambda: cleaned.append(True)),
        good,
    ]

    def tempdir(*args, **kwargs):
        return responses.pop(0)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", tempdir)
    directory = java_module._create_java_staging_directory()
    assert directory is good
    assert cleaned == [True]


def test_java_staging_directory_falls_back_when_no_candidate_survives(monkeypatch):
    """Skipped candidates can still use a safe fallback temp directory."""
    from types import SimpleNamespace as NS

    import interpreter.core.computer.terminal.languages.java as java_module

    monkeypatch.setattr(java_module.os, "pathsep", "|")
    monkeypatch.setenv("TMPDIR", "bad|entry")
    monkeypatch.delenv("TEMP", raising=False)
    monkeypatch.delenv("TMP", raising=False)
    monkeypatch.setattr(java_module.os, "getcwd", lambda: "also|unsafe")
    cleaned = []
    good = NS(
        name="/safe/oi-java-fallback",
        cleanup=lambda: cleaned.append(True),
    )

    def tempdir(*_args, dir=None, **_kwargs):
        if dir is None:
            return good
        return NS(
            name=os.path.join(dir, "bad|candidate"),
            cleanup=lambda: cleaned.append(True),
        )

    monkeypatch.setattr(
        java_module,
        "tempfile",
        NS(gettempdir=lambda: "temp|dir", TemporaryDirectory=tempdir),
    )
    directory = java_module._create_java_staging_directory()
    assert directory is good
    good.cleanup()


def test_java_staging_directory_rejects_unsafe_fallback(monkeypatch):
    """With no safe candidate or fallback path, staging fails with a clear error."""
    from types import SimpleNamespace as NS

    import interpreter.core.computer.terminal.languages.java as java_module

    monkeypatch.setattr(java_module.os, "pathsep", "|")
    monkeypatch.setenv("TMPDIR", "bad|entry")
    monkeypatch.delenv("TEMP", raising=False)
    monkeypatch.delenv("TMP", raising=False)
    monkeypatch.setattr(java_module.os, "getcwd", lambda: "also|unsafe")
    cleaned = []
    monkeypatch.setattr(
        java_module,
        "tempfile",
        NS(
            gettempdir=lambda: "temp|dir",
            TemporaryDirectory=lambda *_a, **_k: NS(
                name="still|unsafe", cleanup=lambda: cleaned.append(True)
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="single classpath entry"):
        java_module._create_java_staging_directory()
    assert cleaned


def test_java_staging_skips_unavailable_getcwd_and_unrepresentable_candidates(monkeypatch):
    """Unreadable cwd/abspath candidates are skipped before final fallback selection."""
    from types import SimpleNamespace as NS

    import interpreter.core.computer.terminal.languages.java as java_module

    def abspath(path):
        if path == "explodes":
            raise OSError("unreadable candidate")
        return os.path.abspath(path)

    proxy = NS(
        name="nt",
        pathsep="|",
        environ={"TMPDIR": "explodes"},
        getcwd=lambda: (_ for _ in ()).throw(OSError("unavailable cwd")),
        path=NS(abspath=abspath),
    )
    good = NS(name="/safe/oi-java-fallback", cleanup=mock.Mock())
    monkeypatch.setattr(java_module, "os", proxy)
    monkeypatch.setattr(
        java_module,
        "tempfile",
        NS(
            gettempdir=lambda: "temp|unsafe",
            TemporaryDirectory=lambda *_a, **_k: good,
        ),
    )
    assert java_module._create_java_staging_directory() is good


def test_effective_launcher_classpath_preserves_backslashes_and_quotes(monkeypatch):
    """JDK_JAVA_OPTIONS tokenization keeps backslashes and joins quoted pieces."""
    monkeypatch.setenv("JDK_JAVA_OPTIONS", r"-cp lib\dir")
    assert _effective_launcher_classpath() == r"lib\dir"

    monkeypatch.setenv(
        "JDK_JAVA_OPTIONS",
        r'-Dname="two words" -cp "C:\Program Files\Lib"',
    )
    assert _effective_launcher_classpath() == r"C:\Program Files\Lib"

    monkeypatch.setenv("JDK_JAVA_OPTIONS", r"-cp a\ b")
    assert _effective_launcher_classpath() == "a\\"


def test_effective_launcher_classpath_expands_argument_files_in_order(
    monkeypatch, tmp_path
):
    """Readable @argfiles feed launcher options before the last classpath wins."""
    first = tmp_path / "first.args"
    first.write_text("# leading comment\n-cp from-file.jar\n", encoding="utf-8")
    second = tmp_path / "second.args"
    second.write_text(
        f'{_argfile_option(first, nested=True)}\n-cp "last path.jar"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("CLASSPATH", "fallback.jar")
    monkeypatch.delenv("JAVA_TOOL_OPTIONS", raising=False)
    monkeypatch.setenv("JDK_JAVA_OPTIONS", _argfile_option(second))
    assert _effective_launcher_classpath() == "last path.jar"

    monkeypatch.setenv(
        "JDK_JAVA_OPTIONS", f"-cp direct.jar {_argfile_option(first)}"
    )
    assert _effective_launcher_classpath() == "from-file.jar"

    # Missing or unreadable argument files remain literal options rather than
    # dropping the fallback classpath.
    monkeypatch.setenv(
        "JDK_JAVA_OPTIONS", _argfile_option(tmp_path / "missing.args")
    )
    assert _effective_launcher_classpath() == "fallback.jar"


def test_effective_launcher_classpath_decodes_escaped_at_argument_token(
    monkeypatch, tmp_path
):
    """A doubled leading @ is a literal escaped option, not an argument file."""
    # Even a file whose name matches the decoded literal must not be expanded.
    (tmp_path / "@nested.jar").write_text("wrong.jar\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLASSPATH", "fallback.jar")
    monkeypatch.delenv("JAVA_TOOL_OPTIONS", raising=False)
    monkeypatch.setenv("JDK_JAVA_OPTIONS", "-cp @@nested.jar")
    assert _effective_launcher_classpath() == "@nested.jar"


def test_effective_launcher_classpath_does_not_expand_nested_argument_files(
    monkeypatch, tmp_path
):
    """Argument-file tokens stay literal instead of expanding recursively."""
    (tmp_path / "nested.jar").write_text("wrong.jar\n", encoding="utf-8")
    outer = tmp_path / "outer.args"
    outer.write_text("-cp @nested.jar\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CLASSPATH", raising=False)
    monkeypatch.delenv("JAVA_TOOL_OPTIONS", raising=False)
    monkeypatch.setenv("JDK_JAVA_OPTIONS", _argfile_option(outer))
    assert _effective_launcher_classpath() == "@nested.jar"


def test_effective_launcher_classpath_preserves_empty_classpath_entry(monkeypatch):
    """An explicitly empty CLASSPATH keeps the current-directory entry."""
    monkeypatch.delenv("JDK_JAVA_OPTIONS", raising=False)
    monkeypatch.setenv("CLASSPATH", "")
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", "-Djava.class.path=tool.jar")
    assert _effective_launcher_classpath() == ""
    assert _launcher_classpath_with_staging("/stage") == os.pathsep.join(
        ["/stage", ""]
    )


def test_java_argument_files_decode_quoted_escapes_only(tmp_path, monkeypatch):
    """@argfiles decode quoted backslash escapes; JDK_JAVA_OPTIONS keeps them literal."""
    from interpreter.core.computer.terminal.languages.java import (
        _split_java_options,
    )

    assert _split_java_options(r'-cp "lib\\dir"', argfile=True) == [
        "-cp",
        r"lib\dir",
    ]
    assert _split_java_options('-Dfoo="a\\nb"', argfile=True) == [
        "-Dfoo=a\nb"
    ]
    assert _split_java_options(r'-cp "lib\\dir"', argfile=False) == [
        "-cp",
        r"lib\\dir",
    ]
    argfile = tmp_path / "options.args"
    argfile.write_text(r'-cp "C:\\Program Files\\Lib"' + "\n", encoding="utf-8")
    monkeypatch.delenv("CLASSPATH", raising=False)
    monkeypatch.setenv("JDK_JAVA_OPTIONS", _argfile_option(argfile))
    assert _effective_launcher_classpath() == r"C:\Program Files\Lib"


def test_java_argument_file_newline_ends_quoted_token():
    """An unescaped argfile newline closes an open quote and keeps tokens separate."""
    from interpreter.core.computer.terminal.languages.java import (
        _split_java_options,
    )

    assert _split_java_options(
        '-cp ".:runtime-deps\n-Dprobe=yes\n', argfile=True
    ) == ["-cp", ".:runtime-deps", "-Dprobe=yes"]
    assert _split_java_options(
        '-cp ".:runtime-deps\r\n-Dprobe=yes\r\n', argfile=True
    ) == ["-cp", ".:runtime-deps", "-Dprobe=yes"]
    assert _split_java_options(
        '-Dfoo="a\\\n  b"\n', argfile=True
    ) == ["-Dfoo=ab"]


def test_java_launch_environment_prepends_staging_to_java_options_classpath(
    monkeypatch,
):
    """A _JAVA_OPTIONS classpath keeps the staged directory and existing override."""
    monkeypatch.setenv(
        "_JAVA_OPTIONS",
        '-Djava.class.path="old folder/a.jar" -Djava.class.path=override.jar '
        "-Dfoo=bar",
    )
    staging = "/tmp/stage with spaces"

    environment = _java_launch_environment(staging)

    assert environment is not None
    tokens = _split_java_options(environment["_JAVA_OPTIONS"])
    assert "-Dfoo=bar" in tokens
    classpath_properties = [
        token for token in tokens if token.startswith("-Djava.class.path=")
    ]
    assert classpath_properties[-1] == (
        "-Djava.class.path="
        f"{staging}{os.pathsep}override.jar"
    )


def test_java_launch_environment_keeps_current_directory_for_empty_override(monkeypatch):
    """An empty _JAVA_OPTIONS classpath still includes the working directory."""
    monkeypatch.setenv("_JAVA_OPTIONS", "-Djava.class.path=")
    staging = "/tmp/stage with spaces"

    environment = _java_launch_environment(staging)

    assert environment is not None
    tokens = _split_java_options(environment["_JAVA_OPTIONS"])
    classpath_properties = [
        token for token in tokens if token.startswith("-Djava.class.path=")
    ]
    assert classpath_properties[-1] == (
        f"-Djava.class.path={staging}{os.pathsep}{os.curdir}"
    )


def test_java_launch_environment_ignores_missing_or_partial_java_options(monkeypatch):
    """No _JAVA_OPTIONS or no classpath property leaves the launch environment alone."""
    monkeypatch.delenv("_JAVA_OPTIONS", raising=False)
    assert _java_launch_environment("/tmp/stage") is None

    monkeypatch.setenv("_JAVA_OPTIONS", "-Dfoo=bar")
    assert _java_launch_environment("/tmp/stage") is None


def test_java_run_passes_java_options_classpath_to_jvm_only(tmp_path, monkeypatch):
    """The compiled JVM launch receives a rewritten classpath; javac does not."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("_JAVA_OPTIONS", "-Djava.class.path=.")
    monkeypatch.delenv("JDK_JAVA_OPTIONS", raising=False)
    monkeypatch.delenv("JAVA_TOOL_OPTIONS", raising=False)
    monkeypatch.delenv("CLASSPATH", raising=False)
    java = Java()
    seen = []

    def popen_side_effect(cmd, **kwargs):
        seen.append((cmd, kwargs.get("env")))
        if cmd[0] == "javac":
            with open(os.path.join(cmd[2], "Hello.class"), "wb") as file:
                file.write(b"fake")
            compile_proc = mock.Mock()
            compile_proc.communicate.return_value = ("", "")
            compile_proc.returncode = 0
            return compile_proc
        run_proc = mock.Mock()
        run_proc.stdout = mock.Mock()
        run_proc.stderr = mock.Mock()
        run_proc.wait.return_value = None
        return run_proc

    with mock.patch(
        "interpreter.core.computer.terminal.languages.java.subprocess.Popen",
        side_effect=popen_side_effect,
    ), mock.patch(
        "interpreter.core.computer.terminal.languages.java.threading.Thread"
    ) as thread_cls:
        thread_cls.return_value.start = mock.Mock()
        thread_cls.return_value.join = mock.Mock()
        list(java.run(_VALID_CLASS))

    compile_cmd, compile_env = seen[0]
    run_cmd, run_env = seen[1]
    assert compile_cmd[0] == "javac"
    assert compile_env is None
    assert run_cmd[0] == "java"
    assert run_env is not None
    staging = run_cmd[2].split(os.pathsep)[0]
    tokens = _split_java_options(run_env["_JAVA_OPTIONS"])
    classpath_properties = [
        token for token in tokens if token.startswith("-Djava.class.path=")
    ]
    assert classpath_properties[-1] == (
        f"-Djava.class.path={staging}{os.pathsep}."
    )


def test_java_argument_file_comment_discards_partial_token(tmp_path, monkeypatch):
    """An unquoted @argfile # comment drops a preceding partial option token."""
    assert _split_java_options("-cp a#comment\nb:.\n", argfile=True) == [
        "-cp",
        "b:.",
    ]
    assert _split_java_options('-cp "a#b"', argfile=True) == ["-cp", "a#b"]

    argfile = tmp_path / "options.args"
    argfile.write_text("-cp a#comment\nb:.\n", encoding="utf-8")
    monkeypatch.delenv("CLASSPATH", raising=False)
    monkeypatch.delenv("JAVA_TOOL_OPTIONS", raising=False)
    monkeypatch.setenv("JDK_JAVA_OPTIONS", _argfile_option(argfile))
    assert _effective_launcher_classpath() == "b:."


def test_java_argument_files_fold_quoted_line_continuations():
    """Quoted backslash-newline folds the newline and next-line indent in @argfiles."""
    from interpreter.core.computer.terminal.languages.java import (
        _split_java_options,
    )

    lf = r'-cp "first:' + "\\" + '\n    second"'
    crlf = r'-cp "first:' + "\\" + '\r\n\t second"'
    assert _split_java_options(lf, argfile=True) == ["-cp", "first:second"]
    assert _split_java_options(crlf, argfile=True) == ["-cp", "first:second"]
    assert _split_java_options(r'-cp "lib\\dir"', argfile=True) == [
        "-cp",
        r"lib\dir",
    ]
    assert _split_java_options(r'-Dfoo="a\nb"', argfile=True) == [
        "-Dfoo=a\nb"
    ]


@pytest.mark.skipif(os.name == "nt", reason="Windows launcher paths use Unicode")
def test_java_launcher_encoding_explicit_codec_and_fallbacks(monkeypatch):
    """An explicit locale charset is used directly, with fallbacks on lookup errors."""
    from interpreter.core.computer.terminal.languages import java as java_module

    monkeypatch.delenv("LC_CTYPE", raising=False)
    monkeypatch.delenv("LANG", raising=False)
    monkeypatch.setattr(java_module, "_posix_locale_is_available", lambda _name: True)
    monkeypatch.setenv("LC_ALL", "en_US.ISO8859-1")
    assert java_module._java_launcher_path_encoding() == "ISO8859-1"

    monkeypatch.setenv("LC_ALL", "en_US.not-a-real-codec")
    monkeypatch.setattr(
        java_module.locale, "getpreferredencoding", lambda *_args, **_kwargs: "cp1252"
    )
    assert java_module._java_launcher_path_encoding() == "cp1252"

    def fail_preferred(*_args, **_kwargs):
        raise RuntimeError("no preferred encoding")

    monkeypatch.setattr(java_module.locale, "getpreferredencoding", fail_preferred)
    assert java_module._java_launcher_path_encoding() == "ascii"


def test_java_staging_path_validation_rejects_bad_paths(monkeypatch):
    """Staging validation rejects path separators, unreadable paths, and bad codecs."""
    from interpreter.core.computer.terminal.languages import java as java_module

    assert java_module._java_staging_path_is_valid("a" + os.pathsep + "b") is False

    monkeypatch.setattr(
        java_module.os.path, "abspath", mock.Mock(side_effect=OSError("gone"))
    )
    assert java_module._java_staging_path_is_valid("ignored") is False

    monkeypatch.undo()
    monkeypatch.setattr(
        java_module, "_java_launcher_path_encoding", lambda: "ascii"
    )
    assert java_module._java_staging_path_is_valid("café") is False
    monkeypatch.setattr(
        java_module, "_java_launcher_path_encoding", lambda: "no-such-codec"
    )
    assert java_module._java_staging_path_is_valid("plain") is False


def test_split_java_options_argfile_escapes_and_comments():
    """Argument-file tokenization folds continuations, decodes escapes, and skips comments."""
    assert _split_java_options('"line\\\n   rest"', argfile=True) == ["linerest"]
    assert _split_java_options('"line\\\r\n\t rest"', argfile=True) == ["linerest"]
    assert _split_java_options('"esc\\n\\r\\t\\f\\q"', argfile=True) == [
        "esc\n\r\t\fq"
    ]
    assert _split_java_options('"tail\\', argfile=True) == ["tail\\"]
    assert _split_java_options('"open\nnext', argfile=True) == ["open", "next"]
    assert _split_java_options("-Dfoo # comment\nbar", argfile=True) == [
        "-Dfoo",
        "bar",
    ]


def test_expand_java_argument_files_handles_literals_and_failures(tmp_path):
    """Argument files expand readable files and preserve literals or unreadable paths."""
    assert _expand_java_argument_files(["@@literal"]) == ["@literal"]
    assert _expand_java_argument_files(["@missing"]) == ["@missing"]
    assert _expand_java_argument_files([f"@{tmp_path}"]) == [f"@{tmp_path}"]

    argfile = tmp_path / "args.txt"
    argfile.write_text("-cp\nvalue.jar\n", encoding="utf-8")
    assert _expand_java_argument_files([f"@{argfile}"]) == ["-cp", "value.jar"]

    with mock.patch("builtins.open", side_effect=OSError("denied")):
        assert _expand_java_argument_files([f"@{argfile}"]) == [f"@{argfile}"]


def test_quote_java_env_value_preserves_all_quoting_forms():
    """Environment quoting handles unquoted, single-quoted, and mixed-quote values."""
    assert _quote_java_env_value("plain") == "plain"
    assert _quote_java_env_value("two words") == '"two words"'
    assert _quote_java_env_value('a"b') == "'a\"b'"
    mixed = 'a"b\'c'
    expected = '"a"' + "'\"'" + '"b\'c"'
    assert _quote_java_env_value(mixed) == expected


def test_java_options_classpath_spec_handles_empty_and_attached_forms(monkeypatch):
    """Classpath parsing covers empty property values, missing operands, and attached options."""
    from interpreter.core.computer.terminal.languages import java as java_module

    assert java_module._java_options_classpath_spec("-Djava.class.path") == ("", True)
    assert java_module._java_options_classpath_spec("-cp") == (None, False)
    assert java_module._java_options_classpath_spec("-cpattached.jar") == (
        "attached.jar",
        False,
    )
    assert java_module._java_options_classpath_spec("--class-path=attached.jar") == (
        "attached.jar",
        False,
    )
