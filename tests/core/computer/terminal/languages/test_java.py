import os
from unittest import mock

from interpreter.core.computer.terminal.languages.java import Java, preprocess_java

_VALID_CLASS = "class Hello { public static void main(String[] args) {} }"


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


def test_java_run_cleans_private_workdir_after_compile_error(tmp_path):
    """A compile failure removes the run's private source and class directory."""
    java = Java()
    workdir = {}

    compile_proc = mock.Mock()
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
        list(java.run(_VALID_CLASS))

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

    assert workdir["classpath"] == workdir["path"]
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
        calls = 0

        def dispatch(self, callback):
            self.calls += 1
            if self.calls > 2:
                return False
            callback()
            return True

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
