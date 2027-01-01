from concurrent.futures import Future
from types import SimpleNamespace
from unittest import mock

from interpreter.core.render_message import render_message


def test_message_without_templates_returned_unchanged():
    """Messages with no {{...}} template blocks are returned verbatim without running code."""
    interpreter = SimpleNamespace(
        computer=SimpleNamespace(save_skills=True, run=mock.Mock()),
        verbose=False,
        debug=False,
    )
    assert render_message(interpreter, "Plain system message") == "Plain system message"


def test_template_replaced_with_code_output():
    """{{...}} template blocks are executed and replaced with the console output from computer.run."""
    def fake_run(language, code, display=False):
        yield {"format": "output", "content": "hi"}

    interpreter = SimpleNamespace(
        computer=SimpleNamespace(save_skills=True, run=fake_run),
        verbose=False,
        debug=False,
    )
    result = render_message(interpreter, 'Prefix {{print("hi")}} suffix')
    assert result == "Prefix hi suffix"


def test_save_skills_disabled_during_template_execution():
    """Template blocks run with save_skills=False so skill side effects are skipped."""
    save_skills_during_run = []

    def fake_run(language, code, display=False):
        save_skills_during_run.append(computer.save_skills)
        yield {"format": "output", "content": "42"}

    computer = SimpleNamespace(save_skills=True, run=fake_run)
    interpreter = SimpleNamespace(computer=computer, verbose=False, debug=False)
    result = render_message(interpreter, "Answer: {{1+1}}")
    assert result == "Answer: 42"
    assert save_skills_during_run == [False]
    assert computer.save_skills is True


def test_save_skills_restored_after_render_without_templates():
    """Rendering a message without templates leaves computer.save_skills unchanged."""
    computer = SimpleNamespace(save_skills=True, run=lambda *a, **k: iter([]))
    interpreter = SimpleNamespace(computer=computer, verbose=False, debug=False)
    render_message(interpreter, "no templates")
    assert computer.save_skills is True


def test_multiline_template_is_matched():
    """A {{...}} block spanning newlines is still treated as one template.

    The split uses re.DOTALL so a template can contain newlines; without the
    flag it would not match and the raw {{...}} text would reach the model.
    """
    def fake_run(language, code, display=False):
        yield {"format": "output", "content": "multi"}

    interpreter = SimpleNamespace(
        computer=SimpleNamespace(save_skills=True, run=fake_run),
        verbose=False,
        debug=False,
    )
    result = render_message(interpreter, "start {{\n1 +\n1\n}} end")
    assert result == "start multi end"


def test_only_both_braces_make_a_template():
    """A part must both start with {{ and end with }} to run as code.

    Re-splitting a message can leave a trailing part that ends with }} without
    starting with {{ (text after a template); with `or` that part would be
    executed as a template, so this text must pass through untouched.
    """
    def fake_run(language, code, display=False):
        yield {"format": "output", "content": "RAN"}

    interpreter = SimpleNamespace(
        computer=SimpleNamespace(save_skills=True, run=fake_run),
        verbose=False,
        debug=False,
    )
    # The trailing part after the template ends with }} but does not start with
    # {{, so it is not a template and must be returned verbatim (only the real
    # template is replaced by its run output).
    result = render_message(interpreter, "{{1}} tail }}")
    assert result == "RAN tail }}"


def test_template_code_is_stripped_of_braces_and_whitespace():
    """The executed code is the template's inner text with braces and whitespace removed.

    part[2:-2].strip() is what the model's expression becomes; an off-by-one or a
    dropped strip would run different code than the message shows.
    """
    seen = {}

    def fake_run(language, code, display=False):
        seen["code"] = code
        yield {"format": "output", "content": "ok"}

    interpreter = SimpleNamespace(
        computer=SimpleNamespace(save_skills=True, run=fake_run),
        verbose=False,
        debug=False,
    )
    render_message(interpreter, "{{ 1 + 1 }}")
    assert seen["code"] == "1 + 1"


def test_display_flag_follows_verbose():
    """computer.run is called with display=interpreter.verbose.

    The template's execution output is shown only when the interpreter is
    verbose, so the flag has to be forwarded rather than defaulted or dropped.
    """
    seen = {}

    def fake_run(language, code, display=False):
        seen["display"] = display
        yield {"format": "output", "content": "x"}

    interpreter = SimpleNamespace(
        computer=SimpleNamespace(save_skills=True, run=fake_run),
        verbose=True,
        debug=False,
    )
    render_message(interpreter, "{{ 1 }}")
    assert seen["display"] is True


def test_only_output_formatted_lines_are_joined():
    """Only lines with format == "output" contribute; other formats are skipped.

    An `or` in the filter would also include non-output lines (e.g. active_line),
    leaking cursor updates into the rendered message.
    """
    def fake_run(language, code, display=False):
        yield {"format": "active_line", "content": "CURSOR"}
        yield {"format": "output", "content": "kept"}
        yield {"format": "console", "content": "not-output"}

    interpreter = SimpleNamespace(
        computer=SimpleNamespace(save_skills=True, run=fake_run),
        verbose=False,
        debug=False,
    )
    assert render_message(interpreter, "{{ 1 }}") == "kept"


def test_ignore_all_above_marker_is_filtered_out():
    """Output lines containing IGNORE_ALL_ABOVE_THIS_LINE are excluded.

    That sentinel separates useful output from echoed input; a renamed marker
    would let the echoed region back into the rendered message.
    """
    def fake_run(language, code, display=False):
        yield {"format": "output", "content": "before"}
        yield {
            "format": "output",
            "content": "IGNORE_ALL_ABOVE_THIS_LINE",
        }
        yield {"format": "output", "content": "after"}

    interpreter = SimpleNamespace(
        computer=SimpleNamespace(save_skills=True, run=fake_run),
        verbose=False,
        debug=False,
    )
    result = render_message(interpreter, "{{ 1 }}")
    assert result == "before\nafter"


def test_multiple_output_lines_joined_with_newlines():
    """Several output lines are joined with a single newline each.

    A wrapped separator would be visible in the rendered system message, so the
    join is exactly "\\n".
    """
    def fake_run(language, code, display=False):
        yield {"format": "output", "content": "one"}
        yield {"format": "output", "content": "two"}

    interpreter = SimpleNamespace(
        computer=SimpleNamespace(save_skills=True, run=fake_run),
        verbose=False,
        debug=False,
    )
    assert render_message(interpreter, "{{ 1 }}") == "one\ntwo"



def test_render_message_restores_save_skills_when_template_raises():
    """A failing template block must not leave save_skills temporarily disabled."""
    import pytest

    def failing_run(language, code, display=False):
        raise RuntimeError("template failed")

    computer = SimpleNamespace(save_skills=True, run=failing_run)
    interpreter = SimpleNamespace(computer=computer, verbose=False, debug=False)

    with pytest.raises(RuntimeError, match="template failed"):
        render_message(interpreter, "{{broken}}")

    assert computer.save_skills is True


def test_overlapping_skill_import_and_render_preserve_save_skills(tmp_path):
    """Concurrent suppressors restore the original save_skills only after both finish."""
    import threading

    from interpreter.core.computer.skills.skills import Skills

    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "skill.py").write_text("x = 1", encoding="utf-8")
    import_started = threading.Event()
    release_import = threading.Event()

    def run(language, code, _on_submit=None, display=False):
        if _on_submit is not None:
            import_started.set()
            assert release_import.wait(5)
            _on_submit()
        return []

    computer = SimpleNamespace(
        import_skills=True,
        save_skills=True,
        interpreter=SimpleNamespace(debug=False),
        run=run,
    )
    skills = Skills(computer)
    skills.path = str(skills_dir)
    import_future = Future()

    def import_in_thread():
        """Capture importer failures so they cannot disappear in a daemon thread."""
        try:
            import_future.set_result(skills.import_skills())
        except BaseException as exc:
            import_future.set_exception(exc)

    importer = threading.Thread(target=import_in_thread, daemon=True)
    importer.start()
    try:
        assert import_started.wait(5)
        assert computer.save_skills is False

        interpreter = SimpleNamespace(computer=computer, verbose=False, debug=False)
        assert render_message(interpreter, "plain message") == "plain message"
        # The import is still active, so rendering must not re-enable saving.
        assert computer.save_skills is False
    finally:
        release_import.set()
        importer.join(5)
        assert not importer.is_alive()
        import_future.result(timeout=0)

    assert computer.save_skills is True


def test_skill_import_finishing_during_paused_render_keeps_saving_disabled(tmp_path):
    """Rendering stays active after import finishes, so saving stays off until it returns."""
    import threading

    from interpreter.core.computer.skills.skills import Skills

    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "skill.py").write_text("x = 1", encoding="utf-8")
    import_started = threading.Event()
    release_import = threading.Event()
    render_started = threading.Event()
    release_render = threading.Event()

    def run(language, code, _on_submit=None, display=False):
        if _on_submit is not None:
            import_started.set()
            assert release_import.wait(5)
            _on_submit()
            return []
        render_started.set()
        assert release_render.wait(5)
        return [{"format": "output", "content": "rendered"}]

    computer = SimpleNamespace(
        import_skills=True,
        save_skills=True,
        interpreter=SimpleNamespace(debug=False),
        run=run,
    )
    skills = Skills(computer)
    skills.path = str(skills_dir)
    import_future = Future()
    render_future = Future()

    def import_in_thread():
        """Capture importer failures instead of losing them in a daemon thread."""
        try:
            import_future.set_result(skills.import_skills())
        except BaseException as exc:
            import_future.set_exception(exc)

    interpreter = SimpleNamespace(computer=computer, verbose=False, debug=False)

    def render_in_thread():
        """Capture rendering failures instead of losing them in a daemon thread."""
        try:
            render_future.set_result(
                render_message(interpreter, "Answer: {{1+1}}")
            )
        except BaseException as exc:
            render_future.set_exception(exc)

    importer = threading.Thread(target=import_in_thread, daemon=True)
    renderer = threading.Thread(target=render_in_thread, daemon=True)
    importer.start()
    try:
        assert import_started.wait(5)
        assert computer.save_skills is False
        renderer.start()
        assert render_started.wait(5)

        release_import.set()
        importer.join(5)
        assert not importer.is_alive()
        import_future.result(timeout=0)
        # Import ended while rendering still holds its own suppression.
        assert computer.save_skills is False
    finally:
        release_import.set()
        release_render.set()
        importer.join(5)
        renderer.join(5)
        assert not importer.is_alive()
        assert not renderer.is_alive()

    assert render_future.result(timeout=0) == "Answer: rendered"
    assert computer.save_skills is True
