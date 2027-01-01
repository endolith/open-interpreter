from interpreter.core.computer.terminal.languages.ruby import Ruby


def test_ruby_preprocess_code_wraps_in_begin_rescue():
    """Ruby code is wrapped in begin/rescue with active-line and end-of-execution markers."""
    ruby = Ruby()
    result = ruby.preprocess_code("puts 1")
    assert "begin" in result
    assert "##end_of_execution##" in result
    assert "##active_line1##" in result


def test_ruby_line_postprocessor_skips_echoed_code():
    """Accepted Ruby input queues its echoed line count for the reader to drop."""
    ruby = Ruby()
    code, echoed_lines = ruby.prepare_code("puts 1")
    assert "begin" in code
    assert echoed_lines > 0
    assert ruby.line_postprocessor("not echoed yet") == "not echoed yet"

    ruby._queue_echoed_input_lines(echoed_lines)
    for _ in range(echoed_lines):
        assert ruby.line_postprocessor("echoed code") is None
    assert ruby.line_postprocessor("real output") == "real output"


def test_ruby_rejected_submission_does_not_replace_the_active_echo_filter():
    """Preparing a rejected Ruby block must leave the running block's filter intact."""
    ruby = Ruby()
    ruby._queue_echoed_input_lines(2)

    class RejectingAdmission:
        def run_if_current(self, _callback):
            return False

    assert list(ruby.begin_run("puts 2", RejectingAdmission())) == []
    assert ruby.line_postprocessor("first echoed line") is None
    assert ruby.line_postprocessor("second echoed line") is None
    assert ruby.line_postprocessor("real output") == "real output"


def test_ruby_line_postprocessor_filters_nil():
    """Ruby line_postprocessor drops => nil result lines from output."""
    ruby = Ruby()
    ruby.code_line_count = 0
    assert ruby.line_postprocessor("=> nil") is None


def test_ruby_detect_active_line():
    """Ruby detect_active_line() parses ##active_lineN## markers and ignores plain text."""
    ruby = Ruby()
    assert ruby.detect_active_line("##active_line3##") == 3
    assert ruby.detect_active_line("hello") is None


def test_ruby_detect_end_of_execution():
    """Ruby detect_end_of_execution() recognizes end and error markers but not normal output."""
    ruby = Ruby()
    assert ruby.detect_end_of_execution("##end_of_execution##") is True
    assert ruby.detect_end_of_execution("##execution_error##") is True
    assert ruby.detect_end_of_execution("running") is False


def test_ruby_start_cmd_is_irb():
    """Ruby starts the irb REPL via ["irb"]."""
    assert Ruby().start_cmd == ["irb"]


def test_ruby_detect_end_of_execution_covers_error_marker():
    """The Ruby end detector treats both the end and error markers as completion.

    The rescue path emits ##execution_error## instead of ##end_of_execution##;
    the detector must accept either or errored scripts would never complete.
    """
    ruby = Ruby()
    assert ruby.detect_end_of_execution("##execution_error##") is True
    assert ruby.detect_end_of_execution("##end_of_execution##") is True


def test_ruby_line_postprocessor_consumes_exactly_the_code_line_count():
    """Each postprocess call decrements the echoed-input queue by exactly one."""
    ruby = Ruby()
    _, echoed_lines = ruby.prepare_code("puts 1")
    ruby._queue_echoed_input_lines(echoed_lines)

    remaining = list(ruby._echoed_input_state()[0])
    ruby.line_postprocessor("first")
    after_first = list(ruby._echoed_input_state()[0])
    ruby.line_postprocessor("second")
    after_second = list(ruby._echoed_input_state()[0])

    if remaining[0] > 2:
        assert after_first == [remaining[0] - 1, *remaining[1:]]
        assert after_second == [remaining[0] - 2, *remaining[1:]]
    elif remaining[0] == 2:
        assert after_first == remaining[1:]
        assert after_second == remaining[1:]
    else:
        assert after_first == remaining[1:]
        assert after_second == remaining[1:]


def test_ruby_subclass_preprocess_override_is_preserved(monkeypatch):
    """A Ruby subclass overriding only preprocess_code still transforms begin_run input."""
    class SubstitutingRuby(Ruby):
        def preprocess_code(self, code):
            return super().preprocess_code(code.replace("VALUE", "1"))

    lang = SubstitutingRuby()
    lang.process = object()
    seen = {}

    def capture(code, admission, *, echoed_line_count=None):
        seen["code"] = code
        seen["echoed"] = echoed_line_count
        return iter(())

    monkeypatch.setattr(lang, "_stream_processed_code", capture)
    assert list(lang.begin_run("puts VALUE", None)) == []
    assert "puts 1" in seen["code"]
    assert "VALUE" not in seen["code"]
    assert seen["echoed"] > 0


def test_ruby_instance_preprocess_override_is_preserved():
    """An instance-level preprocess_code override is used for Ruby submissions."""
    lang = Ruby()
    lang.preprocess_code = lambda code: f"instance:{code}"
    processed, echoed = lang._prepare_submission("x")
    assert processed == "instance:x"
    assert echoed == lang.echoed_input_line_count("instance:x")
