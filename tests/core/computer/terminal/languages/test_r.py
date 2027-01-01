from interpreter.core.computer.terminal.languages.r import R


def test_r_preprocess_code_wraps_in_trycatch():
    """R code is wrapped in tryCatch with active-line and end-of-execution markers."""
    r_lang = R()
    result = r_lang.preprocess_code("x <- 1")
    assert "tryCatch" in result
    assert "##end_of_execution##" in result
    assert "##active_line1##" in result


def test_r_line_postprocessor_skips_echoed_code():
    """Accepted R input queues its echoed line count for the reader to drop."""
    r_lang = R()
    code, echoed_lines = r_lang.prepare_code("x <- 1")
    assert code.startswith("\ntryCatch")
    assert echoed_lines > 0
    assert r_lang.line_postprocessor("not echoed yet") == "not echoed yet"

    r_lang._queue_echoed_input_lines(echoed_lines)
    for _ in range(echoed_lines):
        assert r_lang.line_postprocessor("echoed code") is None
    assert r_lang.line_postprocessor("real output") == "real output"


def test_r_rejected_submission_does_not_replace_the_active_echo_filter():
    """Preparing a rejected R block must leave the running block's filter intact."""
    class RejectingAdmission:
        def run_if_current(self, _callback):
            return False

    class PreparedR(R):
        def start_process(self):
            raise AssertionError("a rejected block must not start a process")

    prepared = PreparedR()
    prepared._queue_echoed_input_lines(2)
    assert list(prepared.begin_run("x <- 2", RejectingAdmission())) == []

    assert prepared.line_postprocessor("first echoed line") is None
    assert prepared.line_postprocessor("second echoed line") is None
    assert prepared.line_postprocessor("real output") == "real output"


def test_r_line_postprocessor_strips_string_output():
    """R line_postprocessor strips the [1] prefix and quotes from string output."""
    r_lang = R()
    r_lang.code_line_count = 0
    assert r_lang.line_postprocessor('[1] "hello"') == "hello"


def test_r_line_postprocessor_strips_numeric_prefix():
    """R line_postprocessor strips the [1] prefix from numeric output."""
    r_lang = R()
    r_lang.code_line_count = 0
    assert r_lang.line_postprocessor("[1] 42") == "42"


def test_r_line_postprocessor_filters_prompt_lines():
    """R line_postprocessor drops bare R prompt lines from output."""
    r_lang = R()
    r_lang.code_line_count = 0
    assert r_lang.line_postprocessor("> ") is None


def test_r_detect_active_line():
    """R detect_active_line() parses the line number from ##active_lineN## markers."""
    r_lang = R()
    assert r_lang.detect_active_line("##active_line2##") == 2


def test_r_detect_end_of_execution():
    """R detect_end_of_execution() recognizes end and error markers but not normal output."""
    r_lang = R()
    assert r_lang.detect_end_of_execution("##end_of_execution##") is True
    assert r_lang.detect_end_of_execution("##execution_error##") is True
    assert r_lang.detect_end_of_execution("still running") is False


def test_r_subclass_preprocess_override_is_preserved(monkeypatch):
    """A subclass overriding only preprocess_code still transforms begin_run input."""
    class SubstitutingR(R):
        def preprocess_code(self, code):
            return super().preprocess_code(code.replace("VALUE", "1"))

    lang = SubstitutingR()
    lang.process = object()
    seen = {}

    def capture(code, admission, *, echoed_line_count=None):
        seen["code"] = code
        seen["echoed"] = echoed_line_count
        return iter(())

    monkeypatch.setattr(lang, "_stream_processed_code", capture)
    assert list(lang.begin_run("print(VALUE)", None)) == []
    assert "print(1)" in seen["code"]
    assert "VALUE" not in seen["code"]
    assert seen["echoed"] > 0


def test_r_instance_preprocess_override_is_preserved():
    """An instance-level preprocess_code override is used for R submissions."""
    lang = R()
    lang.preprocess_code = lambda code: f"instance:{code}"
    processed, echoed = lang._prepare_submission("x")
    assert processed == "instance:x"
    assert echoed == lang.echoed_input_line_count("instance:x")
