import os
import pathlib
import platform
import tempfile
import shutil
import unittest
from io import StringIO
from unittest.mock import patch

from interpreter.core.terminal.base_language import format_execute_language_description
from interpreter.core.terminal.languages.bash import Bash
from interpreter.core.terminal.languages.cwd_tracking import CwdTrackingMixin
from interpreter.core.terminal.languages.jupyter_language import (
    JupyterLanguage,
    strip_redundant_imports,
    strip_redundant_definitions_and_assignments,
    _function_fingerprint,
)
from interpreter.core.terminal.languages.resolve_bash import resolve_bash_executable
from interpreter.core.terminal.languages.applescript import AppleScript
from interpreter.core.terminal.languages.java import preprocess_java
from interpreter.core.terminal.languages.javascript import preprocess_javascript
from interpreter.core.terminal.languages.powershell import PowerShell, has_multiline_constructs
from interpreter.core.terminal.languages.r import R
from interpreter.core.terminal.languages.ruby import Ruby
from interpreter.core.terminal.languages.resolve_powershell import (
    powershell_startup_args,
    resolve_powershell_executable,
)
from interpreter.core.terminal.terminal import (
    _default_terminal_languages,
    _sync_active_line_detection_env,
)


class _StubCwdShell(CwdTrackingMixin):
    """CwdTrackingMixin without launching a real shell, for config-specific tests."""

    def __init__(self, **config):
        CwdTrackingMixin.__init__(self)
        for key, value in config.items():
            setattr(self, key, value)

    def _cwd_marker_echo(self):
        return ""


class _FakeSubprocess:
    """Duck-types SubprocessLanguage's init contract for mixin MRO tests."""

    def __init__(self):
        self.process = None
        self.start_cmd = []
        self.output_queue = []
        self.done = None


class _MixTest(CwdTrackingMixin, _FakeSubprocess):
    """Mirrors the Bash(CwdTrackingMixin, SubprocessLanguage) MRO."""

    def __init__(self):
        CwdTrackingMixin.__init__(self)
        _FakeSubprocess.__init__(self)


class TestTerminalLanguages(unittest.TestCase):
    def test_shell_language_removed(self):
        names = {lang.name.lower() for lang in _default_terminal_languages()}
        self.assertNotIn("shell", names)
        self.assertIn("bash", names)
        self.assertIn("perl", names)
        self.assertIn("augeas", names)
        if platform.system() == "Windows":
            self.assertIn("cmd", names)
        else:
            self.assertNotIn("cmd", names)

    def test_powershell_startup_args_loads_profile_with_process_bypass(self):
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop("INTERPRETER_POWERSHELL_NO_PROFILE", None)
            args = powershell_startup_args()
        self.assertIn("-NoLogo", args)
        self.assertIn("-ExecutionPolicy", args)
        self.assertEqual(args[args.index("-ExecutionPolicy") + 1], "Bypass")
        self.assertNotIn("-NoProfile", args)

    def test_powershell_startup_args_no_profile_env(self):
        with patch.dict("os.environ", {"INTERPRETER_POWERSHELL_NO_PROFILE": "1"}):
            args = powershell_startup_args()
        self.assertIn("-NoProfile", args)

    def test_sync_active_line_detection_env_follows_highlight_active_line(self):
        class FakeInterpreter:
            highlight_active_line = False

        _sync_active_line_detection_env(FakeInterpreter())
        self.assertEqual(os.environ["INTERPRETER_ACTIVE_LINE_DETECTION"], "false")

        FakeInterpreter.highlight_active_line = True
        _sync_active_line_detection_env(FakeInterpreter())
        self.assertEqual(os.environ["INTERPRETER_ACTIVE_LINE_DETECTION"], "true")

    def test_has_multiline_constructs_detects_hash_and_blocks(self):
        # Hash literal — the construct that caused the original parse error
        self.assertTrue(has_multiline_constructs("$h = @{\n    key = 'value'\n}"))
        # Script block / if / try bodies
        self.assertTrue(has_multiline_constructs("if ($x) {\n    Write-Host $x\n}"))
        self.assertTrue(has_multiline_constructs("try {\n    $x\n} catch {}"))
        # Pipeline continuation
        self.assertTrue(has_multiline_constructs("Get-Process |\n    Sort-Object CPU"))
        # Backtick continuation
        self.assertTrue(has_multiline_constructs("Get-Process `\n    -Name notepad"))
        # Here-string
        self.assertTrue(has_multiline_constructs('@"\nhello\n"@'))
        # Single-line code is not multiline
        self.assertFalse(has_multiline_constructs('$x = "hello"; Write-Host $x'))
        self.assertFalse(has_multiline_constructs("Get-Process"))

    @unittest.skipUnless(
        shutil.which("pwsh"), "pwsh not installed; PowerShell coverage needs it"
    )
    def test_powershell_line_postprocessor_filters_prompt_and_continuation(self):
        ps = PowerShell()
        # PS prompt lines are suppressed (with and without conda prefix)
        self.assertIsNone(ps.line_postprocessor("PS C:\\Users\\user> "))
        self.assertIsNone(ps.line_postprocessor("(base) PS C:\\Users\\user> try {"))
        self.assertIsNone(ps.line_postprocessor("PS D:\\work> "))
        # Continuation-prompt echo lines are suppressed
        self.assertIsNone(ps.line_postprocessor(">>"))
        self.assertIsNone(ps.line_postprocessor(">>     $ErrorActionPreference = 'Stop'"))
        self.assertIsNone(ps.line_postprocessor(">> Write-Host hello"))
        # Real output is kept
        self.assertEqual(
            ps.line_postprocessor("Hello from PowerShell!"), "Hello from PowerShell!"
        )
        self.assertEqual(ps.line_postprocessor("True"), "True")
        self.assertEqual(ps.line_postprocessor("42"), "42")
        # "PS C:\" embedded mid-line (not a prompt) is NOT filtered
        self.assertEqual(
            ps.line_postprocessor("Path is PS C:\\Users\\foo"),
            "Path is PS C:\\Users\\foo",
        )

    def test_active_line_injection_disabled_when_env_false(self):
        """All language preprocessors respect INTERPRETER_ACTIVE_LINE_DETECTION=false."""
        with patch.dict("os.environ", {"INTERPRETER_ACTIVE_LINE_DETECTION": "false"}):
            # JavaScript
            js = preprocess_javascript("let x = 1;")
            self.assertNotIn("##active_line", js)

            # Ruby
            ruby = Ruby()
            rb = ruby.preprocess_code("x = 1")
            self.assertNotIn("##active_line", rb)

            # R
            r = R()
            rcode = r.preprocess_code("x <- 1")
            self.assertNotIn("##active_line", rcode)

            # Java (markers go inside the class body — just check raw preprocessor)
            java = preprocess_java("System.out.println(1);")
            self.assertNotIn("##active_line", java)

            # AppleScript
            aps = AppleScript()
            result = aps.add_active_line_indicators("do shell script \"echo hi\"")
            self.assertNotIn("##active_line", result)

    @unittest.skipUnless(
        shutil.which("pwsh"), "pwsh not installed; PowerShell coverage needs it"
    )
    def test_powershell_active_line_injection_disabled_when_env_false(self):
        """PowerShell respects INTERPRETER_ACTIVE_LINE_DETECTION=false.

        Split out of the multi-language test above because constructing
        PowerShell resolves the executable and raises when pwsh is absent. The
        rest of that test covers languages needing no external binary, so
        skipping it wholesale would lose their coverage on every machine without
        PowerShell.
        """
        with patch.dict("os.environ", {"INTERPRETER_ACTIVE_LINE_DETECTION": "false"}):
            ps = PowerShell()
            self.assertNotIn("##active_line", ps.preprocess_code("Write-Host 1"))

    def test_active_line_injection_present_when_env_true(self):
        """All language preprocessors inject markers when INTERPRETER_ACTIVE_LINE_DETECTION=true."""
        with patch.dict("os.environ", {"INTERPRETER_ACTIVE_LINE_DETECTION": "true"}):
            # JavaScript (only injected for single-line / non-multiline)
            js = preprocess_javascript("let x = 1;")
            self.assertIn("##active_line", js)

            # Ruby
            ruby = Ruby()
            rb = ruby.preprocess_code("x = 1")
            self.assertIn("##active_line", rb)

            # R
            r = R()
            rcode = r.preprocess_code("x <- 1")
            self.assertIn("##active_line", rcode)

            # Java
            java = preprocess_java("System.out.println(1);")
            self.assertIn("##active_line", java)

            # AppleScript
            aps = AppleScript()
            result = aps.add_active_line_indicators("do shell script \"echo hi\"")
            self.assertIn("##active_line", result)

    @unittest.skipUnless(
        shutil.which("pwsh"), "pwsh not installed; PowerShell coverage needs it"
    )
    def test_powershell_active_line_injection_present_when_env_true(self):
        """PowerShell injects markers for single-line code when detection is on.

        Split out for the same reason as the sibling test above. The code is
        single-line with no multiline constructs, which is the case where markers
        are injected; a hash literal or script block deliberately skips them to
        avoid a parse error.
        """
        with patch.dict("os.environ", {"INTERPRETER_ACTIVE_LINE_DETECTION": "true"}):
            ps = PowerShell()
            self.assertIn("##active_line", ps.preprocess_code("Write-Host 1"))

    def test_active_line_detection_only_accepts_numeric_markers(self):
        """Numeric markers are detected, while literal placeholders in output are ignored."""
        bash = Bash()

        self.assertEqual(bash.detect_active_line("prefix ##active_line12## suffix"), 12)
        self.assertIsNone(bash.detect_active_line("docs: ##active_lineN##"))
        self.assertIsNone(bash.detect_active_line("##active_line##"))

    def test_stream_reader_survives_literal_active_line_text(self):
        """A literal ##active_lineN## in command output must not kill the stream reader."""
        bash = Bash()
        stream = StringIO(
            "##active_line1##\n"
            "documentation: ##active_lineN## is a placeholder\n"
            "##end_of_execution##\n"
        )

        with patch.dict("os.environ", {"INTERPRETER_ACTIVE_LINE_DETECTION": "true"}):
            bash.handle_stream_output(stream, False)

        chunks = []
        while not bash.output_queue.empty():
            chunks.append(bash.output_queue.get_nowait())
        self.assertTrue(bash.done.is_set())
        self.assertIn(
            {"type": "console", "format": "active_line", "content": 1}, chunks
        )
        self.assertIn(
            {
                "type": "console",
                "format": "output",
                "content": "documentation: ##active_lineN## is a placeholder\n",
            },
            chunks,
        )

    def test_bash_resolve_bash_executable(self):
        """resolve_bash_executable must accept `bash.EXE` from `shutil.which` on Windows."""
        path = resolve_bash_executable()
        self.assertTrue(path.lower().endswith(("bash", "bash.exe")))

    def test_bash_init_initializes_subprocess_state(self):
        """Bash() must set the SubprocessLanguage attributes run() relies on (process, start_cmd, output_queue, done)."""
        bash = Bash()
        self.assertIsNone(bash.process)
        self.assertIsNotNone(bash.output_queue)
        self.assertIsNotNone(bash.done)
        self.assertTrue(bash.start_cmd)

    def test_mixin_mro_initializes_both_parents(self):
        """A CwdTrackingMixin+SubprocessLanguage MRO must run SubprocessLanguage.__init__ (regression: super() skipped it)."""
        mix = _MixTest()
        self.assertEqual(mix.cwd, os.getcwd())
        self.assertIsNone(mix.process)
        self.assertEqual(mix.start_cmd, [])

    def test_get_language_rejects_aliases(self):
        from interpreter import interpreter

        terminal = interpreter.terminal
        self.assertIsNotNone(terminal.get_language("bash"))
        self.assertIsNone(terminal.get_language("sh"))
        self.assertIsNone(terminal.get_language("py"))

    @unittest.skipUnless(platform.system() != "Windows", "Unix only")
    def test_powershell_fails_without_pwsh(self):
        with patch(
            "interpreter.core.terminal.languages.resolve_powershell.shutil.which",
            return_value=None,
        ):
            with self.assertRaises(FileNotFoundError) as ctx:
                resolve_powershell_executable()
            self.assertNotIn("bash", str(ctx.exception).lower())

    def test_format_execute_language_description_includes_notes(self):
        desc = format_execute_language_description(_default_terminal_languages())
        self.assertIn("bash", desc)
        self.assertIn("Language notes:", desc)
        self.assertIn("GNU bash", desc)
        if platform.system() == "Windows":
            self.assertIn("cmd", desc)
            self.assertIn("cmd.exe", desc)

    def test_shell_hints_recommend_one_command_per_line(self):
        """Shell hints must steer the model to one command per line for readability."""
        desc = format_execute_language_description(_default_terminal_languages())
        self.assertIn("One command per line", desc)

    def test_strip_redundant_imports_removes_plain_import_when_already_imported(self):
        """A top-level `import os` is dropped when `os` is already bound in the kernel namespace."""
        stripped, removed = strip_redundant_imports("import os\nos.getcwd()", {"os"})
        self.assertEqual(stripped, "os.getcwd()")
        self.assertEqual(removed, ["os"])

    def test_strip_redundant_imports_keeps_first_import(self):
        """The first `import os` is kept when `os` isn't tracked yet — stripping would break it."""
        code = "import os\nos.getcwd()"
        stripped, removed = strip_redundant_imports(code, set())
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_multiple_names_all_redundant(self):
        """A multi-name import line is dropped only when every name is allowlisted and already imported."""
        stripped, removed = strip_redundant_imports("import os, sys", {"os", "sys"})
        self.assertEqual(stripped, "")
        self.assertEqual(sorted(removed), ["os", "sys"])
        stripped, removed = strip_redundant_imports("import os, numpy", {"os", "sys"})
        self.assertEqual(stripped, "import os, numpy")
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_leaves_non_allowlisted_modules(self):
        """Imports with side effects (matplotlib) are never stripped even if already imported."""
        code = "import matplotlib.pyplot as plt\nimport matplotlib"
        stripped, removed = strip_redundant_imports(code, {"matplotlib"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_keeps_aliased_third_party_imports(self):
        """The universal aliased imports (numpy/pandas) are not stripped — they have aliases."""
        code = "import numpy as np\nimport pandas as pd"
        stripped, removed = strip_redundant_imports(code, {"numpy", "pandas"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_strips_common_boilerplate(self):
        """Common side-effect-free boilerplate (re, json, requests) is stripped when already imported."""
        stripped, removed = strip_redundant_imports(
            "import re\nimport json\nimport requests", {"re", "json", "requests"}
        )
        self.assertEqual(stripped, "")
        self.assertEqual(sorted(removed), ["json", "re", "requests"])

    def test_strip_redundant_imports_keeps_non_allowlisted_plain_import(self):
        """A plain import of a non-allowlisted module is kept even if already imported."""
        code = "import plotly"
        stripped, removed = strip_redundant_imports(code, {"plotly"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_leaves_alias_dotted_and_from_imports(self):
        """Aliased, dotted and `from ... import` lines are never stripped — removing them could break the code."""
        code = "import os as o\nimport os.path\nfrom os import getcwd"
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_ignores_indented_scoped_imports(self):
        """An `import` inside a function body (indented) is not stripped even if the module is imported."""
        code = "def f():\n    import os\n    return os.getcwd()"
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_handles_trailing_comments(self):
        """A comment after the import doesn't prevent stripping the redundant plain import."""
        stripped, removed = strip_redundant_imports("import os  # needed", {"os"})
        self.assertEqual(stripped, "")
        self.assertEqual(removed, ["os"])

    def test_strip_redundant_imports_keeps_import_after_statement(self):
        """An import below an executable statement is never stripped — `os = "string"` would be re-bound by the stripped import (regression)."""
        code = 'os = "string"\nimport os\nos.something()'
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_strips_leading_import_after_comment(self):
        """Comments/blank lines may precede the leading import block, which is still stripped."""
        code = "# first\n# second\n\nimport os\nos.getcwd()"
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, "# first\n# second\n\nos.getcwd()")
        self.assertEqual(removed, ["os"])

    def test_strip_redundant_imports_keeps_middle_import_after_statement_and_comment(self):
        """An import following a statement (even past a comment) is kept — only the leading block is eligible."""
        code = "x = 1\n# note\nimport os\nos.getcwd()"
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_shebang_counts_as_leading_comment(self):
        """A shebang is comment-like, so an import below it is still in the leading block and stripped."""
        code = "#!/usr/bin/env python\nimport os\nos.getcwd()"
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, "#!/usr/bin/env python\nos.getcwd()")
        self.assertEqual(removed, ["os"])

    def test_strip_redundant_imports_future_import_stays_in_leading_block(self):
        """A `from __future__ import` is import-like, so a later plain import is still leading and stripped."""
        code = "from __future__ import annotations\nimport os\nx: int = 1"
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, "from __future__ import annotations\nx: int = 1")
        self.assertEqual(removed, ["os"])

    def test_strip_redundant_imports_keeps_import_after_code_block(self):
        """An import below a suite (`if True: pass`) is not in the leading block and is kept."""
        code = "if True:\n    pass\n\nimport os\nos.getcwd()"
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_keeps_import_inside_triple_quote_string(self):
        """An `import` that only appears inside a string literal must never be touched."""
        code = 's = """\nimport os\n"""\nprint(s)'
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_keeps_docstring_then_import(self):
        """A module docstring is an expression statement, so an import below it is kept."""
        code = '"""doc"""\nimport os\nos.getcwd()'
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_keeps_trailing_comma_import(self):
        """`import os,` is malformed Python — never stripped, never crashes the stripper."""
        code = "import os,\nprint(1)"
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_is_case_sensitive(self):
        """`import OS` binds a different name than `os` — never stripped for tracked `os`."""
        stripped, removed = strip_redundant_imports("import OS\nprint(1)", {"os"})
        self.assertEqual(stripped, "import OS\nprint(1)")
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_strips_tab_separated_import(self):
        """`import\tos` is valid Python and, being allowlisted and imported, is stripped."""
        stripped, removed = strip_redundant_imports("import\tos\nprint(1)", {"os"})
        self.assertEqual(stripped, "print(1)")
        self.assertEqual(removed, ["os"])

    def test_strip_redundant_imports_keeps_parenthesized_multiline_import(self):
        """Parenthesized multi-line `import (...)` syntax is never matched by the line regex and is kept."""
        code = "import (\n    os,\n    sys,\n)\nprint(1)"
        stripped, removed = strip_redundant_imports(code, {"os", "sys"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_strip_redundant_imports_mixed_redundant_and_nonredundant_leading(self):
        """In a mixed leading block only the truly redundant plain import is dropped."""
        code = "import os\nimport numpy as np\nimport os.path\nprint(1)"
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(
            stripped, "import numpy as np\nimport os.path\nprint(1)"
        )
        self.assertEqual(removed, ["os"])

    def test_strip_redundant_imports_keeps_try_except_import(self):
        """`import` inside a try/except is guarded, hence never stripped."""
        code = "try:\n    import os\nexcept ImportError:\n    pass"
        stripped, removed = strip_redundant_imports(code, {"os"})
        self.assertEqual(stripped, code)
        self.assertEqual(removed, [])

    def test_jupyter_strip_boilerplate_returns_stripped_code_and_notice(self):
        """strip_boilerplate returns the code minus redundant imports plus a short notice."""
        jl = object.__new__(JupyterLanguage)  # skip kernel startup
        jl.imported_modules = {"os", "sys"}
        stripped, notice = jl.strip_boilerplate("import os\nimport sys\nos.getcwd()")
        self.assertNotIn("import os", stripped)
        self.assertNotIn("import sys", stripped)
        self.assertEqual(
            notice, "Removed redundant imports os, sys (already imported)."
        )
        self.assertEqual(jl.imported_modules, {"os", "sys"})

    def test_jupyter_strip_boilerplate_does_not_strip_unreported_import(self):
        """A module not reported by the kernel state is never stripped (regression: `import time` was stripped before it ever ran)."""
        jl = object.__new__(JupyterLanguage)  # skip kernel startup
        jl.imported_modules = {"os"}
        code = "import time\nprint(time.strftime('%H:%M:%S'))"
        stripped, notice = jl.strip_boilerplate(code)
        self.assertEqual(stripped, code)
        self.assertIsNone(notice)
        self.assertEqual(jl.imported_modules, {"os"})

    def test_jupyter_strip_boilerplate_does_not_learn_from_unstripped_code(self):
        """strip_boilerplate must not optimistically record imports from the code it strips — only the kernel's REPL-state line is authoritative (regression: a second call in the same run then stripped the import before it executed)."""
        jl = object.__new__(JupyterLanguage)  # skip kernel startup
        jl.imported_modules = {"os"}
        code = "import random\nprint(random.randint(1, 5))"
        first, _ = jl.strip_boilerplate(code)
        second, second_notice = jl.strip_boilerplate(first)
        self.assertEqual(second, code)  # still not stripped on the second (preprocess) call
        self.assertIsNone(second_notice)
        self.assertEqual(jl.imported_modules, {"os"})

    def test_jupyter_strip_boilerplate_no_notice_when_nothing_stripped(self):
        """strip_boilerplate returns (code, None) when no import is redundant."""
        jl = object.__new__(JupyterLanguage)  # skip kernel startup
        jl.imported_modules = {"os"}
        stripped, notice = jl.strip_boilerplate("import numpy as np\nnp.zeros(1)")
        self.assertEqual(stripped, "import numpy as np\nnp.zeros(1)")
        self.assertIsNone(notice)

    def test_jupyter_strip_boilerplate_is_idempotent(self):
        """Running strip_boilerplate twice yields the same result both times."""
        jl = object.__new__(JupyterLanguage)  # skip kernel startup
        jl.imported_modules = {"os"}
        first, _ = jl.strip_boilerplate("import os\nos.getcwd()")
        second, second_notice = jl.strip_boilerplate(first)
        self.assertEqual(second, first)
        self.assertIsNone(second_notice)

    def test_jupyter_strip_boilerplate_respects_gate(self):
        """strip_redundant_code=false disables ALL python stripping (imports, defs, scalars)."""
        import ast
        import hashlib

        jl = object.__new__(JupyterLanguage)
        jl.imported_modules = {"os"}
        jl.function_fingerprints = {
            "f": hashlib.sha1(
                ast.dump(ast.parse("def f(): return 1").body[0]).encode()
            ).hexdigest()
        }
        jl.variable_fingerprints = {"n": hashlib.sha1(repr(5).encode()).hexdigest()}
        jl.interpreter = type(
            "I", (), {"strip_redundant_code": False}
        )()
        code = "import os\ndef f(): return 1\nn = 5\nos.getcwd()"
        stripped, notice = jl.strip_boilerplate(code)
        self.assertEqual(stripped, code)
        self.assertIsNone(notice)

    def test_jupyter_language_source_has_no_invalid_escapes(self):
        """Compiling jupyter_language.py must not emit SyntaxWarning (regression: the active_line regex nested in the state_code triple-quoted string used single backslashes, warning on every import)."""
        import pathlib
        import warnings

        import interpreter.core.terminal.languages.jupyter_language as mod

        src = pathlib.Path(mod.__file__).read_text(encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            compile(src, mod.__file__, "exec")

    def test_jupyter_state_code_embeds_working_active_line_regex(self):
        """The kernel state snippet must carry the single-backslash active_line regex and strip marker lines (guards the double-escaping of the nested string)."""
        import re

        jl = object.__new__(JupyterLanguage)  # skip kernel startup
        captured = {}

        def fake_execute(code, message_queue):
            captured["code"] = code

        jl._execute_code = fake_execute
        jl._capture_output = lambda message_queue: iter([])
        list(jl._get_active_state())
        state_code = captured["code"]
        self.assertIn(r'''r"^\s*print\('##active_line\d+##'\)\s*$"''', state_code)
        compile(state_code, "<oi_state>", "exec")
        marker_regex = re.compile(r"^\s*print\('##active_line\d+##'\)\s*$", flags=re.M)
        src = "def f():\n    print('##active_line12##')\n    return 1"
        self.assertEqual(marker_regex.sub("", src), "def f():\n\n    return 1")

    def test_bash_cd_strip_respects_gate(self):
        """strip_redundant_code=false disables the bash redundant-cd strip, even at run time (preprocess)."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        bash.interpreter = type("I", (), {"strip_redundant_code": False})()
        code = "cd /home/user/project\nls"
        self.assertEqual(bash._strip_redundant_cd(code, track=False), code)
        self.assertEqual(bash._strip_redundant_cd(code, track=True), code)
        self.assertIsNone(bash._pending_notice)

    def test_bash_redundant_cd_stripped(self):
        """A standalone `cd` to the tracked working directory is removed."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(
            bash._strip_redundant_cd("cd /home/user/project\nls"), "ls"
        )

    def test_bash_cd_pwd_and_dot_not_stripped(self):
        """`cd .` is a no-op spelling LLMs don't emit — it's left alone; `cd $PWD` is stripped."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(bash._strip_redundant_cd("cd .\nls"), "cd .\nls")
        self.assertEqual(bash._strip_redundant_cd("cd $PWD\nls"), "ls")
        self.assertEqual(bash._strip_redundant_cd('cd "$PWD"\nls'), "ls")

    def test_bash_redundant_cd_in_compound_chain_stripped(self):
        """A redundant `cd X` chained with `&&`, `;` or `&` is stripped, keeping the rest of the line."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(
            bash._strip_redundant_cd("cd /home/user/project && ls"), "ls"
        )
        self.assertEqual(
            bash._strip_redundant_cd("cd /home/user/project; ls -la"), "ls -la"
        )
        self.assertEqual(
            bash._strip_redundant_cd(
                "cd /home/user/project & do something | something else"
            ),
            "do something | something else",
        )

    def test_bash_cd_dot_in_compound_chain_kept(self):
        """A `cd .` even when chained is left alone — we only strip what LLMs actually emit."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(
            bash._strip_redundant_cd("cd . && ls"), "cd . && ls"
        )

    def test_bash_cd_to_other_existing_directory_kept_and_tracked(self):
        """A `cd` to a different existing directory is kept and updates the tracked cwd."""
        with tempfile.TemporaryDirectory() as d:
            bash = Bash()
            bash.cwd = "/home/user/project"
            # Spelled the way a model must spell a native path for bash: quoted,
            # with forward slashes. Unquoted `C:\Users\...` is all escape
            # sequences to bash, which strips the backslashes and fails to cd.
            target = pathlib.Path(d).as_posix()
            result = bash._strip_redundant_cd(f'cd "{target}"\npwd')
            self.assertEqual(result, f'cd "{target}"\npwd')
            self.assertEqual(bash.cwd, d)

    def test_bash_tracking_stores_the_spelling_it_was_given(self):
        """Tracking keeps the target as spelled; only the redundancy check folds case.

        Regression: the tracked cwd was stored normcased, so on Windows it
        held a folded `c:\\users\\...` path. The shell's `pwd` echo re-syncs it
        after each block, so this was a latent mismatch rather than a visible
        one; the stored value should not disagree with the spelling it was
        given in the meantime. normcase lowercases only on Windows, so the
        comparison is stubbed here to make the storage rule observable on
        every platform.
        """
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "MixedCase")
            os.mkdir(sub)
            bash = Bash()
            bash.cwd = d
            target = pathlib.Path(sub).as_posix()
            with patch(
                "interpreter.core.terminal.languages.cwd_tracking.os.path.normcase",
                side_effect=lambda path: path.lower(),
            ):
                result = bash._strip_redundant_cd(f'cd "{target}" && ls')
            self.assertEqual(result, f'cd "{target}" && ls')
            self.assertEqual(bash.cwd, sub)

    def test_bash_cd_to_nonexistent_directory_kept_and_not_tracked(self):
        """A `cd` to a directory that doesn't exist is kept and doesn't change tracking."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        result = bash._strip_redundant_cd("cd /nonexistent_oi_xyz_dir\nls")
        self.assertEqual(result, "cd /nonexistent_oi_xyz_dir\nls")
        self.assertEqual(bash.cwd, "/home/user/project")

    def test_bash_compound_and_cd_dash_kept(self):
        """`cd X || fallback` chains and `cd -` are kept and don't change tracking."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        code = "cd /home/user/project || echo fail\ncd -\nls"
        self.assertEqual(bash._strip_redundant_cd(code), code)
        self.assertEqual(bash.cwd, "/home/user/project")

    def test_bash_relative_cd_kept_and_absolute_to_same_place_stripped(self):
        """Relative `cd`s resolve against the tracked cwd; a no-op cd to the same place is stripped."""
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "sub")
            os.mkdir(sub)
            bash = Bash()
            bash.cwd = d
            self.assertEqual(bash._strip_redundant_cd("cd sub\nls"), "cd sub\nls")
            self.assertEqual(bash.cwd, sub)
            target = pathlib.Path(sub).as_posix()
            self.assertEqual(bash._strip_redundant_cd(f'cd "{target}"\nls'), "ls")

    def test_bash_quoted_redundant_cd_in_chain_stripped(self):
        """A quoted redundant target (`cd "/path" && cmd`) is stripped like an unquoted one."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(
            bash._strip_redundant_cd('cd "/home/user/project" && ls'), "ls"
        )

    def test_bash_dangling_chain_stripped_and_noticed(self):
        """`cd X &&` with nothing after (a syntax error) is dropped and still counted in the notice."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(bash._strip_redundant_cd("cd /home/user/project &&"), "")
        self.assertEqual(
            bash._pending_notice,
            "Removed redundant cd /home/user/project (already in that directory).",
        )

    def test_bash_dangling_chain_consumed_by_next_line(self):
        """`cd X &&` followed by a real command on the next line keeps that command."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        result = bash._strip_redundant_cd("cd /home/user/project &&\nls")
        self.assertEqual(result, "ls")

    def test_bash_trailing_semicolon_cd_stripped(self):
        """`cd X;` (semicolon, nothing after) is dropped like the standalone form."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(bash._strip_redundant_cd("cd /home/user/project;"), "")

    def test_bash_no_space_chain_operators_stripped(self):
        """Chain operators without surrounding spaces (`cd X&&ls`, `cd X;ls`, `cd X&ls`) are handled."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(
            bash._strip_redundant_cd("cd /home/user/project&&ls"), "ls"
        )
        self.assertEqual(
            bash._strip_redundant_cd("cd /home/user/project;ls"), "ls"
        )
        self.assertEqual(
            bash._strip_redundant_cd("cd /home/user/project&ls"), "ls"
        )

    def test_bash_bare_cd_kept(self):
        """A bare `cd` (no target) goes to $HOME — kept, since we can't verify it's redundant."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(bash._strip_redundant_cd("cd\nls"), "cd\nls")

    def test_bash_cd_with_pipe_or_redirect_kept(self):
        """A `cd` piped or redirected is not a directory-change command and is kept whole."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(
            bash._strip_redundant_cd("cd /home/user/project | wc"),
            "cd /home/user/project | wc",
        )
        self.assertEqual(
            bash._strip_redundant_cd("cd /home/user/project 2>/dev/null"),
            "cd /home/user/project 2>/dev/null",
        )

    def test_bash_cd_unclosed_quote_kept(self):
        """An unterminated quoted target can't be parsed — the line is kept untouched."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(
            bash._strip_redundant_cd("cd '/home/user/project"), "cd '/home/user/project"
        )

    def test_bash_double_redundant_cd_both_stripped(self):
        """A standalone and a chained redundant cd to the same dir are both removed."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        result = bash._strip_redundant_cd(
            "cd /home/user/project\ncd /home/user/project && ls"
        )
        self.assertEqual(result, "ls")

    def test_bash_redundant_cd_before_real_cd_keeps_real_cd(self):
        """Only the redundant cd is dropped; a later real `cd` is kept and tracked."""
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "sub")
            os.mkdir(sub)
            bash = Bash()
            bash.cwd = d
            d_target = pathlib.Path(d).as_posix()
            sub_target = pathlib.Path(sub).as_posix()
            result = bash._strip_redundant_cd(
                f'cd "{d_target}" && cd "{sub_target}" && ls'
            )
            self.assertEqual(result, f'cd "{sub_target}" && ls')
            self.assertEqual(bash.cwd, sub)

    def test_bash_cd_target_with_trailing_slash_stripped(self):
        """A redundant target spelled with a trailing slash still resolves to the cwd and is stripped."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(
            bash._strip_redundant_cd("cd /home/user/project/ && ls"), "ls"
        )

    def test_bash_cd_env_var_target_kept(self):
        """An env-var target (`cd $HOME`) is not mistaken for the cwd when it differs."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        self.assertEqual(
            bash._strip_redundant_cd("cd $HOME && ls"), "cd $HOME && ls"
        )

    def test_powershell_redundant_cd_stripped_with_aliases_and_case_insensitivity(self):
        """PowerShell strips `cd`/`Set-Location`/`sl` to the current dir, case-insensitively, even when chained."""
        ps = _StubCwdShell(cd_commands=("cd", "Set-Location", "sl"), cd_ignore_case=True)
        ps.cwd = "/home/user/project"
        self.assertEqual(
            ps._strip_redundant_cd("cd /home/user/project; Get-ChildItem"),
            "Get-ChildItem",
        )
        self.assertEqual(
            ps._strip_redundant_cd("Set-Location /home/user/project && dir"),
            "dir",
        )
        self.assertEqual(
            ps._strip_redundant_cd("SL /home/user/project & dir"), "dir"
        )
        self.assertEqual(
            ps._strip_redundant_cd("CD /home/user/project; dir"), "dir"
        )

    def test_powershell_redundant_cd_to_other_dir_kept(self):
        """A PowerShell cd to a different existing directory is kept."""
        with tempfile.TemporaryDirectory() as d:
            ps = _StubCwdShell(cd_commands=("cd", "Set-Location", "sl"), cd_ignore_case=True)
            ps.cwd = "/home/user/project"
            result = ps._strip_redundant_cd(f"cd {d}; dir")
            self.assertEqual(result, f"cd {d}; dir")

    def test_cmd_redundant_cd_stripped_with_drive_flag(self):
        """cmd strips `cd /d` and plain `cd` to the current dir even when chained with `&`/`&&`."""
        cmd = _StubCwdShell(cd_option_prefixes=("/d",), cd_chain_operators=("&&", "&"))
        cmd.cwd = "/home/user/project"
        self.assertEqual(
            cmd._strip_redundant_cd("cd /d /home/user/project & dir"), "dir"
        )
        self.assertEqual(
            cmd._strip_redundant_cd("cd /home/user/project && dir"), "dir"
        )

    def test_cmd_cd_percent_cd_and_semicolon_handling(self):
        """cmd treats `%CD%` as the current dir; `;` is not a cmd separator so `cd X; ls` is kept whole."""
        cmd = _StubCwdShell(cd_option_prefixes=("/d",), cd_chain_operators=("&&", "&"))
        cmd.cwd = "/home/user/project"
        self.assertEqual(cmd._strip_redundant_cd("cd %CD% && dir"), "dir")
        self.assertEqual(
            cmd._strip_redundant_cd("cd /home/user/project; dir"),
            "cd /home/user/project; dir",
        )

    def test_cwd_marker_filter_works_on_all_shell_configs(self):
        """The `##oi_cwd##` marker is filtered and updates cwd for any shell config."""
        from interpreter.core.terminal.languages.cwd_tracking import _CWD_MARKER

        ps = _StubCwdShell(cd_commands=("cd", "Set-Location", "sl"), cd_ignore_case=True)
        self.assertIsNone(ps.line_postprocessor(f"{_CWD_MARKER}/new/dir"))
        self.assertEqual(ps.cwd, "/new/dir")

        cmd = _StubCwdShell(cd_option_prefixes=("/d",), cd_chain_operators=("&&", "&"))
        self.assertIsNone(cmd.line_postprocessor(f"{_CWD_MARKER}C:\\new\\dir"))
        self.assertEqual(cmd.cwd, "C:\\new\\dir")

    def test_cwd_marker_filter_handles_marker_glued_to_output(self):
        """A command whose output lacks a trailing newline puts the marker mid-line.

        This is the leak that motivated the marker not being anchored: the shell
        writes the marker echo starting wherever it happens to be, which is
        mid-line when the previous output had no newline. The output before the
        marker must survive, and the marker plus path must not.
        """
        from interpreter.core.terminal.languages.cwd_tracking import _CWD_MARKER

        stub = _StubCwdShell()
        line = f"no trailing newline{_CWD_MARKER}/new/dir\n"
        self.assertEqual(stub.line_postprocessor(line), "no trailing newline")
        self.assertEqual(stub.cwd, "/new/dir")

    def test_bash_sets_cd_removal_notice(self):
        """Removing a redundant cd sets _pending_notice naming the target directory."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        result = bash._strip_redundant_cd("cd /home/user/project && ls")
        self.assertEqual(result, "ls")
        self.assertEqual(
            bash._pending_notice,
            "Removed redundant cd /home/user/project (already in that directory).",
        )

    def test_bash_no_cd_notice_when_nothing_removed(self):
        """_pending_notice stays None when no cd prefix is stripped."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        bash._pending_notice = None
        bash._strip_redundant_cd("ls")
        self.assertIsNone(bash._pending_notice)

    def test_cmd_sets_cd_removal_notice_with_drive_flag(self):
        """cmd records the stripped cd target in _pending_notice even with the /d form."""
        cmd = _StubCwdShell(cd_option_prefixes=("/d",), cd_chain_operators=("&&", "&"))
        cmd.cwd = "/home/user/project"
        result = cmd._strip_redundant_cd("cd /d /home/user/project & dir")
        self.assertEqual(result, "dir")
        self.assertEqual(
            cmd._pending_notice,
            "Removed redundant cd /home/user/project (already in that directory).",
        )

    def test_bash_strip_boilerplate_returns_stripped_and_notice(self):
        """strip_boilerplate returns the code minus the redundant cd plus the notice."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        stripped, notice = bash.strip_boilerplate("cd /home/user/project && ls")
        self.assertEqual(stripped, "ls")
        self.assertEqual(
            notice,
            "Removed redundant cd /home/user/project (already in that directory).",
        )
        # Idempotent: a second pass strips nothing more.
        again, second_notice = bash.strip_boilerplate(stripped)
        self.assertEqual(again, "ls")
        self.assertIsNone(second_notice)

    def test_bash_strip_boilerplate_no_notice_when_nothing_removed(self):
        """strip_boilerplate returns (code, None) when there is no redundant cd."""
        bash = Bash()
        bash.cwd = "/home/user/project"
        stripped, notice = bash.strip_boilerplate("ls")
        self.assertEqual(stripped, "ls")
        self.assertIsNone(notice)

    def test_bash_rewrites_bare_nul_redirect_to_dev_null(self):
        """Bash must send stderr to `/dev/null`, not create a literal `nul` file."""
        bash = Bash()
        cases = {
            "make >nul": "make >/dev/null",
            "make >>NUL": "make >>/dev/null",
            "pdftotext report.pdf 2>nul | grep -c x": "pdftotext report.pdf 2>/dev/null | grep -c x",
            "make 1>nul && make 2>>nul": "make 1>/dev/null && make 2>>/dev/null",
            "make &>nul": "make &>/dev/null",
            'make 2>"nul"': "make 2>/dev/null",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                stripped, notice = bash.strip_boilerplate(source)
                self.assertEqual(stripped, expected)
                self.assertIn("/dev/null", notice)

    def test_powershell_rewrites_bare_nul_redirect_to_null_variable(self):
        """PowerShell must send output to `$null`, not create a literal/reserved `nul` file."""
        with patch(
            "interpreter.core.terminal.languages.powershell.resolve_powershell_executable",
            return_value="pwsh",
        ), patch(
            "interpreter.core.terminal.languages.powershell.powershell_startup_args",
            return_value=[],
        ):
            ps = PowerShell()
        cases = {
            "Get-Item missing 2>nul": "Get-Item missing 2>$null",
            "Get-Item missing *>NUL": "Get-Item missing *>$null",
            "Get-Item missing 6>>nul": "Get-Item missing 6>>$null",
            "Get-Item missing >'nul'": "Get-Item missing >$null",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                stripped, notice = ps.strip_boilerplate(source)
                self.assertEqual(stripped, expected)
                self.assertIn("$null", notice)

    def test_cmd_keeps_nul_device_target(self):
        """cmd already has a real `nul` device, so its redirection target must not be rewritten."""
        cmd = _StubCwdShell(cd_option_prefixes=("/d",), cd_chain_operators=("&&", "&"))
        cmd.cwd = "/home/user/project"
        stripped, notice = cmd.strip_boilerplate("dir 2>nul")
        self.assertEqual(stripped, "dir 2>nul")
        self.assertIsNone(notice)

    def test_null_redirect_ignores_quotes_comments_and_paths(self):
        """The `nul` rewrite applies only to an actual bare redirect target, including comments and quoted text."""
        bash = Bash()
        rewritten, notice = bash.strip_boilerplate("make 2>nul # trailing 2>nul")
        self.assertEqual(rewritten, "make 2>/dev/null # trailing 2>nul")
        self.assertIn("/dev/null", notice)
        unchanged = [
            'echo "redirect 2>nul"',
            "echo 'redirect 2>nul'",
            'make 2>"nul"x',
            "make 2>nul.txt",
            "make 2>./nul",
            "make 2>$null",
            "make 2>/dev/null",
            "# make 2>nul",
        ]
        for source in unchanged:
            with self.subTest(source=source):
                stripped, notice = bash.strip_boilerplate(source)
                self.assertEqual(stripped, source)
                self.assertIsNone(notice)

    def test_null_redirect_rewrite_ignores_gate(self):
        """The `nul` safety rewrite is not redundant-code stripping, so it stays on when that switch is off; the gated `cd` removal stays off."""
        bash = Bash()
        bash.cwd = os.getcwd()
        bash.interpreter = type("I", (), {"strip_redundant_code": False})()
        code = f'cd "{bash.cwd}" && make 2>nul'
        stripped, notice = bash.strip_boilerplate(code)
        self.assertEqual(stripped, f'cd "{bash.cwd}" && make 2>/dev/null')
        self.assertIn("Replaced `nul` with `/dev/null`", notice)
        self.assertNotIn("already in that directory", notice)

    def test_shell_preprocess_uses_corrected_null_target(self):
        """The code actually executed must use the corrected null target before shell markers are appended."""
        bash = Bash()
        bash_result = bash.preprocess_code("make 2>nul")
        self.assertIn("make 2>/dev/null", bash_result)
        # Bash's end marker carries the captured exit status (see
        # test_bash_exit_code.py); the plain marker text only survives in
        # shells without exit-code reporting, like PowerShell below.
        self.assertIn('echo "##end_of_execution##$__oi_exit_code"', bash_result)
        with patch(
            "interpreter.core.terminal.languages.powershell.resolve_powershell_executable",
            return_value="pwsh",
        ), patch(
            "interpreter.core.terminal.languages.powershell.powershell_startup_args",
            return_value=[],
        ):
            powershell = PowerShell()
        powershell_result = powershell.preprocess_code("Get-Item missing 2>nul")
        self.assertIn("Get-Item missing 2>$null", powershell_result)
        self.assertIn('Write-Output "##end_of_execution##"', powershell_result)

    def test_bash_peek_strip_does_not_advance_cwd_or_strip_real_cd(self):
        """The respond-path peek must not pre-apply a kept cd (regression: `cd /home/user && pwd` printed the old dir because the peek advanced cwd and the run then stripped it)."""
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "sub")
            os.mkdir(sub)
            bash = Bash()
            bash.cwd = d
            target = pathlib.Path(sub).as_posix()

            # Peek (respond): a cd to a different existing dir is kept and does
            # NOT advance the tracked cwd — it hasn't actually run yet.
            stripped, notice = bash.strip_boilerplate(f'cd "{target}" && ls')
            self.assertEqual(stripped, f'cd "{target}" && ls')
            self.assertIsNone(notice)
            self.assertEqual(bash.cwd, d)

            # Actual run (preprocess): the same cd is still not redundant
            # (tracked cwd unchanged), so it is kept and the cwd advances.
            result = bash._strip_redundant_cd(stripped, track=True)
            self.assertEqual(result, f'cd "{target}" && ls')
            self.assertEqual(bash.cwd, sub)

    def test_code_block_title_marks_tool_calls_and_edits(self):
        """A tool-mode panel says "execute" (or "edit"), not just the language.

        Users were reading a call panel as a markdown fence, so the transcript
        looked like prose code even after a rejection. The marker makes the
        mechanism explicit.
        """
        from types import SimpleNamespace

        from interpreter.terminal_interface.components.code_block import CodeBlock

        block = object.__new__(CodeBlock)
        block.language = "bash"
        block.target_path = ""
        block.interpreter = SimpleNamespace(
            llm=SimpleNamespace(supports_functions=True)
        )
        self.assertEqual(block._code_panel_title(), " execute · bash ")

        block.language = "python"
        block.target_path = "/tmp/x.py"
        self.assertEqual(block._code_panel_title(), " edit · python ")

    def test_code_block_title_stays_plain_in_text_mode(self):
        """Text mode really does use fences, so the title stays the language."""
        from types import SimpleNamespace

        from interpreter.terminal_interface.components.code_block import CodeBlock

        block = object.__new__(CodeBlock)
        block.language = "bash"
        block.target_path = ""
        block.interpreter = SimpleNamespace(
            llm=SimpleNamespace(supports_functions=False)
        )
        self.assertEqual(block._code_panel_title(), " bash ")

    def test_code_block_sync_stored_code_updates_displayed_code_once(self):
        """sync_stored_code swaps in the stripped code so the finalized panel prints it only once."""
        from interpreter.terminal_interface.components.code_block import CodeBlock

        block = object.__new__(CodeBlock)  # skip Rich/terminal setup
        block.code = "import os\nprint(1)"
        self.assertTrue(block.sync_stored_code("print(1)"))
        self.assertEqual(block.code, "print(1)")
        # Idempotent: once synced, a repeat call is a no-op (prevents re-printing).
        self.assertFalse(block.sync_stored_code("print(1)"))
        self.assertEqual(block.code, "print(1)")

    def test_code_block_sync_stored_code_clears_on_empty(self):
        """sync_stored_code clears the displayed code when the stored version is empty — a block fully stripped (e.g. a lone redundant cd) must not leave stale code on screen (regression)."""
        from interpreter.terminal_interface.components.code_block import CodeBlock

        block = object.__new__(CodeBlock)
        block.code = "cd /home/user/project"
        self.assertTrue(block.sync_stored_code(""))
        self.assertEqual(block.code, "")

    def test_code_block_sync_stored_code_ignores_identical(self):
        """sync_stored_code leaves the block untouched when stored code is identical (idempotent — prevents re-printing)."""
        from interpreter.terminal_interface.components.code_block import CodeBlock

        block = object.__new__(CodeBlock)
        block.code = "x = 1"
        self.assertFalse(block.sync_stored_code("x = 1"))
        self.assertEqual(block.code, "x = 1")

    def test_bash_line_postprocessor_filters_cwd_marker(self):
        """The `##oi_cwd##` marker is filtered from output and updates the tracked cwd."""
        from interpreter.core.terminal.languages.cwd_tracking import _CWD_MARKER

        bash = Bash()
        self.assertIsNone(bash.line_postprocessor(f"{_CWD_MARKER}/new/dir"))
        self.assertEqual(bash.cwd, "/new/dir")

    def test_bash_preprocess_appends_cwd_marker_before_end_marker(self):
        """preprocess_code appends the `##oi_cwd##$PWD` echo just before the end-of-execution marker."""
        bash = Bash()
        out = bash.preprocess_code("echo hi")
        self.assertLess(
            out.index('echo "##oi_cwd##$PWD"'),
            out.index('echo "##end_of_execution##'),
        )
        # $? has to be captured before the cwd echo, which would otherwise be
        # the command whose status the end marker reports.
        self.assertLess(
            out.index("__oi_exit_code=$?"),
            out.index('echo "##oi_cwd##$PWD"'),
        )


class _FakeTerminal:
    """Duck-types terminal.get_language/get_language_instance for respond() notice tests."""

    def __init__(self, instances=None):
        self.instances = instances or {}
        # Every language in the message's format must be "supported".
        self._known = {
            "python",
            "bash",
            "powershell",
            "cmd",
            "javascript",
            "r",
            "ruby",
            "applescript",
            "java",
            "perl",
        }

    def get_language(self, language):
        return language if language in self._known else None

    def get_language_instance(self, language):
        return self.instances.get(language)


class TestRespondNotices(unittest.TestCase):
    """respond() reports silent code rewrites via the confirmation chunk's `removed` notice."""

    def _confirmation(self, messages, instances=None, interpreter_attrs=None):
        from interpreter.core.respond import respond

        class FakeInterpreter:
            verbose = False
            toolbox = type(
                "Toolbox",
                (),
                {"import_toolbox_api": True},
            )()

        interp = FakeInterpreter()
        for key, value in (interpreter_attrs or {}).items():
            setattr(interp, key, value)
        interp.messages = messages
        interp.terminal = _FakeTerminal(instances)
        with patch(
            "interpreter.core.respond.assemble_system_message", return_value=""
        ):
            for chunk in respond(interp):
                if chunk.get("type") == "confirmation":
                    return chunk
        self.fail("respond() never yielded a confirmation chunk")

    def test_functions_execute_wrapper_extraction_gets_notice(self):
        """A `functions.execute(...)` wrapper is unwrapped into plain code and reported via `removed`."""
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "python",
                    "content": 'functions.execute({"language": "python", "code": "print(1)"})',
                },
            ]
        )
        content = chunk["content"]
        self.assertEqual(content["content"], "print(1)")
        self.assertIn("functions.execute()", content["removed"])

    def test_executeexecute_suffix_removal_gets_notice(self):
        """A stray trailing `executeexecute` token is removed and reported via `removed`."""
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "bash",
                    "content": "ls executeexecute",
                },
            ]
        )
        content = chunk["content"]
        self.assertEqual(content["content"].strip(), "ls")
        self.assertIn("executeexecute", content["removed"])

    def test_json_language_block_extraction_gets_notice(self):
        """A JSON `{language: ...}` code block is unwrapped into plain code and reported via `removed`."""
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "bash",
                    "content": '{language: "bash", code: "ls"}',
                },
            ]
        )
        content = chunk["content"]
        self.assertEqual(content["content"], "ls")
        self.assertIn("language", content["removed"])

    def test_hardcoded_fix_and_cd_strip_notices_combined(self):
        """A hardcoded-fix notice and the redundant-cd notice are joined into a single `removed` string."""
        from interpreter.core.terminal.languages.bash import Bash

        bash = Bash()
        bash.cwd = os.getcwd()
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "bash",
                    "content": f'cd "{bash.cwd}" && ls executeexecute',
                },
            ],
            instances={"bash": bash},
        )
        content = chunk["content"]
        self.assertEqual(content["content"].strip(), "ls")
        self.assertIn("executeexecute", content["removed"])
        self.assertIn("already in that directory", content["removed"])

    def test_no_notice_when_nothing_rewritten(self):
        """When the code is run as written, the confirmation chunk carries no `removed` notice."""
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "python",
                    "content": "print('hi')",
                },
            ]
        )
        self.assertIsNone(chunk["content"]["removed"])

    def test_respond_null_redirect_notice_ignores_gate(self):
        """Respond shows and runs the `nul` safety rewrite even when redundant-code stripping is disabled, while leaving the gated redundant `cd` in place."""
        from interpreter.core.terminal.languages.bash import Bash

        bash = Bash()
        bash.cwd = os.getcwd()
        bash.interpreter = type("I", (), {"strip_redundant_code": False})()
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "bash",
                    "content": f'cd "{bash.cwd}" && make 2>nul',
                },
            ],
            instances={"bash": bash},
            interpreter_attrs={"strip_redundant_code": False},
        )
        content = chunk["content"]
        self.assertEqual(
            content["content"], f'cd "{bash.cwd}" && make 2>/dev/null'
        )
        self.assertIn("Replaced `nul` with `/dev/null`", content["removed"])
        self.assertNotIn("already in that directory", content["removed"])

    def test_import_toolbox_stripped_with_notice(self):
        """`import toolbox` is stripped (toolbox is injected into the kernel) and reported — the old guard raised after approval instead (regression)."""
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "python",
                    "content": "import toolbox\nr = toolbox.web.fetch('http://example.com')",
                },
            ]
        )
        content = chunk["content"]
        self.assertEqual(content["format"], "python")
        self.assertNotIn("import toolbox", content["content"])
        self.assertIn("r = toolbox.web.fetch('http://example.com')", content["content"])
        self.assertIn("import toolbox", content["removed"])

    def test_import_toolbox_with_comment_stripped(self):
        """An `import toolbox  # comment` line is stripped like the plain form."""
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "python",
                    "content": "import toolbox  # needed\nprint(toolbox)",
                },
            ]
        )
        content = chunk["content"]
        self.assertNotIn("import toolbox", content["content"])
        self.assertIn("print(toolbox)", content["content"])

    def test_import_toolbox_with_other_names_rewritten(self):
        """`import toolbox, traceback` strips just the toolbox token, keeping `import traceback` — the old code only matched toolbox-alone lines, so this fell through to the post-approval ValueError (regression)."""
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "python",
                    "content": "import toolbox, traceback\nfor x in range(3):\n    print(x)",
                },
            ]
        )
        content = chunk["content"]
        self.assertIn("import traceback", content["content"])
        self.assertNotIn("toolbox", content["content"])
        self.assertIn("import toolbox", content["removed"])

    def test_import_toolbox_after_other_names_rewritten(self):
        """Toolbox appearing later in the import list (`import os, toolbox`) is also dropped, keeping `import os`."""
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "python",
                    "content": "import os, toolbox\nprint(os.getcwd())",
                },
            ]
        )
        content = chunk["content"]
        self.assertIn("import os", content["content"])
        self.assertNotIn("toolbox", content["content"])

    def test_import_toolbox_as_kept_for_guard(self):
        """Aliased `import toolbox as tb` is NOT stripped by the line filter — the post-confirmation guard still handles it."""
        chunk = self._confirmation(
            [
                {"role": "user", "type": "message", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "code",
                    "format": "python",
                    "content": "import toolbox as tb\nprint(tb)",
                },
            ]
        )
        self.assertIn("import toolbox as tb", chunk["content"]["content"])

    def test_import_toolbox_not_stripped_when_api_disabled(self):
        """When the toolbox API isn't injected, `import toolbox` is left alone."""
        from interpreter.core.respond import respond

        class FakeInterpreter:
            verbose = False
            toolbox = type(
                "Toolbox",
                (),
                {"import_toolbox_api": False},
            )()

        interp = FakeInterpreter()
        interp.messages = [
            {"role": "user", "type": "message", "content": "hi"},
            {
                "role": "assistant",
                "type": "code",
                "format": "python",
                "content": "import toolbox\nprint(toolbox)",
            },
        ]
        interp.terminal = _FakeTerminal()
        with patch(
            "interpreter.core.respond.assemble_system_message", return_value=""
        ):
            for chunk in respond(interp):
                if chunk.get("type") == "confirmation":
                    self.assertIn("import toolbox", chunk["content"]["content"])
                    return
        self.fail("respond() never yielded a confirmation chunk")


    def test_confirmation_carries_code_evaluation(self):
        """With code_evaluation on, the confirmation carries the evaluator's result."""
        fake = {"level": "red", "reason": None, "flags": ["destroys_data"]}
        with patch(
            "interpreter.core.respond.evaluate_code", return_value=fake
        ) as evaluate:
            chunk = self._confirmation(
                [
                    {"role": "user", "type": "message", "content": "hi"},
                    {
                        "role": "assistant",
                        "type": "code",
                        "format": "python",
                        "content": "shutil.rmtree('data')",
                    },
                ],
                interpreter_attrs={"code_evaluation": True},
            )

        self.assertEqual(chunk["content"]["evaluation"], fake)
        evaluate.assert_called_once()

    def test_confirmation_has_no_evaluation_when_off(self):
        """With code_evaluation off (the default), no evaluator call is made."""
        with patch("interpreter.core.respond.evaluate_code") as evaluate:
            chunk = self._confirmation(
                [
                    {"role": "user", "type": "message", "content": "hi"},
                    {
                        "role": "assistant",
                        "type": "code",
                        "format": "python",
                        "content": "print(1)",
                    },
                ]
            )

        self.assertIsNone(chunk["content"]["evaluation"])
        evaluate.assert_not_called()


class TestTerminalInterfaceNotices(unittest.TestCase):
    """terminal_interface handles removed-notice chunks without crashing."""

    def _drive(self, chunks, auto_run_mode="all"):
        from interpreter.terminal_interface.terminal_interface import (
            terminal_interface,
        )

        class FakeLLM:
            supports_vision = False
            vision_renderer = None

        class FakeInterpreter:
            verbose = False
            offline = False
            os = None
            plain_text_display = True
            highlight_active_line = False

            def __init__(self, chunks, auto_run_mode):
                self.auto_run_mode = auto_run_mode
                self.llm = FakeLLM()
                self.messages = [{"role": "user", "type": "message", "content": "hi"}]

            def chat(self, message, display=False, stream=True):
                yield from chunks

            def display_message(self, text):
                pass

        interp = FakeInterpreter(chunks, auto_run_mode)
        # A non-empty message makes the loop run exactly one pass (not interactive).
        return list(terminal_interface(interp, "test message"))

    def test_non_confirmation_chunk_does_not_crash(self):
        """A message chunk after no confirmation must not raise UnboundLocalError (regression: the removed-notice print was placed outside the confirmation branch and referenced the unbound variable)."""
        chunks = [{"role": "assistant", "type": "message", "content": "hello"}]
        out = self._drive(chunks)
        self.assertEqual(len(out), 1)

    def test_auto_run_notice_printed(self):
        """In auto-run mode a stripped confirmation prints the notice (no prompt appears)."""
        from io import StringIO
        from unittest.mock import patch

        chunk = {
            "role": "computer",
            "type": "confirmation",
            "format": "execution",
            "content": {
                "type": "code",
                "format": "bash",
                "content": "ls",
                "removed": "Removed redundant cd /x (already in that directory).",
            },
        }
        with patch("sys.stdout", new_callable=StringIO) as fake_out:
            self._drive([chunk])
            self.assertIn("Removed redundant cd /x", fake_out.getvalue())

    def test_confirmation_prints_evaluation(self):
        """A decision-model evaluation is printed with the approval notice."""
        from io import StringIO
        from unittest.mock import patch

        chunk = {
            "role": "computer",
            "type": "confirmation",
            "format": "execution",
            "content": {
                "type": "code",
                "format": "bash",
                "content": "rm -rf data",
                "removed": None,
                "evaluation": {
                    "level": "red",
                    "impact": 3.9,
                    "flags": ["destroys_data"],
                    "probabilities": {"destroys_data": 0.91},
                    "model": "jev-test",
                    "latency_ms": 100,
                },
            },
        }
        with patch("sys.stdout", new_callable=StringIO) as fake_out:
            self._drive([chunk])
            output = fake_out.getvalue()

        self.assertIn("Safety: RED", output)
        self.assertIn("destroys data 0.91", output)

    def test_auto_run_followed_by_message_chunk_does_not_crash(self):
        """Auto-run confirmation followed by a plain message chunk must not crash (the removed_notice variable is only read inside the confirmation handler)."""
        chunks = [
            {
                "role": "computer",
                "type": "confirmation",
                "format": "execution",
                "content": {
                    "type": "code",
                    "format": "bash",
                    "content": "ls",
                    "removed": "Removed redundant cd /x (already in that directory).",
                },
            },
            {"role": "assistant", "type": "message", "content": "done"},
        ]
        out = self._drive(chunks)
        self.assertEqual(len(out), 2)


class TestCwdParsingFuzz(unittest.TestCase):
    """Property-based (hypothesis) tests for the cd-target parser and stripper.

    These fuzz the tokenizer with arbitrary inputs to catch parsing edge
    cases a hand-written test table would miss — quoting/escaping
    interactions, chain operators adjacent to the target, and the split of a
    target word at every possible character. NOTE: hypothesis is a dev-branch
    experiment; we're not sure we'll keep it as a dependency when these
    features are merged into main, so don't build other tests on it.
    """

    # hypothesis's internal constant-collection scans loaded modules for
    # constants and tries to import `pynput`, which raises on headless Linux
    # (no X display) — unrelated to our parser. Block it so the fuzzer can run.
    try:
        import sys as _sys

        if "pynput" in _sys.modules:
            del _sys.modules["pynput"]
    except Exception:
        pass

    def setUp(self):
        # Bash is the one config with backslash-unescaping enabled.
        self.bash = _StubCwdShell(cd_unescape_backslashes=True)
        self.bash.cwd = "/fuzz/start"

    # A target word: printable chars, no whitespace, and none of the chars
    # that terminate/split the target (backslash, ; | &, quotes). Escaped
    # variants (with backslashes) are generated separately below.
    safe_word = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._/-"
    )

    def test_parse_cd_never_raises(self):
        """_parse_cd never raises and returns a 3-tuple for arbitrary input (including non-cd lines)."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        @given(st.text(max_size=80))
        @settings(max_examples=300)
        def run(line):
            result = self.bash._parse_cd(line)
            self.assertIsInstance(result, tuple)
            self.assertEqual(len(result), 3)

        run()

    def test_parse_cd_simple_word_target_is_exact(self):
        """A plain target word parses exactly, with no chain suffix."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        @given(st.text(alphabet=self.safe_word, min_size=1, max_size=40))
        @settings(max_examples=300)
        def run(word):
            target, after, ok = self.bash._parse_cd(f"cd {word}")
            self.assertTrue(ok)
            self.assertEqual(target, word)
            self.assertEqual(after, "")

        run()

    def test_parse_cd_word_adjacent_to_chain_operator(self):
        """A chain operator directly adjacent to the target (`cd X;ls`, `cd X&&ls`) splits it off, not into the target."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        operators = st.sampled_from(["&&", "||", ";", "&"])

        @given(
            st.text(alphabet=self.safe_word, min_size=1, max_size=20),
            operators,
            st.text(alphabet="ls", min_size=1, max_size=10),
        )
        @settings(max_examples=300)
        def run(word, op, cmd):
            target, after, ok = self.bash._parse_cd(f"cd {word}{op}{cmd}")
            self.assertTrue(ok)
            self.assertEqual(target, word)
            self.assertTrue(after.startswith(op))

        run()

    def test_parse_cd_word_after_whitespace_chain(self):
        """A chain operator after whitespace (`cd X && ls`) splits with the operator at the head of `after`."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        operators = st.sampled_from(["&&", "||", ";", "&"])

        @given(
            st.text(alphabet=self.safe_word, min_size=1, max_size=20),
            operators,
            st.text(alphabet="ls", min_size=1, max_size=10),
        )
        @settings(max_examples=300)
        def run(word, op, cmd):
            target, after, ok = self.bash._parse_cd(f"cd {word} {op} {cmd}")
            self.assertTrue(ok)
            self.assertEqual(target, word)
            self.assertTrue(after.startswith(op))

        run()

    def test_parse_cd_single_pipe_or_redirect_unparseable(self):
        """A bare `|` or redirect after the target makes the line unparseable (a cd piped/redirected isn't a directory change)."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        suffixes = st.sampled_from(["| wc", "> /dev/null", "2>/dev/null"])

        @given(
            st.text(alphabet=self.safe_word, min_size=1, max_size=20),
            suffixes,
        )
        @settings(max_examples=200)
        def run(word, suffix):
            target, after, ok = self.bash._parse_cd(f"cd {word} {suffix}")
            self.assertFalse(ok)

        run()

    def test_parse_cd_quoted_target_preserves_content(self):
        """A quoted target parses to exactly the quoted content, preserving spaces and punctuation (an empty `""` is a valid no-op target)."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        # Quotable content with NO embedded double-quote (which the naive
        # first-quote parser can't represent faithfully). Spaces and shell
        # punctuation are the interesting cases.
        quoted_safe = self.safe_word + " " + "~`!@#$%^&*()+-=[]{}<>,?'"

        @given(st.text(alphabet=quoted_safe, min_size=0, max_size=30))
        @settings(max_examples=300)
        def run(content):
            target, after, ok = self.bash._parse_cd(f'cd "{content}"')
            # Even empty (`cd ""`) parses with an empty target.
            self.assertTrue(ok)
            self.assertEqual(target, content)
            self.assertEqual(after, "")

        run()

    def test_parse_cd_escaped_space_stays_in_target(self):
        """A backslash-escaped space (`My\\ Documents`) stays inside the target word."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        @given(
            st.text(alphabet=self.safe_word, min_size=1, max_size=15),
            st.text(alphabet=self.safe_word, min_size=1, max_size=15),
        )
        @settings(max_examples=200)
        def run(part1, part2):
            target, after, ok = self.bash._parse_cd(f"cd {part1}\\ {part2}")
            self.assertTrue(ok)
            self.assertEqual(target, f"{part1} {part2}")
            self.assertEqual(after, "")

        run()

    def test_bash_strips_redundant_cd_with_escaped_space(self):
        """A redundant cd whose path contains a backslash-escaped space is stripped with a notice (the bug that motivated this work)."""
        b = Bash()
        b.cwd = "/home/user/documents/My Documents"
        stripped = b._strip_redundant_cd(
            "cd /home/user/documents/My\\ Documents/\npdftotext report.pdf 2>/dev/null | grep -c PATTERN"
        )
        self.assertEqual(stripped, "pdftotext report.pdf 2>/dev/null | grep -c PATTERN")
        self.assertEqual(
            b._pending_notice,
            "Removed redundant cd /home/user/documents/My Documents/ (already in that directory).",
        )
        # The peek must not advance cwd.
        self.assertEqual(b.cwd, "/home/user/documents/My Documents")

    def test_bash_keeps_cd_with_escaped_space_to_other_dir(self):
        """A cd to a DIFFERENT dir whose path has an escaped space is kept and tracked correctly."""
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "sub dir")
            os.mkdir(sub)
            # Relative spelling: a native `C:\...` path here would be read by
            # bash as escape sequences, and this test is about the `\ `-escaped
            # space, not about Windows separators.
            esc = "sub\\ dir"
            b = Bash()
            b.cwd = d
            result = b._strip_redundant_cd(f"cd {esc} && ls")
            self.assertEqual(result, f"cd {esc} && ls")
            self.assertEqual(b.cwd, sub)

    def test_parse_cd_escaped_char_round_trips(self):
        """Any `\\X` escape unescapes to `X`, so the target compares equal to the literal path."""
        from hypothesis import given, settings, HealthCheck
        from hypothesis import strategies as st

        @given(
            st.lists(
                st.tuples(st.sampled_from(self.safe_word), st.sampled_from(self.safe_word)),
                min_size=1,
                max_size=10,
            )
        )
        @settings(max_examples=200, suppress_health_check=[HealthCheck.function_scoped_fixture])
        def run(pairs):
            escaped = "".join(f"\\{a}{b}" for a, b in pairs)
            target, after, ok = self.bash._parse_cd(f"cd {escaped}")
            self.assertTrue(ok)
            self.assertEqual(target, escaped.replace("\\", ""))
            self.assertEqual(after, "")

        run()

    def test_peek_strip_idempotent_on_arbitrary_code(self):
        """The respond peek (track=False) is idempotent for any multi-line code."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        line = st.text(alphabet=self.safe_word + " ;&|\\", max_size=40)

        @given(st.lists(line, min_size=0, max_size=10))
        @settings(max_examples=300)
        def run(lines):
            code = "\n".join(lines)
            first = self.bash._strip_redundant_cd(code, track=False)
            second = self.bash._strip_redundant_cd(first, track=False)
            self.assertEqual(second, first)
            # The peek never mutates cwd.
            self.assertEqual(self.bash.cwd, "/fuzz/start")

        run()

    def test_strip_never_changes_cwd_when_tracking_disabled(self):
        """track=False (the respond peek) never advances the tracked cwd, for any code."""
        from hypothesis import given, settings
        from hypothesis import strategies as st

        line = st.text(alphabet=self.safe_word + " ;&|\\", max_size=40)

        @given(st.lists(line, min_size=0, max_size=10))
        @settings(max_examples=200)
        def run(lines):
            code = "\n".join(lines)
            before = self.bash.cwd
            self.bash._strip_redundant_cd(code, track=False)
            self.assertEqual(self.bash.cwd, before)

        run()


class TestStripRedundantDefinitions(unittest.TestCase):
    """Table tests for the redundant-function/scalar stripper (kernel-free, fake fingerprints).

    These pin down the stripping rules: an identical re-definition is removed,
    a different one is kept, and the many unsafe cases (mutables, non-literals,
    rebindings, shared lines, classes) are always preserved.
    """

    @staticmethod
    def _fn(src):
        """Fingerprint of a function as the kernel would compute it."""
        import ast
        import hashlib

        return hashlib.sha1(ast.dump(ast.parse(src).body[0]).encode()).hexdigest()

    @staticmethod
    def _var(value):
        import hashlib

        return hashlib.sha1(repr(value).encode()).hexdigest()

    def test_identical_function_stripped(self):
        """A top-level def identical to one already bound is removed, leaving the rest of the cell."""
        fps = {"f": self._fn("def f(x):\n    return x * 2")}
        out, fn, var = strip_redundant_definitions_and_assignments(
            "def f(x):\n    return x * 2\nprint(f(1))", fps, {}
        )
        self.assertEqual(out, "\nprint(f(1))")
        self.assertEqual(fn, ["f"])
        self.assertEqual(var, [])

    def test_different_function_kept(self):
        """A redefinition with different code is never stripped (only identical code is)."""
        fps = {"f": self._fn("def f(x):\n    return x * 2")}
        code = "def f(x):\n    return x * 100\nprint(f(1))"
        out, fn, var = strip_redundant_definitions_and_assignments(code, fps, {})
        self.assertEqual(out, code)
        self.assertEqual(fn, [])

    def test_identical_async_function_stripped(self):
        """An `async def` identical to one already bound is removed."""
        fps = {"af": self._fn("async def af():\n    return 3")}
        out, fn, var = strip_redundant_definitions_and_assignments(
            "async def af():\n    return 3\nprint('x')", fps, {}
        )
        self.assertEqual(out, "\nprint('x')")
        self.assertEqual(fn, ["af"])

    def test_decorated_function_stripped(self):
        """A decorated def is removed along with its decorator lines when identical."""
        fps = {"cached": self._fn("@deco\ndef cached(x):\n    return x * 2")}
        out, fn, var = strip_redundant_definitions_and_assignments(
            "@deco\ndef cached(x):\n    return x * 2\nprint(cached(1))", fps, {}
        )
        self.assertEqual(out, "\nprint(cached(1))")
        self.assertEqual(fn, ["cached"])

    def test_redefinition_after_different_def_kept(self):
        """After a *different* `def f` in the same cell, a later identical-to-kernel `def f` is kept (the name is rebound by the cell)."""
        fps = {"f": self._fn("def f(): return 1")}
        code = "def f(): return 1\ndef f(): return 2\nprint(f())"
        out, fn, var = strip_redundant_definitions_and_assignments(code, fps, {})
        # First def matches the kernel -> stripped; second differs -> kept.
        self.assertEqual(out, "\ndef f(): return 2\nprint(f())")
        self.assertEqual(fn, ["f"])

    def test_class_never_stripped(self):
        """A class definition is never stripped (the kernel can't fingerprint classes)."""
        out, fn, var = strip_redundant_definitions_and_assignments(
            "class F:\n    pass\nprint(F)", {"F": "whatever"}, {}
        )
        self.assertEqual(out, "class F:\n    pass\nprint(F)")
        self.assertEqual(fn, [])

    def test_identical_scalar_stripped(self):
        """A scalar assignment equal to the bound value is removed."""
        fps = {"n": self._var(5)}
        out, fn, var = strip_redundant_definitions_and_assignments(
            "n = 5\nprint(n)", {}, fps
        )
        self.assertEqual(out, "\nprint(n)")
        self.assertEqual(var, ["n"])

    def test_different_scalar_kept(self):
        """A scalar assignment with a different value is kept."""
        fps = {"n": self._var(5)}
        code = "n = 6\nprint(n)"
        out, fn, var = strip_redundant_definitions_and_assignments(code, {}, fps)
        self.assertEqual(out, code)
        self.assertEqual(var, [])

    def test_scalar_type_change_kept(self):
        """A value of a different type (int vs float vs bool) is kept — repr fingerprints are type-sensitive."""
        for kernel_val, new_src in [(5, "n = 5.0\nprint(n)"), (5, "n = True\nprint(n)")]:
            fps = {"n": self._var(kernel_val)}
            out, _, var = strip_redundant_definitions_and_assignments(new_src, {}, fps)
            self.assertEqual(out, new_src, f"n = {kernel_val!r} vs {new_src!r}")
            self.assertEqual(var, [])

    def test_scalar_rebind_earlier_kept(self):
        """A scalar rebound earlier in the cell (`x = 6` then `x = 5`) keeps both — stripping the second would change the result."""
        fps = {"x": self._var(5)}
        code = "x = 6\nx = 5\nprint(x)"
        out, _, var = strip_redundant_definitions_and_assignments(code, {}, fps)
        self.assertEqual(out, code)
        self.assertEqual(var, [])

    def test_del_then_scalar_kept(self):
        """A `del x` before a reassign makes the reassign non-redundant (the name no longer exists)."""
        fps = {"x": self._var(5)}
        code = "del x\nx = 5\nprint(x)"
        out, _, var = strip_redundant_definitions_and_assignments(code, {}, fps)
        self.assertEqual(out, code)
        self.assertEqual(var, [])

    def test_shared_line_assignment_kept(self):
        """An assignment sharing a line (`x = 5; y = 6`) is never stripped — removing one target breaks the line."""
        fps = {"x": self._var(5), "y": self._var(6)}
        code = "x = 5; y = 6\nprint(x, y)"
        out, _, var = strip_redundant_definitions_and_assignments(code, {}, fps)
        self.assertEqual(out, code)
        self.assertEqual(var, [])

    def test_mutable_or_nonliteral_kept(self):
        """Lists/dicts and non-literal RHS are never stripped (can't be a no-op reassign)."""
        fps = {"x": self._var(5)}
        for code in [
            "x = [1, 2]\nprint(x)",
            "x = int('5')\nprint(x)",
            "x = 2 + 3\nprint(x)",
            "x, y = 5, 6\nprint(x, y)",
            "x: int = 5\nprint(x)",
        ]:
            out, _, var = strip_redundant_definitions_and_assignments(code, {}, fps)
            self.assertEqual(out, code, code)
            self.assertEqual(var, [])

    def test_unparseable_code_untouched(self):
        """A cell that doesn't parse (magics, `!cmd`, incomplete code) is returned unchanged."""
        fps = {"f": self._fn("def f(): return 1")}
        for code in ["%matplotlib inline\ndef f(): return 1", "!ls\ndef f(): return 1"]:
            out, fn, var = strip_redundant_definitions_and_assignments(code, fps, {})
            self.assertEqual(out, code)
            self.assertEqual(fn, [])

    def test_no_fingerprints_is_noop(self):
        """With empty fingerprint maps nothing can be stripped."""
        code = "def f(): return 1\nx = 5"
        out, fn, var = strip_redundant_definitions_and_assignments(code, {}, {})
        self.assertEqual(out, code)
        self.assertEqual(fn, [])
        self.assertEqual(var, [])

    def test_combination_defs_and_scalars(self):
        """A cell re-defining both an identical function and an identical scalar strips both, in one notice."""
        fps = {
            "f": self._fn("def f(x):\n    return x * 2"),
            "n": self._var(5),
        }
        out, fn, var = strip_redundant_definitions_and_assignments(
            "def f(x):\n    return x * 2\nn = 5\nprint(f(n))", {"f": fps["f"]}, {"n": fps["n"]}
        )
        self.assertEqual(fn, ["f"])
        self.assertEqual(var, ["n"])
        self.assertEqual(out, "\n\nprint(f(n))")


class TestFingerprintNormalization(unittest.TestCase):
    """The kernel↔client fingerprint agreement the whole stripping scheme hinges on."""

    def test_module_unparse_matches_node_unparse(self):
        """`ast.unparse(ast.parse(src))` of a function equals `ast.unparse(def_node)` from a multi-statement cell — so the kernel (which fingerprints via getsource) and the client (which fingerprints the cell AST) hash identically."""
        import ast

        kernel_src = "def f(x):\n    return x * 2\n"
        cell = "def f(x):\n    return x * 2\nn = 5\nprint(f(n))"
        kernel_fp = self._fn(kernel_src)
        client_fp = _function_fingerprint(ast.parse(cell).body[0])
        self.assertEqual(kernel_fp, client_fp)

    def test_comments_and_formatting_ignored(self):
        """Fingerprints ignore comments and whitespace, so a cosmetic rewrite is still 'identical'."""
        import ast

        src = "def f(x):\n    # a comment\n    return x * 2\n"
        cell = "def f( x ):\n    return x*2"
        self.assertEqual(_function_fingerprint(ast.parse(src).body[0]), self._fn(cell))

    @staticmethod
    def _fn(src):
        import ast
        import hashlib

        return hashlib.sha1(ast.dump(ast.parse(src).body[0]).encode()).hexdigest()


if __name__ == "__main__":
    unittest.main()
