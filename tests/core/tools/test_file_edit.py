import errno
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from interpreter.core.tools.file_edit import (
    EDIT_LANGUAGES,
    _assert_mikefarah_yq,
    _detect_newline_style,
    _gawk_argv,
    _normalize_to_style,
    _poke_prepare_script,
    _raise_patch_failure,
    _reject_wrong_os_path,
    _sed_argv,
    _validate_target,
    _write_temp_script,
    _yq_eval_argv_candidates,
    dry_run_edit,
    run_append,
    run_edit,
    run_gawk,
    run_jq,
    run_yq,
    run_patch,
    run_poke,
    run_sed,
    run_write,
)


class TestEditLanguagesRegistry(unittest.TestCase):
    def test_expected_languages_registered(self):
        """The edit tool offers append and patch; comby, perl and ed stay out.

        EDIT_LANGUAGES is both run_edit's dispatch set and the enum in the
        edit tool's schema, so it is exactly what the model is offered. comby
        was removed along with its runner (not cross-platform, poorly
        maintained), so listing it again would offer a language whose every
        call fails. append is the only language that adds to a file without
        rewriting it; dropping it from the set would hide its runner.
        """
        self.assertNotIn("comby", EDIT_LANGUAGES)
        self.assertIn("append", EDIT_LANGUAGES)
        self.assertIn("patch", EDIT_LANGUAGES)
        self.assertNotIn("perl", EDIT_LANGUAGES)
        self.assertNotIn("ed", EDIT_LANGUAGES)
class TestValidateTarget(unittest.TestCase):
    def test_requires_absolute_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel = "demo.txt"
            with self.assertRaises(ValueError) as ctx:
                _validate_target(rel, must_exist=False)
            self.assertIn("absolute", str(ctx.exception).lower())

    def test_write_rejects_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "exists.txt")
            Path(target).write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                _validate_target(target, must_exist=False)

    def test_edit_requires_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "missing.txt")
            with self.assertRaises(FileNotFoundError):
                _validate_target(target, must_exist=True)

    def test_rejects_git_bash_drive_path_on_windows(self):
        """A Git Bash style /c/... path must fail on Windows before it creates a literal 'c' folder."""
        with mock.patch("platform.system", return_value="Windows"):
            with self.assertRaises(ValueError) as ctx:
                _validate_target("/c/Users/test/file.txt", must_exist=True)
            self.assertIn("Git Bash", str(ctx.exception))

    def test_rejects_drive_relative_path_on_windows(self):
        """A rooted path with no drive letter resolves against the current drive, so reject it."""
        with mock.patch("platform.system", return_value="Windows"):
            with self.assertRaises(ValueError) as ctx:
                _validate_target("/Users/test/file.txt", must_exist=True)
            self.assertIn("drive letter", str(ctx.exception))

    def test_rejects_windows_path_on_posix(self):
        """A C:/... path on Mac/Linux must fail with an OS-specific message, not the generic absolute-path one."""
        with mock.patch("platform.system", return_value="Linux"):
            with self.assertRaises(ValueError) as ctx:
                _validate_target("C:/Users/test/file.txt", must_exist=True)
            self.assertIn("not Windows", str(ctx.exception))

    def test_accepts_well_formed_paths_for_each_os(self):
        """Well-formed paths must pass the OS-shape check on their own OS."""
        with mock.patch("platform.system", return_value="Windows"):
            _reject_wrong_os_path("C:/Users/test/file.txt")
            _reject_wrong_os_path("C:\\Users\\test\\file.txt")
            _reject_wrong_os_path("\\\\server\\share\\file.txt")
        with mock.patch("platform.system", return_value="Linux"):
            _reject_wrong_os_path("/home/test/file.txt")


class TestNewlineStyle(unittest.TestCase):
    def test_detect_crlf_lf_and_none(self):
        """CRLF detection drives preservation; empty files have no style to keep."""
        self.assertEqual(_detect_newline_style(b"a\r\nb\r\n"), b"\r\n")
        self.assertEqual(_detect_newline_style(b"a\nb\n"), b"\n")
        self.assertIsNone(_detect_newline_style(b""))
        self.assertIsNone(_detect_newline_style(b"no-newline"))

    def test_tied_mixed_file_treated_as_crlf(self):
        """A mixed file with as many CRLF as bare-LF breaks counts as CRLF.

        A tie has no majority to follow. CRLF is the side kept, so a Windows
        file that picked up LF lines from an earlier LF-emitting edit heals
        back to CRLF instead of being converted to LF.
        """
        self.assertEqual(_detect_newline_style(b"a\r\nb\n"), b"\r\n")

    def test_mixed_file_takes_the_majority_style(self):
        """A mixed file is classified by the line break most of its lines use.

        Detection used to return CRLF for any file containing one CRLF pair,
        so an LF file with a single pasted CRLF line was "CRLF", and the next
        edit converted every other line: the whole-file conversion this policy
        exists to prevent. Following the majority converts the fewest lines.
        Lone CRs are data, not breaks, and are not counted.
        """
        self.assertEqual(_detect_newline_style(b"a\nb\nc\r\n"), b"\n")
        self.assertEqual(_detect_newline_style(b"a\r\nb\r\nc\n"), b"\r\n")
        self.assertEqual(_detect_newline_style(b"a\rb\rc\r\nd\ne\n"), b"\n")

    def test_normalize_to_style_does_not_double_crlf(self):
        """Normalizing via LF first avoids turning CRLF into CRCRLF."""
        self.assertEqual(
            _normalize_to_style(b"a\r\nb\n", b"\r\n"), b"a\r\nb\r\n"
        )
        self.assertEqual(
            _normalize_to_style(b"a\r\nb\r\n", b"\n"), b"a\nb\n"
        )

    def test_normalize_leaves_lone_cr_alone(self):
        """A lone CR is data, not a line break, on either style.

        Only real line breaks translate; promoting a bare CR to a full
        break corrupts output that re-emits it (e.g. gawk print $1, whose
        field carries the CR on CRLF files).
        """
        self.assertEqual(_normalize_to_style(b"a\rb\n", b"\r\n"), b"a\rb\r\n")
        self.assertEqual(_normalize_to_style(b"a\rb\r\n", b"\n"), b"a\rb\n")


class TestCrlfPreservation(unittest.TestCase):
    def test_write_replacement_keeps_crlf(self):
        """Rewriting a CRLF file (e.g. .bat) with LF text must not convert it."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "script.bat")
            Path(target).write_bytes(b"@echo off\r\necho hi\r\n")
            run_write(target, "@echo off\necho bye\n")
            self.assertEqual(
                Path(target).read_bytes(), b"@echo off\r\necho bye\r\n"
            )

    def test_write_new_file_keeps_given_endings(self):
        """New files have no style to preserve, so they are written as given."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "new.txt")
            run_write(target, "a\r\nb\r\n")
            self.assertEqual(Path(target).read_bytes(), b"a\r\nb\r\n")

    @unittest.skipUnless(shutil.which("sed"), "sed not installed")
    def test_sed_keeps_crlf(self):
        """sed emits LF; the wrapper must restore CRLF afterwards."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "script.bat")
            Path(target).write_bytes(b"echo hi\r\necho bye\r\n")
            run_sed(target, "s/hi/hello/")
            data = Path(target).read_bytes()
            self.assertIn(b"hello", data)
            self.assertNotIn(b"\n", data.replace(b"\r\n", b""))
            self.assertIn(b"\r\n", data)

    @unittest.skipUnless(shutil.which("sed"), "sed not installed")
    def test_sed_literal_cr_in_replacement_survives_both_styles(self):
        """s/charlie/x\\ry/ inserts a literal CR, not a line break.

        Regression: the normalizer promoted the replacement's CR to a full
        break (x\\r\\ny on CRLF files, x\\ny on LF ones) instead of writing
        the CR byte like real sed does.
        """
        with tempfile.TemporaryDirectory() as tmp:
            crlf_target = os.path.join(tmp, "crlf.txt")
            Path(crlf_target).write_bytes(b"charlie\r\n")
            run_sed(crlf_target, r"s/charlie/x\ry/")
            self.assertEqual(Path(crlf_target).read_bytes(), b"x\ry\r\n")
            lf_target = os.path.join(tmp, "lf.txt")
            Path(lf_target).write_bytes(b"charlie\n")
            run_sed(lf_target, r"s/charlie/x\ry/")
            self.assertEqual(Path(lf_target).read_bytes(), b"x\ry\n")

    @unittest.skipUnless(shutil.which("sed"), "sed not installed")
    def test_sed_on_lf_file_with_one_crlf_line_does_not_convert_the_file(self):
        """One pasted CRLF line does not turn the next edit into a CRLF rewrite.

        Regression: any CRLF pair made the whole file count as CRLF, so a
        one-line sed edit to a 50-line LF file rewrote all 50 line endings.
        The file now converges to its majority style (LF), which touches only
        the one stray line.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "notes.txt")
            body = b"".join(b"line %d\n" % i for i in range(1, 50)) + b"pasted\r\n"
            Path(target).write_bytes(body)
            run_sed(target, "s/^line 1$/LINE 1/")
            expected = b"LINE 1\n" + body[len(b"line 1\n"):-len(b"pasted\r\n")] + b"pasted\n"
            self.assertEqual(Path(target).read_bytes(), expected)


class TestRunWrite(unittest.TestCase):
    def test_write_then_replace(self):
        """write creates, and replaces an existing file verbatim.

        Overwriting used to be refused, which taught models a worse habit:
        write, get blocked, delete the file, write again. A replacement now
        previews as a diff first, so by the time this runs the user has
        confirmed it.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "new.txt")
            self.assertTrue(run_write(target, "alpha\n").startswith("Wrote"))
            self.assertTrue(run_write(target, "beta\n").startswith("Wrote"))
            self.assertEqual(open(target, encoding="utf-8").read(), "beta\n")


class TestDryRunWrite(unittest.TestCase):
    def test_write_overwrite_previews_a_diff(self):
        """A write that would replace a file previews the resulting diff."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.txt")
            run_write(target, "old line\n")
            preview = dry_run_edit("write", "new line\n", target)
            self.assertTrue(preview["ok"])
            self.assertIn("-old line", preview["output"])
            self.assertIn("+new line", preview["output"])

    def test_write_new_file_has_no_preview(self):
        """A brand-new file has nothing to diff against: no preview."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "missing.txt")
            self.assertIsNone(dry_run_edit("write", "hello\n", target))

    def test_write_identical_content_reports_no_changes(self):
        """Rewriting byte-identical content is reported, not diffed."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.txt")
            run_write(target, "same\n")
            preview = dry_run_edit("write", "same\n", target)
            self.assertTrue(preview["ok"])
            self.assertIn("no changes", preview["output"])


@unittest.skipUnless(shutil.which("sed"), "sed not installed")
class TestRunSed(unittest.TestCase):
    def test_run_sed_substitute(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.txt")
            run_write(target, "foo bar\n")
            run_sed(target, "s/foo/baz/")
            self.assertEqual(open(target, encoding="utf-8").read(), "baz bar\n")

    def test_run_sed_multiline_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.txt")
            run_write(target, "aaa\nbbb\n")
            run_sed(target, "s/aaa/AAA/\ns/bbb/BBB/\n")
            self.assertEqual(open(target, encoding="utf-8").read(), "AAA\nBBB\n")

    def test_run_sed_does_not_use_inplace_flag(self):
        """sed -i puts temp files in cwd; on Windows that breaks cross-drive targets."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.txt")
            run_write(target, "foo\n")
            with mock.patch(
                "interpreter.core.tools.file_edit.subprocess.run"
            ) as run_mock:
                completed = mock.Mock(returncode=0, stdout=b"bar\n", stderr=b"")
                run_mock.return_value = completed
                with mock.patch(
                    "interpreter.core.tools.file_edit._atomic_replace_from_stdout"
                ) as replace_mock:
                    run_sed(target, "s/foo/bar/")
            args = run_mock.call_args[0][0]
            self.assertNotIn("-i", args)
            replace_mock.assert_called_once_with(target, b"bar\n")

    def test_run_sed_no_match_warns_and_leaves_file_untouched(self):
        """A non-matching sed pattern must warn instead of reporting plain OK."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.txt")
            run_write(target, "foo\n")
            before_mtime = os.path.getmtime(target)
            result = run_sed(target, "s/does_not_match/xxx/")
            self.assertIn("no changes", result)
            self.assertEqual(open(target, encoding="utf-8").read(), "foo\n")
            self.assertEqual(os.path.getmtime(target), before_mtime)

    def test_run_sed_preserves_executable_bit(self):
        """Editing a script must not clear its executable bit."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.sh")
            run_write(target, "foo\n")
            os.chmod(target, 0o755)
            run_sed(target, "s/foo/bar/")
            self.assertEqual(open(target, encoding="utf-8").read(), "bar\n")
            if os.name == "posix":
                # Windows has no executable bit — chmod only toggles the
                # read-only flag there — so the mode assertion is POSIX-only.
                self.assertTrue(os.access(target, os.X_OK))
                self.assertEqual(
                    oct(os.stat(target).st_mode & 0o777), "0o755"
                )


@unittest.skipUnless(shutil.which("jq"), "jq not installed")
class TestRunJq(unittest.TestCase):
    def test_run_jq_transform_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "data.json")
            run_write(target, '{"a":1,"b":2}\n')
            run_jq(target, "{a, b: (.b + 1)}")
            data = json.loads(open(target, encoding="utf-8").read())
            self.assertEqual(data["a"], 1)
            self.assertEqual(data["b"], 3)

    def test_run_jq_multiline_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "data.json")
            run_write(target, '{"name":"x","n":1}\n')
            run_jq(
                target,
                "{\n  name: .name,\n  n: (.n + 1)\n}\n",
            )
            data = json.loads(open(target, encoding="utf-8").read())
            self.assertEqual(data["name"], "x")
            self.assertEqual(data["n"], 2)

    def test_write_temp_script_utf8_non_ascii(self):
        path = _write_temp_script('.label = "✅"', ".jq")
        try:
            self.assertEqual(open(path, "rb").read(), b'.label = "\xe2\x9c\x85"\n')
        finally:
            os.remove(path)

    def test_run_jq_unicode_in_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "data.json")
            run_write(target, '{"label":"old"}\n')
            run_jq(target, '.label = "✅"')
            data = json.loads(open(target, encoding="utf-8").read())
            self.assertEqual(data["label"], "✅")

    def test_run_jq_uses_atomic_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "data.json")
            run_write(target, '{"a":1}\n')
            with mock.patch(
                "interpreter.core.tools.file_edit.subprocess.run"
            ) as run_mock:
                run_mock.return_value = mock.Mock(
                    returncode=0, stdout=b'{"a":2}\n', stderr=b""
                )
                with mock.patch(
                    "interpreter.core.tools.file_edit._atomic_replace_from_stdout"
                ) as replace_mock:
                    run_jq(target, ".a = 2")
            replace_mock.assert_called_once_with(target, b'{"a":2}\n')


@unittest.skipUnless(shutil.which("gawk"), "gawk not installed")
class TestRunGawk(unittest.TestCase):
    def test_reemitted_field_keeps_cr_on_crlf_file(self):
        """A field carrying CR (print $1 on CRLF) must not split the output line.

        Regression: the normalizer promoted the CR inside $1 to a full line
        break, pushing the rest of the printed line (e.g. a closing bracket)
        onto the next line. Real gawk keeps the CR in the field.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "data.txt")
            Path(target).write_bytes(b"alpha\r\nbravo\r\n")
            run_gawk(target, '{ print "[" $1 "]" }')
            self.assertEqual(
                Path(target).read_bytes(), b"[alpha\r]\r\n[bravo\r]\r\n"
            )

    def test_run_gawk_multiline_program(self):
        """A per-line gawk program must rewrite the file with its stdout."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "lines.txt")
            run_write(target, "hello world\n")
            run_gawk(
                target,
                "{\n  gsub(/world/, \"earth\")\n  print\n}\n",
            )
            self.assertEqual(open(target, encoding="utf-8").read(), "hello earth\n")

    def test_run_gawk_does_not_use_inplace_flag(self):
        """Stdout+atomic replace is deterministic; -i inplace wiped END-only files."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "lines.txt")
            run_write(target, "hello\n")
            with mock.patch(
                "interpreter.core.tools.file_edit.subprocess.run"
            ) as run_mock:
                run_mock.return_value = mock.Mock(
                    returncode=0, stdout=b"hello\n", stderr=b""
                )
                with mock.patch(
                    "interpreter.core.tools.file_edit._atomic_replace_from_stdout"
                ):
                    run_gawk(target, "{ print }")
            args = run_mock.call_args[0][0]
            self.assertNotIn("-i", args)
            self.assertNotIn("inplace", args)
            self.assertIn(target, args)

    def test_run_gawk_empty_output_does_not_wipe_file(self):
        """Empty gawk output for a non-empty file must abort instead of truncating."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "lines.txt")
            run_write(target, "a\nb\nc\n")
            with self.assertRaises(RuntimeError) as ctx:
                run_gawk(target, "END { print \"\" }")
            self.assertIn("no output", str(ctx.exception))
            self.assertEqual(open(target, encoding="utf-8").read(), "a\nb\nc\n")

    def test_run_gawk_no_changes_reports_notice(self):
        """Identical gawk output must report no-changes instead of plain OK."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "lines.txt")
            run_write(target, "hello\n")
            result = run_gawk(target, "{ print }")
            self.assertIn("no changes", result)
            self.assertEqual(open(target, encoding="utf-8").read(), "hello\n")


class TestToolBinaryModeArgs(unittest.TestCase):
    """Windows needs explicit byte-exact I/O, or CRLF targets are mistreated.

    MSYS sed/gawk open files in text mode on Windows and strip every CR,
    which makes line anchors miss and unchanged CRLF files look rewritten.
    The argv builders must request binary mode on Windows and stay unchanged
    elsewhere (BSD sed rejects ``--binary``).
    """

    def test_sed_argv_adds_binary_on_windows(self):
        """sed on Windows must get --binary before the script and target."""
        with mock.patch(
            "interpreter.core.tools.file_edit.platform.system",
            return_value="Windows",
        ):
            args = _sed_argv("sed.exe", "script.sed", "target.bat")
        self.assertEqual(
            args, ["sed.exe", "--binary", "-f", "script.sed", "target.bat"]
        )

    def test_sed_argv_is_unchanged_off_windows(self):
        """BSD/macOS sed rejects --binary, so other platforms must not get it."""
        with mock.patch(
            "interpreter.core.tools.file_edit.platform.system",
            return_value="Linux",
        ):
            args = _sed_argv("sed", "script.sed", "target.txt")
        self.assertEqual(args, ["sed", "-f", "script.sed", "target.txt"])

    def test_gawk_argv_sets_binmode_before_the_program_file_on_windows(self):
        """BINMODE=7 must precede -f; -v assignments apply in order.

        gawk treats 7 as 3 (it only tests bits 1 and 2), while mawk needs
        bit 4 to keep RS/ORS at LF instead of CRLF. Pinning 7 keeps the
        fallback-to-awk case correct, where awk may be mawk.
        """
        with mock.patch(
            "interpreter.core.tools.file_edit.platform.system",
            return_value="Windows",
        ):
            args = _gawk_argv("gawk.exe", "prog.awk", "target.bat")
        self.assertEqual(
            args,
            ["gawk.exe", "-v", "BINMODE=7", "-f", "prog.awk", "target.bat"],
        )

    def test_gawk_argv_is_unchanged_off_windows(self):
        """BINMODE is a Windows text-mode concern; POSIX I/O is already binary."""
        with mock.patch(
            "interpreter.core.tools.file_edit.platform.system",
            return_value="Linux",
        ):
            args = _gawk_argv("gawk", "prog.awk", "target.txt")
        self.assertEqual(args, ["gawk", "-f", "prog.awk", "target.txt"])

    def test_run_sed_builds_its_argv_with_the_builder(self):
        """The runner must use the builder, or the flag never reaches sed.

        The builder's flag logic is pinned by the tests above; this only
        checks the wiring, so it need not fake the host platform. The
        resolver is stubbed for the same reason: it probes for a real
        executable and would fail this wiring check on a host without sed.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.txt")
            run_write(target, "foo\n")
            with mock.patch(
                "interpreter.core.tools.file_edit.subprocess.run"
            ) as run_mock:
                completed = mock.Mock(
                    returncode=0, stdout=b"bar\n", stderr=b""
                )
                run_mock.return_value = completed
                with mock.patch(
                    "interpreter.core.tools.file_edit._resolve_sed",
                    return_value="sed",
                ), mock.patch(
                    "interpreter.core.tools.file_edit._sed_argv",
                    return_value=["sentinel-sed-argv"],
                ), mock.patch(
                    "interpreter.core.tools.file_edit"
                    "._atomic_replace_from_stdout"
                ):
                    run_sed(target, "s/foo/bar/")
        self.assertEqual(run_mock.call_args[0][0], ["sentinel-sed-argv"])

    def test_run_gawk_builds_its_argv_with_the_builder(self):
        """The runner must use the builder, or BINMODE never reaches gawk.

        As with sed, the resolver is stubbed so a host without gawk cannot
        turn this wiring check into a FileNotFoundError.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.txt")
            run_write(target, "foo\n")
            with mock.patch(
                "interpreter.core.tools.file_edit.subprocess.run"
            ) as run_mock:
                completed = mock.Mock(
                    returncode=0, stdout=b"bar\n", stderr=b""
                )
                run_mock.return_value = completed
                with mock.patch(
                    "interpreter.core.tools.file_edit._resolve_gawk",
                    return_value="gawk",
                ), mock.patch(
                    "interpreter.core.tools.file_edit._gawk_argv",
                    return_value=["sentinel-gawk-argv"],
                ), mock.patch(
                    "interpreter.core.tools.file_edit"
                    "._atomic_replace_from_stdout"
                ):
                    run_gawk(target, "{ print }")
        self.assertEqual(run_mock.call_args[0][0], ["sentinel-gawk-argv"])

@unittest.skipUnless(shutil.which("yq"), "yq not installed")
class TestRunYq(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        yq = shutil.which("yq")
        if not yq:
            raise unittest.SkipTest("yq not installed")
        try:
            _assert_mikefarah_yq(yq)
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_yq_argv_uses_inline_expression_not_from_file(self):
        # Regression: -f / --from-file exited 0 but did not apply the expression.
        yq = shutil.which("yq")
        for args in _yq_eval_argv_candidates(yq, ".server.port = 9090", "/tmp/a.yaml"):
            self.assertNotIn("-f", args)
            self.assertNotIn("--from-file", args)
            self.assertIn(".server.port = 9090", args)

    def test_run_yq_multiline_expression(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "data.json")
            run_write(target, '{"value": 1}\n')
            run_yq(
                target,
                ".value = (\n  .value + 1\n)\n",
            )
            data = json.loads(open(target, encoding="utf-8").read())
            self.assertEqual(data["value"], 2)

    def test_run_yq_yaml_in_place_not_stdout_only(self):
        # Regression: eval -i -f exited 0 but left the file unchanged (2026-05-24).
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "config.yaml")
            run_write(
                target,
                "server:\n  port: 8080\n  host: localhost\n",
            )
            self.assertEqual(run_yq(target, ".server.port = 9090"), "yq: OK")
            text = open(target, encoding="utf-8").read()
            self.assertIn("9090", text)
            self.assertNotIn("8080", text)

    def test_run_yq_chained_updates_on_one_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "app.yaml")
            run_write(target, "version: '1.0'\ndebug: false\n")
            run_yq(target, '.version = "2.0" | .debug = true')
            text = open(target, encoding="utf-8").read()
            self.assertIn("2.0", text)
            self.assertIn("true", text)

    def test_dry_run_yq_does_not_modify_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "config.yaml")
            original = "server:\n  port: 8080\n"
            run_write(target, original)
            preview = dry_run_edit("yq", ".server.port = 9090", target)
            self.assertTrue(preview["ok"])
            self.assertIn("9090", preview["output"])
            self.assertEqual(open(target, encoding="utf-8").read(), original)

    def test_run_yq_uses_atomic_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "config.yaml")
            run_write(target, "port: 8080\n")
            with mock.patch(
                "interpreter.core.tools.file_edit._run_yq_eval"
            ) as eval_mock:
                eval_mock.return_value = mock.Mock(
                    returncode=0, stdout=b"port: 9090\n", stderr=b""
                )
                with mock.patch(
                    "interpreter.core.tools.file_edit._atomic_replace_from_stdout"
                ) as replace_mock:
                    run_yq(target, ".port = 9090")
            replace_mock.assert_called_once_with(target, b"port: 9090\n")


@unittest.skipUnless(shutil.which("patch"), "patch not installed")
class TestRunPatch(unittest.TestCase):
    def test_run_patch_unified_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.txt")
            run_write(target, "foo\nbar\n")
            diff = (
                f"--- {os.path.basename(target)}\n"
                f"+++ {os.path.basename(target)}\n"
                "@@ -1,2 +1,2 @@\n"
                "-foo\n"
                "+baz\n"
                " bar\n"
            )
            run_patch(target, diff)
            self.assertEqual(open(target, encoding="utf-8").read(), "baz\nbar\n")

    def test_run_patch_edits_a_copy_and_replaces_the_target_atomically(self):
        """patch edits a same-named copy elsewhere; the result lands atomically.

        patch used to run with cwd in the target's directory, editing the
        target itself, so the file changed before anyone knew whether the
        patch would succeed. It now runs in its own temp directory on a copy
        with the target's basename (so its messages name the user's file), and
        the result reaches the target only through _atomic_replace_from_stdout,
        whose temp sibling in the target's directory keeps the final rename on
        the target's drive, the Windows cross-drive constraint.
        """
        from interpreter.core.tools import file_edit

        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.txt")
            run_write(target, "foo\nbar\n")
            diff = (
                "--- demo.txt\n+++ demo.txt\n"
                "@@ -1,2 +1,2 @@\n"
                "-foo\n"
                "+baz\n"
                " bar\n"
            )
            with mock.patch.object(
                file_edit.subprocess, "run", wraps=file_edit.subprocess.run
            ) as run_mock, mock.patch.object(
                file_edit,
                "_atomic_replace_from_stdout",
                wraps=file_edit._atomic_replace_from_stdout,
            ) as replace_mock:
                run_patch(target, diff)
            cwd = run_mock.call_args.kwargs["cwd"]
            self.assertNotEqual(os.path.realpath(cwd), os.path.realpath(tmp))
            self.assertEqual(run_mock.call_args.args[0][-1], "demo.txt")
            replace_mock.assert_called_once_with(target, b"baz\nbar\n")
            self.assertEqual(Path(target).read_bytes(), b"baz\nbar\n")


class TestPatchFailureParsing(unittest.TestCase):
    def test_bsd_failure_is_recognized_and_reject_path_stripped(self):
        """BSD/macOS patch failures still get the trailing-context hint.

        BSD patch prints lowercase "1 out of 1 hunks failed--saving rejects to
        mod.py.rej", without GNU's uppercase FAILED or the word "file". The
        summary must still be recognized and the removed reject path must not
        leak into the message.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "mod.py")
            Path(target).write_text(
                "import os\nimport sys\nimport json\n\n\ndef helper():\n    return 1\n",
                encoding="utf-8",
            )
            diff = (
                "--- mod.py\n"
                "+++ mod.py\n"
                "@@ -1,3 +1,4 @@\n"
                " import os\n"
                " import sys\n"
                " import json\n"
                "+import re\n"
            )
            result = mock.Mock(
                returncode=1,
                stdout=b"",
                stderr=b"1 out of 1 hunks failed--saving rejects to mod.py.rej\n",
            )
            with self.assertRaises(RuntimeError) as caught:
                _raise_patch_failure(result, diff, target)
            message = str(caught.exception)
            self.assertIn("1 out of 1 hunks failed", message)
            self.assertIn("fewer than two unchanged", message)
            self.assertNotIn("saving rejects", message)
            self.assertNotIn("mod.py.rej", message)


@unittest.skipUnless(shutil.which("patch"), "patch not installed")
class TestPatchFailureDiagnostics(unittest.TestCase):
    """Failures must name the mistake, not just report that patch said no.

    Every case here is something a model actually submitted. GNU patch's own
    diagnostics ("malformed patch at line 11", "Only garbage was found") name
    the symptom rather than the cause, so the same diff gets re-submitted
    corrected in the wrong direction -- in one logged case the hunk header was
    "fixed" to match a number patch had itself invented.
    """

    def _target(self, tmp, body="import os\nimport sys\nimport json\n\n\ndef helper():\n    return 1\n"):
        target = os.path.join(tmp, "mod.py")
        run_write(target, body)
        return target

    def test_begin_patch_envelope_is_explained(self):
        """A '*** Begin Patch' envelope gets a message naming the envelope.

        This is another tool's patch format. patch cannot parse it and says only
        "Only garbage was found in the patch input", which reads as a corrupt
        diff rather than a wrapped one, so the model re-sends the same envelope.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = self._target(tmp)
            diff = (
                "*** Begin Patch\n"
                f"*** Update File: {os.path.basename(target)}\n"
                "@@ 4,2 +4,3 @@\n"
                " def helper():\n"
                "     return 1\n"
                "+    pass\n"
                "*** End Patch\n"
            )
            with self.assertRaises(RuntimeError) as caught:
                run_patch(target, diff)
            message = str(caught.exception)
            self.assertIn("Begin Patch", message)
            self.assertIn("bare unified diff", message)

    def test_hunk_without_trailing_context_is_explained(self):
        """A hunk ending in '+' mid-file is explained with the trailing-context rule.

        Verified against patch 2.8: a hunk whose final body line is an addition
        is rejected mid-file at any amount of leading context, and accepted once
        one unchanged context line follows it. patch reports only "malformed
        patch at line N", leaving the model nothing to act on.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = self._target(tmp)
            # Insert after "import json" (line 3) with no trailing context,
            # while the file clearly continues past line 3.
            diff = (
                f"--- {os.path.basename(target)}\n"
                f"+++ {os.path.basename(target)}\n"
                "@@ -1,3 +1,4 @@\n"
                " import os\n"
                " import sys\n"
                " import json\n"
                "+import re\n"
            )
            with self.assertRaises(RuntimeError) as caught:
                run_patch(target, diff)
            message = str(caught.exception)
            self.assertIn("fewer than two unchanged", message)
            self.assertIn("end-of-file", message)

    def test_wrong_context_does_not_get_the_trailing_context_hint(self):
        """A hunk aimed at the wrong text is told that, not blamed on context depth.

        The trailing-context hint is only correct when the context really is in
        the file. Given a hunk whose context matches nothing, naming context
        depth sends the caller off padding a hunk that can never apply -- a
        confident wrong answer is worse than none, because it gets acted on.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = self._target(tmp)
            diff = (
                f"--- {os.path.basename(target)}\n"
                f"+++ {os.path.basename(target)}\n"
                "@@ -1,4 +1,5 @@\n"
                " totally wrong line\n"
                " nothing like this\n"
                " nor this one\n"
                " \n"
                "+added line\n"
                "\n\n"
            )
            with self.assertRaises(RuntimeError) as caught:
                run_patch(target, diff)
            message = str(caught.exception)
            self.assertNotIn("fewer than two unchanged", message)
            self.assertIn("did not match the file", message)

    def test_failure_message_does_not_point_at_a_deleted_rej_file(self):
        """The message must not name a .rej file, because the file is removed.

        patch always reports 'saving rejects to file X.rej', and the artifact is
        cleaned up immediately afterwards. Passed through unmodified, the message
        points the user at a file that does not exist -- and at the same time
        discards the reject, which is the only side-by-side of the hunk against
        the file's real lines.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = self._target(tmp)
            diff = (
                f"--- {os.path.basename(target)}\n"
                f"+++ {os.path.basename(target)}\n"
                "@@ -1,4 +1,5 @@\n"
                " totally wrong line\n"
                " nothing like this\n"
                " nor this one\n"
                " \n"
                "+added line\n"
                "\n\n"
            )
            with self.assertRaises(RuntimeError) as caught:
                run_patch(target, diff)
            message = str(caught.exception)
            self.assertNotIn("saving rejects to file", message)
            self.assertFalse(
                (Path(tmp) / (os.path.basename(target) + ".rej")).exists()
            )
            # The reject's content is preserved in the message instead.
            self.assertIn("totally wrong line", message)


    def test_same_hunk_with_two_trailing_context_lines_applies(self):
        """Adding two trailing context lines makes the identical hunk apply.

        The counterpart to the diagnostic above: it proves the rule the message
        states is the real one, so the advice given to the model is correct
        rather than merely plausible. Measured on patch 2.8: 0 trailing context
        lines fails, 1 fails, 2 applies, 3 applies.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = self._target(tmp)
            diff = (
                f"--- {os.path.basename(target)}\n"
                f"+++ {os.path.basename(target)}\n"
                "@@ -1,5 +1,6 @@\n"
                " import os\n"
                " import sys\n"
                " import json\n"
                "+import re\n"
                " \n"
                " \n"
            )
            run_patch(target, diff)
            self.assertIn("import re", open(target, encoding="utf-8").read())

    def test_failure_leaves_no_orig_or_rej_beside_the_target(self):
        """A failed patch must not litter the user's directory with .orig/.rej.

        patch writes both as a debugging aid whenever a hunk fails. They land
        next to the file the user asked to edit, and a stale .rej reads as an
        unresolved edit on the next visit. A logged session had to delete both
        by hand.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = self._target(tmp)
            diff = (
                f"--- {os.path.basename(target)}\n"
                f"+++ {os.path.basename(target)}\n"
                "@@ -1,3 +1,4 @@\n"
                " totally different\n"
                " nothing like the file\n"
                " nor this third line\n"
                "+added\n"
            )
            with self.assertRaises(RuntimeError):
                run_patch(target, diff)
            leftovers = sorted(p.name for p in Path(tmp).iterdir())
            self.assertEqual(leftovers, ["mod.py"], f"unexpected leftovers: {leftovers}")

    def test_successful_patch_leaves_no_artifacts(self):
        """Success must be clean too -- no .orig in the user's directory."""
        with tempfile.TemporaryDirectory() as tmp:
            target = self._target(tmp)
            diff = (
                f"--- {os.path.basename(target)}\n"
                f"+++ {os.path.basename(target)}\n"
                "@@ -1,5 +1,6 @@\n"
                " import os\n"
                " import sys\n"
                " import json\n"
                "+import re\n"
                " \n"
                " \n"
            )
            run_patch(target, diff)
            leftovers = sorted(p.name for p in Path(tmp).iterdir())
            self.assertEqual(leftovers, ["mod.py"], f"unexpected leftovers: {leftovers}")


@unittest.skipUnless(shutil.which("sed"), "sed not installed")
class TestDryRunPreviewIsADiff(unittest.TestCase):
    """A dry run must show the change as a diff, not the whole rewritten file.

    Every language here except `patch` is dry-run *without* its in-place flag,
    so what the tool prints is the entire edited file. Re-reading a 4000-line
    file to find the one line that changed is the cost, and it grows with the
    file. These tests pin the diff shape, the context depth, and the two cases
    that must not be mistaken for a change: an edit that changes nothing, and a
    target whose bytes are not text.
    """

    def _file(self, tmp, name="mod.py", lines=40):
        target = os.path.join(tmp, name)
        run_write(target, "".join(f"line {i}\n" for i in range(1, lines + 1)))
        return target

    def test_preview_is_a_unified_diff_not_the_whole_file(self):
        """A one-line edit in a long file previews as a short diff.

        The size is the point: the preview must not scale with the file, or it
        still costs the reader the same scan it was meant to save.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = self._file(tmp, lines=4000)
            out = dry_run_edit("sed", "s/line 2000$/CHANGED/", target)["output"]
            self.assertTrue(out.startswith("--- mod.py"), out[:80])
            self.assertIn("@@ ", out)
            self.assertIn("-line 2000", out)
            self.assertIn("+CHANGED", out)
            self.assertLess(out.count("\n"), 25, f"preview should stay short, got {out.count(chr(10))} lines")

    def test_preview_shows_three_lines_of_context_each_side(self):
        """Enough surrounding context to locate the change, not the whole file.

        Three lines is the unified-diff convention and is what makes the hunk
        readable in isolation; one line would not show what the edit is
        operating on.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = self._file(tmp, lines=40)
            out = dry_run_edit("sed", "s/line 20$/CHANGED/", target)["output"]
            before = out.index("-line 20")
            for n in (19, 18, 17):
                self.assertIn(f" line {n}", out[:before], f"missing leading context line {n}")
            after = out.index("+CHANGED")
            for n in (21, 22, 23):
                self.assertIn(f" line {n}", out[after:], f"missing trailing context line {n}")

    def test_unchanged_trailing_line_is_not_reported_as_modified(self):
        """The final line must not show as -/+ when the edit did not touch it.

        Regression: the preview was built from stripped stdout, so the file's
        trailing newline was dropped and the last line came out as a
        changed-then-identical pair on every single edit.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = self._file(tmp, lines=12)
            out = dry_run_edit("sed", "s/line 5$/CHANGED/", target)["output"]
            self.assertNotIn("-line 12", out)
            self.assertNotIn("+line 12", out)

    def test_edit_that_changes_nothing_says_so_instead_of_dumping_the_file(self):
        """A no-op edit previews as one line, not the entire unchanged file.

        Falling back to raw output here would be the worst case of the old
        behaviour: the reader gets thousands of lines and no signal that nothing
        happened.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = self._file(tmp, lines=2000)
            out = dry_run_edit("sed", "s/no-such-text/other/", target)["output"]
            self.assertIn("no changes", out)
            self.assertLess(out.count("\n"), 3)

    def test_crlf_file_with_nonmatching_pattern_previews_no_changes(self):
        """A CRLF file must not preview as a full-file diff when nothing changed.

        Regression: the preview diffed the universal-newline file read (LF)
        against the tool's raw stdout (CRLF preserved by sed), so every line
        read as removed-and-identical and the user approved a change that did
        not exist. Anchors like ^charlie$ miss on CRLF files because the
        pattern space holds charlie\\r.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "crlf_sed.txt")
            Path(target).write_bytes(b"alpha\r\nBRAVO\r\ncharlie\r\n")
            out = dry_run_edit("sed", "s/^charlie$/CHARLIE/", target)["output"]
            self.assertIn("no changes", out)
            self.assertNotIn("@@ ", out)

    def test_crlf_file_preview_shows_only_the_changed_line(self):
        """A matching edit on a CRLF file previews a minimal diff.

        The style difference itself must not appear: context lines stay
        unprefixed, only the edited line shows as -/+.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "crlf_sed.txt")
            Path(target).write_bytes(b"alpha\r\nBRAVO\r\ncharlie\r\n")
            out = dry_run_edit("sed", "s/charlie/CHARLIE/", target)["output"]
            self.assertIn("@@ ", out)
            self.assertIn("-charlie", out)
            self.assertIn("+CHARLIE", out)
            self.assertNotIn("-alpha", out)
            self.assertNotIn("-BRAVO", out)

    def test_append_preview_on_crlf_file_shows_only_appended_lines(self):
        """Appending to a CRLF file must not preview existing lines as changed.

        Same cause as the sed preview: the combined text keeps CRLF while the
        file read does not, so every existing line read as changed.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "notes.bat")
            Path(target).write_bytes(b"alpha\r\nbravo\r\n")
            out = dry_run_edit("append", "\n\ncharlie\n", target)["output"]
            self.assertIn("@@ ", out)
            self.assertIn("+charlie", out)
            self.assertNotIn("-alpha", out)
            self.assertNotIn("-bravo", out)

    def test_write_preview_identical_crlf_content_reports_no_changes(self):
        """Rewriting a CRLF file with identical CRLF content is a no-op preview."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "same.bat")
            Path(target).write_bytes(b"a\r\nb\r\n")
            preview = dry_run_edit("write", "a\r\nb\r\n", target)
            self.assertIn("no changes", preview["output"])

    def test_undecodable_target_reports_that_no_preview_is_available(self):
        """A non-text target must not produce a fabricated diff.

        difflib over replacement characters would report changes the tool never
        made, and the raw output would decode with U+FFFD, which reads as
        corruption rather than as a preview. Neither is useful, so the preview
        says it is unavailable. The edit itself is unaffected.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "blob.bin")
            with open(target, "wb") as f:
                f.write(b"\xff\xfe\x00\x01not text")
            result = dry_run_edit("sed", "s/not/text/", target)
            self.assertNotIn("@@ ", result["output"])
            self.assertNotIn("\ufffd", result["output"])
            self.assertIn("preview unavailable", result["output"])

    def test_failed_dry_run_on_non_text_target_reports_preview_unavailable(self):
        """BSD sed's failure on a binary target is not shown as a preview error.

        GNU sed exits 0 for a target with invalid UTF-8, while BSD/macOS sed
        exits nonzero with "RE error: illegal byte sequence". Either way there
        is no text diff to show, so the dry run must report that preview is
        unavailable rather than presenting the byte-level error as the result.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "blob.bin")
            Path(target).write_bytes(b"\xff\xfe\x00\x01not text")
            result_mock = mock.Mock(
                returncode=4,
                stdout=b"",
                stderr=b"sed: RE error: illegal byte sequence\n",
            )
            with mock.patch(
                "interpreter.core.tools.file_edit.subprocess.run",
                return_value=result_mock,
            ):
                result = dry_run_edit("sed", "s/not/text/", target)
            self.assertTrue(result["ok"])
            self.assertIn("preview unavailable", result["output"])
            self.assertNotIn("illegal byte sequence", result["output"])
            self.assertNotIn("@@ ", result["output"])

    def test_diff_language_is_used_when_the_preview_is_a_diff(self):
        """The fence language must follow the content, not the edit language.

        Highlighting a diff as Python or YAML paints every +/- line as ordinary
        code, discarding the only cue that says which lines changed.
        """
        from interpreter.terminal_interface.terminal_interface import (
            _looks_like_unified_diff,
        )

        self.assertTrue(
            _looks_like_unified_diff("--- a.py\n+++ a.py\n@@ -1 +1 @@\n-x\n+y\n")
        )
        # A plain file body must not be mistaken for a diff.
        self.assertFalse(_looks_like_unified_diff("x = 1\ny = 2\n"))
        # An error message must not be mistaken for a diff either.
        self.assertFalse(_looks_like_unified_diff("sed: can't read f.txt\n"))


class TestRunAppend(unittest.TestCase):
    def test_append_verbatim_without_separator(self):
        """Append adds no separator: without a leading newline the text joins the last line."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "notes.md")
            run_write(target, "# Title\n")
            run_append(target, "body line\n")
            self.assertEqual(
                open(target, encoding="utf-8").read(), "# Title\nbody line\n"
            )

    def test_append_requires_leading_newline_for_spacing(self):
        """Spacing (e.g. before a markdown header) needs an explicit leading newline."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "notes.md")
            run_write(target, "# Title\n")
            run_append(target, "\n## Section\n")
            self.assertEqual(
                open(target, encoding="utf-8").read(), "# Title\n\n## Section\n"
            )

    def test_append_converts_lf_to_crlf(self):
        """Appending LF text to a CRLF file keeps the file CRLF-only."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "script.bat")
            Path(target).write_bytes(b"@echo off\r\n")
            run_append(target, "echo hi\n")
            data = Path(target).read_bytes()
            self.assertEqual(data, b"@echo off\r\necho hi\r\n")

    def test_append_requires_existing_file(self):
        """Append targets an existing file; it never creates one."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "missing.txt")
            with self.assertRaises(FileNotFoundError):
                run_append(target, "text\n")

    def test_append_rejects_empty_block(self):
        """An empty block is a caller error, not a no-op."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "notes.md")
            run_write(target, "hi\n")
            with self.assertRaises(ValueError):
                run_append(target, "")

    def test_append_dry_run_shows_diff(self):
        """Dry-run previews the appended result as a unified diff."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "notes.md")
            run_write(target, "a\n")
            preview = dry_run_edit("append", "b\n", target)
            self.assertIsNotNone(preview)
            self.assertIn("+b", preview["output"])

    def test_append_via_dispatch(self):
        """run_edit routes append to the append runner."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "notes.md")
            run_write(target, "a\n")
            self.assertTrue(run_edit("append", "b\n", target).startswith("Appended"))


class TestEolConversionNotes(unittest.TestCase):
    def test_write_notes_conversion_only_when_changed(self):
        """The model must see that its block's newlines were altered — but only then.

        Same-style rewrites keep the plain result so existing prompts and tests
        that match on it never see the note.
        """
        with tempfile.TemporaryDirectory() as tmp:
            crlf_target = os.path.join(tmp, "f.bat")
            Path(crlf_target).write_bytes(b"a\r\n")
            out = run_write(crlf_target, "a\nb\n")
            self.assertIn("note:", out)
            self.assertIn("CRLF", out)
            lf_target = os.path.join(tmp, "g.txt")
            Path(lf_target).write_bytes(b"a\n")
            self.assertNotIn("note:", run_write(lf_target, "a\nb\n"))

    def test_append_notes_conversion_only_when_changed(self):
        """Appending LF text to a CRLF file converts the block; the result says so."""
        with tempfile.TemporaryDirectory() as tmp:
            crlf_target = os.path.join(tmp, "f.bat")
            Path(crlf_target).write_bytes(b"a\r\n")
            self.assertIn("note:", run_append(crlf_target, "b\n"))
            lf_target = os.path.join(tmp, "g.txt")
            Path(lf_target).write_bytes(b"a\n")
            self.assertNotIn("note:", run_append(lf_target, "b\n"))

    @unittest.skipUnless(shutil.which("sed"), "sed not installed")
    def test_sed_notes_conversion_only_when_changed(self):
        """sed output needing conversion for a CRLF target is reported, not silent.

        sed preserves existing CRLF pairs, so a plain substitution converts
        nothing (no note); a script introducing bare-LF breaks does convert.
        """
        with tempfile.TemporaryDirectory() as tmp:
            crlf_target = os.path.join(tmp, "f.bat")
            Path(crlf_target).write_bytes(b"echo hi\r\n")
            self.assertNotIn("note:", run_sed(crlf_target, "s/hi/bye/"))
            Path(crlf_target).write_bytes(b"echo hi\r\n")
            out = run_sed(crlf_target, r"s/hi/bye\nsecond/")
            self.assertIn("note:", out)
            self.assertEqual(
                Path(crlf_target).read_bytes(), b"echo bye\r\nsecond\r\n"
            )
            lf_target = os.path.join(tmp, "g.txt")
            Path(lf_target).write_bytes(b"echo hi\n")
            self.assertNotIn("note:", run_sed(lf_target, "s/hi/bye/"))

    @unittest.skipUnless(shutil.which("sed"), "sed not installed")
    def test_sed_preview_warns_of_pending_conversion(self):
        """The human preview warns that applying will convert newlines."""
        with tempfile.TemporaryDirectory() as tmp:
            crlf_target = os.path.join(tmp, "f.bat")
            Path(crlf_target).write_bytes(b"echo hi\r\necho bye\r\n")
            out = dry_run_edit("sed", r"s/hi/HI\nEXTRA/", crlf_target)["output"]
            self.assertIn("@@ ", out)
            self.assertIn("Note:", out)
            self.assertIn("CRLF", out)
            lf_target = os.path.join(tmp, "g.txt")
            Path(lf_target).write_bytes(b"echo hi\necho bye\n")
            out = dry_run_edit("sed", "s/hi/HI/", lf_target)["output"]
            self.assertIn("@@ ", out)
            self.assertNotIn("Note:", out)

    def test_append_preview_warns_of_pending_conversion(self):
        """The append preview warns when the block will be converted on apply."""
        with tempfile.TemporaryDirectory() as tmp:
            crlf_target = os.path.join(tmp, "f.bat")
            Path(crlf_target).write_bytes(b"a\r\n")
            out = dry_run_edit("append", "b\n", crlf_target)["output"]
            self.assertIn("@@ ", out)
            self.assertIn("Note:", out)

    @unittest.skipUnless(shutil.which("patch"), "patch not installed")
    def test_patch_notes_crlf_round_trip(self):
        """A patch applied via the LF round-trip reports the conversion."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "f.bat")
            Path(target).write_bytes(b"a\r\nb\r\n")
            diff = (
                "--- f.bat\n+++ f.bat\n"
                "@@ -1,2 +1,2 @@\n"
                " a\n"
                "-b\n"
                "+B\n"
            )
            self.assertIn("note:", run_patch(target, diff))
            self.assertEqual(Path(target).read_bytes(), b"a\r\nB\r\n")


@unittest.skipUnless(shutil.which("patch"), "patch not installed")
class TestRunPatchCrlf(unittest.TestCase):
    def test_patch_crlf_file_keeps_crlf(self):
        """A patch with LF context applies to a CRLF file without converting it."""
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "script.bat")
            Path(target).write_bytes(b"@echo off\r\necho hi\r\necho bye\r\necho end\r\n")
            diff = (
                "--- script.bat\n+++ script.bat\n"
                "@@ -1,4 +1,4 @@\n"
                " @echo off\n"
                "-echo hi\n"
                "+echo hello\n"
                " echo bye\n"
                " echo end\n"
            )
            run_patch(target, diff)
            data = Path(target).read_bytes()
            self.assertIn(b"echo hello\r\n", data)
            self.assertNotIn(b"\n", data.replace(b"\r\n", b""))

    def test_patch_keeps_lone_cr_on_crlf_file(self):
        """A lone CR away from the hunk survives a patch on a CRLF file.

        A lone CR is data, not a line break (a progress line overwritten in
        place, a legacy CR-only record), and _normalize_to_style leaves it
        alone. Staging the CRLF file for patch used to turn it into LF, and
        the conversion back to CRLF then made it a real line break, so a
        patch to line 1 split line 8 in two.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "log.bat")
            body = b"a\r\nb\r\nc\r\nd\r\ne\r\nf\r\ng\r\nspin 1\r2\r\n"
            Path(target).write_bytes(body)
            diff = (
                "--- log.bat\n+++ log.bat\n"
                "@@ -1,4 +1,4 @@\n"
                "-a\n"
                "+A\n"
                " b\n"
                " c\n"
                " d\n"
            )
            run_patch(target, diff)
            self.assertEqual(
                Path(target).read_bytes(), b"A" + body[1:]
            )

    def test_patch_keeps_crcrlf_sequence_on_untouched_lines(self):
        """A CR immediately before a CRLF pair is data and must survive a patch.

        Staging used to replace every CRLF pair, turning an untouched CRCRLF
        line into CRLF; the commit conversion then treated it as one line
        ending, silently dropping the extra CR.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "log.bat")
            Path(target).write_bytes(b"a\r\nb\r\r\nc\r\n")
            diff = (
                "--- log.bat\n+++ log.bat\n"
                "@@ -1 +1 @@\n"
                "-a\n"
                "+A\n"
            )
            run_patch(target, diff)
            self.assertEqual(Path(target).read_bytes(), b"A\r\nb\r\r\nc\r\n")

    @unittest.skipIf(os.name == "nt", "symlink creation needs privileges on Windows")
    def test_patch_rejects_symlink_target(self):
        """patching a symlink must not replace the link and leave its referent stale."""
        with tempfile.TemporaryDirectory() as tmp:
            referent = Path(tmp) / "real.bat"
            link = Path(tmp) / "link.bat"
            referent.write_bytes(b"old\r\n")
            os.symlink(referent.name, link)
            diff = (
                "--- link.bat\n+++ link.bat\n"
                "@@ -1 +1 @@\n"
                "-old\n"
                "+new\n"
            )
            with self.assertRaisesRegex(ValueError, "symbolic-link"):
                run_patch(str(link), diff)
            self.assertTrue(link.is_symlink())
            self.assertEqual(referent.read_bytes(), b"old\r\n")

    def test_patch_preview_on_crlf_file_accepts_the_diff_the_run_applies(self):
        """The patch dry run on a CRLF file passes when run_patch would apply.

        run_patch stages a CRLF target as LF before patching, because the diff
        is LF. The dry run used to check the original CRLF bytes, so GNU patch
        reported "Hunk #1 FAILED (different line endings)" for a diff the real
        run applies cleanly, and the user was shown a failure for a valid
        edit at the approval prompt. The preview must not touch the target.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "script.bat")
            original = b"@echo off\r\necho hi\r\necho bye\r\necho end\r\n"
            Path(target).write_bytes(original)
            diff = (
                "--- script.bat\n+++ script.bat\n"
                "@@ -1,4 +1,4 @@\n"
                " @echo off\n"
                "-echo hi\n"
                "+echo hello\n"
                " echo bye\n"
                " echo end\n"
            )
            preview = dry_run_edit("patch", diff, target)
            self.assertTrue(preview["ok"], preview["output"])
            self.assertNotIn("FAILED", preview["output"])
            self.assertEqual(Path(target).read_bytes(), original)
            self.assertEqual(sorted(os.listdir(tmp)), ["script.bat"])
            run_patch(target, diff)
            self.assertIn(b"echo hello\r\n", Path(target).read_bytes())


@unittest.skipUnless(shutil.which("patch"), "patch not installed")
class TestRunPatchLeavesTargetIntactUntilSuccess(unittest.TestCase):
    """Until patch has succeeded, the target holds exactly its original bytes.

    run_patch used to stage a CRLF target as LF in place, run patch on the
    target itself, and restore the original bytes on some failure paths. Each
    path the restore missed left the file changed by an edit that was reported
    as failed, or not reported at all. These tests pin the invariant per path.
    """

    CRLF_BODY = b"@echo off\r\necho hi\r\necho bye\r\necho end\r\n"
    CRLF_DIFF = (
        "--- script.bat\n+++ script.bat\n"
        "@@ -1,4 +1,4 @@\n"
        " @echo off\n"
        "-echo hi\n"
        "+echo hello\n"
        " echo bye\n"
        " echo end\n"
    )

    def test_interrupted_patch_leaves_crlf_target_unchanged(self):
        """Ctrl-C while patch runs leaves a CRLF target byte-for-byte intact.

        respond.py catches KeyboardInterrupt around run_edit and keeps the
        session going, so an interrupted edit must not leave the file in a
        state nobody asked for. The restore only caught Exception, so Ctrl-C
        left the target LF-converted: the silent whole-file conversion the
        CRLF handling exists to prevent. The target must also be untouched
        while patch is still running, so a kill at any moment is safe.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "script.bat")
            Path(target).write_bytes(self.CRLF_BODY)
            seen_during_patch = []

            def interrupted(*args, **kwargs):
                seen_during_patch.append(Path(target).read_bytes())
                raise KeyboardInterrupt

            with mock.patch(
                "interpreter.core.tools.file_edit.subprocess.run",
                side_effect=interrupted,
            ):
                with self.assertRaises(KeyboardInterrupt):
                    run_patch(target, self.CRLF_DIFF)
            self.assertEqual(seen_during_patch, [self.CRLF_BODY])
            self.assertEqual(Path(target).read_bytes(), self.CRLF_BODY)

    def test_partially_applied_patch_leaves_lf_target_unchanged(self):
        """When one hunk fails, the hunks that applied do not stay in the file.

        GNU patch applies what it can and exits 1. CRLF targets were restored
        on failure but LF targets were not, so the same error reached the
        model while an LF file kept half the edit, and resending the corrected
        diff then hit already-applied hunks. A failed patch changes nothing.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "nums.txt")
            original = "".join(f"{i}\n" for i in range(1, 31)).encode()
            Path(target).write_bytes(original)
            diff = (
                "--- nums.txt\n+++ nums.txt\n"
                "@@ -1,4 +1,4 @@\n"
                "-1\n"
                "+ONE\n"
                " 2\n"
                " 3\n"
                " 4\n"
                "@@ -20,4 +20,4 @@\n"
                "-not in the file\n"
                "+X\n"
                " 21\n"
                " 22\n"
                " 23\n"
            )
            with self.assertRaises(RuntimeError) as ctx:
                run_patch(target, diff)
            self.assertIn("FAILED", str(ctx.exception))
            self.assertEqual(Path(target).read_bytes(), original)
            self.assertEqual(sorted(os.listdir(tmp)), ["nums.txt"])

    def test_patch_that_deletes_a_crlf_file_leaves_it_deleted(self):
        """A diff to /dev/null deletes the target, CRLF or not.

        GNU patch removes the file for a `+++ /dev/null` diff. The CRLF
        round trip then failed to read the patched file and wrote the
        original bytes back, so run_patch reported success while the file it
        had just deleted was still there.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "old.bat")
            Path(target).write_bytes(b"a\r\nb\r\n")
            diff = (
                "--- old.bat\n+++ /dev/null\n"
                "@@ -1,2 +0,0 @@\n"
                "-a\n"
                "-b\n"
            )
            run_patch(target, diff)
            self.assertFalse(os.path.exists(target))
            self.assertEqual(os.listdir(tmp), [])

    def test_failed_write_while_patching_leaves_target_intact(self):
        """A write error during a patch (e.g. disk full) cannot truncate the target.

        Staging the CRLF target as LF rewrote it in place before patch ran.
        A write that failed partway left a truncated file, and the failure
        was raised before any restore could run. Every write here fails
        after writing half its bytes, the way ENOSPC does.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "script.bat")
            Path(target).write_bytes(self.CRLF_BODY)

            def disk_full(self, data):
                with open(self, "wb") as handle:
                    handle.write(data[: len(data) // 2])
                raise OSError(errno.ENOSPC, "No space left on device")

            with mock.patch.object(Path, "write_bytes", disk_full):
                with self.assertRaises(OSError):
                    run_patch(target, self.CRLF_DIFF)
            self.assertEqual(Path(target).read_bytes(), self.CRLF_BODY)
            self.assertEqual(os.listdir(tmp), ["script.bat"])


class TestPokeScript(unittest.TestCase):
    def test_prepare_script_file_and_quit(self):
        script = _poke_prepare_script("uint8 @ 0#B = 0x58", "/tmp/demo.bin")
        self.assertIn(".file /tmp/demo.bin\n", script)
        self.assertIn("uint8 @ 0#B = 0x58", script)
        self.assertTrue(script.rstrip().endswith(".quit"))

    def test_prepare_script_skips_file_if_present(self):
        script = _poke_prepare_script(".file other.bin\nbyte @ 0#B", "/tmp/demo.bin")
        self.assertEqual(script.count(".file"), 1)
        self.assertIn("other.bin", script)

    def test_prepare_script_does_not_quote_a_path_with_spaces(self):
        """poke's .file takes the rest of the line literally.

        Quoting the path made the quotes part of the filename, so any target
        containing a space failed with 'error: opening "\"/tmp/a b/f.bin\""'.
        """
        script = _poke_prepare_script("uint8 @ 0#B = 0x58", "/tmp/a b/f.bin")
        self.assertIn(".file /tmp/a b/f.bin\n", script)
        self.assertNotIn('"', script.splitlines()[0])


@unittest.skipUnless(shutil.which("poke"), "poke not installed")
class TestRunPokeEdit(unittest.TestCase):
    def test_run_poke_script_includes_quit_and_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "demo.bin")
            Path(target).write_bytes(b"AAAA")
            run_poke(target, "uint8 @ 0#B = 0x58")
            self.assertEqual(Path(target).read_bytes()[0], ord("X"))

    def test_run_poke_edits_a_path_containing_spaces(self):
        """A spaced target must actually be patched, not just quoted.

        The .file line is the only place the path reaches poke, so this covers
        the whole path end to end: temp script, .file line, resulting bytes.
        """
        with tempfile.TemporaryDirectory() as tmp:
            directory = os.path.join(tmp, "a dir", "nested")
            os.makedirs(directory)
            target = os.path.join(directory, "demo file.bin")
            Path(target).write_bytes(b"AAAA")
            run_poke(target, "uint8 @ 0#B = 0x58")
            self.assertEqual(Path(target).read_bytes(), b"XAAA")

    def test_run_poke_edits_a_path_containing_a_quote(self):
        """Quotes and backslashes in the name stay literal.

        Nothing goes through a shell and poke reads .file verbatim, so a name
        like this has to round-trip untouched.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, 'we"ird \\ name.bin')
            Path(target).write_bytes(b"AAAA")
            run_poke(target, "uint8 @ 0#B = 0x58")
            self.assertEqual(Path(target).read_bytes()[0], ord("X"))


class TestRunEditDispatch(unittest.TestCase):
    def test_unknown_language_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "x.txt")
            with self.assertRaises(ValueError) as ctx:
                run_edit("nosuch", "code", target)
            self.assertIn("nosuch", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
