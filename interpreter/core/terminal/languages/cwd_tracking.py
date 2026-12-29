import os
import re
import secrets

from ...utils.shell_chain import replace_null_redirect_target

# Marker the language echoes to report the working directory back to OI.
#
# Named for what it carries. It used to be "##oi_pwd##", which reads as "Open
# Interpreter password" -- and because it uses the same ##tag## shape that
# credential masking uses, a leak of it was indistinguishable from a leaked
# password, and cost a debugging session chasing a credential that was never
# exposed. It is a path probe; say so.
_CWD_MARKER = "##oi_cwd##"
# The stem the echoed marker is built from. Instances echo
# ``##oi_cwd:<16 hex>##`` (see ``_new_cwd_marker``); the fixed constant above is
# retained so the credential-shape guard keeps pinning what a leak would look
# like.
_CWD_MARKER_STEM = "##oi_cwd"
# A cwd echo is only the shell's own if the marker is followed by an absolute
# path and nothing else: "/x", "C:\x", or a UNC "\\server\share".
_ABS_PATH_RE = re.compile(r"^(?:/|[A-Za-z]:[\\/]|\\\\)")


def _new_cwd_marker():
    """A per-session cwd marker: ``##oi_cwd:<16 hex>##``.

    The marker used to be a fixed string, so any output that merely *contained*
    it -- cat-ing a file, grepping this module, a traceback printing the
    constant -- was indistinguishable from the shell's own echo.
    ``_filter_pwd_marker`` then truncated the line at the marker and adopted the
    leftover text as the tracked cwd. A nonce makes that collision impossible
    instead of unlikely.
    """
    return f"{_CWD_MARKER_STEM}:{secrets.token_hex(8)}##"


_EXIT_PREFIX = "##oi_exit:"
_EXIT_CODE_RE = re.compile(r"(\d+)##")


class CwdTrackingMixin:
    """Tracks a persistent shell's working directory and strips redundant ``cd`` prefixes.

    Persistent shell subprocesses (bash, PowerShell, cmd) start in the CLI's
    working directory. LLMs habitually re-emit ``cd /the/path/i'm/already/in``
    at the top of every block — often chained with ``&&``/``;``/``&`` — which
    wastes a round trip and encourages standalone-script thinking. This mixin
    removes those prefixes when they wouldn't change the shell's location.

    The real location is learned two ways: from kept ``cd`` commands, and
    authoritatively from a ``##oi_cwd##<path>`` line the language echoes just
    before its end-of-execution marker (see ``_insert_cwd_marker``), which
    self-corrects tracking if it ever desyncs.

    Subclasses configure:
      ``cd_commands``          recognized ``cd`` spellings (PowerShell adds
                               ``Set-Location``/``sl``; default ``("cd",)``)
      ``cd_ignore_case``       case-insensitive command match (PowerShell)
      ``cd_option_prefixes``   leading option tokens to skip (cmd's ``/d``)
      ``cd_chain_operators``   chaining separators kept after a stripped cd
                               (cmd has no ``;``; default ``("&&", ";", "&")``)
      ``null_device``          shell-specific null sink used when rewriting a
                               bare ``nul`` redirect target (``None`` leaves
                               cmd's real NUL device alone)
      ``shell_quote_style``    ``"posix"`` for shells whose backslash escapes
                               the next character, ``"powershell"`` for
                               PowerShell's backtick/quote-doubling rules
    """

    cd_commands = ("cd",)
    cd_ignore_case = False
    cd_option_prefixes = ()
    cd_chain_operators = ("&&", ";", "&")
    # POSIX shells escape a space in a path as `\ ` (`My\ Documents`). When
    # True, the target is unescaped before comparing to the tracked cwd. Only
    # bash does this; cmd/PowerShell use backslash as a path separator and
    # quote spaces instead, so they must keep the backslashes.
    cd_unescape_backslashes = False
    # `nul` is a real device only in cmd. Bash and PowerShell ordinarily
    # create a file literally named `nul`; rewrite that redirect target.
    null_device = None
    shell_quote_style = "posix"

    # Exit status of the block currently being processed, stashed by
    # _filter_exit_marker and folded into _state_line so the whole
    # outcome-and-location summary is one bracketed line, not two.
    _last_exit_status = None

    def __init__(self):
        self.cwd = os.getcwd()
        # Echoed by this shell and matched by _filter_pwd_marker; unique per
        # instance so user output cannot collide with it.
        self._cwd_marker = _new_cwd_marker()
        # Set by _strip_redundant_cd when it removes cd prefixes; run() yields
        # it as a short console notice so the user sees what was removed.
        self._pending_notice = None

    @property
    def _cd_re(self):
        flags = re.IGNORECASE if self.cd_ignore_case else 0
        pattern = "|".join(re.escape(cmd) for cmd in self.cd_commands)
        return re.compile(rf"^({pattern})\s+(.+)$", flags)

    @property
    def _cd_chain_re(self):
        pattern = "|".join(re.escape(op) for op in self.cd_chain_operators)
        return re.compile(rf"^({pattern})(.*)$")

    # First shell word is the target, where a backslash escapes the next char
    # (`\ ` keeps an escaped space inside the word, so `My\ Documents` is
    # one path, not two tokens). A chain operator (`&&`, `||`, `;`, `&`) may
    # directly follow it (`cd X; cmd`) or after whitespace; the operator is a
    # word terminator, so `cd X;ls` splits as target `X`, chain `;ls`. `||` is
    # split out too so the line can be recognized as a chain and deliberately
    # kept whole (a failed cd would have run the fallback). Any other trailing
    # content (`cd X | wc`, `cd X > f`) leaves the line unparseable and it is
    # left untouched (and never advances the tracked cwd).
    _CD_TARGET_RE = re.compile(
        r"^((?:\\.|[^\s\\;|&])+)(?:\s*((?:&&|\|\||;|&).*))?$"
    )

    def _cwd_marker_echo(self):
        raise NotImplementedError

    def _exit_marker_echo(self):
        """Echo appended after a block to report its exit status, or "" for silence.

        Opt-in per language. bash echoes ``$?``, which POSIX updates after every
        command, so it is correct for each block. PowerShell's
        ``$LASTEXITCODE`` is only written by native commands and survives across
        blocks, so PowerShell resets it to 0 at the start of each block and sets
        1 from its catch (capture-and-reset; see
        ``PowerShell._exit_marker_echo``). cmd's ``%ERRORLEVEL%`` has the same
        stale-state problem and stays silent until it gets the same wiring.
        """
        return ""

    def _state_line(self):
        """One-line report of the shell's working directory, for the model.

        Python gets the equivalent treatment from JupyterLanguage (CWD, imported
        modules, variables, functions) and it is the only reason the model can
        tell that a previous cell did something. Shells were getting nothing: the
        cwd was tracked here and then thrown away -- the ``##oi_cwd##`` marker is
        consumed by ``_filter_pwd_marker`` precisely so the path never reaches the
        model's context -- leaving it to guess after every ``cd``.

        Deliberately cwd only. Shell variables and functions are rarely
        accumulated across turns, and reading them costs a round-trip per
        command. The cwd is already known here, so this is free.

        Not put in the system message: the cwd changes constantly, so a
        stable-looking value there would both churn the prompt cache and go
        stale when a conversation is resumed in a different directory.
        """
        # Exit status first: "how that ended, and here's where we are now".
        # One bracketed line, so metadata never reads as two separate stamps
        # (or as program output).
        status = getattr(self, "_last_exit_status", None)
        if status is None:
            return f"[Shell state: CWD: {self.cwd}]"
        return f"[Exit code: {status} | Shell state: CWD: {self.cwd}]"

    def _insert_cwd_marker(self, code, end_marker):
        """Insert the exit-status and ``##oi_cwd##`` echoes before the end marker.

        The exit echo goes first when the language opts in: the cwd echo is
        itself a command, so a ``$?`` captured after it would read the marker's
        own success instead of the block's status.
        """
        if code.endswith(end_marker):
            body = code[: -len(end_marker)]
            return body + self._exit_marker_echo() + self._cwd_marker_echo() + end_marker
        return code

    def _filter_pwd_marker(self, line):
        """If ``line`` carries the cwd marker, update ``self.cwd``.

        Returns the line with the marker and everything after it removed, or None
        when the whole line was marker (i.e. there is nothing left to display).
        Any other line is returned unchanged so subclass postprocessors still see
        it.

        The marker is *not* anchored to the start of the line. A command whose
        output does not end in a newline -- ``printf 'x'``, ``cat`` of a file
        with no trailing newline, ``command-that-outputs-without-newline`` --
        leaves the shell mid-line when the marker echo runs, so the marker
        arrives glued to the end of that output as::

            no trailing newline##oi_cwd##/home/user/project

        Anchoring at ``^`` then misses it, and both the marker and the absolute
        path leak into the model's context and the user's display. Matching
        anywhere and keeping the text *before* the marker loses nothing: the
        output the command produced is still shown, the path is still consumed,
        and tracking still updates from the same line.
        """
        marker = self._cwd_marker
        if marker not in line:
            return line
        before, _, after = line.partition(marker)
        rest = after.strip().rstrip("\r\n").strip()
        if not _ABS_PATH_RE.match(rest):
            # Not an echo we own (the text merely quotes the marker). Leave the
            # line intact rather than truncate it and adopt the remainder.
            return line
        self.cwd = rest
        before = before.rstrip("\r\n")
        return before or None

    def _filter_exit_marker(self, line):
        """Consume the ``##oi_exit:<n>##`` echo into a stash for the state line.

        The status is always recorded, success included: "no output" plus
        silence leaves the model guessing whether the block worked at all --
        the confusion behind the silent-success cases this exists to end
        (cf. #401, which asks for the same kind of runtime evidence while a
        command is still running). The line itself is not re-emitted here: the
        value rides into ``_state_line`` as ``[Exit code: <n> | Shell state:
        CWD: ...]``, one bracketed stamp instead of two. The marker line is
        discarded (or, when glued to newline-less output, only the text before
        it is kept -- same no-anchoring rule as the cwd marker), and a
        malformed marker passes through untouched so real output is never
        eaten.
        """
        if _EXIT_PREFIX not in line:
            return line
        before, _, after = line.partition(_EXIT_PREFIX)
        match = _EXIT_CODE_RE.match(after)
        if not match:
            return line
        self._last_exit_status = int(match.group(1))
        return before.rstrip("\r\n") or None

    def line_postprocessor(self, line):
        stripped = self._filter_pwd_marker(line)
        if stripped is None:
            return None  # discard the marker from visible output
        # The exit filter consumes its marker: None means "nothing left to
        # display" (the status is stashed for the state line).
        stripped = self._filter_exit_marker(stripped)
        if stripped is None:
            return None
        return self._postprocess_line(stripped)

    def strip_boilerplate(self, code):
        """Return (stripped_code, notice) after safe shell-code normalization.

        Rewrites a bare ``nul`` redirect target to the configured null sink and
        removes redundant cd prefixes. Non-mutating: it does NOT update the
        tracked cwd for kept ``cd`` commands. Called by respond() as a "peek"
        before the code runs — if it advanced ``self.cwd`` here, the actual run
        (preprocess_code) would re-strip the same code and consider those
        ``cd``s redundant, stripping commands that genuinely change
        directories. Only the real run tracks the cwd.
        """
        self._pending_notice = None
        normalized, null_rewritten = self._normalize_null_redirects(code)
        stripped = self._strip_redundant_cd(normalized, track=False)
        notices = []
        if null_rewritten:
            notices.append(self._null_rewrite_notice())
        if self._pending_notice:
            notices.append(self._pending_notice)
        self._pending_notice = "; ".join(notices) if notices else None
        return stripped, self._pending_notice

    def _normalize_null_redirects(self, code):
        """Replace an unsafe bare `nul` redirect target.

        Unlike redundant-code stripping, this safety rewrite is never gated:
        it prevents a harmful file from being created even when
        `strip_redundant_code` is false.
        """
        if self.null_device is None:
            return code, False
        return replace_null_redirect_target(
            code,
            self.null_device,
            powershell=self.shell_quote_style == "powershell",
        )

    def _null_rewrite_notice(self):
        return (
            f"Replaced `nul` with `{self.null_device}` "
            "(a bare `nul` redirect would create a file here)."
        )

    def _postprocess_line(self, line):
        return line

    def _strip_redundant_cd(self, code, track=True):
        """Drop ``cd`` prefixes that wouldn't change the shell's working directory.

        Handles the patterns LLMs actually emit: a standalone ``cd`` to the
        current directory, or ``cd <current-dir>`` chained with ``&&``, ``;`` or
        ``&`` (the ``cd`` prefix is removed and the rest of the line kept).
        ``cd .``-style no-ops, ``cd -`` and ``cd X || fallback`` chains are left
        alone, as are any other targets that don't resolve to the current dir.

        ``track`` gates the side effect of advancing ``self.cwd`` for kept
        ``cd`` commands: pass False when peeking (respond), True during the
        actual run (preprocess_code) so the tracked cwd follows the shell.
        """
        if not getattr(
            getattr(self, "interpreter", None), "strip_redundant_code", True
        ):
            return code
        removed = []
        self._pending_notice = None
        kept_lines = []
        for line in code.split("\n"):
            target, after, ok = self._parse_cd(line)
            if ok and self._is_redundant_cd_target(target, track=track):
                chain = self._cd_chain_re.match(after) if after else None
                if chain:
                    remainder = chain.group(2).strip()
                    if remainder:
                        if track:
                            # The kept chain fragment may itself begin with a cd
                            # (e.g. `cd <cwd> && cd sub && ls` → `cd sub && ls`).
                            # Advance tracking past it so later lines in the same
                            # block are judged against the real shell cwd.
                            rtarget, _, rok = self._parse_cd(remainder)
                            if rok:
                                self._is_redundant_cd_target(rtarget, track=True)
                        kept_lines.append(remainder)
                        removed.append(target)
                    else:
                        # `cd X &&` with nothing after — the chain operator is
                        # a bash syntax error, so the whole line goes; count it
                        # so the removal notice stays accurate.
                        removed.append(target)
                elif not after:
                    removed.append(target)
                    continue  # standalone redundant cd — drop the whole line
                else:
                    kept_lines.append(line)  # cd followed by something unhandled
            else:
                kept_lines.append(line)
        if removed:
            distinct = list(dict.fromkeys(removed))[:4]
            self._pending_notice = (
                f"Removed redundant cd {', '.join(distinct)} (already in that directory)."
            )
        return "\n".join(kept_lines)

    def _parse_cd(self, line):
        """Split ``<cd-cmd> <target>…`` into (target, rest, ok), handling quoted targets."""
        m = self._cd_re.match(line)
        if not m:
            return None, "", False
        rest = m.group(2)
        for opt in self.cd_option_prefixes:
            if rest == opt:
                return None, "", False
            if rest.startswith(opt + " "):
                rest = rest[len(opt) :].lstrip()
        if rest[0] in "\"'":
            quote = rest[0]
            end = rest.find(quote, 1)
            if end == -1:
                return None, "", False
            target = rest[1:end]
            after = rest[end + 1 :].strip()
        else:
            m2 = self._CD_TARGET_RE.match(rest)
            if not m2:
                return None, "", False
            raw_target = m2.group(1)
            if self.cd_unescape_backslashes:
                # Unescape `\ ` -> space and `\\` -> `\` so the target compares
                # against the tracked cwd (which has no shell escapes).
                target = re.sub(r"\\(.)", r"\1", raw_target)
            else:
                target = raw_target
            after = (m2.group(2) or "").strip()
        return target, after, True

    def _is_redundant_cd_target(self, target, track=True):
        if target in (".", "./"):
            return False  # trivial no-op spelling — never emitted, never stripped
        if target == "-":
            return False  # `cd -` goes to OLDPWD, which we don't track
        if target in ("$PWD", "%CD%"):
            # Explicit "already here" markers: `$PWD` (bash/PS) and `%CD%` (cmd)
            # always mean the shell's current dir. They can't be resolved from
            # the client's env, so special-case them.
            return True
        expanded = os.path.expandvars(os.path.expanduser(target))
        absolute = self._abs_target(expanded)
        if os.path.normcase(absolute) == self._resolve_target(self.cwd):
            return True
        # Only trust the new cwd if the directory exists, so a failed `cd`
        # doesn't desync our tracking from the shell's real state. When
        # ``track`` is False (respond's peek), never advance the cwd — the cd
        # hasn't actually run yet. Store the spelling it was given, not the
        # normcased one used for comparison, so the tracked location keeps the
        # case the shell reported. The shell's own `pwd` echo re-syncs it after
        # each block, which normally hides the fold, but the value should not
        # disagree with the spelling it was given in the meantime.
        if track and os.path.isdir(absolute):
            self.cwd = absolute
        return False

    def _abs_target(self, path):
        """Absolute, normalized spelling of ``path``, keeping its original case."""
        return os.path.normpath(os.path.abspath(os.path.join(self.cwd, path)))

    def _resolve_target(self, path):
        """``path`` as an absolute path, case-folded for comparison.

        Separate from ``_abs_target`` because the two differ on Windows, where
        ``normcase`` lowercases: ``C:\\Users`` and ``c:\\users`` are the same
        directory for a redundant-cd check, but the tracked cwd must keep its
        case.
        """
        return os.path.normcase(self._abs_target(path))
