import codecs
import functools
import locale
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from .subprocess_language import SubprocessLanguage

# The launcher splits on C isspace() bytes, not Unicode whitespace.
_JAVA_WHITESPACE = " \t\n\r\f\v"
# Capture the launcher used for the one-time locale availability probe so
# replacing subprocess.Popen to intercept javac/jvm starts cannot hijack it.
_LOCALE_PROBE_POPEN = subprocess.Popen


def _normalized_locale_name(locale_name):
    """Normalize a POSIX locale identifier for availability comparison."""
    return (
        locale_name.strip().lower().replace("-", "_").replace("_", "")
    )


@functools.lru_cache(maxsize=1)
def _available_posix_locales():
    """Return normalized POSIX locales reported by the system locale tool."""
    process = None
    try:
        process = _LOCALE_PROBE_POPEN(
            ["locale", "-a"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        output, _ = process.communicate(timeout=5)
    except (OSError, ValueError, subprocess.SubprocessError):
        if process is not None:
            process.kill()
            process.wait()
        return None
    if process.returncode != 0:
        return None
    return frozenset(
        _normalized_locale_name(line)
        for line in output.splitlines()
        if line.strip()
    )


def _posix_locale_is_available(locale_name):
    """Return whether the configured POSIX locale is installed."""
    if locale_name in ("C", "POSIX"):
        return True
    available = _available_posix_locales()
    if available is None:
        return True
    return _normalized_locale_name(locale_name) in available


def _java_launcher_path_encoding():
    """Return the encoding the Java launcher uses for native path arguments."""
    if os.name == "nt":
        return sys.getfilesystemencoding() or "utf-8"
    locale_name = ""
    for name in ("LC_ALL", "LC_CTYPE", "LANG"):
        value = os.environ.get(name)
        if value:
            locale_name = value
            break
    if not locale_name:
        # With no locale variables set the child inherits the POSIX default C
        # locale. Python's UTF-8 mode is not visible to the Java launcher.
        return "ascii"
    if locale_name in ("C", "POSIX"):
        return "ascii"
    if not _posix_locale_is_available(locale_name):
        # Java falls back to the C locale when setlocale() cannot install the
        # configured locale, regardless of the name's charset suffix.
        return "ascii"
    lowered = locale_name.lower()
    if "utf-8" in lowered or "utf8" in lowered:
        return "utf-8"
    if "." in locale_name:
        codec = locale_name.split(".", 1)[1].split("@", 1)[0]
        try:
            codecs.lookup(codec)
            return codec
        except LookupError:
            pass
    try:
        return locale.getpreferredencoding(False) or "ascii"
    except Exception:
        return "ascii"


def _java_staging_path_is_valid(path):
    """Return whether a staging path is one native-encoding classpath entry."""
    try:
        absolute = os.path.abspath(path)
    except OSError:
        return False
    if os.pathsep in absolute:
        return False
    try:
        absolute.encode(_java_launcher_path_encoding())
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def _create_java_staging_directory():
    """Create a private workdir whose absolute path is one classpath entry."""
    candidates = []
    for name in ("TMPDIR", "TEMP", "TMP"):
        value = os.environ.get(name)
        if value:
            candidates.append(value)
    try:
        candidates.append(tempfile.gettempdir())
    except Exception:
        pass
    if os.name != "nt":
        candidates.append("/tmp")
    try:
        candidates.append(os.getcwd())
    except OSError:
        pass

    seen = set()
    last_error = None
    for candidate in candidates:
        try:
            absolute = os.path.abspath(candidate)
        except OSError:
            continue
        if absolute in seen or not _java_staging_path_is_valid(absolute):
            continue
        seen.add(absolute)
        try:
            directory = tempfile.TemporaryDirectory(
                prefix="oi-java-", dir=absolute
            )
        except OSError as error:
            last_error = error
            continue
        if _java_staging_path_is_valid(directory.name):
            return directory
        directory.cleanup()
    # Preserve the legacy TemporaryDirectory error/fallback path when none of
    # the usual writable locations can provide a representable classpath.
    if last_error is not None:
        raise last_error
    directory = tempfile.TemporaryDirectory(prefix="oi-java-")
    if _java_staging_path_is_valid(directory.name):
        return directory
    directory.cleanup()
    raise RuntimeError(
        "Could not create a Java staging directory whose absolute path is a "
        "single classpath entry."
    )



def _split_java_options(text, *, argfile=False):
    """Tokenize a Java launcher option string like the JVM launcher.

    Quotes group whitespace, adjacent quoted pieces join the same token, and
    backslashes are ordinary path characters rather than shell escapes. Java
    argument files additionally treat an unquoted ``#`` as a line comment and
    decode backslash escapes inside quotes.
    """
    tokens = []
    token = []
    started = False
    quote = None
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if quote is not None:
            if char == quote:
                quote = None
            elif argfile and char == "\\":
                # Java argument files decode escapes inside quotes; the
                # environment variable's parser keeps them literal.
                if index + 1 < length:
                    escaped = text[index + 1]
                    if escaped in "\r\n":
                        # A quoted backslash-newline folds away the newline and
                        # the next line's leading indentation.
                        index += 2
                        if escaped == "\r" and index < length and text[index] == "\n":
                            index += 1
                        while index < length and text[index] in " \t":
                            index += 1
                        continue
                    token.append(
                        {
                            "n": "\n",
                            "r": "\r",
                            "t": "\t",
                            "f": "\f",
                        }.get(escaped, escaped)
                    )
                    index += 1
                else:
                    token.append("\\")
            elif argfile and char in "\r\n":
                # An unescaped newline ends an argument-file token even while
                # a quote is open; the launcher does not carry the quote to the
                # following line.
                tokens.append("".join(token))
                token = []
                started = False
                quote = None
                index += 1
                if char == "\r" and index < length and text[index] == "\n":
                    index += 1
                continue
            else:
                token.append(char)
            started = True
            index += 1
            continue
        if argfile and char == "#":
            token = []
            started = False
            while index < length and text[index] not in "\r\n":
                index += 1
            continue
        if char in "'\"":
            quote = char
            started = True
        elif char in _JAVA_WHITESPACE:
            if started:
                tokens.append("".join(token))
                token = []
                started = False
        else:
            token.append(char)
            started = True
        index += 1
    if started:
        tokens.append("".join(token))
    return tokens


def _expand_java_argument_files(tokens):
    """Inline readable top-level ``@argument-file`` entries once in option order."""
    expanded = []
    for token in tokens:
        if token.startswith("@@"):
            # The launcher uses a doubled leading @ to spell a literal option
            # that begins with @, without treating it as an argument file.
            expanded.append(token[1:])
            continue
        if token.startswith("@") and len(token) > 1:
            path = token[1:]
            try:
                if not os.path.isfile(path):
                    expanded.append(token)
                    continue
                with open(path, "r", encoding="utf-8", errors="replace") as file:
                    file_tokens = _split_java_options(file.read(), argfile=True)
            except OSError:
                expanded.append(token)
                continue
            # The Java launcher does not recursively expand @tokens read from
            # an argument file; they remain literal option values.
            expanded.extend(file_tokens)
        else:
            expanded.append(token)
    return expanded


def _quote_java_env_value(value):
    """Quote a value so Java's environment option parser keeps it one token."""
    if not value or not any(char.isspace() or char in "'\"" for char in value):
        return value
    if '"' not in value:
        return f'"{value}"'
    if "'" not in value:
        return f"'{value}'"
    # Environment option parsing joins adjacent quoted pieces. Represent a
    # literal double quote with single quotes and quote the other pieces with
    # double quotes, which also preserves backslashes verbatim.
    pieces = []
    for index, part in enumerate(value.split('"')):
        if index:
            pieces.append("'\"'")
        if part:
            pieces.append(f'"{part}"')
    return "".join(pieces)


def _java_launch_environment(staging_directory):
    """Return a launch environment preserving a _JAVA_OPTIONS classpath override."""
    options = os.environ.get("_JAVA_OPTIONS")
    if not options:
        return None
    tokens = _expand_java_argument_files(_split_java_options(options))
    override = None
    for token in tokens:
        if token == "-Djava.class.path":
            override = ""
        elif token.startswith("-Djava.class.path="):
            override = token.split("=", 1)[1]
    if override is None:
        return None
    # An empty -Djava.class.path means the working directory; retain that entry
    # so staged classes can still load helpers from the current directory.
    if not override:
        override = os.curdir
    classpath = os.pathsep.join([staging_directory, override])
    environment = os.environ.copy()
    environment["_JAVA_OPTIONS"] = (
        f"{options} -Djava.class.path={_quote_java_env_value(classpath)}"
    )
    return environment


def _java_options_classpath_spec(options):
    """Return the last classpath value and whether it came from a property."""
    tokens = _expand_java_argument_files(_split_java_options(options))
    override = None
    from_property = False
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "-Djava.class.path":
            override = ""
            from_property = True
        elif token.startswith("-Djava.class.path="):
            override = token.split("=", 1)[1]
            from_property = True
        elif token in ("-cp", "-classpath", "--class-path"):
            if index + 1 < len(tokens):
                override = tokens[index + 1]
                from_property = False
                index += 1
        elif token.startswith(("-cp", "-classpath=", "--class-path=")):
            if token.startswith("-cp"):
                override = token[3:]
            else:
                override = token.split("=", 1)[1]
            from_property = False
        index += 1
    return override, from_property


def _java_options_classpath(options):
    """Return the last classpath option in a Java environment option string."""
    return _java_options_classpath_spec(options)[0]


def _effective_launcher_classpath_spec():
    """Return the launcher classpath and whether it came from a Java property."""
    # JDK_JAVA_OPTIONS takes precedence over both CLASSPATH and
    # JAVA_TOOL_OPTIONS; an explicitly set CLASSPATH (including an empty value
    # meaning the current directory) also wins over JAVA_TOOL_OPTIONS.
    options = os.environ.get("JDK_JAVA_OPTIONS")
    if options:
        override, from_property = _java_options_classpath_spec(options)
        if override is not None:
            return override, from_property
    classpath = os.environ.get("CLASSPATH")
    if classpath is not None:
        # An explicitly empty CLASSPATH means the current directory; it still
        # takes precedence over a JAVA_TOOL_OPTIONS classpath property.
        return classpath, False
    options = os.environ.get("JAVA_TOOL_OPTIONS")
    if options:
        override, from_property = _java_options_classpath_spec(options)
        if override is not None:
            return override, from_property
    return os.curdir, False


def _effective_launcher_classpath():
    """Return the classpath the Java launcher would use before our -cp flag."""
    return _effective_launcher_classpath_spec()[0]


def _launcher_classpath_with_staging(staging_directory):
    """Prepend staging while preserving property-sourced wildcard semantics."""
    override, from_property = _effective_launcher_classpath_spec()
    if from_property and override:
        entries = []
        for entry in override.split(os.pathsep):
            if entry.endswith("*"):
                # A -Djava.class.path entry is literal, while the same token in
                # -cp is a launcher wildcard. Point wildcard-looking entries at
                # the literal directory itself so -cp cannot expand them.
                entry = entry + os.sep + "."
            entries.append(entry)
        override = os.pathsep.join(entries)
    return os.pathsep.join([staging_directory, override])

class Java(SubprocessLanguage):
    file_extension = "java"
    name = "Java"

    def __init__(self):
        super().__init__()
        self.start_cmd = None  # We will handle the start command in the run method

    def preprocess_code(self, code):
        return preprocess_java(code)

    def line_postprocessor(self, line):
        # Clean up output from javac and java
        return line.strip()

    def detect_active_line(self, line):
        if "##active_line" in line:
            return int(line.split("##active_line")[1].split("##")[0])
        return None

    def detect_end_of_execution(self, line):
        return "##end_of_execution##" in line

    def run(self, code):
        return self._run(code, None)

    def begin_run(self, code, admission):
        return self._run(code, admission)

    def _run(self, code, admission):
        workdir = None

        def start_process(cmd, *, activate=False, env=None):
            if admission is None:
                return subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )
            started = {}

            def spawn():
                started["process"] = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                )

            admitted = (
                admission.dispatch(spawn)
                if activate
                else admission.run_if_current(spawn)
            )
            if not admitted:
                return None
            return started["process"]

        try:
            # Extract the class name from the code
            match = re.search(r'class\s+(\w+)', code)
            if not match:
                yield {
                    "type": "console",
                    "format": "output",
                    "content": "Error: No class definition found in the provided code."
                }
                return

            class_name = match.group(1)
            staged = {}

            def stage_source():
                # Each run gets its own directory so a rejected or overlapping
                # run can only ever clean up files it created itself.
                directory = _create_java_staging_directory()
                staged["workdir"] = directory
                source_path = os.path.join(directory.name, f"{class_name}.java")
                with open(source_path, "w", newline='\n') as file:
                    file.write(code)
                staged["source"] = source_path

            if admission is None:
                stage_source()
            elif not admission.run_if_current(stage_source):
                return
            workdir = staged["workdir"]
            source_path = staged["source"]

            # Compile the Java code
            compile_process = start_process(
                ["javac", "-d", workdir.name, source_path]
            )
            if compile_process is None:
                return

            stdout, stderr = compile_process.communicate()

            if compile_process.returncode != 0:
                yield {
                    "type": "console",
                    "format": "output",
                    "content": f"Compilation Error:\n{stderr}"
                }
                return

            # Run the compiled Java code. Only this launch activates the run
            # token; staging and compilation stay revocable until the JVM starts.
            classpath = _launcher_classpath_with_staging(workdir.name)
            run_process = start_process(
                ["java", "-cp", classpath, class_name],
                activate=True,
                env=_java_launch_environment(workdir.name),
            )
            if run_process is None:
                return

            stdout_thread = threading.Thread(
                target=self.handle_stream_output,
                args=(run_process.stdout, False),
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=self.handle_stream_output,
                args=(run_process.stderr, True),
                daemon=True,
            )

            stdout_thread.start()
            stderr_thread.start()

            stdout_thread.join()
            stderr_thread.join()

            run_process.wait()
            self.done.set()

            while True:
                if not self.output_queue.empty():
                    yield self.output_queue.get()
                else:
                    time.sleep(0.1)
                try:
                    output = self.output_queue.get(timeout=0.3)
                    yield output
                except queue.Empty:
                    if self.done.is_set():
                        for _ in range(3):
                            if not self.output_queue.empty():
                                yield self.output_queue.get()
                            time.sleep(0.2)
                        break

        except Exception as e:
            yield {
                "type": "console",
                "format": "output",
                "content": f"{traceback.format_exc()}"
            }
        finally:
            if workdir is not None:
                workdir.cleanup()

def preprocess_java(code):
    """
    Add active line markers
    Add end of execution marker
    """
    lines = code.split("\n")
    processed_lines = []

    for i, line in enumerate(lines, 1):
        # Add active line print
        processed_lines.append(f'System.out.println("##active_line{i}##");')
        processed_lines.append(line)

    # Join lines to form the processed code
    code = "\n".join(processed_lines)

    # Add end of execution marker
    code += '\nSystem.out.println("##end_of_execution##");'
    return code
