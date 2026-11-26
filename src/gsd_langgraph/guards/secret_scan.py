"""Static analysis of secret-file reads (the scanner behind :mod:`gsd_langgraph.guards.secret_read`).

A port of the analysis in ``gsd-core/hooks/gsd-secret-read-guard.js``: the secret-name predicate, the
Grep glob analysis and the two-pass Bash scan.  Upstream's reasoning, which the port keeps:

*Names.*  A name is secret when its basename (case-folded, trailing dots and spaces stripped, because
Win32 treats those as aliases) is ``.env``, ``.secrets`` or ``.env.<suffix>``, except when the suffix's
final extension is ``example``, ``sample``, ``template`` or ``dist``.  A token containing ``:`` is also
tested on the part after its last ``:``, so ``git show HEAD:.env`` is caught without parsing git.

*Bash.*  The scan is a two-pass token walk and not a shell.  Pass one (:func:`tokenize`) tokenizes with
quote state, comments, redirect operators, separators, ``$( )``, backtick and ``<( )`` spans (rescanned as
nested commands to depth 3) and heredocs (one token per body).  Pass two (:meth:`SecretScan.find`) groups
tokens by segment: input redirects are always checked; the command word is located past wrappers and their
options (``sudo -u U``, ``env -i V=x``, ``timeout -s KILL 5`` ...); a closed set of non-reading commands
exempts a segment's operands; ``cp``/``mv``/``ln``/``git`` are deliberately not exempt, apart from the narrow
name-only positions (``--env-file`` under a container runtime, the pathspecs of ``git check-ignore`` /
``ls-files`` / ``rm --cached``, the destination of a one-source ``cp`` or ``mv``).  A shell interpreter's
script is scanned however it arrives (``-c``, a ``<( )`` operand, a heredoc, a here-string, a piped
``echo``/``printf``); ``eval``, ``source`` and ``xargs`` have their own cases.  A command that opens a heredoc
is scanned under three readings of the heredoc (bash 5, bash 3.2 and an older tag reading) and denied if any
finds a read, so a change of reading can add a denial but never remove one.

Documented gaps, as upstream's, because none is statically resolvable: ``$VAR`` indirection, shell
globs (``cat .e*``), interpreter one-liners (``python -c "open('.env')"``), a piped script from a source
that is not ``echo``/``printf``, and wrappers the table does not list.  The promise is no looser than
the permission rules the guard replaces, on plain commands.

This module is pure and synchronous; the project exemptions (``hooks.secret_read_exempt``) arrive as a
predicate computed beforehand by the guard.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

MAX_COMMAND_LENGTH = 1024 * 1024
"""Commands longer than this are denied rather than scanned partially."""

MAX_NESTING_DEPTH = 3
"""Recursion budget for ``$( )``, backtick, ``<( )`` and nested-shell rescans."""

MAX_GLOB_ALTERNATIVES = 64
"""Brace alternatives of a Grep glob beyond which it is denied as too complex."""


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


READ_ONLY_COMMANDS = _words("cat head tail grep egrep fgrep rg wc diff cmp sort uniq cut nl od")
"""A Bash exemption holds only when every command on the line is one of these readers."""

NON_SECRET_ENV_SUFFIXES = _words("example sample template dist")

WRAPPERS: dict[str, dict[str, object]] = {
    "sudo": {
        "short": "aCcDghpRrTtUu",
        "long": (
            "--auth-type --close-from --login-class --chdir --group --host --prompt --chroot --role "
            "--command-timeout --type --other-user --user"
        ).split(),
        "flags": (
            "--askpass --background --bell --edit --help --list --login --non-interactive --preserve-env "
            "--preserve-groups --remove-timestamp --reset-timestamp --set-home --shell --stdin --validate --version"
        ).split(),
    },
    "doas": {"short": "aCu"},
    "env": {"short": "uCSaP", "long": ["--unset", "--chdir", "--split-string", "--argv0"], "assigns": True},
    "nice": {"short": "n", "long": ["--adjustment"]},
    "nohup": {},
    "command": {},
    "time": {"short": "fo", "long": ["--format", "--output"]},
    "timeout": {"short": "sk", "long": ["--signal", "--kill-after"], "operands": 1},
    "stdbuf": {"short": "ioe", "long": ["--input", "--output", "--error"]},
    "setsid": {},
    "exec": {"short": "a"},
}
"""Command-prefix wrappers to look through, from the man pages of sudo, doas, env, nice, time, timeout, stdbuf, setsid
and bash's ``command``/``exec``.  ``short`` are the letters of short options that take a value, ``long`` the long
options that take a separate value word, ``flags`` the no-value long options (so an exact one never prefix-matches a
longer valued one), ``assigns`` that leading ``VAR=value`` words belong to the wrapper, ``operands`` the positional
words after the options.  A wrong entry fails open, so keep it to the man pages."""

NON_READING_COMMANDS = _words(
    "test [ [[ ls stat touch rm chmod chown mkdir basename dirname realpath file echo printf"
)
"""Commands whose ordinary operands are file names, never file contents.  A closed set: anything else is assumed to read."""

CONTAINER_RUNTIMES = _words("docker docker-compose podman nerdctl")
_ENV_FILE_FLAG = re.compile(r"--env-file(=|\Z)")

GIT_PATHSPEC_SUBCOMMANDS: dict[str, dict[str, object]] = {
    "check-ignore": {
        "flags": _words("-q --quiet -v --verbose --stdin -z -n --non-matching --no-index --index"),
    },
    "ls-files": {
        "flags": _words(
            "-z -t -v -f -c --cached -d --deleted -m --modified -o --others -i --ignored -s --stage -k --killed "
            "-u --unmerged --directory --eol --no-empty-directory --resolve-undo --exclude-standard --full-name "
            "--recurse-submodules --error-unmatch --abbrev --debug --deduplicate --sparse"
        ),
    },
    "rm": {
        "flags": _words("--cached -f --force -n --dry-run -q --quiet -r --ignore-unmatch --sparse"),
        "requires": "--cached",
    },
}
"""Git subcommands that report or drop a path's status and never print the file, with their no-value options (git 2.49).
Any other option withdraws the exemption from the whole segment, so an option value is never mistaken for a pathspec."""

GIT_GLOBAL_VALUE_OPTIONS = _words(
    "-C -c --git-dir --work-tree --namespace --config-env --attr-source --shallow-file"
)
GIT_GLOBAL_EQUALS_FORM_OPTIONS = _words(
    "--git-dir --work-tree --namespace --config-env --attr-source --exec-path"
)
GIT_GLOBAL_FLAGS = _words(
    "-p --paginate -P --no-pager --no-replace-objects --no-lazy-fetch --no-optional-locks --no-advice --bare "
    "--literal-pathspecs --glob-pathspecs --noglob-pathspecs --icase-pathspecs"
)
COPY_NAME_ONLY_FLAGS = _words("-f --force -i --interactive -n --no-clobber -v --verbose")
SHELL_INTERPRETERS = _words("bash sh zsh dash ksh su")
SHELL_VALUE_FLAGS = _words("-o -O +o +O --rcfile --init-file")
XARGS_VALUE_FLAGS = _words("-n -I -i -L -l -P -s -d -E -a")
GLOB_PROBES = tuple(
    (
        ".env .secrets .env.local .env.development .env.production .env.staging .env.test "
        ".env.development.local .env.production.local .env.zzq"
    ).split()
)
"""Probe names a Grep glob alternative is matched against: the exact names and stand-ins for the open ``.env.<suffix>`` family."""

_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_DASH_C = re.compile(r"-[A-Za-z]*c\Z")
_GROUPING_SEPS = frozenset({"(", ")", "{", "}"})
_CLAUDE_BINARY = re.compile(r"claude(\.exe)?\Z")
DEBUGGER_AGENT_NAME = "gsd-debugger"


# -- names ------------------------------------------------------------------------------------


def final_extension(name: str) -> str:
    """The segment after the last dot; a name with no dot is its own final extension."""
    if not isinstance(name, str) or name == "":
        return ""
    i = name.rfind(".")
    return name if i == -1 else name[i + 1 :]


def normalize_windows_basename(name: str) -> str:
    """The name without trailing dots and spaces (Win32 aliases of the same file), on every platform."""
    if not isinstance(name, str) or name == "":
        return ""
    return name.rstrip(". ")


def last_segment(token: str) -> str:
    """The last ``/``- or ``\\``-separated segment, ignoring trailing separators."""
    s = re.sub(r"[\\/]+\Z", "", token)
    i = max(s.rfind("/"), s.rfind("\\"))
    return s if i == -1 else s[i + 1 :]


def is_secret_basename(name: str) -> bool:
    """``.env``, ``.secrets`` or ``.env.<suffix>``, template suffixes (final extension) excepted."""
    n = normalize_windows_basename(name)
    if n in (".env", ".secrets"):
        return True
    if n.startswith(".env."):
        suffix = n[len(".env.") :]
        return suffix != "" and final_extension(suffix).lower() not in NON_SECRET_ENV_SUFFIXES
    return False


def names_secret_by_name(token: object) -> bool:
    """True when the token's basename, or that of the part after its last ``:``, is a secret name (case-folded)."""
    if not isinstance(token, str) or token == "":
        return False
    lower = token.lower()
    if is_secret_basename(last_segment(lower)):
        return True
    colon = lower.rfind(":")
    return colon != -1 and is_secret_basename(last_segment(lower[colon + 1 :]))


# -- Grep globs -------------------------------------------------------------------------------


def expand_braces(glob: str) -> list[str] | None:
    """Expand ``{a,b,...}`` (nested allowed), or ``None`` when more than 64 alternatives result.  Malformed braces are literal."""
    open_at = glob.find("{")
    if open_at == -1:
        return [glob]
    depth = 0
    close = -1
    commas: list[int] = []
    for i in range(open_at, len(glob)):
        ch = glob[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                close = i
                break
        elif ch == "," and depth == 1:
            commas.append(i)
    if close == -1:
        return [glob]
    pre, post, inner = glob[:open_at], glob[close + 1 :], glob[open_at + 1 : close]
    parts: list[str] = []
    start = 0
    for c in commas:
        parts.append(inner[start : c - open_at - 1])
        start = c - open_at
    parts.append(inner[start:])
    out: list[str] = []
    for part in parts:
        expanded = expand_braces(pre + part + post)
        if expanded is None:
            return None
        for alt in expanded:
            out.append(alt)
            if len(out) > MAX_GLOB_ALTERNATIVES:
                return None
    return out


def glob_alt_to_regex(alt: str) -> re.Pattern[str]:
    """Anchored expression for one brace-free alternative (``*`` to ``[^/]*``, ``?`` to ``[^/]``, classes passed through)."""
    out = "^"
    i = 0
    while i < len(alt):
        ch = alt[i]
        if ch == "*":
            out += "[^/]*"
        elif ch == "?":
            out += "[^/]"
        elif ch == "[":
            j = alt.find("]", i + 1)
            if j == -1:
                out += "\\["
            else:
                body = alt[i + 1 : j]
                body = "^" + body[1:] if body.startswith("!") else body
                out += "[" + body.replace("\\", "\\\\") + "]"
                i = j
        else:
            out += re.sub(r"[.+^${}()|\\]", lambda m: "\\" + m.group(0), ch)
        i += 1
    return re.compile(out + "$")


def glob_alt_selects_secret(alt: str) -> bool:
    """Does this single alternative select any secret name?

    A pure wildcard (``*``, ``**``) is allowed: Grep already skips gitignored files, so it is equivalent to no glob.
    A literal alternative is classified exactly as Read and Bash classify a name; with a wildcard only the literal prefix
    is known, and the conservative rule applies (a prefix of ``.env.`` or ``.secrets``, or a match of a probe name).
    """
    if alt == "":
        return False
    if re.fullmatch(r"[*?]+", alt):
        return False
    wild = re.search(r"[*?\[]", alt)
    lit = alt if wild is None else alt[: wild.start()]
    if wild is None:
        if is_secret_basename(lit):
            return True
    elif lit.startswith(".env."):
        return True
    if lit != "" and (".env.".startswith(lit) or ".secrets".startswith(lit)):
        return True
    try:
        regex = glob_alt_to_regex(alt)
    except re.error:
        return True  # an unparsable class: Grep would reject it too, and denying is the safe side
    return any(regex.search(probe) for probe in GLOB_PROBES)


def classify_grep_glob(glob: str) -> str | None:
    """``None`` (allowed), ``"secret-read"`` or ``"glob-too-complex"``.  Each brace alternative is judged on its own."""
    segment = last_segment(glob).lower()
    alts = expand_braces(segment)
    if alts is None:
        return "glob-too-complex"
    return "secret-read" if any(glob_alt_selects_secret(a) for a in alts) else None


# -- pass 1: the tokenizer --------------------------------------------------------------------


@dataclass
class Reading:
    """Which reading of a heredoc the scan makes (upstream #5513).

    ``bodies_skipped_in_spans``: bash 5 skips the bodies of heredocs opened inside a ``$( )`` span when it looks for the
    closing parenthesis; bash 3.2.57 (still ``/bin/bash`` on macOS) does not, so a ``)`` in a body line closes the
    substitution.  ``tags_as_words``: an unquoted tag is a bash word (a CR and a substitution belong to it); ``False`` is
    the earlier reading in which the tag stopped at any whitespace.
    """

    bodies_skipped_in_spans: bool = True
    tags_as_words: bool = True


DEFAULT_READING = Reading()


@dataclass
class Token:
    """A token of the scan: ``word``, ``op`` (a redirect; ``read`` for an input one, ``dup`` for ``>&N``), ``sep`` or ``heredoc``."""

    kind: str
    text: str
    quoted: str = "none"
    seg: int = 0
    read: bool = False
    dup: bool = False
    procsub: str | None = None


@dataclass
class HeredocTag:
    """A pending heredoc: its terminator ``tag``, whether it was quoted, ``<<-`` tab stripping, the segment of its ``<<``."""

    tag: str
    quoted: bool
    strip_tabs: bool
    end: int = 0
    seg: int | None = None


@dataclass
class Tokens:
    """The result of :func:`tokenize`: the tokens, and the command strings of the substitutions they contain."""

    tokens: list[Token] = field(default_factory=list)
    nested: list[str] = field(default_factory=list)


def find_paren_close(s: str, i: int, reading: Reading) -> int:
    """The index of the ``)`` closing a ``$(`` / ``<(`` / ``>(`` opened just before ``i`` (``len(s)`` if unterminated).

    Aware of quotes, and of heredocs so that a ``)`` in a quoted string or a heredoc body never closes the span early.
    """
    depth = 1
    heredoc_tags: list[HeredocTag] = []
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "'":
            j = s.find("'", i + 1)
            i = n if j == -1 else j + 1
            continue
        if ch == '"':
            i += 1
            while i < n and s[i] != '"':
                if s[i] == "\\":
                    i += 2
                    continue
                if s[i] == "$" and s[i + 1 : i + 2] == "(":
                    i = find_paren_close(s, i + 2, reading) + 1
                    continue
                if s[i] == "`":
                    j = s.find("`", i + 1)
                    i = n if j == -1 else j + 1
                    continue
                i += 1
            i += 1
            continue
        if ch == "`":
            j = s.find("`", i + 1)
            i = n if j == -1 else j + 1
            continue
        if (
            reading.bodies_skipped_in_spans
            and ch == "<"
            and s[i + 1 : i + 2] == "<"
            and s[i + 2 : i + 3] != "<"
        ):
            tag = read_heredoc_tag(s, i + 2, reading)
            heredoc_tags.append(tag)
            i = tag.end
            continue
        if ch == "\n" and heredoc_tags:
            _, i = consume_heredoc_bodies(s, i + 1, heredoc_tags)
            heredoc_tags = []
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n


_TAG_END_WORDS = re.compile(r"[ \t\n;&|<>()]")
_TAG_END_SPACE = re.compile(r"[\s;&|<>()]")


def read_heredoc_tag(s: str, i: int, reading: Reading) -> HeredocTag:
    """The tag word after ``<<`` / ``<<-`` starting at ``i``.

    An unquoted tag is a bash word: it ends only at a metacharacter (space, tab, newline, ``;&|<>()``), so a carriage
    return belongs to it and a substitution inside it is taken literally.
    """
    strip_tabs = False
    n = len(s)
    if s[i : i + 1] == "-":
        strip_tabs = True
        i += 1
    while s[i : i + 1] in (" ", "\t"):
        i += 1
    quoted = False
    tag = ""
    if s[i : i + 1] in ("'", '"'):
        q = s[i]
        j = s.find(q, i + 1)
        tag = s[i + 1 : n if j == -1 else j]
        quoted = True
        i = n if j == -1 else j + 1
    else:
        if s[i : i + 1] == "\\":
            quoted = True
            i += 1
        stop = _TAG_END_WORDS if reading.tags_as_words else _TAG_END_SPACE
        while i < n and not stop.match(s[i]):
            if not reading.tags_as_words:
                tag += s[i]
                i += 1
                continue
            if s[i] == "$" and s[i + 1 : i + 2] == "(":
                e = find_paren_close(s, i + 2, reading)
                tag += s[i : e + 1]
                i = e + 1
                continue
            if s[i] == "$" and s[i + 1 : i + 2] == "{":
                j = s.find("}", i)
                e = n - 1 if j == -1 else j
                tag += s[i : e + 1]
                i = e + 1
                continue
            if s[i] == "`":
                j = s.find("`", i + 1)
                e = n - 1 if j == -1 else j
                tag += s[i : e + 1]
                i = e + 1
                continue
            tag += s[i]
            i += 1
    return HeredocTag(tag=tag, quoted=quoted, strip_tabs=strip_tabs, end=i)


def consume_heredoc_bodies(
    s: str, i: int, tags: list[HeredocTag]
) -> tuple[list[tuple[str, bool, int | None]], int]:
    """From the start of the line after the heredoc-opening line, one body per pending tag, in order.

    Returns ``(bodies, end)``: each body as ``(text, quoted, seg)``, and the index just past the last terminator line.  An
    unterminated body consumes to the end of the input.
    """
    bodies: list[tuple[str, bool, int | None]] = []
    n = len(s)
    for t in tags:
        body = ""
        terminated = False
        while i < n:
            nl = s.find("\n", i)
            line_end = n if nl == -1 else nl
            line = s[i:line_end]
            i = n if nl == -1 else nl + 1
            probe = re.sub(r"^\t+", "", line) if t.strip_tabs else line
            if probe == t.tag:
                terminated = True
                break
            body += line + "\n"
        bodies.append((body, t.quoted, t.seg))
        if not terminated:
            break
    return bodies, i


def collect_substitutions(body: str, nested: list[str], reading: Reading) -> None:
    """``$( )`` and backtick spans inside an unquoted heredoc body (bash expands them there)."""
    i, n = 0, len(body)
    while i < n:
        if body[i] == "$" and body[i + 1 : i + 2] == "(":
            e = find_paren_close(body, i + 2, reading)
            nested.append(body[i + 2 : e])
            i = e + 1
            continue
        if body[i] == "`":
            j = body.find("`", i + 1)
            e = n if j == -1 else j
            nested.append(body[i + 1 : e])
            i = e + 1
            continue
        i += 1


def tokenize(s: str, reading: Reading = DEFAULT_READING) -> Tokens:
    """Pass one: tokens (``word``, ``op``, ``sep``, ``heredoc``) with segment numbers, and nested command strings."""
    tokens: list[Token] = []
    nested: list[str] = []
    buf = ""
    quoted = "none"
    has_word = False
    seg = 0
    heredocs: list[HeredocTag] = []
    expect_tag: dict[str, bool] | None = None

    def flush() -> None:
        nonlocal buf, quoted, has_word, expect_tag
        if not has_word:
            return
        if expect_tag is not None:
            # Still the ``<<`` segment: flush runs before the newline separator increments it.
            heredocs.append(
                HeredocTag(tag=buf, quoted=quoted != "none", strip_tabs=expect_tag["strip_tabs"], seg=seg)
            )
            expect_tag = None
        else:
            tokens.append(Token("word", buf, quoted, seg))
        buf = ""
        quoted = "none"
        has_word = False

    def sep(text: str) -> None:
        nonlocal seg
        flush()
        tokens.append(Token("sep", text, "none", seg))
        seg += 1

    def op(text: str, read: bool, dup: bool) -> None:
        tokens.append(Token("op", text, "none", seg, read=read, dup=dup))

    i, n = 0, len(s)
    while i < n:
        ch = s[i]

        if ch == "'":
            has_word = True
            if quoted == "none":
                quoted = "single"
            j = s.find("'", i + 1)
            end = n if j == -1 else j
            buf += s[i + 1 : end]
            i = end + 1
            continue

        if ch == '"':
            has_word = True
            if quoted == "none":
                quoted = "double"
            i += 1
            while i < n and s[i] != '"':
                c = s[i]
                if c == "\\" and i + 1 < n and s[i + 1] in '"\\$`\n':
                    if s[i + 1] != "\n":
                        buf += s[i + 1]
                    i += 2
                    continue
                if c == "$" and s[i + 1 : i + 2] == "(":
                    e = find_paren_close(s, i + 2, reading)
                    nested.append(s[i + 2 : e])
                    i = e + 1
                    continue
                if c == "`":
                    j = s.find("`", i + 1)
                    e = n if j == -1 else j
                    nested.append(s[i + 1 : e])
                    i = e + 1
                    continue
                buf += c
                i += 1
            i += 1
            continue

        if ch == "\\":
            if s[i + 1 : i + 2] == "\n":  # line continuation
                i += 2
                continue
            has_word = True
            if i + 1 < n:
                buf += s[i + 1]
            i += 2
            continue

        if ch == "$" and s[i + 1 : i + 2] == "(":
            has_word = True
            e = find_paren_close(s, i + 2, reading)
            nested.append(s[i + 2 : e])
            if expect_tag is not None and reading.tags_as_words:
                buf += s[i : e + 1]  # the tag is taken literally
            i = e + 1
            continue

        if ch == "$" and s[i + 1 : i + 2] == "{":
            has_word = True
            j = s.find("}", i)
            e = n - 1 if j == -1 else j
            buf += s[i : e + 1]
            i = e + 1
            continue

        if ch == "`":
            has_word = True
            j = s.find("`", i + 1)
            e = n if j == -1 else j
            nested.append(s[i + 1 : e])
            if expect_tag is not None and reading.tags_as_words:
                buf += s[i : e + 1]
            i = e + 1
            continue

        if ch in "<>" and s[i + 1 : i + 2] == "(":
            flush()
            e = find_paren_close(s, i + 2, reading)
            inner = s[i + 2 : e]
            nested.append(inner)
            # A word that carries the inner script, so that a shell or `source` operand can reconstruct it.
            tokens.append(Token("word", s[i : e + 1], "none", seg, procsub=inner))
            i = e + 1
            continue

        if ch == "\n":
            sep("\n")
            i += 1
            if heredocs:
                bodies, i = consume_heredoc_bodies(s, i, heredocs)
                for body, body_quoted, body_seg in bodies:
                    # One token per body: the stdin script that only a shell interpreter runs.  Kept out of `words`.
                    tokens.append(Token("heredoc", body, "single" if body_quoted else "none", body_seg or 0))
                    if not body_quoted:
                        collect_substitutions(body, nested, reading)
                heredocs = []
            continue

        # A CR is not a bash metacharacter: inside a heredoc tag it is part of the word.
        if ch == "\r" and expect_tag is not None and has_word and reading.tags_as_words:
            buf += ch
            i += 1
            continue

        if ch in (" ", "\t", "\r"):
            flush()
            i += 1
            continue

        if ch == "#" and not has_word:
            j = s.find("\n", i)
            i = n if j == -1 else j
            continue

        if ch in "<>" or (ch == "&" and s[i + 1 : i + 2] == ">"):
            fd = ""
            if has_word and quoted == "none" and re.fullmatch(r"\d+", buf):
                fd = buf
                buf = ""
                has_word = False
            else:
                flush()
            j = i
            if s.startswith("<<<", j):
                text, j = "<<<", j + 3
            elif s.startswith("<<-", j):
                text, j = "<<-", j + 3
            elif s.startswith("<<", j):
                text, j = "<<", j + 2
            elif s.startswith("&>>", j):
                text, j = "&>>", j + 3
            elif s.startswith("&>", j):
                text, j = "&>", j + 2
            elif s.startswith(">>", j):
                text, j = ">>", j + 2
            elif s.startswith(">|", j):
                text, j = ">|", j + 2
            else:
                text, j = ch, j + 1
            if text in ("<<", "<<-"):
                expect_tag = {"strip_tabs": text == "<<-"}
                i = j
                continue
            dup = False
            if text in ("<", ">") and s[j : j + 1] == "&" and re.match(r"[\d-]", s[j + 1 : j + 2] or ""):
                k = j + 1
                while k < n and re.match(r"[\d-]", s[k]):
                    k += 1
                text += s[j:k]
                j = k
                dup = True
            op(fd + text, text[0] == "<" and text != "<<<", dup)
            i = j
            continue

        # Look ahead first, then record the full operator, so `a || bash` reports `||` and `a | bash` reports `|`.
        if ch == ";":
            text = ";"
            i += 1
            if s[i : i + 1] == ";":
                text = ";;"
                i += 1
            sep(text)
            continue
        if ch == "|":
            text = "|"
            i += 1
            if s[i : i + 1] == "|":
                text = "||"
                i += 1
            elif s[i : i + 1] == "&":
                text = "|&"
                i += 1
            sep(text)
            continue
        if ch == "&":
            text = "&"
            i += 1
            if s[i : i + 1] == "&":
                text = "&&"
                i += 1
            sep(text)
            continue
        if ch in "()":
            sep(ch)
            i += 1
            continue
        if ch in "{}" and not has_word and (i + 1 >= n or re.match(r"[\s;&|)]", s[i + 1])):
            sep(ch)
            i += 1
            continue

        has_word = True
        buf += ch
        i += 1
    flush()
    return Tokens(tokens, nested)


# -- pass 2: evaluation -----------------------------------------------------------------------


@dataclass(frozen=True)
class Command:
    """A resolved command: its lower-cased base name and the operand tokens after it."""

    base: str
    operands: list[Token]


def wrapper_option_width(word: str, spec: dict[str, object]) -> int:
    """How many words the option ``word`` occupies for a wrapper: 2 when it takes a separate value word, else 1."""
    if word.startswith("--"):
        if "=" in word:
            return 1
        flags = spec.get("flags") or []
        if word in flags:  # type: ignore[operator]
            return 1
        longs = spec.get("long") or []
        return 2 if len(word) > 2 and any(opt.startswith(word) for opt in longs) else 1  # type: ignore[attr-defined, union-attr]
    valued = str(spec.get("short") or "")
    for i in range(1, len(word)):
        if word[i] in valued:
            return 2 if i == len(word) - 1 else 1  # `-n5` carries its value
    return 1


def skip_wrapper_args(words: list[Token], start: int, spec: dict[str, object]) -> int:
    """The index of the first word after a wrapper's own options, assignments and positional operands."""
    idx = start
    options_ended = False
    while idx < len(words):
        text = words[idx].text
        if spec.get("assigns") and _ASSIGNMENT.match(text):
            idx += 1
        elif not options_ended and text == "--":
            options_ended = True
            idx += 1
        elif not options_ended and len(text) > 1 and text.startswith("-"):
            idx += wrapper_option_width(text, spec)
        else:
            break
    operands = spec.get("operands")
    if not isinstance(operands, int) or operands <= 0:
        return idx
    idx = min(idx + operands, len(words))
    return idx + 1 if idx < len(words) and words[idx].text == "--" else idx


def resolve_command(words: list[Token]) -> Command | None:
    """The command base and operands after leading assignments and prefix wrappers with their options, or ``None``."""
    idx = 0
    while idx < len(words) and _ASSIGNMENT.match(words[idx].text):
        idx += 1
    while idx < len(words):
        spec = WRAPPERS.get(last_segment(words[idx].text).lower())
        if spec is None:
            break
        idx = skip_wrapper_args(words, idx + 1, spec)
    if idx >= len(words):
        return None
    return Command(last_segment(words[idx].text).lower(), words[idx + 1 :])


def read_only_options_only(base: str, operands: list[Token]) -> bool:
    """False for a per-command option that writes a file or runs a program (``sort -o f``, ``rg --pre``, ``uniq in out``)."""
    positional = 0
    for w in operands:
        t = w.text
        if base == "sort" and (
            re.match(r"-[A-Za-z]*o", t) or re.match(r"--(output|compress-program|files0-from)", t)
        ):
            return False
        if base == "rg" and re.match(r"--(pre|pre-glob|hostname-bin)(=|\Z)", t):
            return False
        if base == "uniq" and not t.startswith("-"):
            positional += 1
    return base != "uniq" or positional <= 1


def is_listed_flag(text: str, flags: frozenset[str]) -> bool:
    """A listed long option, or a short cluster (``-co``) every letter of which is listed; not ``--opt=value``."""
    if text.startswith("--"):
        return text in flags
    return bool(re.fullmatch(r"-[A-Za-z]+", text)) and all(f"-{ch}" in flags for ch in text[1:])


@dataclass
class GitGlobals:
    """``sub``: the subcommand's index (``-1`` when an unlisted option or the end of the words comes first); ``configs``: every ``-c`` value seen."""

    sub: int
    configs: list[str]


def walk_git_globals(operands: list[Token]) -> GitGlobals:
    """Walk git's global options.  Past an unlisted option the subcommand cannot be located, so every later ``-c`` word is collected too."""
    configs: list[str] = []
    k = 0
    while k < len(operands):
        t = operands[k].text
        if not t.startswith("-"):
            return GitGlobals(k, configs)
        if t in GIT_GLOBAL_VALUE_OPTIONS:
            if t == "-c" and k + 1 < len(operands):
                configs.append(operands[k + 1].text)
            k += 2
            continue
        if t in GIT_GLOBAL_FLAGS:
            k += 1
            continue
        eq = t.find("=")
        if t.startswith("--") and eq != -1 and t[:eq] in GIT_GLOBAL_EQUALS_FORM_OPTIONS:
            k += 1
            continue
        j = k + 1
        while j + 1 < len(operands):
            if operands[j].text == "-c":
                j += 1
                configs.append(operands[j].text)
            j += 1
        return GitGlobals(-1, configs)
    return GitGlobals(-1, configs)


def env_file_value_indices(operands: list[Token]) -> set[int]:
    """``--env-file`` and, for the bare flag, the next operand (``--env-file=<value>`` is one word)."""
    exempt: set[int] = set()
    k = 0
    while k < len(operands):
        if _ENV_FILE_FLAG.match(operands[k].text):
            exempt.add(k)
            if "=" not in operands[k].text:
                k += 1
                exempt.add(k)
        k += 1
    return exempt


def git_pathspec_indices(operands: list[Token]) -> set[int]:
    """The pathspec operands of a ``GIT_PATHSPEC_SUBCOMMANDS`` invocation (git permutes options; after ``--`` all are pathspecs)."""
    walked = walk_git_globals(operands)
    spec = None if walked.sub == -1 else GIT_PATHSPEC_SUBCOMMANDS.get(operands[walked.sub].text)
    if spec is None:
        return set()
    pathspecs: set[int] = set()
    required = spec.get("requires") is None
    end_of_options = False
    for k in range(walked.sub + 1, len(operands)):
        t = operands[k].text
        if end_of_options or not t.startswith("-") or t == "-":
            pathspecs.add(k)
        elif t == "--":
            end_of_options = True
        elif not is_listed_flag(t, spec["flags"]):  # type: ignore[arg-type]
            return set()
        elif t == spec.get("requires"):
            required = True
    return pathspecs if required else set()


def copy_destination_indices(operands: list[Token]) -> set[int]:
    """The destination of a one-source ``cp``/``mv``, which is written and never printed.  Options must precede the operands."""
    positional: list[int] = []
    end_of_options = False
    for k, tok in enumerate(operands):
        t = tok.text
        if end_of_options or not t.startswith("-") or t == "-":
            positional.append(k)
        elif positional:
            return set()  # an option or `--` after an operand
        elif t == "--":
            end_of_options = True
        elif not is_listed_flag(t, COPY_NAME_ONLY_FLAGS):
            return set()
    return {positional[1]} if len(positional) == 2 else set()


def name_only_operand_indices(base: str, operands: list[Token]) -> set[int]:
    """Operand indices the command consumes as a name and never as contents; every other operand is still checked."""
    if base in CONTAINER_RUNTIMES:
        return env_file_value_indices(operands)
    if base == "git":
        return git_pathspec_indices(operands)
    if base in ("cp", "mv"):
        return copy_destination_indices(operands)
    return set()


def reconstructed_script(words: list[Token]) -> str | None:
    """The statically knowable stdin of an ``echo``/``printf`` segment (operands joined by a space), else ``None``."""
    cmd = resolve_command(words)
    if cmd is None:
        return None
    if cmd.base == "echo":
        start = 0
        while start < len(cmd.operands) and re.fullmatch(r"-[neE]+", cmd.operands[start].text):
            start += 1
        return " ".join(w.text for w in cmd.operands[start:])
    if cmd.base == "printf":
        return " ".join(w.text for w in cmd.operands)
    return None


def _preceding_op(
    s: int, by_seg: dict[int, list[Token]], sep_after: dict[int, str]
) -> tuple[str | None, int]:
    """The operator joining segment ``s`` to the nearest preceding segment that has words, skipping grouping segments."""
    p = s - 1
    while p >= 0 and not any(t.kind == "word" for t in by_seg.get(p, [])):
        p -= 1
    if p < 0:
        return None, -1
    op: str | None = None
    for q in range(p, s):
        text = sep_after.get(q)
        if text is not None and text not in _GROUPING_SEPS:
            op = text  # the last non-grouping separator wins
    return op, p


def operand_names_secret_with(names_secret: Callable[[str], bool], text: str) -> bool:
    """Does an operand word name a secret file?  ``@file`` and ``--flag=value`` are stripped to the value.

    In a single-dash word the value of a bundled cluster starts right after its run of option characters (``-if.env``
    holds ``.env``, ``-nf=.env`` holds ``.env`` after the ``=``); that value is checked as well as the historical
    two-character strip, so the verdict is never looser than the base one.  The option run also swallows a value's
    leading letters and digits (``-fapp.env`` is denied although ``cat app.env`` is not): a fail-safe false positive.
    """
    v = text
    if v.startswith("@"):
        v = v[1:]
    if v.startswith("--"):
        eq = v.find("=")
        if eq != -1:
            v = v[eq + 1 :]
        return names_secret(v)
    if not re.match(r"-[^-].", v):
        return names_secret(v)
    if names_secret(v[2:]):
        return True
    end = 1
    while end < len(v) and re.match(r"[A-Za-z0-9]", v[end]):
        end += 1
    if end > 2 and names_secret(v[end:]):
        return True
    return v[end : end + 1] == "=" and names_secret(v[end + 1 :])


class SecretScan:
    """One scan of one Bash command.

    ``exempt`` is the project exemption predicate (``hooks.secret_read_exempt``, already resolved against disk and git by
    the guard); it applies to a Bash command only when every command on the line is a plain reader.  ``bash_line`` is set
    for a Bash scan, and ``None`` for a Read or Grep path.
    """

    def __init__(self, exempt: Callable[[str], bool] | None = None, bash_line: str | None = None) -> None:
        self.exempt = exempt
        self.bash_line = bash_line
        self._bash_read_only: bool | None = None
        self.reading = Reading()

    # -- names, with exemptions ---------------------------------------------------------------
    def is_exempt(self, token: str) -> bool:
        """A secret-by-name token that the project listed as exempt (consulted only on the secret-classified branch)."""
        if self.exempt is None:
            return False
        if self.bash_line is not None:
            if self._bash_read_only is None:
                self._bash_read_only = self.line_is_read_only(self.bash_line)
            if self._bash_read_only is not True:
                return False
        try:
            return self.exempt(token) is True
        except Exception:
            return False

    def names_secret(self, token: str) -> bool:
        """True for a secret name that no project exemption covers."""
        return names_secret_by_name(token) and not self.is_exempt(token)

    def operand_names_secret(self, text: str) -> bool:
        """:func:`operand_names_secret_with` for this scan's exemptions."""
        return operand_names_secret_with(self.names_secret, text)

    def line_is_read_only(self, command: str) -> bool:
        """True when every command on the line is a plain reader.  Fails closed: a substitution body, heredoc, process
        substitution, file redirect out, unresolved or unlisted command word, or any exception is false."""
        try:
            tk = tokenize(command, self.reading)
            if tk.nested:
                return False
            by_seg: dict[int, list[Token]] = {}
            for t in tk.tokens:
                if t.kind == "heredoc":
                    return False
                if t.kind == "sep":
                    continue
                if t.kind == "word" and t.procsub is not None:
                    return False
                by_seg.setdefault(t.seg, []).append(t)
            for seg_tokens in by_seg.values():
                words: list[Token] = []
                k = 0
                while k < len(seg_tokens):
                    t = seg_tokens[k]
                    if t.kind == "op":
                        if t.dup:
                            k += 1
                            continue
                        target = seg_tokens[k + 1] if k + 1 < len(seg_tokens) else None
                        if target is None or target.kind != "word":
                            return False
                        k += 2
                        if not t.read and target.text != "/dev/null":
                            return False  # output to a file
                        if t.text.endswith("<<<"):
                            return False
                        continue
                    words.append(t)
                    k += 1
                if not words:
                    return False
                cmd = resolve_command(words)
                if cmd is None or cmd.base not in READ_ONLY_COMMANDS:
                    return False
                if not read_only_options_only(cmd.base, cmd.operands):
                    return False
            return True
        except Exception:
            return False

    # -- the scan -----------------------------------------------------------------------------
    def scan_git_config(self, operands: list[Token], depth: int) -> str | None:
        """Rescan the command-valued ``-c`` keys (``alias.*`` with ``!``, ``diff.external``).

        Deliberately not resolved: config files, ``--config-env``/``GIT_CONFIG_*`` values and other executing keys (diff
        drivers, filters, credential helpers, ssh, gpg).  Those are documented gaps.
        """
        for config in walk_git_globals(operands).configs:
            eq = config.find("=")
            if eq == -1:
                continue
            key = config[:eq].lower()
            value = config[eq + 1 :]
            if key.startswith("alias.") and value.startswith("!"):
                script = value[1:]
            elif key == "diff.external":
                script = value
            else:
                continue
            hit = self.find(script, depth + 1)
            if hit:
                return hit
        return None

    def reconstructed_procsub(self, inner: str) -> str | None:
        """The script a ``<( ... )`` operand's first segment writes, when it is a knowable ``echo`` or ``printf``."""
        words: list[Token] = []
        for t in tokenize(inner, self.reading).tokens:
            if t.kind == "sep":
                break
            if t.kind == "word":
                words.append(t)
        return reconstructed_script(words)

    def find_under_other_readings(self, command: str) -> str | None:
        """The same scan under the other readings of a heredoc; only a command that opens one can read differently."""
        if "<<" not in command:
            return None
        original = self.reading
        try:
            for bodies_skipped, tags_as_words in ((False, True), (True, False)):
                self.reading = Reading(bodies_skipped, tags_as_words)
                hit = self.find(command, 0)
                if hit:
                    return hit
        finally:
            self.reading = original
        return None

    def find_any_reading(self, command: str) -> str | None:
        """The offending token under the default reading, else under the other readings; ``None`` when no read is found."""
        return self.find(command, 0) or self.find_under_other_readings(command)

    def find(self, command: str, depth: int) -> str | None:
        """The offending token text of the first secret read in ``command``, or ``None``."""
        tk = tokenize(command, self.reading)
        for sub in tk.nested:
            if depth < MAX_NESTING_DEPTH:
                hit = self.find(sub, depth + 1)
                if hit:
                    return hit
        by_seg: dict[int, list[Token]] = {}
        heredocs_by_seg: dict[int, list[Token]] = {}
        sep_after: dict[int, str] = {}
        max_seg = 0
        for t in tk.tokens:
            max_seg = max(max_seg, t.seg)
            if t.kind == "sep":
                sep_after[t.seg] = t.text
            elif t.kind == "heredoc":
                heredocs_by_seg.setdefault(t.seg, []).append(t)
            else:
                by_seg.setdefault(t.seg, []).append(t)

        for s in range(max_seg + 1):
            seg_tokens = by_seg.get(s)
            if not seg_tokens:
                continue
            words: list[Token] = []
            here_strings: list[str] = []
            k = 0
            while k < len(seg_tokens):
                t = seg_tokens[k]
                if t.kind == "op":
                    if t.dup:
                        k += 1
                        continue
                    target = seg_tokens[k + 1] if k + 1 < len(seg_tokens) else None
                    if target is not None and target.kind == "word":
                        k += 1
                        if t.text.endswith("<<<"):
                            here_strings.append(target.text)  # stdin data for a shell
                        elif t.read and self.names_secret(target.text):
                            return target.text  # input redirects are reads whatever the command's exemption
                    k += 1
                    continue
                words.append(t)
                k += 1
            if not words:
                continue
            cmd = resolve_command(words)
            if cmd is None:
                continue
            base, operands = cmd.base, cmd.operands
            heredocs = heredocs_by_seg.get(s, [])

            if base == "eval":  # concatenates all its operands and runs the result
                if depth < MAX_NESTING_DEPTH:
                    hit = self.find(" ".join(w.text for w in operands), depth + 1)
                    if hit:
                        return hit
                continue

            if base in ("source", "."):  # reads a file, or a process-substitution script
                for w in operands:
                    if w.procsub is not None and depth < MAX_NESTING_DEPTH:
                        src = self.reconstructed_procsub(w.procsub)
                        if src is not None:
                            hit = self.find(src, depth + 1)
                            if hit:
                                return hit
                    elif self.operand_names_secret(w.text):
                        return w.text
                continue

            if base == "xargs" and depth < MAX_NESTING_DEPTH:
                hit = self.scan_xargs_pipe(operands, s, by_seg, sep_after, depth)
                if hit:
                    return hit
                # `.env` given to xargs itself (`xargs -a .env cat`) is an ordinary operand: fall through.

            if base in SHELL_INTERPRETERS and depth < MAX_NESTING_DEPTH:
                hit = self.scan_shell_interpreter(
                    operands, heredocs, here_strings, s, by_seg, sep_after, depth
                )
                if hit:
                    return hit
                # `bash .env` (file mode) is caught by the operand check below.

            if base in ("git", "git.exe") and depth < MAX_NESTING_DEPTH:  # `-c` can carry a script (#5045)
                hit = self.scan_git_config(operands, depth)
                if hit:
                    return hit

            if base in NON_READING_COMMANDS:
                continue

            name_only = name_only_operand_indices(base, operands)
            for k2, operand in enumerate(operands):
                if k2 in name_only:
                    continue
                if self.operand_names_secret(operand.text):
                    return operand.text
        return None

    def scan_shell_interpreter(
        self,
        operands: list[Token],
        heredocs: list[Token],
        here_strings: list[str],
        s: int,
        by_seg: dict[int, list[Token]],
        sep_after: dict[int, str],
        depth: int,
    ) -> str | None:
        """A shell interpreter's script comes from ``-c``, a file operand or stdin."""
        c_idx = next((i for i, w in enumerate(operands) if _DASH_C.match(w.text)), -1)
        if c_idx != -1:
            # Mode c: the next operand is the script; stdin is data and not scanned.
            script = operands[c_idx + 1] if c_idx + 1 < len(operands) else None
            return self.find(script.text, depth + 1) if script is not None else None
        file_tok: Token | None = None
        m = 0
        while m < len(operands):
            if operands[m].text in SHELL_VALUE_FLAGS:
                m += 2
                continue
            if not operands[m].text.startswith("-"):
                file_tok = operands[m]
                break
            m += 1
        if file_tok is not None:
            # Mode file: `bash <(echo 'cat .env')`; a plain file is checked as an operand by the caller.
            if file_tok.procsub is not None:
                src = self.reconstructed_procsub(file_tok.procsub)
                if src is not None:
                    return self.find(src, depth + 1)
            return None
        # Mode stdin: heredoc bodies, here-strings and a piped echo/printf source.
        for h in heredocs:
            hit = self.find(h.text, depth + 1)
            if hit:
                return hit
        for hs in here_strings:
            hit = self.find(hs, depth + 1)
            if hit:
                return hit
        op, prev_seg = _preceding_op(s, by_seg, sep_after)
        if op in ("|", "|&") and prev_seg >= 0:
            src = reconstructed_script([t for t in by_seg.get(prev_seg, []) if t.kind == "word"])
            if src is not None:
                return self.find(src, depth + 1)
        return None

    def scan_xargs_pipe(
        self,
        operands: list[Token],
        s: int,
        by_seg: dict[int, list[Token]],
        sep_after: dict[int, str],
        depth: int,
    ) -> str | None:
        """``find ... | xargs cat``: the upstream segment's operands become file names that the sub-command reads.

        Only inferred across a real pipe and when stdin is not replaced by ``-a``/``--arg-file``.  A sub-command that is
        itself a shell carries a literal script and is scanned in mode c whether or not a pipe feeds it.
        """
        arg_file = False
        sub_idx = -1
        m = 0
        while m < len(operands):
            t = operands[m].text
            if t in ("-a", "--arg-file"):
                arg_file = True
                m += 2
                continue
            if t.startswith("--arg-file="):
                arg_file = True
                m += 1
                continue
            if t in XARGS_VALUE_FLAGS:
                m += 2
                continue
            if (t.startswith("--") and "=" in t) or t.startswith("-"):
                m += 1
                continue
            sub_idx = m
            break
        if sub_idx == -1:
            return None  # no sub-command: xargs defaults to echo
        sub_base = last_segment(operands[sub_idx].text).lower()
        if sub_base in SHELL_INTERPRETERS:
            hit = self.scan_shell_interpreter(operands[sub_idx + 1 :], [], [], s, by_seg, sep_after, depth)
            if hit:
                return hit
        if arg_file or sub_base in NON_READING_COMMANDS:
            return None
        op, prev_seg = _preceding_op(s, by_seg, sep_after)
        if op not in ("|", "|&") or prev_seg < 0:
            return None
        prev_cmd = resolve_command([t for t in by_seg.get(prev_seg, []) if t.kind == "word"])
        if prev_cmd is None:
            return None
        for w in prev_cmd.operands:
            if self.operand_names_secret(w.text):
                return w.text
        return None


# -- the debugger CLI spawn (#5214) -------------------------------------------------------------


def is_debugger_agent(value: str) -> bool:
    """``gsd-debugger``, or a plugin-namespaced ``<plugin>:gsd-debugger``."""
    return value[value.rfind(":") + 1 :] == DEBUGGER_AGENT_NAME


def find_debugger_cli_spawn(command: str, depth: int = 0, reading: Reading = DEFAULT_READING) -> str | None:
    """The ``--agent`` value of a Bash command that launches the debugger as a CLI process, or ``None``.

    The debug session manager must spawn the debugger as a foreground agent so that it can read its structured return; a
    shell-spawned debugger runs detached and returns nothing, so the checkpoint never advances.
    """
    tk = tokenize(command, reading)
    for sub in tk.nested:
        if depth < MAX_NESTING_DEPTH:
            hit = find_debugger_cli_spawn(sub, depth + 1, reading)
            if hit:
                return hit
    by_seg: dict[int, list[Token]] = {}
    for t in tk.tokens:
        if t.kind in ("word", "op"):
            by_seg.setdefault(t.seg, []).append(t)
    for seg_tokens in by_seg.values():
        words: list[Token] = []
        k = 0
        while k < len(seg_tokens):
            t = seg_tokens[k]
            if t.kind == "op":
                # A redirect consumes its target word; it is never the command.
                if not t.dup and k + 1 < len(seg_tokens) and seg_tokens[k + 1].kind == "word":
                    k += 1
                k += 1
                continue
            words.append(t)
            k += 1
        if not words:
            continue
        cmd = resolve_command(words)
        if cmd is None:
            continue
        base, operands = cmd.base, cmd.operands
        if base == "eval":
            if depth < MAX_NESTING_DEPTH:
                hit = find_debugger_cli_spawn(" ".join(w.text for w in operands), depth + 1, reading)
                if hit:
                    return hit
            continue
        if base in SHELL_INTERPRETERS:
            c_idx = next((i for i, w in enumerate(operands) if _DASH_C.match(w.text)), -1)
            if c_idx != -1 and c_idx + 1 < len(operands) and depth < MAX_NESTING_DEPTH:
                hit = find_debugger_cli_spawn(operands[c_idx + 1].text, depth + 1, reading)
                if hit:
                    return hit
            continue
        if not _CLAUDE_BINARY.match(base):
            continue
        for k2, operand in enumerate(operands):
            text = operand.text
            if text == "--agent":
                value = operands[k2 + 1] if k2 + 1 < len(operands) else None
                if value is not None and is_debugger_agent(value.text):
                    return value.text
            elif text.startswith("--agent=") and is_debugger_agent(text[len("--agent=") :]):
                return text[len("--agent=") :]
    return None
