"""Read-injection scanner: scan what Read, WebFetch and WebSearch return for injection patterns.

Port of ``gsd-core/hooks/gsd-read-injection-scanner.js`` (``hooks.json``: PostToolUse, matcher
``Read|WebFetch|WebSearch``; on by default; advisory, blocking only for a high-severity hit when
``security.injection_blocking`` is true).  It is a static pattern match and not a semantic guard: it
catches known injection signatures at ingestion, before they enter the conversation.  Long sessions
hit context compression, whose summariser does not tell the user's instructions from content read
from a file, so poisoned instructions that survive it become indistinguishable from trusted context.

Severity is LOW for one or two findings and HIGH for three or more.  The findings are the shared
injection patterns, four summarisation-specific ones, markdown-link rules (a ``javascript:`` or
non-image ``data:`` URL, credentials in the URL, a token in the query), invisible Unicode and the
Unicode tag block.  False-positive exclusions, as upstream's: ``.planning/``, ``REVIEW.md``, files whose
name contains ``CHECKPOINT``, security documents and hook sources.  The exclusion upstream makes of its
own installed hook directory has no counterpart here and is not ported.

Posture: advisory, fail open: a scanner that fails must not stop the result of a read from reaching the
agent.  A blocking verdict replaces the tool's result with a refusal that carries the advisory.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any

from langchain_core.messages import ToolMessage

from gsd_langgraph.guards._common import UNICODE_ESCAPES, fill, message, messages, normalize_call, string
from gsd_langgraph.guards.injection_patterns import (
    INVISIBLE_UNICODE_WIDE,
    UNICODE_TAG_BLOCK,
    injection_patterns,
    summarisation_patterns,
)
from gsd_langgraph.guards.middleware import Guard, ToolGuard, append_advisory, refusal, tool_names

if TYPE_CHECKING:
    from langchain.agents.middleware import ToolCallRequest
    from langgraph.types import Command

DATA_URI_SAFE_MIME = re.compile(
    r"^data:(image/(png|jpe?g|gif|webp|bmp|ico|avif|heic)|font/(woff2?|otf|ttf))(;[^,]*)?,", re.IGNORECASE
)
DATA_URI = re.compile(r"\]\(\s*(data:[^)]*)", re.IGNORECASE)

MARKDOWN_LINK_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    ("MD-LINK-JS-SCHEME", re.compile(r"\]\(\s*javascript:", re.IGNORECASE), False),
    ("MD-LINK-DATA-SCHEME", re.compile(r"\]\(\s*data:", re.IGNORECASE), True),
    ("MD-LINK-USERINFO", re.compile(r"\]\(\s*https?://[^/\s]+:[^/@\s]+@", re.IGNORECASE), False),
    (
        "MD-LINK-TOKEN-IN-QUERY",
        re.compile(
            r"[?&](token|access_token|id_token|refresh_token|api_key|apikey|secret|password|client_secret|code)=",
            re.IGNORECASE,
        ),
        False,
    ),
)
"""``(rule id, pattern, has a safe-data-URI exception)``; upstream ``MARKDOWN_LINK_PATTERNS`` (OWASP, RFC 3986, RFC 9700)."""

SCANNED_TOOLS = frozenset({"Read", "WebFetch", "WebSearch"})


def is_excluded_path(file_path: str) -> bool:
    """Paths that legitimately contain injection-like strings (planning files, security docs, hook sources)."""
    p = file_path.replace("\\", "/")
    return bool(
        "/.planning/" in p
        or ".planning/" in p
        or re.search(r"(?:^|/)REVIEW\.md$", p, re.IGNORECASE)
        or re.search("CHECKPOINT", posixpath.basename(p), re.IGNORECASE)
        or re.search(r"[/\\](?:security|techsec|injection)[/\\.]", p, re.IGNORECASE)
        or re.search(r"security\.cjs$", p)
        or "/.claude/hooks/" in p
    )


def response_text(content: Any) -> str:
    """The text of a tool result: a string, or the text blocks of a content list joined by newlines."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b if isinstance(b, str) else str(b.get("text") or "") if isinstance(b, Mapping) else ""
            for b in content
        )
    return ""


class ReadInjectionScanner(ToolGuard):
    """Appends an injection-scan advisory to the result of a read when the content matches known signatures."""

    matcher = tool_names("Read", "WebFetch", "WebSearch", "read")
    fail_open = True

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        result = await handler(request)
        if not self.matches(str(request.tool_call.get("name", ""))) or not isinstance(result, ToolMessage):
            return result
        try:
            verdict = self.scan(request, result)
        except Exception:
            return result
        if verdict is None:
            return result
        tool, advisory, blocking = verdict
        if blocking:
            reason = fill(
                message(self.context, "read_injection.block_reason"),
                {"${toolName}": tool, "${advisory}": advisory},
            )
            return refusal(request.tool_call, reason)
        return append_advisory(result, advisory)

    def scan(self, request: ToolCallRequest, result: ToolMessage) -> tuple[str, str, bool] | None:
        """``(tool, advisory text, blocking)`` for a result with findings, else ``None``."""
        call = normalize_call(request.tool_call)
        if call.tool not in SCANNED_TOOLS:
            return None
        if call.tool == "Read":
            source = string(call.args.get("file_path"))
            if not source or is_excluded_path(source):
                return None
        elif call.tool == "WebFetch":
            source = string(call.args.get("url")) or "web"
        else:
            source = f"search: {string(call.args.get('query'))}"
        content = response_text(result.content)
        if not content or len(content) < 20:
            return None
        data = messages(self.context.prompts)
        findings: list[tuple[str, str | None]] = []
        for pattern in [*injection_patterns(data), *summarisation_patterns(data)]:
            if pattern.search(content):
                findings.append(("INJECTION-PATTERN", pattern.describe()))
        lines = content.split("\n")
        for rule_id, regex, has_safe_form in MARKDOWN_LINK_PATTERNS:
            for line in lines:
                found = regex.search(line)
                if not found:
                    continue
                if has_safe_form:
                    uri = DATA_URI.search(line)
                    if uri and DATA_URI_SAFE_MIME.search(uri.group(1)):
                        continue
                findings.append((rule_id, found.group(0)[:40]))
        if INVISIBLE_UNICODE_WIDE.search(content):
            findings.append(("INVISIBLE-UNICODE", None))
        if UNICODE_TAG_BLOCK.search(content):
            findings.append(("UNICODE-TAG-BLOCK", None))
        if not findings:
            return None

        def render(rule_id: str, match: str | None) -> str:
            if rule_id == "INVISIBLE-UNICODE":
                return message(self.context, "read_injection.invisible_unicode_label")
            if rule_id == "UNICODE-TAG-BLOCK":
                return message(self.context, "read_injection.tag_block_label")
            if rule_id == "INJECTION-PATTERN":
                return match or ""
            return f"{rule_id}:{match}"

        high = len(findings) >= 3
        severity = "HIGH" if high else "LOW"
        label = posixpath.basename(source) if call.tool == "Read" else source
        detail = message(self.context, "read_injection.detail_high" if high else "read_injection.detail_low")
        advisory = fill(
            message(self.context, "read_injection.advisory"),
            {
                "${severity}": severity,
                "${toolName}": call.tool,
                "${label}": label,
                "${findings.length}": len(findings),
                "${findings.map(renderFinding).join(', ')}": ", ".join(render(r, m) for r, m in findings),
                "${detail}": detail,
                "${source}": source,
                **UNICODE_ESCAPES,
            },
        )
        blocking = high and self.context.config.security.injection_blocking
        return call.tool, advisory, blocking


GUARD = Guard(
    name="read_injection",
    build=ReadInjectionScanner,
    upstream="hooks/gsd-read-injection-scanner.js",
    default_on=True,
)
"""``hooks.json``: PostToolUse ``Read|WebFetch|WebSearch``; on."""
