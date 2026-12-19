"""
Streaming & Non-Streaming Reasoning (<think>) and Tool-Call Parser
Supports BOTH Qwen4 & Qwen3.6 XML tool format:
    <tool_call>
    <function=tool_name>
    <parameter=arg1>
    value1
    </parameter>
    </function>
    </tool_call>
as well as JSON <tool_call>{"name": ..., "arguments": ...}</tool_call> fallback.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

_XML_CALL_RE = re.compile(
    r"<tool_call>\s*<function=(?P<name>[^>\r\n]+)>\s*(?P<body>.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_XML_ARG_RE = re.compile(
    r"<parameter=(?P<key>[^>\r\n]+)>\r?\n?(?P<value>.*?)\r?\n?</parameter>",
    re.DOTALL,
)
_JSON_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _schema_type(schema: Any) -> Optional[str]:
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(x).lower() for x in direct if x != "null"), "null")
    for k in ("anyOf", "oneOf"):
        choices = schema.get(k)
        if isinstance(choices, list):
            types = [_schema_type(c) for c in choices]
            return next((t for t in types if t and t != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    return None


def _coerce_arg_value(raw: str, schema: Any = None) -> Any:
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        val = json.loads(raw)
    except Exception:
        return raw
    if kind == "integer":
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, float) and val.is_integer():
            return int(val)
        return raw
    if kind == "number":
        return val if isinstance(val, (int, float)) and not isinstance(val, bool) else raw
    if kind == "boolean":
        return val if isinstance(val, bool) else raw
    if kind == "object":
        return val if isinstance(val, dict) else raw
    if kind == "array":
        return val if isinstance(val, list) else raw
    if kind == "null":
        return None if val is None else raw
    return val


def _tool_param_schemas(fn_name: str, tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function", t)
        if isinstance(fn, dict) and fn.get("name") == fn_name:
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            return props if isinstance(props, dict) else {}
    return {}


@dataclass
class ParsedOutput:
    reasoning_content: str = ""
    content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)


def extract_tool_calls(text: str, tools: Optional[List[Dict[str, Any]]] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract all XML or JSON <tool_call> blocks from assistant content."""
    if TOOL_OPEN not in text:
        return text, []

    calls: List[Dict[str, Any]] = []
    first_pos = text.find(TOOL_OPEN)
    normal = text[:first_pos].rstrip()

    # 1. Try XML Qwen4/Qwen3.6 format
    for m in _XML_CALL_RE.finditer(text):
        name = m.group("name").strip()
        body = m.group("body").replace("\r\n", "\n")
        if not name:
            continue
        schemas = _tool_param_schemas(name, tools)
        args: Dict[str, Any] = {}
        for am in _XML_ARG_RE.finditer(body):
            k = am.group("key").strip()
            v_raw = am.group("value")
            args[k] = _coerce_arg_value(v_raw, schemas.get(k))
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )

    # 2. Fallback to JSON <tool_call>{"name": ..., "arguments": ...}</tool_call>
    if not calls:
        for m in _JSON_CALL_RE.finditer(text):
            try:
                obj = json.loads(m.group(1))
                name = str(obj.get("name", "")).strip()
                raw_args = obj.get("arguments", {})
                if not name:
                    continue
                args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:24]}",
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }
                )
            except Exception:
                continue

    if not calls:
        # Unclosed/malformed tool call tag: preserve text so user sees it
        return text, []
    return normal, calls


def parse_assistant_output(
    raw_text: str,
    tools: Optional[List[Dict[str, Any]]] = None,
    started_in_think: bool = False,
) -> ParsedOutput:
    """Split raw model output into (reasoning_content, content, tool_calls)."""
    reasoning = ""
    rest = raw_text

    if started_in_think and THINK_OPEN not in raw_text[:16]:
        if THINK_CLOSE in rest:
            idx = rest.find(THINK_CLOSE)
            reasoning = rest[:idx].strip()
            rest = rest[idx + len(THINK_CLOSE) :].lstrip("\r\n")
        else:
            # Model ran out of tokens inside <think>
            return ParsedOutput(reasoning_content=rest.strip(), content="", tool_calls=[])
    elif THINK_OPEN in rest:
        s = rest.find(THINK_OPEN)
        e = rest.find(THINK_CLOSE, s + len(THINK_OPEN))
        if e >= 0:
            reasoning = rest[s + len(THINK_OPEN) : e].strip()
            rest = (rest[:s] + rest[e + len(THINK_CLOSE) :]).lstrip("\r\n")
        else:
            reasoning = rest[s + len(THINK_OPEN) :].strip()
            rest = rest[:s].strip()

    content, tool_calls = extract_tool_calls(rest, tools=tools)
    return ParsedOutput(reasoning_content=reasoning, content=content, tool_calls=tool_calls)


def _partial_tag_suffix(text: str, tag: str) -> int:
    max_k = min(len(text), len(tag) - 1)
    for k in range(max_k, 0, -1):
        if tag.startswith(text[-k:]):
            return k
    return 0


class StreamingOutputParser:
    """Incremental SSE parser separating reasoning_content, normal content, and XML/JSON tool_calls."""

    def __init__(self, tools: Optional[List[Dict[str, Any]]] = None, started_in_think: bool = False):
        self.tools = tools or []
        self.in_think = started_in_think
        self.saw_think_close = not started_in_think
        self.buf = ""
        self.emitted_think = 0
        self.emitted_content = 0
        self.content_buf = ""
        self.in_tool_zone = False
        self.emitted_tool_count = 0

    def feed(self, piece: str) -> Dict[str, Any]:
        """Feed a newly decoded text piece; return incremental deltas for SSE."""
        out: Dict[str, Any] = {"reasoning": "", "content": "", "tool_calls": []}
        if not piece:
            return out
        self.buf += piece

        # Phase A: inside <think>...</think>
        if self.in_think:
            close_idx = self.buf.find(THINK_CLOSE, self.emitted_think)
            if close_idx >= 0:
                if close_idx > self.emitted_think:
                    out["reasoning"] = self.buf[self.emitted_think : close_idx]
                self.emitted_think = close_idx + len(THINK_CLOSE)
                self.in_think = False
                self.saw_think_close = True
                tail = self.buf[self.emitted_think :].lstrip("\r\n")
                self.content_buf = tail
                self.emitted_content = 0
            else:
                partial = _partial_tag_suffix(self.buf, THINK_CLOSE)
                safe_end = len(self.buf) - partial
                if safe_end > self.emitted_think:
                    out["reasoning"] = self.buf[self.emitted_think : safe_end]
                    self.emitted_think = safe_end
                return out
        else:
            # Handle optional <think> appearing right at the beginning of content
            if not self.saw_think_close and not self.content_buf and self.buf.lstrip().startswith(THINK_OPEN):
                self.in_think = True
                self.emitted_think = self.buf.find(THINK_OPEN) + len(THINK_OPEN)
                return self.feed("")
            self.content_buf += piece

        # Phase B: normal content + tool calls
        if not self.in_tool_zone:
            tpos = self.content_buf.find(TOOL_OPEN)
            if tpos >= 0:
                if tpos > self.emitted_content:
                    out["content"] = self.content_buf[self.emitted_content : tpos]
                    self.emitted_content = tpos
                self.in_tool_zone = True
            else:
                # Hold back possible partial "<tool_call>" or "<think>"
                hold = _partial_tag_suffix(self.content_buf, TOOL_OPEN)
                if not self.saw_think_close and len(self.content_buf) < 12:
                    hold = max(hold, _partial_tag_suffix(self.content_buf, THINK_OPEN))
                safe_end = len(self.content_buf) - hold
                if safe_end > self.emitted_content:
                    out["content"] = self.content_buf[self.emitted_content : safe_end]
                    self.emitted_content = safe_end

        if self.in_tool_zone:
            _, all_calls = extract_tool_calls(self.content_buf, tools=self.tools)
            if len(all_calls) > self.emitted_tool_count:
                new_calls = all_calls[self.emitted_tool_count :]
                for offset, c in enumerate(new_calls):
                    c["index"] = self.emitted_tool_count + offset
                self.emitted_tool_count = len(all_calls)
                out["tool_calls"] = new_calls

        return out

    def flush(self) -> Dict[str, Any]:
        """Flush any buffered tail at end of generation."""
        out: Dict[str, Any] = {"reasoning": "", "content": "", "tool_calls": []}
        if self.in_think and len(self.buf) > self.emitted_think:
            out["reasoning"] = self.buf[self.emitted_think :]
            self.emitted_think = len(self.buf)
        elif not self.in_tool_zone and len(self.content_buf) > self.emitted_content:
            out["content"] = self.content_buf[self.emitted_content :]
            self.emitted_content = len(self.content_buf)
        elif self.in_tool_zone:
            _, all_calls = extract_tool_calls(self.content_buf, tools=self.tools)
            if len(all_calls) > self.emitted_tool_count:
                new_calls = all_calls[self.emitted_tool_count :]
                for offset, c in enumerate(new_calls):
                    c["index"] = self.emitted_tool_count + offset
                self.emitted_tool_count = len(all_calls)
                out["tool_calls"] = new_calls
        return out
