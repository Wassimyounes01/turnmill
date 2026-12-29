"""Read-only tools for the synthetic archive experiment. Never register these in a live agent."""

import json
import re

FILE = "archive-result.txt"
FIELDS = frozenset({"session_id", "query", "role_filter", "limit", "detail", "around_message_id", "window"})


def _json(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def _error(message):
    return _json({"success": False, "error": message})


def schemas(has_file):
    fields = {
        "session_id": {"type": "string", "description": "Use the session ID shown in Context Recovery."},
        "query": {"type": "string", "description": "One or more search terms. Use a short distinctive phrase."},
        "role_filter": {"type": "string", "description": "Defaults to user,assistant. Specify tool to find output."},
        "limit": {"type": "integer", "minimum": 1, "maximum": 8},
        "detail": {"type": "string", "enum": ["adaptive", "full"]},
        "around_message_id": {"type": "integer", "minimum": 1, "maximum": 2**63 - 1},
        "window": {"type": "integer", "minimum": 1, "maximum": 5},
    }
    assert set(fields) == FIELDS
    specs = [{"name": "session_search",
              "description": ("Search this conversation's compressed history with query or scroll around an "
                              "archive row using around_message_id. Choose one. No other sessions are available."),
              "parameters": {"type": "object", "required": ["session_id"],
                             "properties": fields, "additionalProperties": False}}]
    if has_file:
        multiple = has_file == "jobs"
        target = ({"type": "string", "pattern": r"^job-[1-9][0-9]?\.json$"} if multiple
                  else {"type": "string", "enum": [FILE]})
        specs.append({"name": "read_file",
                      "description": ("Read a virtual job result named in history, such as job-4.json." if multiple
                                      else "Read a saved tool result. Only the virtual file archive-result.txt exists."),
                      "parameters": {"type": "object", "required": ["path"], "additionalProperties": False,
                                     "properties": {"path": target,
                                                    "offset": {"type": "integer", "minimum": 1},
                                                    "limit": {"type": "integer", "minimum": 1, "maximum": 20}}}})
    return [{"type": "function", "function": x} for x in specs]


def _bounded(data, name, default, maximum):
    n = data.get(name, default)
    if type(n) is not int or not 1 <= n <= maximum:
        raise ValueError(name)
    return n


def dispatch(reader, session_id, archive, name, params, search):
    """Allow one isolated store and fixed in-memory results. No model-selected filesystem operations."""
    if type(params) is not dict or not re.fullmatch(r"sample-[0-9]{1,39}", session_id):
        return _error("Invalid fixture.")
    try:
        target = params.get("path")
        available = {FILE: archive} if type(archive) is str else archive
        if (name == "read_file" and type(available) is dict and type(target) is str and target in available
                and (target == FILE or re.fullmatch(r"job-[1-9][0-9]?\.json", target))
                and set(params) <= {"path", "offset", "limit"}):
            offset = _bounded(params, "offset", 1, 10000) - 1
            limit = _bounded(params, "limit", 20, 20)
            lines = available[target].splitlines()
            numbered = [f"{i + 1}|{line}" for i, line in enumerate(lines) if offset <= i < offset + limit]
            response = _json({"content": "\n".join(numbered), "total_lines": len(lines)})
            return response if len(response) <= 24000 else _error("Request fewer or smaller lines.")
        if name != "session_search" or set(params) - FIELDS or params.get("session_id") != session_id:
            return _error("Use the current session and declared tools only.")
        if not reader.read_only:
            raise RuntimeError("A read-only archive is required.")
        query = params.get("query", "")
        if (type(query) is not str or len(query) > 160 or re.search(r"[\x00-\x1f]", query)
                or bool(query.strip()) == ("around_message_id" in params)):
            return _error("Provide a short query or one around_message_id.")
        control = {"role_filter": params.get("role_filter", "user,assistant"),
                   "limit": _bounded(params, "limit", 3, 8), "detail": params.get("detail", "adaptive"),
                   "window": _bounded(params, "window", 5, 5)}
        roles = control["role_filter"]
        if (type(roles) is not str or len(roles) > 30 or any(
                s.strip() not in {"assistant", "user", "tool"} for s in roles.split(","))
                or control["detail"] not in ("adaptive", "full")):
            return _error("Invalid role or detail level.")
        if query.strip():
            control["query"] = query.strip()
        else:
            control["around_message_id"] = _bounded(params, "around_message_id", 1, 2**63 - 1)
    except ValueError:
        return _error("Check the numeric bounds in the schema.")
    try:
        result = search(persistence=reader, session_id=session_id, current_session_id=session_id, **control)
        data = json.loads(result, object_pairs_hook=_parse_fields)
    except (TypeError, ValueError, RecursionError, OSError, RuntimeError):
        return _error("The archive did not return a valid result.")
    if type(data) is not dict or data.get("success") is not True or "error" in data:
        return _error("The archive did not return a valid result.")
    if data.get("session_id") != session_id:
        raise RuntimeError("Unexpected archive scope.")
    if "query" in control:
        if type(data.get("results")) is not list or any(
                type(x) is not dict or x.get("session_id") != session_id for x in data["results"]):
            raise RuntimeError("Unexpected archive query scope.")
        data["notice"] = "Search results are previews. Request a row by session_id and around_message_id to verify."
        if len(_json(data)) > 24000 and len(data["results"]) > 1:
            data["available_count"] = len(data["results"])
            data["results"] = data["results"][:1]
            data["count"] = 1
            data["notice"] += " Showing the first preview only."
    else:
        anchor = control["around_message_id"]
        rows = data.get("messages")
        if (data.get("mode") != "scroll" or type(data.get("around_message_id")) is not int
                or data["around_message_id"] != anchor or type(rows) is not list
                or any(type(m) is not dict or type(m.get("id")) is not int or m["id"] < 1
                       or m.get("session_id", session_id) != session_id for m in rows)
                or len({m["id"] for m in rows}) != len(rows)):
            return _error("Exact archive row unavailable.")
        selected = [m for m in rows if m["id"] == anchor]
        if len(selected) != 1 or sum(m.get("anchor") is True for m in rows) != 1:
            return _error("Exact archive row unavailable.")
        row = selected[0]
        if (row.get("anchor") is not True or row.get("role") not in ("user", "assistant", "tool")
                or row.get("content_truncated") or "original_content_chars" in row or "content" not in row
                or row.get("tool_calls_truncated") or not (
                    type(row["content"]) is str and row["content"]
                    or row.get("role") == "assistant" and row["content"] in (None, "")
                    and type(row.get("tool_calls")) is list and row["tool_calls"])):
            return _error("Archive row is incomplete.")
        if len(_json(data)) > 24000:
            data["messages"] = selected
            data["notice"] = "Neighbors omitted. Only the exact requested row is shown."
    if len(_json(data)) > 24000:
        return _error("Narrow the query or request a smaller record.")
    return _json(data)


def _parse_fields(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate archive field.")
        result[key] = value
    return result
