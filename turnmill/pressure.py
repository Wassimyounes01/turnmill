"""Preserve native tail windows, but avoid repeatedly pricing unchanged rows."""

import logging

log = logging.getLogger(__name__)

# Keep only weak references. Do not retain histories, IDs or session state.
from threading import RLock as _RLock
from weakref import WeakSet as _WeakSet

_line_engines = _WeakSet()
_line_lock = _RLock()


def _line_attach(engine):
    if engine._speed_bound:
        with _line_lock:
            _line_engines.add(engine)


def _line_primary(session, exact=None):
    """The optional output hook may act for exactly one live primary engine."""
    from agent.context_engine.contract import OwnerRole
    if not session:
        return False
    match = None
    with _line_lock:
        current = tuple(_line_engines)
    for engine in current:
        try:
            info = engine._speed_host.owner()
        except ReferenceError:
            continue
        if info.session_id != session:
            continue
        if (match is not None or info.role != OwnerRole.PRIMARY or info.delegate_depth
                or info.parent_session_id or engine._session_id != session or not engine._speed_ok()
                or not engine._session_db or engine._store_interface() is None):
            return False
        match = engine
    return match is not None and (exact is None or match is exact)

class PressureMixin:
    _speed_host = None
    _speed_bound = False
    _limit_expansion = False

    def _speed_ok(self):
        from agent.context_engine.contract import OwnerRole
        try:
            primary = self._speed_host.owner()
            return bool(
                self._speed_bound and self._limit_expansion and self._session_db
                and self._session_id and primary.session_id == self._session_id
                and primary.role == OwnerRole.PRIMARY and not primary.parent_session_id
                and not primary.delegate_depth and self.provider == "custom"
                and self.api_mode == "chat_completions"
                and self.model == self._target_model
                and (self.base_url or "").rstrip("/") == self._target_url
                and self.context_length == 98304 and self.tail_mode == "lean"
            )
        except (ReferenceError, ValueError, AttributeError, TypeError):
            return False

    def _pressure_demote_tail(self, result, prune_boundary, protect_tail_tokens,
                              call_id_to_tool, min_prune_chars, spared):
        if not self._speed_ok():
            return super()._pressure_demote_tail(result, prune_boundary, protect_tail_tokens,
                                                  call_id_to_tool, min_prune_chars, spared)
        from agent import context_compressor as cc
        ceiling = self._tail_soft_ceiling(protect_tail_tokens)
        stop = max(0, len(result) - cc._PRESSURE_KEEP_RECENT_MESSAGES)
        if stop <= prune_boundary:
            return 0
        start = max(0, prune_boundary)
        price = cc._estimate_msg_budget_tokens
        costs = [price(result[i]) for i in range(start, len(result))]
        total = sum(costs)
        if total <= ceiling:
            return 0
        pending = cc._pending_tool_round(result)
        changed = 0

        def reduce_at(i):
            nonlocal total, changed
            if i in spared:
                return
            action = self._demote_unread_at if i in pending else self._demote_tool_result_at
            if action(result, i, call_id_to_tool, min_prune_chars):
                updated = price(result[i])
                total += updated - costs[i - start]
                costs[i - start] = updated
                changed += 1

        for i in range(start, stop):
            reduce_at(i)
            if total <= ceiling:
                break
        if total > ceiling:
            last = next((k for k in reversed(range(start, len(result))) if result[k].get("role") == "tool"), None)
            # The second sweep deliberately finishes, even when it crosses the ceiling.
            for i in range(start, len(result)):
                if i != last:
                    reduce_at(i)
            if last is not None and total > ceiling:
                reduce_at(last)
        if changed and not self.quiet_mode:
            log.info("Turnmill pressure demotion count %d, remaining estimate %d, soft limit %d",
                     changed, total, ceiling)
        return changed

    def prune_tool_results_only(self, messages, current_tokens=None, *, cold_cache=False, turn_start=None):
        # Native _keep_running_turn restores every row from its user onward. A whole
        # transcript protected in this way cannot produce a commit. Keep native
        # store, tail-only, malformed-input and hysteresis handling everywhere else.
        if (type(turn_start) is int and turn_start == 0 and cold_cache is False
                and type(current_tokens) is int and self._speed_ok()
                and self.would_proactively_prune(current_tokens)
                and not self._proactive_prune_rearm_tokens and self._session_db and self._session_id
                and type(messages) is list and messages and type(messages[0]) is dict
                and messages[0].get("role") == "user"
                and len(messages) > self.protect_last_n + self._protect_head_size(messages) + 1
                and self._store_interface() is not None and _plain_open_turn(messages)):
            self._warn_reclamation_no_op("prune:nothing_eligible", current_tokens)
            return messages, 0
        return super().prune_tool_results_only(messages, current_tokens, cold_cache=cold_cache, turn_start=turn_start)


def _plain_open_turn(messages):
    """A structural check for a whole protected run. Its content is never inspected or edited."""
    if (len(messages) % 2 == 0 or type(messages[0].get("content")) is not str
            or "api_content" in messages[0] or "_multimodal" in messages[0]):
        return False
    seen = set()
    for i in range(1, len(messages), 2):
        a, r = messages[i], messages[i + 1]
        if type(a) is not dict or type(r) is not dict or a.get("role") != "assistant" or r.get("role") != "tool":
            return False
        calls = a.get("tool_calls")
        if (type(calls) is not list or len(calls) != 1 or type(calls[0]) is not dict
                or type(a.get("content", "")) is not str or type(r.get("content")) is not str
                or any(k in a or k in r for k in ("api_content", "_multimodal"))):
            return False
        cid = calls[0].get("id")
        fn = calls[0].get("function")
        if (type(fn) is not dict or type(fn.get("name")) is not str or type(fn.get("arguments")) is not str
                or type(cid) is not str or not cid or cid in seen or cid != r.get("tool_call_id")):
            return False
        seen.add(cid)
    return True
