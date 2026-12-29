"""A scoped summary boundary for a pinned Hermes engine.

The eligible path does no I/O except a read from the already-bound store.
Returning None selects the unchanged native summary call.
"""

from contextvars import ContextVar
import json

from .extract import checkpoint, well_formed, strict_history, _reserved
from .directory import _bound_ref, can_recall, directory, _RankView

_fold = ContextVar("turnmill_foreground", default=None)


def _fingerprint(rows):
    # Immutable evidence during this single call only. No cache and no saved digest.
    from hashlib import sha256
    return sha256(json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()).digest()


def _payload(row):
    # Compare actual content and provenance. IDs alone are not credentials.
    if row.get("role") == "tool":
        # Hermes' live builder supplies the wire name and the durable
        # tool_name. Its DB row stores just the latter. Normalize only a
        # redundant alias. well_formed also checks the owning function.
        a, b = row.get("name"), row.get("tool_name")
        if type(a) is str and a and b in (None, a):
            row = dict(row, name=None, tool_name=a)
    fields = ("message_uid", "role", "content", "name", "tool_name", "tool_calls",
              "tool_call_id", "tool_call_uid", "tool_call_uids", "data_use", "api_content",
              "display_kind", "display_metadata", "_compressed_summary", "absorbed_message_uids",
              "_tool_call_uid", "_tool_call_uids", "_absorbed_message_uids", "_absorbed_row_ids",
              "_merged_turn_prefix", "_merged_turn_spans", "_merged_durable_rows",
              "_retired_durable_rows", "_unnamed_durable_rows", "_projected_orphan",
              "finish_reason", "effect_disposition", "attachments", "images")
    # Strings are immutable and dominate these rows. Compare them directly.
    # Keep nested values tagged and canonically serialized so 1, True, and
    # "1" remain distinct. No process-global content cache is introduced.
    return tuple(v if v is None or type(v) is str else
                 (json.dumps(v, separators=(",", ":"), ensure_ascii=False, allow_nan=False, sort_keys=True),)
                 for v in (row.get(f) for f in fields))


def _stored(engine, raw, turns):
    """Compare every original row in order. One new, unstored user message is allowed."""
    sid = engine._session_id
    if not sid or not engine._session_db:
        return False
    db_rows = engine._session_db.get_messages_as_conversation(sid, include_row_ids=True)
    if type(db_rows) is not list or len(db_rows) not in (len(raw), len(raw) - 1):
        return False
    indexed, physical = {}, set()
    for persisted, seen in zip(db_rows, raw):
        uid = persisted.get("message_uid")
        n = persisted.get("_row_id")
        payload = _payload(persisted)
        if (type(n) is not int or n <= 0 or type(uid) is not str or not uid
                or n in physical or uid in indexed or type(seen.get("_row_id", n)) is not int
                or seen.get("_row_id", n) != n
                or payload != _payload(seen)):
            return False
        indexed[uid] = (payload, len(indexed), n)
        physical.add(n)
    if len(db_rows) != len(raw):
        last = raw[-1]
        if (last.get("role") != "user" or last.get("_row_id") is not None or last.get("_db_persisted")
                or type(last.get("message_uid")) is not str or not last["message_uid"]
                or last["message_uid"] in indexed or last.get("display_metadata")
                or last.get("tool_calls") or last.get("tool_call_id")):
            return False
    positions = []
    for row in turns:
        pair = indexed.get(row.get("message_uid"))
        if (not pair or type(row.get("_row_id", pair[2])) is not int
                or row.get("_row_id", pair[2]) != pair[2] or _payload(row) != pair[0]):
            return False
        positions.append(pair[1])
    if (not positions or positions[-1] >= len(raw) - 1
            or positions != list(range(positions[0], positions[0] + len(positions)))):
        return False
    return {uid: proof[2] for uid, proof in indexed.items()}


def _open_chain(messages):
    """An in-progress, single-request tool loop. Never accept a pending call."""
    if not messages or messages[0].get("role") != "user":
        return False
    return (len(messages) >= 6 and messages[-1].get("role") == "tool"
            and all(m.get("role") in ("assistant", "tool") for m in messages[1:]))


def _eligible(engine, messages, current_tokens):
    from agent import context_compressor as cc
    return (getattr(engine, "_turnmill_on", False) and engine._speed_ok()
            and engine._speed_host.owner().session_id == engine._session_id
            and engine._session_db and engine._session_id and not engine._previous_summary
            and not getattr(engine, "prepared_compaction", None)
            and not engine._micro_compact_enabled
            and engine.tail_mode == "lean" and engine.abort_on_summary_failure
            # The public call-kwargs helper consumes this single-use route.
            # Observe its ContextVar without consuming a native fallback.
            and cc._SUMMARY_ROUTE_PIN.get() is None
            and type(current_tokens) is int and current_tokens >= engine.threshold_tokens
            and type(messages) is list and len(messages) >= 6
            and not any(cc._turns._is_context_summary_message(m) for m in messages)
            and ((messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), str)
                  and messages[-1]["content"].strip())
                 or (_open_chain(messages) and can_recall(engine))))


def _candidate(engine, raw, turns, proof=None, *, searchable=False):
    from agent import context_compressor as cc
    from agent.conversation_compression import _is_real_user_message
    from agent.redact import redact_derived_text
    from session_rules.tool_outcomes import is_unfinished_tool_result
    from agent.agent_runtime_helpers import strip_think_blocks

    if not turns or not strict_history(raw):
        return None
    markers = (cc._MERGED_SUMMARY_DELIMITER, cc._SUMMARY_END_MARKER, cc.SUMMARY_PREFIX,
               cc._LEAN_ANCHOR_HEADING, cc._LEAN_RECOVERY_HEADING, cc._LEAN_USER_MESSAGES_HEADING,
               cc.HISTORICAL_TASK_HEADING)
    ongoing = _open_chain(raw)
    if (not well_formed(raw, markers)
            or not well_formed(turns, markers, check_text=False)):
        return None
    if any(row["role"] == "tool" and is_unfinished_tool_result(row) for row in raw):
        return None
    stored = _stored(engine, raw, turns)
    request = raw[0] if ongoing else raw[-1]
    if not _is_real_user_message(request) or not stored:
        return None
    if proof is not None:
        proof.update(stored)
    question = cc._turns.user_row_provenance(request, for_task=True).human_text
    if type(question) is not str or not question.strip() or len(question) > 5000:
        return None
    clean = []
    authored_rows = []
    directory_only = (not any(row["role"] == "user" for row in turns)
                      and any(row["role"] == "tool" for row in turns))
    if ongoing and (not directory_only or stored.get(raw[0]["message_uid"]) is None
                    or raw[-1]["message_uid"] not in stored):
        return None
    if directory_only and (not searchable or engine._summary_has_user_turn is False
            or [i for i, m in enumerate(raw[:-1]) if m["role"] == "user"] != [0]
            or not _is_real_user_message(raw[0])):
        return None
    # One bounded, turn-local reuse table for exact short inputs such as
    # tool names. Do not retain results, notes or identifiers across turns.
    small = {}
    def scrub(text):
        if not text:
            return ""
        if len(text) > 80 or len(small) >= 150:
            return redact_derived_text(text)
        if text not in small:
            small[text] = redact_derived_text(text)
        return small[text]

    def calls(row):
        return [{"id": c["id"], "function": {"name": scrub(c["function"]["name"]),
                "arguments": (c["function"]["arguments"] if directory_only
                              else scrub(c["function"]["arguments"]))}} for c in row["tool_calls"]]

    quotes = cc._build_verbatim_user_section(turns)
    for i, row in enumerate(turns):
        kind = row["role"]
        text = row.get("content") or ""
        if kind == "user":
            if not _is_real_user_message(row):
                return None
            authored = cc._turns.user_row_provenance(row, for_task=True).human_text
            if (type(authored) is not str or not authored.strip()
                    or len(authored.strip()) > cc._LEAN_USER_MESSAGE_MAX_CHARS):
                return None
            authored_rows.append(authored.strip())
        if kind == "user":
            safe_text = redact_derived_text(authored)  # rank replies using their questions
        elif kind == "tool" and _reserved(text, markers):
            safe_text = ""  # untrusted control tokens cannot become evidence
        elif kind == "tool" and directory_only:
            # Buffer private input only. directory() filters, redacts and
            # rechecks before ranking. The only output is a typed locator.
            safe_text = text
        else:
            safe_text = scrub(text)
            if kind == "assistant" and strip_think_blocks(None, safe_text) != safe_text:
                return None
        item = {"role": kind, "content": safe_text, "_row_id": stored[row["message_uid"]]}
        if kind == "tool":
            item["tool_call_id"] = row["tool_call_id"]
        if row.get("tool_calls"):
            item["tool_calls"] = calls(row)
        clean.append(item)
    user_count = len(authored_rows)
    if user_count:
        if sum(map(len, authored_rows)) > cc._LEAN_USER_MESSAGES_BUDGET_CHARS:
            return None
        prefix = "\n\n" + cc._LEAN_USER_MESSAGES_HEADING + "\n"
        expected = "\n\n".join("> " + v.replace("\n", "\n> ") for v in reversed(authored_rows))
        if not quotes.startswith(prefix) or quotes[len(prefix):].rsplit("\n(Every real user message", 1)[0] != expected:
            return None
    # Hermes derives its provenance flag from the entire transcript. A
    # protected user at the head or in the tail is outside this window.
    if user_count and engine._summary_has_user_turn is False:
        return None
    cap = min(11000, int(engine._compute_summary_budget(turns)) * 2)
    query = redact_derived_text(question)
    if directory_only:
        # The selected window can contain no human text. Preserve the
        # surrounding user messages and every intermediate call locator.
        # Native pressure relief can demote a result that is outside the
        # summary window. Include the whole closed chain for a single request.
        # Only assistant notes from the actual window can enter the summary.
        # Incoming tool text contributes typed status and matching positions.
        core = {row["_row_id"]: row for row in clean}
        chain = []
        stop = len(raw) if ongoing else len(raw) - 1
        for row in raw[1:stop]:
            rid = stored[row["message_uid"]]
            if rid in core:
                chain.append(core[rid])
            elif row["role"] == "tool":
                text = row.get("content") or ""
                chain.append({"role": "tool", "_row_id": rid, "tool_call_id": row["tool_call_id"],
                              "content": "" if _reserved(text, markers) else text})
            elif row.get("tool_calls"):
                chain.append({"role": "assistant", "_row_id": rid, "content": "", "tool_calls": calls(row)})
        hints = _rank_index(engine, query) if ongoing else None
        body = directory(chain, query, budget=cap, window_ids=set(core), scrub=scrub, hints=hints)
    else:
        body = checkpoint(clean, query, budget=cap, searchable=searchable)
    if not body:
        return None
    if not user_count:
        status = (cc._NO_USER_TASK_SENTINEL if engine._summary_has_user_turn is False else
                  "No user statement is quoted in this window. Follow the visible user messages.")
        body = cc.HISTORICAL_TASK_HEADING + "\n" + status + "\n\n" + body
    if (any(x and x in body for x in markers[:-1]) or engine._compression_cancelled()
            or cc._is_summary_refusal(body)):
        return None
    return body


def _turn_stamp(engine):
    """Read only control state. Keep a weak handle and opaque IDs, never the agent."""
    try:
        return _view_stamp(engine)
    except Exception:
        return None


def _view_stamp(engine):
    from agent.message_metadata import current_turn_token
    ref = _bound_ref(engine)
    agent = ref() if ref else None
    if (agent is None or getattr(agent, "_incremental_persistence_failed", False)
            or getattr(agent, "_persist_disabled", False) or getattr(agent, "_session_db", None) is None):
        return None
    # A stock compressor can hold a separate SessionDB facade for the
    # same writer. Compare the actual writer, never just its filename.
    db = agent._session_db
    writer = facade = None
    if (db is not engine._session_db or getattr(engine, "_persistence", None) is not None
            or getattr(agent, "persistence", None) is not None):
        from agent.agent_init_session import agent_interface, stand_in_interface
        from agent.conversation_compression_store import _compressor_interface
        writer = agent_interface(agent)
        if writer is None or writer is not _compressor_interface(engine):
            return None
        facade = stand_in_interface(engine._session_db)
        if db is not engine._session_db and (db is not writer or facade is None
                or getattr(agent, "_context_engine_session_db", None) is not engine._session_db):
            return None
        if facade is not None and facade is not writer and writer.serves_same_store(facade) is not True:
            return None
    token = getattr(agent, "_current_turn_token", None)
    uid = getattr(agent, "_current_turn_message_uid", None)
    if (type(token) is not str or not token or token != current_turn_token()
            or type(uid) is not str or not uid or uid not in agent._current_turn_uids):
        return None
    lease = getattr(agent, "_active_session_turn_lease_holder", None)
    return (id(ref), id(engine._speed_host), token, agent.session_id, id(db), id(writer),
            id(facade), id(lease), uid)


def _index_scope(engine, query):
    from agent import redact
    stamp = _turn_stamp(engine)
    if not stamp or redact._plugin_patterns():
        return None
    # No text from the question or the profile is kept on the engine.
    return _fingerprint([stamp, query, id(redact.redact_derived_text), id(redact.redact_sensitive_text),
                         id(redact.redact_credential_shapes), id(redact._PREFIX_RE), id(redact._PREFIX_SUB_RE)])


def _dynamic_mask(text):
    from agent import redact
    # Reapply both live policy checks at use time. A changed result is a miss.
    return redact.redact_secret_source_values(redact.redact_registered_vault_values(text))


def _rank_index(engine, query):
    try:
        state = engine._turnmill_hints
        if state and state[0] == _index_scope(engine, query):
            return _RankView(query, state[1], _dynamic_mask)
    except Exception:
        pass
    return None


def _collect_hints(engine, rows):
    """Run only between requests in an existing single-user tool loop."""
    from agent import context_compressor as cc
    from agent.redact import redact_derived_text

    if (type(rows) is not list or not (6 <= len(rows) <= 512) or not _open_chain(rows)
            or not engine._speed_ok() or not can_recall(engine) or engine._previous_summary
            or engine._micro_compact_enabled or getattr(engine, "prepared_compaction", None)
            or not engine.abort_on_summary_failure or cc._SUMMARY_ROUTE_PIN.get() is not None
            or cc.data_use_requirement(rows)
            or any(cc._turns._is_context_summary_message(m) for m in rows)):
        return None
    stamp = _turn_stamp(engine)
    if not stamp or rows[0].get("message_uid") != stamp[-1]:
        return None
    question = cc._turns.user_row_provenance(rows[0], for_task=True).human_text
    if type(question) is not str or not 1 <= len(question) <= 5000:
        return None
    query = redact_derived_text(question)
    signature = _index_scope(engine, query)
    if not signature:
        return None
    previous = getattr(engine, "_turnmill_hints", None)
    items = dict(previous[1]) if previous and previous[0] == signature else {}
    index = _RankView(query, items, _dynamic_mask)
    remaining, admissions = 65536, 12

    def inputs():
        for row in reversed(rows[1:]):
            if row.get("role") == "tool":
                yield row.get("content"), ""
            for call in row.get("tool_calls") or ():
                fn = call.get("function") or {}
                name = fn.get("name")
                if type(name) is str and 1 <= len(name) <= 40 and "\0" not in name:
                    yield fn.get("arguments"), name

    # Pay a bounded amount per provider request. A miss never delays the
    # handoff waiting for work or substitutes a different request.
    for value, name in inputs():
        if not admissions or remaining < 80 or len(items) >= 256:
            break
        if type(value) is str and 80 <= len(value) <= remaining and index.prepare(value, name, redact_derived_text):
            remaining -= len(value)
            admissions -= 1
    if stamp != _turn_stamp(engine) or signature != _index_scope(engine, query):
        return None
    return (signature, items) if items else None


def _during(engine, raw, count):
    """The host can take a no-op entry without changing the working generation."""
    from agent import conversation_compression as owner

    started = getattr(engine, "_turnmill_started", None)
    if not started or started[2] != count or started[3] != _turn_stamp(engine):
        return None
    trigger = started[1]
    current = raw[0 if trigger == "post_tool" else -1]
    if current.get("role") != "user" or current.get("message_uid") != started[3][-1]:
        return None
    if _open_chain(raw):
        if trigger != "post_tool":
            return None
    elif trigger != "turn_start_threshold":
        return None
    generation = owner._COMPRESSOR_ATTEMPT_GENERATION.get()
    if (type(generation) is not int or generation <= 0
            or generation != getattr(engine, "_compression_working_attempt_generation", None)):
        return None
    return started, generation


def _intact(engine, scope, turns, proof, search):
    raw, count, sid, store, identity, attempt = scope
    try:
        if (engine._session_db is not store or engine._session_id != sid
                or attempt != _during(engine, raw, count)):
            return False
        if proof and proof != _stored(engine, raw, turns):
            return False
        # Store reads can block. Check the complete turn, authority and
        # generation once more after the last read, including cancellation.
        return (_eligible(engine, raw, count) and _fingerprint(raw) == identity
                and engine._session_db is store and engine._session_id == sid
                and not engine._compression_cancelled() and search == can_recall(engine)
                and attempt == _during(engine, raw, count))
    except Exception:
        return False


def _complete_local(engine, scope, turns, answer, proof, search):
    """Run the pinned native finalizers. No LLM request or substitute prompt exists."""
    from agent import context_compressor as cc
    from agent.agent_runtime_helpers import strip_think_blocks
    from agent.conversation_compression import _raise_if_stale_attempt
    from agent.auxiliary_client import AuxiliaryExplicitCancellation

    # This branch only accepts an initial handoff. The host still plans and
    # commits the window, checks viability, handles retries and owns rollback.
    _raise_if_stale_attempt(engine)
    has_user = engine._summary_has_user_turn
    if has_user is None:
        has_user = engine._transcript_has_real_user_turn(turns)
    if strip_think_blocks(None, answer).strip() != answer.strip():
        raise AuxiliaryExplicitCancellation()
    safe = cc._redact_compaction_text(answer.strip())
    ghosted = list(dict.fromkeys(cc._collect_ghosted_skill_names(turns)))[:cc._MAX_PRUNED_SKILL_MARKERS]
    safe = cc._reinject_pruned_skill_markers(safe, ghosted)
    safe = engine._ground_historical_task_snapshot(safe, turns)
    # Only authenticated user statements are available to the native
    # quote builder. Never automatically quote an operational tool result.
    quoted = [m if m.get("role") == "user" else {"role": m["role"], "content": ""} for m in turns]
    safe = engine._augment_summary_lean(safe, quoted)
    engine._validate_summary_user_provenance(safe, has_user)
    if (not safe.strip() or cc._is_summary_refusal(safe) or cc.data_use_requirement(turns)
            or not _intact(engine, scope, turns, proof, search)):
        raise AuxiliaryExplicitCancellation()
    _raise_if_stale_attempt(engine)
    engine._record_summary_success(safe)
    return engine._with_summary_prefix(safe)


def _rounds(rows):
    if (len(rows) < 6 or rows[0].get("role") != "user"
            or rows[-1].get("role") not in ("user", "tool")):
        return []
    stop = len(rows) - int(rows[-1]["role"] == "user")
    starts = []
    for i in range(1, stop):
        role = rows[i].get("role")
        if role == "assistant":
            if rows[i].get("tool_calls"):
                starts.append(i)
        elif role != "tool":
            return []
    return starts


def _archive_cut(rows, recent, planned=0):
    """Keep the native budgeted tail within whole, directly visible tool rounds."""
    if type(recent) is not int or recent < 1 or type(planned) is not int or planned < 0:
        return None
    starts = _rounds(rows)
    if len(starts) < 2 or (not planned and len(starts) <= recent):
        return None
    # Respect the original row cost before Hermes has replaced any results
    # with tiny file references. Keep the newest complete group in all cases.
    floor = starts[max(1, len(starts) - recent)]
    return max((s for s in starts if s <= planned), default=floor) if planned > floor else floor


def _search_plan(engine, rows, scope, state):
    """Plan using originals. Hermes search refuses anchors on the active side of the cut.

    Never move a whole round out of the visible tail until a checked local directory
    for that exact window is available. Leave the native file archive in place.
    """
    import time
    from agent import context_compressor as cc
    from agent.context_compressor_tail import _LEAN_TAIL_KEEP_TOOL_ROUNDS

    raw, count, sid, store, identity, attempt = scope
    if rows is not raw or not can_recall(engine) or not _rounds(rows):
        return None
    state["wide"] = True
    start, planned = engine._compress_window(rows)
    end = _archive_cut(raw, _LEAN_TAIL_KEEP_TOOL_ROUNDS, planned=planned)
    # Test the first protected response. Hermes maps that index back to the
    # opening call. Applying the same operation to the call selects its predecessor.
    if (not end or start != 1 or end <= start or end + 1 >= len(rows) or rows[end + 1].get("role") != "tool"
            or end != engine._align_boundary_backward(rows, end + 1)
            or (end > planned and len(rows) - end < engine.protect_last_n)
            or len(engine._drop_blank_echoes(rows)) != len(rows)
            or time.monotonic() < engine._summary_failure_cooldown_until
            or not _eligible(engine, rows, count) or engine._compression_cancelled()
            or attempt != _during(engine, rows, count) or cc.data_use_requirement(rows)):
        return None
    price = engine._tail_row_pricer(rows)
    # An atomic group can overshoot the soft target. Never use an enlarged
    # tail near the trigger, even when only the latest group would remain.
    total = sum(price(i) for i in range(end, len(rows)))
    if total > engine.threshold_tokens // 2 or (
            total > engine._tail_soft_ceiling(engine.tail_token_budget) and end < planned):
        return None
    turns = rows[start:end]
    proof = {}
    answer = _candidate(engine, rows, turns, proof=proof, searchable=True)
    if not answer or not proof:
        return None
    state.update(answer=answer, proof=proof, window=_fingerprint(turns), start=start, end=end)
    return [dict(row) for row in rows], 0, start, end


class TurnmillMixin:
    """Accelerate only observed automatic attempts on a verified primary."""

    _turnmill_on = False
    _turnmill_started = None
    _turnmill_hints = None

    def select_context(self, request_messages, *, conversation_messages=None,
                       incoming_message=None, budget_tokens=0):
        try:
            self._turnmill_hints = (_collect_hints(self, conversation_messages)
                                    if self._turnmill_on and budget_tokens == self.context_length else None)
        except Exception:
            self._turnmill_hints = None
        return super().select_context(request_messages, conversation_messages=conversation_messages,
                                      incoming_message=incoming_message, budget_tokens=budget_tokens)

    def on_turn_complete(self, messages, usage=None, **kwargs):
        self._turnmill_hints = None
        return super().on_turn_complete(messages, usage=usage, **kwargs)

    def on_session_reset(self, *args, **kwargs):
        self._turnmill_hints = None
        return super().on_session_reset(*args, **kwargs)

    def on_session_end(self, *args, **kwargs):
        self._turnmill_hints = None
        return super().on_session_end(*args, **kwargs)

    def on_compaction_started(self, event):
        super().on_compaction_started(event)
        self._turnmill_started = None
        if (not self._turnmill_on or event.trigger not in ("post_tool", "turn_start_threshold")
                or not event.attempt_id or event.focus_topic or event.owner.session_id != self._session_id):
            return
        stamp = _turn_stamp(self)
        if stamp:
            self._turnmill_started = (event.attempt_id, event.trigger, event.approx_tokens, stamp)

    def on_compaction_ended(self, event):
        self._turnmill_hints = None
        if self._turnmill_started and self._turnmill_started[0] == event.started.attempt_id:
            self._turnmill_started = None
        super().on_compaction_ended(event)

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False,
                 memory_context="", bypass_cooldown=False, fresh_summary=False):
        scope = None
        try:
            if (not force and not focus_topic and not memory_context and not bypass_cooldown
                    and not fresh_summary and _eligible(self, messages, current_tokens)):
                attempt = _during(self, messages, current_tokens)
                if attempt:
                    scope = (self, (messages, current_tokens, self._session_id, self._session_db,
                                  _fingerprint(messages), attempt), {})
        except Exception:
            pass
        token = _fold.set(scope)
        try:
            return super().compress(messages, current_tokens=current_tokens, focus_topic=focus_topic,
                                    force=force, memory_context=memory_context, bypass_cooldown=bypass_cooldown,
                                    fresh_summary=fresh_summary)
        finally:
            _fold.reset(token)

    def _plan_compaction_window(self, messages):
        holder = _fold.get()
        if holder and holder[0] is self:
            from agent.auxiliary_client import AuxiliaryExplicitCancellation
            try:
                selected = _search_plan(self, messages, holder[1], holder[2])
            except AuxiliaryExplicitCancellation:
                raise
            except Exception:
                holder[2].clear()
                holder[2]["wide"] = True
            else:
                if selected:
                    return selected
        return super()._plan_compaction_window(messages)

    def _commit_window(self, originals, plan, pruned_count, start, end):
        holder = _fold.get()
        if holder and holder[0] is self and "answer" in holder[2]:
            from agent.auxiliary_client import AuxiliaryExplicitCancellation
            state = holder[2]
            if (not state.get("accepted") or (start, end) != (state["start"], state["end"])
                    or _fingerprint(originals) != holder[1][4] or _fingerprint(plan) != holder[1][4]):
                raise AuxiliaryExplicitCancellation()
        return super()._commit_window(originals, plan, pruned_count, start, end)

    def _generate_summary(self, turns_to_summarize, focus_topic=None, memory_context="", bypass_cooldown=False):
        import time
        from agent import context_compressor as cc
        from agent.auxiliary_client import AuxiliaryExplicitCancellation
        from agent.conversation_compression import _raise_if_stale_attempt

        holder = _fold.get()
        turns = turns_to_summarize
        if holder and holder[0] is self and not memory_context and not bypass_cooldown:
            scope = holder[1]
            raw, count, sid, store, _, _ = scope
            proof, answer = {}, None
            _raise_if_stale_attempt(self)
            if self._compression_cancelled():
                raise AuxiliaryExplicitCancellation()
            search = can_recall(self)
            state = holder[2]
            if "answer" in state:
                if (not search or _fingerprint(turns) != state["window"] or self._summary_has_user_turn is False
                        or time.monotonic() < self._summary_failure_cooldown_until):
                    raise AuxiliaryExplicitCancellation()
                result = _complete_local(self, scope, turns, state["answer"], state["proof"], True)
                state["accepted"] = True
                return result
            try:
                if (not state.get("wide") and self._session_db is store and self._session_id == sid
                        and _eligible(self, raw, count) and not cc.data_use_requirement(turns)
                        and time.monotonic() >= self._summary_failure_cooldown_until):
                    answer = _candidate(self, raw, turns, proof=proof, searchable=search)
            except AuxiliaryExplicitCancellation:
                raise
            except Exception:
                # Unrecognized inputs use full native serialization, with no
                # transcript or exception text sent to logs by this plugin.
                pass
            if answer and proof:
                return _complete_local(self, scope, turns, answer, proof, search)
            if not _intact(self, scope, turns, proof, search):
                raise AuxiliaryExplicitCancellation()
        return super()._generate_summary(turns, focus_topic=focus_topic, memory_context=memory_context,
                                         bypass_cooldown=bypass_cooldown)
