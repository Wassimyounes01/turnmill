# A repeatable optimization brief

[Start here](../README.md) · [Run the tests](REPRODUCE.md) · [Evidence](MEASUREMENTS.md)

Copy the brief below into the agent responsible for a new evaluation. Give it a scratch profile, a verified Hermes checkout and the model ID of an already-running local endpoint. Keep production conversations outside the experiment.

---

## Goal

Improve correct, verified completions per minute on long Hermes conversations with unique information. Reduce the pause at a context boundary. Protect every previously correct answer, source message, user correction, tool pairing, authorization check and recovery path. Stop promotion if a single previously correct answer becomes wrong.

### Establish the baseline

1. Record the exact host revision, context settings, model, quantization, supported tools and serving engine. Identify which model handles summaries. Verify the source pins. Never guess that two models share a tokenizer.
2. Trace one turn from the new user message through preflight, the summary boundary, archive commit, prompt rendering, the first visible answer and its last byte. Record any hidden preparation or retry.
3. Collect separate results for full history, the current native summary and a CPU checkpoint. Include a cold run and a contended run. Keep the machine, tool list, decoding policy, cache state and output limits identical within each comparison.
4. Freeze the code, scoring rules and task families. Then draw new seeds. Counterbalance execution order. Keep all failures and report excluded clocks with reasons.

### Challenge the proposed change

- Require early facts, a correction in the middle, a late instruction, similar labels, an explicit reversal, and evidence found only in tool arguments or results. Change the final question without changing earlier history.
- Include long exchanges with no repeated text and a conversation dominated by tools after one human request. Hold out an unrelated question. Require an honest fallback when the answer is unavailable.
- Edit a row without changing its ID. Replace the tool result, reassign the session, disable recovery, and cancel during the second store read. A stale checkpoint must never commit.
- Close and reopen the archive. Verify original content and exact anchors, including a value omitted from the active view. Check values with token boundaries. Count an answer only when the final response passes its schema and every required field.
- Test forced compaction, a prior summary, unsupported media, a pinned route, a delegate, an unavailable plugin, an interrupted response, and a changed installation file. Preserve the original behavior.

### Measure the effect

Measure CPU selection, all validation work, the complete handoff, summary inference, prompt prefill, time to the first visible answer, decode time and total elapsed time separately. Count every model and archive round. Publish the median, p95, sample count, wins by order and the number of missing or changed fields.

For a sampler comparison use a separate, explicitly greedy, tool-free experiment. Require identical prompt work, cache counts, exact output, reasoning trace and generated length. Verify which parameters reached the server. Interpret the server clock using its pinned implementation. For a history-width experiment hold the continuation fixed and report unmatched traces separately.

### Make a decision

Keep the best reversible change that passes all checks on unseen tasks. Repeat the measurements independently. Preserve the original model and route on ambiguous cases. Verify uninstall and restoration on a disposable copy. Report remaining limits in plain language.

Never include real prompts, chat rows, private endpoints, local paths, configuration files, credentials, user IDs or personal Git metadata in a public result. Release only reproducible synthetic tasks, source and aggregate measurements.
