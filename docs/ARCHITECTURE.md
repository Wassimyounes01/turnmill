# The boundary between a chat and its archive

[Overview](../README.md) · [Experiments](REPRODUCE.md) · [Trust boundaries](../SECURITY.md)

## Follow one turn

```text
                 New user message
                         │
               Native Hermes preflight
                         │
             Is automatic compaction due?
           no ───────────┤
           │             │ yes
           │      Check owner, route and store
           │             │
           │      Verify original messages
           │             │
           │      Select evidence on CPU ─────── uncertain ──┐
           │             │                                   │
           │      Recheck source and cancellation    Native summary
           │             │                                   │
           │             └────── Native commit and archive ──┘
           │                            │
           └────────────────────────────┘
                          │
                   Next model call
```

A change during verification cancels the stale attempt. Hermes owns the commit and its existing transaction checks.

### 1. A narrow entry point

The installer builds a single engine module so the host never discovers half a plugin. The [entry point](../turnmill/entry.py) checks the pinned source files, plugin isolation mode and the actual bound compressor. The [adapter](../turnmill/adapter.py) scopes one automatic call and its summary window using context variables. Other owners, explicit routes, forced compression, prior summaries, background preparation and unsupported messages retain the native path.

The adapter compares the durable conversation with the live copy in order. It accepts at most one fresh user message after the stored prefix. Row IDs, message identities, content, typed tool occurrences and relevant metadata must agree. A second read follows selection. An owner switch, content edit or cancellation at that boundary invalidates the attempt.

### 2. A question changes which facts matter

The [selector](../turnmill/extract.py) scores complete passages by term rarity, neighboring word pairs, corrections and position. It reserves scarce references and the latest matching labels. It links short answers to the question that gave them meaning, keeps label/value continuations together and preserves the original order. A long identifier cannot be cut in half to satisfy a character budget.

Short, tightly constrained tool data can be retained as one quoted name, argument string and result. Other results receive archive locators. The current user message, protected user section and recent tail remain the responsibility of Hermes. The checkpoint is a guide to earlier records. Ranking can miss a paraphrase, an implicit correction or an indirect dependency.

### 3. One request can produce many tool calls

Hermes can archive a large result while its original call remains visible. Consequently the input to the summarizer can be much smaller than the set of records that just moved out of view.

The [tool directory](../turnmill/directory.py) maps the complete, verified chain for an eligible single-request history. The unit of recovery is a durable database row. For example, `44 → 45` means the invocation is at row 44 and its output at row 45. A positive exit status, a reported success flag and a verified user outcome have different meanings.

The directory uses the host's existing weak reference to check that this agent can actually use `session_search`. It never grants that capability. Look up a missing result by its result row. For exact arguments, use the call row. Nearby records may be clipped or belong to another member of a batch. A live row can be unavailable to search because it is already in context. Verify that the returned anchor equals the requested ID. The benchmark rejects a nearby substitute.

### 4. Two independent optimizations

- [Pressure handling](../turnmill/pressure.py) avoids repricing unchanged tail rows after every successful demotion. Existing spill, budget and commit rules still apply.
- The optional [line codec](../turnmill/lines.py) counts consecutive identical lines in eligible new local terminal outputs. The original display and observer path stay intact. A single-use check ties the stored representation to the verified call and result. A separate decoder verifies the representation before expansion. Use the codec only after checking the tokenizer and runtime assumptions in the [test guide](REPRODUCE.md).

### 5. Where the time goes

The inference server renders the remaining messages, tokenizes them and processes the prompt. It can reuse a matching cached prefix. Different content near the start can invalidate later cached positions. As generation proceeds the model attends to prior state. A shorter active prompt can reduce prompt work and change decode speed. It does not establish a change in the amount of VRAM reserved by a serving process.

A server may use a draft model to propose several tokens for verification by the target. Turnmill leaves the model and server configuration unchanged. The [sampler benchmark](../turnmill/decode.py) changes only explicit test requests. See [the server prediction timer](https://github.com/ggml-org/llama.cpp/blob/87a9305f08205364d0b1c3fcee77ef72f6477501/tools/server/server-common.h#L489-L520).

### Why test the middle of the history?

Long inputs can obscure information far from the ends. Corrections and requests that depend on multiple turns make recall harder to evaluate. The generated cases here test both issues. These are independent fixtures and carry no published benchmark score. See [Lost in the Middle](https://arxiv.org/abs/2307.03172) and [LongMemEval](https://arxiv.org/abs/2410.10813).

For the upstream contract, inspect the pinned [context compressor](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/agent/context_compressor.py), [prepared compaction](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/agent/prepared_compaction.py) and [session search](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/tools/session_search_tool.py).
