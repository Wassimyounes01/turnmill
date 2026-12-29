# Measurement notes

[Overview](../README.md) · [Reproduce](REPRODUCE.md) · [Architecture](ARCHITECTURE.md)

## Read the clocks separately

| Clock | Starts | Ends |
| --- | --- | --- |
| Selector | Clean inputs available | Evidence chosen |
| Handoff | New user turn enters preflight | Hermes returns the committed view |
| Time to first answer | Handoff starts | First nonblank answer content reaches the client |
| Decode | Server starts its prediction timer | Server reports prediction time |
| Answer | Handoff starts | Last answer event arrives |

An eligible checkpoint skips the native summary call. Selection, archive I/O, input processing and generation still take time. In the three-arm study, model time, archive calls and the measured handoff are added serially. Fixture creation and rebuilding an isolated verification store are reported separately from turn work.

## Reproduce a comparison

Run the [offline selector check](REPRODUCE.md#start-offline) before testing a server. The seeded demonstration reports characters and recovered fields. Token counts vary with the serving template and tokenizer.

For a model comparison, use the [three-answer procedure](REPRODUCE.md#compare-three-answers). Record model version, context limit, sampler, cache state, workload, first answer latency, end-to-end time, archive calls and missing fields for each arm. A skipped summary can save one model call. Archive retrieval can add calls, and evidence selection can miss details.

For [sampler trials](REPRODUCE.md#evaluate-decoding-separately), alternate the request order and compare matched pairs only. Report how many pairs were excluded and why. Keep sampler changes opt-in. A result on one server may change on another model, backend or request type.

For this [llama.cpp implementation](https://github.com/ggml-org/llama.cpp/blob/87a9305f08205364d0b1c3fcee77ef72f6477501/tools/server/server-common.h#L489-L520), compute throughput as 1,000 times the sum of `predicted_n − 1` divided by the sum of `predicted_ms`. The initial prompt evaluation already produced the first prediction.

## What a result can establish

- A passing structural test proves a fixture retained a field or restored an archived message. Only a generated answer can pass an answer test.
- Count a newly wrong field against the method even when its aggregate score rose. Keep failures and missing telemetry visible.
- A shorter prompt changes the active attention history. It cannot establish a reduction in allocated GPU memory.
- Timing depends on the model, prompt, hardware, thermal state, serving build, cache policy and concurrent work. A finite set of tests cannot prove universal quality parity.
