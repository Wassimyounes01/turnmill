# Trust boundaries

Turnmill executes inside Hermes and can see the same conversation text as its host. Install only reviewed code into an environment you trust. Hermes plugins execute Python. A local service can also proxy to a remote provider. Verify the server and its logging policy before using private input.

## What leaves the process

- The selector uses CPU and the already-bound Hermes store. It opens no model connections. Hermes continues to make its own normal summary calls when selection declines.
- A checkpoint is part of the next model input. It can contain private user quotes and historical evidence. The existing Hermes store, spill files, backups, model server and provider privacy settings all remain relevant.
- The standalone demo and unit tests use generated data. The offline integration worker runs under a temporary home with network and write restrictions. Its Python audit hooks help catch mistakes. A malicious Python package can escape assumptions made by an in-process test.
- The optional live benchmarks submit generated conversations only to an explicit IPv4 loopback endpoint. The test archive accepts a fixed set of arguments. It has no shell dispatcher. Its virtual file reader uses an in-memory table and never opens a path supplied by a model.

## Controls and limits

1. **Check the source.** The extension verifies a list of reviewed Hermes files after normalizing line endings. Unexpected versions are unsupported. These checks assume trusted Python, dependencies and local storage. They do not authenticate a download.
2. **Preserve authority.** The extension is limited to a local primary owner, matching model and endpoint. Historical content can contain misleading instructions. Keep native permission prompts, sandboxing, redaction and tool policies in force. Verify the source before acting on consequential instructions.
3. **Protect recovery.** An extract is selective. Keep the original database and protected spill files, restrict access and apply your own retention policy. If you remove those files, earlier details may no longer be recoverable.
4. **Use one writer.** Stop processes using the test profile before installation or removal. Use a dedicated directory on trusted local storage. The installer rejects unexpected files at its destinations and refuses to remove changed content. It does not defend against a hostile local process racing filesystem operations.
5. **Review optional features.** The line codec instruments two pinned Hermes tool-result functions in process. Use it only after testing those exact files and tokenizer assumptions. Preserve the matching decoder until you have expanded any historical rows you need.

## Reporting a problem

Use private vulnerability reporting in the repository if enabled. Otherwise file a short public request for a private contact method without including sensitive details. Provide the version, affected component, expected behavior and a small synthetic reproduction. Exclude real conversation text, database files, local paths, credentials and server logs.
