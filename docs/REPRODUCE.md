# Reproduce, inspect, undo

[Overview](../README.md) · [Architecture](ARCHITECTURE.md) · [Results](MEASUREMENTS.md)

## Start offline

Run the first two commands in a checkout with Python 3.12 or later. No server, model or Hermes installation is required.

```sh
python -B -m turnmill demo --seed 7351
python -B -m unittest discover -s tests
```

The demo times input checks and evidence selection. It simulates the protected regions and includes no database time. The integration test below exercises actual Hermes preflight, persistence and retrieval.

Alternate seeds can contain ambiguous changes. The demo exits successfully only for a `complete` selection. It exits with code 1 for `declined` when the selector falls back to the original history or `incomplete` when the selection misses fields. Record these results when comparing seeds. A changed source raises a separate error.

## Check the host

Use a trusted checkout of [Hermes Agent at the reviewed commit](https://github.com/NousResearch/hermes-agent/tree/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec) with its dependencies installed. The examples use a shell in the Turnmill checkout. Set the paths to your Hermes checkout, its environment's Python executable and its site-packages directory. On Windows the last two commonly end in `Scripts/python.exe` and `Lib/site-packages`.

```sh
SRC=./hermes-agent
PY=./runtime/bin/python
PKG=./runtime/lib/python3.14/site-packages

"$PY" -B -m turnmill check --source "$SRC"
"$PY" -IBS tests/hermes_check.py --source "$SRC" --packages "$PKG"
"$PY" -IBS tests/hermes_check.py --source "$SRC" --packages "$PKG" --lines
```

The test creates an isolated temporary profile and disables automatic dependency installation for its child process. It also simulates an unavailable Git executable for the optional version display. Both source integrity checks remain active. Install any required Hermes dependencies before running it. It checks plugin discovery, a real user turn, protection of an explicit summary route, an automatic checkpoint and retrieval of an omitted identifier after reopening SQLite. The line variant also runs a synthetic terminal result through the registered hook and row builder without starting a command.

**A failed source check is a stop condition.** Review the differences and repeat all integration tests before maintaining a new set of pins. Never regenerate hashes just to make a check green.

## Compare three answers

```sh
"$PY" -IBS tests/long_eval.py --source "$SRC" --packages "$PKG" --case ledger --seed 7351
```

The default run is offline. It prepares the CPU and native inputs using Hermes and verifies a read-only archive. The live option requires a ready, trusted server with sufficient room for roughly 82,000 input tokens, tool schemas, and the full output allowance. It may take several minutes. A development profile and an idle machine are recommended.

```sh
"$PY" -IBS tests/long_eval.py --source "$SRC" --packages "$PKG" --case ledger --seed 7351 --model local-example --url http://127.0.0.1:8080/v1 --run
```

- **full** sends the generated source and final question.
- **fresh** builds the native summary request, asks the local model, and reapplies the response only after verifying the same input. Its time includes the summary call.
- **cpu** sends the committed extract and the identical final question.

Every arm receives the same tools. A read-only Hermes reader handles a single shared, committed synthetic archive. The file tool is a bounded in-memory stand-in for the generated tool results. No model-selected path is opened. The evaluator allows at most four archive calls per answer. The serial estimate charges the lookup time and every model call, excluding process setup, interprocess communication and scoring. The driver also prints preparation time and wall time per arm. CPU preparation happens up front. Fresh summary reapplication starts another worker, so the driver wall times include different amounts of setup. The test fails on an incomplete generation. Record that failure before retrying.

| Case | What the answer must recover |
| --- | --- |
| `ledger`, `registry` | Eight ordered values including a corrected reference, a tool argument and two result values |
| `archive` | A phrase, material, corrected courier and current priority from a long discussion |
| `recent` | A recent assignment and earlier priority from the same generated discussion |
| `jobs` | A batch argument and archived receipt, a corrected loading bay and two other values |
| `followup` | The bay correction, permanent desk and closing counter after the same sequence of jobs |

Only use `--checkpoint-flag` with a relay implementing the optional `hermes_checkpoint` request extension. Standard servers should omit it. The benchmark uses seeded, greedy answers and a separate summary request. Chat templates, default penalties, reasoning settings and relay rewrites can change results. The token usage fed into the offline Hermes pressure check is simulated. For live timing, use the actual server token counts.

## Evaluate decoding separately

```sh
python -B -m turnmill.decode --model local-example --url http://127.0.0.1:8080/v1 --challenger device --count 12 --seed 9191
```

Without `--run` the command prints the plan and exits. A live comparison requires OpenAI-style streaming with the pinned llama.cpp timing fields. The options `one`, `direct` and `device` change the sampler request on explicit, greedy, tool-free tasks. Verify that the serving layer honors the settings. Count a speed pair only when both answers are correct and the text, hidden-trace digest, prompt work, cached prefix count and generated length match. Keep the original sampler for ordinary use unless independently validated.

## Install and undo

Use a new empty profile and an exact local model ID. The source check runs again at installation. The example profile assumes a compatible 98,304-token server. An installation receipt can verify file contents but cannot prove that a running process loaded them.

```sh
mkdir ../trial-profile
"$PY" -B -m turnmill install --home ../trial-profile --source "$SRC" --model local-example --url http://127.0.0.1:8080/v1 --fresh
"$PY" -B -m turnmill verify --home ../trial-profile
HERMES_HOME="$PWD/../trial-profile" hermes
```

Quit the test session before removing the package. If the scratch configuration was changed, compare it with your original first. The installer refuses to erase a modified file.

```sh
"$PY" -B -m turnmill remove --home ../trial-profile
```

A non-fresh installation only adds plugin files and a receipt. It leaves the existing configuration alone. Review the [generated settings](../turnmill/install.py) in a scratch profile, then configure `context.engine` as `turnmill` in the intended profile. Restore its previous engine setting before removal. Remove any corresponding optional plugin entry you added manually. Never merge two context engines into one profile.

The installer removes only files it can reproduce exactly. It leaves databases, logs, generated bytecode and extra files alone. If an empty-looking plugin directory survives removal, inspect it and move that residual directory to a separate backup location before reinstalling. Use the same Turnmill version for removal.

## Optional line codec

Add `--lines` to the install command for an isolated compatibility trial. The codec estimates the cost of JSON continuation tokens assuming a tokenizer that separates fields at ASCII spaces and partitions decimal runs into groups of at most three digits. Validate the token counts with your actual model and renderer before enabling it. It declines unsupported output, failures, changed call metadata or ambiguous local sessions.

To recover a saved tool content string, pass its exact UTF-8 bytes on standard input. The command opens no profile.

```sh
python -B -m turnmill.lines expand < ../stored-content.txt > ../recovered-content.txt
```

A caller should verify the exit code and keep the original until byte equality is established. Turning off the hook changes future rows only. It does not rewrite historical rows.
