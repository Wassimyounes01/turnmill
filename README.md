![Turnmill — local context compression for Hermes Agent](assets/turnmill.svg)

# Turnmill

**Choose earlier evidence for the question the user just asked.** When a long Hermes conversation reaches its summary threshold, Turnmill selects relevant history on the CPU and keeps the original messages in the Hermes archive. An eligible turn skips one model call.

[Quick start](#quick-start) · [How it works](#how-it-works) · [Install](#install-into-a-new-profile) · [Experiments](docs/REPRODUCE.md) · [Safety](SECURITY.md)

## Which part of a long chat matters right now?

A launch conversation contains a first date, a correction and a later sign-off. Asking “When do we launch?” needs the correction. Asking “Who approved the new date?” needs the sign-off. Turnmill can select different passages from the same history for each question.

- **Recover a decision** — Keep direct user wording available when a later summary leaves out an exception.
- **Investigate a tool result** — Use the map of earlier calls and results to locate relevant output. Go back to the archived message when an exact line matters.

> [!TIP]
> Try `python -B -m turnmill demo` on Python 3.12 or newer. Compare the selected text size with the number of requested values it retained.

The offline demo measures retrieval on synthetic messages. It cannot guarantee a correct model answer. Check the supported Hermes release before installing.

## Find the audio settings from an earlier editing session

A running chat summary may remember that a podcast is ready but omit which sample rate the editor chose. Pasting every export log back into chat also brings along unrelated sessions.

**Worked example** — Use an archived discussion with a 48 kHz master and a 44.1 kHz preview. Ask “Which sample rate did we use for the preview?” Then ask about the master. Inspect the selected excerpts for each question. The target evidence pairs the preview with 44.1 kHz and the master with 48 kHz.

**What you gain** — Compare the relevant original rows against each selection before relying on a generated answer. If a selection drops the distinction, retrieve the archived passage.

**When to keep it simple** — Use the original two lines directly when you already know where they are. Selection can miss a fact.

[Compare related tools](../../../genesis-suite/blob/codex/initial-release/TOOLS.md) · [Test against your current workflow](../../../genesis-suite/blob/codex/initial-release/WORKFLOWS.md)

## Quick start

Run the selector offline with **Python 3.12+** from the checkout. The demo needs only the standard library. It uses synthetic messages and leaves your Hermes profile alone.

```sh
python -B -m turnmill demo
```

The default example uses seed `7351`. It checks that all eight requested values appear in the selected evidence, protected user text and recent turns, then confirms the original messages are unchanged.

| Original history | Selected view | Requested values | Source changed |
| --- | --- | --- | --- |
| 194 messages · 307,964 characters | **72,731 characters** | **8 of 8 present** | No |

These are character counts from one synthetic example. Finding the requested values does not establish that a model will answer correctly. The [three-answer experiment](docs/REPRODUCE.md#compare-three-answers) grades model answers separately.

Run `python -B -m unittest discover -s tests` for the offline suite. To install just the command in a dedicated Python environment, use `python -m pip install .` and run `turnmill demo`. Enabling the Hermes extension takes a separate step.

## How it works

Imagine a shipping address changes halfway through a long conversation. **“Where should it go?”** calls for the corrected address. **“Who approved the change?”** calls for the approval message. Turnmill waits for the new question before choosing what to include.

| Earlier history | What reaches the next model call |
| --- | --- |
| **A correction** in a long discussion | Ordered excerpts with stable row numbers and original user quotes |
| **A series of tool calls** for one user | A map of calls and results, likely matches and exact recovery instructions when archive search is available |
| **Repeated terminal lines** in a successful result | An optional reversible representation with line counts and preserved numbering |
| **Unsupported input**, an uncertain source or an unavailable extension | The native Hermes path, or cancellation if the source changed during verification |

The selector requires **no model weights, database migration, background inference or external embedding service**. Archive retention depends on your Hermes settings. An extract can miss facts, and retrieving omitted messages may add a turn.

## Install into a new profile

> **Experimental · v0.1.0** — The integration targets one [pinned Hermes Agent revision](https://github.com/NousResearch/hermes-agent/tree/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec), a local OpenAI-compatible endpoint and a 98,304-token profile. Start with an empty, disposable profile. Stop if the source check fails.

Read the [setup and rollback guide](docs/REPRODUCE.md#install-and-undo) and [trust boundaries](SECURITY.md) first. Use the Python environment for the pinned Hermes checkout. Replace the example paths, model ID and endpoint with your local values. Keep the new profile outside the checkout.

```sh
python -B -m turnmill check --source ./hermes-agent
mkdir ../trial-profile
python -B -m turnmill install --source ./hermes-agent --home ../trial-profile --model local-example --url http://127.0.0.1:8080/v1 --fresh
python -B -m turnmill verify --home ../trial-profile
```

The installer creates configuration only in an empty directory. It never launches a server or changes the running agent. Point a new Hermes process at the trial profile with `HERMES_HOME`. **Verify runtime activation** using the [isolated integration check](docs/REPRODUCE.md#check-the-host). The optional [line codec](docs/REPRODUCE.md#optional-line-codec) has stricter compatibility requirements. Leave it off for the first trial.

## Explore the project

| Goal | Start here |
| --- | --- |
| Follow one answer from history to archive | [Architecture](docs/ARCHITECTURE.md) |
| Separate selection time from model latency | [Measurement guide](docs/MEASUREMENTS.md) |
| Evaluate a new model or machine | [Experiment brief](docs/PLAYBOOK.md) |
| Read the ranking and recovery code | [Selector](turnmill/extract.py) · [Tool directory](turnmill/directory.py) · [Hermes adapter](turnmill/adapter.py) |
| Test deterministic decoding separately | [Sampler comparison](turnmill/decode.py) |
| Review installation and provenance | [Installer](turnmill/install.py) · [Source pins](turnmill/pins.py) · [Third-party notices](THIRD_PARTY_NOTICES.md) |

Turnmill is an independent project distributed under the [MIT license](LICENSE). Obtain Hermes Agent, a suitable model and its inference runtime separately under their own terms.
