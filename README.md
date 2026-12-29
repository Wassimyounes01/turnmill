![Turnmill — local context compression for Hermes Agent](assets/turnmill.svg)

<p align="center">
  <a href="docs/REPRODUCE.md"><b>Run the experiment</b></a> &nbsp; · &nbsp;
  <a href="docs/MEASUREMENTS.md"><b>Measurement guide</b></a> &nbsp; · &nbsp;
  <a href="docs/ARCHITECTURE.md"><b>Inspect the engine</b></a> &nbsp; · &nbsp;
  <a href="SECURITY.md"><b>Trust boundaries</b></a>
</p>

# Keep the answer close. Keep the source intact.

Turnmill helps a local Hermes Agent continue a long conversation when the next turn would trigger a summary. It reads the new question, selects earlier evidence on the CPU and leaves the original messages in the Hermes archive. An eligible turn skips one model call.

A small change of subject can make a different part of the conversation essential. Ask about a shipping order and the receipt matters. Ask who approved the change and the correction matters. Turnmill waits for the actual question before choosing what the model sees.

> **Experimental · v0.1.0**  
> Built for one [pinned Hermes Agent revision](https://github.com/NousResearch/hermes-agent/tree/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec), a local OpenAI-compatible endpoint and a 98,304-token profile. Try a disposable profile first. An extract can omit facts, and archive retrieval can add a turn.

## Try the selector

From the checkout with Python 3.12 or later, run the following offline demo. It needs only the standard library.

```sh
python -B -m turnmill demo
python -B -m unittest discover -s tests
```

The demo builds **194 messages** from a seed and checks eight requested values across the protected user text, selected evidence and recent turns. It also checks that the original messages are unchanged. A passing demo means the values are present. The [model experiment](docs/REPRODUCE.md#compare-three-answers) grades the answers separately.

To install the packaged CLI in a dedicated Python environment, run `python -m pip install .` and then `turnmill demo`. This step installs the command only. The Hermes extension requires a separate manual step.

## What happens at a context boundary

| Earlier history | What reaches the next model call |
| --- | --- |
| A long discussion with a correction | Complete, ordered excerpts with durable row numbers and native user quotes |
| A long sequence of jobs for one user | A map of the calls and results, with likely matches and exact recovery instructions when archive search is available |
| Repeated lines in a successful terminal result | An optional reversible representation with line counts and preserved numbering |
| Unsupported input, an uncertain source or an unavailable extension | The native Hermes path, or cancellation if the source changed during verification |

**No weights, database migration, background inference or external embedding service.** Original archive retention still depends on your Hermes settings. The optional line codec has stricter compatibility requirements. Leave it off for the first trial.

## Install into a new profile

Use the Python environment that normally runs the pinned Hermes checkout. Replace the example paths and endpoint with local values. The installer creates configuration only in an empty directory. Keep the trial profile outside the checkout.

```sh
python -B -m turnmill check --source ./hermes-agent
mkdir ../trial-profile
python -B -m turnmill install --source ./hermes-agent --home ../trial-profile --model local-example --url http://127.0.0.1:8080/v1 --fresh
python -B -m turnmill verify --home ../trial-profile
```

Point a new Hermes process at that profile using `HERMES_HOME`. The installer never launches a server or changes the running agent. Read [the setup and rollback guide](docs/REPRODUCE.md) before enabling it. A source mismatch means that release is unsupported.

## Explore the project

| Goal | Start here |
| --- | --- |
| Follow one answer from history to archive | [Architecture](docs/ARCHITECTURE.md) |
| Check performance and known misses | [Measurements](docs/MEASUREMENTS.md) |
| Evaluate a new model or machine | [Experiment brief](docs/PLAYBOOK.md) |
| Read the ranking and recovery code | [Selector](turnmill/extract.py) · [Tool directory](turnmill/directory.py) · [Hermes adapter](turnmill/adapter.py) |
| Test deterministic decoding separately | [Sampler comparison](turnmill/decode.py) |
| Review installation and provenance | [Installer](turnmill/install.py) · [Source pins](turnmill/pins.py) · [Third-party notices](THIRD_PARTY_NOTICES.md) |

Turnmill is an independent project distributed under the [MIT license](LICENSE). Obtain Hermes Agent, a suitable model and its inference runtime separately under their own terms.
