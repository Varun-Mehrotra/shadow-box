# Shadow Box

A cognitive sparring partner for Codex. Challenge a decision one question at a time, design a small experiment, or revisit a prediction after the results come in.

## Install

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/). From this directory run

```sh
uv run shadow_box.py install
```

This creates the user skill under `~/.agents/skills/shadow-box` and refuses to overwrite an existing installation. In a new Codex chat try

> $shadow-box I want to rewrite my app before inviting beta users. Challenge my reasoning.

Codex follows the generated Markdown. Ordinary sparring needs no separate DSPy API calls or MCP server.

## Develop and test

Start with [pipeline.py](pipeline.py) to follow the calls in order. `ShadowBox.forward` identifies the decision and its assumptions, then calls `spar` or `plan`. Call `review_result` later with the original decision, test and observed outcome.

Edit the eight typed signatures in [signatures.py](signatures.py) to change module instructions or fields. Keep the project files together. [shadow_box.py](shadow_box.py) handles commands, export and tuning. [skill_template.md](skill_template.md) tells Codex how to use the exported instructions.

 Export to a fresh path to preview the instructions. Run the offline integration checks with a simulated model.

```sh
uv run shadow_box.py export preview.md
uv run --with dspy==3.5.0 python test_shadow_box.py
```

## Optional interactive tuning

Collect sanitized cases manually. The last distinct case is used for validation. Start with at least two and reserve additional unseen decisions to test in Codex.

```sh
uv run shadow_box.py case "Should I rewrite our app?" --goal "Identify evidence that a rewrite would help"
uv run shadow_box.py case "Should I hire a designer?" --goal "Check what limits adoption"
uv run shadow_box.py tune --model "$DSPY_MODEL"
```

Set `DSPY_MODEL` to a provider/model identifier and configure the provider credentials in your environment first. Tuning sends cases and feedback to the model provider and can incur charges. The budget counts metric calls, and each evaluation can involve multiple model requests.

Score each new question from 0 to 2 and explain why. GEPA tunes the five sparring steps. Inspect `candidate/modules.md` and compare its questions in Codex before replacing the installed `references/modules.md`. The export carries instructions and field names. Codex may follow them differently from the Python pipeline.

Choose a new output directory with `--out` for each run. Keep cases, feedback, credentials and candidate outputs private, including any custom paths.
