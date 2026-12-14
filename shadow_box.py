# /// script
# requires-python = ">=3.11"
# dependencies = ["dspy==3.5.0"]
# ///
"""Shadow Box development tools. Run with uv run shadow_box.py --help.

export writes the eight Markdown modules without using an API.
case records a sanitized decision and optional learning goal in a local file.
tune sends case inputs to the configured model and asks YOU to score new
questions from 0 (miss) through 2 (productive). The reflection model sees
feedback. Use non-sensitive examples. Review candidate Markdown before adoption.
"""

import argparse
import shutil
import json
from pathlib import Path

from pipeline import ShadowBox


def build():
    return ShadowBox()


def export(program, path):
    blocks = ["# Shadow Box modules"]
    for name, step in program.named_predictors():
        sig = step.signature
        blocks.append(
            f"## {name}\n\nInputs — {', '.join(sig.input_fields)}\n\n"
            f"Output — {', '.join(sig.output_fields)}\n\n{sig.instructions.strip()}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        f.write("\n\n".join(blocks) + "\n")


def tune(args):
    import dspy

    rows = [json.loads(s) for s in args.file.read_text().splitlines() if s.strip()]
    cases = {r["conversation"].strip(): r["goal"] for r in rows}
    if len(cases) < 2:
        raise SystemExit("Add at least two distinct cases. The last is for validation.")
    data = [
        dspy.Example(conversation=c, goal=g).with_inputs("conversation")
        for c, g in cases.items()
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    lm = dspy.LM(args.model)
    dspy.configure(lm=lm)
    ratings = {}

    def judge(gold, pred, trace=None, pred_name=None, pred_trace=None):
        key = (gold.conversation, pred.question)
        if key not in ratings:
            print(
                f"\nCase: {gold.conversation}\nGoal: {gold.goal}\nQuestion: {pred.question}"
            )
            score = input("0 miss / 1 partial / 2 productive > ").strip()
            while score not in ("0", "1", "2"):
                score = input("Enter 0, 1 or 2 > ").strip()
            note = input("Why? > ").strip()
            with (args.out / "ratings.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        dict(
                            conversation=key[0],
                            question=key[1],
                            score=int(score),
                            feedback=note,
                        )
                    )
                    + "\n"
                )
            ratings[key] = dspy.Prediction(
                score=int(score) / 2, feedback=f"Goal: {gold.goal}. Reviewer: {note}"
            )
        return ratings[key]

    opt = dspy.GEPA(
        metric=judge,
        reflection_lm=lm,
        num_threads=1,
        reflection_minibatch_size=1,
        max_metric_calls=args.budget,
        use_merge=False,
    )
    program = build()
    if args.state:
        program.load(str(args.state))
    best = opt.compile(program, trainset=data[:-1], valset=data[-1:])
    best.save(str(args.out / "state.json"))
    export(best, args.out / "modules.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    install_cmd = commands.add_parser(
        "install", help="Create a new local Codex skill without overwriting"
    )
    install_cmd.add_argument(
        "--dir", type=Path, default=Path.home() / ".agents" / "skills" / "shadow-box"
    )
    install_cmd.add_argument("--state", type=Path)
    export_cmd = commands.add_parser("export", help="Write a new Markdown file")
    export_cmd.add_argument("path", type=Path)
    export_cmd.add_argument("--state", type=Path)
    case_cmd = commands.add_parser("case", help="Save a prompt for later replay")
    case_cmd.add_argument("conversation")
    case_cmd.add_argument(
        "--goal", default="Surface an uncertainty that could change my decision"
    )
    tune_cmd = commands.add_parser(
        "tune", help="Run interactive GEPA on the five sparring steps"
    )
    for command in (case_cmd, tune_cmd):
        command.add_argument("--file", type=Path, default=Path("cases.jsonl"))
    tune_cmd.add_argument(
        "--model", required=True, help="Provider/model with credentials in environment"
    )
    tune_cmd.add_argument(
        "--budget", type=int, default=8, help="Metric call budget, not API calls"
    )
    tune_cmd.add_argument("--out", type=Path, default=Path("candidate"))
    tune_cmd.add_argument("--state", type=Path)
    args = parser.parse_args()
    if args.cmd == "case":
        if not args.conversation.strip():
            parser.error("Provide a nonempty conversation")
        with args.file.open("a") as f:
            f.write(
                json.dumps(dict(conversation=args.conversation, goal=args.goal)) + "\n"
            )
    elif args.cmd in ("install", "export"):
        program = build()
        if args.state:
            program.load(str(args.state))
        if args.cmd == "install":
            if args.dir.exists():
                parser.error(
                    f"{args .dir } exists. Use export to preview changes separately."
                )
            args.dir.mkdir(parents=True, exist_ok=False)
            export(program, args.dir / "references" / "modules.md")
            template = Path(__file__).with_name("skill_template.md")
            shutil.copyfile(template, args.dir / "SKILL.md")
            print(f"Installed in {args .dir }")
        else:
            export(program, args.path)
    else:
        tune(args)


if __name__ == "__main__":
    main()
