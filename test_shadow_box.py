"""Run alongside shadow_box.py with uv run --with dspy==3.5.0 python test_shadow_box.py"""

import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import dspy
from dspy.utils import DummyLM
from shadow_box import build, export, tune

shared = [{"decision": "Launch this week?"}, {"bets": "Users need early access"}]
spar = shared + [
    {"gap": "No waitlist data"},
    {"approach": "Map assumptions"},
    {"question": "How many users asked for access?"},
]
plan = shared + [{"test": "Invite five people"}, {"next_step": "Draft invitation"}]
review = [{"update": "Two accepted"}]

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    p = build()
    with dspy.context(lm=DummyLM(spar + plan + review)):
        assert p(conversation="example").question == "How many users asked for access?"
        assert p(conversation="example", mode="plan").next_step == "Draft invitation"
        assert p.review_result("outcome", "decision", "test").update == "Two accepted"
    export(p, root / "original.md")
    assert (root / "original.md").read_text().count("## ") == 8
    cases = root / "cases"
    cases.write_text(
        '{"conversation":"A","goal":"a"}\n{"conversation":"B","goal":"b"}\n'
    )
    args = SimpleNamespace(
        out=root / "trial", model="dummy", file=cases, budget=3, state=None
    )
    with patch.object(dspy, "LM", return_value=DummyLM(spar * 12)), patch(
        "builtins.input", side_effect=["2", "ok"] * 10
    ):
        tune(args)
    p.load(str(args.out / "state.json"))
    export(p, root / "roundtrip.md")
    assert (args.out / "modules.md").read_bytes() == (
        root / "roundtrip.md"
    ).read_bytes()
    assert (args.out / "ratings.jsonl").read_text().count('"score": 2') == 2
print("Passed all offline checks")
