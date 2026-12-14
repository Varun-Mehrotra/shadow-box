"""Run alongside shadow_box.py with uv run --with dspy==3.5.0 python test_shadow_box.py"""
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import dspy
from dspy.utils import DummyLM
from shadow_box import build, export, STEPS, tune

def answers(names):
    return [{STEPS[n][1]: n + "?"} for n in names.split()]

spar = answers("interpret assumptions blindspots strategy challenge")
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    p = build()
    with dspy.context(lm=DummyLM(spar + answers("interpret assumptions experiment actions review"))):
        assert p(conversation="example").question == "challenge?"
        assert p(conversation="example", mode="plan").next_step == "actions?"
        assert p.review_result("outcome","decision","test").update == "review?"
    export(p, root/"original.md")
    assert (root/"original.md").read_text().count("## ") == 8
    cases = root/"cases"
    cases.write_text('{"conversation":"A","goal":"a"}\n{"conversation":"B","goal":"b"}\n')
    args = SimpleNamespace(out=root/"trial", model="dummy", file=cases, budget=3, state=None)
    with patch.object(dspy,"LM",return_value=DummyLM(spar*12)), patch("builtins.input",side_effect=["2","ok"]*10):
        tune(args)
    p.load(str(args.out/"state.json"))
    export(p, root/"roundtrip.md")
    assert (args.out/"modules.md").read_bytes() == (root/"roundtrip.md").read_bytes()
    assert (args.out/"ratings.jsonl").read_text().count('"score": 2') == 2
print("Passed all offline checks")
