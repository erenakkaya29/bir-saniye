import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import benchmark as b


class RoutingTest(unittest.TestCase):
    def test_blind_split_and_sample(self):
        population = [dict(id=str(i), group=i//2, file=str(i), samples=16000,
                           reference=f"Cümle {i//2}") for i in range(220)]
        rows = b.select(population)
        self.assertEqual(len(set(r["group"] for r in rows)), 80)
        self.assertEqual(sum(r["split"] == "dev" for r in rows), 40)
        self.assertEqual(rows, b.select(list(reversed(population))))

    def test_number_representation(self):
        self.assertEqual(b.numbers("on yedi"), b.numbers("17"))
        self.assertNotEqual(b.numbers("on sekiz"), b.numbers("17"))
        self.assertEqual(b.numbers("kırk bin"), b.numbers("40.000"))
        self.assertEqual(b.name_hits("Ayşe geldi", ["Ayşe","Ayşe"]), 1)

    def test_equal_budget_and_cost(self):
        rows = [dict(id=str(i), reference="on yedi", split="dev", group=i, file=str(i)) for i in range(10)]
        small = {r["id"]: dict(text="on sekiz", confidence=-int(r["id"]), seconds=1) for r in rows}
        medium = {r["id"]: dict(text="on yedi", confidence=-.1, seconds=3) for r in rows}
        threshold = b.threshold_for(rows, small)
        results = b.report(rows, small, medium, threshold)
        self.assertEqual([x["seconds"] for x in results], [10, 30, 16, 16])
        self.assertEqual([x["mediumCalls"] for x in results], [0, 10, 2, 2])
        self.assertEqual([x["wer"] for x in results], [.5, 0, .4, .4])
        with tempfile.TemporaryDirectory() as run:
            b.freeze(run, threshold, rows, small, "budget")
            with self.assertRaises(RuntimeError):
                b.freeze(run, threshold+1, rows, small, "changed")
        medium["9"]["text"] = "18"
        examples = b.demo_examples(rows, small, medium, threshold, {"9": {"numbers": ["17"], "names": []}})
        self.assertTrue(any(x["sameWrongNumber"] for x in examples))

    def test_notebook_definitions(self):
        notebook = json.loads((ROOT / "research/Bir_Saniye.ipynb").read_text(encoding="utf-8"))
        defined = set()
        for cell in notebook["cells"]:
            code = "".join(cell["source"])
            if cell["cell_type"] == "code" and not code.startswith("%"):
                parsed = ast.parse(code)
                defined.update(node.name for node in parsed.body if isinstance(node, ast.FunctionDef))
        self.assertTrue({"measure", "annotate", "review_names", "report", "export"}.issubset(defined))


if __name__ == "__main__":
    unittest.main()
