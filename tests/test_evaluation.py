"""Check the request/response association that determines reported win rates."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.output = root / "judge"
        completions = root / "completions.jsonl"
        rows = [
            dict(
                custom_id=f"hh-{i}",
                prompt=[dict(role="user", content="Question")],
                model_completion="Model",
                reference_completion="Reference",
            )
            for i in range(3)
        ]
        completions.write_text("".join(json.dumps(row) + "\n" for row in rows))
        evaluate.prepare(
            argparse.Namespace(completions=completions, output_dir=self.output, seed=42)
        )
        self.positions = {
            row["custom_id"]: row["model_position"]
            for row in evaluate.read_jsonl(self.output / "manifest.jsonl")
        }

    def response(self, i, win=True):
        position = self.positions[f"hh-{i}"]
        preference = position if win else 3 - position
        return dict(
            custom_id=f"hh-{i}",
            response=dict(
                status_code=200,
                body=dict(
                    model="gpt-5.2",
                    choices=[
                        dict(message=dict(content=f"Preferred Response=<{preference}>"))
                    ],
                ),
            ),
        )

    def summarize(self, responses, errors=()):
        for name, rows in [("responses.jsonl", responses), ("errors.jsonl", errors)]:
            (self.output / name).write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
        with contextlib.redirect_stdout(io.StringIO()):
            return evaluate.summarize(self.output)

    def test_out_of_order_results_use_request_ids(self):
        summary = self.summarize(
            [self.response(2), self.response(0), self.response(1, win=False)]
        )
        self.assertEqual((summary["wins"], summary["losses"]), (2, 1))
        self.assertAlmostEqual(summary["win_rate"], 2 / 3)
        self.assertTrue(summary["complete"])

    def test_missing_errors_and_invalid_labels_are_visible(self):
        invalid = self.response(1)
        invalid["response"]["body"]["choices"][0]["message"]["content"] = "No decision"
        summary = self.summarize([self.response(0), invalid])
        self.assertEqual((summary["invalid"], summary["missing"]), (1, 1))
        self.assertFalse(summary["complete"])
        summary = self.summarize(
            [self.response(0), invalid],
            [dict(custom_id="hh-2", error=dict(code="batch_expired"))],
        )
        self.assertEqual((summary["failed"], summary["missing"]), (1, 0))

    def test_duplicate_and_unknown_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            self.summarize([self.response(0), self.response(0)])
        unknown = self.response(0)
        unknown["custom_id"] = "unknown"
        with self.assertRaises(ValueError):
            self.summarize([unknown])

    def test_request_settings_and_label_parser(self):
        request = evaluate.read_jsonl(self.output / "requests.jsonl")[0]
        self.assertEqual(request["body"]["model"], "gpt-5.2")
        self.assertEqual(request["body"]["reasoning_effort"], "none")
        self.assertEqual(request["body"]["verbosity"], "low")
        self.assertEqual(evaluate.parse_preference("Preferred Response=<2>"), 2)
        self.assertEqual(evaluate.parse_preference("1"), 1)
        self.assertIsNone(evaluate.parse_preference("Preferred Response=12"))
        self.assertIsNone(
            evaluate.parse_preference("Preferred Response=1\nPreferred Response=2")
        )


if __name__ == "__main__":
    unittest.main()
