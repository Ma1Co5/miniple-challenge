import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fixed_prompts as fp  # noqa: E402


class CheckTests(unittest.TestCase):
    def test_case_comma_and_quotes(self):
        self.assertTrue(fp.run_check({"check": "lowercase"}, "all small, 123."))
        self.assertFalse(fp.run_check({"check": "lowercase"}, "all small. Then One"))
        self.assertFalse(fp.run_check({"check": "lowercase"}, "123"))  # no letters: not a valid answer
        self.assertTrue(fp.run_check({"check": "uppercase"}, "ALL CAPS!"))
        self.assertFalse(fp.run_check({"check": "uppercase"}, "ALL CAPs"))
        self.assertTrue(fp.run_check({"check": "no_comma"}, "no commas here"))
        self.assertFalse(fp.run_check({"check": "no_comma"}, "one, two"))
        self.assertTrue(fp.run_check({"check": "quoted"}, '  "quoted answer"\n'))
        self.assertFalse(fp.run_check({"check": "quoted"}, '"half quoted'))

    def test_start_end_json_and_parts(self):
        self.assertTrue(fp.run_check({"check": "starts_with", "text": "What is  it?"}, "What is it?\nIt is a test."))
        self.assertFalse(fp.run_check({"check": "starts_with", "text": "What is it?"}, "Sure. What is it?"))
        self.assertTrue(fp.run_check({"check": "ends_with", "text": "Hope this helps!"}, "Tea. Hope this helps!\n"))
        self.assertFalse(fp.run_check({"check": "ends_with", "text": "Hope this helps!"}, "Hope this helps! Bye"))
        self.assertTrue(fp.run_check({"check": "json"}, '```json\n{"a": [1, 2]}\n```'))
        self.assertFalse(fp.run_check({"check": "json"}, 'Here it is: {"a": 1}'))
        self.assertTrue(fp.run_check({"check": "two_parts", "separator": "%%%%"}, "First.\n%%%%\nSecond."))
        self.assertFalse(fp.run_check({"check": "two_parts", "separator": "%%%%"}, "Same\n%%%%\nSame"))

    def test_structure_checks(self):
        self.assertTrue(fp.run_check({"check": "paragraphs", "n": 2}, "One.\n\nTwo.\n"))
        self.assertFalse(fp.run_check({"check": "paragraphs", "n": 3}, "One.\n\nTwo."))
        self.assertTrue(fp.run_check({"check": "bullets", "n": 2}, "* a\n- b"))
        self.assertFalse(fp.run_check({"check": "bullets", "n": 2}, "Intro:\n* a\n* b"))
        self.assertTrue(fp.run_check({"check": "title"}, "<<Lost Cat>>\nOnce upon a time"))
        self.assertTrue(fp.run_check({"check": "postscript"}, "Thanks!\nP.S. See you"))
        self.assertTrue(fp.run_check({"check": "max_words", "n": 3}, "one two three"))
        self.assertFalse(fp.run_check({"check": "max_words", "n": 3}, "one two three four"))
        self.assertTrue(fp.run_check({"check": "contains", "words": ["tide", "Coral"]}, "The tide and the coral."))
        with self.assertRaises(ValueError):
            fp.run_check({"check": "unknown"}, "x")

    def test_language_is_undecided_or_correct(self):
        result = fp.run_check({"check": "language", "code": "it"},
                              "Viaggiare in treno è comodo perché si può leggere e riposare durante il viaggio.")
        self.assertIn(result, (True, None))  # None only without the optional langdetect package

    def test_frozen_prompt_file_is_valid(self):
        items = fp.load_prompts(ROOT / "eval" / "fixed_prompts.jsonl")
        self.assertEqual(len(items), 38)
        self.assertEqual({i["group"] for i in items}, set(fp.GROUPS))


class JsonlTests(unittest.TestCase):
    def test_answers_with_unicode_line_separators_are_read_whole(self):
        with tempfile.TemporaryDirectory() as directory:
            row = {"id": "p1", "group": "open", "type": "open", "checks": [],
                   "response": "first\u2028second\x85third", "stop_reason": "assistant_end"}
            path = Path(directory) / "fixed_prompts.jsonl"
            path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(fp.load_answers(Path(directory))["p1"]["response"], row["response"])


class GradingTests(unittest.TestCase):
    def make_run(self, root: Path, name: str, answers: dict) -> Path:
        run = root / name
        run.mkdir()
        with open(run / "fixed_prompts.jsonl", "w") as stream:
            for pid, text in answers.items():
                stream.write(json.dumps({"id": pid, "group": "treated", "type": "lowercase", "prompt": f"prompt {pid}",
                                         "checks": [{"check": "lowercase"}], "response": text,
                                         "stop_reason": "assistant_end"}) + "\n")
        return run

    def test_check_sheet_and_score_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good = self.make_run(root, "good", {"P1": "all small", "P2": "fine"})
            bad = self.make_run(root, "bad", {"P1": "Capital", "P2": "fine"})
            self.assertEqual(fp.check_run(good)["strict_pass"], 1.0)
            self.assertEqual(fp.check_run(bad)["strict_pass"], 0.5)

            sheet, key = root / "grading.csv", root / "key.json"
            self.assertEqual(fp.write_sheet([good, bad], sheet, key), 4)
            with self.assertRaises(FileExistsError):
                fp.write_sheet([good, bad], sheet, key)
            items = json.loads(key.read_text())["items"]
            with open(sheet, encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertNotIn("good", json.dumps(rows))  # the sheet itself never names the model
            for row in rows:  # grader: "good" answers get 2s, "bad" answers 1s
                value = "2" if items[row["item"]] == "good" else "1"
                row.update({c: value for c in fp.CRITERIA})
            with open(sheet, "w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
                writer.writeheader()
                writer.writerows(rows)
            result = fp.score(sheet, key, [("good", "bad")])
            self.assertEqual(result["runs"]["good"]["mean_total_0_6"], 6)
            self.assertEqual(result["runs"]["bad"]["mean_total_0_6"], 3)
            self.assertEqual(result["comparisons"]["good_vs_bad"]["difference"], 3)

            rows[0]["forma"] = "3"
            with open(sheet, "w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(ValueError):
                fp.score(sheet, key)


if __name__ == "__main__":
    unittest.main()
