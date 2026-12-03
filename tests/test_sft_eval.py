"""CPU checks for sft_eval.py (no GPU, no network, no lm-eval needed).

Run with:  python -m unittest tests.test_sft_eval -v
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import sft_eval
from test_sft_train import CHAT, tiny_config, write_base, write_dataset

HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None


class PureFunctionTests(unittest.TestCase):
    def test_prompt_template_matches_training_format(self):
        self.assertEqual(sft_eval.chat_prompt_ids([7, 8], CHAT),
                         [CHAT["bos"], CHAT["user_start"], 7, 8, CHAT["user_end"], CHAT["assistant_start"]])

    def test_reply_is_cut_at_the_first_stop_token(self):
        stops = {name: CHAT[name] for name in sft_eval.STOP_NAMES}
        self.assertEqual(sft_eval.split_reply([5, 6, CHAT["assistant_end"], 9], stops), ([5, 6], "assistant_end"))
        self.assertEqual(sft_eval.split_reply([5, CHAT["user_start"], 6], stops), ([5], "user_start"))
        self.assertEqual(sft_eval.split_reply([5, 6], stops), ([5, 6], "max_tokens"))

    def test_ifeval_aggregation_keeps_prompt_and_instruction_levels_apart(self):
        rows = [
            {"prompt_level_strict_acc": True, "prompt_level_loose_acc": True,
             "inst_level_strict_acc": [True], "inst_level_loose_acc": [True]},
            {"prompt_level_strict_acc": False, "prompt_level_loose_acc": True,
             "inst_level_strict_acc": [True, False, False], "inst_level_loose_acc": [True, True, False]},
        ]
        result = sft_eval.aggregate_ifeval(rows)
        self.assertEqual(result["prompts"], 2)
        self.assertEqual(result["instructions"], 4)
        self.assertAlmostEqual(result["prompt_level_strict_acc"], 0.5)
        self.assertAlmostEqual(result["prompt_level_loose_acc"], 1.0)
        self.assertAlmostEqual(result["inst_level_strict_acc"], 0.5)
        self.assertAlmostEqual(result["inst_level_loose_acc"], 0.75)

    def test_paired_bootstrap(self):
        same = sft_eval.paired_bootstrap([1, 0, 1, 0] * 25, [1, 0, 1, 0] * 25, samples=500)
        self.assertEqual(same["difference"], 0)
        self.assertEqual(same["ci95"], [0, 0])
        better = sft_eval.paired_bootstrap([1] * 60 + [0] * 40, [0] * 60 + [0] * 40, samples=500)
        self.assertAlmostEqual(better["difference"], 0.6)
        self.assertGreater(better["ci95"][0], 0)
        self.assertEqual((better["a_only"], better["b_only"]), (60, 0))
        self.assertEqual(sft_eval.paired_bootstrap([1, 0], [0, 1], samples=200, seed=3),
                         sft_eval.paired_bootstrap([1, 0], [0, 1], samples=200, seed=3))

    def test_compare_requires_the_same_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, values in (("a", [1, 1, 0]), ("b", [0, 1, 0])):
                (root / name).mkdir()
                sft_eval.write_jsonl(root / name / "ifeval_responses.jsonl", [
                    {"key": k, "prompt_level_strict_acc": v, "prompt_level_loose_acc": v}
                    for k, v in enumerate(values)])
            result = sft_eval.compare_runs(root / "a", root / "b")
            self.assertAlmostEqual(result["prompt_level_strict_acc"]["difference"], 1 / 3)
            (root / "c").mkdir()
            sft_eval.write_jsonl(root / "c" / "ifeval_responses.jsonl",
                                 [{"key": 0, "prompt_level_strict_acc": 1, "prompt_level_loose_acc": 1}])
            with self.assertRaises(ValueError):
                sft_eval.compare_runs(root / "a", root / "c")


@unittest.skipUnless(HAS_TOKENIZERS, "needs the tokenizers package")
class EndToEndTests(unittest.TestCase):
    def test_full_evaluation_on_a_tiny_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = write_dataset(root / "data", [(4, 4)] * 4, [(4, 4)] * 6)
            sft_eval.write_jsonl(data_dir / "test_conversations.jsonl", [
                {"source": "fixture", "messages": [{"role": "user", "content": f"Say hello {i}."},
                                                   {"role": "assistant", "content": "Hello."}]}
                for i in range(3)])
            write_base(root / "base.pt", tiny_config())
            ifeval = root / "ifeval.jsonl"
            sft_eval.write_jsonl(ifeval, [
                {"key": i, "prompt": f"Write {i} words.", "instruction_id_list": ["length_constraints:number_words"],
                 "kwargs": [{"num_words": i, "relation": "at least"}]} for i in (1, 2)])
            prompts = root / "prompts.jsonl"
            sft_eval.write_jsonl(prompts, [{"id": "p1", "prompt": "Name a color."}])

            def fake_score(doc, response):  # lm-eval is not needed for this test
                return {"prompt_level_strict_acc": True, "prompt_level_loose_acc": True,
                        "inst_level_strict_acc": [True], "inst_level_loose_acc": [True]}

            with patch.object(sft_eval, "score_ifeval_doc", fake_score), \
                    contextlib.redirect_stdout(io.StringIO()):
                report = sft_eval.main(["--checkpoint", str(root / "base.pt"), "--out-dir", str(root / "eval"),
                                        "--data-dir", str(data_dir), "--device", "cpu", "--max-new-tokens", "4",
                                        "--ifeval-file", str(ifeval), "--test-generations", "2",
                                        "--prompts-file", str(prompts)])
            self.assertEqual(report["decoding"]["backend"], "simple")
            self.assertEqual(report["ifeval"]["prompts"], 2)
            self.assertEqual(report["ifeval"]["prompt_level_strict_acc"], 1.0)
            self.assertEqual(report["test_loss"]["conversations"], 6)
            self.assertGreater(report["test_loss"]["loss"], 0)
            only_source = report["test_loss"]["by_source"]["fixture"]  # one source: same as the overall loss
            self.assertEqual(only_source["conversations"], 6)
            self.assertAlmostEqual(only_source["loss"], report["test_loss"]["loss"], places=4)
            self.assertEqual(report["test_generations"]["n"], 2)
            rows = [json.loads(l) for l in (root / "eval" / "ifeval_responses.jsonl").read_text().splitlines()]
            self.assertEqual([r["key"] for r in rows], [1, 2])
            self.assertTrue(all(r["reply_tokens"] <= 4 for r in rows))
            self.assertNotIn("kwargs", rows[0])
            fixed = [json.loads(l) for l in (root / "eval" / "fixed_prompts.jsonl").read_text().splitlines()]
            self.assertEqual(fixed[0]["id"], "p1")
            self.assertTrue((root / "eval" / "report.json").exists())
            with self.assertRaises(SystemExit):  # never overwrite an evaluation
                with contextlib.redirect_stdout(io.StringIO()):
                    sft_eval.main(["--checkpoint", str(root / "base.pt"), "--out-dir", str(root / "eval"),
                                   "--data-dir", str(data_dir), "--device", "cpu"])


if __name__ == "__main__":
    unittest.main()
