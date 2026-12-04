"""CPU checks for sft_synth.py with a character-level fake tokenizer (no torch, no network)."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sft_data  # noqa: E402
import sft_synth  # noqa: E402
from fixed_prompts import run_check  # noqa: E402

CHAT = {"bos": 32759, "user_start": 32760, "user_end": 32761, "assistant_start": 32762, "assistant_end": 32763}


def encode(texts):
    return [[ord(c) for c in text] for text in texts]


def decode(ids):
    return "".join(chr(i) for i in ids)


QUESTIONS = ["What is rain?", "Why do cats purr?", "How do plants grow?", "What is a star?"]
ANSWER = ("Rain forms when water vapour cools, condenses into droplets, and falls. "
          "About 1,000 drops can fill a small cup, and it helps plants grow.")


def write_source(directory: Path, count: int = 60) -> Path:
    directory.mkdir(parents=True)
    chat = sft_data.ChatTokens(**CHAT)
    split_examples = {}
    for split, n in (("train", count), ("dev", 3), ("test", 3)):
        examples = []
        for i in range(n):
            question = QUESTIONS[i % len(QUESTIONS)] + f" ({i})"
            if i % 10 == 5:  # merged system prompt: never used as a base
                question = "You are a helpful assistant.\n\n" + question
            turns = [{"role": "user", "content": question},
                     {"role": "assistant", "content": ANSWER}]
            if split == "train" and i % 10 == 9:  # some multi-turn conversations: never used as a base
                turns += [{"role": "user", "content": "And then?"}, {"role": "assistant", "content": "Done."}]
            ids, mask = sft_data.serialize(turns, encode, chat)
            source = "smol-magpie-ultra-short" if i % 3 else "self-oss-instruct"
            examples.append(sft_data.Example(np.asarray(ids, dtype=np.uint16), np.asarray(mask, dtype=np.uint8),
                                             source, turns, sft_data.prompt_key(turns[0]["content"])))
        split_examples[split] = examples
        sft_data.save_split(directory, split, examples, keep_text=split != "train")
    stats = {s: sft_data.save_split(directory, s, e, keep_text=s != "train") for s, e in split_examples.items()}
    meta = {"format_version": 1, "tokenizer_sha256": "fixture", "chat_tokens": CHAT,
            "options": {"max_tokens": 2048}, "splits": stats}
    (directory / "metadata.json").write_text(json.dumps(meta))
    return directory


class TransformTests(unittest.TestCase):
    def test_every_kind_and_pair_passes_its_own_checks(self):
        rng = random.Random(0)
        for kinds in [(k,) for k in sft_synth.KINDS] + list(sft_synth.PAIRS):
            example = sft_synth.make_example("What is rain?", ANSWER, kinds, rng)
            self.assertIsNotNone(example, kinds)
            self.assertEqual(len(example["checks"]), len(kinds))  # one strict check per constraint
            self.assertTrue(all(run_check(c, example["assistant"]) for c in example["checks"]))
            self.assertIn("What is rain?", example["user"])

    def test_specific_rules(self):
        rng = random.Random(1)
        self.assertEqual(sft_synth.remove_commas("a, b,c 1,000 x,\ny"), "a b c 1000 x\ny")
        rep = sft_synth.make_example("What is rain?", ANSWER, ("repeat_request",), rng)
        self.assertTrue(rep["assistant"].startswith("What is rain?\n\n"))
        self.assertTrue(rep["user"].startswith("What is rain?\n\n"))  # instruction after the question
        js = sft_synth.make_example("What is rain?", ANSWER, ("json",), rng)
        self.assertEqual(list(json.loads(js["assistant"]).values()), [ANSWER])
        end = sft_synth.make_example("What is rain?", ANSWER, ("lowercase", "end_phrase"), rng)
        phrase = [c["text"] for c in end["checks"] if c["check"] == "ends_with"][0]
        self.assertEqual(phrase, phrase.lower())
        self.assertIn(phrase, end["user"])  # the instruction shows the phrase exactly as required
        with self.assertRaises(ValueError):
            sft_synth.make_example("q", ANSWER, ("json", "quoted"), rng)
        self.assertTrue(sft_synth.SYSTEM_LIKE.match("You are an AI assistant. Answer this."))
        self.assertIsNone(sft_synth.SYSTEM_LIKE.match("What are you doing today?"))

    def test_plan_has_equal_shares(self):
        plan = sft_synth.plan_kinds(120, random.Random(0))
        singles = [p for p in plan if len(p) == 1]
        self.assertEqual(len(singles), 90)
        self.assertEqual({p: singles.count(p) for p in set(singles)}, {(k,): 15 for k in sft_synth.KINDS})
        self.assertEqual(len(plan) - len(singles), 30)

    def test_templates_are_checked_against_excluded_prompts(self):
        clean = sft_data.ContaminationFilter(["Tell me a joke about a dog that likes to run fast"], 6)
        sft_synth.check_templates(clean)
        leaked = sft_data.ContaminationFilter(["Return your answer as a JSON object please"], 6)
        with self.assertRaises(ValueError):
            sft_synth.check_templates(leaked)


class BuildTests(unittest.TestCase):
    def test_build_and_write_keep_the_original_data(self):
        with tempfile.TemporaryDirectory() as directory:
            src = write_source(Path(directory) / "src")
            tokens, _, offsets = sft_data.load_split(src, "train")
            sources = json.loads((src / "train_sources.json").read_text())
            examples, skipped = sft_synth.build_synthetic(
                tokens, offsets, sources, 12, chat=CHAT, encode=encode, decode=decode, seed=3,
                contamination=sft_data.ContaminationFilter(["How do plants grow? (5) please tell me now"], 6),
                answer_tokens=(10, 400))
            self.assertEqual(len(examples), 12)
            bases = [e["base_index"] for e in examples]
            self.assertEqual(len(bases), len(set(bases)))  # each base conversation used once
            self.assertTrue(all(sources[i] == "smol-magpie-ultra-short" for i in bases))
            self.assertTrue(all(i % 10 not in (5, 9) for i in bases))  # never multi-turn or system-like
            self.assertGreater(skipped["system_prompt"], 0)
            self.assertGreater(skipped["not_single_turn"] + skipped["overlaps_excluded_prompt"], 0)
            for e in examples:  # mask: answer tokens and <|assistant_end|> only
                ids, mask = e["ids"], e["mask"]
                start = ids.index(CHAT["assistant_start"])
                self.assertEqual(mask, [0] * (start + 1) + [1] * (len(ids) - start - 1))
                self.assertEqual(decode(ids[start + 1:-1]), e["assistant"])

            out = Path(directory) / "out"
            sft_synth.write_output(src, out, examples, {"seed": 3})
            new_tokens, new_mask, new_offsets = sft_data.load_split(out, "train")
            n0 = len(offsets) - 1
            self.assertEqual(len(new_offsets) - 1, n0 + 12)
            np.testing.assert_array_equal(new_tokens[:offsets[-1]], tokens)  # originals untouched, same order
            self.assertEqual(json.loads((out / "train_sources.json").read_text())[n0:], [sft_synth.SOURCE] * 12)
            self.assertEqual(decode(list(new_tokens[new_offsets[n0]:new_offsets[n0 + 1]])), decode(examples[0]["ids"]))
            for name in ("dev_tokens.npy", "test_mask.npy", "test_conversations.jsonl"):
                self.assertEqual((src / name).read_bytes(), (out / name).read_bytes())
            meta = json.loads((out / "metadata.json").read_text())
            self.assertEqual(meta["splits"]["train"]["by_source"][sft_synth.SOURCE], 12)
            self.assertEqual(meta["synthetic"]["conversations"], 12)
            self.assertEqual(len((out / "synthetic_examples.jsonl").read_text().splitlines()), 12)
            with self.assertRaises(SystemExit):  # never overwrite
                sft_synth.write_output(src, out, examples, {})

    def test_not_enough_base_conversations(self):
        with tempfile.TemporaryDirectory() as directory:
            src = write_source(Path(directory) / "src", count=6)
            tokens, _, offsets = sft_data.load_split(src, "train")
            sources = json.loads((src / "train_sources.json").read_text())
            with self.assertRaises(ValueError):
                sft_synth.build_synthetic(tokens, offsets, sources, 50, chat=CHAT, encode=encode, decode=decode,
                                          seed=0, contamination=None, answer_tokens=(10, 400))


if __name__ == "__main__":
    unittest.main()
