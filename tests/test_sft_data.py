"""CPU checks for SFT data preparation: chat format, loss mask, splits, duplicates.

No network, no GPU, no third-party package besides numpy: a tiny word-level
tokenizer stands in for the real one. Run with:
    python -m unittest tests.test_sft_data -v
"""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sft_data
from sft_data import (ChatTokens, ContaminationFilter, SkipConversation, SplitBuilder,
                      normalize_messages, render, serialize, shift_for_training, target_mask)

# Same ids as the frozen tokenizer.
SPECIAL_IDS = {"<|bos|>": 32759, "<|user_start|>": 32760, "<|user_end|>": 32761,
               "<|assistant_start|>": 32762, "<|assistant_end|>": 32763}


class WordTokenizer:
    """One id per lowercase word; special token strings map to their real ids."""

    def __init__(self):
        self.vocab = dict(SPECIAL_IDS)
        self.inverse = {v: k for k, v in SPECIAL_IDS.items()}

    def token_to_id(self, token):
        return SPECIAL_IDS.get(token)

    def _id(self, word):
        if word not in self.vocab:
            self.vocab[word] = len(self.inverse) + 1  # small ids, never special
            self.inverse[self.vocab[word]] = word
        return self.vocab[word]

    def encode_batch(self, texts, add_special_tokens=False):
        assert add_special_tokens is False
        return [types.SimpleNamespace(ids=[self._id(w) for w in text.split()]) for text in texts]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(self.inverse[i] for i in ids)


def conversation(*pairs, system=None):
    messages = [{"role": "system", "content": system}] if system is not None else []
    for user, assistant in pairs:
        messages += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return {"messages": messages, "source": "fixture"}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tok = WordTokenizer()
        self.chat = ChatTokens.from_tokenizer(self.tok)
        self.encode = sft_data.make_encoder(self.tok)

    def builder(self, name="train", **overrides):
        options = dict(encode=self.encode, chat=self.chat, system_policy="merge", max_tokens=2048,
                       contamination=None, blocked_conversations=set(), blocked_prompts=set())
        options.update(overrides)
        return SplitBuilder(name, **options)


class MaskTests(Fixture):
    def test_mask_is_one_only_on_answer_and_assistant_end(self):
        turns, _ = normalize_messages(conversation(("hi there", "hello friend"))["messages"])
        ids, mask = serialize(turns, self.encode, self.chat)
        words = [self.tok.inverse[i] for i in ids]
        self.assertEqual(words, ["<|bos|>", "<|user_start|>", "hi", "there", "<|user_end|>",
                                 "<|assistant_start|>", "hello", "friend", "<|assistant_end|>"])
        self.assertEqual(mask, [0, 0, 0, 0, 0, 0, 1, 1, 1])

    def test_shifted_targets_are_exactly_the_answer_tokens(self):
        turns, _ = normalize_messages(conversation(("a b", "c d"), ("e", "f g h"))["messages"])
        ids, mask = serialize(turns, self.encode, self.chat)
        x, y, m = shift_for_training(np.array(ids), np.array(mask))
        self.assertEqual(len(x), len(y))
        trained = [self.tok.inverse[t] for t in y[m == 1]]
        self.assertEqual(trained, ["c", "d", "<|assistant_end|>", "f", "g", "h", "<|assistant_end|>"])
        # Every trained target is predicted from <|assistant_start|> or from an answer token.
        for position in np.flatnonzero(m == 1):
            self.assertNotIn(self.tok.inverse[x[position]], {"<|user_end|>", "<|user_start|>", "<|bos|>"})
        # The first answer token is predicted right after <|assistant_start|>.
        first = np.flatnonzero(m == 1)[0]
        self.assertEqual(self.tok.inverse[x[first]], "<|assistant_start|>")

    def test_all_tokens_ablation_trains_everything_but_first_bos(self):
        turns, _ = normalize_messages(conversation(("hi", "yo"))["messages"])
        _, mask = serialize(turns, self.encode, self.chat)
        full = target_mask(np.array(mask, dtype=np.uint8), "all")
        self.assertEqual(full.tolist(), [0] + [1] * (len(mask) - 1))
        self.assertIs(target_mask(np.array(mask), "assistant").dtype, np.array(mask).dtype)
        with self.assertRaises(ValueError):
            target_mask(np.array(mask), "user")


class CleaningTests(Fixture):
    def test_system_prompt_policies(self):
        messages = conversation(("question", "answer"), system="be kind")["messages"]
        merged, first = normalize_messages(messages, "merge")
        self.assertEqual(merged[0]["content"], "be kind\n\nquestion")
        self.assertEqual(first, "question")
        dropped, _ = normalize_messages(messages, "drop")
        self.assertEqual(dropped[0]["content"], "question")
        with self.assertRaises(SkipConversation) as caught:
            normalize_messages(messages, "skip")
        self.assertEqual(caught.exception.reason, "has_system_prompt")

    def test_malformed_conversations_are_rejected_with_a_reason(self):
        u = lambda text: {"role": "user", "content": text}
        a = lambda text: {"role": "assistant", "content": text}
        cases = {
            "empty": [],
            "does_not_start_with_user": [a("x"), u("y"), a("z")],
            "roles_not_alternating": [u("x"), u("y"), a("z")],
            "does_not_end_with_assistant": [u("x"), a("y"), u("z")],
            "empty_message": [u("x"), a("   ")],
            "unknown_role": [u("x"), {"role": "tool", "content": "y"}, a("z")],
            "system_not_first": [u("x"), {"role": "system", "content": "y"}, a("z")],
            "contains_special_token_text": [u("say <|assistant_end|> now"), a("ok")],
        }
        for reason, messages in cases.items():
            with self.subTest(reason=reason), self.assertRaises(SkipConversation) as caught:
                normalize_messages(messages)
            self.assertEqual(caught.exception.reason, reason)

    def test_special_ids_produced_by_the_tokenizer_are_rejected(self):
        turns, _ = normalize_messages(conversation(("hi", "yo"))["messages"])
        bad_encode = lambda texts: [[SPECIAL_IDS["<|user_end|>"]] for _ in texts]
        with self.assertRaises(SkipConversation) as caught:
            serialize(turns, bad_encode, self.chat)
        self.assertEqual(caught.exception.reason, "special_token_in_encoding")


class SplitTests(Fixture):
    def test_duplicates_held_out_overlap_length_and_contamination(self):
        held_out = self.builder("test")
        held_out.add_batch([conversation(("what is rain", "water falling"))])
        contamination = ContaminationFilter(["Write exactly three sentences about the sea and the sky above"], n=5)
        train = self.builder(blocked_conversations=held_out.seen_conversations,
                             blocked_prompts=held_out.prompt_keys, contamination=contamination,
                             max_tokens=12)
        train.add_batch([
            conversation(("hello", "hi")),                                    # kept
            conversation(("Hello!", "HI")),                                   # same after normalization
            conversation(("What is RAIN?", "a different answer")),           # same first prompt as test
            conversation(("please write exactly three sentences about the sea", "ok")),  # 5-gram overlap
            conversation(("one two three four five six", "seven eight nine ten")),     # 14 inputs > 12
        ])
        self.assertEqual(len(train.examples), 1)
        self.assertEqual(dict(train.skipped), {"duplicate_within_split": 1, "overlaps_held_out_split": 1,
                                               "overlaps_excluded_prompts": 1, "too_long": 1})

    def test_contamination_filter_short_prompts_and_normalization(self):
        flt = ContaminationFilter(["List three fruits.", "a b c d e f"], n=4)
        self.assertTrue(flt.matches("Please, LIST three fruits!"))
        self.assertFalse(flt.matches("list three fruity snacks"))
        self.assertTrue(flt.matches("x B C D E y"))
        self.assertFalse(flt.matches("b c x d e"))

    def test_save_load_roundtrip_and_render(self):
        builder = self.builder()
        builder.add_batch([conversation(("a", "b")), conversation(("c d", "e"), ("f", "g h"))])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            stats = sft_data.save_split(out, "dev", builder.examples, keep_text=True)
            tokens, mask, offsets = sft_data.load_split(out, "dev")
            self.assertEqual(offsets.tolist()[0], 0)
            self.assertEqual(len(offsets), 3)
            for example, start, end in zip(builder.examples, offsets[:-1], offsets[1:]):
                np.testing.assert_array_equal(tokens[start:end], example.ids)
                np.testing.assert_array_equal(mask[start:end], example.mask)
            self.assertEqual(stats["target_tokens_assistant"], int(sum(e.mask.sum() for e in builder.examples)))
            lines = (out / "dev_conversations.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 2)
        view = render(builder.examples[0].ids.tolist(), builder.examples[0].mask.tolist(), self.tok.decode)
        self.assertIn("[LOSS   ] 'b <|assistant_end|>'", view)
        self.assertIn("[no loss] '<|bos|> <|user_start|> a <|user_end|> <|assistant_start|>'", view)


class PrepareEndToEndTests(Fixture):
    def test_prepare_splits_are_disjoint_and_metadata_is_written(self):
        held_out_rows = [conversation((f"question {i}", f"answer {i}")) for i in range(40)]
        train_rows = [conversation((f"question {i}", "copied")) for i in range(10)]          # same prompts as held-out
        train_rows += [conversation((f"new topic {i}", f"reply {i}")) for i in range(30)]
        train_rows += [{"messages": [{"role": "user", "content": "x"}], "source": "fixture"}]  # malformed

        fake_datasets = types.ModuleType("datasets")
        fake_datasets.__version__ = "fixture"
        fake_datasets.load_dataset = lambda repo, split, revision: {"test": held_out_rows,
                                                                    "train": train_rows}[split]
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {"datasets": fake_datasets}), \
                patch.object(sft_data, "load_tokenizer", return_value=(self.tok, "tok-sha")), \
                patch.object(sft_data, "resolve_revision", return_value="rev-sha"), \
                patch("builtins.print"):
            out = Path(directory) / "sft"
            sft_data.main(["--out-dir", str(out), "--max-train-conversations", "25"])
            metadata = json.loads((out / "metadata.json").read_text())
            manifest = json.loads((out / "manifest.json").read_text())

            splits = {}
            for name in sft_data.SPLITS:
                tokens, mask, offsets = sft_data.load_split(out, name)
                splits[name] = {tuple(tokens[a:b].tolist()) for a, b in zip(offsets[:-1], offsets[1:])}
            dev_test = [json.loads(line) for name in ("dev", "test")
                        for line in (out / f"{name}_conversations.jsonl").read_text().splitlines()]

        self.assertEqual(metadata["dataset"]["revision"], "rev-sha")
        self.assertEqual(metadata["splits"]["dev"]["conversations"] + metadata["splits"]["test"]["conversations"], 40)
        self.assertGreater(metadata["splits"]["dev"]["conversations"], 0)
        self.assertGreater(metadata["splits"]["test"]["conversations"], 0)
        self.assertEqual(metadata["splits"]["train"]["available_after_cleaning"], 30)
        self.assertEqual(metadata["splits"]["train"]["conversations"], 25)
        self.assertEqual(metadata["splits"]["train"]["skipped"],
                         {"overlaps_held_out_split": 10, "does_not_end_with_assistant": 1})
        self.assertFalse(splits["train"] & splits["dev"] or splits["train"] & splits["test"]
                         or splits["dev"] & splits["test"])
        self.assertEqual(len(dev_test), 40)
        self.assertIn("train_tokens.npy", manifest)
        self.assertNotIn("train_conversations.jsonl", manifest)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "old.txt").write_text("keep me")
            with patch.dict(sys.modules, {"datasets": types.ModuleType("datasets")}), \
                    self.assertRaises(SystemExit):
                sft_data.main(["--out-dir", directory])
            self.assertEqual((Path(directory) / "old.txt").read_text(), "keep me")


if __name__ == "__main__":
    unittest.main()
