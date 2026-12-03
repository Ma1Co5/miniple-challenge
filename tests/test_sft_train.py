"""CPU checks for sft_train.py with a tiny MiniPLE and synthetic chat data.

Needs torch and numpy (no GPU, no network, no tokenizer package). Run with:
    python -m unittest tests.test_sft_train -v
"""
from dataclasses import asdict
import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import MiniPLE, MiniPLEConfig
import sft_data
import sft_train
from validation_reference import TOKENIZER_SHA256

CHAT = {"bos": 32759, "user_start": 32760, "user_end": 32761,
        "assistant_start": 32762, "assistant_end": 32763}


def tiny_config(**overrides) -> MiniPLEConfig:
    options = dict(vocab_size=32768, max_seq_len=128, n_layers=2, d_model=64, d_ff=128,
                   n_heads=2, n_kv_heads=1, head_dim=32, local_window=32, attention_pattern="GL",
                   ple_dim=8, attn_backend="sdpa", loss_backend="chunked")
    options.update(overrides)
    return MiniPLEConfig(**options)


def conversation(rng: random.Random, user_len: int, answer_len: int):
    user = [rng.randrange(100, 1000) for _ in range(user_len)]
    answer = [rng.randrange(100, 1000) for _ in range(answer_len)]
    ids = [CHAT["bos"], CHAT["user_start"], *user, CHAT["user_end"],
           CHAT["assistant_start"], *answer, CHAT["assistant_end"]]
    mask = [0] * (len(user) + 4) + [1] * (len(answer) + 1)
    return sft_data.Example(np.array(ids, np.uint16), np.array(mask, np.uint8), "fixture", [], "")


def write_dataset(directory: Path, train_sizes, dev_sizes, seed=0) -> Path:
    rng = random.Random(seed)
    directory.mkdir(parents=True, exist_ok=True)
    for split, sizes in (("train", train_sizes), ("dev", dev_sizes), ("test", dev_sizes)):
        examples = [conversation(rng, u, a) for u, a in sizes]
        sft_data.save_split(directory, split, examples, keep_text=False)
    meta = {"format_version": 1, "tokenizer_sha256": TOKENIZER_SHA256, "chat_tokens": CHAT,
            "dataset": {"repo": "fixture"}}
    (directory / "metadata.json").write_text(json.dumps(meta))
    return directory


def write_base(path: Path, cfg: MiniPLEConfig, seed=0) -> MiniPLE:
    torch.manual_seed(seed)
    model = MiniPLE(cfg)
    # Non-zero residual projections so every parameter receives gradient.
    for block in model.blocks:
        torch.nn.init.normal_(block.attn.out_proj.weight, std=0.02)
        torch.nn.init.normal_(block.mlp.fc2.weight, std=0.02)
    torch.save({"model": model.state_dict(), "model_config": asdict(cfg), "step": 9,
                "schedule": {"tokens_per_step": 100}}, path)
    return model


class PackingTests(unittest.TestCase):
    def test_every_conversation_appears_once_and_rows_fit(self):
        rng = random.Random(1)
        lengths = [rng.randint(2, 50) for _ in range(500)]
        rows = sft_train.pack_conversations(lengths, capacity=64, lookahead=8)
        flat = [c for row in rows for c in row]
        self.assertEqual(sorted(flat), list(range(500)))
        self.assertTrue(all(sum(lengths[c] for c in row) <= 64 for row in rows))
        self.assertEqual(rows, sft_train.pack_conversations(lengths, capacity=64, lookahead=8))
        efficiency = sum(lengths) / (len(rows) * 64)
        self.assertGreater(efficiency, 0.8)

    def test_too_long_conversation_is_refused(self):
        with self.assertRaises(ValueError):
            sft_train.pack_conversations([10, 65], capacity=64)

    def test_rows_masks_padding_and_shift(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = write_dataset(Path(directory) / "data", [(3, 2), (4, 3), (2, 2)], [(2, 2)])
            for loss_on in ("assistant", "all"):
                data = sft_train.PackedConversations(data_dir, "train", capacity=40, pad_id=CHAT["bos"],
                                                     loss_on=loss_on)
                rows = data.plan()
                tokens, masks = data.build(rows)
                stored, stored_mask, offsets = sft_data.load_split(data_dir, "train")
                used = sum(int(data.lengths[c]) for row in rows for c in row)
                # padding is masked out
                self.assertEqual(int((masks == 1).sum()), int(sum(
                    sft_data.target_mask(np.asarray(stored_mask[offsets[c]:offsets[c + 1]]), loss_on).sum()
                    for row in rows for c in row)))
                self.assertTrue((tokens[0][used:] == CHAT["bos"]).all() if len(rows) == 1 else True)
                x, y, m = sft_train.to_batch(tokens, masks, torch.device("cpu"))
                self.assertEqual(tuple(x.shape), (len(rows), 39))
                self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
                # a target <|bos|> (start of the next packed conversation) is never trained
                self.assertFalse(bool(m[y == CHAT["bos"]].any()))
                if loss_on == "assistant":
                    trained = set(y[m].tolist())
                    self.assertNotIn(CHAT["user_end"], trained)
                    self.assertNotIn(CHAT["assistant_start"], trained)
                    self.assertIn(CHAT["assistant_end"], trained)


class MixtureTests(unittest.TestCase):
    def test_without_upsample_the_order_is_unchanged(self):
        sources = ["a", "b"] * 10
        self.assertEqual(sft_train.epoch_order(20, sources, {}, 7, 0), list(range(20)))
        expected = list(range(20))
        random.Random(7 + 1).shuffle(expected)
        self.assertEqual(sft_train.epoch_order(20, None, {}, 7, 1), expected)

    def test_upsampled_source_is_repeated_and_spread(self):
        sources = ["a"] * 15 + ["b"] * 5
        order = sft_train.epoch_order(20, sources, {"b": 4}, 7, 0)
        counts = {i: order.count(i) for i in range(20)}
        self.assertEqual(len(order), 15 + 4 * 5)
        self.assertTrue(all(counts[i] == 1 for i in range(15)))
        self.assertTrue(all(counts[i] == 4 for i in range(15, 20)))
        self.assertNotEqual(order[:20], list(range(20)))  # copies are shuffled in
        self.assertEqual(order, sft_train.epoch_order(20, sources, {"b": 4}, 7, 0))  # deterministic
        with self.assertRaises(ValueError):
            sft_train.epoch_order(20, sources, {"missing": 2}, 7, 0)

    def test_parse_upsample(self):
        self.assertEqual(sft_train.parse_upsample(["smol-contraints=4", "x=1"]), {"smol-contraints": 4, "x": 1})
        self.assertEqual(sft_train.parse_upsample(None), {})
        for bad in (["x"], ["x=0"], ["=3"], ["x=1.5"], ["x=2", "x=3"]):
            with self.assertRaises(ValueError):
                sft_train.parse_upsample(bad)

    def test_mixture_stats(self):
        stats = sft_train.mixture_stats([[0, 1], [1, 2]], ["a", "b", "b"], np.array([10, 20, 30]))
        self.assertEqual(stats["b"], {"conversations": 3, "unique_conversations": 2, "tokens": 70, "token_share": 0.875})
        self.assertEqual(stats["a"]["conversations"], 1)


class LossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = MiniPLE(tiny_config())
        for block in self.model.blocks:
            torch.nn.init.normal_(block.attn.out_proj.weight, std=0.02)
            torch.nn.init.normal_(block.mlp.fc2.weight, std=0.02)
        g = torch.Generator().manual_seed(1)
        self.x = torch.randint(0, 1000, (4, 32), generator=g)
        self.y = torch.randint(0, 1000, (4, 32), generator=g)
        self.m = torch.rand(4, 32, generator=g) < 0.4

    def test_masked_sum_matches_manual_cross_entropy_for_each_backend(self):
        logits = self.model(self.x, return_logits=True)["logits"]
        manual = F.cross_entropy(logits[self.m].float(), self.y[self.m], reduction="sum")
        for backend in ("chunked", "auto"):
            with self.subTest(backend=backend):
                self.model.cfg.loss_backend = backend
                total, count = sft_train.masked_loss_sum(self.model, self.model._decoder, self.x, self.y, self.m)
                self.assertEqual(count, int(self.m.sum()))
                torch.testing.assert_close(total, manual, rtol=1e-4, atol=1e-3)

    def test_gradient_accumulation_weights_every_target_token_equally(self):
        def grads(splits):
            self.model.zero_grad(set_to_none=True)
            total = int(self.m.sum())
            for rows in splits:
                loss_sum, _ = sft_train.masked_loss_sum(self.model, self.model._decoder,
                                                        self.x[rows], self.y[rows], self.m[rows])
                (loss_sum / total).backward()
            return [p.grad.clone() for p in self.model.parameters()]

        whole = grads([slice(0, 4)])
        halves = grads([slice(0, 2), slice(2, 4)])
        for a, b in zip(whole, halves):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)

    def test_learning_rate_schedule(self):
        factors = [sft_train.lr_factor(s, 100, 5) for s in range(100)]
        self.assertAlmostEqual(factors[4], 1.0)
        self.assertTrue(all(a < b for a, b in zip(factors[:5], factors[1:5])))
        self.assertTrue(all(a >= b for a, b in zip(factors[5:], factors[6:])))
        self.assertGreater(factors[-1], 0.0)


class EndToEndTests(unittest.TestCase):
    def run_main(self, root: Path, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return sft_train.main(["--data-dir", str(root / "data"), "--base-checkpoint", str(root / "base.pt"),
                                   "--device", "cpu", "--no-compile", "--sample-prompt", "",
                                   "--l2-eval-sequences", "1", "--log-every", "1", *extra])

    def test_training_learns_and_writes_a_course_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_dataset(root / "data", [(6, 8)] * 6, [(6, 8)] * 2)
            write_base(root / "base.pt", tiny_config())
            summary = self.run_main(root, "--out-dir", str(root / "run"), "--optimizer", "adamw",
                                    "--lr-scale", "5", "--micro-batch", "1", "--grad-accum", "1",
                                    "--epochs", "120", "--eval-every", "60")
            events = [json.loads(line) for line in (root / "run" / "metrics.jsonl").read_text().splitlines()]
            train_losses = [e["loss"] for e in events if e["event"] == "train"]
            self.assertLess(train_losses[-1], train_losses[0] - 2.0, "training did not reduce the loss")
            self.assertEqual([e["event"] for e in events][0], "start")
            self.assertEqual(events[-1]["event"], "complete")
            self.assertEqual(sum(e["event"] == "evaluation" for e in events), 3)  # before, 60, 120

            state = torch.load(root / "run" / "final.pt", map_location="cpu", weights_only=False)
            cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
            MiniPLE(cfg).load_state_dict(state["model"], strict=True)
            self.assertEqual(int(state["step"]) + 1, 120)
            self.assertIn("tokens_per_step", state["schedule"])
            self.assertEqual(state["sft"]["loss_on"], "assistant")
            self.assertEqual(summary["updates"], 120)
            self.assertIn("l2_loss", summary["after"]["evaluation"])
            config = json.loads((root / "run" / "run_config.json").read_text())
            self.assertEqual(config["schedule"]["total_steps"], 120)

    def test_muon_both_loss_modes_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_dataset(root / "data", [(5, 4)] * 40, [(5, 4)] * 3)
            write_base(root / "base.pt", tiny_config())
            common = ["--micro-batch", "2", "--grad-accum", "2", "--epochs", "2"]
            a = self.run_main(root, "--out-dir", str(root / "a"), "--loss-on", "assistant", *common)
            b = self.run_main(root, "--out-dir", str(root / "b"), "--loss-on", "all", *common)
            self.assertEqual(a["updates"], b["updates"])  # identical packing and schedule
            self.assertEqual(a["before"]["evaluation"], b["before"]["evaluation"])
            ta = sum(json.loads(l).get("target_tokens", 0) for l in (root / "a" / "metrics.jsonl").read_text().splitlines()
                     if json.loads(l)["event"] == "train")
            tb = sum(json.loads(l).get("target_tokens", 0) for l in (root / "b" / "metrics.jsonl").read_text().splitlines()
                     if json.loads(l)["event"] == "train")
            self.assertGreater(tb, ta)
            with self.assertRaises(SystemExit):
                self.run_main(root, "--out-dir", str(root / "a"), *common)

    def test_upsampling_at_equal_compute(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = write_dataset(root / "data", [(5, 4)] * 40, [(5, 4)] * 3)
            sources = ["web"] * 30 + ["constraints"] * 10
            (data_dir / "train_sources.json").write_text(json.dumps(sources))
            write_base(root / "base.pt", tiny_config())
            common = ["--micro-batch", "1", "--grad-accum", "1", "--max-train-conversations", "40"]
            control = self.run_main(root, "--out-dir", str(root / "control"), *common)
            up = self.run_main(root, "--out-dir", str(root / "up"), "--upsample", "constraints=3",
                               "--total-updates", str(control["updates"]), *common)
            self.assertEqual(up["updates"], control["updates"])
            self.assertEqual(up["upsample"], {"constraints": 3})
            seen = json.loads((root / "up" / "run_config.json").read_text())["mixture"]["seen_by_source"]
            base = json.loads((root / "control" / "run_config.json").read_text())["mixture"]["seen_by_source"]
            self.assertAlmostEqual(base["constraints"]["token_share"], 0.25)
            self.assertGreater(seen["constraints"]["token_share"], 1.5 * base["constraints"]["token_share"])
            self.assertLessEqual(seen["constraints"]["unique_conversations"], 10)
            state = torch.load(root / "up" / "final.pt", map_location="cpu", weights_only=False)
            self.assertEqual(state["sft"]["upsample"], {"constraints": 3})
            with self.assertRaises(ValueError):  # more updates than packed rows
                self.run_main(root, "--out-dir", str(root / "too_many"), "--total-updates", "1000", *common)


if __name__ == "__main__":
    unittest.main()
