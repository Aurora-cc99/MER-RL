import math
import unittest

import torch

from merrl.config import MERRLConfig
from merrl.data.me_ecis import ECISRecord
from merrl.evidence.projectors import EvidenceTokenLayout
from merrl.hip.causal_mask import (
    IncrementalHIPMaskTracker,
    build_counterfactual_mask,
    build_token_causal_mask,
    compute_differentiable_causal_loss,
    partition_generated_tokens,
    partition_sequence_tokens,
)
from merrl.schemas import QTAResponse, parse_qta_response
from merrl.knowledge.maumg import MAUMGGuide
from merrl.llm.local_models import apply_merrl_lora
from merrl.training.sft import MERRLSFTSystem, TokenMaskedSFTTrainer
from scripts.sft_launcher import _encode_target


class CharacterTokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class TestSFTAlignment(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()
        self.layout = EvidenceTokenLayout.build(2)
        self.text = QTAResponse(
            think={
                "perception": {"layer": "L1"},
                "mapping": {"layer": "L2", "detected_AUs": [{"au": 4}]},
                "causal": {"layer": "L3", "anchor_AUs_active": [4, 7]},
                "counterfactual": {"layer": "L4", "counterfactual_analysis": [{"AU": 4}]},
                "meta_cognition": {"layer": "L5", "present_AUs": [4, 7]},
            },
            answer={"emotion": "disgust"},
        ).serialize()
        ids = self.tokenizer(self.text)["input_ids"]
        self.part = partition_generated_tokens(self.layout, self.text, torch.tensor([ids]), self.tokenizer)

    def test_qwen3_vl_lora_mask_blocks_values_and_gradients(self):
        from importlib.util import find_spec

        if not find_spec("transformers") or not find_spec("transformers.models.qwen3_vl"):
            self.skipTest("Install the Qwen3-VL dependencies in requirements.txt")
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        cfg = Qwen3VLConfig(
            text_config=dict(
                vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                rope_scaling=dict(rope_type="default", mrope_section=[2, 1, 1]),
            ),
            vision_config=dict(
                depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                out_hidden_size=32, deepstack_visual_indexes=[],
            ),
            attn_implementation="sdpa",
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = apply_merrl_lora(
                Qwen3VLForConditionalGeneration(cfg), r=4, alpha=8, dropout=0,
            )
            system = MERRLSFTSystem(MERRLConfig(), MAUMGGuide(), model)
            inputs = torch.randn(1, 17, 32, requires_grad=True)
        mask = torch.triu(torch.full((1, 1, 17, 17), -torch.inf), diagonal=1)
        mask[:, :, 1:, 0] = -torch.inf
        system.eval()
        with torch.no_grad():
            original = system.forward_mllm_with_mask(inputs, mask)
            changed = inputs.clone()
            changed[0, 0] += 30
            shifted = system.forward_mllm_with_mask(changed, mask)
            self.assertGreater((original[:, 0] - shifted[:, 0]).abs().max().item(), 0.001)
            torch.testing.assert_close(original[:, 1:], shifted[:, 1:])
        system.train()
        logits = system.forward_mllm_with_mask(inputs, mask)
        logits[:, 1:].square().mean().backward()
        self.assertEqual(inputs.grad[0, 0].abs().max().item(), 0)
        self.assertGreater(inputs.grad[0, 2].abs().max().item(), 0)
        self.assertTrue(any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
            for p in model.parameters()
        ))

    def test_incremental_and_replayed_masks(self):
        tracker = IncrementalHIPMaskTracker(self.layout, {"AU4", "AU7"}, {"AU4"})
        mask = build_token_causal_mask(self.part, {"AU4", "AU7"}, {"AU4"})[0, 0]
        for idx, char in enumerate(self.text, self.layout.prefix_length):
            row = tracker.step_token(char)
            self.assertTrue(torch.equal(row.flatten(), mask[idx, :idx + 1]))
        self.assertEqual(tracker.token_layers, self.part.token_layers)
        self.assertTrue(torch.isneginf(mask.triu(diagonal=1)[torch.ones_like(mask).triu(1).bool()]).all())
        au7 = self.layout.static_index_by_au["AU7"]
        self.assertEqual(float(mask[self.part.layer_spans[2][-1], au7]), 0.0)
        self.assertTrue(torch.isneginf(mask[self.part.layer_spans[3][-1], au7]))

    def test_intervention_targets_only_au_tokens_from_routing(self):
        delta = build_counterfactual_mask(self.part, "AU4")[0, 0]
        offset = self.layout.prefix_length
        mentions = [offset + i for i, char in enumerate(self.text) if char == "4" and self.text[i - 1] != "L"]
        self.assertEqual(self.part.cot_au_tokens["AU4"], mentions)
        self.assertEqual(torch.count_nonzero(delta[self.part.layer_spans[2]]).item(), 0)
        cols = self.layout.evidence_tokens_of_au("AU4") + mentions
        for stage in (3, 4, 5, 6):
            self.assertTrue(torch.isneginf(delta[self.part.layer_spans[stage]][:, cols]).all())
        emotion = "".join(self.text[i - offset] for i in self.part.emotion_answer_tokens)
        self.assertEqual(emotion, "disgust")
        incomplete = partition_sequence_tokens(self.layout, self.text.split("<answer>")[0])
        self.assertEqual(incomplete.emotion_answer_tokens, [])

    def test_causal_hinges_and_empty_path(self):
        ids = torch.zeros(1, self.part.total_length, dtype=torch.long)
        mask = build_token_causal_mask(self.part, {"AU4"}, {"AU4", "AU7"})
        calls = []

        def forward(masks, embeds):
            calls.append(masks.size(0))
            p = torch.tensor([0.70, 0.67, 0.69])
            return torch.stack((p, 1 - p), dim=-1).log()[:, None, :].expand(-1, ids.size(1), -1)

        def compute(path):
            return compute_differentiable_causal_loss(
                forward, ids, self.part, mask, path, {"AU4"},
                torch.tensor(0.35), torch.tensor(0.2),
                inputs_embeds=torch.zeros(1, self.part.total_length, 4),
            )

        self.assertEqual(compute([])[0].item(), 0)
        loss, stats = compute(["AU4", "AU7"])
        self.assertEqual(calls, [3])
        self.assertAlmostEqual(stats["delta_max"], 0.03, places=6)
        self.assertAlmostEqual(loss.item(), (0.10 + 0.02 + 0.04 + 0.50) / 4, places=6)

    def test_budget_preserves_answer_and_all_stages(self):
        qta = parse_qta_response(self.text)
        qta.think["perception"]["motion_observations"] = [
            {"phase": "rise" if i < 7 else "fall", "roi": i} for i in range(8)
        ]
        record = ECISRecord("id", "casme3", "1", "a", "train", "Q", "I", target_response=qta.serialize())
        budget = len(record.target_response) + 5
        p_ids, r_ids, text = _encode_target(record, self.tokenizer, budget)
        self.assertLessEqual(len(p_ids) + len(r_ids) + EvidenceTokenLayout.build(0).prefix_length, budget)
        compact = parse_qta_response(text)
        self.assertEqual(compact.answer, qta.answer)
        self.assertEqual(list(compact.think), list(qta.think))
        self.assertEqual({v["phase"] for v in compact.think["perception"]["motion_observations"]}, {"rise", "fall"})
        with self.assertRaises(ValueError):
            _encode_target(record, self.tokenizer, 100)

    def test_effective_batch_and_tail_gradients(self):
        class SingleParameter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(0.0))

            def compute_sample_losses(self, value):
                return self.w * value, {}

        cfg = MERRLConfig()
        system = SingleParameter()
        trainer = TokenMaskedSFTTrainer(system, cfg)
        grads = []
        trainer.optimizer.step = lambda: grads.append(system.w.grad.item())
        steps, _ = trainer.train_epoch([0.1] * 16 + [0.4, 0.6], 0, 2)
        self.assertEqual(steps, 2)
        self.assertTrue(torch.allclose(torch.tensor(grads), torch.tensor([0.1, 0.5])))
        self.assertTrue(math.isclose(trainer._lr_at_step(99, 100), cfg.sft.min_learning_rate))
