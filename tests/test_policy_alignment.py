import math
import unittest
from dataclasses import replace

import numpy as np
import torch

from merrl.config import load_config
from merrl.data.me_ecis import ECISRecord
from merrl.evidence.expert_description import ExpertDescriptionAnalyzer
from merrl.knowledge.maumg import MAUMGGuide
from merrl.schemas import QTAResponse
from merrl.training.cgpr import compute_cgpr_loss, mine_cross_group_pairs
from merrl.training.rewards import VerifiableRewardEngine
from merrl.training.rpgpo import (
    GroupRolloutBatch,
    RolloutTrajectory,
    compute_rpgpo_loss,
    compute_stage_preference_advantages,
)
from scripts.rpgpo_launcher import build_rl_prompt_sample


def response(emotion, aus=(4, 7, 10)):
    return QTAResponse(
        think={
            "mapping": {"activated": list(aus)},
            "causal": {"fine_emotion": emotion, "causal_chain": "AU4 -> AU7 -> AU10"},
            "counterfactual": {"verdict": {"z_acc": 1, "delta_P_max": 0.95}},
        },
        answer={"emotion": emotion},
    )


class TestPolicyAlignment(unittest.TestCase):

    def setUp(self):
        self.engine = VerifiableRewardEngine()

    def test_measured_evidence_overrides_self_reports(self):
        scores = self.engine.evaluate_group(
            [response("disgust")] * 3, "disgust", ["AU4", "AU7", "AU10"],
            {"AU4", "AU7", "AU10"}, step=350,
            counterfactual_max_overrides=[0.27, 0.03, 0.27],
            routed_emotions=["disgust", "disgust", "anger"],
            acceptance_gates=[1, 0, 0],
        )
        a, b, c = scores.breakdowns
        self.assertEqual([a.z_acc_gate, b.z_acc_gate, c.z_acc_gate], [1, 0, 0])
        self.assertEqual((a.q_base, b.q_base, c.q_base), (1, 2 / 3, 2 / 3))
        self.assertEqual((b.z_cf, c.z_m_to_c), (0, 0))
        for bd, credit in ((a, 0.140), (b, 0.035), (c, 0.035)):
            self.assertAlmostEqual(sum(bd.stage_rewards_raw), bd.total_reward)
            self.assertAlmostEqual(bd.stage_rewards_gated[5] - bd.stage_rewards_gated[0], credit)

        def trajectory(bd, name):
            lp = torch.zeros(6)
            return RolloutTrajectory(name, "", list(range(1, 7)), lp, lp, replace(bd, r_format=1), "disgust")

        group_a = GroupRolloutBatch("a", [trajectory(a, "a"), trajectory(c, "a")], scores)
        group_b = GroupRolloutBatch("b", [trajectory(b, "b")], scores)
        self.assertEqual(mine_cross_group_pairs([group_a]), [])
        pair, = mine_cross_group_pairs([group_a, group_b])
        self.assertEqual(pair.rejected.prompt_id, "b")
        self.assertAlmostEqual(1 + 0.15 * pair.delta_q, 1.05)

    def test_group_calibration_and_missing_answer(self):
        good = response("disgust")
        bad = response("anger")
        mixed = self.engine.evaluate_group(
            [good, bad], "disgust", ["AU4"], {"AU4", "AU7"},
            counterfactual_max_overrides=[0.0, 0.05], routed_emotions=["anger", "anger"],
        )
        self.assertAlmostEqual(mixed.lambda_group, math.exp(-2 / 3))
        self.assertEqual(self.engine.evaluate_group([bad, bad], "disgust", [], set()).lambda_group, 0)
        abstentions = self.engine.evaluate_group([response("other", ()), ""], "other", [], set())
        real, missing = abstentions.breakdowns
        self.assertEqual((real.z_p_to_m, real.r_au, real.r_acc), (1, 1, 1))
        self.assertEqual((missing.z_p_to_m, missing.r_acc, missing.is_correct_fine), (0, 0, False))

    def test_shared_anchors_follow_fold_priors(self):
        group = self.engine.evaluate_group([response("anger")], "anger", ["AU4"], {"AU4"})
        bd = replace(group.breakdowns[0], q_base=1.0, r_format=1.0)
        rejected = replace(bd, is_correct_fine=False, q_base=0.0)
        lp = torch.zeros(1)
        pos = RolloutTrajectory("a", "", [6], lp, lp, bd, "anger")
        no_anchor = replace(pos, prompt_id="b", reward=rejected, gt_emotion="fear")
        shared = replace(no_anchor, gt_emotion="surprise", reward=replace(rejected, q_base=2/3))
        groups = [GroupRolloutBatch("a", [pos], group), GroupRolloutBatch("b", [no_anchor, shared], group)]
        guide = MAUMGGuide()
        guide.p_au_given_emo["fear"] = {"AU1": 0.9}
        guide.p_au_given_emo["surprise"] = {"AU4": 0.9}
        pair, = mine_cross_group_pairs(groups, maumg=guide)
        self.assertIs(pair.rejected, shared)
        self.assertTrue(pair.shared_anchor_priority)

    def test_gated_returns_and_detached_policy_terms(self):
        evaluation = self.engine.evaluate_group(
            [response("disgust"), response("anger")], "disgust", ["AU4"], {"AU4"},
            counterfactual_max_overrides=[0.27, 0.03],
        )
        old = torch.tensor([-50.0, 0.0], requires_grad=True)
        ref = torch.tensor([0.0, -1.0], requires_grad=True)
        trajs = [
            RolloutTrajectory("a", "", [2, 6], old, ref, evaluation.breakdowns[0]),
            RolloutTrajectory("a", "", [2, 6], ref, old, evaluation.breakdowns[1]),
        ]
        returns, ratios, advantages = compute_stage_preference_advantages(trajs)
        a, b = evaluation.breakdowns
        expected = (a.stage_rewards_gated[5] - b.stage_rewards_gated[5]) / (2 * (evaluation.group_std_reward + 1e-6))
        self.assertAlmostEqual(returns[0, 5], expected)
        self.assertAlmostEqual(ratios[0, 1], -20 + a.transition_factors[1] * a.transition_factors[2])
        self.assertAlmostEqual(advantages[0, 5], 1/(1+math.exp(-2*expected)) - 1/(1+math.exp(-0.2)))
        np.testing.assert_allclose(advantages.sum(0), 0, atol=1e-12)
        batch = GroupRolloutBatch("a", trajs, evaluation, returns, ratios, advantages)
        live = [t.old_token_logprobs.detach().clone().requires_grad_() for t in trajs]
        loss, _ = compute_rpgpo_loss(live, batch)
        loss.backward()
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)
        self.assertTrue(all(torch.isfinite(t.grad).all() for t in live))
        with self.assertRaises(ValueError):
            compute_rpgpo_loss(live[:1], batch)

    def test_frozen_cgpr_policy_and_response_lengths(self):
        pos = torch.tensor([-0.1, -0.2], requires_grad=True)
        neg = torch.tensor([-0.5], requires_grad=True)
        frozen_pos = pos.detach().clone().requires_grad_()
        frozen_neg = neg.detach().clone().requires_grad_()
        loss, stats = compute_cgpr_loss([pos], [frozen_pos], [neg], [frozen_neg], [1/3])
        self.assertAlmostEqual(stats["loss_cgpr"], 1.05 * math.log(2), places=6)
        loss.backward()
        self.assertIsNone(frozen_pos.grad)
        self.assertIsNone(frozen_neg.grad)
        self.assertAlmostEqual(pos.grad.sum().item(), -0.0525)
        self.assertAlmostEqual(neg.grad.sum().item(), 0.0525)

    def test_prompt_gates_exclude_target_aus(self):
        cfg = load_config()
        analyzer = ExpertDescriptionAnalyzer(cfg.evidence)
        rec = ECISRecord(
            "clip", "casme3", "subject", "clip", "train", "question", "instruction",
            activated_aus=["AU4"], motion_supported_aus=["AU4"], gt_aus=["AU4"],
        )
        sample = build_rl_prompt_sample(rec, None, analyzer, cfg, "cpu")
        self.assertFalse(sample.activated_aus)
        self.assertFalse(sample.motion_supported_aus)
        self.assertFalse(sample.region_features.any())
        with self.assertRaises(FileNotFoundError):
            build_rl_prompt_sample(rec, lambda *a, **kw: {"input_ids": [1]}, analyzer, cfg, "cpu")
