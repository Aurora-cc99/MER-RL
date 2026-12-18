import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from merrl.config import load_config
from merrl.hip.layers import HIPReasoner, SampleAdaptedDAG
from merrl.hip.templates import build_qta_user_prompt
from merrl.knowledge.maumg import MAUMGGuide
from merrl.schemas import MESample, PhaseROIMotionRecord, verify_qta_format


class HIPAlignmentTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        self.hip = HIPReasoner(cfg, MAUMGGuide(cfg.maumg))

    def record(self, roi, degrees, magnitude, phase="rise"):
        analyzer = self.hip.analyzer
        return PhaseROIMotionRecord(
            phase, roi, "", degrees, "", magnitude, "", 0.9, "", magnitude <= 0.15,
            analyzer.magnitude_credibility(magnitude), analyzer.coherence_credibility(0.9),
        )

    def disgust(self):
        return [
            self.record(14, 270, 0.92 * 0.66),
            self.record(7, 270, 0.61 * 0.62),
            self.record(21, 92, 0.39 * 0.80),
        ]

    def test_appendix_d_routing(self):
        cases = [
            ({6: .68, 12: .95}, "happiness", .8150, .4194, .3956, 0),
            ({1: .90, 2: 1, 5: .86}, "surprise", .9200, .2067, .7133, 0),
            ({4: .92, 7: .61, 10: .39}, "disgust", .7114, .6613, .0501, 1),
            ({4: .88, 7: .55, 14: .41}, "anger", .6714, .6187, .0527, 1),
            ({4: .78, 7: .51, 24: .37}, "fear", .6057, .5581, .0476, 2),
            ({14: .63, 24: .44, 17: .36}, "sadness", .4637, .2193, .2445, 0),
            ({12: .70, 14: .45}, "contempt", .6375, .2029, .4346, 0),
            ({17: .47, 15: .38}, "repression", .4250, .0534, .3716, 0),
            ({4: .92}, "disgust", .4600, .4600, 0, 2),
        ]
        for values, label, top, second, gap, tier in cases:
            with self.subTest(label=label, values=values):
                weights = {f"AU{i}": w for i, w in values.items()}
                _, ranked, scores, margin, level = self.hip.rank_hypotheses(
                    weights, au12_asym=label == "contempt"
                )
                self.assertEqual((ranked[0], level), (label, tier))
                for value, target in zip((scores[ranked[0]], scores[ranked[1]], margin), (top, second, gap)):
                    self.assertAlmostEqual(value, target, delta=.000050001)

    def test_tier_is_assigned_before_rounding(self):
        scores = {"AU4": .92, "AU7": .61, "AU10": .3890}
        _, _, _, margin, tier = self.hip.rank_hypotheses(scores)
        self.assertEqual(round(margin, 4), .05)
        self.assertEqual(tier, 1)

    def test_appendix_d_verification_and_calibration(self):
        w = np.diag([1.0, 1.0, 1.0], 1)
        art = self.hip.run_full(
            self.disgust(), adapted_w=w,
            counterfactual_drops={"AU4": .09, "AU7": .06, "AU10": .27},
        )
        result = art.qta.think
        self.assertEqual(art.path_aus, ["AU4", "AU7", "AU10"])
        self.assertEqual(art.final_emotion, "disgust")
        self.assertEqual(len(result["causal"]["scores_table"]), 8)
        self.assertEqual(result["causal"]["route_margin"], .0501)
        self.assertEqual(result["mapping"]["support_preview"][1]["eq3_raw"], .7589)
        rivals = result["counterfactual"]["hypotheses"][1:]
        self.assertEqual([h["excluded_by"] for h in rivals], ["AU10", "AU10"])
        self.assertAlmostEqual(art.delta_mean, .14)
        self.assertEqual(art.s_proto, .75)
        self.assertEqual(art.s_conf, .665)
        self.assertEqual(art.z_acc, 1)
        self.assertEqual(result["meta_cognition"]["absent_AUs"], [9])
        self.assertEqual(verify_qta_format(art.qta.raw_text)[0], 1.)

    def test_tied_shared_anchors_abstain(self):
        art = self.hip.run_full(self.disgust()[:1])
        self.assertEqual(art.e_route, "disgust")
        self.assertEqual(art.final_emotion, "other")
        self.assertEqual(art.qta.necessary_aus, [])
        self.assertEqual(art.qta.think["meta_cognition"]["present_AUs"], [4])
        self.assertEqual(art.s_proto, 0.)

    def test_generated_emotion_and_masked_prompt(self):
        records = self.disgust()
        self.assertEqual(
            build_qta_user_prompt(records, include_motion=False),
            build_qta_user_prompt([], include_motion=False),
        )
        self.assertNotEqual(build_qta_user_prompt(records), build_qta_user_prompt([]))
        art = self.hip.run_full(records, reported_emotion="anger", reported_path=["AU4", "AU7"])
        self.assertEqual(art.e_route, "disgust")
        self.assertEqual(art.s_proto, .5)
        self.assertEqual(art.qta.think["meta_cognition"]["masking_AUs"], [10])

    def test_observability_and_counterfactual_evidence(self):
        target = self.hip.run_full([], gt_emotion="disgust", gt_aus=["AU4", "AU7"])
        self.assertEqual(target.motion_supported_aus, set())
        self.assertEqual(target.eta_p, 1.)
        self.assertGreater(target.delta_max, 0)
        self.assertEqual(target.final_emotion, "disgust")
        self.assertEqual(self.hip.run_full(self.disgust()).delta_max, 0.)
        for path, label, drop, expected in [
            (["AU4", "AU7"], "disgust", .05, 1),
            (["AU4", "AU7"], "disgust", .04999, 0),
            (["AU4", "AU7"], "anger", .49, 0),
            (["AU4", "AU4"], "disgust", .49, 0),
            (["AU4", "AU17"], "disgust", .49, 0),
        ]:
            with self.subTest(path=path, label=label, drop=drop):
                art = self.hip.run_full(
                    self.disgust(), reported_path=path, reported_emotion=label,
                    counterfactual_drops={"AU4": drop, "AU10": .90},
                )
                self.assertEqual(art.z_acc, expected)
                self.assertEqual(art.delta_max, drop)

    def test_both_phases_and_bounded_targets(self):
        art = self.hip.run_full([self.record(20, 45, .56, "fall"), self.record(19, 135, .07, "fall")])
        self.assertTrue(art.qta.think["mapping"]["asymmetry_flag"])
        self.assertEqual(art.final_emotion, "contempt")
        dense = [self.record(i, 135, .5, p) for i in range(1, 30) for p in ("rise", "fall")]
        result = self.hip.synthesize_chain(dense)
        self.assertLessEqual(len(result.raw_text), 8192)
        self.assertEqual(verify_qta_format(result.raw_text)[0], 1.)

    def test_prior_round_trip_and_training_only(self):
        samples = [
            MESample(str(i), "casme3", "s", "clip", 0, 1, 2, "disgust", aus=["AU4", "AU7"])
            for i in range(3)
        ]
        fitted = MAUMGGuide.fit_from_fold(samples)
        with tempfile.TemporaryDirectory() as tmp:
            restored = MAUMGGuide.load(fitted.save(Path(tmp) / "prior.json"))
        np.testing.assert_array_equal(fitted.co_occurrence_prior, restored.co_occurrence_prior)
        self.assertEqual(fitted.au_edge_prior, restored.au_edge_prior)
        self.assertAlmostEqual(restored.prob("AU7", "disgust"), (3 + 3 * .362) / 6)
        samples[0].split = "test"
        with self.assertRaises(ValueError):
            MAUMGGuide.fit_from_fold(samples)

    def test_graph_respects_forbidden_edges(self):
        module = SampleAdaptedDAG(4, 2)
        w_prior = torch.zeros(3, 3)
        w_prior[1, 0] = -1e4
        w, h = module(torch.randn(3, 4), w_prior)
        self.assertTrue(torch.equal(w, w.triu(1)))
        self.assertAlmostEqual(h.item(), 0, places=5)
