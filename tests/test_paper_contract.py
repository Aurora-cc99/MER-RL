import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from merrl.config import MERRLConfig, load_config
from merrl.data.me_ecis import (
    MEECISBuilder,
    alignment_split,
    fit_ecis_priors,
    fit_motion_priors,
    load_ecis_jsonl,
    motion_records_from_ecis,
    save_ecis_jsonl,
    save_training_split,
)
from merrl.evidence.expert_description import ExpertDescriptionAnalyzer
from merrl.hip.layers import HIPReasoner
from merrl.knowledge.maumg import MAUMGGuide
from merrl.pipeline import MERRLPipeline
from merrl.schemas import MESample, PhaseROIMotionRecord, parse_qta_response, verify_qta_format
from merrl.training.sft import MERRLSFTSystem


class PaperContractTests(unittest.TestCase):
    def setUp(self):
        self.cfg = MERRLConfig()
        self.guide = MAUMGGuide(self.cfg.maumg)
        self.analyzer = ExpertDescriptionAnalyzer(self.cfg.evidence, self.guide)
        self.sample = MESample(
            "clip", "casme3", "01", "clip", 1, 2, 3,
            fine_label="disgust", coarse_label="negative", aus=["AU4"],
        )
        self.motion = [
            PhaseROIMotionRecord(
                "rise", 14, "Inner brow", 270, "down", 0.6, "Moderate", 0.9, "High", False,
                self.analyzer.magnitude_credibility(0.6), self.analyzer.coherence_credibility(0.9),
                {"AU4": 1.0},
            )
        ]
        self.builder = MEECISBuilder(self.cfg, self.guide)

    def test_motion_survives_ecis_roundtrip_and_legacy_records(self):
        record = self.builder.build_record(self.sample, self.motion)
        with tempfile.TemporaryDirectory() as tmp:
            path = save_ecis_jsonl([record], Path(tmp) / "examples.jsonl")
            loaded, = load_ecis_jsonl(path)
        recovered = motion_records_from_ecis(loaded, self.analyzer)
        self.assertEqual(recovered, self.motion)
        loaded.motion_records = [r.to_l1_dict() for r in self.motion]
        restored = motion_records_from_ecis(loaded, self.analyzer)
        self.assertEqual(restored[0].kappa_m, self.motion[0].kappa_m)
        self.assertEqual(restored[0].kappa_c, self.motion[0].kappa_c)
        self.assertIn("AU4", self.analyzer.au_motion_credibilities(restored)[1])
        self.assertNotIn("270", loaded.question)

    def test_fold_percentiles_use_one_primary_peak_per_annotated_clip(self):
        peaks = [0.15, 0.25, 0.35, 0.55, 0.75]
        samples = [replace(self.sample, sample_id=str(i)) for i in range(len(peaks))]
        motion = [
            [replace(self.motion[0], magnitude_px=m),
             replace(self.motion[0], phase="fall", magnitude_px=m / 2),
             replace(self.motion[0], roi=21, magnitude_px=10)]
            for m in peaks
        ]
        records = [self.builder.build_record(s, row) for s, row in zip(samples, motion)]
        for guide in (
            fit_motion_priors(samples, motion, self.cfg, "fold"),
            fit_ecis_priors(records, self.cfg, "fold"),
        ):
            self.assertAlmostEqual(guide.tau_mag["AU4"], 0.23)
            self.assertAlmostEqual(guide.tau_sat["AU4"], 0.63)
            self.assertEqual(guide.tau_mag["AU10"], self.guide.tau_mag["AU10"])
        small = fit_ecis_priors(records[:4], self.cfg, "small")
        self.assertEqual(small.tau_sat["AU4"], self.guide.tau_sat["AU4"])
        with self.assertRaises(ValueError):
            fit_motion_priors(samples, motion[:4], self.cfg, "incomplete")
        for held in (replace(records[0], split="val"), replace(records[0], dataset="dfme_test_a")):
            with self.assertRaises(ValueError):
                fit_ecis_priors([held], self.cfg, "fold")

    def test_alignment_reuses_exact_sft_split(self):
        train = self.builder.build_record(self.sample, self.motion)
        others = [replace(train, subject="02"), replace(train, dataset="dfme_test_b")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_training_split([train], root)
            self.assertEqual(alignment_split(others + [train], root / "best_sft"), [train])
            with self.assertRaises(ValueError):
                alignment_split(others, root)

    def test_precision_of_verifier_checks(self):
        record = self.builder.build_record(self.sample, self.motion)
        raw = record.target_response
        self.assertEqual(verify_qta_format(raw)[0], 1)
        qta = parse_qta_response(raw)
        qta.think["counterfactual"]["verdict"].pop("delta_P_max")
        self.assertFalse(verify_qta_format(qta.serialize())[1]["b2_layer_completeness"])
        qta = parse_qta_response(raw)
        qta.answer["confidence_final"] = 1.2
        self.assertFalse(verify_qta_format(qta.serialize())[1]["b3_numerical_range"])
        qta.answer["confidence_final"] = float("nan")
        self.assertFalse(verify_qta_format(qta.serialize())[1]["b1_json_validity"])
        self.assertFalse(verify_qta_format("<answer>{}</answer><think>{}</think>")[1]["b4_tag_closure"])
        self.assertFalse(verify_qta_format('<think>{}</think><answer>{"a":1,"a":2}</answer>')[1]["b1_json_validity"])
        self.assertFalse(verify_qta_format(raw, max_chars=len(raw) - 1)[1]["b5_length_compliance"])

    def test_pipeline_rescores_the_fixed_response(self):
        system = MERRLSFTSystem(self.cfg, self.guide, llm_hidden_dim=16, vocab_size=512)
        pipeline = MERRLPipeline(self.cfg, self.guide, trained_system=system)
        target = HIPReasoner(self.cfg, self.guide).run_full(self.motion).qta
        target.think["causal"]["causal_chain"] = "AU4 -> anger"
        target.think["counterfactual"]["verdict"].update(delta_P_max=0.99, z_acc=1)
        with torch.no_grad():
            system._tiny_vocab_head.weight.zero_()
        ids = torch.arange(128).unsqueeze(0)
        with patch.object(system, "generate_with_token_causal_mask", return_value=(target.serialize(), ids, [], None)):
            artifacts = pipeline.infer_from_records(self.motion)
        self.assertEqual(artifacts.delta_by_au, {"AU4": 0.0})
        self.assertEqual(artifacts.qta.delta_p_max, 0.0)
        self.assertEqual(artifacts.qta.z_acc, 0)
        self.assertEqual(artifacts.qta.raw_text, artifacts.qta.serialize())
        self.assertEqual(artifacts.qta.answer["confidence_final"], artifacts.s_conf)

    def test_shared_hyperparameters(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            cfgfile = Path(tmp) / "test.yaml"
            cfgfile.write_text(json.dumps({"cgpr": {"beta_cgpr": 0.2}, "reward": {"tau_cfi": 0.3}}))
            cfg = load_config(cfgfile)
            self.assertEqual(cfg.rpgpo.beta_cgpr, 0.2)
            self.assertEqual(cfg.hip.tau_cfi, 0.3)
            os.environ["MERRL_HIP__TAU_CFI"] = "0.12"
            self.assertEqual(load_config(cfgfile).reward.tau_cfi, 0.12)
            os.environ["MERRL_REWARD__TAU_CFI"] = "0.09"
            with self.assertRaises(ValueError):
                load_config(cfgfile)
