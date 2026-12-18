import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from merrl.config import MERRLConfig, PathsConfig
from merrl.data.motion import extract_or_load_sample_motion
from merrl.evidence import expert_description as flow
from merrl.schemas import MESample


class FlowAlignmentTests(unittest.TestCase):
    def setUp(self):
        onset = np.random.default_rng(12).integers(0, 256, (40, 48, 3), dtype=np.uint8)
        self.frames = (onset, np.roll(onset, 1, axis=1), onset.copy())
        self.analyzer = flow.ExpertDescriptionAnalyzer()

    def test_no_silent_estimator_substitution(self):
        with patch.object(cv2, "calcOpticalFlowFarneback") as fallback:
            with self.assertRaisesRegex(FileNotFoundError, "meflownet_ckpt"):
                flow.compute_two_phase_flow(*self.frames)
            with self.assertRaises(ValueError):
                flow.compute_two_phase_flow(*self.frames, method="misspelled")
            with patch.object(cv2, "optflow", None, create=True):
                with self.assertRaisesRegex(RuntimeError, "opencv-contrib-python"):
                    flow.compute_two_phase_flow(*self.frames, method="TV-L1")
            fallback.assert_not_called()

    def test_tvl1_and_explicit_farneback(self):
        for method in ("farneback", "tvl1"):
            if method == "tvl1" and not hasattr(cv2, "optflow"):
                continue
            rise, fall = flow.compute_two_phase_flow(*self.frames, method=method)
            self.assertEqual(rise.shape, (40, 48, 2))
            self.assertEqual(rise.shape, fall.shape)
            self.assertTrue(np.isfinite([rise, fall]).all())
            self.assertGreater(float(np.abs(rise - fall).max()), 0)

    def test_meflownet_checkpoint_and_expression_flow(self):
        class TinyNet(torch.nn.Module):
            def __init__(self, args):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.zeros(1))

            def forward(self, src, dst):
                return {"expression_flow": [self.scale * (dst - src)[:, :2]]}

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules, {"model.meflownet": SimpleNamespace(MEFlowNet=TinyNet)}
        ), patch.dict(flow._MEFLOWNET_CACHE, clear=True):
            checkpoint = Path(tmp) / "meflow.pth"
            config = PathsConfig(meflownet_ckpt=str(checkpoint))
            torch.save({"invalid": torch.ones(1)}, checkpoint)
            with self.assertRaises(RuntimeError):
                flow.compute_two_phase_flow(*self.frames, paths_cfg=config)
            torch.save({"state_dict": {"module.scale": torch.tensor([0.5])}}, checkpoint)
            rise, fall = flow.compute_two_phase_flow(*self.frames, paths_cfg=config)
            expected = (self.frames[1].astype(np.float32) - self.frames[0])[..., :2] / 2
            np.testing.assert_array_equal(rise, expected)
            np.testing.assert_array_equal(fall, -expected)

    def test_two_phase_roi_descriptors_and_input_checks(self):
        rise = np.full((40, 48, 2), [0.0, -0.3], dtype=np.float32)
        fall = -rise
        records = self.analyzer.extract_two_phase_records(rise, fall)
        self.assertEqual(len(records), 58)
        self.assertEqual([(r.phase, r.roi) for r in records],
                         [(p, r) for p in ("rise", "fall") for r in range(1, 30)])
        self.assertEqual((records[0].direction_deg, records[29].direction_deg), (90, 270))
        self.assertEqual((records[0].magnitude_px, records[0].kappa_m, records[0].coherence),
                         (0.30, 0.50, 1.0))
        boundary = np.full_like(rise, [0.15, 0.000001])
        rec = self.analyzer.extract_two_phase_records(boundary, fall)[0]
        self.assertEqual((rec.direction_deg, rec.below_gate), (0, True))
        for invalid in (fall[1:], fall[..., 0], np.full_like(fall, np.nan)):
            with self.assertRaises(ValueError):
                self.analyzer.extract_two_phase_records(rise, invalid)
        with self.assertRaisesRegex(FileNotFoundError, "dlib_predictor"):
            flow.detect_68_landmarks(self.frames[0], "missing-landmarks.dat")

    def test_flow_cache_reuses_regions_and_separates_estimators(self):
        sample = MESample("a", "casme2", "01", "clip", 1, 2, 3,
                          rise_flow_rel="rise.npy", fall_flow_rel="fall.npy")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = MERRLConfig(paths=PathsConfig(dataset_root=tmp, flow_root=tmp,
                                               dlib_predictor="configured.dat"))
            cfg.evidence.flow_estimator = "farneback"
            regions = np.full((68, 2), 12.0)
            motion = np.zeros((40, 48, 2), dtype=np.float32)
            motion[8:16, 8:16, 1] = -0.3
            with patch("cv2.imread", return_value=self.frames[0]), patch(
                "merrl.data.motion.detect_68_landmarks", return_value=regions
            ), patch("merrl.data.motion.compute_two_phase_flow", return_value=(motion, -motion)) as compute:
                first = extract_or_load_sample_motion(sample, cfg, self.analyzer)
                cached = extract_or_load_sample_motion(sample, cfg, self.analyzer)
                self.assertEqual(first, cached)
                self.assertEqual(compute.call_count, 1)
                cfg.evidence.flow_estimator = "tvl1"
                extract_or_load_sample_motion(sample, cfg, self.analyzer)
                self.assertEqual(compute.call_count, 2)

    def test_direction_uses_primary_rois_and_both_phases(self):
        module = flow.ExpertDescriptionModule()
        angles = torch.full((1, 58), 270.0)
        angles[0, 6] = 90
        angles[0, 29 + 13] = 140
        vectors = torch.stack((angles.deg2rad().sin(), angles.deg2rad().cos()), dim=-1)
        vectors.requires_grad_()
        fit = module.differentiable_au_direction_fit({"angle_vec": vectors}, "AU1")
        self.assertAlmostEqual(fit.item(), 0.75 - 0.45 * 15 / 35, places=5)
        fit.backward()
        self.assertGreater(vectors.grad[0, 42].abs().sum().item(), 0)
        self.assertEqual(vectors.grad[0, 6].abs().sum().item(), 0)

    def test_motion_loss_uses_per_clip_fallback(self):
        module = flow.ExpertDescriptionModule()
        raw = torch.zeros(2, 58, 8)
        raw[..., 4] = 1
        raw[0, 0, 2] = 0.30
        raw[0, 0, 6] = 0.50
        preds = {
            "sector_logits": torch.zeros(2, 58, 8),
            "angle_vec": raw[..., 3:5],
            "kappa_m_pred": torch.full((2, 58), 0.5),
            "coherence_pred": torch.zeros(2, 58),
        }
        actual = module.compute_flow_loss(preds, raw).item()
        trend = 0.5 / 8 + 0.5
        high = (1 / (1 + math.exp(-2.8)) + 1) / 2
        low = (0.5 + math.exp(-2)) / 2
        expected = -math.log(trend + 1e-6) - math.log(1 + 1e-6)
        expected -= (math.log(high + 1e-6) + math.log(low + 1e-6)) / 2
        self.assertAlmostEqual(actual, expected, places=5)
