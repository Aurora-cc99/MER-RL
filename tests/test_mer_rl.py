"""Comprehensive mathematical, gradient-path, end-to-end launcher, and privacy audit suite for MER-RL."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from merrl.cli.main import main as cli_main
from merrl.config import load_config
from merrl.data.datasets import (
    DatasetBundle,
    all_19_au_vector,
    core_12_au_vector,
    lodo_splits,
    loso_splits,
    parse_au_annotation,
)
from merrl.data.me_ecis import MEECISBuilder, load_ecis_jsonl, save_ecis_jsonl
from merrl.data.paths import DatasetPathError, resolve_dataset_frame_dir
from merrl.eval.metrics import (
    accuracy_score,
    bleu_score,
    cohens_d,
    core_12_au_uf1,
    emotion_conditioned_au_correlations,
    evaluate_full_merrl_suite,
    rouge_1_recall,
    rouge_l_f1,
    unweighted_average_recall,
    unweighted_f1,
)
from merrl.evidence.expert_description import (
    ExpertDescriptionAnalyzer,
    ExpertDescriptionModule,
    build_29_roi_boxes,
    compensate_rigid_head_flow,
)
from merrl.evidence.expert_graph import ExpertGraph
from merrl.evidence.projectors import DualChannelProjector, EvidenceTokenLayout
from merrl.hip.causal_mask import (
    build_counterfactual_mask,
    build_token_causal_mask,
    evaluate_counterfactual_drops,
    partition_sequence_tokens,
)
from merrl.hip.layers import HIPReasoner, notears_acyclicity
from merrl.knowledge.au_anatomy import ALL_19_AUS, CORE_12_AUS, INDEX_TO_ROI, N_ROI, ROI_LABELS
from merrl.knowledge.maumg import MAUMGGuide, noise_suppression_ratio
from merrl.llm.registry import MODELS, resolve_model_spec
from merrl.schemas import MESample, PhaseROIMotionRecord, verify_qta_format
from merrl.training.cgpr import compute_cgpr_loss, mine_cross_group_pairs
from merrl.training.rewards import VerifiableRewardEngine, scheduled_reward_weights
from merrl.training.rpgpo import (
    GroupRolloutBatch,
    MERRLPolicyRolloutEngine,
    RolloutTrajectory,
    compute_rpgpo_loss,
    compute_stage_preference_advantages,
)
from merrl.training.sft import MERRLSFTSystem, TokenMaskedSFTTrainer


class _Strict2DVLMStub(nn.Module):
    """Simulates a HuggingFace VLM outer wrapper that rejects 4D masks at top-level."""

    def __init__(self, hidden_size: int = 32, vocab_size: int = 512) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, vocab_size=vocab_size)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.self_attn = _HookableSelfAttn(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> SimpleNamespace:
        if attention_mask.ndim != 2:
            raise ValueError("Outer VLM wrapper expects 2D [B, T] attention_mask!")
        h = self.self_attn(inputs_embeds, attention_mask=attention_mask)
        hs = (inputs_embeds, h) if output_hidden_states else None
        return SimpleNamespace(logits=self.lm_head(h), hidden_states=hs)


class _HookableSelfAttn(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(hidden_size, num_heads=4, batch_first=True)
        self.last_received_mask_ndim: int = 0

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        self.last_received_mask_ndim = int(attention_mask.ndim)
        if attention_mask.ndim == 4:
            attn_3d = attention_mask.squeeze(1).to(x.dtype).repeat_interleave(4, dim=0)
            out, _ = self.mha(x, x, x, attn_mask=attn_3d, need_weights=False)
            return out + x
        out, _ = self.mha(x, x, x, need_weights=False)
        return out + x


class TestMERRLSuite(unittest.TestCase):
    def test_01_all_local_paths_are_empty_across_repo(self) -> None:
        """Verify EVERY local path config is '' and NO machine paths exist anywhere in the repo."""
        cfg = load_config()
        for field_name in (
            "dataset_root",
            "flow_root",
            "face_crop_root",
            "ecis_root",
            "weights_root",
            "runs_root",
            "cache_root",
            "dlib_predictor",
            "meflownet_ckpt",
            "depth_anything_ckpt",
            "openface_weights_dir",
        ):
            self.assertEqual(getattr(cfg.paths, field_name), "", f"{field_name} must be empty")
        for val in cfg.paths.dataset_frame_rel.values():
            self.assertEqual(val, "")
        for val in cfg.paths.dataset_label_rel.values():
            self.assertEqual(val, "")
        for spec in MODELS.values():
            self.assertEqual(spec.local_weights, "")

        with self.assertRaises(DatasetPathError):
            resolve_dataset_frame_dir("casme3", cfg.paths)

        win_drive_re = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]")
        unix_home_re = re.compile(r"(?:/Users/|/home/)[A-Za-z0-9_.-]+")
        checked_files = 0
        for path in REPO_ROOT.rglob("*"):
            if not path.is_file():
                continue
            if any(part in (".git", "__pycache__", ".pytest_cache") for part in path.parts):
                continue
            if path.suffix.lower() not in (".py", ".yaml", ".yml", ".md", ".json", ".txt"):
                continue
            if path.resolve() == Path(__file__).resolve():
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(
                win_drive_re.search(content),
                f"Found hardcoded Windows drive path in {path}",
            )
            self.assertIsNone(
                unix_home_re.search(content),
                f"Found hardcoded Unix user path in {path}",
            )
            checked_files += 1
        self.assertGreater(checked_files, 20)

    def test_02_maumg_priors_and_proposition_1(self) -> None:
        """Verify Table A.1/A.2 partitions, fold-isolated fitting, and Proposition 1 ratio."""
        guide = MAUMGGuide()
        self.assertEqual(N_ROI, 29)
        self.assertEqual(len(CORE_12_AUS), 12)
        self.assertEqual(len(ALL_19_AUS), 19)

        for emo in ("disgust", "anger", "fear"):
            self.assertEqual(guide.anchor_aus(emo), {"AU4", "AU7"})
        self.assertIn("AU10", guide.contextual_aus("disgust"))
        self.assertIn("AU14", guide.contextual_aus("anger"))
        self.assertIn("AU24", guide.contextual_aus("fear"))

        zeta = noise_suppression_ratio(n_anc=2, n_noise=4)
        self.assertAlmostEqual(zeta, 64.0 / 6.0, places=5)

        w0 = guide.build_dag_prior_matrix(["AU4", "AU7", "AU10"], "disgust")
        self.assertEqual(w0.shape, (4, 4))
        self.assertTrue(np.all(w0[3, :3] <= -1000.0))

    def test_03_dual_channel_evidence_and_procrustes_head_compensation(self) -> None:
        """Verify Expert-Graph (19-AU & 12-AU), Expert-Description, and Procrustes rigid compensation."""
        cfg = load_config()
        guide = MAUMGGuide(cfg.maumg)

        eg = ExpertGraph(cfg.evidence, co_occurrence_prior=guide.co_occurrence_prior)
        crops = torch.randn(2, 4, 19, 3, 32, 32)
        out = eg(crops=crops)
        self.assertEqual(out.y_static.shape, (2, 19, cfg.evidence.feature_dim))
        self.assertEqual(out.au_logits.shape, (2, 12))
        self.assertEqual(out.au_logits_all.shape, (2, 19))
        self.assertTrue(torch.allclose(out.frame_weights.sum(dim=-1), torch.ones(2), atol=1e-5))

        # Test both 12-core and full 19-AU supervision compatibility
        loss_12, _, _ = ExpertGraph.compute_auxiliary_losses(
            out, torch.randint(0, 2, (2, 12)).float(), torch.tensor([0, 2]), torch.tensor([0, 2])
        )
        loss_19, _, _ = ExpertGraph.compute_auxiliary_losses(
            out, torch.randint(0, 2, (2, 19)).float(), torch.tensor([0, 2]), torch.tensor([0, 2])
        )
        self.assertGreater(float(loss_12.item()), 0.0)
        self.assertGreater(float(loss_19.item()), 0.0)

        # Verify Procrustes rigid head-motion subtraction removes pure translation + rotation
        lm_src = np.random.default_rng(7).uniform(10.0, 50.0, size=(68, 2))
        lm_dst = lm_src + np.array([2.5, -1.5])
        synthetic_flow = np.zeros((64, 64, 2), dtype=np.float32)
        synthetic_flow[..., 0] = 2.5
        synthetic_flow[..., 1] = -1.5
        comp = compensate_rigid_head_flow(synthetic_flow, lm_src, lm_dst)
        self.assertLess(float(np.abs(comp).max()), 1e-4)

        # Expert-Description flow records & differentiable direction fit
        rise = np.zeros((64, 64, 2), dtype=np.float32)
        rise[:, :, 1] = -0.45
        fall = np.zeros((64, 64, 2), dtype=np.float32)
        boxes = build_29_roi_boxes(None, 64, 64)
        self.assertEqual(len(boxes), 29)

        analyzer = ExpertDescriptionAnalyzer(cfg.evidence, guide)
        recs = analyzer.extract_two_phase_records(rise, fall)
        desc_tensor = analyzer.records_to_feature_tensor(recs).unsqueeze(0)
        ed_mod = ExpertDescriptionModule(cfg.evidence)
        y_dyn, preds = ed_mod(desc_tensor)
        l_flow = ed_mod.compute_flow_loss(preds, desc_tensor)
        kf_au1 = ed_mod.differentiable_au_direction_fit(preds, "AU1")
        (l_flow + kf_au1).backward()
        self.assertIsNotNone(ed_mod.angle_head.weight.grad)

        proj = DualChannelProjector(cfg.evidence.feature_dim, cfg.evidence.dynamic_feature_dim, 64)
        comb, _, _ = proj(out.y_static[:1], y_dyn.detach())
        self.assertEqual(comb.shape, (1, 77, 64))

    def test_04_hip_nine_categories_masks_notears_and_controls(self) -> None:
        """Verify all 8 emotions + 'other' abstention, JSON schema, M_causal, M_cfi, and Table A.3 controls."""
        cfg = load_config()
        guide = MAUMGGuide(cfg.maumg)
        reasoner = HIPReasoner(cfg, guide)
        analyzer = ExpertDescriptionAnalyzer(cfg.evidence, guide)

        cases = [
            ("happiness", [(19, 135.0, 0.76, 0.90), (20, 45.0, 0.75, 0.90), (17, 90.0, 0.54, 0.86), (18, 90.0, 0.54, 0.86)]),
            ("surprise", [(13, 90.0, 0.90, 0.92), (15, 90.0, 0.91, 0.92), (14, 90.0, 0.61, 0.88), (16, 90.0, 0.62, 0.89), (7, 90.0, 0.46, 0.86)]),
            ("disgust", [(14, 270.0, 0.60, 0.88), (7, 270.0, 0.38, 0.82), (21, 92.0, 0.32, 0.79)]),
            ("anger", [(14, 270.0, 0.60, 0.88), (7, 270.0, 0.38, 0.82), (19, 198.0, 0.31, 0.78), (20, 342.0, 0.30, 0.77)]),
            ("fear", [(14, 270.0, 0.60, 0.88), (7, 270.0, 0.38, 0.82), (23, 272.0, 0.30, 0.78)]),
            ("sadness", [(19, 180.0, 0.45, 0.82), (20, 0.0, 0.44, 0.81), (23, 270.0, 0.34, 0.78), (27, 90.0, 0.26, 0.72)]),
            ("contempt", [(20, 45.0, 0.58, 0.88), (19, 135.0, 0.05, 0.25)]),
            ("repression", [(27, 90.0, 0.26, 0.76), (28, 90.0, 0.25, 0.75), (19, 225.0, 0.24, 0.72), (20, 315.0, 0.24, 0.73)]),
            ("other", [(17, 0.0, 0.24, 0.70)]),
        ]
        last_art = None
        for expected_emo, specs in cases:
            recs = [
                PhaseROIMotionRecord(
                    phase="rise",
                    roi=r,
                    region_name=ROI_LABELS[INDEX_TO_ROI[r]],
                    direction_deg=deg,
                    direction_label="up",
                    magnitude_px=mag,
                    magnitude_class=analyzer.classify_magnitude(mag),
                    coherence=coh,
                    coherence_label=analyzer.classify_coherence(coh),
                    below_gate=(mag <= 0.15),
                    kappa_m=analyzer.magnitude_credibility(mag),
                    kappa_c=analyzer.coherence_credibility(coh),
                )
                for r, deg, mag, coh in specs
            ]
            art = reasoner.run_full(recs)
            self.assertEqual(art.final_emotion, expected_emo)
            r_fmt, checks = verify_qta_format(art.qta.serialize())
            self.assertEqual(r_fmt, 1.0, f"Schema checks failed for {expected_emo}: {checks}")
            if expected_emo == "disgust":
                last_art = art

        assert last_art is not None
        dag_w = torch.tensor([[0.0, 0.8, 0.5], [0.0, 0.0, 0.7], [0.0, 0.0, 0.0]])
        cyclic_w = torch.tensor([[0.0, 0.9, 0.0], [0.9, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(notears_acyclicity(dag_w).item()), 0.0, places=5)
        self.assertGreater(float(notears_acyclicity(cyclic_w).item()), 0.5)

        layout = EvidenceTokenLayout.build(n_instruction_tokens=8)
        part = partition_sequence_tokens(layout, last_art.qta.serialize(), n_response_tokens=48)
        m_causal = build_token_causal_mask(part, last_art.motion_supported_aus, last_art.activated_aus)
        self.assertLess(float(m_causal[0, 0, part.layer_spans[4][0], part.layer_spans[1][0]].item()), -100.0)

        # Verify batched counterfactual pass & distinct anchor_conditional_replacement mode
        t_tot = part.total_length
        dummy_embeds = torch.randn(1, t_tot, 16)
        dummy_ids = torch.randint(1, 50, (1, t_tot))
        seen_batch_sizes = []

        def _mock_fwd(masks: torch.Tensor, embs: torch.Tensor) -> torch.Tensor:
            seen_batch_sizes.append(int(embs.shape[0]))
            return torch.einsum("btd,dv->btv", embs, torch.ones(16, 64) * 0.1) + masks.squeeze(1).mean(dim=-1, keepdim=True) * 1e-5

        _, d_zero = evaluate_counterfactual_drops(
            _mock_fwd, dummy_ids, part, m_causal, ["AU4", "AU10"], guide, "disgust",
            intervention="anchor_zeroing", inputs_embeds=dummy_embeds,
        )
        _, d_repl = evaluate_counterfactual_drops(
            _mock_fwd, dummy_ids, part, m_causal, ["AU4", "AU10"], guide, "disgust",
            intervention="anchor_conditional_replacement", inputs_embeds=dummy_embeds,
        )
        self.assertIn(3, seen_batch_sizes)  # 1 base + 2 path AUs in ONE single batched forward pass!
        self.assertEqual(set(d_zero.keys()), {"AU4", "AU10"})
        self.assertEqual(set(d_repl.keys()), {"AU4", "AU10"})

    def test_05_algorithm1_five_way_gradients_and_vlm_4d_hook(self) -> None:
        """Verify Algorithm 1 ENSURE clause (gradients reach all 5 modules) and VLM 4D mask hook."""
        cfg = load_config()
        # Isolate ONLY L_causal to prove Algorithm 1's gradient path reaches every module!
        cfg.sft.enable_lm_loss = False
        cfg.sft.enable_au_loss = False
        cfg.sft.enable_emo_loss = False
        cfg.sft.enable_flow_loss = False
        cfg.sft.enable_causal_loss = True
        cfg.hip.tau_auth = 0.99  # Ensure authenticity hinge [tau_auth - S_auth]_+ is active at init

        guide = MAUMGGuide(cfg.maumg)
        analyzer = ExpertDescriptionAnalyzer(cfg.evidence, guide)
        sample = MESample(
            "s_grad", "casme3", "sub01", "c01", 1, 5, 10, "disgust", "negative", aus=["AU4", "AU7", "AU10"]
        )
        roi_recs = [
            PhaseROIMotionRecord(
                "rise", 14, ROI_LABELS[INDEX_TO_ROI[14]], 270.0, "down", 0.60, "Moderate", 0.88, "High", False, 0.8, 0.85
            ),
            PhaseROIMotionRecord(
                "rise", 21, ROI_LABELS[INDEX_TO_ROI[21]], 92.0, "up", 0.32, "Moderate", 0.79, "High", False, 0.6, 0.79
            ),
        ]
        ecis_rec = MEECISBuilder(cfg, guide).build_record(sample, roi_recs)

        from scripts.sft_launcher import _record_to_sft_batch

        vlm_stub = _Strict2DVLMStub(hidden_size=32, vocab_size=2048)
        system = MERRLSFTSystem(cfg, guide, backbone_model=vlm_stub, llm_hidden_dim=32, vocab_size=2048)
        item = _record_to_sft_batch(
            ecis_rec, None, guide, analyzer, n_keyframes=4, feat_dim=cfg.evidence.feature_dim, max_seq_len=256, device="cpu"
        )
        loss_only_causal, _ = system.compute_sample_losses(item)
        loss_only_causal.backward()

        # Verify VLM outer 2D wrapper fallback injected the 4D mask inside self_attn!
        self.assertEqual(vlm_stub.self_attn.last_received_mask_ndim, 4)

        # Verify Algorithm 1 ENSURE: non-zero gradients in U_Q/U_K, projectors, ExpertGraph, ExpertDescription, and MLLM!
        for mod_name, module in (
            ("dag_adapter", system.dag_adapter),
            ("projector", system.projector),
            ("expert_graph", system.expert_graph),
            ("expert_desc", system.expert_desc),
            ("backbone_vlm", vlm_stub),
        ):
            grad_norm = sum(
                float(p.grad.abs().sum().item())
                for p in module.parameters()
                if p.grad is not None
            )
            self.assertGreater(
                grad_norm, 0.0, f"Algorithm 1 L_causal failed to propagate gradient to {mod_name}!"
            )

    def test_06_live_rollout_engine_proposition_a1_and_end_to_end_loso_launcher(self) -> None:
        """Verify MERRLPolicyRolloutEngine, Proposition A.1, and full end-to-end LOSO launcher."""
        import cv2
        import openpyxl
        from scripts.loso_launcher import main as loso_main

        cfg = load_config()
        guide = MAUMGGuide(cfg.maumg)

        for s in (0, 85, 100, 115, 200, 305, 320, 335, 600):
            w = scheduled_reward_weights(s, cfg.reward)
            self.assertAlmostEqual(sum(w.values()), 1.0, places=6)

        # Verify Proposition A.1 zero-sum and |A^{RP}| < 1
        rew_engine = VerifiableRewardEngine(cfg.reward, guide, gamma_leak=cfg.rpgpo.gamma_leak)
        art = HIPReasoner(cfg, guide).run_full(
            [PhaseROIMotionRecord("rise", 14, "Left Inner Eyebrow", 270.0, "down", 0.60, "Moderate", 0.88, "High", False, 0.8, 0.85),
             PhaseROIMotionRecord("rise", 7, "Left Upper Eyelid (Outer)", 270.0, "down", 0.38, "Moderate", 0.82, "High", False, 0.6, 0.82),
             PhaseROIMotionRecord("rise", 21, "Upper Lip (Left)", 92.0, "up", 0.32, "Moderate", 0.79, "High", False, 0.6, 0.79)]
        )
        good_txt = art.qta.serialize()
        bad_txt = good_txt.replace('"emotion":"disgust"', '"emotion":"fear"')
        grp_eval = rew_engine.evaluate_group(
            [good_txt, bad_txt, bad_txt, good_txt], "disgust", ["AU4", "AU7", "AU10"], {"AU4", "AU7", "AU10"}, step=350
        )
        for bd in grp_eval.breakdowns:
            self.assertAlmostEqual(sum(bd.stage_rewards_raw), bd.total_reward, places=4)

        trajs = [
            RolloutTrajectory(
                "g1", good_txt if i in (0, 3) else bad_txt, [1, 2, 3, 4, 5, 6],
                torch.full((6,), -0.7 - 0.05 * i), torch.full((6,), -0.8), bd, "disgust"
            )
            for i, bd in enumerate(grp_eval.breakdowns)
        ]
        _, _, adv = compute_stage_preference_advantages(trajs, beta_pref=0.1)
        for l_idx in range(6):
            self.assertAlmostEqual(float(adv[:, l_idx].sum()), 0.0, places=10)
            self.assertTrue(np.all(np.abs(adv[:, l_idx]) < 1.0))

        # End-to-end LOSO launcher execution on a temporary synthetic benchmark with SAMM-style
        # 13-row preamble Excel header + '/' Apex cell + real on-the-fly optical flow + SFT + RPGPO + CGPR!
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            ds_root = tmp / "raw_data"
            flow_root = tmp / "flows"
            out_dir = tmp / "loso_run"

            # Create synthetic frames for 2 subjects (sub01, sub02)
            for subj, clip_name, shift_y in (("01", "EP01_01", -2), ("02", "EP02_01", 2)):
                cdir = ds_root / f"sub{subj}" / clip_name
                cdir.mkdir(parents=True, exist_ok=True)
                base_img = np.full((64, 64, 3), 120, dtype=np.uint8)
                cv2.circle(base_img, (32, 32), 14, (220, 200, 180), -1)
                apex_img = np.roll(base_img, shift_y, axis=0)
                cv2.imwrite(str(cdir / "reg_img1.jpg"), base_img)
                cv2.imwrite(str(cdir / "reg_img2.jpg"), apex_img)
                cv2.imwrite(str(cdir / "reg_img3.jpg"), base_img)

            # Create Excel file with 5 title/preamble rows above actual column headers and '/' Apex
            xlsx_path = ds_root / "labels.xlsx"
            wb = openpyxl.Workbook()
            ws = wb.active
            for i in range(5):
                ws.append([f"Title Preamble Row {i}"])
            ws.append(["Subject", "Filename", "OnsetFrame", "ApexFrame", "OffsetFrame", "Action Units", "Estimated Emotion"])
            ws.append(["01", "EP01_01", 1, "/", 3, "12+6", "happiness"])
            ws.append(["02", "EP02_01", 1, 2, 3, "4+7+10", "disgust"])
            wb.save(xlsx_path)

            yaml_path = tmp / "test_cfg.yaml"
            yaml_path.write_text(
                json.dumps(
                    {
                        "paths": {
                            "dataset_root": str(ds_root),
                            "flow_root": str(flow_root),
                            "dataset_frame_rel": {"casme2": ""},
                            "dataset_label_rel": {"casme2": "labels.xlsx"},
                        },
                        "evidence": {"n_keyframes": 3, "crop_size": 32, "flow_estimator": "farneback"},
                        "sft": {"epochs": 1, "grad_accum_steps": 1, "max_seq_length": 192},
                        "rpgpo": {"total_steps": 2, "group_size": 2, "prompts_per_batch": 1},
                        "cgpr": {"total_steps": 2, "pairs_per_batch": 1},
                    }
                ),
                encoding="utf-8",
            )

            rc = loso_main(
                [
                    "--config", str(yaml_path),
                    "--protocol", "loso",
                    "--dataset", "casme2",
                    "--task-classes", "3class",
                    "--dry-run",
                    "--max-folds", "1",
                    "--output", str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            pooled_file = out_dir / "pooled_metrics.json"
            self.assertTrue(pooled_file.is_file())
            pooled = json.loads(pooled_file.read_text(encoding="utf-8"))
            self.assertEqual(pooled["n_folds"], 1)
            self.assertIn("mer", pooled)

            # Verify trained checkpoint loading into MERRLPipeline + CLI `run --checkpoint`, `fit-maumg`, and `eval`
            fold01_dir = out_dir / "folds" / "01"
            clip_test_dir = ds_root / "sub01" / "EP01_01"
            run_out_json = tmp / "single_clip_out.json"
            self.assertEqual(
                cli_main(
                    [
                        "run",
                        "--clip", str(clip_test_dir),
                        "--dataset", "casme2",
                        "--checkpoint", str(fold01_dir / "rl_aligned"),
                        "--sft-checkpoint", str(fold01_dir / "sft"),
                        "--dry-run",
                        "--output", str(run_out_json),
                    ]
                ),
                0,
            )
            single_res = json.loads(run_out_json.read_text(encoding="utf-8"))
            self.assertIn("qta_output", single_res)

            maumg_out = tmp / "fitted_maumg.json"
            self.assertEqual(
                cli_main(
                    [
                        "fit-maumg",
                        "--ecis-jsonl", str(fold01_dir / "train_ecis.jsonl"),
                        "--output", str(maumg_out),
                    ]
                ),
                0,
            )
            self.assertTrue(maumg_out.is_file())

            pred_jsonl = tmp / "preds.jsonl"
            pred_jsonl.write_text(
                json.dumps(
                    {
                        "fine_label": "disgust",
                        "gt_aus": ["AU4", "AU7", "AU10"],
                        "qta_output": good_txt,
                        "reference_text": good_txt,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            eval_out = tmp / "eval_out.json"
            self.assertEqual(
                cli_main(["eval", "--predictions", str(pred_jsonl), "--output", str(eval_out)]),
                0,
            )
            eval_report = json.loads(eval_out.read_text(encoding="utf-8"))
            self.assertEqual(eval_report["mer"]["ACC"], 1.0)
            self.assertEqual(eval_report["au_detection_12core"]["per_au_UF1"]["AU4"], 1.0)

        # CLI & extra diagnostic functions check
        self.assertEqual(parse_au_annotation("4+7+R12"), ["AU4", "AU7", "AU12R"])
        self.assertEqual(int(core_12_au_vector(["AU4", "AU12R"]).sum()), 2)
        self.assertEqual(int(all_19_au_vector(["AU4", "AU24"]).sum()), 2)
        self.assertGreater(abs(cohens_d([0.31, 0.32, 0.30], [0.05, 0.06, 0.04])), 2.0)
        corrs = emotion_conditioned_au_correlations(
            ["disgust", "disgust", "disgust"], [["AU4", "AU7"], ["AU4", "AU7"], ["AU4"]]
        )
        self.assertEqual(corrs["disgust"].shape, (12, 12))
        self.assertEqual(resolve_model_spec("Qwen3-VL-8B").model_id, "Qwen3-VL-8B")
        self.assertEqual(resolve_model_spec("Qwen3-VL-8B").hf_repo, "Qwen/Qwen3-VL-8B-Instruct")
        self.assertEqual(load_config().llm.backbone, "Qwen3-VL-8B")
        self.assertEqual(load_config().sft.backbone, "Qwen3-VL-8B")

    def test_07_qwen3_vl_8b_vlm_4d_mask_hook_and_bf16_safety(self) -> None:
        """Verify Qwen3-VL-8B-style VLM wrapper receives exact bfloat16 4D M_causal in decoder self_attn only."""

        class _DummyAttn(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.last_mask = None

            def forward(self, hidden_states: torch.Tensor, attention_mask=None) -> torch.Tensor:
                self.last_mask = attention_mask
                if attention_mask is not None:
                    assert attention_mask.dtype == hidden_states.dtype, (
                        f"Dtype mismatch: mask={attention_mask.dtype} vs hidden={hidden_states.dtype}"
                    )
                return hidden_states

        class _DummyQwen3VLWrapper(torch.nn.Module):
            def __init__(self, d: int = 32, vocab: int = 128) -> None:
                super().__init__()
                self.config = type(
                    "Cfg",
                    (),
                    {"text_config": type("TxtCfg", (), {"hidden_size": d, "vocab_size": vocab})()},
                )()
                self.embed = torch.nn.Embedding(vocab, d)
                self.visual = torch.nn.ModuleDict({"attn": _DummyAttn()})
                self.language_model = torch.nn.ModuleDict({"self_attn": _DummyAttn()})
                self.lm_head = torch.nn.Linear(d, vocab, bias=False)

            def get_input_embeddings(self) -> torch.nn.Module:
                return self.embed

            def forward(
                self,
                inputs_embeds: torch.Tensor,
                attention_mask: torch.Tensor,
                use_cache: bool = False,
                output_hidden_states: bool = False,
            ):
                if attention_mask.ndim != 2:
                    raise IndexError("Qwen3-VL M-RoPE expects 2D [B, T] attention_mask at outer forward")
                # Vision branch (`visual.attn`) must NOT receive text 4D mask
                _ = self.visual["attn"](inputs_embeds, attention_mask=None)
                # SDPA all-ones 2D mask shortcut passes attention_mask=None into decoder self_attn
                h = self.language_model["self_attn"](inputs_embeds, attention_mask=None)
                logits = self.lm_head(h)
                return type(
                    "Out",
                    (),
                    {"logits": logits, "hidden_states": (inputs_embeds, h) if output_hidden_states else None},
                )()

        cfg = load_config()
        vlm = _DummyQwen3VLWrapper(d=32, vocab=128).to(torch.bfloat16)
        sys_vlm = MERRLSFTSystem(cfg, MAUMGGuide(cfg.maumg), backbone_model=vlm)
        self.assertEqual(sys_vlm.llm_hidden_dim, 32)

        emb = torch.randn(2, 10, 32, dtype=torch.bfloat16)
        mask4d = torch.triu(torch.full((10, 10), -1e4), diagonal=1).view(1, 1, 10, 10)
        logits, last_h = sys_vlm.forward_mllm_with_mask(emb, mask4d, return_hidden_states=True)
        self.assertEqual(tuple(logits.shape), (2, 10, 128))
        self.assertEqual(tuple(last_h.shape), (2, 10, 32))
        self.assertIsNone(vlm.visual["attn"].last_mask)
        self.assertIsNotNone(vlm.language_model["self_attn"].last_mask)
        self.assertEqual(vlm.language_model["self_attn"].last_mask.dtype, torch.bfloat16)
        self.assertEqual(tuple(vlm.language_model["self_attn"].last_mask.shape), (2, 1, 10, 10))


if __name__ == "__main__":
    unittest.main()
