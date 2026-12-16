"""Strict Fold-Isolated Protocol Orchestrator (LOSO, LODO, Unseen, DFME Cross-Domain).

Enforces the strict fold isolation specification of Supplementary Section B.3:
  - Held-out test subjects/datasets (and DFME-Test-A/B) NEVER enter MAUMG prior
    estimation, ME-ECIS SFT target construction, RPGPO rollouts, or CGPR pair mining.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..config import MERRLConfig
from ..data.datasets import normalize_emotion_for_protocol
from ..knowledge.maumg import MAUMGGuide
from ..schemas import MESample, PhaseROIMotionRecord, QTAResponse

LOGGER = logging.getLogger(__name__)


@dataclass
class FoldRunSummary:
    """Per-fold predictions, references, and diagnostics for pooled MEGC evaluation."""

    fold_name: str
    n_train: int
    n_test: int
    y_true_fine: List[str] = field(default_factory=list)
    y_pred_fine: List[str] = field(default_factory=list)
    y_true_coarse: List[str] = field(default_factory=list)
    y_pred_coarse: List[str] = field(default_factory=list)
    au_true: List[List[str]] = field(default_factory=list)
    au_pred: List[List[str]] = field(default_factory=list)
    ref_texts: List[str] = field(default_factory=list)
    pred_texts: List[str] = field(default_factory=list)
    stage_metrics: Dict[str, Any] = field(default_factory=dict)


class ProtocolRunner:
    """Executes fold-isolated MAUMG estimation -> (SFT -> RPGPO -> CGPR) -> inference & pooled scoring."""

    def __init__(self, config: MERRLConfig) -> None:
        self.config = config

    @staticmethod
    def assert_strict_fold_isolation(
        train_samples: Sequence[MESample],
        test_samples: Sequence[MESample],
        fold_name: str,
    ) -> None:
        train_ids = {s.sample_id for s in train_samples}
        test_ids = {s.sample_id for s in test_samples}
        overlap = train_ids & test_ids
        if overlap:
            raise ValueError(
                f"Fold isolation violation in {fold_name}: {len(overlap)} sample(s) "
                f"overlap between train and test splits!"
            )

    def fit_fold_maumg(
        self,
        train_samples: Sequence[MESample],
        fold_name: str,
    ) -> MAUMGGuide:
        return MAUMGGuide.fit_from_fold(
            train_samples=train_samples,
            config=self.config.maumg,
            fold_name=fold_name,
        )

    def evaluate_fold_predictions(
        self,
        fold_name: str,
        train_samples: Sequence[MESample],
        test_samples: Sequence[MESample],
        maumg: MAUMGGuide,
        predict_fn: Callable[[MESample, MAUMGGuide], QTAResponse],
        reference_motion_fn: Optional[Callable[[MESample], Sequence[PhaseROIMotionRecord]]] = None,
        benchmark: str = "casme3",
        task_classes: str = "3class",
    ) -> FoldRunSummary:
        """Run inference on held-out test_samples and collect predictions for pooled scoring."""
        from ..hip.layers import HIPReasoner

        self.assert_strict_fold_isolation(train_samples, test_samples, fold_name)
        summary = FoldRunSummary(
            fold_name=fold_name,
            n_train=len(train_samples),
            n_test=len(test_samples),
        )
        ref_reasoner = HIPReasoner(self.config, maumg)

        for sample in test_samples:
            pred_qta = predict_fn(sample, maumg)
            pred_fine = pred_qta.predicted_emotion
            pred_coarse = maumg.coarse_of(pred_fine)

            true_fine = normalize_emotion_for_protocol(
                sample.fine_label, sample.coarse_label, benchmark, task_classes
            )
            mapped_pred = normalize_emotion_for_protocol(
                pred_fine, pred_coarse, benchmark, task_classes
            )

            summary.y_true_fine.append(true_fine)
            summary.y_pred_fine.append(mapped_pred)
            summary.y_true_coarse.append(sample.coarse_label or maumg.coarse_of(sample.fine_label))
            summary.y_pred_coarse.append(pred_coarse)
            summary.au_true.append(list(sample.aus))
            summary.au_pred.append(pred_qta.activated_aus)

            summary.pred_texts.append(
                pred_qta.anatomical_description or pred_qta.serialize()
            )
            if reference_motion_fn is not None:
                ref_qta = ref_reasoner.synthesize_chain(
                    reference_motion_fn(sample),
                    gt_emotion=sample.fine_label,
                    gt_aus=sample.aus,
                )
                summary.ref_texts.append(
                    ref_qta.anatomical_description or ref_qta.serialize()
                )
            else:
                summary.ref_texts.append(
                    f"Micro-expression {sample.fine_label} supported by {', '.join(sample.aus) or 'subtle facial motion'}."
                )

        return summary

    @staticmethod
    def pool_fold_summaries(
        folds: Sequence[FoldRunSummary],
        output_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Pool predictions across all LOSO/LODO folds and compute exact MEGC metrics."""
        from ..eval.metrics import evaluate_full_merrl_suite

        y_true_f: List[str] = []
        y_pred_f: List[str] = []
        y_true_c: List[str] = []
        y_pred_c: List[str] = []
        au_t: List[List[str]] = []
        au_p: List[List[str]] = []
        ref_txt: List[str] = []
        pred_txt: List[str] = []

        for f in folds:
            y_true_f.extend(f.y_true_fine)
            y_pred_f.extend(f.y_pred_fine)
            y_true_c.extend(f.y_true_coarse)
            y_pred_c.extend(f.y_pred_coarse)
            au_t.extend(f.au_true)
            au_p.extend(f.au_pred)
            ref_txt.extend(f.ref_texts)
            pred_txt.extend(f.pred_texts)

        report = evaluate_full_merrl_suite(
            y_true=y_true_f,
            y_pred=y_pred_f,
            au_true=au_t,
            au_pred=au_p,
            candidate_texts=pred_txt,
            reference_texts=ref_txt,
            y_true_coarse=y_true_c,
            y_pred_coarse=y_pred_c,
        )
        report["n_folds"] = len(folds)
        report["n_pooled_test_samples"] = len(y_true_f)

        if output_path is not None:
            import json

            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return report


__all__ = ["FoldRunSummary", "ProtocolRunner"]
