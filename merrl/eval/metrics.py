"""Exact pooled MEGC recognition, 12-AU detection, and ME-VQA generation metrics.

Implements Section V-B (Eqs. 22-23) and Supplementary Appendix B.5 (Eq. B.3):
  - Recognition: ACC, UAR, and UF1 over pooled test folds (Eq. B.3)
  - AU Detection: Category-wise binary F1_a and unweighted average UF1 over the
    12 core AUs (AU1, AU2, AU4, AU5, AU6, AU7, AU9, AU10, AU12, AU14, AU15, AU17)
  - Text Generation (ME-VQA): BLEU (Eq. 22), ROUGE-1 recall (Eq. 23), and ROUGE-L
    harmonic mean of LCS precision and recall
  - Qualitative / Control Diagnostics: Cohen's d for counterfactual controls (Table A.3),
    emotion-conditioned AU correlation matrices (Fig. 9), and 4-level task summary (Fig. 10).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..knowledge.au_anatomy import ALL_19_AUS, CORE_12_AUS, canonical_au_code


def accuracy_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Pooled recognition accuracy ACC = (1 / N_test) sum_k TP_k (Eq. B.3)."""
    if not y_true:
        return 0.0
    hits = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return round(float(hits) / float(len(y_true)), 4)


def unweighted_average_recall(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    eps: float = 1e-12,
) -> float:
    """Unweighted Average Recall UAR = (1 / N_cls) sum_k TP_k / (n_k + eps) (Eq. B.3)."""
    classes = list(labels) if labels is not None else sorted({t for t in y_true})
    supported = [c for c in classes if any(t == c for t in y_true)]
    if not supported:
        return 0.0
    recalls: List[float] = []
    for cls in supported:
        n_k = sum(1 for t in y_true if t == cls)
        tp_k = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        recalls.append(float(tp_k) / (float(n_k) + eps))
    return round(float(np.mean(recalls)), 4)


def unweighted_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Unweighted F1 UF1 = (1 / N_cls) sum_k 2 TP_k / (2 TP_k + FP_k + FN_k) (Eq. B.3)."""
    classes = list(labels) if labels is not None else sorted({t for t in y_true})
    supported = [c for c in classes if any(t == c for t in y_true)]
    if not supported:
        return 0.0, {}
    per_class: Dict[str, float] = {}
    for cls in supported:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        per_class[cls] = round(2.0 * tp / float(denom), 4) if denom > 0 else 0.0
    uf1 = round(float(np.mean(list(per_class.values()))), 4)
    return uf1, per_class


def core_12_au_uf1(
    au_true: Sequence[Sequence[str]],
    au_pred: Sequence[Sequence[str]],
    core_aus: Sequence[str] = CORE_12_AUS,
) -> Tuple[float, Dict[str, float]]:
    """Category-wise binary F1_a and unweighted average UF1 over the 12 core AUs (Table II)."""
    norm_true = [
        {canonical_au_code(a) for a in seq if canonical_au_code(a)} for seq in au_true
    ]
    norm_pred = [
        {canonical_au_code(a) for a in seq if canonical_au_code(a)} for seq in au_pred
    ]
    per_au: Dict[str, float] = {}
    for au in core_aus:
        tp = sum(1 for t, p in zip(norm_true, norm_pred) if au in t and au in p)
        fp = sum(1 for t, p in zip(norm_true, norm_pred) if au not in t and au in p)
        fn = sum(1 for t, p in zip(norm_true, norm_pred) if au in t and au not in p)
        denom = 2 * tp + fp + fn
        per_au[au] = round(2.0 * tp / float(denom), 4) if denom > 0 else 0.0
    avg_uf1 = round(float(np.mean(list(per_au.values()))), 4) if per_au else 0.0
    return avg_uf1, per_au


def _ngram_counts(tokens: Sequence[str], n: int) -> Dict[Tuple[str, ...], int]:
    counts: Dict[Tuple[str, ...], int] = {}
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def bleu_score(
    candidate: str,
    reference: str,
    max_n: int = 4,
    weights: Optional[Sequence[float]] = None,
) -> float:
    """Exact BLEU formula of Main Eq. (22)."""
    cand_toks = (candidate or "").lower().split()
    ref_toks = (reference or "").lower().split()
    if not cand_toks or not ref_toks:
        return 0.0
    n_max = max(1, min(int(max_n), len(cand_toks), len(ref_toks)))
    w_n = list(weights) if weights is not None else [1.0 / n_max] * n_max

    log_sum = 0.0
    for n, w in zip(range(1, n_max + 1), w_n):
        c_grams = _ngram_counts(cand_toks, n)
        r_grams = _ngram_counts(ref_toks, n)
        total_c = sum(c_grams.values())
        clipped = sum(min(cnt, r_grams.get(g, 0)) for g, cnt in c_grams.items())
        # Add-epsilon smoothing prevents -inf on sparse short ME descriptions
        p_n = max(clipped, 1e-9) / max(1, total_c)
        log_sum += float(w) * math.log(p_n)

    l_can = float(len(cand_toks))
    l_ref = float(len(ref_toks))
    bp_log = min(1.0 - l_ref / max(l_can, 1.0), 0.0)
    return round(float(math.exp(bp_log + log_sum)), 4)


def rouge_1_recall(candidate: str, reference: str) -> float:
    """Exact ROUGE-1 unigram recall formula of Main Eq. (23)."""
    cand_toks = (candidate or "").lower().split()
    ref_toks = (reference or "").lower().split()
    if not ref_toks:
        return 0.0
    c_counts = _ngram_counts(cand_toks, 1)
    r_counts = _ngram_counts(ref_toks, 1)
    overlap = sum(min(c_counts.get(u, 0), cnt) for u, cnt in r_counts.items())
    denom = sum(r_counts.values())
    return round(float(overlap) / float(max(1, denom)), 4)


def rouge_l_f1(candidate: str, reference: str) -> float:
    """Harmonic mean of LCS precision and recall (Section V-B)."""
    cand = (candidate or "").lower().split()
    ref = (reference or "").lower().split()
    if not cand or not ref:
        return 0.0
    m, n = len(cand), len(ref)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ci = cand[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        for j in range(1, n + 1):
            if ci == ref[j - 1]:
                row_cur[j] = row_prev[j - 1] + 1
            else:
                row_cur[j] = max(row_prev[j], row_cur[j - 1])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    prec = float(lcs) / float(m)
    rec = float(lcs) / float(n)
    return round((2.0 * prec * rec) / (prec + rec), 4)


def cohens_d(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """Pooled-variance Cohen's d effect size for counterfactual control experiments (Table A.3)."""
    if len(sample_a) < 2 or len(sample_b) < 2:
        return 0.0
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    va = float(a.var(ddof=1))
    vb = float(b.var(ddof=1))
    pooled_sd = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(1, len(a) + len(b) - 2))
    if pooled_sd <= 1e-12:
        return 0.0
    return round(float((a.mean() - b.mean()) / pooled_sd), 4)


def emotion_conditioned_au_correlations(
    emotions: Sequence[str],
    activated_au_sets: Sequence[Sequence[str]],
    au_vocab: Sequence[str] = CORE_12_AUS,
) -> Dict[str, np.ndarray]:
    """Compute emotion-conditioned AU co-activation correlation matrices (Fig. 9)."""
    k = len(au_vocab)
    idx_map = {au: i for i, au in enumerate(au_vocab)}
    by_emo: Dict[str, List[np.ndarray]] = {}

    for emo, aus in zip(emotions, activated_au_sets):
        vec = np.zeros(k, dtype=np.float64)
        for raw in aus:
            code = canonical_au_code(raw)
            if code in idx_map:
                vec[idx_map[code]] = 1.0
        by_emo.setdefault(emo, []).append(vec)

    matrices: Dict[str, np.ndarray] = {}
    for emo, rows in by_emo.items():
        if len(rows) < 2:
            matrices[emo] = np.zeros((k, k), dtype=np.float64)
            continue
        mat = np.stack(rows, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(mat, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        matrices[emo] = corr
    return matrices


def evaluate_full_merrl_suite(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    au_true: Sequence[Sequence[str]] = (),
    au_pred: Sequence[Sequence[str]] = (),
    candidate_texts: Sequence[str] = (),
    reference_texts: Sequence[str] = (),
    y_true_coarse: Sequence[str] = (),
    y_pred_coarse: Sequence[str] = (),
) -> Dict[str, Any]:
    """Compute complete MER + 12-AU + ME-VQA + 4-Level Hierarchical evaluation summary."""
    acc = accuracy_score(y_true, y_pred)
    uar = unweighted_average_recall(y_true, y_pred)
    uf1, per_class_f1 = unweighted_f1(y_true, y_pred)

    au_avg, au_per_cat = core_12_au_uf1(au_true, au_pred) if au_true else (0.0, {})

    if candidate_texts and reference_texts:
        bleus = [bleu_score(c, r) for c, r in zip(candidate_texts, reference_texts)]
        r1s = [rouge_1_recall(c, r) for c, r in zip(candidate_texts, reference_texts)]
        rls = [rouge_l_f1(c, r) for c, r in zip(candidate_texts, reference_texts)]
        mean_bleu = round(float(np.mean(bleus)), 4)
        mean_r1 = round(float(np.mean(r1s)), 4)
        mean_rl = round(float(np.mean(rls)), 4)
    else:
        mean_bleu, mean_r1, mean_rl = 0.0, 0.0, 0.0

    if y_true_coarse and y_pred_coarse:
        coarse_uf1, _ = unweighted_f1(y_true_coarse, y_pred_coarse)
        coarse_uar = unweighted_average_recall(y_true_coarse, y_pred_coarse)
        coarse_acc = accuracy_score(y_true_coarse, y_pred_coarse)
    else:
        coarse_uf1, coarse_uar, coarse_acc = uf1, uar, acc

    return {
        "mer": {
            "UF1": uf1,
            "UAR": uar,
            "ACC": acc,
            "per_class_f1": per_class_f1,
        },
        "au_detection_12core": {
            "avg_UF1": au_avg,
            "per_au_UF1": au_per_cat,
        },
        "me_vqa": {
            "BLEU": mean_bleu,
            "ROUGE-1": mean_r1,
            "ROUGE-L": mean_rl,
        },
        "hierarchical_task_levels": {
            "Level1_coarse_MER_UF1": coarse_uf1,
            "Level1_coarse_MER_UAR": coarse_uar,
            "Level1_coarse_MER_ACC": coarse_acc,
            "Level2_fine_MER_UF1": uf1,
            "Level3_12AU_UF1": au_avg,
            "Level4_ME_VQA_ROUGE_L": mean_rl,
        },
    }


__all__ = [
    "accuracy_score",
    "unweighted_average_recall",
    "unweighted_f1",
    "core_12_au_uf1",
    "bleu_score",
    "rouge_1_recall",
    "rouge_l_f1",
    "cohens_d",
    "emotion_conditioned_au_correlations",
    "evaluate_full_merrl_suite",
]
