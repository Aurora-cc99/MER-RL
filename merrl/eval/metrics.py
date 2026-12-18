from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..knowledge.au_anatomy import CORE_12_AUS, canonical_au_code


def _check_pair_counts(actual: Sequence[Any], predicted: Sequence[Any]) -> None:
    if len(actual) != len(predicted):
        raise ValueError(f"Expected {len(actual)} predictions, got {len(predicted)}.")


def _macro_f1(scores: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    mean = math.fsum(scores.values()) / len(scores) if scores else 0.0
    return round(mean, 4), {label: round(score, 4) for label, score in scores.items()}


def accuracy_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    _check_pair_counts(y_true, y_pred)
    if not len(y_true):
        return 0.0
    hits = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return round(float(hits) / float(len(y_true)), 4)


def unweighted_average_recall(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    eps: float = 1e-12,
) -> float:
    _check_pair_counts(y_true, y_pred)
    classes = list(labels) if labels is not None else sorted(set(y_true))
    if not classes:
        return 0.0
    recalls: List[float] = []
    for cls in classes:
        n_k = sum(1 for t in y_true if t == cls)
        tp_k = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        recalls.append(float(tp_k) / (float(n_k) + eps))
    return round(float(np.mean(recalls)), 4)


def unweighted_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
) -> Tuple[float, Dict[str, float]]:
    _check_pair_counts(y_true, y_pred)
    classes = list(labels) if labels is not None else sorted(set(y_true))
    if not classes:
        return 0.0, {}
    per_class: Dict[str, float] = {}
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        per_class[cls] = 2.0 * tp / denom if denom else 0.0
    return _macro_f1(per_class)


def core_12_au_uf1(
    au_true: Sequence[Sequence[str]],
    au_pred: Sequence[Sequence[str]],
    core_aus: Sequence[str] = CORE_12_AUS,
) -> Tuple[float, Dict[str, float]]:
    _check_pair_counts(au_true, au_pred)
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
        per_au[au] = 2.0 * tp / denom if denom else 0.0
    return _macro_f1(per_au)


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
        if w == 0:
            continue
        if not clipped:
            return 0.0
        p_n = clipped / total_c
        log_sum += float(w) * math.log(p_n)

    l_can = float(len(cand_toks))
    l_ref = float(len(ref_toks))
    bp_log = min(1.0 - l_ref / max(l_can, 1.0), 0.0)
    return round(float(math.exp(bp_log + log_sum)), 4)


def rouge_1_recall(candidate: str, reference: str) -> float:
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
    _check_pair_counts(emotions, activated_au_sets)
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
    _check_pair_counts(au_true, au_pred)
    _check_pair_counts(reference_texts, candidate_texts)
    _check_pair_counts(y_true_coarse, y_pred_coarse)
    acc = accuracy_score(y_true, y_pred)
    uar = unweighted_average_recall(y_true, y_pred)
    uf1, per_class_f1 = unweighted_f1(y_true, y_pred)

    au_avg, au_per_cat = core_12_au_uf1(au_true, au_pred) if len(au_true) else (0.0, {})

    if len(candidate_texts):
        bleus = [bleu_score(c, r) for c, r in zip(candidate_texts, reference_texts)]
        r1s = [rouge_1_recall(c, r) for c, r in zip(candidate_texts, reference_texts)]
        rls = [rouge_l_f1(c, r) for c, r in zip(candidate_texts, reference_texts)]
        mean_bleu = round(float(np.mean(bleus)), 4)
        mean_r1 = round(float(np.mean(r1s)), 4)
        mean_rl = round(float(np.mean(rls)), 4)
    else:
        mean_bleu, mean_r1, mean_rl = 0.0, 0.0, 0.0

    if len(y_true_coarse):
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
