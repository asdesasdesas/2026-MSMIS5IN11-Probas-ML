from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DT_EARLY, DT_LATE, DT_OPTIMAL, MAX_U_TP, MIN_U_FN, U_FP, U_TN


def compute_prediction_utility(labels, predictions, dt_early=DT_EARLY, dt_optimal=DT_OPTIMAL,
                               dt_late=DT_LATE, max_u_tp=MAX_U_TP, min_u_fn=MIN_U_FN,
                               u_fp=U_FP, u_tn=U_TN) -> float:
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.ndim != 1 or labels.shape != predictions.shape or not len(labels) or not np.isin(labels, [0,1]).all() or not np.isin(predictions, [0,1]).all():
        raise ValueError("Labels et prédictions binaires de même longueur requis")
    if np.any(labels):
        is_septic = True
        t_sepsis = int(np.argmax(labels)) - dt_optimal
    else:
        is_septic = False
        t_sepsis = float("inf")
    n = len(labels)
    m_1 = float(max_u_tp) / float(dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = float(-max_u_tp) / float(dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = float(min_u_fn) / float(dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal
    u = np.zeros(n)
    for t in range(n):
        if t <= t_sepsis + dt_late:
            if is_septic and predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                elif t <= t_sepsis + dt_late:
                    u[t] = m_2 * (t - t_sepsis) + b_2
            elif (not is_septic) and predictions[t]:
                u[t] = u_fp
            elif is_septic and (not predictions[t]):
                if t >= t_sepsis + dt_optimal:
                    u[t] = m_3 * (t - t_sepsis) + b_3
            elif (not is_septic) and (not predictions[t]):
                u[t] = u_tn
    return float(np.sum(u))


@dataclass
class UtilityContext:
    patient_id: np.ndarray
    labels: np.ndarray
    t: np.ndarray
    onset: np.ndarray
    u_pos: np.ndarray
    u_neg: np.ndarray
    u_best: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    patient_index: np.ndarray

    @classmethod
    def build(cls, patient_id, labels, dt_early=DT_EARLY, dt_optimal=DT_OPTIMAL, dt_late=DT_LATE,
              max_u_tp=MAX_U_TP, min_u_fn=MIN_U_FN, u_fp=U_FP, u_tn=U_TN) -> "UtilityContext":
        pid = np.asarray(patient_id)
        lab = np.asarray(labels).astype(int)
        n = len(pid)
        if n == 0 or len(lab) != n or not np.isin(labels, [0, 1]).all():
            raise ValueError("Contexte vide ou labels invalides")
        if np.count_nonzero(np.r_[True, pid[1:] != pid[:-1]]) != len(np.unique(pid)):
            raise ValueError("Séjours non contigus")
        change = np.ones(n, dtype=bool)
        change[1:] = pid[1:] != pid[:-1]
        starts = np.flatnonzero(change)
        ends = np.r_[starts[1:], n]
        pidx = np.cumsum(change) - 1
        t = np.arange(n) - starts[pidx]
        big = 10 ** 9
        first = np.minimum.reduceat(np.where(lab > 0, t, big), starts)[pidx]
        septic = first < big
        onset = np.where(septic, first - dt_optimal, np.inf)
        rel = np.where(septic, t - onset, 0.0)

        m1 = max_u_tp / (dt_optimal - dt_early)
        b1 = -m1 * dt_early
        m2 = -max_u_tp / (dt_late - dt_optimal)
        b2 = -m2 * dt_late
        m3 = min_u_fn / (dt_late - dt_optimal)
        b3 = -m3 * dt_optimal

        u_pos = np.full(n, u_fp, dtype=float)
        u_neg = np.full(n, u_tn, dtype=float)
        early = septic & (rel <= dt_optimal)
        mid = septic & (rel > dt_optimal) & (rel <= dt_late)
        late = septic & (rel > dt_late)
        u_pos[early] = np.maximum(m1 * rel[early] + b1, u_fp)
        u_pos[mid] = m2 * rel[mid] + b2
        u_pos[late] = 0.0
        u_neg[late] = 0.0
        fn = septic & (rel >= dt_optimal) & (rel <= dt_late)
        u_neg[fn] = m3 * rel[fn] + b3
        best_window = septic & (rel >= dt_early) & (rel <= dt_late)
        u_best = np.where(best_window, u_pos, u_neg)
        return cls(pid, lab, t, onset, u_pos, u_neg, u_best, starts, ends, pidx)

    @property
    def u_inaction(self) -> float:
        return float(self.u_neg.sum())

    @property
    def u_optimal(self) -> float:
        return float(self.u_best.sum())

    def raw_utility(self, preds) -> float:
        p = np.asarray(preds)
        if p.shape != self.labels.shape or not np.isin(p, [0, 1]).all():
            raise ValueError("Prédictions binaires alignées requises")
        return float(np.where(p.astype(bool), self.u_pos, self.u_neg).sum())

    def normalized_utility(self, preds) -> float:
        den = self.u_optimal - self.u_inaction
        return (self.raw_utility(preds) - self.u_inaction) / den if den != 0 else float("nan")

    def gain(self) -> np.ndarray:
        return self.u_pos - self.u_neg

    def sweep(self, scores, score_upper_bound=4.0) -> tuple[np.ndarray, np.ndarray]:
        s = np.asarray(scores, dtype=float)
        if s.shape != self.labels.shape or not np.isfinite(s).all():
            raise ValueError("Scores finis et alignés requis")
        order = np.argsort(-s, kind="stable")
        ss = s[order]
        cum = np.cumsum(self.gain()[order])
        ends = np.ones(len(ss), dtype=bool)
        ends[:-1] = ss[1:] != ss[:-1]
        den = self.u_optimal - self.u_inaction
        if not len(s) or not np.isfinite(s).all():
            raise ValueError("Scores vides ou non finis")
        if den <= 0:
            raise ValueError("Utilité indéfinie : aucun gain optimal dans cet ensemble")
        return np.r_[np.nextafter(max(score_upper_bound, ss[0]), np.inf), ss[ends]], np.r_[0., cum[ends] / den]

    def best_threshold(self, scores, score_upper_bound=4.0) -> tuple[float, float]:
        thr, util = self.sweep(scores, score_upper_bound)
        k = int(np.argmax(util))
        return float(thr[k]), float(util[k])