"""Stage 1: Cost-Aware Lightweight Flow Feature Extraction & Order-Preserving Top-K Filter.

Implements:
  - Anti-shortcut behavioral flow feature extraction (strictly excluding IP/port/TTL capture
    shortcuts to align fairly with Tracegram M0's zero_out_packet protocol).
  - Conditional computation of ONLY selected features up to packet depth `n`, with exact
    wall-clock timing (time.perf_counter_ns).
  - Lightweight flow suspiciousness scorer (Decision Tree / Random Forest) trained strictly
    under weak trace-level MIL labels.
  - Order-preserving Top-K selection returning both kept flows and Stage-1 risk/timing context
    (eliminating Top-K selection bias in Stage-2 cross-flow aggregation).
"""

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data_loader import FlowRecord, TraceRecord

# 18 pure behavioral flow features strictly within CATO's 67-feature schema
# (excludes s_port/d_port/s_ttl_* environment shortcuts to match Tracegram M0 zero_out_packet)
CANDIDATE_FLOW_FEATURES: List[str] = [
    "dur",
    "proto",
    "s_load",
    "d_load",
    "s_pkt_cnt",
    "d_pkt_cnt",
    "s_bytes_sum",
    "d_bytes_sum",
    "s_bytes_mean",
    "d_bytes_mean",
    "s_bytes_max",
    "s_bytes_std",
    "s_iat_mean",
    "d_iat_mean",
    "syn_cnt",
    "ack_cnt",
    "psh_cnt",
    "rst_cnt",
]


def extract_flow_features_conditional(
    flow: FlowRecord, feature_set: Sequence[str], pkt_depth: int
) -> List[float]:
    """Conditionally compute ONLY the selected behavioral features up to `pkt_depth` packets."""
    sub = flow.pkts[:pkt_depth]
    if not sub:
        return [0.0] * len(feature_set)

    fset = set(feature_set)
    need_time = bool(fset & {"dur", "s_load", "d_load", "s_iat_mean", "d_iat_mean"})
    need_s_bytes = bool(fset & {"s_load", "s_bytes_sum", "s_bytes_mean", "s_bytes_max", "s_bytes_std"})
    need_s_std = "s_bytes_std" in fset
    need_d_bytes = bool(fset & {"d_load", "d_bytes_sum", "d_bytes_mean"})
    need_flags = bool(fset & {"syn_cnt", "ack_cnt", "psh_cnt", "rst_cnt"})

    first = sub[0]
    proto = first[3]

    s_pkt = d_pkt = 0
    s_bytes = d_bytes = 0
    s_bytes_sq = 0
    s_bytes_max = 0
    syn_cnt = ack_cnt = psh_cnt = rst_cnt = 0
    last_s_ts = None
    last_d_ts = None
    s_iat_sum = 0.0
    s_iat_n = 0
    d_iat_sum = 0.0
    d_iat_n = 0
    t0 = first[0]
    t_last = first[0]

    for p in sub:
        ts, plen, is_src, _, _, _, _ttl, _win, flags = p
        if need_time:
            t_last = ts
        if is_src:
            s_pkt += 1
            if need_s_bytes:
                s_bytes += plen
                if plen > s_bytes_max:
                    s_bytes_max = plen
                if need_s_std:
                    s_bytes_sq += plen * plen
            if need_time:
                if last_s_ts is not None:
                    s_iat_sum += ts - last_s_ts
                    s_iat_n += 1
                last_s_ts = ts
        else:
            d_pkt += 1
            if need_d_bytes:
                d_bytes += plen
            if need_time:
                if last_d_ts is not None:
                    d_iat_sum += ts - last_d_ts
                    d_iat_n += 1
                last_d_ts = ts
        if need_flags and proto == 6:
            if flags & 0x02:
                syn_cnt += 1
            if flags & 0x10:
                ack_cnt += 1
            if flags & 0x08:
                psh_cnt += 1
            if flags & 0x04:
                rst_cnt += 1

    dur = max(t_last - t0, 0.0) if need_time else 0.0
    s_mean = (s_bytes / s_pkt) if s_pkt > 0 else 0.0
    s_std = float(np.sqrt(max(0.0, (s_bytes_sq / s_pkt) - s_mean * s_mean))) if (need_s_std and s_pkt > 1) else 0.0

    vals = {
        "dur": dur,
        "proto": float(proto),
        "s_load": (s_bytes * 8.0 / dur) if dur > 1e-9 else 0.0,
        "d_load": (d_bytes * 8.0 / dur) if dur > 1e-9 else 0.0,
        "s_pkt_cnt": float(s_pkt),
        "d_pkt_cnt": float(d_pkt),
        "s_bytes_sum": float(s_bytes),
        "d_bytes_sum": float(d_bytes),
        "s_bytes_mean": s_mean,
        "d_bytes_mean": (d_bytes / d_pkt) if d_pkt > 0 else 0.0,
        "s_bytes_max": float(s_bytes_max),
        "s_bytes_std": s_std,
        "s_iat_mean": (s_iat_sum / s_iat_n) if s_iat_n > 0 else 0.0,
        "d_iat_mean": (d_iat_sum / d_iat_n) if d_iat_n > 0 else 0.0,
        "syn_cnt": float(syn_cnt),
        "ack_cnt": float(ack_cnt),
        "psh_cnt": float(psh_cnt),
        "rst_cnt": float(rst_cnt),
    }
    return [vals[f] for f in feature_set]


def compute_feature_mi(
    train_traces: List[TraceRecord],
    candidate_features: Sequence[str] = CANDIDATE_FLOW_FEATURES,
    pkt_depth: int = 20,
) -> Dict[str, float]:
    """Compute mutual information of candidate flow features against weak trace-level labels."""
    X_list, y_list = [], []
    for tr in train_traces:
        for fl in tr.flows:
            X_list.append(extract_flow_features_conditional(fl, candidate_features, pkt_depth))
            y_list.append(tr.label)
    X = np.asarray(X_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.int64)
    scores = mutual_info_classif(X, y, random_state=0)
    return {f: float(s) for f, s in zip(candidate_features, scores)}


def build_stage2_context(
    kept_flows: List[FlowRecord], kept_scores: np.ndarray, all_scores: np.ndarray
) -> np.ndarray:
    """Build 6D zero-overhead temporal & risk context per kept flow:
    [s_i, log1p(dt_prev), log1p(dt_next), frac_high_risk, mean_s, std_s].
    """
    n_all = max(len(all_scores), 1)
    mean_s = float(np.mean(all_scores)) if len(all_scores) > 0 else 0.0
    std_s = float(np.std(all_scores)) if len(all_scores) > 0 else 0.0
    frac_hi = float(np.sum(all_scores >= 0.55) / n_all) if len(all_scores) > 0 else 0.0
    k = len(kept_flows)
    ctx = np.zeros((k, 6), dtype=np.float32)
    for i, fl in enumerate(kept_flows):
        dt_prev = max(0.0, fl.start_ts - kept_flows[i - 1].start_ts) if i > 0 else 0.0
        dt_next = max(0.0, kept_flows[i + 1].start_ts - fl.start_ts) if i + 1 < k else 0.0
        ctx[i, 0] = float(kept_scores[i])
        ctx[i, 1] = float(np.log1p(min(dt_prev, 3600.0)))
        ctx[i, 2] = float(np.log1p(min(dt_next, 3600.0)))
        ctx[i, 3] = frac_hi
        ctx[i, 4] = mean_s
        ctx[i, 5] = std_s
    return ctx


class LightweightFlowFilter:
    """Stage-1 lightweight flow scorer and order-preserving Top-K selector."""

    def __init__(
        self,
        feature_set: Sequence[str],
        pkt_depth: int,
        model_type: str = "dt",
        max_depth: int = 8,
        random_state: int = 42,
    ):
        self.feature_set = list(feature_set)
        self.pkt_depth = int(pkt_depth)
        self.model_type = model_type
        if model_type == "rf":
            self.clf = RandomForestClassifier(
                n_estimators=12, max_depth=max_depth, min_samples_leaf=4, random_state=random_state, n_jobs=1
            )
        else:
            self.clf = DecisionTreeClassifier(
                max_depth=max_depth, min_samples_leaf=5, random_state=random_state
            )

        self.scaler = StandardScaler()

    def fit(self, train_traces: List[TraceRecord], use_weak_bag_labels: bool = True):
        X_list, y_list = [], []
        for tr in train_traces:
            for fl in tr.flows:
                X_list.append(extract_flow_features_conditional(fl, self.feature_set, self.pkt_depth))
                y_list.append(tr.label if use_weak_bag_labels else fl.is_malicious_flow)
        X = np.asarray(X_list, dtype=np.float64)
        y = np.asarray(y_list, dtype=np.int64)
        self.scaler.fit(X)
        self.clf.fit(X, y)
        return self

    def filter_trace(
        self, trace: TraceRecord, k_keep: int, preserve_order: bool = True
    ) -> Tuple[List[FlowRecord], List[int], np.ndarray, float, float, float]:
        """Score all flows in a trace and keep Top-K while returning Stage-2 context.

        Returns:
            kept_flows   : selected FlowRecords (in original arrival order if preserve_order=True)
            kept_indices : indices into trace.flows
            stage2_ctx   : [K, 6 + |F|] float32 array fusing 6D temporal/risk context +
                           standardized Stage-1 features already extracted (zero extra parsing cost)
            extract_ms   : Stage-1 feature extraction time (ms)
            score_ms     : Stage-1 lightweight scoring + Top-K selection time (ms)
            key_retention: fraction of ground-truth malicious flows retained (NaN if benign trace)
        """
        t0 = time.perf_counter_ns()
        X = np.asarray(
            [extract_flow_features_conditional(fl, self.feature_set, self.pkt_depth) for fl in trace.flows],
            dtype=np.float64,
        )
        t1 = time.perf_counter_ns()
        probs = self.clf.predict_proba(X)
        scores = probs[:, 1] if probs.shape[1] == 2 else np.zeros(len(trace.flows), dtype=np.float64)

        k_eff = min(int(k_keep), len(trace.flows))
        top_idx = np.argsort(-scores, kind="stable")[:k_eff].tolist()
        if preserve_order:
            top_idx.sort()
        kept_flows = [trace.flows[i] for i in top_idx]
        kept_scores = scores[top_idx]
        ctx_6d = build_stage2_context(kept_flows, kept_scores, scores)
        X_kept_scaled = np.clip(self.scaler.transform(X[top_idx]), -5.0, 5.0).astype(np.float32)
        stage2_ctx = np.concatenate([ctx_6d, X_kept_scaled], axis=1)
        t2 = time.perf_counter_ns()

        extract_ms = (t1 - t0) / 1e6
        score_ms = (t2 - t1) / 1e6

        total_mal = sum(fl.is_malicious_flow for fl in trace.flows)
        if total_mal > 0:
            kept_mal = sum(fl.is_malicious_flow for fl in kept_flows)
            key_retention = kept_mal / total_mal
        else:
            key_retention = float("nan")

        return kept_flows, top_idx, stage2_ctx, extract_ms, score_ms, key_retention

    def predict_trace_single_flow_baseline(
        self, trace: TraceRecord, prob_threshold: float = 0.5, min_alert_ratio: float = 0.15
    ) -> Tuple[int, float, float]:
        t0 = time.perf_counter_ns()
        X = np.asarray(
            [extract_flow_features_conditional(fl, self.feature_set, self.pkt_depth) for fl in trace.flows],
            dtype=np.float64,
        )
        t1 = time.perf_counter_ns()
        probs = self.clf.predict_proba(X)
        scores = probs[:, 1] if probs.shape[1] == 2 else np.zeros(len(trace.flows))
        alert_ratio = float(np.mean(scores >= prob_threshold))
        pred = 1 if alert_ratio >= min_alert_ratio else 0
        t2 = time.perf_counter_ns()
        return pred, (t1 - t0) / 1e6, (t2 - t1) / 1e6
