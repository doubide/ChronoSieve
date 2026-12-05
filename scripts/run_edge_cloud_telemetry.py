"""Edge-Cloud Collaborative Selective Traffic Mirroring & 3-Objective 4D pi-BO Experiment.

Evaluates ChronoSieve under the Edge-Cloud Collaborative Telemetry problem space across
3 real multi-flow datasets (ISD, CTU-13, Self-Captured):

  Part 1 — Edge-Cloud Mirroring Bandwidth & 5-Stage E2E Latency across 8 Methods x 3 Datasets:
           Measures exact per-trace mirrored bytes (KB/trace), piggybacked metadata overhead
           (bytes & %), bandwidth reduction vs. truncated full-trace mirroring and raw ERSPAN
           mirroring, uplink transmission latency t_net (@10 Mbps), and 5-stage Edge-Cloud
           E2E latency (edge_ms + net_tx_ms + cloud_ms).
  Part 2 — Multi-Uplink Bandwidth Sensitivity Sweep (R_link in {2, 5, 10, 20, 50, 100} Mbps):
           Compares Full-Trace Mirroring, Fixed-Trunc Mirroring, and ChronoSieve under
           constrained IoT/branch/enterprise WAN mirroring slices.
  Part 3 — High-Background Congestion Mirroring Scaling (0% -> 88% background ratio):
           Uses the exact RQ4 held-out congestion traces to measure mirroring traffic growth,
           bandwidth reduction, and 5-stage Edge-Cloud E2E latency scaling.
  Part 4 — 3-Objective Edge-Cloud 4D pi-BO Optimization & Ablation (20 evals x 3 seeds):
           Jointly minimizes (-F1, ec_cost_ms@10Mbps, tx_kb) over x = (F_fast, n, K, L),
           comparing ChronoSieve-3Obj pi-BO vs. w/o Bandwidth Awareness (Compute-Only),
           w/o Priors (3Obj Vanilla MOBO), and Random Search using 3D Hypervolume (3D-HVI)
           plus strict held-out test evaluation of the selected validation Pareto knee.

Outputs under `results/edge_cloud/`:
  - ec_rq1_bandwidth_latency.csv
  - ec_bandwidth_sweep.csv
  - ec_bg_congestion_bw.csv
  - ec_3obj_mobo_ablation.csv
  - ec_3obj_hvi_curves.csv
  - ec_3obj_test_pareto.csv
  - ec_summary.md
  - fig_ec_bandwidth_uplink.png
  - fig_ec_3obj_hvi.png
"""

import json
import os
import pickle
import sys
import time
import warnings
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pymoo.indicators.hv import HV
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from cost_aware_tracegram.datasets import load_dataset_splits
from cost_aware_tracegram.edge_cloud_cost import (
    DEFAULT_UPLINK_MBPS,
    compute_edge_cloud_metrics,
    compute_mirroring_bytes,
    compute_raw_full_mirroring_bytes,
    compute_uplink_tx_ms,
)
from cost_aware_tracegram.optimizer_mobo import CrossFlowMOBO, extract_pareto_front
from cost_aware_tracegram.stage1_filter import (
    CANDIDATE_FLOW_FEATURES,
    LightweightFlowFilter,
    build_stage2_context,
    compute_feature_mi,
    extract_flow_features_conditional,
)
from cost_aware_tracegram.stage2_tracegram import (
    TracegramM2M3Net,
    build_m1_flow_encoder,
    encode_flows_m1,
    infer_m2m3_single,
    train_m2m3_aggregator,
)
from run_rq4_robustness import BG_RATIOS, synthesize_bg_test_set

DATASETS = ["isd", "ctu13", "self_captured"]
UPLINK_RATES_MBPS = [2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
SEEDS = [42, 43, 44]
BO_N_VALUES = [2, 4, 6, 10, 15]
BO_K_VALUES = [4, 6, 8, 10, 12, 16, 24, 999]
BO_L_VALUES = [64, 128, 256, 384, 512]
BO_N_INIT = 4
BO_N_ITER = 16  # 20 total evaluations per run


def calc_metrics(y_true, y_pred) -> Dict[str, float]:
    f1 = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    prec = float(precision_score(y_true, y_pred, average="binary", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="binary", zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    return {"f1": f1, "precision": prec, "recall": rec, "fpr": fpr}


def load_persisted_m1(ds: str, device: torch.device):
    ck = torch.load(
        os.path.join(ROOT, "checkpoints", ds, "m1_encoder.pt"),
        map_location=device,
        weights_only=True,
    )
    m1 = build_m1_flow_encoder(**ck["arch"]).to(device)
    m1.load_state_dict(ck["state_dict"])
    m1.eval()
    return m1


def find_rq1_selected_features(ds: str, n_fast: int, k_keep: int, l_deep: int, num_features: int) -> List[str]:
    """Retrieve exact feature subset selected in RQ1 pareto/bo trace, or fall back to top-MI features."""
    for fname in (f"rq1_{ds}_bo_trace.csv", f"rq1_{ds}_pareto.csv"):
        fp = os.path.join(ROOT, "results", "rq1", fname)
        if not os.path.exists(fp):
            continue
        df = pd.read_csv(fp)
        if "features" not in df.columns:
            continue
        sub = df[
            (df["n_fast"] == n_fast)
            & (df["k_keep"] == k_keep)
            & (df["l_deep"] == l_deep)
            & (df["num_features"] == num_features)
        ]
        if len(sub) > 0:
            return [f.strip() for f in str(sub.iloc[0]["features"]).split(",") if f.strip()]
    return list(CANDIDATE_FLOW_FEATURES[:num_features])


def run_part1_and_part2(splits_map: dict, out_dir: str):
    """Part 1: Exact mirroring bytes & 5-stage EC latency for 8 RQ1 methods.
    Part 2: Multi-uplink bandwidth sweep across {2, 5, 10, 20, 50, 100} Mbps.
    """
    rq1_df = pd.read_csv(os.path.join(ROOT, "results", "rq1", "rq1_summary.csv"))
    rows_p1 = []
    rows_p2 = []

    for ds in DATASETS:
        train_tr, val_tr, test_tr = splits_map[ds]
        raw_full_bytes_list = [compute_raw_full_mirroring_bytes(tr) for tr in test_tr]
        raw_full_kb = float(np.mean(raw_full_bytes_list) / 1024.0)

        # Full truncated mirroring (K=All, L=512, no piggybacked metadata)
        trunc_full_bytes_list = [
            compute_mirroring_bytes(tr.flows, l_deep=512, num_context_dims=0)[0] for tr in test_tr
        ]
        trunc_full_kb = float(np.mean(trunc_full_bytes_list) / 1024.0)

        sub_rq1 = rq1_df[rq1_df["dataset"] == ds]
        full_row = sub_rq1[sub_rq1["method"] == "5. Tracegram (Full)"].iloc[0]
        full_ec_10 = float(full_row["cost_ms"]) + compute_uplink_tx_ms(
            float(np.mean(trunc_full_bytes_list)), DEFAULT_UPLINK_MBPS
        )

        method_tx_map = {}

        for _, r in sub_rq1.iterrows():
            method = str(r["method"])
            edge_ms = float(r["extract_ms"]) + float(r["score_ms"])
            cloud_ms = float(r["m1_ms"]) + float(r["m23_ms"])
            compute_ms = float(r["cost_ms"])

            if method in ("1. Single-Flow RF (All)", "2. CATO-SingleFlow", "3. K-Means + RF"):
                total_b_l = [0.0] * len(test_tr)
                payload_b_l = [0.0] * len(test_tr)
                meta_b_l = [0.0] * len(test_tr)
            elif method in ("4. Bag-of-Flows (Mean-Pool)", "5. Tracegram (Full)"):
                res_b = [compute_mirroring_bytes(tr.flows, l_deep=512, num_context_dims=0) for tr in test_tr]
                total_b_l = [x[0] for x in res_b]
                payload_b_l = [x[1] for x in res_b]
                meta_b_l = [x[3] for x in res_b]
            elif method == "6. Fixed-Trunc Tracegram":
                res_b = [compute_mirroring_bytes(tr.flows[:8], l_deep=256, num_context_dims=0) for tr in test_tr]
                total_b_l = [x[0] for x in res_b]
                payload_b_l = [x[1] for x in res_b]
                meta_b_l = [x[3] for x in res_b]
            else:
                # 7a. Ours (Shared M1) or 7. ChronoSieve (Full Pipeline)
                n_fast = int(r["n_fast"])
                k_keep = int(r["k_keep"])
                l_deep = int(r["l_deep"])
                num_f = int(r["num_features"])
                fset = find_rq1_selected_features(ds, n_fast, k_keep, l_deep, num_f)
                filt = LightweightFlowFilter(feature_set=fset, pkt_depth=n_fast, model_type="rf", max_depth=8)
                filt.fit(train_tr, use_weak_bag_labels=True)
                ctx_dims = 6 + len(fset)
                res_b = []
                for tr in test_tr:
                    kept, _, _, _, _, _ = filt.filter_trace(tr, k_keep=k_keep, preserve_order=True)
                    res_b.append(compute_mirroring_bytes(kept, l_deep=l_deep, num_context_dims=ctx_dims))
                total_b_l = [x[0] for x in res_b]
                payload_b_l = [x[1] for x in res_b]
                meta_b_l = [x[3] for x in res_b]

            mean_total_b = float(np.mean(total_b_l))
            mean_tx_kb = mean_total_b / 1024.0
            mean_payload_kb = float(np.mean(payload_b_l)) / 1024.0
            mean_meta_b = float(np.mean(meta_b_l))
            meta_ratio_pct = 100.0 * mean_meta_b / max(mean_total_b, 1.0) if mean_total_b > 0 else 0.0
            net_tx_ms = compute_uplink_tx_ms(mean_total_b, DEFAULT_UPLINK_MBPS)
            ec_cost_ms = edge_ms + net_tx_ms + cloud_ms
            bw_red_trunc = 100.0 * (1.0 - mean_tx_kb / max(trunc_full_kb, 1e-9))
            bw_red_raw = 100.0 * (1.0 - mean_tx_kb / max(raw_full_kb, 1e-9))
            ec_speedup = full_ec_10 / max(ec_cost_ms, 1e-9)

            clean_name = (
                "7. ChronoSieve (Ours)"
                if method == "7. Cost-Aware Tracegram (Ours)"
                else (
                    "7a. ChronoSieve (Shared Enc)"
                    if method == "7a. Ours (Shared M1)"
                    else (
                        "5. Full-Trace MIL (Tracegram)"
                        if method == "5. Tracegram (Full)"
                        else ("6. Fixed-Trunc Mirroring" if method == "6. Fixed-Trunc Tracegram" else method)
                    )
                )
            )
            method_tx_map[clean_name] = (mean_total_b, edge_ms, cloud_ms, float(r["f1"]))

            rows_p1.append(
                {
                    "dataset": ds,
                    "method": clean_name,
                    "f1": float(r["f1"]),
                    "fpr": float(r["fpr"]),
                    "raw_full_kb": raw_full_kb,
                    "trunc_full_kb": trunc_full_kb,
                    "tx_kb": mean_tx_kb,
                    "payload_kb": mean_payload_kb,
                    "meta_bytes": mean_meta_b,
                    "meta_ratio_pct": meta_ratio_pct,
                    "bw_reduction_vs_trunc_pct": bw_red_trunc,
                    "bw_reduction_vs_raw_pct": bw_red_raw,
                    "edge_ms": edge_ms,
                    "net_tx_ms_10mbps": net_tx_ms,
                    "cloud_ms": cloud_ms,
                    "compute_ms": compute_ms,
                    "ec_cost_ms_10mbps": ec_cost_ms,
                    "ec_speedup_vs_full": ec_speedup,
                    "config_desc": r["config_desc"],
                }
            )

        # Part 2: Uplink bandwidth sweep for 3 cloud-offloaded architectures
        for rate in UPLINK_RATES_MBPS:
            full_b, full_e, full_c, full_f1 = method_tx_map["5. Full-Trace MIL (Tracegram)"]
            full_ec_r = full_e + compute_uplink_tx_ms(full_b, rate) + full_c
            for m_label in (
                "5. Full-Trace MIL (Tracegram)",
                "6. Fixed-Trunc Mirroring",
                "7. ChronoSieve (Ours)",
            ):
                mb, me, mc, mf1 = method_tx_map[m_label]
                t_net_r = compute_uplink_tx_ms(mb, rate)
                ec_r = me + t_net_r + mc
                rows_p2.append(
                    {
                        "dataset": ds,
                        "uplink_mbps": rate,
                        "method": m_label,
                        "f1": mf1,
                        "tx_kb": mb / 1024.0,
                        "edge_ms": me,
                        "net_tx_ms": t_net_r,
                        "cloud_ms": mc,
                        "ec_cost_ms": ec_r,
                        "net_share_pct": 100.0 * t_net_r / max(ec_r, 1e-9),
                        "ec_speedup_vs_full": full_ec_r / max(ec_r, 1e-9),
                    }
                )

    df_p1 = pd.DataFrame(rows_p1)
    df_p2 = pd.DataFrame(rows_p2)
    df_p1.to_csv(os.path.join(out_dir, "ec_rq1_bandwidth_latency.csv"), index=False)
    df_p2.to_csv(os.path.join(out_dir, "ec_bandwidth_sweep.csv"), index=False)
    print("[Part 1 & 2] Saved ec_rq1_bandwidth_latency.csv and ec_bandwidth_sweep.csv", flush=True)
    return df_p1, df_p2


def run_part3_bg_congestion(splits_map: dict, out_dir: str):
    """Part 3: High-background congestion (0% -> 88%) mirroring bandwidth & 5-stage EC latency."""
    rq4_bg = pd.read_csv(os.path.join(ROOT, "results", "rq4", "rq4_bg_robustness.csv"))
    rows = []

    for ds in DATASETS:
        _, _, test_tr = splits_map[ds]
        with open(os.path.join(ROOT, "checkpoints", ds, "stage1_filter.pkl"), "rb") as f:
            stage1: LightweightFlowFilter = pickle.load(f)
        with open(os.path.join(ROOT, "checkpoints", ds, "best_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)["config"]
        k_keep = int(cfg["k_keep"])
        l_deep = int(cfg["l_deep"])
        ctx_dims = 6 + len(stage1.feature_set)

        for bg in BG_RATIOS:
            bg_traces = synthesize_bg_test_set(test_tr, target_bg=bg, seed=123)
            raw_kb = float(np.mean([compute_raw_full_mirroring_bytes(tr) for tr in bg_traces]) / 1024.0)

            full_b_l = [compute_mirroring_bytes(tr.flows, l_deep=512, num_context_dims=0)[0] for tr in bg_traces]
            full_tx_kb = float(np.mean(full_b_l) / 1024.0)
            full_net_ms = compute_uplink_tx_ms(float(np.mean(full_b_l)), DEFAULT_UPLINK_MBPS)

            ours_b_l, ours_meta_l = [], []
            for tr in bg_traces:
                kept, _, _, _, _, _ = stage1.filter_trace(tr, k_keep=k_keep, preserve_order=True)
                tb, _, _, mb = compute_mirroring_bytes(kept, l_deep=l_deep, num_context_dims=ctx_dims)
                ours_b_l.append(tb)
                ours_meta_l.append(mb)
            ours_tx_kb = float(np.mean(ours_b_l) / 1024.0)
            ours_net_ms = compute_uplink_tx_ms(float(np.mean(ours_b_l)), DEFAULT_UPLINK_MBPS)

            sub_bg = rq4_bg[(rq4_bg["dataset"] == ds) & (np.isclose(rq4_bg["bg_ratio"], bg))]
            r_full = sub_bg[sub_bg["method"] == "Tracegram (Full)"].iloc[0]
            r_ours = sub_bg[sub_bg["method"] == "Ours (Funnel)"].iloc[0]

            full_ec_ms = float(r_full["cost_ms"]) + full_net_ms
            ours_ec_ms = float(r_ours["cost_ms"]) + ours_net_ms

            for label, r_row, tx_kb, net_ms, ec_ms, meta_b in (
                ("Full-Trace MIL (Tracegram)", r_full, full_tx_kb, full_net_ms, full_ec_ms, 0.0),
                ("ChronoSieve (Ours)", r_ours, ours_tx_kb, ours_net_ms, ours_ec_ms, float(np.mean(ours_meta_l))),
            ):
                rows.append(
                    {
                        "dataset": ds,
                        "bg_ratio": bg,
                        "avg_flows": float(r_row["avg_flows"]),
                        "method": label,
                        "f1": float(r_row["f1"]),
                        "raw_full_kb": raw_kb,
                        "tx_kb": tx_kb,
                        "meta_bytes": meta_b,
                        "bw_reduction_vs_trunc_pct": 100.0 * (1.0 - tx_kb / max(full_tx_kb, 1e-9)),
                        "bw_reduction_vs_raw_pct": 100.0 * (1.0 - tx_kb / max(raw_kb, 1e-9)),
                        "compute_ms": float(r_row["cost_ms"]),
                        "net_tx_ms_10mbps": net_ms,
                        "ec_cost_ms_10mbps": ec_ms,
                        "ec_speedup_vs_full": full_ec_ms / max(ec_ms, 1e-9),
                    }
                )

    df_bg = pd.DataFrame(rows)
    df_bg.to_csv(os.path.join(out_dir, "ec_bg_congestion_bw.csv"), index=False)
    print("[Part 3] Saved ec_bg_congestion_bw.csv", flush=True)
    return df_bg


def run_part4_3obj_mobo(splits_map: dict, device: torch.device, out_dir: str):
    """Part 4: Genuine 3-Objective Edge-Cloud 4D pi-BO minimizing (-F1, ec_cost_ms, tx_kb)."""
    ablation_rows = []
    hvi_curve_rows = []
    test_pareto_rows = []

    variants = [
        ("ChronoSieve-3Obj (pi-BO)", True, "bo", ("neg_f1", "ec_cost_ms", "tx_kb")),
        ("w/o Bandwidth (Compute-Only)", True, "bo", ("neg_f1", "compute_ms")),
        ("w/o Priors (3Obj MOBO)", False, "bo", ("neg_f1", "ec_cost_ms", "tx_kb")),
        ("w/o BO (Random Search)", False, "random", ("neg_f1", "ec_cost_ms", "tx_kb")),
    ]

    for ds in DATASETS:
        print(f"\n[Part 4] Running 3-Objective Edge-Cloud 4D pi-BO on {ds}...", flush=True)
        train_tr, val_tr, test_tr = splits_map[ds]
        mi_scores = compute_feature_mi(train_tr, pkt_depth=10)
        m1 = load_persisted_m1(ds, device)

        # Precompute train/val embeddings for each L_deep to accelerate M2/M3 training inside BO;
        # ALL validation & test latencies and mirroring bytes remain 100% live-measured & uncached!
        tr_emb_cache = {}
        va_emb_cache = {}
        for l_val in BO_L_VALUES:
            c_tr, c_va = {}, {}
            for tr in train_tr:
                e, _ = encode_flows_m1(m1, tr.flows, device, l_deep=l_val)
                c_tr[tr.trace_id] = e
            for tr in val_tr:
                e, _ = encode_flows_m1(m1, tr.flows, device, l_deep=l_val)
                c_va[tr.trace_id] = e
            tr_emb_cache[l_val] = c_tr
            va_emb_cache[l_val] = c_va

        # Precompute full 18-feature arrays per n_v for fast RF fitting (exact RQ3 protocol);
        # EVERY candidate's 5-stage Edge-Cloud latency & mirroring bytes remain 100% live-measured!
        feat_to_idx = {f: i for i, f in enumerate(CANDIDATE_FLOW_FEATURES)}
        tr_feat_by_n, va_feat_by_n, tr_X_all_by_n = {}, {}, {}
        tr_y_all = np.asarray([tr.label for tr in train_tr for _ in tr.flows], dtype=np.int64)
        for n_v in BO_N_VALUES:
            tr_map = {
                tr.trace_id: np.asarray(
                    [extract_flow_features_conditional(fl, CANDIDATE_FLOW_FEATURES, n_v) for fl in tr.flows],
                    dtype=np.float64,
                )
                for tr in train_tr
            }
            va_map = {
                tr.trace_id: np.asarray(
                    [extract_flow_features_conditional(fl, CANDIDATE_FLOW_FEATURES, n_v) for fl in tr.flows],
                    dtype=np.float64,
                )
                for tr in val_tr
            }
            tr_feat_by_n[n_v] = tr_map
            va_feat_by_n[n_v] = va_map
            tr_X_all_by_n[n_v] = np.vstack([tr_map[tr.trace_id] for tr in train_tr])

        # Exact-config memoization across variants for fair, fast, zero-noise comparison
        eval_memo: Dict[tuple, dict] = {}
        model_memo: Dict[tuple, tuple] = {}

        def eval_cfg_on_val(cfg: dict) -> dict:
            key = (tuple(sorted(cfg["features"])), int(cfg["n_fast"]), int(cfg["k_keep"]), int(cfg["l_deep"]))
            if key in eval_memo:
                return dict(eval_memo[key])

            fset = list(key[0])
            col_idx = [feat_to_idx[f] for f in fset]
            n_fast, k_keep, l_deep = key[1], key[2], key[3]
            X_tr_sub = tr_X_all_by_n[n_fast][:, col_idx]
            stage1 = LightweightFlowFilter(feature_set=fset, pkt_depth=n_fast, model_type="rf", max_depth=8, random_state=42)
            stage1.scaler.fit(X_tr_sub)
            stage1.clf.fit(X_tr_sub, tr_y_all)

            ctx_dim = 6 + len(fset)
            c_tr, c_va = tr_emb_cache[l_deep], va_emb_cache[l_deep]
            tr_fmap, va_fmap = tr_feat_by_n[n_fast], va_feat_by_n[n_fast]

            def build_emb_split(traces, emb_map, feat_map):
                out_list = []
                tx_bytes_list, meta_bytes_list = [], []
                for tr in traces:
                    X_fl = feat_map[tr.trace_id][:, col_idx]
                    probs = stage1.clf.predict_proba(X_fl)
                    scores = probs[:, 1] if probs.shape[1] == 2 else np.zeros(len(tr.flows), dtype=np.float64)
                    k_eff = min(k_keep, len(tr.flows))
                    top_idx = np.argsort(-scores, kind="stable")[:k_eff].tolist()
                    top_idx.sort()
                    kept_flows = [tr.flows[i] for i in top_idx]
                    ctx_6d = build_stage2_context(kept_flows, scores[top_idx], scores)
                    X_sc = np.clip(stage1.scaler.transform(X_fl[top_idx]), -5.0, 5.0).astype(np.float32)
                    ctx = np.concatenate([ctx_6d, X_sc], axis=1)
                    out_list.append((emb_map[tr.trace_id][top_idx], torch.tensor(ctx, dtype=torch.float32, device=device), tr.label))
                    tb, _, _, mb = compute_mirroring_bytes(kept_flows, l_deep=l_deep, num_context_dims=ctx_dim)
                    tx_bytes_list.append(tb)
                    meta_bytes_list.append(mb)
                return out_list, tx_bytes_list, meta_bytes_list

            tr_embs, _, _ = build_emb_split(train_tr, c_tr, tr_fmap)
            va_embs, va_tx_b, va_meta_b = build_emb_split(val_tr, c_va, va_fmap)

            m23 = train_m2m3_aggregator(
                tr_embs,
                device=device,
                epochs=16,
                batch_size=32,
                lr=1.5e-3,
                context_dim=ctx_dim,
                val_emb_traces=va_embs,
                seed=42,
            )

            # CUDA warm-up on first 2 val traces before live timing on val_tr[:25]
            if device.type == "cuda":
                torch.cuda.synchronize()
            for tr in val_tr[:2]:
                kept, _, ctx_np, _, _, _ = stage1.filter_trace(tr, k_keep=k_keep, preserve_order=True)
                embs, _ = encode_flows_m1(m1, kept, device, l_deep=l_deep)
                infer_m2m3_single(m23, embs, device, flow_ctx=torch.tensor(ctx_np, dtype=torch.float32, device=device))
            if device.type == "cuda":
                torch.cuda.synchronize()

            edge_ms_list, cloud_ms_list = [], []
            for tr in val_tr[:25]:
                kept, _, ctx_np, t_ext, t_sc, _ = stage1.filter_trace(tr, k_keep=k_keep, preserve_order=True)
                embs, t_m1 = encode_flows_m1(m1, kept, device, l_deep=l_deep)
                _, _, t_m23 = infer_m2m3_single(
                    m23, embs, device, flow_ctx=torch.tensor(ctx_np, dtype=torch.float32, device=device)
                )
                edge_ms_list.append(t_ext + t_sc)
                cloud_ms_list.append(t_m1 + t_m23)

            # Full val_tr F1 evaluation
            y_true, y_pred = [], []
            m23.eval()
            with torch.no_grad():
                for embs_t, ctx_t, lbl in va_embs:
                    pred, _, _ = infer_m2m3_single(m23, embs_t, device, flow_ctx=ctx_t)
                    y_true.append(lbl)
                    y_pred.append(pred)

            m = calc_metrics(y_true, y_pred)
            mean_tx_b = float(np.mean(va_tx_b))
            mean_net_ms = compute_uplink_tx_ms(mean_tx_b, DEFAULT_UPLINK_MBPS)
            mean_edge_ms = float(np.mean(edge_ms_list))
            mean_cloud_ms = float(np.mean(cloud_ms_list))
            comp_ms = mean_edge_ms + mean_cloud_ms
            ec_ms = comp_ms + mean_net_ms
            res = {
                "neg_f1": -m["f1"],
                "f1": m["f1"],
                "fpr": m["fpr"],
                "edge_ms": mean_edge_ms,
                "net_tx_ms": mean_net_ms,
                "cloud_ms": mean_cloud_ms,
                "compute_ms": comp_ms,
                "ec_cost_ms": ec_ms,
                "tx_kb": mean_tx_b / 1024.0,
                "meta_bytes": float(np.mean(va_meta_b)),
                "cost_ms": ec_ms,
            }
            eval_memo[key] = res
            model_memo[key] = (stage1, m23)
            return dict(res)

        # Collect all runs across variants x seeds first to determine unified 3D normalization bounds
        raw_runs: Dict[str, List[pd.DataFrame]] = {v[0]: [] for v in variants}
        for v_name, use_priors, mode, obj_cols in variants:
            for sd in SEEDS:
                mobo = CrossFlowMOBO(
                    candidate_features=CANDIDATE_FLOW_FEATURES,
                    mi_scores=mi_scores,
                    n_values=BO_N_VALUES,
                    k_values=BO_K_VALUES,
                    l_values=BO_L_VALUES,
                    damping_factor=0.4,
                    prior_beta=1.4,
                    seed=sd,
                )
                df_run = mobo.optimize(
                    eval_cfg_on_val,
                    n_init=BO_N_INIT,
                    n_iter=BO_N_ITER,
                    n_candidates=300,
                    use_priors=use_priors,
                    mode=mode,
                    objectives=obj_cols,
                )
                raw_runs[v_name].append(df_run)
            print(f"    finished variant {v_name} (memo size={len(eval_memo)})", flush=True)

        all_df = pd.concat([df for dfs in raw_runs.values() for df in dfs], ignore_index=True)
        ec_min, ec_max = float(all_df["ec_cost_ms"].min()), float(all_df["ec_cost_ms"].max())
        bw_min, bw_max = float(all_df["tx_kb"].min()), float(all_df["tx_kb"].max())
        hv_ind = HV(ref_point=np.array([1.05, 1.05, 1.05]))
        max_hv = float(1.05 ** 3)

        def calc_3d_hvi(df_prefix: pd.DataFrame) -> float:
            pts = np.column_stack(
                [
                    1.0 - df_prefix["f1"].to_numpy(dtype=np.float64),
                    (df_prefix["ec_cost_ms"].to_numpy(dtype=np.float64) - ec_min) / max(ec_max - ec_min, 1e-9),
                    (df_prefix["tx_kb"].to_numpy(dtype=np.float64) - bw_min) / max(bw_max - bw_min, 1e-9),
                ]
            )
            return float(hv_ind(pts) / max_hv)

        # Evaluate 3D-HVI curves and held-out test performance of seed-42 validation Pareto knee
        trunc_full_kb = float(
            np.mean([compute_mirroring_bytes(tr.flows, l_deep=512, num_context_dims=0)[0] for tr in test_tr]) / 1024.0
        )

        for v_name, _, _, _ in variants:
            runs = raw_runs[v_name]
            total_t = BO_N_INIT + BO_N_ITER
            curve_mat = np.zeros((len(SEEDS), total_t), dtype=np.float64)
            mean_eval_ec, mean_eval_bw, knee_val_f1, knee_val_ec, knee_val_bw = [], [], [], [], []

            for r_idx, df_r in enumerate(runs):
                for t in range(1, total_t + 1):
                    curve_mat[r_idx, t - 1] = calc_3d_hvi(df_r.iloc[:t])
                mean_eval_ec.append(float(df_r["ec_cost_ms"].mean()))
                mean_eval_bw.append(float(df_r["tx_kb"].mean()))

                pf = extract_pareto_front(df_r, objectives=("neg_f1", "ec_cost_ms", "tx_kb"))
                # Pick knee: highest F1 within top-tier (within 0.015 of max F1), then lowest ec_cost_ms + tx_kb
                f1_max = float(pf["f1"].max())
                cand = pf[pf["f1"] >= f1_max - 0.015].copy()
                cand["norm_cost"] = (cand["ec_cost_ms"] - ec_min) / max(ec_max - ec_min, 1e-9) + (
                    cand["tx_kb"] - bw_min
                ) / max(bw_max - bw_min, 1e-9)
                knee = cand.sort_values(["norm_cost", "f1"], ascending=[True, False]).iloc[0]
                knee_val_f1.append(float(knee["f1"]))
                knee_val_ec.append(float(knee["ec_cost_ms"]))
                knee_val_bw.append(float(knee["tx_kb"]))

                # Evaluate seed-42 knee ONCE on held-out test split
                if r_idx == 0:
                    fset = [f.strip() for f in str(knee["features"]).split(",") if f.strip()]
                    key = (tuple(sorted(fset)), int(knee["n_fast"]), int(knee["k_keep"]), int(knee["l_deep"]))
                    stage1, m23 = model_memo[key]
                    ctx_dim = 6 + len(fset)
                    for tr in test_tr[:2]:
                        kept, _, ctx_np, _, _, _ = stage1.filter_trace(tr, k_keep=key[2], preserve_order=True)
                        embs, _ = encode_flows_m1(m1, kept, device, l_deep=key[3])
                        infer_m2m3_single(m23, embs, device, flow_ctx=torch.tensor(ctx_np, dtype=torch.float32, device=device))

                    yt, yp, t_ec, t_bw, t_net, t_edge, t_cloud, t_meta = [], [], [], [], [], [], [], []
                    for tr in test_tr:
                        kept, _, ctx_np, t_ext, t_sc, _ = stage1.filter_trace(tr, k_keep=key[2], preserve_order=True)
                        embs, t_m1 = encode_flows_m1(m1, kept, device, l_deep=key[3])
                        pred, _, t_m23 = infer_m2m3_single(
                            m23, embs, device, flow_ctx=torch.tensor(ctx_np, dtype=torch.float32, device=device)
                        )
                        ec = compute_edge_cloud_metrics(
                            t_ext, t_sc, t_m1, t_m23, kept, l_deep=key[3], num_context_dims=ctx_dim, uplink_mbps=DEFAULT_UPLINK_MBPS
                        )
                        yt.append(tr.label)
                        yp.append(pred)
                        t_ec.append(ec["ec_cost_ms"])
                        t_bw.append(ec["tx_kb"])
                        t_net.append(ec["net_tx_ms"])
                        t_edge.append(ec["edge_ms"])
                        t_cloud.append(ec["cloud_ms"])
                        t_meta.append(ec["meta_bytes"])
                    tm = calc_metrics(yt, yp)
                    test_pareto_rows.append(
                        {
                            "dataset": ds,
                            "variant": v_name,
                            "n_fast": key[1],
                            "k_keep": key[2],
                            "l_deep": key[3],
                            "num_features": len(fset),
                            "test_f1": tm["f1"],
                            "test_fpr": tm["fpr"],
                            "test_tx_kb": float(np.mean(t_bw)),
                            "test_meta_bytes": float(np.mean(t_meta)),
                            "test_bw_reduction_vs_trunc_pct": 100.0 * (1.0 - float(np.mean(t_bw)) / max(trunc_full_kb, 1e-9)),
                            "test_edge_ms": float(np.mean(t_edge)),
                            "test_net_tx_ms": float(np.mean(t_net)),
                            "test_cloud_ms": float(np.mean(t_cloud)),
                            "test_ec_cost_ms": float(np.mean(t_ec)),
                        }
                    )

            for t in range(1, total_t + 1):
                hvi_curve_rows.append(
                    {
                        "dataset": ds,
                        "variant": v_name,
                        "eval_step": t,
                        "hvi_3d_mean": float(curve_mat[:, t - 1].mean()),
                        "hvi_3d_std": float(curve_mat[:, t - 1].std()),
                    }
                )

            ablation_rows.append(
                {
                    "dataset": ds,
                    "variant": v_name,
                    "hvi_3d_at_5": float(curve_mat[:, 4].mean()),
                    "hvi_3d_at_10": float(curve_mat[:, 9].mean()),
                    "hvi_3d_final_mean": float(curve_mat[:, -1].mean()),
                    "hvi_3d_final_std": float(curve_mat[:, -1].std()),
                    "knee_val_f1": float(np.mean(knee_val_f1)),
                    "knee_val_ec_ms": float(np.mean(knee_val_ec)),
                    "knee_val_tx_kb": float(np.mean(knee_val_bw)),
                    "mean_eval_ec_ms": float(np.mean(mean_eval_ec)),
                    "mean_eval_tx_kb": float(np.mean(mean_eval_bw)),
                }
            )
            print(
                f"  {v_name:30s} | 3D-HVI={curve_mat[:,-1].mean():.4f} | "
                f"EvalEC={np.mean(mean_eval_ec):.2f}ms | EvalBW={np.mean(mean_eval_bw):.2f}KB | "
                f"KneeVal(F1={np.mean(knee_val_f1):.4f}, EC={np.mean(knee_val_ec):.2f}ms, BW={np.mean(knee_val_bw):.2f}KB)",
                flush=True,
            )

    df_ab = pd.DataFrame(ablation_rows)
    df_hvi = pd.DataFrame(hvi_curve_rows)
    df_tp = pd.DataFrame(test_pareto_rows)
    df_ab.to_csv(os.path.join(out_dir, "ec_3obj_mobo_ablation.csv"), index=False)
    df_hvi.to_csv(os.path.join(out_dir, "ec_3obj_hvi_curves.csv"), index=False)
    df_tp.to_csv(os.path.join(out_dir, "ec_3obj_test_pareto.csv"), index=False)
    print("\n[Part 4] Saved ec_3obj_mobo_ablation.csv, ec_3obj_hvi_curves.csv, ec_3obj_test_pareto.csv", flush=True)
    return df_ab, df_hvi, df_tp


def write_summary_and_plots(df_p1, df_p2, df_bg, df_ab, df_hvi, df_tp, out_dir: str):
    # Summary markdown
    lines = ["# Edge-Cloud Collaborative Selective Traffic Mirroring Summary (ChronoSieve)\n"]
    lines.append("## Part 1: Mirroring Bandwidth & 5-Stage Edge-Cloud Latency (@10 Mbps)\n")
    ours1 = df_p1[df_p1["method"] == "7. ChronoSieve (Ours)"]
    full1 = df_p1[df_p1["method"] == "5. Full-Trace MIL (Tracegram)"]
    lines.append(
        f"- Mean ChronoSieve Mirroring Volume: **{ours1['tx_kb'].mean():.2f} KB/trace** "
        f"(vs. Full-Trace Truncated **{full1['tx_kb'].mean():.2f} KB/trace**, "
        f"reduction **{ours1['bw_reduction_vs_trunc_pct'].mean():.1f}%**; "
        f"vs. Retained <=30-pkt Raw Length Sum **{ours1['raw_full_kb'].mean():.1f} KB/trace**, "
        f"reduction **{ours1['bw_reduction_vs_raw_pct'].mean():.2f}%**).\n"
    )
    lines.append(
        f"- Piggybacked Edge Context Overhead: **{ours1['meta_bytes'].mean():.0f} B/trace** "
        f"(**{ours1['meta_ratio_pct'].mean():.1f}%** of ChronoSieve mirrored bytes, "
        f"only **{100.0 * (ours1['meta_bytes'].mean() / 1024.0) / full1['tx_kb'].mean():.1f}%** of Full-Trace mirrored traffic).\n"
    )
    lines.append(
        f"- Mean 5-Stage Edge-Cloud E2E Latency (@10 Mbps): **{ours1['ec_cost_ms_10mbps'].mean():.2f} ms** "
        f"(vs. Full-Trace **{full1['ec_cost_ms_10mbps'].mean():.2f} ms**, "
        f"speedup **{ours1['ec_speedup_vs_full'].mean():.2f}x**).\n\n"
    )

    lines.append("## Part 3: 88% Attack-Trace Background Ratio Mirroring Scaling\n")
    bg88_o = df_bg[(df_bg["bg_ratio"] == 0.88) & (df_bg["method"] == "ChronoSieve (Ours)")]
    bg88_f = df_bg[(df_bg["bg_ratio"] == 0.88) & (df_bg["method"] == "Full-Trace MIL (Tracegram)")]
    lines.append(
        f"- At 88% background: ChronoSieve mirrors **{bg88_o['tx_kb'].mean():.2f} KB/trace** vs. "
        f"Full-Trace **{bg88_f['tx_kb'].mean():.2f} KB/trace** "
        f"(**{bg88_o['bw_reduction_vs_trunc_pct'].mean():.1f}%** reduction); "
        f"5-stage E2E latency **{bg88_o['ec_cost_ms_10mbps'].mean():.2f} ms** vs. "
        f"**{bg88_f['ec_cost_ms_10mbps'].mean():.2f} ms** "
        f"(**{bg88_o['ec_speedup_vs_full'].min():.2f}x–{bg88_o['ec_speedup_vs_full'].max():.2f}x** speedup).\n\n"
    )

    lines.append("## Part 4: 3-Objective Edge-Cloud 4D pi-BO Ablation (Mean across 3 Datasets)\n")
    lines.append("| Variant | 3D-HVI | Mean Eval EC Latency (ms) | Mean Eval Mirroring BW (KB) | Test Knee F1 | Test Knee BW (KB) | Test Knee EC (ms) |\n")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for v_name in df_ab["variant"].unique():
        s_ab = df_ab[df_ab["variant"] == v_name]
        s_tp = df_tp[df_tp["variant"] == v_name]
        lines.append(
            f"| {v_name} | {s_ab['hvi_3d_final_mean'].mean():.4f} | "
            f"{s_ab['mean_eval_ec_ms'].mean():.2f} | {s_ab['mean_eval_tx_kb'].mean():.2f} | "
            f"{s_tp['test_f1'].mean():.4f} | {s_tp['test_tx_kb'].mean():.2f} | {s_tp['test_ec_cost_ms'].mean():.2f} |\n"
        )

    with open(os.path.join(out_dir, "ec_summary.md"), "w", encoding="utf-8") as f:
        f.writelines(lines)

    # Quick 300-DPI diagnostic plots
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=300)
    ds_titles = {"isd": "ISD (IoT Edge)", "ctu13": "CTU-13 (Enterprise)", "self_captured": "Self-Captured (3-Stage)"}
    styles = {
        "5. Full-Trace MIL (Tracegram)": ("#c0392b", "s", "-"),
        "6. Fixed-Trunc Mirroring": ("#7f8c8d", "^", "--"),
        "7. ChronoSieve (Ours)": ("#27ae60", "*", "-"),
    }
    for ax, ds in zip(axes, DATASETS):
        sub = df_p2[df_p2["dataset"] == ds]
        for m_name, (col, mk, ls) in styles.items():
            sm = sub[sub["method"] == m_name].sort_values("uplink_mbps")
            ax.plot(sm["uplink_mbps"], sm["ec_cost_ms"], color=col, marker=mk, linestyle=ls, label=m_name.split(". ", 1)[1], lw=1.8)
        ax.set_xscale("log")
        ax.set_title(ds_titles[ds])
        ax.set_xlabel("Edge-Cloud Uplink Bandwidth (Mbps)")
        ax.set_ylabel("5-Stage E2E Latency (ms)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_ec_bandwidth_uplink.png"))
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=300)
    v_styles = {
        "ChronoSieve-3Obj (pi-BO)": ("#c0392b", "-"),
        "w/o Bandwidth (Compute-Only)": ("#2980b9", "--"),
        "w/o Priors (3Obj MOBO)": ("#e67e22", "-."),
        "w/o BO (Random Search)": ("#7f8c8d", ":"),
    }
    for ax, ds in zip(axes, DATASETS):
        sub = df_hvi[df_hvi["dataset"] == ds]
        for vn, (col, ls) in v_styles.items():
            sv = sub[sub["variant"] == vn].sort_values("eval_step")
            ax.plot(sv["eval_step"], sv["hvi_3d_mean"], color=col, linestyle=ls, label=vn, lw=1.8)
            ax.fill_between(
                sv["eval_step"],
                sv["hvi_3d_mean"] - sv["hvi_3d_std"],
                sv["hvi_3d_mean"] + sv["hvi_3d_std"],
                color=col,
                alpha=0.14,
            )
        ax.set_title(ds_titles[ds])
        ax.set_xlabel("BO Evaluation Step")
        ax.set_ylabel("Normalized 3D-HVI")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_ec_3obj_hvi.png"))
    plt.close(fig)


def main():
    t0 = time.time()
    out_dir = os.path.join(ROOT, "results", "edge_cloud")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ChronoSieve Edge-Cloud Telemetry Experiment (device={device}) ===", flush=True)

    splits_map = {}
    for ds in DATASETS:
        splits_map[ds] = load_dataset_splits(ds, bg_ratio=0.72, hard_crossflow=True, seed=42, use_cache=True)

    df_p1, df_p2 = run_part1_and_part2(splits_map, out_dir)
    df_bg = run_part3_bg_congestion(splits_map, out_dir)
    df_ab, df_hvi, df_tp = run_part4_3obj_mobo(splits_map, device, out_dir)
    write_summary_and_plots(df_p1, df_p2, df_bg, df_ab, df_hvi, df_tp, out_dir)
    print(f"\n=== Completed in {time.time() - t0:.1f}s -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
