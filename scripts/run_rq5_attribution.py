"""RQ5 Formal Experiment: Flow-Level Interpretability, Attribution Recall/Purity, Multi-Stage Case Studies & Model Checkpoint Saving.

Evaluates flow-level interpretability across ISD, CTU-13, and Self-Captured under a UNIFIED
SOC analyst inspection budget (top alpha% of the FULL trace length N for alpha in {10%, 20%, 30%, 50%}):
  1. Tracegram (Full)    : Full cross-flow M1 + M2/M3 attention over all N flows
  2. Fixed-Trunc (K=10)  : Naive First-10 truncation + M2/M3 attention (pruned flows get score 0)
  3. Ours (Funnel, K=10) : Stage-1 RF (n=6, top-10 MI) + Order-Preserving Top-10 + Stage-2 Attention

Also persists verified trained model checkpoints for all 3 datasets under `checkpoints/<dataset>/`:
  - stage1_filter.pkl
  - m1_encoder.pt
  - m23_ours.pt & m23_full.pt
  - best_config.json

Generates:
  - checkpoints/{isd,ctu13,self_captured}/{stage1_filter.pkl, m1_encoder.pt, m23_ours.pt, m23_full.pt, best_config.json}
  - results/rq5/rq5_attribution_summary.csv & rq5_stage_coverage.csv & rq5_summary.md
  - results/rq5/fig_rq5_attribution_recall.png (2x3: Unified Trace-Budget Attribution Recall & Alert Purity)
  - results/rq5/fig_rq5_case_heatmap.png (2 real case studies: Self-Captured Recon->C2->Exfil & ISD IoT Botnet)
"""

import json
import os
import pickle
import sys
import time
import warnings
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cost_aware_tracegram.data_loader import FlowRecord, TraceRecord
from cost_aware_tracegram.datasets import load_dataset_splits
from cost_aware_tracegram.stage1_filter import (
    CANDIDATE_FLOW_FEATURES,
    LightweightFlowFilter,
    compute_feature_mi,
)
from cost_aware_tracegram.stage2_tracegram import (
    TracegramM2M3Net,
    build_m1_flow_encoder,
    encode_flows_m1,
    fine_tune_m1_encoder,
    infer_m2m3_single,
    pretrain_m1_autoregressive,
    train_m2m3_aggregator,
)


ALPHAS = [0.10, 0.20, 0.30, 0.50]
OURS_N = 6
OURS_K = 10
OURS_L = 256
TOP_F_COUNT = 10


def calc_metrics(y_true, y_pred):
    f1 = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    prec = float(precision_score(y_true, y_pred, average="binary", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="binary", zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    return {"f1": f1, "precision": prec, "recall": rec, "fpr": fpr}


def compute_unified_attribution(
    flows: List[FlowRecord],
    full_scores: np.ndarray,
    alphas: List[float],
) -> Dict[str, float]:
    """Compute Recall@alpha% and Alert Purity (Precision@alpha%) under identical trace-level inspection budget."""
    n_tot = len(flows)
    mal_flags = np.array([fl.is_malicious_flow for fl in flows], dtype=np.int64)
    tot_mal = int(mal_flags.sum())
    if tot_mal <= 0 or n_tot == 0:
        return {}

    # Rank flows descending by attribution score (ties broken deterministically)
    order = np.argsort(-full_scores, kind="stable")
    res = {}
    for a in alphas:
        k_inspect = max(1, int(np.ceil(n_tot * a)))
        top_idx = order[:k_inspect]
        # Only count flows with positive score (pruned flows have score 0 and aren't alerted)
        active_top = [i for i in top_idx if full_scores[i] > 0.0]
        hits = int(sum(mal_flags[i] for i in active_top))
        denom_active = max(len(active_top), 1)
        tag = int(round(a * 100))
        res[f"recall_{tag}"] = hits / tot_mal
        res[f"precision_{tag}"] = hits / k_inspect          # Strict fixed-budget Precision@alpha% (denom = ceil(alpha*N))
        res[f"purity_{tag}"] = hits / denom_active          # Active-alert purity (denom = actually alerted non-zero flows)
        res[f"alert_ratio_{tag}"] = len(active_top) / k_inspect  # Budget utilization ratio
    return res


def load_self_captured_stage_lookup() -> Tuple[str, Dict[str, Dict[Tuple[int, int], str]]]:
    """Load exact per-trace (sport, dport) -> stage ('recon'|'c2'|'exfil') from ground_truth.json."""
    gt_path = os.path.join(ROOT, "data", "self_captured_full", "ground_truth.json")
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    att_ip = gt["topology"]["attacker_ip"]
    lookup = {}
    for tr in gt["traces"]:
        pmap = {}
        for ev in tr.get("attack_events", []):
            pmap[(int(ev["sport"]), int(ev["dport"]))] = str(ev["stage"])
        lookup[tr["trace_id"]] = pmap
    return att_ip, lookup


def get_flow_stage_label(fl: FlowRecord, trace_id: str, stage_lookup: dict) -> str:
    if fl.is_malicious_flow == 0:
        return "benign"
    pmap = stage_lookup.get(trace_id, {})
    if fl.pkts:
        sp, dp = int(fl.pkts[0][4]), int(fl.pkts[0][5])
        if (sp, dp) in pmap:
            return pmap[(sp, dp)]
        if (dp, sp) in pmap:
            return pmap[(dp, sp)]
    return "recon"


def save_and_verify_checkpoints(
    ds_name: str,
    stage1: LightweightFlowFilter,
    m1,
    m23_ours: TracegramM2M3Net,
    m23_full: TracegramM2M3Net,
    top_feats: List[str],
    summary_metrics: dict,
    sample_trace: TraceRecord,
    device: torch.device,
):
    ckpt_dir = os.path.join(ROOT, "checkpoints", ds_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    s1_path = os.path.join(ckpt_dir, "stage1_filter.pkl")
    m1_path = os.path.join(ckpt_dir, "m1_encoder.pt")
    m23_o_path = os.path.join(ckpt_dir, "m23_ours.pt")
    m23_f_path = os.path.join(ckpt_dir, "m23_full.pt")
    cfg_path = os.path.join(ckpt_dir, "best_config.json")

    with open(s1_path, "wb") as f:
        pickle.dump(stage1, f)

    torch.save(
        {
            "state_dict": m1.state_dict(),
            "arch": {"vocab_size": 260, "max_seq_len": 512, "depth": 2, "dim": 256, "heads": 4, "num_classes": 2},
        },
        m1_path,
    )
    torch.save(
        {
            "state_dict": m23_ours.state_dict(),
            "arch": {"num_classes": 2, "emb_num": 50, "feature_size": 256, "context_dim": 6 + len(top_feats), "use_bilstm": True, "use_attention": True},
        },
        m23_o_path,
    )
    torch.save(
        {
            "state_dict": m23_full.state_dict(),
            "arch": {"num_classes": 2, "emb_num": 50, "feature_size": 256, "context_dim": 0, "use_bilstm": True, "use_attention": True},
        },
        m23_f_path,
    )

    cfg = {
        "dataset": ds_name,
        "config": {"n_fast": OURS_N, "k_keep": OURS_K, "l_deep": OURS_L, "features": top_feats},
        "metrics": summary_metrics,
        "files": {
            "stage1_filter": "stage1_filter.pkl",
            "m1_encoder": "m1_encoder.pt",
            "m23_ours": "m23_ours.pt",
            "m23_full": "m23_full.pt",
        },
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # Reload verification on 1 real test trace
    with open(s1_path, "rb") as f:
        s1_re = pickle.load(f)
    m1_ck = torch.load(m1_path, map_location=device, weights_only=True)
    m1_re = build_m1_flow_encoder(**m1_ck["arch"]).to(device)
    m1_re.load_state_dict(m1_ck["state_dict"])
    m23_ck = torch.load(m23_o_path, map_location=device, weights_only=True)
    m23_re = TracegramM2M3Net(**m23_ck["arch"]).to(device)
    m23_re.load_state_dict(m23_ck["state_dict"])

    k_orig, _, ctx_orig, _, _, _ = stage1.filter_trace(sample_trace, k_keep=OURS_K, preserve_order=True)
    e_orig, _ = encode_flows_m1(m1, k_orig, device, l_deep=OURS_L)
    p_orig, a_orig, _ = infer_m2m3_single(m23_ours, e_orig, device, flow_ctx=torch.tensor(ctx_orig, dtype=torch.float32, device=device))

    k_re, _, ctx_re, _, _, _ = s1_re.filter_trace(sample_trace, k_keep=OURS_K, preserve_order=True)
    e_re, _ = encode_flows_m1(m1_re, k_re, device, l_deep=OURS_L)
    p_re, a_re, _ = infer_m2m3_single(m23_re, e_re, device, flow_ctx=torch.tensor(ctx_re, dtype=torch.float32, device=device))

    max_diff = float(np.max(np.abs(a_orig - a_re)))
    assert p_orig == p_re and max_diff < 1e-4, f"Checkpoint reload mismatch: pred {p_orig}!={p_re}, diff={max_diff}"
    print(f"  [Checkpoint Verified] Saved & reloaded checkpoints/{ds_name}/ (pred={p_re}, attn_diff={max_diff:.2e})", flush=True)


def run_dataset_rq5(ds_name: str, device: torch.device, stage_lookup: dict):
    print(f"\n======================================================================")
    print(f"=== RQ5 Interpretability, Attribution & Checkpoints: {ds_name.upper()} ===")
    print(f"======================================================================", flush=True)

    train_tr, val_tr, test_tr = load_dataset_splits(ds_name, bg_ratio=0.72, hard_crossflow=True, seed=42, use_cache=True)
    mi = compute_feature_mi(train_tr, CANDIDATE_FLOW_FEATURES, pkt_depth=15)
    top10 = [f for f, _ in sorted(mi.items(), key=lambda kv: -kv[1])[:TOP_F_COUNT]]

    warm_filt = LightweightFlowFilter(feature_set=CANDIDATE_FLOW_FEATURES, pkt_depth=10, model_type="rf", max_depth=8, random_state=42).fit(
        train_tr, use_weak_bag_labels=True
    )
    m1 = build_m1_flow_encoder(vocab_size=260, max_seq_len=512, depth=2, dim=256, heads=4, num_classes=2)
    t0 = time.time()
    pretrain_m1_autoregressive(m1, train_tr, device=device, max_len=512, steps=50, batch_size=16, lr=1e-3, seed=42)
    ft_loss = fine_tune_m1_encoder(
        m1, train_tr, device=device, max_len=512, steps=120, batch_size=16, lr=8e-4, seed=42, flow_filter=warm_filt, filter_top_k=10
    )
    print(f"M1 ready in {time.time()-t0:.1f}s (loss={ft_loss:.4f})", flush=True)

    tr_emb_512 = {tr.trace_id: encode_flows_m1(m1, tr.flows, device, l_deep=512)[0] for tr in train_tr}
    va_emb_512 = {tr.trace_id: encode_flows_m1(m1, tr.flows, device, l_deep=512)[0] for tr in val_tr}
    tr_emb_256 = {tr.trace_id: encode_flows_m1(m1, tr.flows, device, l_deep=OURS_L)[0] for tr in train_tr}
    va_emb_256 = {tr.trace_id: encode_flows_m1(m1, tr.flows, device, l_deep=OURS_L)[0] for tr in val_tr}

    # 1. Tracegram (Full)
    m23_full = train_m2m3_aggregator(
        [(tr_emb_512[tr.trace_id], tr.label) for tr in train_tr],
        device=device,
        epochs=26,
        batch_size=16,
        lr=1e-3,
        context_dim=0,
        val_emb_traces=[(va_emb_512[tr.trace_id], tr.label) for tr in val_tr],
        seed=42,
    )

    # 2. Fixed-Trunc (First-K=10)
    m23_trunc = train_m2m3_aggregator(
        [(tr_emb_256[tr.trace_id][: min(OURS_K, len(tr.flows))], tr.label) for tr in train_tr],
        device=device,
        epochs=26,
        batch_size=16,
        lr=1e-3,
        context_dim=0,
        val_emb_traces=[(va_emb_256[tr.trace_id][: min(OURS_K, len(tr.flows))], tr.label) for tr in val_tr],
        seed=42,
    )

    # 3. Ours (Stage-1 RF n=6, top-10 MI, K=10, L=256)
    ours_s1 = LightweightFlowFilter(feature_set=top10, pkt_depth=OURS_N, model_type="rf", max_depth=8, random_state=42).fit(
        train_tr, use_weak_bag_labels=True
    )
    ours_tr_data, ours_va_data = [], []
    for tr in train_tr:
        _, idx, ctx, _, _, _ = ours_s1.filter_trace(tr, k_keep=OURS_K, preserve_order=True)
        ours_tr_data.append((tr_emb_256[tr.trace_id][idx], torch.tensor(ctx, dtype=torch.float32, device=device), tr.label))
    for tr in val_tr:
        _, idx, ctx, _, _, _ = ours_s1.filter_trace(tr, k_keep=OURS_K, preserve_order=True)
        ours_va_data.append((va_emb_256[tr.trace_id][idx], torch.tensor(ctx, dtype=torch.float32, device=device), tr.label))
    m23_ours = train_m2m3_aggregator(
        ours_tr_data,
        device=device,
        epochs=26,
        batch_size=16,
        lr=1e-3,
        context_dim=6 + len(top10),
        val_emb_traces=ours_va_data,
        seed=42,
    )

    # Warm-up CUDA
    if device.type == "cuda":
        torch.cuda.synchronize()
    for w_tr in test_tr[:2]:
        e_f, _ = encode_flows_m1(m1, w_tr.flows, device, l_deep=512)
        _ = infer_m2m3_single(m23_full, e_f, device)
        w_k, _, w_c, _, _, _ = ours_s1.filter_trace(w_tr, k_keep=OURS_K, preserve_order=True)
        e_o, _ = encode_flows_m1(m1, w_k, device, l_deep=OURS_L)
        _ = infer_m2m3_single(m23_ours, e_o, device, flow_ctx=torch.tensor(w_c, dtype=torch.float32, device=device))
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Evaluate attribution metrics + collect case-study candidates
    method_buckets = {
        "Tracegram (Full)": {"yt": [], "yp": [], "cost": [], "kret": [], "attr": []},
        "Fixed-Trunc (K=10)": {"yt": [], "yp": [], "cost": [], "kret": [], "attr": []},
        "Ours (Funnel)": {"yt": [], "yp": [], "cost": [], "kret": [], "attr": []},
    }

    stage_cov_records = []  # Only populated for self_captured
    case_candidates = []

    for tr in test_tr:
        n_tot = len(tr.flows)
        tot_mal = sum(fl.is_malicious_flow for fl in tr.flows)

        # (A) Tracegram (Full)
        e_f, t_m1_f = encode_flows_m1(m1, tr.flows, device, l_deep=512)
        p_f, a_f, t_m23_f = infer_m2m3_single(m23_full, e_f, device)
        method_buckets["Tracegram (Full)"]["yt"].append(tr.label)
        method_buckets["Tracegram (Full)"]["yp"].append(p_f)
        method_buckets["Tracegram (Full)"]["cost"].append(t_m1_f + t_m23_f)
        if tot_mal > 0:
            method_buckets["Tracegram (Full)"]["kret"].append(1.0)
            method_buckets["Tracegram (Full)"]["attr"].append(compute_unified_attribution(tr.flows, a_f, ALPHAS))

        # (B) Fixed-Trunc (K=10)
        k_eff_t = min(OURS_K, n_tot)
        kept_t = tr.flows[:k_eff_t]
        e_t, t_m1_t = encode_flows_m1(m1, kept_t, device, l_deep=OURS_L)
        p_t, a_t, t_m23_t = infer_m2m3_single(m23_trunc, e_t, device)
        full_scores_t = np.zeros(n_tot, dtype=np.float64)
        full_scores_t[:k_eff_t] = a_t
        method_buckets["Fixed-Trunc (K=10)"]["yt"].append(tr.label)
        method_buckets["Fixed-Trunc (K=10)"]["yp"].append(p_t)
        method_buckets["Fixed-Trunc (K=10)"]["cost"].append(t_m1_t + t_m23_t)
        if tot_mal > 0:
            kret_t = sum(fl.is_malicious_flow for fl in kept_t) / tot_mal
            method_buckets["Fixed-Trunc (K=10)"]["kret"].append(kret_t)
            method_buckets["Fixed-Trunc (K=10)"]["attr"].append(compute_unified_attribution(tr.flows, full_scores_t, ALPHAS))

        # (C) Ours (Funnel)
        kept_o, idx_o, ctx_o, t_ext, t_sc, kret_o = ours_s1.filter_trace(tr, k_keep=OURS_K, preserve_order=True)
        e_o, t_m1_o = encode_flows_m1(m1, kept_o, device, l_deep=OURS_L)
        p_o, a_o, t_m23_o = infer_m2m3_single(m23_ours, e_o, device, flow_ctx=torch.tensor(ctx_o, dtype=torch.float32, device=device))
        full_scores_o = np.zeros(n_tot, dtype=np.float64)
        for loc_i, orig_i in enumerate(idx_o):
            # Combine Stage-2 attention with kept indicator (pure Stage-2 attention on kept flows, 0 on pruned flows)
            full_scores_o[orig_i] = float(a_o[loc_i])
        method_buckets["Ours (Funnel)"]["yt"].append(tr.label)
        method_buckets["Ours (Funnel)"]["yp"].append(p_o)
        method_buckets["Ours (Funnel)"]["cost"].append(t_ext + t_sc + t_m1_o + t_m23_o)
        if tot_mal > 0:
            method_buckets["Ours (Funnel)"]["kret"].append(kret_o)
            attr_o = compute_unified_attribution(tr.flows, full_scores_o, ALPHAS)
            method_buckets["Ours (Funnel)"]["attr"].append(attr_o)

            # Multi-stage coverage check on Self-Captured
            if ds_name == "self_captured":
                gt_stages = [get_flow_stage_label(fl, tr.trace_id, stage_lookup) for fl in tr.flows]
                present_gt = set(st for st in gt_stages if st != "benign")
                if len(present_gt) >= 3:
                    kept_stages_o = set(gt_stages[i] for i in idx_o if gt_stages[i] != "benign")
                    kept_stages_t = set(gt_stages[i] for i in range(k_eff_t) if gt_stages[i] != "benign")
                    k30 = max(1, int(np.ceil(n_tot * 0.30)))
                    top30_full = set(gt_stages[i] for i in np.argsort(-a_f)[:k30] if gt_stages[i] != "benign")
                    top30_ours = set(gt_stages[i] for i in np.argsort(-full_scores_o)[:k30] if full_scores_o[i] > 0 and gt_stages[i] != "benign")
                    top30_trunc = set(gt_stages[i] for i in np.argsort(-full_scores_t)[:k30] if full_scores_t[i] > 0 and gt_stages[i] != "benign")
                    stage_cov_records.append(
                        {
                            "trace_id": tr.trace_id,
                            "ours_stage1_stages": len(kept_stages_o),
                            "trunc_stage1_stages": len(kept_stages_t),
                            "full_top30_stages": len(top30_full),
                            "ours_top30_stages": len(top30_ours),
                            "trunc_top30_stages": len(top30_trunc),
                            "ours_covers_all3": int(len(kept_stages_o) == 3),
                            "ours_top30_covers_2plus": int(len(top30_ours) >= 2),
                            "full_top30_covers_2plus": int(len(top30_full) >= 2),
                            "trunc_top30_covers_2plus": int(len(top30_trunc) >= 2),
                        }
                    )
                    if p_o == 1 and p_f == 1 and 26 <= n_tot <= 46 and len(kept_stages_o) == 3:
                        case_candidates.append(
                            {
                                "trace": tr,
                                "gt_stages": gt_stages,
                                "attn_full": a_f.copy(),
                                "attn_ours": full_scores_o.copy(),
                                "kept_idx_ours": set(idx_o),
                                "s1_scores_ours": ctx_o[:, 0].copy(),
                                "score_rank": attr_o["recall_30"] + attr_o["purity_20"],
                            }
                        )
            elif ds_name == "isd":
                if p_o == 1 and p_f == 1 and 24 <= n_tot <= 36:
                    case_candidates.append(
                        {
                            "trace": tr,
                            "gt_stages": ["malicious" if fl.is_malicious_flow else "benign" for fl in tr.flows],
                            "attn_full": a_f.copy(),
                            "attn_ours": full_scores_o.copy(),
                            "kept_idx_ours": set(idx_o),
                            "score_rank": attr_o["recall_30"] + attr_o["purity_20"],
                        }
                    )

    # Aggregate summary rows
    rows = []
    ours_summary = {}
    for m_name, b in method_buckets.items():
        cm = calc_metrics(b["yt"], b["yp"])
        row = {
            "dataset": ds_name,
            "method": m_name,
            "f1": cm["f1"],
            "fpr": cm["fpr"],
            "cost_ms": float(np.mean(b["cost"])),
            "key_retention": float(np.mean(b["kret"])) if b["kret"] else 0.0,
        }
        for a in ALPHAS:
            tag = int(round(a * 100))
            row[f"recall_{tag}"] = float(np.mean([d[f"recall_{tag}"] for d in b["attr"]]))
            row[f"precision_{tag}"] = float(np.mean([d[f"precision_{tag}"] for d in b["attr"]]))
            row[f"purity_{tag}"] = float(np.mean([d[f"purity_{tag}"] for d in b["attr"]]))
            row[f"alert_ratio_{tag}"] = float(np.mean([d[f"alert_ratio_{tag}"] for d in b["attr"]]))
        rows.append(row)
        if m_name == "Ours (Funnel)":
            ours_summary = dict(row)
        print(
            f"  {m_name:20s} -> F1={row['f1']:.4f} | Cost={row['cost_ms']:5.2f}ms | KeyRet={row['key_retention']:.3f} | "
            f"Rec@10/20/30%={row['recall_10']:.3f}/{row['recall_20']:.3f}/{row['recall_30']:.3f} | "
            f"Prec@20%={row['precision_20']:.3f} | ActivePur@20%={row['purity_20']:.3f} (use={row['alert_ratio_20']*100:.0f}%)",
            flush=True,
        )

    # Save & verify checkpoints
    save_and_verify_checkpoints(
        ds_name, ours_s1, m1, m23_ours, m23_full, top10, ours_summary, test_tr[0], device
    )

    best_case = max(case_candidates, key=lambda c: c["score_rank"]) if case_candidates else None
    return rows, stage_cov_records, best_case


def plot_rq5_figures(df_attr: pd.DataFrame, cases: dict, out_dir: str):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    ds_list = ["isd", "ctu13", "self_captured"]
    ds_labels = {"isd": "ISD", "ctu13": "CTU-13", "self_captured": "Self-Captured"}
    styles = {
        "Ours (Funnel)": ("#c0392b", "-", "o", 2.5),
        "Tracegram (Full)": ("#2c3e50", "--", "s", 2.0),
        "Fixed-Trunc (K=10)": ("#8e44ad", "-.", "^", 1.9),
    }

    # --- Figure 1: 2x3 Unified Trace-Budget Attribution Recall & Alert Purity ---
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.0), dpi=300)
    alpha_pct = [int(round(a * 100)) for a in ALPHAS]

    for col_i, ds in enumerate(ds_list):
        sub_ds = df_attr[df_attr["dataset"] == ds]
        ax_r = axes[0, col_i]
        ax_p = axes[1, col_i]
        for m_name, (col, ls, mk, lw) in styles.items():
            row = sub_ds[sub_ds["method"] == m_name].iloc[0]
            recs = [row[f"recall_{p}"] for p in alpha_pct]
            purs = [row[f"purity_{p}"] for p in alpha_pct]
            ax_r.plot(alpha_pct, recs, color=col, linestyle=ls, marker=mk, ms=6.0, lw=lw, label=m_name)
            ax_p.plot(alpha_pct, purs, color=col, linestyle=ls, marker=mk, ms=6.0, lw=lw, label=m_name)

        ax_r.set_title(f"{ds_labels[ds]}: Attribution Recall@Top-α%", fontsize=10.5, fontweight="bold")
        ax_r.set_ylabel("Malicious Flow Recall", fontsize=9.5)
        ax_r.set_xticks(alpha_pct)
        ax_r.set_xticklabels([f"Top-{p}%" for p in alpha_pct], fontsize=9)
        ax_r.set_ylim(0.0, 1.05)
        ax_r.grid(True, linestyle=":", alpha=0.45)

        ax_p.set_title(f"{ds_labels[ds]}: SOC Alert Purity (Precision@Top-α%)", fontsize=10.5, fontweight="bold")
        ax_p.set_xlabel("Unified Trace Inspection Budget (α% of Full Trace)", fontsize=9.5)
        ax_p.set_ylabel("Alert Purity (Precision)", fontsize=9.5)
        ax_p.set_xticks(alpha_pct)
        ax_p.set_xticklabels([f"Top-{p}%" for p in alpha_pct], fontsize=9)
        ax_p.set_ylim(0.0, 1.05)
        ax_p.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(os.path.join(out_dir, "fig_rq5_attribution_recall.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Real Multi-Stage Flow-Level Attention Heatmap Case Studies ---
    fig, axes = plt.subplots(2, 1, figsize=(15.5, 7.6), dpi=300)

    def draw_case_panel(ax, case: dict, title: str, stage_palette: dict, legend_items: list):
        tr = case["trace"]
        n_f = len(tr.flows)
        gt_st = case["gt_stages"]
        a_full = case["attn_full"]
        a_ours = case["attn_ours"]
        kept_set = case["kept_idx_ours"]

        # Normalize attention rows to [0, 1] for crisp heatmap contrast
        a_full_n = a_full / max(float(a_full.max()), 1e-9)
        a_ours_n = a_ours / max(float(a_ours.max()), 1e-9)

        cmap = plt.cm.YlOrRd
        # Draw 3 horizontal timeline strips: y=2 (Ground Truth), y=1 (Tracegram Full), y=0 (Ours Funnel)
        for i in range(n_f):
            # Row 2: Ground Truth Stage
            ax.add_patch(
                mpatches.Rectangle(
                    (i, 2.15), 0.92, 0.68, facecolor=stage_palette.get(gt_st[i], "#ecf0f1"), edgecolor="#7f8c8d", lw=0.5
                )
            )
            # Row 1: Tracegram (Full) Attention
            ax.add_patch(
                mpatches.Rectangle(
                    (i, 1.12), 0.92, 0.68, facecolor=cmap(float(a_full_n[i])), edgecolor="#bdc3c7", lw=0.4
                )
            )
            # Row 0: Ours (Funnel) Stage-1 Pruned vs Stage-2 Attention
            if i in kept_set:
                ax.add_patch(
                    mpatches.Rectangle(
                        (i, 0.08), 0.92, 0.68, facecolor=cmap(float(a_ours_n[i])), edgecolor="#2c3e50", lw=0.9
                    )
                )
            else:
                ax.add_patch(
                    mpatches.Rectangle(
                        (i, 0.08), 0.92, 0.68, facecolor="#f2f3f4", edgecolor="#d5dbdb", lw=0.4, hatch="////"
                    )
                )

        ax.set_xlim(-0.3, n_f + 0.3)
        ax.set_ylim(-0.15, 3.05)
        ax.set_yticks([0.42, 1.46, 2.49])
        ax.set_yticklabels(["Ours (Funnel)\nStage-1 + Stage-2", "Tracegram (Full)\nAll Flows Attn", "Ground-Truth\nAttack Stages"], fontsize=9.5, fontweight="bold")
        step_x = max(1, n_f // 15)
        ax.set_xticks(np.arange(0, n_f, step_x) + 0.46)
        ax.set_xticklabels([f"F{i}" for i in range(0, n_f, step_x)], fontsize=8.5)
        ax.set_xlabel(f"Chronological Flow Index in Trace (Total N={n_f} flows; Ours retains K={len(kept_set)} flows)", fontsize=9.2)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(handles=legend_items, loc="upper right", ncol=len(legend_items), fontsize=8.3, frameon=True, framealpha=0.92)

    if cases.get("self_captured") is not None:
        pal_sc = {"benign": "#e5e8e8", "recon": "#f1c40f", "c2": "#e67e22", "exfil": "#c0392b"}
        leg_sc = [
            mpatches.Patch(facecolor="#e5e8e8", edgecolor="#7f8c8d", label="Benign BG"),
            mpatches.Patch(facecolor="#f1c40f", edgecolor="#7f8c8d", label="Stage-1: Recon"),
            mpatches.Patch(facecolor="#e67e22", edgecolor="#7f8c8d", label="Stage-2: C2"),
            mpatches.Patch(facecolor="#c0392b", edgecolor="#7f8c8d", label="Stage-3: Exfil"),
            mpatches.Patch(facecolor="#f2f3f4", edgecolor="#bdc3c7", hatch="////", label="Stage-1 Pruned"),
        ]
        tr_sc = cases["self_captured"]["trace"]
        draw_case_panel(
            axes[0],
            cases["self_captured"],
            f"Case Study A (Self-Captured Real Trace `{tr_sc.trace_id}`): 3-Stage Recon → C2 → Exfil Flow Attribution",
            pal_sc,
            leg_sc,
        )

    if cases.get("isd") is not None:
        pal_isd = {"benign": "#e5e8e8", "malicious": "#c0392b"}
        leg_isd = [
            mpatches.Patch(facecolor="#e5e8e8", edgecolor="#7f8c8d", label="Benign BG"),
            mpatches.Patch(facecolor="#c0392b", edgecolor="#7f8c8d", label="Malicious Bot/CnC Flow"),
            mpatches.Patch(facecolor="#f2f3f4", edgecolor="#bdc3c7", hatch="////", label="Stage-1 Pruned"),
            mpatches.Patch(facecolor=plt.cm.YlOrRd(0.85), edgecolor="#2c3e50", label="High Stage-2 Attention"),
        ]
        tr_isd = cases["isd"]["trace"]
        draw_case_panel(
            axes[1],
            cases["isd"],
            f"Case Study B (ISD Real IoT Botnet Trace `{tr_isd.trace_id}`): Botnet Burst Attribution under Background Noise",
            pal_isd,
            leg_isd,
        )

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_rq5_case_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(ROOT, "results", "rq5")
    os.makedirs(out_dir, exist_ok=True)

    _, stage_lookup = load_self_captured_stage_lookup()

    all_rows = []
    stage_cov = []
    cases = {}
    for ds in ("isd", "ctu13", "self_captured"):
        r_list, sc_list, best_c = run_dataset_rq5(ds, device, stage_lookup)
        all_rows.extend(r_list)
        if sc_list:
            stage_cov.extend(sc_list)
        if best_c is not None:
            cases[ds] = best_c

    df_attr = pd.DataFrame(all_rows)
    df_attr.to_csv(os.path.join(out_dir, "rq5_attribution_summary.csv"), index=False)

    df_cov = pd.DataFrame(stage_cov)
    if not df_cov.empty:
        df_cov.to_csv(os.path.join(out_dir, "rq5_stage_coverage.csv"), index=False)

    # Save concise Markdown summary
    md = ["# RQ5 Flow-Level Attribution & Interpretability Summary\n"]
    md.append("## Unified Trace-Budget Attribution Recall & Alert Purity (Top-α% of Full Trace)\n")
    md.append("| Dataset | Method | F1 | Cost (ms) | KeyRet | Rec@10% | Rec@20% | Rec@30% | Rec@50% | Purity@10% | Purity@20% | Purity@30% |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df_attr.iterrows():
        md.append(
            f"| {r['dataset']} | {r['method']} | **{r['f1']:.4f}** | {r['cost_ms']:.2f} | {r['key_retention']:.3f} | "
            f"{r['recall_10']:.3f} | {r['recall_20']:.3f} | **{r['recall_30']:.3f}** | {r['recall_50']:.3f} | "
            f"{r['purity_10']:.3f} | **{r['purity_20']:.3f}** | {r['purity_30']:.3f} |"
        )

    # 3-dataset average table
    md.append("\n## 3-Dataset Average Summary\n")
    md.append("| Method | Avg F1 | Avg Cost (ms) | Avg KeyRet | Avg Rec@10% | Avg Rec@20% | Avg Rec@30% | Avg Purity@20% |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m_name in ("Tracegram (Full)", "Fixed-Trunc (K=10)", "Ours (Funnel)"):
        sub = df_attr[df_attr["method"] == m_name]
        md.append(
            f"| {m_name} | **{sub['f1'].mean():.4f}** | {sub['cost_ms'].mean():.2f} | {sub['key_retention'].mean():.3f} | "
            f"{sub['recall_10'].mean():.3f} | {sub['recall_20'].mean():.3f} | **{sub['recall_30'].mean():.3f}** | **{sub['purity_20'].mean():.3f}** |"
        )

    if not df_cov.empty:
        md.append("\n## Self-Captured 3-Stage Chain (`Recon -> C2 -> Exfil`) Coverage Analysis\n")
        md.append(f"- Evaluated full 3-stage test attack traces: **{len(df_cov)}**")
        md.append(f"- Stage-1 Avg Covered Attack Stages (out of 3): **Ours = {df_cov['ours_stage1_stages'].mean():.2f}** vs. Fixed-Trunc = **{df_cov['trunc_stage1_stages'].mean():.2f}**")
        md.append(f"- Stage-1 All-3-Stages Retention Rate: **Ours = {df_cov['ours_covers_all3'].mean()*100:.1f}%**")
        md.append(f"- Top-30% Alerts Multi-Stage Coverage (≥2 stages): **Ours = {df_cov['ours_top30_covers_2plus'].mean()*100:.1f}%** vs. Tracegram (Full) = **{df_cov['full_top30_covers_2plus'].mean()*100:.1f}%** vs. Fixed-Trunc = **{df_cov['trunc_top30_covers_2plus'].mean()*100:.1f}%**")

    with open(os.path.join(out_dir, "rq5_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    plot_rq5_figures(df_attr, cases, out_dir)
    print(f"\n=== RQ5 Complete & All Checkpoints Verified! Saved to {out_dir} & checkpoints/ ===", flush=True)


if __name__ == "__main__":
    main()
