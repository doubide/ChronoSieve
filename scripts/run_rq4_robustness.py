"""RQ4 Formal Experiment: Robustness under High Background Traffic Ratios (0%-88%) & Traffic Perturbations.

Evaluates 5 representative methods trained ONCE on the standard 72%-background training set
(zero-shot robustness under test-time environment shifts; zero train/test leakage):
  1. Single-Flow RF      : Lightweight RF over all 18 behavioral features (val-tuned alert ratio)
  2. CATO-SingleFlow     : MI-selected lightweight single-flow classifier (n=6, top-8 features)
  3. Tracegram (Full)    : Full cross-flow M1 + M2/M3 over ALL flows in trace
  4. Fixed-Trunc (K=10)  : Naive arrival-order First-10 flows -> M1 + M2/M3
  5. Ours (Funnel, K=10) : Cost-aware Stage-1 RF + order-preserving Top-10 + Stage-2 M1/M2/M3

Two stress tests across ISD, CTU-13, and Self-Captured:
  - Part A: Background Traffic Ratio Sweep `bg_ratio in [0.00, 0.30, 0.50, 0.70, 0.80, 0.88]`
            (measuring both F1/FPR resilience AND End-to-End Latency scaling under heavy congestion)
  - Part B: Traffic Perturbation Sweep (Tracegram Appendix A.5 style):
            (i)  Synchronized Random Packet Loss `p in [0%, 10%, 20%, 30%]`
            (ii) Random Flow Drop `p in [0%, 10%, 20%, 30%]`

Generates:
  - results/rq4/rq4_bg_robustness.csv
  - results/rq4/rq4_perturb_robustness.csv
  - results/rq4/rq4_summary.md
  - results/rq4/fig_rq4_bg_robustness.png (2x3: F1 & E2E Latency vs. Background Traffic Ratio)
  - results/rq4/fig_rq4_perturb_robustness.png (2x3: F1 vs. Packet Loss & Flow Drop)
"""

import os
import random
import sys
import time
import warnings
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cost_aware_tracegram.data_loader import FlowRecord, TraceRecord
from cost_aware_tracegram.datasets import _clone_with_ts, load_dataset_splits
from cost_aware_tracegram.stage1_filter import (
    CANDIDATE_FLOW_FEATURES,
    LightweightFlowFilter,
    compute_feature_mi,
)
from cost_aware_tracegram.stage2_tracegram import (
    build_m1_flow_encoder,
    encode_flows_m1,
    fine_tune_m1_encoder,
    infer_m2m3_single,
    pretrain_m1_autoregressive,
    train_m2m3_aggregator,
)


BG_RATIOS = [0.00, 0.30, 0.50, 0.70, 0.80, 0.88]
PERTURB_RATES = [0.00, 0.10, 0.20, 0.30]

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


def synthesize_bg_test_set(
    test_traces: List[TraceRecord], target_bg: float, seed: int = 123
) -> List[TraceRecord]:
    """Adjust ONLY the held-out test split's background traffic ratio using test-split benign flows.

    For attack traces, preserves all malicious flows and injects pure benign background flows
    (sampled strictly from held-out test attack-trace background, avoiding decoy/lookalike
    contamination) to reach `target_bg`. For benign traces, matches the attack traces' total-flow
    distribution to prevent length-shortcut leakage: when `target_len > len(tr.flows)`, all
    original flows are retained and padded with pure benign background flows; when
    `target_len <= len(tr.flows)` (e.g., at low `target_bg` such as 0% or 50%), the benign trace
    is uniformly subsampled in time order to `target_len`, which also reduces the count of
    original decoy/lookalike flows in that trace.
    """
    rng = random.Random(seed + int(round(target_bg * 1000)))

    # Pure benign flows strictly from held-out test ATTACK traces' background (is_malicious_flow == 0),
    # guaranteeing ZERO decoy/lookalike contamination and ZERO train/test leakage across all 3 datasets!
    ben_pool = [fl for tr in test_traces if tr.label == 1 for fl in tr.flows if fl.is_malicious_flow == 0]
    if not ben_pool:
        ben_pool = [fl for tr in test_traces for fl in tr.flows if fl.is_malicious_flow == 0]

    # First construct attack traces to know the target total flow distribution
    att_traces: List[TraceRecord] = []
    att_lengths: List[int] = []
    for tr in test_traces:
        if tr.label != 1:
            continue
        mal_flows = [fl for fl in tr.flows if fl.is_malicious_flow == 1]
        if not mal_flows:
            mal_flows = tr.flows[:5]
        n_mal = len(mal_flows)
        n_bg = 0 if target_bg <= 1e-6 else int(round(n_mal * target_bg / max(1.0 - target_bg, 0.05)))
        t_min = min(fl.start_ts for fl in tr.flows)
        t_max = max(fl.start_ts for fl in tr.flows)
        span = max(t_max - t_min, 1.0)

        events = list(mal_flows)
        for _ in range(n_bg):
            bg_fl = rng.choice(ben_pool)
            events.append(_clone_with_ts(bg_fl, rng.uniform(t_min, t_min + span), is_mal=0))
        events.sort(key=lambda f: f.start_ts)
        att_lengths.append(len(events))
        att_traces.append(
            TraceRecord(
                trace_id=f"{tr.trace_id}_bg{int(target_bg*100)}",
                flows=events,
                label=1,
                bg_ratio=n_bg / max(len(events), 1),
            )
        )

    # Now construct benign traces matched in total length to attack traces at this target_bg
    ben_traces: List[TraceRecord] = []
    for idx_b, tr in enumerate(test_traces):
        if tr.label != 0:
            continue
        target_len = att_lengths[idx_b % len(att_lengths)] if att_lengths else len(tr.flows)
        target_len = max(4, target_len)
        t_min = min(fl.start_ts for fl in tr.flows)
        t_max = max(fl.start_ts for fl in tr.flows)
        span = max(t_max - t_min, 1.0)

        if target_len <= len(tr.flows):
            # Subsample benign trace uniformly to target_len (preserving original time ordering)
            chosen = sorted(rng.sample(range(len(tr.flows)), target_len))
            events = [tr.flows[i] for i in chosen]
        else:
            events = list(tr.flows)
            extra = target_len - len(events)
            for _ in range(extra):
                bg_fl = rng.choice(ben_pool)
                events.append(_clone_with_ts(bg_fl, rng.uniform(t_min, t_min + span), is_mal=0))
            events.sort(key=lambda f: f.start_ts)
        ben_traces.append(
            TraceRecord(
                trace_id=f"{tr.trace_id}_bg{int(target_bg*100)}",
                flows=events,
                label=0,
                bg_ratio=1.0,
            )
        )

    combined = att_traces + ben_traces
    rng.shuffle(combined)
    return combined


def drop_packets_from_flow(fl: FlowRecord, drop_rate: float, rng: random.Random, max_tokens: int = 512) -> FlowRecord:
    """Synchronized physical packet drop on BOTH fl.pkts and fl.tokens (Tracegram M0 [HEAD]=256 chunks)."""
    if drop_rate <= 0.0 or len(fl.pkts) <= 1:
        return fl

    n_pkts = len(fl.pkts)
    keep_idx = [i for i in range(n_pkts) if rng.random() >= drop_rate]
    if not keep_idx:
        keep_idx = [0]
    new_pkts = [fl.pkts[i] for i in keep_idx]

    # Split M0 tokens into per-packet segments starting with [HEAD]=256
    toks = fl.tokens
    body = toks[1:-1] if (len(toks) >= 2 and toks[0] == 259 and toks[-1] == 257) else list(toks)
    segments = []
    cur = []
    for tok in body:
        if tok == 256:
            if cur:
                segments.append(cur)
            cur = [256]
        else:
            cur.append(tok)
    if cur:
        segments.append(cur)

    keep_set = set(keep_idx)
    import struct as _struct
    new_tokens = [259]
    last_kept_ts = None
    for idx_s, seg in enumerate(segments):
        if idx_s in keep_set:
            seg_copy = list(seg)
            # Recompute exact 8-byte big-endian float inter-packet delta-t (bytes 2..10 after [HEAD]=256, link_tok)
            if idx_s < len(fl.pkts) and len(seg_copy) >= 10:
                cur_ts = float(fl.pkts[idx_s][0])
                dt = 0.0 if last_kept_ts is None else max(0.0, cur_ts - last_kept_ts)
                last_kept_ts = cur_ts
                seg_copy[2:10] = list(_struct.pack(">d", dt))
            new_tokens.extend(seg_copy)
            if len(new_tokens) >= max_tokens:
                break
    if len(new_tokens) <= 1 and segments:
        new_tokens.extend(segments[0])
    new_tokens = new_tokens[: max_tokens - 1] + [257]

    dt_shift = max(0.0, float(new_pkts[0][0] - fl.pkts[0][0]))
    return FlowRecord(
        flow_id=fl.flow_id,
        start_ts=fl.start_ts + dt_shift,
        pkts=new_pkts,
        tokens=new_tokens,
        is_malicious_flow=fl.is_malicious_flow,
        src_ip=fl.src_ip,
        dst_ip=fl.dst_ip,
    )


def perturb_test_traces(
    test_traces: List[TraceRecord], mode: str, rate: float, seed: int = 321
) -> List[TraceRecord]:
    """Apply packet-loss or flow-drop perturbation to held-out test traces."""
    if rate <= 0.0:
        return test_traces
    rng = random.Random(seed + int(round(rate * 1000)))
    out = []
    for tr in test_traces:
        if mode == "pkt_loss":
            new_flows = [drop_packets_from_flow(fl, rate, rng) for fl in tr.flows]
            new_flows.sort(key=lambda f: f.start_ts)
        elif mode == "flow_drop":
            kept = [fl for fl in tr.flows if rng.random() >= rate]
            if len(kept) < 2:
                kept = tr.flows[:2]
            new_flows = kept
        else:
            raise ValueError(mode)
        out.append(TraceRecord(trace_id=tr.trace_id, flows=new_flows, label=tr.label, bg_ratio=tr.bg_ratio))
    return out


def tune_singleflow_ratio(filt: LightweightFlowFilter, val_traces: List[TraceRecord]) -> float:
    best_r, best_f1 = 0.15, -1.0
    for r in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        y_t = [tr.label for tr in val_traces]
        y_p = [filt.predict_trace_single_flow_baseline(tr, prob_threshold=0.5, min_alert_ratio=r)[0] for tr in val_traces]
        f1 = float(f1_score(y_t, y_p, average="binary", zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_r = r
    return best_r


def run_dataset_rq4(ds_name: str, device: torch.device) -> Tuple[List[dict], List[dict]]:
    print(f"\n======================================================================")
    print(f"=== RQ4 Robustness Stress Test on Dataset: {ds_name.upper()} ===")
    print(f"======================================================================", flush=True)

    train_tr, val_tr, test_tr = load_dataset_splits(ds_name, bg_ratio=0.72, hard_crossflow=True, seed=42, use_cache=True)
    mi = compute_feature_mi(train_tr, CANDIDATE_FLOW_FEATURES, pkt_depth=15)
    top10 = [f for f, _ in sorted(mi.items(), key=lambda kv: -kv[1])[:TOP_F_COUNT]]
    top8 = top10[:8]

    # 1. Single-Flow RF (all 18 features, n=15)
    sf_rf = LightweightFlowFilter(feature_set=CANDIDATE_FLOW_FEATURES, pkt_depth=15, model_type="rf", max_depth=8, random_state=42).fit(
        train_tr, use_weak_bag_labels=True
    )
    sf_rf_ratio = tune_singleflow_ratio(sf_rf, val_tr)

    # 2. CATO-SingleFlow (top-8 MI features, n=6, shallow DT/RF)
    cato_sf = LightweightFlowFilter(feature_set=top8, pkt_depth=6, model_type="rf", max_depth=6, random_state=42).fit(
        train_tr, use_weak_bag_labels=True
    )
    cato_sf_ratio = tune_singleflow_ratio(cato_sf, val_tr)

    # Shared M1 (Tracegram Stage-0 pretraining + Stage-1 denoised fine-tuning)
    m1_full = build_m1_flow_encoder(vocab_size=260, max_seq_len=512, depth=2, dim=256, heads=4, num_classes=2)
    t0 = time.time()
    pretrain_m1_autoregressive(m1_full, train_tr, device=device, max_len=512, steps=50, batch_size=16, lr=1e-3, seed=42)
    ft_loss = fine_tune_m1_encoder(
        m1_full, train_tr, device=device, max_len=512, steps=120, batch_size=16, lr=8e-4, seed=42, flow_filter=sf_rf, filter_top_k=10
    )
    print(f"M1 ready in {time.time()-t0:.1f}s (loss={ft_loss:.4f})", flush=True)

    tr_emb_512 = {tr.trace_id: encode_flows_m1(m1_full, tr.flows, device, l_deep=512)[0] for tr in train_tr}
    va_emb_512 = {tr.trace_id: encode_flows_m1(m1_full, tr.flows, device, l_deep=512)[0] for tr in val_tr}
    tr_emb_256 = {tr.trace_id: encode_flows_m1(m1_full, tr.flows, device, l_deep=OURS_L)[0] for tr in train_tr}
    va_emb_256 = {tr.trace_id: encode_flows_m1(m1_full, tr.flows, device, l_deep=OURS_L)[0] for tr in val_tr}

    # 3. Tracegram (Full: all flows, L=512)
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

    # 4. Fixed-Trunc (First-K=10 flows, L=256)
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

    # 5. Ours (Stage-1 RF n=6, top-10 features, K=10, L=256)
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

    # 6. Strict paired ablation: Ours w/o Stage-1 Context (identical emb_ln + ctx_proj architecture, zeroed context signal)
    m23_ours_noctx = train_m2m3_aggregator(
        [(embs, torch.zeros_like(ctx), y) for embs, ctx, y in ours_tr_data],
        device=device,
        epochs=26,
        batch_size=16,
        lr=1e-3,
        context_dim=6 + len(top10),
        val_emb_traces=[(embs, torch.zeros_like(ctx), y) for embs, ctx, y in ours_va_data],
        seed=42,
    )

    def evaluate_all_methods(eval_traces: List[TraceRecord]) -> List[dict]:
        res_list = []
        avg_flows = float(np.mean([len(tr.flows) for tr in eval_traces]))

        # Warm up CUDA shapes on eval_traces[:2]
        if device.type == "cuda":
            torch.cuda.synchronize()
        for w_tr in eval_traces[:2]:
            embs_w, _ = encode_flows_m1(m1_full, w_tr.flows, device, l_deep=512)
            _ = infer_m2m3_single(m23_full, embs_w, device)
            w_kept, _, w_ctx, _, _, _ = ours_s1.filter_trace(w_tr, k_keep=OURS_K, preserve_order=True)
            embs_o, _ = encode_flows_m1(m1_full, w_kept, device, l_deep=OURS_L)
            w_ctx_t = torch.tensor(w_ctx, dtype=torch.float32, device=device)
            _ = infer_m2m3_single(m23_ours, embs_o, device, flow_ctx=w_ctx_t)
            _ = infer_m2m3_single(m23_ours_noctx, embs_o, device, flow_ctx=torch.zeros_like(w_ctx_t))
        if device.type == "cuda":
            torch.cuda.synchronize()

        # (1) Single-Flow RF
        yt, yp, costs = [], [], []
        for tr in eval_traces:
            p, t1, t2 = sf_rf.predict_trace_single_flow_baseline(tr, prob_threshold=0.5, min_alert_ratio=sf_rf_ratio)
            yt.append(tr.label); yp.append(p); costs.append(t1 + t2)
        m = calc_metrics(yt, yp)
        m.update({"method": "Single-Flow RF", "cost_ms": float(np.mean(costs)), "key_retention": 1.0, "avg_flows": avg_flows})
        res_list.append(m)

        # (2) CATO-SingleFlow
        yt, yp, costs = [], [], []
        for tr in eval_traces:
            p, t1, t2 = cato_sf.predict_trace_single_flow_baseline(tr, prob_threshold=0.5, min_alert_ratio=cato_sf_ratio)
            yt.append(tr.label); yp.append(p); costs.append(t1 + t2)
        m = calc_metrics(yt, yp)
        m.update({"method": "CATO-SingleFlow", "cost_ms": float(np.mean(costs)), "key_retention": 1.0, "avg_flows": avg_flows})
        res_list.append(m)

        # (3) Tracegram (Full)
        yt, yp, costs = [], [], []
        for tr in eval_traces:
            embs, t_m1 = encode_flows_m1(m1_full, tr.flows, device, l_deep=512)
            p, _, t_m23 = infer_m2m3_single(m23_full, embs, device)
            yt.append(tr.label); yp.append(p); costs.append(t_m1 + t_m23)
        m = calc_metrics(yt, yp)
        m.update({"method": "Tracegram (Full)", "cost_ms": float(np.mean(costs)), "key_retention": 1.0, "avg_flows": avg_flows})
        res_list.append(m)

        # (4) Fixed-Trunc (K=10)
        yt, yp, costs, krets = [], [], [], []
        for tr in eval_traces:
            kept = tr.flows[: min(OURS_K, len(tr.flows))]
            embs, t_m1 = encode_flows_m1(m1_full, kept, device, l_deep=OURS_L)
            p, _, t_m23 = infer_m2m3_single(m23_trunc, embs, device)
            yt.append(tr.label); yp.append(p); costs.append(t_m1 + t_m23)
            tot_m = sum(fl.is_malicious_flow for fl in tr.flows)
            if tot_m > 0:
                krets.append(sum(fl.is_malicious_flow for fl in kept) / tot_m)
        m = calc_metrics(yt, yp)
        m.update({"method": "Fixed-Trunc (K=10)", "cost_ms": float(np.mean(costs)), "key_retention": float(np.mean(krets)) if krets else 0.0, "avg_flows": avg_flows})
        res_list.append(m)

        # (5) Ours (Cost-Aware Funnel) & (6) Paired Ours w/o Stage-1 Context
        yt, yp, costs, krets = [], [], [], []
        yp_nc, costs_nc = [], []
        for tr in eval_traces:
            kept, _, ctx, t_ext, t_sc, kret = ours_s1.filter_trace(tr, k_keep=OURS_K, preserve_order=True)
            embs, t_m1 = encode_flows_m1(m1_full, kept, device, l_deep=OURS_L)
            ctx_t = torch.tensor(ctx, dtype=torch.float32, device=device)
            p, _, t_m23 = infer_m2m3_single(m23_ours, embs, device, flow_ctx=ctx_t)
            p_nc, _, t_m23_nc = infer_m2m3_single(m23_ours_noctx, embs, device, flow_ctx=torch.zeros_like(ctx_t))
            yt.append(tr.label); yp.append(p); costs.append(t_ext + t_sc + t_m1 + t_m23)
            yp_nc.append(p_nc); costs_nc.append(t_ext + t_sc + t_m1 + t_m23_nc)
            if not np.isnan(kret):
                krets.append(kret)
        m = calc_metrics(yt, yp)
        m.update({"method": "Ours (Funnel)", "cost_ms": float(np.mean(costs)), "key_retention": float(np.mean(krets)) if krets else 0.0, "avg_flows": avg_flows})
        res_list.append(m)

        m_nc = calc_metrics(yt, yp_nc)
        m_nc.update({"method": "Ours (w/o Context)", "cost_ms": float(np.mean(costs_nc)), "key_retention": float(np.mean(krets)) if krets else 0.0, "avg_flows": avg_flows})
        res_list.append(m_nc)

        return res_list

    # --- Part A: Background Traffic Ratio Sweep ---
    bg_rows = []
    print("  [Part A] Background Traffic Ratio Sweep (0% -> 88%):", flush=True)
    for bg in BG_RATIOS:
        eval_set = synthesize_bg_test_set(test_tr, target_bg=bg, seed=123)
        res = evaluate_all_methods(eval_set)
        summary_str = []
        for r in res:
            r["dataset"] = ds_name
            r["bg_ratio"] = bg
            bg_rows.append(r)
            if r["method"] in ("Tracegram (Full)", "Fixed-Trunc (K=10)", "Ours (Funnel)", "CATO-SingleFlow"):
                summary_str.append(f"{r['method'].split()[0]}={r['f1']:.3f}({r['cost_ms']:.1f}ms)")
        print(f"    bg={int(bg*100):2d}% (avg_flows={res[0]['avg_flows']:5.1f}) -> " + " | ".join(summary_str), flush=True)

    # --- Part B: Traffic Perturbation Sweep (Packet Loss & Flow Drop) ---
    pt_rows = []
    print("  [Part B] Traffic Perturbation Sweep (Packet Loss & Flow Drop 0% -> 30%):", flush=True)
    for p_mode in ("pkt_loss", "flow_drop"):
        for rate in PERTURB_RATES:
            eval_set = perturb_test_traces(test_tr, mode=p_mode, rate=rate, seed=321)
            res = evaluate_all_methods(eval_set)
            summary_str = []
            for r in res:
                r["dataset"] = ds_name
                r["perturb_type"] = p_mode
                r["perturb_rate"] = rate
                pt_rows.append(r)
                if r["method"] in ("Tracegram (Full)", "Fixed-Trunc (K=10)", "Ours (Funnel)", "Ours (w/o Context)", "CATO-SingleFlow"):
                    lbl = "NoCtx" if r["method"] == "Ours (w/o Context)" else r["method"].split()[0]
                    summary_str.append(f"{lbl}={r['f1']:.3f}")
            print(f"    {p_mode:9s} {int(rate*100):2d}% -> " + " | ".join(summary_str), flush=True)

    return bg_rows, pt_rows


def plot_rq4_figures(df_bg: pd.DataFrame, df_pt: pd.DataFrame, out_dir: str):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    ds_list = ["isd", "ctu13", "self_captured"]
    ds_labels = {"isd": "ISD", "ctu13": "CTU-13", "self_captured": "Self-Captured"}
    styles = {
        "Ours (Funnel)": ("#c0392b", "-", "o", 2.5),
        "Tracegram (Full)": ("#2c3e50", "--", "s", 2.0),
        "Fixed-Trunc (K=10)": ("#8e44ad", "-.", "^", 1.9),
        "CATO-SingleFlow": ("#2980b9", ":", "D", 1.8),
        "Single-Flow RF": ("#7f8c8d", ":", "v", 1.6),
    }

    # --- Figure 1: 2x3 Background Traffic Ratio Robustness (Top: F1, Bottom: E2E Latency) ---
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.2), dpi=300)
    bg_pct = [int(b * 100) for b in BG_RATIOS]

    for col_i, ds in enumerate(ds_list):
        sub_ds = df_bg[df_bg["dataset"] == ds]
        ax_f1 = axes[0, col_i]
        ax_ms = axes[1, col_i]
        for m_name, (col, ls, mk, lw) in styles.items():
            sub = sub_ds[sub_ds["method"] == m_name].sort_values("bg_ratio")
            xs = (sub["bg_ratio"].values * 100.0)
            ax_f1.plot(xs, sub["f1"].values, color=col, linestyle=ls, marker=mk, ms=5.5, lw=lw, label=m_name)
            ax_ms.plot(xs, sub["cost_ms"].values, color=col, linestyle=ls, marker=mk, ms=5.5, lw=lw, label=m_name)

        ax_f1.set_title(f"{ds_labels[ds]}: F1 vs. Background Traffic Ratio", fontsize=10.5, fontweight="bold")
        ax_f1.set_ylabel("Test F1 Score", fontsize=9.5)
        ax_f1.set_xticks(bg_pct)
        ax_f1.set_xticklabels([f"{p}%" for p in bg_pct], fontsize=8.5)
        ax_f1.set_ylim(0.0, 1.05)
        ax_f1.grid(True, linestyle=":", alpha=0.45)

        ax_ms.set_title(f"{ds_labels[ds]}: End-to-End Latency vs. Background Ratio", fontsize=10.5, fontweight="bold")
        ax_ms.set_xlabel("Benign Background Flow Ratio (%)", fontsize=9.5)
        ax_ms.set_ylabel("Latency (ms / trace)", fontsize=9.5)
        ax_ms.set_xticks(bg_pct)
        ax_ms.set_xticklabels([f"{p}%" for p in bg_pct], fontsize=8.5)
        ax_ms.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(os.path.join(out_dir, "fig_rq4_bg_robustness.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: 2x3 Perturbation Robustness (Top: Packet Loss, Bottom: Flow Drop) ---
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.0), dpi=300)
    pt_pct = [int(p * 100) for p in PERTURB_RATES]

    for col_i, ds in enumerate(ds_list):
        sub_ds = df_pt[df_pt["dataset"] == ds]
        for row_i, (p_mode, p_title) in enumerate([("pkt_loss", "Packet Loss Rate"), ("flow_drop", "Flow Drop Rate")]):
            ax = axes[row_i, col_i]
            sub_m = sub_ds[sub_ds["perturb_type"] == p_mode]
            for m_name, (col, ls, mk, lw) in styles.items():
                sub = sub_m[sub_m["method"] == m_name].sort_values("perturb_rate")
                xs = sub["perturb_rate"].values * 100.0
                ax.plot(xs, sub["f1"].values, color=col, linestyle=ls, marker=mk, ms=5.5, lw=lw, label=m_name)
            ax.set_title(f"{ds_labels[ds]}: F1 vs. {p_title}", fontsize=10.5, fontweight="bold")
            if row_i == 1:
                ax.set_xlabel(f"{p_title} (%)", fontsize=9.5)
            ax.set_ylabel("Test F1 Score", fontsize=9.5)
            ax.set_xticks(pt_pct)
            ax.set_xticklabels([f"{p}%" for p in pt_pct], fontsize=9)
            ax.set_ylim(0.35, 1.05)
            ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(os.path.join(out_dir, "fig_rq4_perturb_robustness.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(ROOT, "results", "rq4")
    os.makedirs(out_dir, exist_ok=True)

    bg_rows, pt_rows = [], []
    for ds in ("isd", "ctu13", "self_captured"):
        b_r, p_r = run_dataset_rq4(ds, device)
        bg_rows.extend(b_r)
        pt_rows.extend(p_r)

    df_bg = pd.DataFrame(bg_rows)
    df_pt = pd.DataFrame(pt_rows)
    df_bg.to_csv(os.path.join(out_dir, "rq4_bg_robustness.csv"), index=False)
    df_pt.to_csv(os.path.join(out_dir, "rq4_perturb_robustness.csv"), index=False)

    # Build concise Markdown summary
    md = ["# RQ4 Robustness Stress Test Summary\n"]
    md.append("## Part A: High Background Traffic Ratio Stress Test (Key Points: 0%, 50%, 70%, 80%, 88%)\n")
    md.append("| Dataset | Method | bg=0% F1 (ms) | bg=50% F1 (ms) | bg=70% F1 (ms) | bg=80% F1 (ms) | bg=88% F1 (ms) | 88% Speedup vs Full |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds in ("isd", "ctu13", "self_captured"):
        sub_ds = df_bg[df_bg["dataset"] == ds]
        full_88_ms = float(sub_ds[(sub_ds["method"] == "Tracegram (Full)") & (sub_ds["bg_ratio"] == 0.88)]["cost_ms"].iloc[0])
        for m_name in ("Single-Flow RF", "CATO-SingleFlow", "Tracegram (Full)", "Fixed-Trunc (K=10)", "Ours (Funnel)"):
            sub = sub_ds[sub_ds["method"] == m_name].set_index("bg_ratio")
            cells = [f"{sub.loc[b, 'f1']:.3f} ({sub.loc[b, 'cost_ms']:.1f})" for b in (0.00, 0.50, 0.70, 0.80, 0.88)]
            sp = full_88_ms / max(float(sub.loc[0.88, "cost_ms"]), 1e-6)
            md.append(f"| {ds} | {m_name} | " + " | ".join(cells) + f" | {sp:.2f}× |")

    md.append("\n## Part B: Traffic Perturbation Robustness (3-Dataset Average F1)\n")
    md.append("| Perturbation | Method | 0% | 10% | 20% | 30% | Drop (0%→30%) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for p_mode in ("pkt_loss", "flow_drop"):
        sub_p = df_pt[df_pt["perturb_type"] == p_mode]
        for m_name in ("Single-Flow RF", "CATO-SingleFlow", "Tracegram (Full)", "Fixed-Trunc (K=10)", "Ours (Funnel)"):
            sub = sub_p[sub_p["method"] == m_name].groupby("perturb_rate")["f1"].mean()
            f0, f10, f20, f30 = float(sub.loc[0.0]), float(sub.loc[0.1]), float(sub.loc[0.2]), float(sub.loc[0.3])
            md.append(f"| {p_mode} | {m_name} | {f0:.4f} | {f10:.4f} | {f20:.4f} | **{f30:.4f}** | {f30 - f0:+.4f} |")

    with open(os.path.join(out_dir, "rq4_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    plot_rq4_figures(df_bg, df_pt, out_dir)
    print(f"\n=== RQ4 Formal Experiments Complete! Saved to {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
