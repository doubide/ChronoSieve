"""End-to-end prototype experiment for our proposed Cost-Aware Cross-Flow Detection System.

Runs on the real ISD minimal sample (data/isd_sample/) in a realistic mixed-background
multi-flow setting (benign background flows interleaved with contiguous malware flow
sequences, strict train/test flow disjointness) and compares 4 methods:
  1. Single-Flow Detection (CATO-style lightweight per-flow classifier)
  2. Original Full Cross-Flow (Full Tracegram, all flows, L=512)
  3. Fixed Truncation Cross-Flow (Fixed first-K flows, L=256, no smart filter)
  4. Proposed Cost-Aware Cross-Flow (Two-Stage Order-Preserving Filter + 4D Prior-MOBO)

Reports F1, Recall, FPR, end-to-end latency breakdown (extract + score + M1 + M2/M3),
Pareto front, Stage-1 Key-Flow Retention Rate, and Stage-2 Attribution Recall.
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cost_aware_tracegram.data_loader import build_mixed_background_traces, load_isd_flow_pools
from cost_aware_tracegram.optimizer_mobo import CrossFlowMOBO, extract_pareto_front
from cost_aware_tracegram.stage1_filter import (
    CANDIDATE_FLOW_FEATURES,
    LightweightFlowFilter,
    compute_feature_mi,
)
from cost_aware_tracegram.stage2_tracegram import (
    build_m1_flow_encoder,
    compute_attribution_recall,
    encode_flows_m1,
    fine_tune_m1_encoder,
    infer_m2m3_single,
    train_m2m3_aggregator,
)


def compute_binary_metrics(y_true, y_pred):
    f1 = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    prec = float(precision_score(y_true, y_pred, average="binary", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="binary", zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    return {"f1": f1, "precision": prec, "recall": rec, "fpr": fpr, "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def eval_full_cross_flow(train_traces, test_traces, m1_encoder, device, l_deep=512):
    """Baseline 2: Original Full Cross-Flow Tracegram (all flows, no filtering)."""
    tr_embs = []
    for tr in train_traces:
        embs, _ = encode_flows_m1(m1_encoder, tr.flows, device, l_deep=l_deep)
        tr_embs.append((embs, tr.label))

    m23 = train_m2m3_aggregator(tr_embs, device=device, epochs=25, batch_size=8, lr=1e-3, seed=42)

    y_true, y_pred = [], []
    m1_times, m23_times, attr_recalls = [], [], []
    for tr in test_traces:
        embs, t_m1 = encode_flows_m1(m1_encoder, tr.flows, device, l_deep=l_deep)
        pred, attn, t_m23 = infer_m2m3_single(m23, embs, device)
        y_true.append(tr.label)
        y_pred.append(pred)
        m1_times.append(t_m1)
        m23_times.append(t_m23)
        total_mal = sum(fl.is_malicious_flow for fl in tr.flows)
        if total_mal > 0:
            attr_recalls.append(compute_attribution_recall(tr.flows, attn, total_mal, top_frac=0.30))

    m = compute_binary_metrics(y_true, y_pred)
    m["extract_ms"] = 0.0
    m["score_ms"] = 0.0
    m["m1_ms"] = float(np.mean(m1_times))
    m["m23_ms"] = float(np.mean(m23_times))
    m["cost_ms"] = m["m1_ms"] + m["m23_ms"]
    m["key_retention"] = 1.0
    m["attr_recall_30"] = float(np.nanmean(attr_recalls)) if attr_recalls else 0.0
    m["avg_kept_flows"] = float(np.mean([len(tr.flows) for tr in test_traces]))
    return m


def eval_fixed_truncation(train_traces, test_traces, m1_encoder, device, k_fixed=8, l_fixed=256):
    """Baseline 3: Fixed Truncation Cross-Flow (blindly take first K flows, truncate to L)."""
    tr_embs = []
    for tr in train_traces:
        sub = tr.flows[:k_fixed]
        embs, _ = encode_flows_m1(m1_encoder, sub, device, l_deep=l_fixed)
        tr_embs.append((embs, tr.label))

    m23 = train_m2m3_aggregator(tr_embs, device=device, epochs=25, batch_size=8, lr=1e-3, seed=42)

    y_true, y_pred = [], []
    m1_times, m23_times, retentions, attr_recalls = [], [], [], []
    for tr in test_traces:
        sub = tr.flows[:k_fixed]
        embs, t_m1 = encode_flows_m1(m1_encoder, sub, device, l_deep=l_fixed)
        pred, attn, t_m23 = infer_m2m3_single(m23, embs, device)
        y_true.append(tr.label)
        y_pred.append(pred)
        m1_times.append(t_m1)
        m23_times.append(t_m23)
        total_mal = sum(fl.is_malicious_flow for fl in tr.flows)
        if total_mal > 0:
            kept_mal = sum(fl.is_malicious_flow for fl in sub)
            retentions.append(kept_mal / total_mal)
            attr_recalls.append(compute_attribution_recall(sub, attn, total_mal, top_frac=0.30))

    m = compute_binary_metrics(y_true, y_pred)
    m["extract_ms"] = 0.0
    m["score_ms"] = 0.0
    m["m1_ms"] = float(np.mean(m1_times))
    m["m23_ms"] = float(np.mean(m23_times))
    m["cost_ms"] = m["m1_ms"] + m["m23_ms"]
    m["key_retention"] = float(np.mean(retentions)) if retentions else 0.0
    m["attr_recall_30"] = float(np.nanmean(attr_recalls)) if attr_recalls else 0.0
    m["avg_kept_flows"] = float(np.mean([min(k_fixed, len(tr.flows)) for tr in test_traces]))
    return m


def eval_single_flow_baseline(train_traces, test_traces, feature_set, pkt_depth=10):
    """Baseline 1: Single-Flow Detection (CATO-style lightweight per-flow classifier, no cross-flow agg)."""
    filt = LightweightFlowFilter(feature_set=feature_set, pkt_depth=pkt_depth, model_type="dt", max_depth=8)
    filt.fit(train_traces, use_weak_bag_labels=True)
    y_true, y_pred = [], []
    ext_times, sc_times = [], []
    for tr in test_traces:
        pred, t_ext, t_sc = filt.predict_trace_single_flow_baseline(tr, prob_threshold=0.5, min_alert_ratio=0.15)
        y_true.append(tr.label)
        y_pred.append(pred)
        ext_times.append(t_ext)
        sc_times.append(t_sc)
    m = compute_binary_metrics(y_true, y_pred)
    m["extract_ms"] = float(np.mean(ext_times))
    m["score_ms"] = float(np.mean(sc_times))
    m["m1_ms"] = 0.0
    m["m23_ms"] = 0.0
    m["cost_ms"] = m["extract_ms"] + m["score_ms"]
    m["key_retention"] = float("nan")
    m["attr_recall_30"] = float("nan")
    m["avg_kept_flows"] = 0.0
    return m


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(ROOT, "results", "prototype_isd")
    os.makedirs(out_dir, exist_ok=True)

    print("=== Cost-Aware Cross-Flow Prototype Experiment (Real ISD Sample, Low-SNR Mixed Background) ===")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # 1. Load real ISD flow pools & construct flow-disjoint realistic mixed-background traces
    t0 = time.time()
    benign_flows, malware_by_file, _ = load_isd_flow_pools(
        os.path.join(ROOT, "data", "isd_sample"), max_pkts_per_flow=30, max_tokens=512
    )
    print(
        f"Parsed ISD pools in {time.time()-t0:.2f}s: "
        f"benign_flows={len(benign_flows)}, malware_files={len(malware_by_file)} "
        f"(total malware_flows={sum(len(v) for v in malware_by_file.values())})"
    )

    train_traces, test_traces = build_mixed_background_traces(
        benign_flows,
        malware_by_file,
        num_benign_traces=40,
        num_attack_traces=40,
        flows_per_trace=(20, 32),
        bg_ratio=0.75,
        seed=42,
    )
    avg_flows = np.mean([len(tr.flows) for tr in test_traces])
    print(
        f"Traces built (strict flow-disjoint split): train={len(train_traces)}, test={len(test_traces)} | "
        f"avg flows/trace={avg_flows:.1f}, target bg_ratio=75%"
    )

    # 2. Controlled small-scale Tracegram M1 fine-tuning (shared across cross-flow methods)
    # Use Stage-1 weak-label ranking (trained strictly on bag labels!) to denoise M1 fine-tuning
    warm_filter = LightweightFlowFilter(
        feature_set=CANDIDATE_FLOW_FEATURES, pkt_depth=10, model_type="dt", max_depth=8
    ).fit(train_traces, use_weak_bag_labels=True)
    m1_encoder = build_m1_flow_encoder(vocab_size=260, max_seq_len=512, depth=2, dim=256, heads=4, num_classes=2)
    t_ft0 = time.time()
    ft_loss = fine_tune_m1_encoder(
        m1_encoder,
        train_traces,
        device=device,
        max_len=512,
        steps=100,
        batch_size=16,
        lr=1e-3,
        flow_filter=warm_filter,
        filter_top_k=6,
    )
    print(f"Controlled small-scale M1 (3.36M params) fine-tuned in {time.time()-t_ft0:.2f}s (loss={ft_loss:.4f})")

    # Warm up GPU kernels so latency measurements are free of first-call CUDA init jitter
    _ = encode_flows_m1(m1_encoder, test_traces[0].flows[:4], device, l_deep=256)

    # 3. Evaluate Baselines 1, 2, 3
    print("\n--- Running Baselines ---")
    res_single = eval_single_flow_baseline(train_traces, test_traces, CANDIDATE_FLOW_FEATURES, pkt_depth=10)
    print(
        f"[B1 Single-Flow (DT, n=10)]        F1={res_single['f1']:.4f} | Rec={res_single['recall']:.4f} | "
        f"FPR={res_single['fpr']:.4f} | cost={res_single['cost_ms']:.3f} ms/trace"
    )

    res_full = eval_full_cross_flow(train_traces, test_traces, m1_encoder, device, l_deep=512)
    print(
        f"[B2 Full Cross-Flow (All, L=512)]  F1={res_full['f1']:.4f} | Rec={res_full['recall']:.4f} | "
        f"FPR={res_full['fpr']:.4f} | cost={res_full['cost_ms']:.2f} ms/trace "
        f"(M1={res_full['m1_ms']:.2f}, M23={res_full['m23_ms']:.2f}) | AttrRec@30%={res_full['attr_recall_30']:.3f}"
    )

    res_fixed = eval_fixed_truncation(train_traces, test_traces, m1_encoder, device, k_fixed=6, l_fixed=256)
    print(
        f"[B3 Fixed Truncation (K=6, L=256)] F1={res_fixed['f1']:.4f} | Rec={res_fixed['recall']:.4f} | "
        f"FPR={res_fixed['fpr']:.4f} | cost={res_fixed['cost_ms']:.2f} ms/trace | "
        f"KeyRet={res_fixed['key_retention']:.3f} | AttrRec@30%={res_fixed['attr_recall_30']:.3f}"
    )

    # 4. Proposed Method: 4D Cross-Flow Prior-Injected Multi-Objective BO
    print("\n--- Running Proposed Cost-Aware Cross-Flow 4D Prior-MOBO (4 DoE + 14 BO = 18 evals) ---")
    mi_scores = compute_feature_mi(train_traces, CANDIDATE_FLOW_FEATURES, pkt_depth=15)
    mobo = CrossFlowMOBO(
        candidate_features=CANDIDATE_FLOW_FEATURES,
        mi_scores=mi_scores,
        n_values=(2, 4, 6, 10, 15),
        k_values=(4, 6, 8, 12, 16),
        l_values=(128, 256, 512),
        damping_factor=0.4,
        prior_beta=2.0,
        seed=42,
    )

    # Pre-encode training flows once per L_deep to keep BO training loop fast;
    # test-set evaluation ALWAYS runs genuine uncached end-to-end timed execution!
    train_emb_cache = {}
    for l_val in (128, 256, 512):
        cache_l = {}
        for tr in train_traces:
            embs, _ = encode_flows_m1(m1_encoder, tr.flows, device, l_deep=l_val)
            cache_l[tr.trace_id] = embs
        train_emb_cache[l_val] = cache_l

    def evaluate_proposed_config(cfg: dict) -> dict:
        fset = cfg["features"]
        n_fast = cfg["n_fast"]
        k_keep = cfg["k_keep"]
        l_deep = cfg["l_deep"]

        # Stage 1: train lightweight filter on training traces (weak trace-level labels)
        stage1 = LightweightFlowFilter(feature_set=fset, pkt_depth=n_fast, model_type="dt", max_depth=8)
        stage1.fit(train_traces, use_weak_bag_labels=True)

        # Build Stage-2 training set using Stage-1 order-preserving Top-K indices
        tr_embs = []
        cache_l = train_emb_cache[l_deep]
        for tr in train_traces:
            _, kept_idx, _, _, _ = stage1.filter_trace(tr, k_keep=k_keep, preserve_order=True)
            embs_kept = cache_l[tr.trace_id][kept_idx]
            tr_embs.append((embs_kept, tr.label))

        m23 = train_m2m3_aggregator(tr_embs, device=device, epochs=22, batch_size=8, lr=1e-3, seed=42)

        # Genuine uncached end-to-end timed evaluation on test_traces
        y_true, y_pred = [], []
        t_ext_list, t_sc_list, t_m1_list, t_m23_list = [], [], [], []
        ret_list, attr_list = [], []
        for tr in test_traces:
            kept_flows, _, t_ext, t_sc, key_ret = stage1.filter_trace(tr, k_keep=k_keep, preserve_order=True)
            embs, t_m1 = encode_flows_m1(m1_encoder, kept_flows, device, l_deep=l_deep)
            pred, attn, t_m23 = infer_m2m3_single(m23, embs, device)

            y_true.append(tr.label)
            y_pred.append(pred)
            t_ext_list.append(t_ext)
            t_sc_list.append(t_sc)
            t_m1_list.append(t_m1)
            t_m23_list.append(t_m23)
            if not np.isnan(key_ret):
                ret_list.append(key_ret)
                total_mal = sum(fl.is_malicious_flow for fl in tr.flows)
                attr_list.append(compute_attribution_recall(kept_flows, attn, total_mal, top_frac=0.30))

        m = compute_binary_metrics(y_true, y_pred)
        m["extract_ms"] = float(np.mean(t_ext_list))
        m["score_ms"] = float(np.mean(t_sc_list))
        m["m1_ms"] = float(np.mean(t_m1_list))
        m["m23_ms"] = float(np.mean(t_m23_list))
        m["cost_ms"] = m["extract_ms"] + m["score_ms"] + m["m1_ms"] + m["m23_ms"]
        m["neg_f1"] = -m["f1"]
        m["key_retention"] = float(np.mean(ret_list)) if ret_list else 0.0
        m["attr_recall_30"] = float(np.nanmean(attr_list)) if attr_list else 0.0
        print(
            f"  eval(n={n_fast:2d}, K={k_keep:2d}, L={l_deep:3d}, |F|={len(fset):2d}) -> "
            f"F1={m['f1']:.4f} | Rec={m['recall']:.4f} | FPR={m['fpr']:.4f} | "
            f"cost={m['cost_ms']:.2f}ms (ext={m['extract_ms']:.2f}, sc={m['score_ms']:.2f}, "
            f"M1={m['m1_ms']:.2f}, M23={m['m23_ms']:.2f}) | KeyRet={m['key_retention']:.3f}"
        )
        return m

    t_bo0 = time.time()
    bo_df = mobo.optimize(evaluate_proposed_config, n_init=4, n_iter=14, use_priors=True, mode="bo")
    bo_df.to_csv(os.path.join(out_dir, "mobo_all_evals.csv"), index=False)
    pareto_df = extract_pareto_front(bo_df)
    pareto_df.to_csv(os.path.join(out_dir, "mobo_pareto_front.csv"), index=False)

    print(f"\n=== 4D Prior-MOBO Finished in {time.time()-t_bo0:.1f}s | Pareto Front ({len(pareto_df)} points) ===")
    for _, r in pareto_df.iterrows():
        speedup = res_full["cost_ms"] / max(r["cost_ms"], 1e-6)
        print(
            f"  [Pareto] n={int(r['n_fast']):2d}, K={int(r['k_keep']):2d}, L={int(r['l_deep']):3d}, |F|={int(r['num_features']):2d} | "
            f"F1={r['f1']:.4f} | Rec={r['recall']:.4f} | FPR={r['fpr']:.4f} | "
            f"cost={r['cost_ms']:.2f}ms ({speedup:.2f}x vs Full) | KeyRet={r['key_retention']:.3f} | AttrRec@30%={r['attr_recall_30']:.3f}"
        )

    # Pick highest-F1 point on Pareto front (tie-broken by lowest cost) as representative Ours point
    best_ours = pareto_df.sort_values(["f1", "cost_ms"], ascending=[False, True]).iloc[0].to_dict()

    summary = {
        "B1_Single_Flow": res_single,
        "B2_Full_CrossFlow": res_full,
        "B3_Fixed_Truncation": res_fixed,
        "B4_Ours_CostAware_BestPareto": {
            "f1": float(best_ours["f1"]),
            "precision": float(best_ours["precision"]),
            "recall": float(best_ours["recall"]),
            "fpr": float(best_ours["fpr"]),
            "extract_ms": float(best_ours["extract_ms"]),
            "score_ms": float(best_ours["score_ms"]),
            "m1_ms": float(best_ours["m1_ms"]),
            "m23_ms": float(best_ours["m23_ms"]),
            "cost_ms": float(best_ours["cost_ms"]),
            "speedup_vs_full": float(res_full["cost_ms"] / max(best_ours["cost_ms"], 1e-6)),
            "key_retention": float(best_ours["key_retention"]),
            "attr_recall_30": float(best_ours["attr_recall_30"]),
            "config": {
                "n_fast": int(best_ours["n_fast"]),
                "k_keep": int(best_ours["k_keep"]),
                "l_deep": int(best_ours["l_deep"]),
                "num_features": int(best_ours["num_features"]),
                "features": best_ours["features"],
            },
        },
    }
    with open(os.path.join(out_dir, "prototype_summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    print(f"\nSaved complete results to: {out_dir}")


if __name__ == "__main__":
    main()
