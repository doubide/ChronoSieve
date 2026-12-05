"""RQ1 Formal Multi-Dataset Comparison Experiment (7 Methods x 3 Real Datasets).

Datasets (each ~500 multi-flow traces, strict flow/trace-disjoint train/val/test):
  1. ISD           : Expanded real ETF IoT Botnet (500 traces)
  2. CTU-13        : Real CTU-13 (6 botnet families) + CTU-Normal (500 traces)
  3. Self-Captured : Real isolated Linux NetNS 3-stage testbed (500 traces)

Methods (6 peer baselines + Ours):
  1. Single-Flow RF (All)        : Classical per-flow RF (Hamad et al. / Tracegram Table 2)
  2. CATO-SingleFlow             : CATO (NSDI 2025) single-flow cost-aware BO (F, n)
  3. K-Means + RF                : Labayen et al. (Computer Networks 2020 / Tracegram Table 2)
  4. Bag-of-Flows (Mean-Pool)    : Tracegram §5.2 unordered deep flow-encoder baseline
  5. Tracegram (Full)            : Tracegram (USENIX Security 2026, controlled small-scale M1)
  6. Fixed-Trunc Tracegram       : Fixed first-K flows + fixed L=256 (no smart filter)
  7. Cost-Aware Tracegram (Ours) : Two-stage order-preserving filter + 4D Prior-MOBO

Strict No-Leakage Protocol:
  - All thresholds, BO iterations, and Pareto operating points are tuned ONLY on `val`.
  - Final metrics and end-to-end timings are measured ONCE on held-out `test`.
"""

import json
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cost_aware_tracegram.datasets import load_dataset_splits
from cost_aware_tracegram.optimizer_mobo import CrossFlowMOBO, extract_pareto_front
from cost_aware_tracegram.stage1_filter import (
    CANDIDATE_FLOW_FEATURES,
    LightweightFlowFilter,
    compute_feature_mi,
    extract_flow_features_conditional,
)
from cost_aware_tracegram.stage2_tracegram import (
    build_m1_flow_encoder,
    compute_attribution_recall,
    encode_flows_m1,
    fine_tune_m1_encoder,
    infer_m2m3_single,
    pretrain_m1_autoregressive,
    train_m2m3_aggregator,
)


def calc_metrics(y_true, y_pred):
    f1 = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    prec = float(precision_score(y_true, y_pred, average="binary", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="binary", zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    return {
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "fpr": fpr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def _tune_single_flow_rule_on_val(filt: LightweightFlowFilter, val_traces):
    """Tune (prob_threshold, min_alert_ratio) strictly on validation set."""
    scores_per_trace = []
    labels = [tr.label for tr in val_traces]
    for tr in val_traces:
        X = np.asarray(
            [extract_flow_features_conditional(fl, filt.feature_set, filt.pkt_depth) for fl in tr.flows],
            dtype=np.float64,
        )
        probs = filt.clf.predict_proba(X)
        s = probs[:, 1] if probs.shape[1] == 2 else np.zeros(len(tr.flows))
        scores_per_trace.append(s)

    best_f1, best_pair = -1.0, (0.55, 0.20)
    for pt in (0.45, 0.55, 0.65, 0.75, 0.85):
        for ar in (0.08, 0.12, 0.18, 0.25, 0.35):
            preds = [1 if float(np.mean(s >= pt)) >= ar else 0 for s in scores_per_trace]
            f1 = f1_score(labels, preds, average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_pair = (pt, ar)
    return best_pair, best_f1


def eval_single_flow(train_tr, val_tr, test_tr, feature_set, pkt_depth=20, model_type="rf"):
    filt = LightweightFlowFilter(feature_set=feature_set, pkt_depth=pkt_depth, model_type=model_type, max_depth=10)
    filt.fit(train_tr, use_weak_bag_labels=True)
    (pt, ar), _ = _tune_single_flow_rule_on_val(filt, val_tr)

    y_true, y_pred, t_ext_l, t_sc_l = [], [], [], []
    for tr in test_tr:
        pred, t_ext, t_sc = filt.predict_trace_single_flow_baseline(tr, prob_threshold=pt, min_alert_ratio=ar)
        y_true.append(tr.label)
        y_pred.append(pred)
        t_ext_l.append(t_ext)
        t_sc_l.append(t_sc)

    m = calc_metrics(y_true, y_pred)
    m.update(
        {
            "extract_ms": float(np.mean(t_ext_l)),
            "score_ms": float(np.mean(t_sc_l)),
            "m1_ms": 0.0,
            "m23_ms": 0.0,
            "cost_ms": float(np.mean(t_ext_l) + np.mean(t_sc_l)),
            "key_retention": float("nan"),
            "attr_recall_30": float("nan"),
            "avg_flows_deep": 0.0,
            "config_desc": f"|F|={len(feature_set)}, n={pkt_depth}",
        }
    )
    return m


def eval_cato_single_flow(train_tr, val_tr, test_tr, mi_scores):
    """CATO (NSDI 2025) single-flow BO over (F, n), tuned strictly on val_tr."""
    bo = CrossFlowMOBO(
        candidate_features=CANDIDATE_FLOW_FEATURES,
        mi_scores=mi_scores,
        n_values=(2, 4, 6, 10, 15, 20),
        k_values=(1,),  # unused for single-flow
        l_values=(128,),  # unused for single-flow
        damping_factor=0.4,
        prior_beta=2.0,
        seed=42,
    )

    def eval_val(cfg):
        filt = LightweightFlowFilter(feature_set=cfg["features"], pkt_depth=cfg["n_fast"], model_type="dt", max_depth=8)
        filt.fit(train_tr, use_weak_bag_labels=True)
        (pt, ar), _ = _tune_single_flow_rule_on_val(filt, val_tr)
        y_true, y_pred, t_tot = [], [], []
        for tr in val_tr:
            pred, t_ext, t_sc = filt.predict_trace_single_flow_baseline(tr, prob_threshold=pt, min_alert_ratio=ar)
            y_true.append(tr.label)
            y_pred.append(pred)
            t_tot.append(t_ext + t_sc)
        f1 = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
        return {"neg_f1": -f1, "f1": f1, "cost_ms": float(np.mean(t_tot)), "pt": pt, "ar": ar}

    df = bo.optimize(eval_val, n_init=4, n_iter=12, use_priors=True, mode="bo")
    pf = extract_pareto_front(df)
    best = pf.sort_values(["f1", "cost_ms"], ascending=[False, True]).iloc[0]
    best_feats = best["features"].split(",")
    best_n = int(best["n_fast"])

    # Evaluate selected CATO single-flow config ONCE on test_tr
    filt = LightweightFlowFilter(feature_set=best_feats, pkt_depth=best_n, model_type="dt", max_depth=8)
    filt.fit(train_tr, use_weak_bag_labels=True)
    y_true, y_pred, t_ext_l, t_sc_l = [], [], [], []
    for tr in test_tr:
        pred, t_ext, t_sc = filt.predict_trace_single_flow_baseline(
            tr, prob_threshold=float(best["pt"]), min_alert_ratio=float(best["ar"])
        )
        y_true.append(tr.label)
        y_pred.append(pred)
        t_ext_l.append(t_ext)
        t_sc_l.append(t_sc)

    m = calc_metrics(y_true, y_pred)
    m.update(
        {
            "extract_ms": float(np.mean(t_ext_l)),
            "score_ms": float(np.mean(t_sc_l)),
            "m1_ms": 0.0,
            "m23_ms": 0.0,
            "cost_ms": float(np.mean(t_ext_l) + np.mean(t_sc_l)),
            "key_retention": float("nan"),
            "attr_recall_30": float("nan"),
            "avg_flows_deep": 0.0,
            "config_desc": f"|F|={len(best_feats)}, n={best_n}",
        }
    )
    return m


def eval_kmeans_rf(train_tr, test_tr, pkt_depth=20, n_clusters_l1=24, n_clusters_l2=12, n_windows=4):
    """3-layer K-Means + K-Means + RF (Labayen et al., Computer Networks 2020)."""
    all_tr_X = [
        extract_flow_features_conditional(fl, CANDIDATE_FLOW_FEATURES, pkt_depth)
        for tr in train_tr
        for fl in tr.flows
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(np.asarray(all_tr_X, dtype=np.float64))
    km_l1 = MiniBatchKMeans(n_clusters=n_clusters_l1, random_state=42, batch_size=256, n_init=3)
    km_l1.fit(X_scaled)

    def window_hists(tr):
        Xf = np.asarray(
            [extract_flow_features_conditional(fl, CANDIDATE_FLOW_FEATURES, pkt_depth) for fl in tr.flows],
            dtype=np.float64,
        )
        c1 = km_l1.predict(scaler.transform(Xf))
        n = len(c1)
        wins = []
        for w in range(n_windows):
            lo = (w * n) // n_windows
            hi = max(lo + 1, ((w + 1) * n) // n_windows)
            h = np.bincount(c1[lo:min(hi, n)], minlength=n_clusters_l1).astype(np.float64)
            h /= max(h.sum(), 1.0)
            wins.append(h)
        g_hist = np.bincount(c1, minlength=n_clusters_l1).astype(np.float64)
        g_hist /= max(g_hist.sum(), 1.0)
        return np.vstack(wins), g_hist

    all_win_h = np.vstack([window_hists(tr)[0] for tr in train_tr])
    km_l2 = MiniBatchKMeans(n_clusters=n_clusters_l2, random_state=42, batch_size=128, n_init=3)
    km_l2.fit(all_win_h)

    def trace_feat_3layer(tr):
        t0 = time.perf_counter_ns()
        Xf = np.asarray(
            [extract_flow_features_conditional(fl, CANDIDATE_FLOW_FEATURES, pkt_depth) for fl in tr.flows],
            dtype=np.float64,
        )
        t1 = time.perf_counter_ns()
        c1 = km_l1.predict(scaler.transform(Xf))
        n = len(c1)
        wins = []
        for w in range(n_windows):
            lo = (w * n) // n_windows
            hi = max(lo + 1, ((w + 1) * n) // n_windows)
            h = np.bincount(c1[lo:min(hi, n)], minlength=n_clusters_l1).astype(np.float64)
            h /= max(h.sum(), 1.0)
            wins.append(h)
        c2 = km_l2.predict(np.vstack(wins))
        h2 = np.bincount(c2, minlength=n_clusters_l2).astype(np.float64)
        h2 /= max(h2.sum(), 1.0)
        g_hist = np.bincount(c1, minlength=n_clusters_l1).astype(np.float64)
        g_hist /= max(g_hist.sum(), 1.0)
        feat = np.concatenate([g_hist, h2])
        t2 = time.perf_counter_ns()
        return feat, (t1 - t0) / 1e6, (t2 - t1) / 1e6

    X_tr_h = np.vstack([trace_feat_3layer(tr)[0] for tr in train_tr])
    y_tr_h = np.array([tr.label for tr in train_tr], dtype=np.int64)
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=1)
    rf.fit(X_tr_h, y_tr_h)

    y_true, y_pred, t_ext_l, t_inf_l = [], [], [], []
    for tr in test_tr:
        feat, t_ext, t_km = trace_feat_3layer(tr)
        t0 = time.perf_counter_ns()
        pred = int(rf.predict(feat.reshape(1, -1))[0])
        t1 = time.perf_counter_ns()
        y_true.append(tr.label)
        y_pred.append(pred)
        t_ext_l.append(t_ext)
        t_inf_l.append(t_km + (t1 - t0) / 1e6)

    m = calc_metrics(y_true, y_pred)
    m.update(
        {
            "extract_ms": float(np.mean(t_ext_l)),
            "score_ms": float(np.mean(t_inf_l)),
            "m1_ms": 0.0,
            "m23_ms": 0.0,
            "cost_ms": float(np.mean(t_ext_l) + np.mean(t_inf_l)),
            "key_retention": 1.0,
            "attr_recall_30": float("nan"),
            "avg_flows_deep": 0.0,
            "config_desc": f"2L-KMeans({n_clusters_l1},{n_clusters_l2})+RF",
        }
    )
    return m


def eval_deep_cross_flow(
    train_tr,
    val_tr,
    test_tr,
    m1_encoder,
    device,
    l_deep=512,
    k_fixed=None,
    use_bilstm=True,
    use_attention=True,
    epochs=28,
):
    """Evaluate Bag-of-Flows (Mean-Pool), Tracegram (Full), or Fixed-Trunc Tracegram."""
    tr_embs = []
    for tr in train_tr:
        flist = tr.flows[:k_fixed] if k_fixed is not None else tr.flows
        embs, _ = encode_flows_m1(m1_encoder, flist, device, l_deep=l_deep)
        tr_embs.append((embs, tr.label))

    va_embs = []
    for tr in val_tr:
        flist = tr.flows[:k_fixed] if k_fixed is not None else tr.flows
        embs, _ = encode_flows_m1(m1_encoder, flist, device, l_deep=l_deep)
        va_embs.append((embs, tr.label))

    m23 = train_m2m3_aggregator(
        tr_embs,
        device=device,
        epochs=epochs,
        batch_size=16,
        lr=1e-3,
        use_bilstm=use_bilstm,
        use_attention=use_attention,
        val_emb_traces=va_embs,
        seed=42,
    )

    y_true, y_pred = [], []
    m1_times, m23_times, retentions, attr_recalls = [], [], [], []
    kept_counts = []
    for tr in test_tr:
        flist = tr.flows[:k_fixed] if k_fixed is not None else tr.flows
        kept_counts.append(len(flist))
        embs, t_m1 = encode_flows_m1(m1_encoder, flist, device, l_deep=l_deep)
        pred, attn, t_m23 = infer_m2m3_single(m23, embs, device)
        y_true.append(tr.label)
        y_pred.append(pred)
        m1_times.append(t_m1)
        m23_times.append(t_m23)
        total_mal = sum(fl.is_malicious_flow for fl in tr.flows)
        if total_mal > 0:
            kept_mal = sum(fl.is_malicious_flow for fl in flist)
            retentions.append(kept_mal / total_mal)
            attr_recalls.append(compute_attribution_recall(flist, attn, total_mal, top_frac=0.30))

    m = calc_metrics(y_true, y_pred)
    m.update(
        {
            "extract_ms": 0.0,
            "score_ms": 0.0,
            "m1_ms": float(np.mean(m1_times)),
            "m23_ms": float(np.mean(m23_times)),
            "cost_ms": float(np.mean(m1_times) + np.mean(m23_times)),
            "key_retention": float(np.mean(retentions)) if retentions else 1.0,
            "attr_recall_30": float(np.nanmean(attr_recalls)) if attr_recalls else 0.0,
            "avg_flows_deep": float(np.mean(kept_counts)),
            "config_desc": f"K={'All' if k_fixed is None else k_fixed}, L={l_deep}",
        }
    )
    return m


def run_ours_cost_aware(train_tr, val_tr, test_tr, mi_scores, device, m1_override=None):
    """Proposed Cost-Aware Tracegram: Stage-1 denoised M1 (or shared m1_override) + 4D Prior-MOBO tuned on val_tr."""
    if m1_override is not None:
        m1_ours = m1_override
        print("    [Ours-SharedM1] Using shared standard M1 encoder for strict controlled comparison", flush=True)
    else:
        # Stage-1 weak-label warm filter (fast shallow RF) denoises M1 fine-tuning strictly via bag labels
        warm_filt = LightweightFlowFilter(
            feature_set=CANDIDATE_FLOW_FEATURES, pkt_depth=10, model_type="rf", max_depth=8
        ).fit(train_tr, use_weak_bag_labels=True)

        m1_ours = build_m1_flow_encoder(vocab_size=260, max_seq_len=512, depth=2, dim=256, heads=4, num_classes=2)
        pretrain_m1_autoregressive(m1_ours, train_tr, device=device, max_len=512, steps=50, batch_size=16, lr=1e-3, seed=42)
        ft_loss = fine_tune_m1_encoder(
            m1_ours,
            train_tr,
            device=device,
            max_len=512,
            steps=120,
            batch_size=16,
            lr=8e-4,
            seed=42,
            flow_filter=warm_filt,
            filter_top_k=10,
        )
        print(f"    [Ours] Pretrained + Stage-1 denoised M1 fine-tuned (loss={ft_loss:.4f})", flush=True)

    # Cache train & val embeddings per L_deep to accelerate val checkpointing inside BO;
    # val/test latency measurements remain ALWAYS uncached & real!
    tr_cache = {}
    va_cache = {}
    for l_val in (128, 256, 512):
        c_tr, c_va = {}, {}
        for tr in train_tr:
            embs, _ = encode_flows_m1(m1_ours, tr.flows, device, l_deep=l_val)
            c_tr[tr.trace_id] = embs
        for tr in val_tr:
            embs, _ = encode_flows_m1(m1_ours, tr.flows, device, l_deep=l_val)
            c_va[tr.trace_id] = embs
        tr_cache[l_val] = c_tr
        va_cache[l_val] = c_va

    mobo = CrossFlowMOBO(
        candidate_features=CANDIDATE_FLOW_FEATURES,
        mi_scores=mi_scores,
        n_values=(2, 4, 6, 10, 15),
        k_values=(6, 8, 10, 12, 16),
        l_values=(128, 256, 512),
        damping_factor=0.4,
        prior_beta=1.2,
        seed=42,
    )

    trained_artifacts = {}

    def eval_on_val(cfg):
        fset = cfg["features"]
        n_fast, k_keep, l_deep = cfg["n_fast"], cfg["k_keep"], cfg["l_deep"]
        stage1 = LightweightFlowFilter(feature_set=fset, pkt_depth=n_fast, model_type="rf", max_depth=8)
        stage1.fit(train_tr, use_weak_bag_labels=True)

        tr_embs = []
        cache_l = tr_cache[l_deep]
        for tr in train_tr:
            _, kept_idx, ctx_np, _, _, _ = stage1.filter_trace(tr, k_keep=k_keep, preserve_order=True)
            ctx_t = torch.tensor(ctx_np, dtype=torch.float32, device=device)
            tr_embs.append((cache_l[tr.trace_id][kept_idx], ctx_t, tr.label))

        va_embs = []
        cache_va_l = va_cache[l_deep]
        for tr in val_tr:
            _, kept_idx, ctx_np, _, _, _ = stage1.filter_trace(tr, k_keep=k_keep, preserve_order=True)
            ctx_t = torch.tensor(ctx_np, dtype=torch.float32, device=device)
            va_embs.append((cache_va_l[tr.trace_id][kept_idx], ctx_t, tr.label))

        ctx_dim = 6 + len(fset)
        m23 = train_m2m3_aggregator(
            tr_embs,
            device=device,
            epochs=28,
            batch_size=16,
            lr=1e-3,
            context_dim=ctx_dim,
            val_emb_traces=va_embs,
            seed=42,
        )

        y_true, y_pred = [], []
        t_ext_l, t_sc_l, t_m1_l, t_m23_l = [], [], [], []
        for tr in val_tr:
            kept, _, ctx_np, t_ext, t_sc, _ = stage1.filter_trace(tr, k_keep=k_keep, preserve_order=True)
            embs, t_m1 = encode_flows_m1(m1_ours, kept, device, l_deep=l_deep)
            ctx_t = torch.tensor(ctx_np, dtype=torch.float32, device=device)
            pred, _, t_m23 = infer_m2m3_single(m23, embs, device, flow_ctx=ctx_t)
            y_true.append(tr.label)
            y_pred.append(pred)
            t_ext_l.append(t_ext)
            t_sc_l.append(t_sc)
            t_m1_l.append(t_m1)
            t_m23_l.append(t_m23)

        m = calc_metrics(y_true, y_pred)
        cost_ms = float(np.mean(t_ext_l) + np.mean(t_sc_l) + np.mean(t_m1_l) + np.mean(t_m23_l))
        key = (tuple(fset), n_fast, k_keep, l_deep)
        trained_artifacts[key] = (stage1, m23)
        m["neg_f1"] = -m["f1"]
        m["cost_ms"] = cost_ms
        return m

    bo_df = mobo.optimize(eval_on_val, n_init=5, n_iter=19, use_priors=True, mode="bo")
    val_pareto = extract_pareto_front(bo_df)

    # Evaluate every validation-Pareto configuration cleanly on held-out test_tr
    test_pareto_rows = []
    for _, row in val_pareto.iterrows():
        fset = row["features"].split(",")
        n_fast, k_keep, l_deep = int(row["n_fast"]), int(row["k_keep"]), int(row["l_deep"])
        key = (tuple(fset), n_fast, k_keep, l_deep)
        stage1, m23 = trained_artifacts[key]

        y_true, y_pred = [], []
        t_ext_l, t_sc_l, t_m1_l, t_m23_l = [], [], [], []
        ret_l, attr_l, kept_l = [], [], []
        for tr in test_tr:
            kept, _, ctx_np, t_ext, t_sc, key_ret = stage1.filter_trace(tr, k_keep=k_keep, preserve_order=True)
            embs, t_m1 = encode_flows_m1(m1_ours, kept, device, l_deep=l_deep)
            ctx_t = torch.tensor(ctx_np, dtype=torch.float32, device=device)
            pred, attn, t_m23 = infer_m2m3_single(m23, embs, device, flow_ctx=ctx_t)
            y_true.append(tr.label)
            y_pred.append(pred)
            t_ext_l.append(t_ext)
            t_sc_l.append(t_sc)
            t_m1_l.append(t_m1)
            t_m23_l.append(t_m23)
            kept_l.append(len(kept))
            if not np.isnan(key_ret):
                ret_l.append(key_ret)
                total_mal = sum(fl.is_malicious_flow for fl in tr.flows)
                attr_l.append(compute_attribution_recall(kept, attn, total_mal, top_frac=0.30))

        tm = calc_metrics(y_true, y_pred)
        tm.update(
            {
                "extract_ms": float(np.mean(t_ext_l)),
                "score_ms": float(np.mean(t_sc_l)),
                "m1_ms": float(np.mean(t_m1_l)),
                "m23_ms": float(np.mean(t_m23_l)),
                "cost_ms": float(np.mean(t_ext_l) + np.mean(t_sc_l) + np.mean(t_m1_l) + np.mean(t_m23_l)),
                "key_retention": float(np.mean(ret_l)) if ret_l else 0.0,
                "attr_recall_30": float(np.nanmean(attr_l)) if attr_l else 0.0,
                "avg_flows_deep": float(np.mean(kept_l)),
                "val_f1": float(row["f1"]),
                "val_cost_ms": float(row["cost_ms"]),
                "n_fast": n_fast,
                "k_keep": k_keep,
                "l_deep": l_deep,
                "num_features": len(fset),
                "config_desc": f"n={n_fast}, K={k_keep}, L={l_deep}, |F|={len(fset)}",
            }
        )
        test_pareto_rows.append(tm)

    test_pf_df = pd.DataFrame(test_pareto_rows)
    # Select representative operating point strictly by validation F1 (highest val_f1, tie-broken by lowest val_cost_ms)
    best_idx = test_pf_df.sort_values(["val_f1", "val_cost_ms"], ascending=[False, True]).index[0]
    best_test = test_pf_df.loc[best_idx].to_dict()
    return best_test, test_pf_df, bo_df


def run_dataset_benchmark(ds_name: str, device: torch.device, out_dir: str):
    print(f"\n======================================================================")
    print(f"=== RQ1 Benchmark on Dataset: {ds_name.upper()} ===")
    print(f"======================================================================", flush=True)
    t0 = time.time()
    train_tr, val_tr, test_tr = load_dataset_splits(ds_name, bg_ratio=0.72, hard_crossflow=True, seed=42, use_cache=True)
    avg_fl = float(np.mean([len(tr.flows) for tr in test_tr]))
    avg_bg = float(np.mean([tr.bg_ratio for tr in test_tr if tr.label == 1]))
    print(
        f"Loaded in {time.time()-t0:.1f}s | train={len(train_tr)}, val={len(val_tr)}, test={len(test_tr)} | "
        f"avg_flows/trace={avg_fl:.1f}, attack_bg_ratio={avg_bg*100:.1f}%",
        flush=True,
    )

    mi_scores = compute_feature_mi(train_tr, CANDIDATE_FLOW_FEATURES, pkt_depth=15)

    # Standard Tracegram M1: Stage-0 autoregressive pretraining + Stage-1 bag-label fine-tuning
    m1_std = build_m1_flow_encoder(vocab_size=260, max_seq_len=512, depth=2, dim=256, heads=4, num_classes=2)
    t_m1 = time.time()
    pretrain_m1_autoregressive(m1_std, train_tr, device=device, max_len=512, steps=50, batch_size=16, lr=1e-3, seed=42)
    loss_std = fine_tune_m1_encoder(
        m1_std, train_tr, device=device, max_len=512, steps=120, batch_size=16, lr=8e-4, seed=42
    )
    print(f"Standard M1 pretrained + fine-tuned in {time.time()-t_m1:.1f}s (loss={loss_std:.4f})", flush=True)
    # Warm up CUDA
    _ = encode_flows_m1(m1_std, test_tr[0].flows[:4], device, l_deep=256)

    results = []

    def log_row(method_name: str, m: dict, full_cost_ms: float | None = None):
        sp = (full_cost_ms / max(m["cost_ms"], 1e-6)) if full_cost_ms is not None else 1.0
        row = {"dataset": ds_name, "method": method_name, **m, "speedup_vs_full": sp}
        results.append(row)
        print(
            f"  {method_name:28s} | F1={m['f1']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | "
            f"FPR={m['fpr']:.4f} | Cost={m['cost_ms']:6.2f} ms | KeyRet={m['key_retention'] if not np.isnan(m['key_retention']) else -1:5.3f} | {m['config_desc']}",
            flush=True,
        )

    # 1. Single-Flow RF (All)
    m_sfrf = eval_single_flow(train_tr, val_tr, test_tr, CANDIDATE_FLOW_FEATURES, pkt_depth=20, model_type="rf")
    # 2. CATO-SingleFlow
    m_cato = eval_cato_single_flow(train_tr, val_tr, test_tr, mi_scores)
    # 3. K-Means + RF (3-layer Labayen et al., 2020)
    m_km = eval_kmeans_rf(train_tr, test_tr, pkt_depth=20, n_clusters_l1=24, n_clusters_l2=12)
    # 4. Bag-of-Flows (Mean-Pool)
    m_bof = eval_deep_cross_flow(train_tr, val_tr, test_tr, m1_std, device, l_deep=512, k_fixed=None, use_bilstm=False, use_attention=False)
    # 5. Tracegram (Full)
    m_full = eval_deep_cross_flow(train_tr, val_tr, test_tr, m1_std, device, l_deep=512, k_fixed=None, use_bilstm=True, use_attention=True)
    # 6. Fixed-Trunc Tracegram (K=8, L=256)
    m_fix = eval_deep_cross_flow(train_tr, val_tr, test_tr, m1_std, device, l_deep=256, k_fixed=8, use_bilstm=True, use_attention=True)
    # 7a. Cost-Aware Tracegram (Shared Standard M1 - isolates funnel+context without M1 denoising)
    m_ours_shared, _, _ = run_ours_cost_aware(train_tr, val_tr, test_tr, mi_scores, device, m1_override=m1_std)
    # 7b. Cost-Aware Tracegram (Ours - Full Pipeline with Stage-1 denoised M1)
    m_ours, test_pf_df, bo_df = run_ours_cost_aware(train_tr, val_tr, test_tr, mi_scores, device, m1_override=None)

    full_cost = m_full["cost_ms"]
    log_row("1. Single-Flow RF (All)", m_sfrf, full_cost)
    log_row("2. CATO-SingleFlow", m_cato, full_cost)
    log_row("3. K-Means + RF", m_km, full_cost)
    log_row("4. Bag-of-Flows (Mean-Pool)", m_bof, full_cost)
    log_row("5. Tracegram (Full)", m_full, full_cost)
    log_row("6. Fixed-Trunc Tracegram", m_fix, full_cost)
    log_row("7a. Ours (Shared M1)", m_ours_shared, full_cost)
    log_row("7. Cost-Aware Tracegram (Ours)", m_ours, full_cost)

    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(out_dir, f"rq1_{ds_name}_results.csv"), index=False)
    test_pf_df.to_csv(os.path.join(out_dir, f"rq1_{ds_name}_pareto.csv"), index=False)
    bo_df.to_csv(os.path.join(out_dir, f"rq1_{ds_name}_bo_trace.csv"), index=False)
    return res_df, test_pf_df


def plot_rq1_figures(all_df: pd.DataFrame, pareto_map: dict, out_dir: str):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    datasets = ["isd", "ctu13", "self_captured"]
    titles = {
        "isd": "ISD (IoT Botnet, 500 traces)",
        "ctu13": "CTU-13 (Host Botnet, 500 traces)",
        "self_captured": "Self-Captured (3-Stage Real Testbed, 500 traces)",
    }
    markers = {
        "1. Single-Flow RF (All)": ("o", "#7f8c8d"),
        "2. CATO-SingleFlow": ("^", "#2980b9"),
        "3. K-Means + RF": ("s", "#8e44ad"),
        "4. Bag-of-Flows (Mean-Pool)": ("D", "#d35400"),
        "5. Tracegram (Full)": ("P", "#c0392b"),
        "6. Fixed-Trunc Tracegram": ("X", "#f39c12"),
        "7a. Ours (Shared M1)": ("v", "#16a085"),
        "7. Cost-Aware Tracegram (Ours)": ("*", "#27ae60"),
    }

    # Figure 1: 3-Panel Pareto Frontier (F1 vs End-to-End Latency)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)
    for ax, ds in zip(axes, datasets):
        sub = all_df[all_df["dataset"] == ds]
        pf = pareto_map[ds].sort_values("cost_ms")
        if len(pf) >= 2:
            ax.plot(pf["cost_ms"], pf["f1"], "--", color="#27ae60", alpha=0.75, lw=1.8, label="Ours Pareto Front")
        for _, r in sub.iterrows():
            mk, col = markers[r["method"]]
            sz = 230 if "Ours" in r["method"] else 95
            ax.scatter(r["cost_ms"], r["f1"], marker=mk, s=sz, color=col, edgecolors="black", linewidths=0.7, zorder=5, label=r["method"])
        ax.set_xscale("log")
        ax.set_title(titles[ds], fontsize=11, fontweight="bold")
        ax.set_xlabel("End-to-End Latency (ms / trace, log scale)", fontsize=10)
        ax.set_ylabel("F1 Score", fontsize=10)
        ax.set_ylim(max(0.0, sub["f1"].min() - 0.12), 1.04)
        ax.grid(True, which="both", linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    # Deduplicate legend
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="lower center", ncol=4, fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.11, 1, 1])
    fig.savefig(os.path.join(out_dir, "fig_rq1_pareto.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Grouped Bar Chart (F1 & End-to-End Latency across 3 Datasets)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=300)
    methods_order = list(markers.keys())
    short_names = ["SF-RF", "CATO-SF", "KMeans+RF", "BoF-Mean", "Tracegram\n(Full)", "Fixed-Trunc", "Ours\n(Cost-Aware)"]
    x = np.arange(len(methods_order))
    width = 0.25
    ds_colors = {"isd": "#3498db", "ctu13": "#e67e22", "self_captured": "#2ecc71"}

    for idx, ds in enumerate(datasets):
        sub = all_df[all_df["dataset"] == ds].set_index("method")
        f1s = [sub.loc[m, "f1"] for m in methods_order]
        costs = [sub.loc[m, "cost_ms"] for m in methods_order]
        ax1.bar(x + (idx - 1) * width, f1s, width, label=ds.upper(), color=ds_colors[ds], edgecolor="black", linewidth=0.5)
        ax2.bar(x + (idx - 1) * width, costs, width, label=ds.upper(), color=ds_colors[ds], edgecolor="black", linewidth=0.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.5)
    ax1.set_ylabel("F1 Score", fontsize=10)
    ax1.set_title("(a) Detection F1 Score Across 3 Datasets", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 1.08)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=9)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.5)
    ax2.set_ylabel("End-to-End Latency (ms / trace)", fontsize=10)
    ax2.set_title("(b) End-to-End Latency Across 3 Datasets", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_rq1_summary_bars.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(ROOT, "results", "rq1")
    os.makedirs(out_dir, exist_ok=True)

    print(f"=== Starting RQ1 Formal Multi-Dataset Experiments on {device} ===", flush=True)
    all_dfs = []
    pareto_map = {}
    for ds in ("isd", "ctu13", "self_captured"):
        df_ds, pf_ds = run_dataset_benchmark(ds, device, out_dir)
        all_dfs.append(df_ds)
        pareto_map[ds] = pf_ds

    all_df = pd.concat(all_dfs, ignore_index=True)
    all_df.to_csv(os.path.join(out_dir, "rq1_summary.csv"), index=False)

    # Save clean Markdown summary table
    md_lines = [
        "# RQ1 Multi-Dataset Benchmark Results",
        "",
        "| Dataset | Method | F1 | Precision | Recall | FPR | Latency (ms/trace) | Speedup vs Full | KeyRet | Config |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for _, r in all_df.iterrows():
        kr = f"{r['key_retention']:.3f}" if not pd.isna(r["key_retention"]) else "—"
        md_lines.append(
            f"| {r['dataset']} | {r['method']} | **{r['f1']:.4f}** | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['fpr']:.4f} | {r['cost_ms']:.2f} | {r['speedup_vs_full']:.2f}x | {kr} | {r['config_desc']} |"
        )
    with open(os.path.join(out_dir, "rq1_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    plot_rq1_figures(all_df, pareto_map, out_dir)
    print(f"\n=== RQ1 Formal Experiments Complete! Results & 300-DPI Figures saved to {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
