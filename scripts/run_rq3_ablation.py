"""RQ3 Formal Experiment: Architecture Ablation & 4D Optimizer/Cost Ablation (with HVI Convergence).

Part A — Detection Architecture Ablation (fixed budget n=4, K=8, L=256; 3 seeds across ISD, CTU-13, Self-Captured):
  1. Ours (Full)          : Stage-1 RF Filter + Context Fusion + Order-Preserving BiLSTM + Query-Attention
  2. w/o Smart Filter     : Naive First-K arrival truncation (no Stage-1 filter, no Stage-1 context)
  3. w/o Stage-1 Context  : Stage-1 RF Filter + BiLSTM + Query-Attention, without Stage-1/temporal context fusion
  4. w/o Temporal Order   : Stage-1 RF Filter + Context (no dt_prev/dt_next) + score-sorted flows + no BiLSTM
  5. w/o Attention Agg    : Stage-1 RF Filter + Context + Mean-Pooling (no BiLSTM, no Query-Attention)

Part B — 4D Optimizer & Cost-Feedback Ablation (25 evals x 3 seeds across ISD, CTU-13, Self-Captured):
  1. Ours-BO (pi-BO + E2E): 4D CrossFlowMOBO with MI feature priors + Beta(1,2) cost priors + measured E2E cost
  2. w/o Priors (MOBO)    : 4D CrossFlowMOBO without prior injection (uniform DoE + unweighted EI)
  3. w/o BO (Random)      : Uniform random search over the same 4D space
  4. w/o E2E Cost (Proxy) : 4D CrossFlowMOBO optimizing analytical proxy (K * L), evaluated post-hoc on true E2E cost

Generates:
  - results/rq3/rq3_arch_ablation.csv
  - results/rq3/rq3_opt_hvi_curves.csv & rq3_opt_ablation.csv
  - results/rq3/rq3_summary.md
  - results/rq3/fig_rq3_arch_ablation.png (3-panel grouped bars: F1, FPR, KeyRet/AttrRec across 3 datasets)
  - results/rq3/fig_rq3_hvi_convergence.png (3-panel Normalized HVI convergence curves with mean +/- std bands)
"""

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
from pymoo.indicators.hv import HV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cost_aware_tracegram.datasets import load_dataset_splits
from cost_aware_tracegram.optimizer_mobo import CrossFlowMOBO, get_pareto_min
from cost_aware_tracegram.stage1_filter import (
    CANDIDATE_FLOW_FEATURES,
    LightweightFlowFilter,
    build_stage2_context,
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


SEEDS = [42, 43, 44]
ARCH_N = 6   # RQ2 consensus early-packet knee across ISD, CTU-13, Self-Captured
ARCH_K = 8
ARCH_L = 256
TOP_F_COUNT = 10

BO_N_VALUES = [1, 2, 4, 6, 10, 15, 20]
BO_K_VALUES = [2, 4, 6, 8, 12, 16, 24, 999]  # includes All (999) to reflect full cross-flow cost span
BO_L_VALUES = [64, 128, 256, 384, 512]
BO_N_INIT = 4
BO_N_ITER = 21  # 25 total evaluations per run


def calc_metrics(y_true, y_pred):
    f1 = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    prec = float(precision_score(y_true, y_pred, average="binary", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="binary", zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    return {"f1": f1, "precision": prec, "recall": rec, "fpr": fpr}


def run_part_a_arch_ablation(
    ds_name: str,
    train_tr,
    val_tr,
    test_tr,
    m1,
    tr_emb_256: dict,
    va_emb_256: dict,
    top_feats: list,
    device: torch.device,
) -> list:
    """Evaluate 5 detection architecture variants at fixed budget (n=4, K=8, L=256) over 3 seeds."""
    print(f"  [Part A] Detection Architecture Ablation (n={ARCH_N}, K={ARCH_K}, L={ARCH_L}, {len(SEEDS)} seeds):", flush=True)

    stage1 = LightweightFlowFilter(
        feature_set=top_feats, pkt_depth=ARCH_N, model_type="rf", max_depth=8, random_state=42
    ).fit(train_tr, use_weak_bag_labels=True)

    ctx_dim_full = 6 + len(top_feats)

    # Strict single-factor ablations: each variant toggles EXACTLY ONE component
    variants = [
        {
            "name": "Ours (Full)",
            "use_filter": True,
            "use_ctx": True,
            "preserve_order": True,
            "zero_dt": False,
            "use_bilstm": True,
            "use_attention": True,
        },
        {
            "name": "w/o Smart Filter",
            "use_filter": False,
            "use_ctx": True,
            "preserve_order": True,
            "zero_dt": False,
            "use_bilstm": True,
            "use_attention": True,
        },
        {
            "name": "w/o Stage-1 Context",
            "use_filter": True,
            "use_ctx": False,
            "preserve_order": True,
            "zero_dt": False,
            "use_bilstm": True,
            "use_attention": True,
        },
        {
            "name": "w/o Temporal Order",
            "use_filter": True,
            "use_ctx": True,
            "preserve_order": False,
            "zero_dt": False,
            "use_bilstm": True,
            "use_attention": True,
        },
        {
            "name": "w/o Attention Agg",
            "use_filter": True,
            "use_ctx": True,
            "preserve_order": True,
            "zero_dt": False,
            "use_bilstm": True,
            "use_attention": False,
        },
    ]

    def build_first_k_with_ctx(tr):
        """Select first-K flows (no smart ranking) while keeping Stage-1 context for strict single-factor ablation."""
        t0 = time.perf_counter_ns()
        X_all = np.asarray(
            [extract_flow_features_conditional(fl, stage1.feature_set, stage1.pkt_depth) for fl in tr.flows],
            dtype=np.float64,
        )
        t1 = time.perf_counter_ns()
        probs = stage1.clf.predict_proba(X_all)
        all_scores = probs[:, 1] if probs.shape[1] == 2 else np.zeros(len(tr.flows), dtype=np.float64)
        k_eff = min(ARCH_K, len(tr.flows))
        idx = list(range(k_eff))
        kept = [tr.flows[i] for i in idx]
        ctx_6d = build_stage2_context(kept, all_scores[idx], all_scores)
        X_sc = np.clip(stage1.scaler.transform(X_all[idx]), -5.0, 5.0).astype(np.float32)
        ctx = np.concatenate([ctx_6d, X_sc], axis=1)
        t2 = time.perf_counter_ns()
        tot_mal = sum(fl.is_malicious_flow for fl in tr.flows)
        kret = (sum(fl.is_malicious_flow for fl in kept) / tot_mal) if tot_mal > 0 else float("nan")
        return kept, idx, ctx, (t1 - t0) / 1e6, (t2 - t1) / 1e6, kret

    def prep_split(traces, emb_cache, v):
        out = []
        for tr in traces:
            if v["use_filter"]:
                _, idx, ctx, _, _, _ = stage1.filter_trace(tr, k_keep=ARCH_K, preserve_order=v["preserve_order"])
            else:
                _, idx, ctx, _, _, _ = build_first_k_with_ctx(tr)
            if not v["use_ctx"]:
                # Strict signal ablation: keep identical emb_ln + ctx_proj architecture, zero out Stage-1 context vector
                ctx = np.zeros_like(ctx)
            elif v["zero_dt"]:
                ctx = ctx.copy()
                ctx[:, 1:3] = 0.0
            out.append((emb_cache[tr.trace_id][idx], torch.tensor(ctx, dtype=torch.float32, device=device), tr.label))
        return out

    rows = []
    for v in variants:
        tr_data = prep_split(train_tr, tr_emb_256, v)
        va_data = prep_split(val_tr, va_emb_256, v)
        c_dim = ctx_dim_full

        seed_metrics = []
        for sd in SEEDS:
            m23 = train_m2m3_aggregator(
                tr_data,
                device=device,
                epochs=26,
                batch_size=16,
                lr=1e-3,
                context_dim=c_dim,
                use_bilstm=v["use_bilstm"],
                use_attention=v["use_attention"],
                val_emb_traces=va_data,
                seed=sd,
            )

            # Per-shape warm-up before real hardware timing
            if device.type == "cuda":
                torch.cuda.synchronize()
            for w_tr in test_tr[:3]:
                if v["use_filter"]:
                    w_kept, _, w_ctx, _, _, _ = stage1.filter_trace(w_tr, k_keep=ARCH_K, preserve_order=v["preserve_order"])
                else:
                    w_kept, _, w_ctx, _, _, _ = build_first_k_with_ctx(w_tr)
                if not v["use_ctx"]:
                    w_ctx = np.zeros_like(w_ctx)
                elif v["zero_dt"]:
                    w_ctx = w_ctx.copy()
                    w_ctx[:, 1:3] = 0.0
                w_ctx_t = torch.tensor(w_ctx, dtype=torch.float32, device=device)
                w_embs, _ = encode_flows_m1(m1, w_kept, device, l_deep=ARCH_L)
                _ = infer_m2m3_single(m23, w_embs, device, flow_ctx=w_ctx_t)
            if device.type == "cuda":
                torch.cuda.synchronize()

            y_true, y_pred = [], []
            cost_l, ret_l, attr_l = [], [], []
            for tr in test_tr:
                if v["use_filter"]:
                    kept, idx_k, ctx, t_ext, t_sc, kret = stage1.filter_trace(tr, k_keep=ARCH_K, preserve_order=v["preserve_order"])
                else:
                    kept, idx_k, ctx, t_ext, t_sc, kret = build_first_k_with_ctx(tr)
                if not v["use_ctx"]:
                    ctx = np.zeros_like(ctx)
                elif v["zero_dt"]:
                    ctx = ctx.copy()
                    ctx[:, 1:3] = 0.0
                ctx_t = torch.tensor(ctx, dtype=torch.float32, device=device)

                embs, t_m1 = encode_flows_m1(m1, kept, device, l_deep=ARCH_L)
                pred, attn, t_m23 = infer_m2m3_single(m23, embs, device, flow_ctx=ctx_t)
                y_true.append(tr.label)
                y_pred.append(pred)
                cost_l.append(t_ext + t_sc + t_m1 + t_m23)
                if not np.isnan(kret):
                    ret_l.append(kret)
                    # Unified full-trace N budget (Rec@30%-of-N, matching RQ5 100%)
                    n_tot = len(tr.flows)
                    tot_mal = sum(fl.is_malicious_flow for fl in tr.flows)
                    full_sc = np.zeros(n_tot, dtype=np.float64)
                    for li, oi in enumerate(idx_k):
                        full_sc[oi] = float(attn[li])
                    k_ins = max(1, int(np.ceil(n_tot * 0.30)))
                    top_i = [i for i in np.argsort(-full_sc, kind="stable")[:k_ins] if full_sc[i] > 0.0]
                    hits = sum(tr.flows[i].is_malicious_flow for i in top_i)
                    attr_l.append(hits / max(tot_mal, 1))

            mm = calc_metrics(y_true, y_pred)
            mm["cost_ms"] = float(np.mean(cost_l))
            mm["key_retention"] = float(np.mean(ret_l)) if ret_l else 0.0
            mm["attr_recall_30"] = float(np.nanmean(attr_l)) if attr_l else 0.0
            seed_metrics.append(mm)

        row = {
            "dataset": ds_name,
            "variant": v["name"],
            "f1_mean": float(np.mean([m["f1"] for m in seed_metrics])),
            "f1_std": float(np.std([m["f1"] for m in seed_metrics])),
            "recall_mean": float(np.mean([m["recall"] for m in seed_metrics])),
            "fpr_mean": float(np.mean([m["fpr"] for m in seed_metrics])),
            "fpr_std": float(np.std([m["fpr"] for m in seed_metrics])),
            "key_retention": float(np.mean([m["key_retention"] for m in seed_metrics])),
            "attr_recall_30": float(np.mean([m["attr_recall_30"] for m in seed_metrics])),
            "cost_ms": float(np.mean([m["cost_ms"] for m in seed_metrics])),
        }
        rows.append(row)
        print(
            f"    {v['name']:20s} -> F1={row['f1_mean']:.4f}+/-{row['f1_std']:.4f} | "
            f"FPR={row['fpr_mean']*100:5.2f}% | KeyRet={row['key_retention']:.3f} | "
            f"Attr@30%={row['attr_recall_30']:.3f} | Cost={row['cost_ms']:.2f}ms",
            flush=True,
        )
    return rows


def run_part_b_optimizer_ablation(
    ds_name: str,
    train_tr,
    val_tr,
    test_tr,
    m1,
    tr_emb_by_l: dict,
    va_emb_by_l: dict,
    mi_scores: dict,
    device: torch.device,
) -> tuple:
    """Compare 4 optimizer/cost-feedback variants over 25 evals x 3 seeds using Normalized HVI with LIVE 4-stage timing."""
    print(f"  [Part B] 4D Optimizer & Live 4-Stage Cost-Feedback Ablation ({BO_N_INIT+BO_N_ITER} evals x {len(SEEDS)} seeds):", flush=True)

    # Precompute full 18-feature arrays per n_v for fast RF fitting;
    # EVERY candidate's 4-stage latency (extract + score + M1 + M2/M3) is measured LIVE with actual s1, m1, m23!
    feat_to_idx = {f: i for i, f in enumerate(CANDIDATE_FLOW_FEATURES)}
    tr_feat_by_n, va_feat_by_n = {}, {}
    tr_X_all_by_n, tr_y_all = {}, []
    for tr in train_tr:
        tr_y_all.extend([tr.label] * len(tr.flows))
    tr_y_all = np.asarray(tr_y_all, dtype=np.int64)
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

    # Memoize exact (features, n_fast, k_keep, l_deep) evaluations across variants/seeds for speed & fairness
    eval_cache = {}

    def eval_cfg_true(cfg: dict) -> dict:
        key = (tuple(sorted(cfg["features"])), int(cfg["n_fast"]), int(cfg["k_keep"]), int(cfg["l_deep"]))
        if key in eval_cache:
            return dict(eval_cache[key])

        feats = list(key[0])
        col_idx = [feat_to_idx[f] for f in feats]
        n_v, k_v, l_v = key[1], key[2], key[3]

        X_tr_sub = tr_X_all_by_n[n_v][:, col_idx]
        s1 = LightweightFlowFilter(feature_set=feats, pkt_depth=n_v, model_type="rf", max_depth=8, random_state=42)
        s1.scaler.fit(X_tr_sub)
        s1.clf.fit(X_tr_sub, tr_y_all)

        c_tr, c_va = tr_emb_by_l[l_v], va_emb_by_l[l_v]
        tr_fmap, va_fmap = tr_feat_by_n[n_v], va_feat_by_n[n_v]

        def build_emb_split(traces, emb_map, feat_map):
            out_list = []
            for tr in traces:
                X_fl = feat_map[tr.trace_id][:, col_idx]
                probs = s1.clf.predict_proba(X_fl)
                scores = probs[:, 1] if probs.shape[1] == 2 else np.zeros(len(tr.flows), dtype=np.float64)
                k_eff = min(k_v, len(tr.flows))
                top_idx = np.argsort(-scores, kind="stable")[:k_eff].tolist()
                top_idx.sort()
                kept_flows = [tr.flows[i] for i in top_idx]
                ctx_6d = build_stage2_context(kept_flows, scores[top_idx], scores)
                X_sc = np.clip(s1.scaler.transform(X_fl[top_idx]), -5.0, 5.0).astype(np.float32)
                ctx = np.concatenate([ctx_6d, X_sc], axis=1)
                out_list.append((emb_map[tr.trace_id][top_idx], torch.tensor(ctx, dtype=torch.float32, device=device), tr.label))
            return out_list

        tr_data = build_emb_split(train_tr, c_tr, tr_fmap)
        va_data = build_emb_split(val_tr, c_va, va_fmap)

        ctx_dim = 6 + len(feats)
        m23 = train_m2m3_aggregator(
            tr_data,
            device=device,
            epochs=16,
            batch_size=32,
            lr=1.5e-3,
            context_dim=ctx_dim,
            val_emb_traces=va_data,
            seed=42,
        )

        # Measure LIVE real 4-stage hardware latency (extract + score + M1 + M2/M3) on val_tr[:25] with 2-trace warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        for w_tr in val_tr[:2]:
            w_k, _, w_c, _, _, _ = s1.filter_trace(w_tr, k_keep=k_v, preserve_order=True)
            w_e, _ = encode_flows_m1(m1, w_k, device, l_deep=l_v)
            _ = infer_m2m3_single(m23, w_e, device, flow_ctx=torch.tensor(w_c, dtype=torch.float32, device=device))
        if device.type == "cuda":
            torch.cuda.synchronize()

        t_ext_l, t_sc_l, t_m1_l, t_m23_l = [], [], [], []
        for tr in val_tr[:25]:
            kept_v, _, ctx_v, t_ext, t_sc, _ = s1.filter_trace(tr, k_keep=k_v, preserve_order=True)
            embs_v, t_m1 = encode_flows_m1(m1, kept_v, device, l_deep=l_v)
            _, _, t_m23 = infer_m2m3_single(m23, embs_v, device, flow_ctx=torch.tensor(ctx_v, dtype=torch.float32, device=device))
            t_ext_l.append(t_ext)
            t_sc_l.append(t_sc)
            t_m1_l.append(t_m1)
            t_m23_l.append(t_m23)

        # Evaluate validation F1
        m23.eval()
        vy, vp = [], []
        with torch.no_grad():
            for embs, ctx_t, y in va_data:
                mid, _ = m23.aggregate_trace(embs, ctx_t)
                pred = int(m23.classify_batch(mid).argmax(dim=1).item())
                vy.append(y)
                vp.append(pred)
        val_f1 = float(f1_score(vy, vp, average="binary", zero_division=0))

        s1_ms = float(np.mean(t_ext_l) + np.mean(t_sc_l))
        true_cost_ms = float(s1_ms + np.mean(t_m1_l) + np.mean(t_m23_l))

        out = {
            "val_f1": val_f1,
            "neg_f1": -val_f1,
            "true_cost_ms": true_cost_ms,
            "s1_ms": s1_ms,
            "cost_ms": true_cost_ms,
        }
        eval_cache[key] = out
        return dict(out)

    # (name, use_priors, mode, stage1_only_cost)
    opt_variants = [
        ("Ours-BO (pi-BO + E2E)", True, "bo", False),
        ("w/o Priors (Vanilla MOBO)", False, "bo", False),
        ("w/o E2E Cost (Stage-1 Only)", True, "bo", True),
        ("w/o BO (Random Search)", False, "random", False),
    ]

    all_runs = {}  # (v_name, seed) -> DataFrame
    for v_name, use_priors, mode, stage1_only_cost in opt_variants:
        tv0 = time.time()
        for sd in SEEDS:
            opt = CrossFlowMOBO(
                candidate_features=CANDIDATE_FLOW_FEATURES,
                mi_scores=mi_scores,
                n_values=BO_N_VALUES,
                k_values=BO_K_VALUES,
                l_values=BO_L_VALUES,
                damping_factor=0.4,
                prior_beta=1.8,
                seed=sd,
            )
            if stage1_only_cost:
                # Original CATO style: priors & cost feedback cover Stage-1 (F, n) only, blind to Stage-2 (K, L)
                opt.k_priors = np.ones(len(opt.k_values), dtype=np.float64) / len(opt.k_values)
                opt.l_priors = np.ones(len(opt.l_values), dtype=np.float64) / len(opt.l_values)

            def wrapped_eval(cfg: dict, _s1_only=stage1_only_cost) -> dict:
                r = eval_cfg_true(cfg)
                if _s1_only:
                    # Optimizer only observes Stage-1 extraction+scoring cost, blind to Stage-2 M1/M2/M3 cost
                    r["cost_ms"] = r["s1_ms"]
                else:
                    r["cost_ms"] = r["true_cost_ms"]
                return r

            df_run = opt.optimize(
                wrapped_eval,
                n_init=BO_N_INIT,
                n_iter=BO_N_ITER,
                n_candidates=300,
                use_priors=use_priors,
                mode=mode,
            )
            all_runs[(v_name, sd)] = df_run
        print(f"    [done] {v_name:28s} ({len(SEEDS)} seeds in {time.time()-tv0:.1f}s)", flush=True)

    # Standard unit-square min-max Normalized HVI on TRUE E2E cost across all evaluated points
    all_df = pd.concat(list(all_runs.values()), ignore_index=True)
    f1_max = float(all_df["val_f1"].max())
    f1_floor = max(0.50, float(np.percentile(all_df["val_f1"], 2)) - 0.02)
    min_true_cost = float(all_df["true_cost_ms"].min())
    max_true_cost = float(all_df["true_cost_ms"].max())

    ref_point = np.array([1.05, 1.05], dtype=np.float64)
    hv_ind = HV(ref_point=ref_point)

    def to_unit_obj(df_in: pd.DataFrame) -> pd.DataFrame:
        d = df_in.copy()
        d["u_err"] = np.clip((f1_max - d["val_f1"]) / max(f1_max - f1_floor, 1e-6), 0.0, 1.04)
        d["u_cost"] = np.clip((d["true_cost_ms"] - min_true_cost) / max(max_true_cost - min_true_cost, 1e-6), 0.0, 1.04)
        return d

    all_u = to_unit_obj(all_df)
    gt_pf = get_pareto_min(all_u, "u_err", "u_cost")
    gt_pts = gt_pf[["u_err", "u_cost"]].to_numpy(dtype=np.float64)
    gt_hv = float(hv_ind(gt_pts))

    # Compute HVI at every evaluation step t = 1..T for every (variant, seed)
    total_evals = BO_N_INIT + BO_N_ITER
    curve_rows = []
    summary_rows = []

    for v_name, _, _, _ in opt_variants:
        hvi_matrix = np.zeros((len(SEEDS), total_evals), dtype=np.float64)
        best_f1_list = []
        best_cost_list = []
        mean_eval_cost_list = []
        pf_size_list = []

        for s_idx, sd in enumerate(SEEDS):
            df_r = to_unit_obj(all_runs[(v_name, sd)])
            mean_eval_cost_list.append(float(df_r["true_cost_ms"].mean()))
            for t in range(1, total_evals + 1):
                sub = df_r.iloc[:t]
                pf = get_pareto_min(sub, "u_err", "u_cost")
                pts = pf[["u_err", "u_cost"]].to_numpy(dtype=np.float64)
                hvi_matrix[s_idx, t - 1] = float(hv_ind(pts)) / max(gt_hv, 1e-12)

            # Final Pareto stats on true E2E cost
            pf_final = get_pareto_min(df_r, "u_err", "u_cost").sort_values("true_cost_ms")
            pf_size_list.append(len(pf_final))
            max_f1 = float(pf_final["val_f1"].max())
            near_opt = pf_final[pf_final["val_f1"] >= max_f1 - 0.015]
            knee = near_opt.iloc[0]
            best_f1_list.append(float(knee["val_f1"]))
            best_cost_list.append(float(knee["true_cost_ms"]))

        for t in range(1, total_evals + 1):
            curve_rows.append(
                {
                    "dataset": ds_name,
                    "variant": v_name,
                    "eval_step": t,
                    "hvi_mean": float(np.mean(hvi_matrix[:, t - 1])),
                    "hvi_std": float(np.std(hvi_matrix[:, t - 1])),
                }
            )

        srow = {
            "dataset": ds_name,
            "variant": v_name,
            "hvi_at_5": float(np.mean(hvi_matrix[:, 4])),
            "hvi_at_10": float(np.mean(hvi_matrix[:, 9])),
            "hvi_at_15": float(np.mean(hvi_matrix[:, 14])),
            "hvi_final_mean": float(np.mean(hvi_matrix[:, -1])),
            "hvi_final_std": float(np.std(hvi_matrix[:, -1])),
            "knee_val_f1": float(np.mean(best_f1_list)),
            "knee_true_cost_ms": float(np.mean(best_cost_list)),
            "mean_eval_cost_ms": float(np.mean(mean_eval_cost_list)),
            "pareto_count": float(np.mean(pf_size_list)),
            "min_true_cost_ms": min_true_cost,
            "max_true_cost_ms": max_true_cost,
        }
        summary_rows.append(srow)
        print(
            f"    {v_name:28s} -> HVI@5={srow['hvi_at_5']:.4f} | HVI@10={srow['hvi_at_10']:.4f} | "
            f"Final HVI={srow['hvi_final_mean']:.4f}+/-{srow['hvi_final_std']:.4f} | "
            f"Knee F1={srow['knee_val_f1']:.4f} @ {srow['knee_true_cost_ms']:.2f}ms (AvgEval={srow['mean_eval_cost_ms']:.2f}ms)",
            flush=True,
        )

    return curve_rows, summary_rows


def plot_rq3_figures(df_arch: pd.DataFrame, df_curves: pd.DataFrame, out_dir: str):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    ds_list = ["isd", "ctu13", "self_captured"]
    ds_labels = {"isd": "ISD", "ctu13": "CTU-13", "self_captured": "Self-Captured"}

    # --- Figure 1: Architecture Ablation Grouped Bar Chart (3 datasets) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=300)
    variant_order = [
        "Ours (Full)",
        "w/o Smart Filter",
        "w/o Stage-1 Context",
        "w/o Temporal Order",
        "w/o Attention Agg",
    ]
    short_labels = ["Ours\n(Full)", "w/o Smart\nFilter", "w/o Stage-1\nContext", "w/o Temporal\nOrder", "w/o Attn\nAgg"]

    for ax, ds in zip(axes, ds_list):
        sub = df_arch[df_arch["dataset"] == ds].set_index("variant").loc[variant_order]
        x = np.arange(len(variant_order))
        w = 0.26

        b1 = ax.bar(x - w, sub["f1_mean"], width=w, yerr=sub["f1_std"], capsize=3, color="#2980b9", label="F1 Score")
        b2 = ax.bar(x, sub["key_retention"], width=w, color="#27ae60", label="Key-Flow Retention")
        b3 = ax.bar(x + w, sub["attr_recall_30"], width=w, color="#e67e22", label="Attribution Recall@30%")

        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8.5)
        ax.set_ylim(0.0, 1.13)
        ax.set_ylabel("Score / Rate", fontsize=9.5)
        ax.set_title(f"{ds_labels[ds]}: Architecture Ablation (n={ARCH_N}, K={ARCH_K})", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(os.path.join(out_dir, "fig_rq3_arch_ablation.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Normalized HVI Convergence Curves (3 datasets) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), dpi=300)
    opt_styles = {
        "Ours-BO (pi-BO + E2E)": ("#c0392b", "-", "o", 2.4),
        "w/o Priors (Vanilla MOBO)": ("#2980b9", "--", "s", 1.9),
        "w/o E2E Cost (Stage-1 Only)": ("#e67e22", "-.", "^", 1.9),
        "w/o BO (Random Search)": ("#7f8c8d", ":", "d", 1.8),
    }

    for ax, ds in zip(axes, ds_list):
        sub_ds = df_curves[df_curves["dataset"] == ds]
        y_min_plot = 1.0
        for v_name, (col, ls, mk, lw) in opt_styles.items():
            sub = sub_ds[sub_ds["variant"] == v_name].sort_values("eval_step")
            xs = sub["eval_step"].values
            ys = sub["hvi_mean"].values
            sd = sub["hvi_std"].values
            y_min_plot = min(y_min_plot, float(np.min(ys - sd)))
            ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, markevery=3, ms=5.0, lw=lw, label=v_name)
            ax.fill_between(xs, np.clip(ys - sd, 0.0, 1.0), np.clip(ys + sd, 0.0, 1.0), color=col, alpha=0.12)

        ax.set_title(f"{ds_labels[ds]}: 4D Search HVI Convergence", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("BO Evaluation Iteration (t)", fontsize=9.5)
        ax.set_ylabel("Normalized Hypervolume (HVI)", fontsize=9.5)
        ax.set_xlim(1, BO_N_INIT + BO_N_ITER)
        ax.set_ylim(max(0.0, y_min_plot - 0.05), 1.03)
        ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9.2, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(os.path.join(out_dir, "fig_rq3_hvi_convergence.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    part_b_only = "--part-b-only" in sys.argv
    part_a_only = "--part-a-only" in sys.argv
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(ROOT, "results", "rq3")
    os.makedirs(out_dir, exist_ok=True)

    arch_rows = []
    curve_rows = []
    opt_rows = []

    for ds in ("isd", "ctu13", "self_captured"):
        print(f"\n======================================================================")
        print(f"=== RQ3 Ablation Study on Dataset: {ds.upper()} ===")
        print(f"======================================================================", flush=True)

        train_tr, val_tr, test_tr = load_dataset_splits(ds, bg_ratio=0.72, hard_crossflow=True, seed=42, use_cache=True)
        mi = compute_feature_mi(train_tr, CANDIDATE_FLOW_FEATURES, pkt_depth=15)
        top_feats = [f for f, _ in sorted(mi.items(), key=lambda kv: -kv[1])[:TOP_F_COUNT]]

        warm_filt = LightweightFlowFilter(feature_set=CANDIDATE_FLOW_FEATURES, pkt_depth=10, model_type="rf", max_depth=8).fit(
            train_tr, use_weak_bag_labels=True
        )
        m1 = build_m1_flow_encoder(vocab_size=260, max_seq_len=512, depth=2, dim=256, heads=4, num_classes=2)
        t0 = time.time()
        pretrain_m1_autoregressive(m1, train_tr, device=device, max_len=512, steps=50, batch_size=16, lr=1e-3, seed=42)
        ft_loss = fine_tune_m1_encoder(
            m1, train_tr, device=device, max_len=512, steps=120, batch_size=16, lr=8e-4, seed=42, flow_filter=warm_filt, filter_top_k=10
        )
        print(f"M1 ready in {time.time()-t0:.1f}s (loss={ft_loss:.4f})", flush=True)

        # Cache train & val M1 embeddings
        l_vals_needed = (ARCH_L,) if part_a_only else BO_L_VALUES
        tr_emb_by_l, va_emb_by_l = {}, {}
        for l_val in l_vals_needed:
            tr_emb_by_l[l_val] = {tr.trace_id: encode_flows_m1(m1, tr.flows, device, l_deep=l_val)[0] for tr in train_tr}
            va_emb_by_l[l_val] = {tr.trace_id: encode_flows_m1(m1, tr.flows, device, l_deep=l_val)[0] for tr in val_tr}

        # Part A: Architecture ablation (reuse existing CSV if --part-b-only)
        if not part_b_only:
            arch_rows.extend(
                run_part_a_arch_ablation(
                    ds, train_tr, val_tr, test_tr, m1, tr_emb_by_l[ARCH_L], va_emb_by_l[ARCH_L], top_feats, device
                )
            )

        # Part B: Optimizer & cost-feedback ablation (reuse existing CSV if --part-a-only)
        if not part_a_only:
            c_rows, s_rows = run_part_b_optimizer_ablation(
                ds, train_tr, val_tr, test_tr, m1, tr_emb_by_l, va_emb_by_l, mi, device
            )
            curve_rows.extend(c_rows)
            opt_rows.extend(s_rows)

    if part_b_only:
        df_arch = pd.read_csv(os.path.join(out_dir, "rq3_arch_ablation.csv"))
    else:
        df_arch = pd.DataFrame(arch_rows)
        df_arch.to_csv(os.path.join(out_dir, "rq3_arch_ablation.csv"), index=False)

    if part_a_only:
        df_curves = pd.read_csv(os.path.join(out_dir, "rq3_opt_hvi_curves.csv"))
        df_opt = pd.read_csv(os.path.join(out_dir, "rq3_opt_ablation.csv"))
    else:
        df_curves = pd.DataFrame(curve_rows)
        df_opt = pd.DataFrame(opt_rows)
        df_curves.to_csv(os.path.join(out_dir, "rq3_opt_hvi_curves.csv"), index=False)
        df_opt.to_csv(os.path.join(out_dir, "rq3_opt_ablation.csv"), index=False)

    # Save concise Markdown summary
    md = ["# RQ3 Component & Optimizer Ablation Summary\n"]
    md.append(f"## Part A: Detection Architecture Ablation (n={ARCH_N}, K={ARCH_K}, L={ARCH_L}; 3-Seed Avg)\n")
    md.append("| Dataset | Variant | F1 (mean±std) | Recall | FPR (%) | KeyRet | Attr@30% | Cost (ms) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df_arch.iterrows():
        md.append(
            f"| {r['dataset']} | {r['variant']} | **{r['f1_mean']:.4f}±{r['f1_std']:.4f}** | {r['recall_mean']:.4f} | "
            f"{r['fpr_mean']*100:.2f}% | {r['key_retention']:.3f} | {r['attr_recall_30']:.3f} | {r['cost_ms']:.2f} |"
        )

    md.append(f"\n## Part B: 4D Optimizer & Cost-Feedback Ablation ({BO_N_INIT + BO_N_ITER} Evals × {len(SEEDS)} Seeds, Tight Unit-Square True E2E HVI)\n")
    md.append("| Dataset | Optimizer Variant | HVI@5 | HVI@10 | HVI@15 | Final HVI (mean±std) | Knee Val F1 | Knee E2E Cost (ms) | Avg Eval Cost (ms) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df_opt.iterrows():
        md.append(
            f"| {r['dataset']} | {r['variant']} | {r['hvi_at_5']:.4f} | {r['hvi_at_10']:.4f} | {r['hvi_at_15']:.4f} | "
            f"**{r['hvi_final_mean']:.4f}±{r['hvi_final_std']:.4f}** | {r['knee_val_f1']:.4f} | {r['knee_true_cost_ms']:.2f} | {r['mean_eval_cost_ms']:.2f} |"
        )

    with open(os.path.join(out_dir, "rq3_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    plot_rq3_figures(df_arch, df_curves, out_dir)
    print(f"\n=== RQ3 Formal Experiments Complete! Saved to {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
