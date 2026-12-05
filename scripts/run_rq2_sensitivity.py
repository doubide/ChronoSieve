"""RQ2 Formal Experiment: Sensitivity to Observation Depth (n, L), Flow Budget (K), and 4-Stage Latency Breakdown.

Runs controlled one-at-a-time parameter sweeps across all 3 Hard Cross-Flow datasets
(ISD, CTU-13, Self-Captured; 500 traces each):
  - Sweep 1: Stage-1 packet depth `n` in [1, 2, 4, 6, 10, 15, 20] (fixed K=8, L=256)
  - Sweep 2: Retained flow budget `K` in [2, 4, 6, 8, 12, 16, 24, All] (fixed n=4, L=256)
  - Sweep 3: Deep truncation length `L` in [64, 128, 256, 384, 512] (fixed n=4, K=8)

Generates:
  - results/rq2/rq2_sweep_{n,k,l}.csv & rq2_summary.md
  - results/rq2/fig_rq2_sensitivity_curves.png (3-panel parameter sensitivity across 3 datasets)
  - results/rq2/fig_rq2_latency_breakdown.png (3-panel 4-stage stacked latency breakdown vs K + F1 overlay)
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
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cost_aware_tracegram.datasets import load_dataset_splits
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
    pretrain_m1_autoregressive,
    train_m2m3_aggregator,
)


N_GRID = [1, 2, 4, 6, 10, 15, 20]
K_GRID = [2, 4, 6, 8, 12, 16, 24, 999]  # 999 denotes "All" flows in trace
L_GRID = [64, 128, 256, 384, 512]

N_BASE = 4
K_BASE = 8
L_BASE = 256
TOP_F_COUNT = 10


def calc_metrics(y_true, y_pred):
    f1 = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    prec = float(precision_score(y_true, y_pred, average="binary", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="binary", zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    return {"f1": f1, "precision": prec, "recall": rec, "fpr": fpr}


def run_dataset_rq2(ds_name: str, device: torch.device):
    print(f"\n======================================================================")
    print(f"=== RQ2 Sensitivity & Breakdown on Dataset: {ds_name.upper()} ===")
    print(f"======================================================================", flush=True)

    train_tr, val_tr, test_tr = load_dataset_splits(ds_name, bg_ratio=0.72, hard_crossflow=True, seed=42, use_cache=True)
    mi = compute_feature_mi(train_tr, CANDIDATE_FLOW_FEATURES, pkt_depth=15)
    top_feats = [f for f, _ in sorted(mi.items(), key=lambda kv: -kv[1])[:TOP_F_COUNT]]
    print(f"Selected top-{TOP_F_COUNT} MI features: {top_feats}", flush=True)

    # Pretrain + Stage-1 denoised fine-tune M1 once per dataset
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
    _ = encode_flows_m1(m1, test_tr[0].flows[:4], device, l_deep=256)

    # Cache train & val M1 embeddings for each L in L_GRID (test inference is ALWAYS uncached!)
    tr_emb_cache, va_emb_cache = {}, {}
    for l_val in L_GRID:
        tr_emb_cache[l_val] = {tr.trace_id: encode_flows_m1(m1, tr.flows, device, l_deep=l_val)[0] for tr in train_tr}
        va_emb_cache[l_val] = {tr.trace_id: encode_flows_m1(m1, tr.flows, device, l_deep=l_val)[0] for tr in val_tr}

    # Cache trained Stage-1 filter per n_fast
    s1_cache = {}
    def get_stage1(n_val: int) -> LightweightFlowFilter:
        if n_val not in s1_cache:
            s1_cache[n_val] = LightweightFlowFilter(
                feature_set=top_feats, pkt_depth=n_val, model_type="rf", max_depth=8, random_state=42
            ).fit(train_tr, use_weak_bag_labels=True)
        return s1_cache[n_val]

    eval_memo = {}

    def eval_config(n_val: int, k_val: int, l_val: int) -> dict:
        key = (n_val, k_val, l_val)
        if key in eval_memo:
            return dict(eval_memo[key])

        stage1 = get_stage1(n_val)
        tr_data, va_data = [], []
        c_tr, c_va = tr_emb_cache[l_val], va_emb_cache[l_val]
        for tr in train_tr:
            _, idx, ctx, _, _, _ = stage1.filter_trace(tr, k_keep=k_val, preserve_order=True)
            tr_data.append((c_tr[tr.trace_id][idx], torch.tensor(ctx, dtype=torch.float32, device=device), tr.label))
        for tr in val_tr:
            _, idx, ctx, _, _, _ = stage1.filter_trace(tr, k_keep=k_val, preserve_order=True)
            va_data.append((c_va[tr.trace_id][idx], torch.tensor(ctx, dtype=torch.float32, device=device), tr.label))

        ctx_dim = 6 + len(top_feats)
        m23 = train_m2m3_aggregator(
            tr_data,
            device=device,
            epochs=26,
            batch_size=16,
            lr=1e-3,
            context_dim=ctx_dim,
            val_emb_traces=va_data,
            seed=42,
        )

        # Per-shape CUDA & CPU warm-up before uncached real hardware timing on test_tr
        if device.type == "cuda":
            torch.cuda.synchronize()
        for warm_tr in test_tr[:3]:
            w_kept, _, w_ctx, _, _, _ = stage1.filter_trace(warm_tr, k_keep=k_val, preserve_order=True)
            w_embs, _ = encode_flows_m1(m1, w_kept, device, l_deep=l_val)
            _ = infer_m2m3_single(m23, w_embs, device, flow_ctx=torch.tensor(w_ctx, dtype=torch.float32, device=device))
        if device.type == "cuda":
            torch.cuda.synchronize()

        # Uncached real hardware timing on test_tr
        y_true, y_pred = [], []
        t_ext_l, t_sc_l, t_m1_l, t_m23_l = [], [], [], []
        ret_l, attr_l, kept_l = [], [], []
        for tr in test_tr:
            kept, _, ctx, t_ext, t_sc, kret = stage1.filter_trace(tr, k_keep=k_val, preserve_order=True)
            embs, t_m1 = encode_flows_m1(m1, kept, device, l_deep=l_val)
            pred, attn, t_m23 = infer_m2m3_single(m23, embs, device, flow_ctx=torch.tensor(ctx, dtype=torch.float32, device=device))
            y_true.append(tr.label)
            y_pred.append(pred)
            t_ext_l.append(t_ext)
            t_sc_l.append(t_sc)
            t_m1_l.append(t_m1)
            t_m23_l.append(t_m23)
            kept_l.append(len(kept))
            if not np.isnan(kret):
                ret_l.append(kret)
                tot_mal = sum(fl.is_malicious_flow for fl in tr.flows)
                attr_l.append(compute_attribution_recall(kept, attn, tot_mal, top_frac=0.30))

        m = calc_metrics(y_true, y_pred)
        m.update(
            {
                "dataset": ds_name,
                "n_fast": n_val,
                "k_keep": k_val,
                "k_label": "All" if k_val >= 999 else str(k_val),
                "l_deep": l_val,
                "avg_kept_flows": float(np.mean(kept_l)),
                "extract_ms": float(np.mean(t_ext_l)),
                "score_ms": float(np.mean(t_sc_l)),
                "m1_ms": float(np.mean(t_m1_l)),
                "m23_ms": float(np.mean(t_m23_l)),
                "cost_ms": float(np.mean(t_ext_l) + np.mean(t_sc_l) + np.mean(t_m1_l) + np.mean(t_m23_l)),
                "key_retention": float(np.mean(ret_l)) if ret_l else 0.0,
                "attr_recall_30": float(np.nanmean(attr_l)) if attr_l else 0.0,
            }
        )
        m["m1_share_pct"] = 100.0 * m["m1_ms"] / max(m["cost_ms"], 1e-6)
        m["stage1_share_pct"] = 100.0 * (m["extract_ms"] + m["score_ms"]) / max(m["cost_ms"], 1e-6)
        eval_memo[key] = m
        return dict(m)

    rows_n, rows_k, rows_l = [], [], []
    print("  [Sweep 1] Stage-1 Packet Depth n (K=8, L=256):", flush=True)
    for n_val in N_GRID:
        r = eval_config(n_val, K_BASE, L_BASE)
        rows_n.append(r)
        print(
            f"    n={n_val:2d} -> F1={r['f1']:.4f} | FPR={r['fpr']:.4f} | KeyRet={r['key_retention']:.3f} | "
            f"Cost={r['cost_ms']:.2f}ms (ext={r['extract_ms']:.2f}, sc={r['score_ms']:.2f}, M1={r['m1_ms']:.2f}, M23={r['m23_ms']:.2f})",
            flush=True,
        )

    print("  [Sweep 2] Retained Flow Budget K (n=4, L=256):", flush=True)
    for k_val in K_GRID:
        r = eval_config(N_BASE, k_val, L_BASE)
        rows_k.append(r)
        print(
            f"    K={r['k_label']:3s} (avg={r['avg_kept_flows']:4.1f}) -> F1={r['f1']:.4f} | FPR={r['fpr']:.4f} | "
            f"KeyRet={r['key_retention']:.3f} | Cost={r['cost_ms']:5.2f}ms (M1={r['m1_ms']:5.2f} [{r['m1_share_pct']:4.1f}%])",
            flush=True,
        )

    print("  [Sweep 3] Deep Token Truncation L (n=4, K=8):", flush=True)
    for l_val in L_GRID:
        r = eval_config(N_BASE, K_BASE, l_val)
        rows_l.append(r)
        print(
            f"    L={l_val:3d} -> F1={r['f1']:.4f} | FPR={r['fpr']:.4f} | Cost={r['cost_ms']:.2f}ms (M1={r['m1_ms']:.2f})",
            flush=True,
        )

    return pd.DataFrame(rows_n), pd.DataFrame(rows_k), pd.DataFrame(rows_l)


def plot_rq2_figures(df_n: pd.DataFrame, df_k: pd.DataFrame, df_l: pd.DataFrame, out_dir: str):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    ds_list = ["isd", "ctu13", "self_captured"]
    ds_labels = {"isd": "ISD", "ctu13": "CTU-13", "self_captured": "Self-Captured"}
    ds_colors = {"isd": "#2980b9", "ctu13": "#e67e22", "self_captured": "#27ae60"}
    ds_markers = {"isd": "o", "ctu13": "s", "self_captured": "^"}

    # Figure 1: 3-Panel Sensitivity Curves (F1 solid + Cost/KeyRet dashed)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), dpi=300)

    # Panel (a): Packet Depth n -> F1 (left) & Stage-1 Extract Latency (right)
    ax = axes[0]
    ax_r = ax.twinx()
    for ds in ds_list:
        sub = df_n[df_n["dataset"] == ds]
        ax.plot(sub["n_fast"], sub["f1"], marker=ds_markers[ds], color=ds_colors[ds], lw=2.0, label=f"{ds_labels[ds]} F1")
        ax_r.plot(sub["n_fast"], sub["key_retention"], linestyle="--", marker=ds_markers[ds], ms=4, alpha=0.65, color=ds_colors[ds])
    ax.set_title("(a) Sensitivity to Stage-1 Packet Depth n\n(Solid: F1 | Dashed: Key-Flow Retention)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Stage-1 Observed Packet Depth (n)", fontsize=9.5)
    ax.set_ylabel("F1 Score (solid)", fontsize=9.5)
    ax_r.set_ylabel("Key-Flow Retention (dashed)", fontsize=9.5)
    ax.set_ylim(0.55, 1.03)
    ax_r.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel (b): Flow Budget K -> F1 (left) & End-to-End Cost ms (right)
    ax = axes[1]
    ax_r = ax.twinx()
    x_pos = np.arange(len(K_GRID))
    x_lbls = ["All" if k >= 999 else str(k) for k in K_GRID]
    for ds in ds_list:
        sub = df_k[df_k["dataset"] == ds].reset_index(drop=True)
        ax.plot(x_pos, sub["f1"], marker=ds_markers[ds], color=ds_colors[ds], lw=2.0, label=f"{ds_labels[ds]} F1")
        ax_r.plot(x_pos, sub["cost_ms"], linestyle="--", marker=ds_markers[ds], ms=4, alpha=0.65, color=ds_colors[ds])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_lbls, fontsize=9)
    ax.set_title("(b) Sensitivity to Retained Flow Budget K\n(Solid: F1 | Dashed: End-to-End Latency)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Max Retained Flows per Trace (K)", fontsize=9.5)
    ax.set_ylabel("F1 Score (solid)", fontsize=9.5)
    ax_r.set_ylabel("End-to-End Latency ms (dashed)", fontsize=9.5)
    ax.set_ylim(0.55, 1.03)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel (c): Deep Truncation Length L -> F1 (left) & End-to-End Cost ms (right)
    ax = axes[2]
    ax_r = ax.twinx()
    for ds in ds_list:
        sub = df_l[df_l["dataset"] == ds]
        ax.plot(sub["l_deep"], sub["f1"], marker=ds_markers[ds], color=ds_colors[ds], lw=2.0, label=f"{ds_labels[ds]} F1")
        ax_r.plot(sub["l_deep"], sub["cost_ms"], linestyle="--", marker=ds_markers[ds], ms=4, alpha=0.65, color=ds_colors[ds])
    ax.set_xticks(L_GRID)
    ax.set_title("(c) Sensitivity to Deep Truncation Length L\n(Solid: F1 | Dashed: End-to-End Latency)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("M1 Token Truncation Length (L)", fontsize=9.5)
    ax.set_ylabel("F1 Score (solid)", fontsize=9.5)
    ax_r.set_ylabel("End-to-End Latency ms (dashed)", fontsize=9.5)
    ax.set_ylim(0.55, 1.03)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_rq2_sensitivity_curves.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: 3-Panel Stacked 4-Stage Latency Breakdown vs K (+ F1 line overlay)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), dpi=300)
    x_pos = np.arange(len(K_GRID))
    x_lbls = ["All" if k >= 999 else str(k) for k in K_GRID]

    for ax, ds in zip(axes, ds_list):
        sub = df_k[df_k["dataset"] == ds].reset_index(drop=True)
        b_ext = sub["extract_ms"].values
        b_sc = sub["score_ms"].values
        b_m1 = sub["m1_ms"].values
        b_m23 = sub["m23_ms"].values

        ax.bar(x_pos, b_ext, width=0.58, label="Stage-1 Feature Extract", color="#1abc9c")
        ax.bar(x_pos, b_sc, width=0.58, bottom=b_ext, label="Stage-1 Light Scoring", color="#3498db")
        ax.bar(x_pos, b_m1, width=0.58, bottom=b_ext + b_sc, label="Stage-2 M1 Flow Encode", color="#e74c3c")
        ax.bar(x_pos, b_m23, width=0.58, bottom=b_ext + b_sc + b_m1, label="Stage-2 M2/M3 Agg+Cls", color="#9b59b6")

        ax2 = ax.twinx()
        ax2.plot(x_pos, sub["f1"].values, color="#2c3e50", marker="D", ms=5.5, lw=2.0, label="Test F1 Score")
        ax2.set_ylim(0.55, 1.04)
        ax2.set_ylabel("F1 Score", fontsize=9.5)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbls, fontsize=9)
        ax.set_xlabel("Retained Flow Budget (K)", fontsize=9.5)
        ax.set_ylabel("End-to-End Latency (ms / trace)", fontsize=9.5)
        ax.set_title(f"{ds_labels[ds]}: 4-Stage Latency Breakdown vs. K", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[0].right_ax.get_legend_handles_labels() if hasattr(axes[0], "right_ax") else ([], [])
    # Clean unified legend
    handles = h1 + [plt.Line2D([0], [0], color="#2c3e50", marker="D", lw=2.0, label="Test F1 Score")]
    labels = l1 + ["Test F1 Score"]
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(os.path.join(out_dir, "fig_rq2_latency_breakdown.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(ROOT, "results", "rq2")
    os.makedirs(out_dir, exist_ok=True)

    n_dfs, k_dfs, l_dfs = [], [], []
    for ds in ("isd", "ctu13", "self_captured"):
        dn, dk, dl = run_dataset_rq2(ds, device)
        n_dfs.append(dn)
        k_dfs.append(dk)
        l_dfs.append(dl)

    df_n = pd.concat(n_dfs, ignore_index=True)
    df_k = pd.concat(k_dfs, ignore_index=True)
    df_l = pd.concat(l_dfs, ignore_index=True)

    df_n.to_csv(os.path.join(out_dir, "rq2_sweep_n.csv"), index=False)
    df_k.to_csv(os.path.join(out_dir, "rq2_sweep_k.csv"), index=False)
    df_l.to_csv(os.path.join(out_dir, "rq2_sweep_l.csv"), index=False)

    # Save concise Markdown summary
    md = ["# RQ2 Sensitivity & 4-Stage Latency Breakdown Summary\n"]
    md.append("## Sweep 2: Retained Flow Budget K (n=4, L=256)\n")
    md.append("| Dataset | K | Avg Flows | F1 | Recall | FPR | KeyRet | Ext (ms) | Score (ms) | M1 (ms) | M2/M3 (ms) | Total (ms) | M1 Share |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df_k.iterrows():
        md.append(
            f"| {r['dataset']} | {r['k_label']} | {r['avg_kept_flows']:.1f} | **{r['f1']:.4f}** | {r['recall']:.4f} | "
            f"{r['fpr']:.4f} | {r['key_retention']:.3f} | {r['extract_ms']:.2f} | {r['score_ms']:.2f} | "
            f"{r['m1_ms']:.2f} | {r['m23_ms']:.2f} | **{r['cost_ms']:.2f}** | {r['m1_share_pct']:.1f}% |"
        )
    with open(os.path.join(out_dir, "rq2_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    plot_rq2_figures(df_n, df_k, df_l, out_dir)
    print(f"\n=== RQ2 Formal Experiments Complete! Saved to {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
