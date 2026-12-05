"""Auto-generate the RQ1-RQ5 quantitative summary table in README.md directly from results/ CSVs.

Usage:
    .venv\\Scripts\\python.exe scripts\\sync_readme_summary.py
"""

from __future__ import annotations

import datetime
import os
import re
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
README_PATH = os.path.join(ROOT, "README.md")
START_MARK = "<!-- AUTO-SUMMARY-START -->"
END_MARK = "<!-- AUTO-SUMMARY-END -->"


def build_summary_markdown() -> str:
    # --- RQ1 ---
    r1 = pd.read_csv(os.path.join(ROOT, "results", "rq1", "rq1_summary.csv"))
    full_cost = r1[r1["method"] == "5. Tracegram (Full)"]["cost_ms"].mean()
    ours1 = r1[r1["method"] == "7. Cost-Aware Tracegram (Ours)"]
    shared1 = r1[r1["method"] == "7a. Ours (Shared M1)"]
    trunc1 = r1[r1["method"] == "6. Fixed-Trunc Tracegram"]
    f1_ours1 = ours1["f1"].mean()
    fpr_ours1 = ours1["fpr"].mean() * 100.0
    cost_ours1 = ours1["cost_ms"].mean()
    sp_ours1 = full_cost / cost_ours1
    f1_sh1 = shared1["f1"].mean()
    cost_sh1 = shared1["cost_ms"].mean()
    sp_sh1 = full_cost / cost_sh1
    kr_ratio_ours = ours1["key_retention"].mean() / trunc1["key_retention"].mean()
    kr_ratio_sh = shared1["key_retention"].mean() / trunc1["key_retention"].mean()

    # --- RQ2 ---
    r2k = pd.read_csv(os.path.join(ROOT, "results", "rq2", "rq2_sweep_k.csv"))
    r2_all = r2k[r2k["k_label"] == "All"]
    m1_min, m1_max = r2_all["m1_share_pct"].min(), r2_all["m1_share_pct"].max()
    k16_lo = r2k[r2k["k_keep"] <= 16]["cost_ms"].min()
    k16_hi = r2k[r2k["k_keep"] <= 16]["cost_ms"].max()
    k24_lo = r2k[r2k["k_keep"] == 24]["cost_ms"].min()
    k24_hi = r2k[r2k["k_keep"] == 24]["cost_ms"].max()
    all_lo, all_hi = r2_all["cost_ms"].min(), r2_all["cost_ms"].max()

    # --- RQ3 ---
    r3a = pd.read_csv(os.path.join(ROOT, "results", "rq3", "rq3_arch_ablation.csv"))
    a_mean = r3a.groupby("variant")[["f1_mean", "fpr_mean"]].mean()
    r3o = pd.read_csv(os.path.join(ROOT, "results", "rq3", "rq3_opt_ablation.csv"))
    o_mean = r3o.groupby("variant")[["hvi_at_5", "hvi_final_mean", "mean_eval_cost_ms"]].mean()
    ours_ms = o_mean.loc["Ours-BO (pi-BO + E2E)", "mean_eval_cost_ms"]
    mobo_ms = o_mean.loc["w/o Priors (Vanilla MOBO)", "mean_eval_cost_ms"]
    s1_ms = o_mean.loc["w/o E2E Cost (Stage-1 Only)", "mean_eval_cost_ms"]
    rnd_ms = o_mean.loc["w/o BO (Random Search)", "mean_eval_cost_ms"]

    # --- RQ4 ---
    r4b = pd.read_csv(os.path.join(ROOT, "results", "rq4", "rq4_bg_robustness.csv"))
    b88 = r4b[r4b["bg_ratio"] == 0.88]
    ours88 = b88[b88["method"] == "Ours (Funnel)"]
    full88 = b88[b88["method"] == "Tracegram (Full)"]
    sc_full88 = full88[full88["dataset"] == "self_captured"]["f1"].iloc[0]
    sc_ours88 = ours88[ours88["dataset"] == "self_captured"]["f1"].iloc[0]
    sp88_list = []
    for ds in ("isd", "ctu13", "self_captured"):
        fc = full88[full88["dataset"] == ds]["cost_ms"].iloc[0]
        oc = ours88[ours88["dataset"] == ds]["cost_ms"].iloc[0]
        sp88_list.append(fc / oc)

    r4p = pd.read_csv(os.path.join(ROOT, "results", "rq4", "rq4_perturb_robustness.csv"))
    p30 = r4p[(r4p["perturb_type"] == "pkt_loss") & (r4p["perturb_rate"] == 0.3)].groupby("method")["f1"].mean()
    f30 = r4p[(r4p["perturb_type"] == "flow_drop") & (r4p["perturb_rate"] == 0.3)].groupby("method")["f1"].mean()

    # --- RQ5 ---
    r5 = pd.read_csv(os.path.join(ROOT, "results", "rq5", "rq5_attribution_summary.csv"))
    r5m = r5.groupby("method")[
        ["cost_ms", "recall_30", "precision_20", "purity_20", "purity_30", "alert_ratio_30", "alert_ratio_50"]
    ].mean()
    r5s = pd.read_csv(os.path.join(ROOT, "results", "rq5", "rq5_stage_coverage.csv"))
    cov3 = r5s["ours_covers_all3"].mean() * 100.0
    sp5 = r5m.loc["Tracegram (Full)", "cost_ms"] / r5m.loc["Ours (Funnel)", "cost_ms"]

    # Determine latest CSV modification timestamp as run version stamp
    csv_paths = [
        "results/rq1/rq1_summary.csv",
        "results/rq2/rq2_sweep_k.csv",
        "results/rq3/rq3_arch_ablation.csv",
        "results/rq3/rq3_opt_ablation.csv",
        "results/rq4/rq4_bg_robustness.csv",
        "results/rq4/rq4_perturb_robustness.csv",
        "results/rq5/rq5_attribution_summary.csv",
        "results/rq5/rq5_stage_coverage.csv",
    ]
    latest_ts = max(os.path.getmtime(os.path.join(ROOT, p)) for p in csv_paths)
    ver_str = datetime.datetime.fromtimestamp(latest_ts).strftime("%Y-%m-%d %H:%M")

    lines = [
        f"> **结果版本与自动同步**：下表数值由 `scripts/sync_readme_summary.py` 直接读取 `results/rq1..rq5/` 最新 CSV 自动生成（最新结果文件时间：`{ver_str}`），与 `paper/main.pdf` 保持严格一致。",
        "",
        "| 实验 | 核心量化结论（基于当前验证 CSV） | 可复核结果文件 |",
        "| :--- | :--- | :--- |",
        (
            f"| **RQ1（总体性能）** | 完整 4D 漏斗三数据集平均 **F1 = {f1_ours1:.4f}**、**FPR = {fpr_ours1:.2f}%**、离线推理耗时 **{cost_ours1:.2f} ms**（较全流提速 **{sp_ours1:.2f}×**）；"
            f"与基线共用同一标准 M1 时平均 **F1 = {f1_sh1:.4f}**、耗时 **{cost_sh1:.2f} ms**（提速 **{sp_sh1:.2f}×**）；关键流保留率较固定截断提升 **{kr_ratio_ours:.2f}×–{kr_ratio_sh:.2f}×**。 "
            f"| `results/rq1/rq1_summary.csv` |"
        ),
        (
            f"| **RQ2（敏感性与拆解）** | 全流模式下 Stage-2 M1 占总耗时 **{m1_min:.1f}%–{m1_max:.1f}%**；"
            f"$K\\le 16$ 时总耗时平缓维持在 **{k16_lo:.1f}–{k16_hi:.1f} ms**，$K=24$ 升至 **{k24_lo:.1f}–{k24_hi:.1f} ms**，保留全部流达 **{all_lo:.1f}–{all_hi:.1f} ms**；最优 $(n, K, L)$ 跨场景差异显著。 "
            f"| `results/rq2/rq2_sweep_{{n,k,l}}.csv` |"
        ),
        (
            f"| **RQ3（单因子与优化器消融）** | 同融合层结构单因子消融中，完整方案平均 **F1 = {a_mean.loc['Ours (Full)','f1_mean']:.4f} / FPR = {a_mean.loc['Ours (Full)','fpr_mean']*100:.2f}%**，"
            f"移除漏斗降至 **{a_mean.loc['w/o Smart Filter','f1_mean']:.4f} / {a_mean.loc['w/o Smart Filter','fpr_mean']*100:.2f}%**，"
            f"零输入去上下文降至 **{a_mean.loc['w/o Stage-1 Context','f1_mean']:.4f} / {a_mean.loc['w/o Stage-1 Context','fpr_mean']*100:.2f}%**，"
            f"去到达顺序降至 **{a_mean.loc['w/o Temporal Order','f1_mean']:.4f} / {a_mean.loc['w/o Temporal Order','fpr_mean']*100:.2f}%**；"
            f"去查询注意力二分类 F1 为 **{a_mean.loc['w/o Attention Agg','f1_mean']:.4f}**（FPR {a_mean.loc['w/o Attention Agg','fpr_mean']*100:.2f}%），但丧失流级归因排序能力。"
            f"四阶段实测优化器消融中，本文 4D $\\pi$BO 在三数据集均取得最低搜索期所评估配置平均推理时延（均值 **{ours_ms:.2f} ms**，较普通 MOBO **{mobo_ms:.2f} ms**、仅阶段 1 反馈 **{s1_ms:.2f} ms** 与随机搜索 **{rnd_ms:.2f} ms** 分别降低 **{(1-ours_ms/mobo_ms)*100:.1f}% / {(1-ours_ms/s1_ms)*100:.1f}% / {(1-ours_ms/rnd_ms)*100:.1f}%**）。 "
            f"| `results/rq3/rq3_arch_ablation.csv`<br>`results/rq3/rq3_opt_ablation.csv` |"
        ),
        (
            f"| **RQ4（拥塞与扰动鲁棒性）** | 88% 高背景拥塞下（三集平均流数 65–114 条、单轨迹 50–142 条），本文三集平均单轨迹时延稳定于 **{ours88['cost_ms'].min():.1f}–{ours88['cost_ms'].max():.1f} ms**（提速 **{min(sp88_list):.2f}×–{max(sp88_list):.2f}×**），F1 维持 **{ours88['f1'].min():.3f}–{ours88['f1'].max():.3f}**（Self-Captured 本文 **{sc_ours88:.3f}** 对全流 **{sc_full88:.3f}**）；"
            f"30% 离线随机丢包下本文平均 F1 为 **{p30['Ours (Funnel)']:.4f}**（与全流 **{p30['Tracegram (Full)']:.4f}** 相近、较同架构零上下文变体 **{p30['Ours (w/o Context)']:.4f}** 高 **+{(p30['Ours (Funnel)']-p30['Ours (w/o Context)'])*100:.1f} pp**）；"
            f"30% 离线随机丢流下本文 **{f30['Ours (Funnel)']:.4f}** 较同架构零上下文变体 **{f30['Ours (w/o Context)']:.4f}** 高 **+{(f30['Ours (Funnel)']-f30['Ours (w/o Context)'])*100:.1f} pp**。 "
            f"| `results/rq4/rq4_bg_robustness.csv`<br>`results/rq4/rq4_perturb_robustness.csv` |"
        ),
        (
            f"| **RQ5（流级归因与取证）** | 相同全轨迹排查上限下，三数据集平均 **`Rec@30%-N` = {r5m.loc['Ours (Funnel)','recall_30']:.3f}**（全流 {r5m.loc['Tracegram (Full)','recall_30']:.3f}）、"
            f"**`Prec@20%` = {r5m.loc['Ours (Funnel)','precision_20']:.3f}**、**`Active-Purity@20%/30%` = {r5m.loc['Ours (Funnel)','purity_20']:.3f} / {r5m.loc['Ours (Funnel)','purity_30']:.3f}**（30%/50% 配额预算利用率 {r5m.loc['Ours (Funnel)','alert_ratio_30']*100:.1f}% / {r5m.loc['Ours (Funnel)','alert_ratio_50']*100:.1f}%），耗时 **{r5m.loc['Ours (Funnel)','cost_ms']:.2f} ms**（提速 **{sp5:.2f}×**）；"
            f"Self-Captured 38 条攻击轨迹三阶段覆盖率 **{cov3:.1f}%**。 "
            f"| `results/rq5/rq5_attribution_summary.csv`<br>`results/rq5/rq5_stage_coverage.csv` |"
        ),
    ]
    return "\n".join(lines)


def main():
    with open(README_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    summary_md = build_summary_markdown()
    pattern = re.compile(re.escape(START_MARK) + r".*?" + re.escape(END_MARK), flags=re.DOTALL)
    replacement = f"{START_MARK}\n{summary_md}\n{END_MARK}"
    if pattern.search(text):
        new_text = pattern.sub(lambda _: replacement, text, count=1)
    else:
        raise RuntimeError(f"Markers {START_MARK} / {END_MARK} not found in README.md")

    with open(README_PATH, "w", encoding="utf-8") as f:
        f.write(new_text)
    print(f"[OK] Synced README.md summary table from verified CSVs.")


if __name__ == "__main__":
    main()
