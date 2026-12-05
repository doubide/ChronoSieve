# ChronoSieve

**Cost-Aware Edge-Cloud Collaborative Traffic Mirroring for Cross-Flow Attack Detection**  
面向边云协同加密流量监测的快慢路径选择性镜像与跨流攻击检测框架

**ChronoSieve** 将高吞吐跨流加密流量检测解耦为**边缘快路径保序流筛**、**云端慢路径深度跨流归因**与**三目标 4D $\pi$BO 控制面**：边缘仅解析每流前 $n$ 包提取无地址端口行为特征，按到达时序选择性截断镜像 Top-$K$ 可疑流（长度 $L$）并随路捎带轻量边侧元数据（52–64 B/流）以消除选择偏置；云端通过线性注意力流编码器（$E_{\text{flow}}$）与时序多示例聚合器（$A_{\text{agg}}$）完成跨流判定与流级归因。

---

## 核心特性

- **快慢路径保序流筛**：将云端深度算力与边云估算回传量同背景流总规模 $N$ 解耦，保留跨流攻击链的原始到达时序。
- **随路捎带轻量元数据（Piggybacking）**：复用边缘既有标准化统计特征与 6 维流间时间/全局风险统计，无需额外解析报文即可缓解 Top-$K$ 选择偏置并提升丢包容错。
- **三目标 4D $\pi$BO 控制面**：在 $(F_{\text{fast}}, n, K, L)$ 四维空间联合最小化验证集负 F1、五阶段估算时延与单轨迹镜像字节量。

---

## 仓库结构

```text
ChronoSieve/
├── src/cost_aware_tracegram/   # 核心模块：特征过滤、脱敏词元化、E_flow/A_agg、边云开销模型、4D pi-BO
├── scripts/                    # 数据构建与 RQ1–RQ6 完整评测脚本
├── testbed/                    # 基于 WSL2 Linux Network Namespaces 的隔离多主机真实抓包实验台
├── checkpoints/                # 三数据集已校验模型权重（由 GitHub Releases 下载解压）
├── data/                       # 原始 PCAP 与预切分缓存（由 GitHub Releases 下载解压）
└── results/                    # RQ1–RQ6 评测 CSV、汇总报告与 300-DPI 实验配图
```

---

## 快速开始

### 1. 环境配置（Python 3.11 + CUDA 12.8）

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip.exe install numpy==1.26.4 pandas==3.0.6 scipy==1.15.3 scikit-learn==1.9.1 scapy==2.8.0 matplotlib==3.11.2 paretoset==1.2.5 linear-attention-transformer==0.19.1
```

### 2. 获取数据集与预训练权重

从 [GitHub Releases](https://github.com/doubide/ChronoSieve/releases) 下载 `ChronoSieve_*.zip` 附件至仓库根目录并一键解压：

```powershell
Get-ChildItem ChronoSieve_*.zip | Expand-Archive -DestinationPath . -Force
```

### 3. 单条轨迹快速推理验证

```python
import json, pickle, sys, torch
sys.path.insert(0, "src")
from cost_aware_tracegram.datasets import load_dataset_splits
from cost_aware_tracegram.stage2_tracegram import (
    TracegramM2M3Net, build_m1_flow_encoder, encode_flows_m1, infer_m2m3_single
)

ds, device = "self_captured", torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = json.load(open(f"checkpoints/{ds}/best_config.json", encoding="utf-8"))
stage1 = pickle.load(open(f"checkpoints/{ds}/stage1_filter.pkl", "rb"))

m1_ck = torch.load(f"checkpoints/{ds}/m1_encoder.pt", map_location=device, weights_only=True)
m1 = build_m1_flow_encoder(**m1_ck["arch"]).to(device)
m1.load_state_dict(m1_ck["state_dict"])

m23_ck = torch.load(f"checkpoints/{ds}/m23_ours.pt", map_location=device, weights_only=True)
m23 = TracegramM2M3Net(**m23_ck["arch"]).to(device)
m23.load_state_dict(m23_ck["state_dict"])

_, _, test_traces = load_dataset_splits(ds, bg_ratio=0.72, hard_crossflow=True, seed=42, use_cache=True)
tr = test_traces[0]
kept, _, ctx, t_ext, t_sc, _ = stage1.filter_trace(tr, k_keep=cfg["config"]["k_keep"], preserve_order=True)
embs, t_m1 = encode_flows_m1(m1, kept, device, l_deep=cfg["config"]["l_deep"])
pred, attn, t_m23 = infer_m2m3_single(m23, embs, device, flow_ctx=torch.tensor(ctx, dtype=torch.float32, device=device))
print(f"Trace={tr.trace_id} | GT={tr.label} | Pred={pred} | E2E={t_ext+t_sc+t_m1+t_m23:.2f} ms")
```

---

## 复现实验（RQ1–RQ6）

| 实验 | 运行命令 | 输出目录 |
| :--- | :--- | :--- |
| **RQ1** 总体检测精度与推理效率 | `.venv\Scripts\python.exe scripts\run_rq1_multidataset.py` | `results/rq1/` |
| **RQ2** $(n, K, L)$ 敏感性与耗时拆解 | `.venv\Scripts\python.exe scripts\run_rq2_sensitivity.py` | `results/rq2/` |
| **RQ3** 单因子架构与优化器消融 | `.venv\Scripts\python.exe scripts\run_rq3_ablation.py` | `results/rq3/` |
| **RQ4** 高背景流占比与离线丢包/丢流鲁棒性 | `.venv\Scripts\python.exe scripts\run_rq4_robustness.py` | `results/rq4/` |
| **RQ5** 统一排查上限流级归因与案例热力图 | `.venv\Scripts\python.exe scripts\run_rq5_attribution.py` | `results/rq5/` |
| **RQ6** 边云镜像压缩、多速率与三目标 4D $\pi$BO | `.venv\Scripts\python.exe scripts\run_edge_cloud_telemetry.py` | `results/edge_cloud/` |

---

## 核心实验结果（ISD / CTU-13 / Self-Captured 三集均值）

<!-- AUTO-SUMMARY-START -->
| 评测维度 | 核心指标结论 | 结果文件 |
| :--- | :--- | :--- |
| **RQ1 总体性能** | 平均 **F1 = 0.9692**、**FPR = 3.33%**、离线推理耗时 **6.15 ms**（较全流提速 **3.65×**）；共享编码器变体 **F1 = 0.9643**。 | `results/rq1/rq1_summary.csv` |
| **RQ2 瓶颈拆解** | 全流模式下云端流编码 $E_{\text{flow}}$ 占总耗时 **80.0%–81.7%**；$K \le 16$ 时总时延稳定在 **5.7–7.3 ms**。 | `results/rq2/rq2_sweep_k.csv` |
| **RQ3 消融验证** | 去智能流筛 F1 降至 **0.6851**，去边侧元数据降至 **0.8400**（FPR 升至 28.94%），去到达顺序降至 **0.8735**；4D $\pi$BO 搜索期单次评估均耗时 **6.37 ms**。 | `results/rq3/rq3_arch_ablation.csv` |
| **RQ4 鲁棒性** | 88% 攻击轨迹背景占比下 F1 维持 **0.909–1.000**、提速 **7.26×–12.95×**；30% 离线丢包/丢流下较零元数据变体分别高 **+8.1 pp / +11.4 pp**。 | `results/rq4/rq4_bg_robustness.csv` |
| **RQ5 流级归因** | 相同排查上限下 **`Rec@30%-N` = 0.804**（全流 0.520）、**`Active-Purity@30%` = 0.820**，自采三阶段攻击链覆盖率 **100.0%**。 | `results/rq5/rq5_attribution_summary.csv` |
| **RQ6 边云协同** | 1 B/词元假设下平均镜像量 **1.43 KB/轨迹**（较全流截断降 **89.0%**、较保留前 30 包包长总和降 **98.94%**）；假定 10 Mbps 五阶段总时延提速 **4.50×**；三目标 4D $\pi$BO 获最高 **0.9894** 3D-HVI，测试膝点压至 **0.77 KB/轨迹**。 | `results/edge_cloud/ec_rq1_bandwidth_latency.csv` |
<!-- AUTO-SUMMARY-END -->
