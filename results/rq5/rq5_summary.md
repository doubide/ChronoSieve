# RQ5 Flow-Level Attribution & Interpretability Summary

## Unified Trace-Budget Attribution Recall & Alert Purity (Top-α% of Full Trace)

| Dataset | Method | F1 | Cost (ms) | KeyRet | Rec@10% | Rec@20% | Rec@30% | Rec@50% | Purity@10% | Purity@20% | Purity@30% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| isd | Tracegram (Full) | **1.0000** | 21.60 | 1.000 | 0.313 | 0.579 | **0.778** | 0.871 | 0.770 | **0.764** | 0.692 |
| isd | Fixed-Trunc (K=10) | **0.8222** | 5.21 | 0.305 | 0.200 | 0.266 | **0.305** | 0.305 | 0.489 | **0.353** | 0.277 |
| isd | Ours (Funnel) | **1.0000** | 6.52 | 0.972 | 0.295 | 0.605 | **0.912** | 0.972 | 0.727 | **0.798** | 0.837 |
| ctu13 | Tracegram (Full) | **0.9589** | 22.77 | 1.000 | 0.358 | 0.649 | **0.783** | 0.853 | 0.820 | **0.804** | 0.650 |
| ctu13 | Fixed-Trunc (K=10) | **0.5789** | 5.36 | 0.255 | 0.094 | 0.126 | **0.209** | 0.255 | 0.218 | **0.161** | 0.183 |
| ctu13 | Ours (Funnel) | **0.9577** | 6.81 | 0.834 | 0.339 | 0.629 | **0.805** | 0.834 | 0.786 | **0.787** | 0.698 |
| self_captured | Tracegram (Full) | **1.0000** | 24.22 | 1.000 | 0.000 | 0.000 | **0.000** | 0.015 | 0.000 | **0.000** | 0.000 |
| self_captured | Fixed-Trunc (K=10) | **0.6415** | 5.21 | 0.085 | 0.054 | 0.078 | **0.085** | 0.085 | 0.148 | **0.117** | 0.116 |
| self_captured | Ours (Funnel) | **1.0000** | 6.59 | 0.696 | 0.347 | 0.639 | **0.696** | 0.696 | 0.936 | **0.938** | 0.926 |

## 3-Dataset Average Summary

| Method | Avg F1 | Avg Cost (ms) | Avg KeyRet | Avg Rec@10% | Avg Rec@20% | Avg Rec@30% | Avg Purity@20% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tracegram (Full) | **0.9863** | 22.86 | 1.000 | 0.224 | 0.409 | **0.520** | **0.523** |
| Fixed-Trunc (K=10) | **0.6809** | 5.26 | 0.215 | 0.116 | 0.156 | **0.200** | **0.210** |
| Ours (Funnel) | **0.9859** | 6.64 | 0.834 | 0.327 | 0.624 | **0.804** | **0.841** |

## Self-Captured 3-Stage Chain (`Recon -> C2 -> Exfil`) Coverage Analysis

- Evaluated full 3-stage test attack traces: **38**
- Stage-1 Avg Covered Attack Stages (out of 3): **Ours = 3.00** vs. Fixed-Trunc = **0.42**
- Stage-1 All-3-Stages Retention Rate: **Ours = 100.0%**
- Top-30% Alerts Multi-Stage Coverage (≥2 stages): **Ours = 100.0%** vs. Tracegram (Full) = **0.0%** vs. Fixed-Trunc = **0.0%**
