# RQ3 Component & Optimizer Ablation Summary

## Part A: Detection Architecture Ablation (n=6, K=8, L=256; 3-Seed Avg)

| Dataset | Variant | F1 (mean±std) | Recall | FPR (%) | KeyRet | Attr@30% | Cost (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| isd | Ours (Full) | **0.9817±0.0129** | 0.9730 | 0.90% | 0.884 | 0.884 | 6.26 |
| isd | w/o Smart Filter | **0.7334±0.0485** | 0.9099 | 59.46% | 0.173 | 0.173 | 6.12 |
| isd | w/o Stage-1 Context | **0.9674±0.0068** | 0.9369 | 0.00% | 0.884 | 0.884 | 6.06 |
| isd | w/o Temporal Order | **0.9954±0.0065** | 0.9910 | 0.00% | 0.884 | 0.884 | 6.08 |
| isd | w/o Attention Agg | **0.9862±0.0113** | 0.9730 | 0.00% | 0.884 | 0.884 | 5.95 |
| ctu13 | Ours (Full) | **0.9768±0.0135** | 0.9550 | 0.00% | 0.761 | 0.761 | 6.15 |
| ctu13 | w/o Smart Filter | **0.6667±0.0000** | 1.0000 | 100.00% | 0.150 | 0.150 | 6.10 |
| ctu13 | w/o Stage-1 Context | **0.8000±0.0113** | 0.8288 | 24.32% | 0.761 | 0.759 | 6.08 |
| ctu13 | w/o Temporal Order | **0.8726±0.0241** | 0.8018 | 3.60% | 0.761 | 0.761 | 6.13 |
| ctu13 | w/o Attention Agg | **0.9816±0.0066** | 0.9640 | 0.00% | 0.761 | 0.761 | 5.94 |
| self_captured | Ours (Full) | **0.9557±0.0351** | 0.9474 | 3.33% | 0.555 | 0.555 | 6.15 |
| self_captured | w/o Smart Filter | **0.6552±0.0000** | 1.0000 | 100.00% | 0.046 | 0.046 | 6.18 |
| self_captured | w/o Stage-1 Context | **0.7525±0.0000** | 1.0000 | 62.50% | 0.555 | 0.555 | 6.15 |
| self_captured | w/o Temporal Order | **0.7525±0.0000** | 1.0000 | 62.50% | 0.555 | 0.555 | 6.17 |
| self_captured | w/o Attention Agg | **0.9643±0.0170** | 0.9561 | 2.50% | 0.555 | 0.555 | 6.02 |

## Part B: 4D Optimizer & Cost-Feedback Ablation (25 Evals × 3 Seeds, Tight Unit-Square True E2E HVI)

| Dataset | Optimizer Variant | HVI@5 | HVI@10 | HVI@15 | Final HVI (mean±std) | Knee Val F1 | Knee E2E Cost (ms) | Avg Eval Cost (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| isd | Ours-BO (pi-BO + E2E) | 0.9200 | 0.9573 | 0.9932 | **0.9957±0.0008** | 0.9956 | 5.84 | 6.04 |
| isd | w/o Priors (Vanilla MOBO) | 0.8433 | 0.9759 | 0.9864 | **0.9877±0.0005** | 0.9957 | 6.07 | 8.08 |
| isd | w/o E2E Cost (Stage-1 Only) | 0.9767 | 0.9820 | 0.9929 | **0.9941±0.0040** | 0.9956 | 5.93 | 7.20 |
| isd | w/o BO (Random Search) | 0.9316 | 0.9849 | 0.9890 | **0.9914±0.0037** | 0.9956 | 6.13 | 9.67 |
| ctu13 | Ours-BO (pi-BO + E2E) | 0.9169 | 0.9715 | 0.9885 | **0.9913±0.0071** | 0.9911 | 6.08 | 6.28 |
| ctu13 | w/o Priors (Vanilla MOBO) | 0.9092 | 0.9816 | 0.9834 | **0.9949±0.0006** | 0.9957 | 5.94 | 7.64 |
| ctu13 | w/o E2E Cost (Stage-1 Only) | 0.9441 | 0.9600 | 0.9919 | **0.9927±0.0011** | 0.9868 | 5.93 | 7.45 |
| ctu13 | w/o BO (Random Search) | 0.9495 | 0.9797 | 0.9920 | **0.9935±0.0029** | 0.9912 | 5.93 | 9.45 |
| self_captured | Ours-BO (pi-BO + E2E) | 0.8823 | 0.9154 | 0.9181 | **0.9555±0.0428** | 0.9956 | 6.49 | 6.80 |
| self_captured | w/o Priors (Vanilla MOBO) | 0.9089 | 0.9310 | 0.9727 | **0.9866±0.0060** | 0.9954 | 6.36 | 6.87 |
| self_captured | w/o E2E Cost (Stage-1 Only) | 0.8906 | 0.8999 | 0.9456 | **0.9736±0.0082** | 0.9865 | 6.53 | 8.19 |
| self_captured | w/o BO (Random Search) | 0.8977 | 0.9195 | 0.9505 | **0.9661±0.0028** | 1.0000 | 8.79 | 7.90 |
