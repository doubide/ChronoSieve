# RQ1 Multi-Dataset Benchmark Results

| Dataset | Method | F1 | Precision | Recall | FPR | Latency (ms/trace) | Speedup vs Full | KeyRet | Config |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| isd | 1. Single-Flow RF (All) | **0.9474** | 0.9231 | 0.9730 | 0.0811 | 0.85 | 25.74x | — | |F|=18, n=20 |
| isd | 2. CATO-SingleFlow | **1.0000** | 1.0000 | 1.0000 | 0.0000 | 0.18 | 120.21x | — | |F|=9, n=2 |
| isd | 3. K-Means + RF | **0.9487** | 0.9024 | 1.0000 | 0.1081 | 4.46 | 4.88x | 1.000 | 2L-KMeans(24,12)+RF |
| isd | 4. Bag-of-Flows (Mean-Pool) | **0.9014** | 0.9412 | 0.8649 | 0.0541 | 21.46 | 1.01x | 1.000 | K=All, L=512 |
| isd | 5. Tracegram (Full) | **0.6667** | 0.5000 | 1.0000 | 1.0000 | 21.76 | 1.00x | 1.000 | K=All, L=512 |
| isd | 6. Fixed-Trunc Tracegram | **0.6667** | 0.5000 | 1.0000 | 1.0000 | 4.92 | 4.43x | 0.173 | K=8, L=256 |
| isd | 7a. Ours (Shared M1) | **1.0000** | 1.0000 | 1.0000 | 0.0000 | 5.97 | 3.65x | 0.697 | n=2, K=6, L=256, |F|=10 |
| isd | 7. Cost-Aware Tracegram (Ours) | **1.0000** | 1.0000 | 1.0000 | 0.0000 | 6.10 | 3.57x | 0.700 | n=4, K=6, L=128, |F|=7 |
| ctu13 | 1. Single-Flow RF (All) | **0.7869** | 1.0000 | 0.6486 | 0.0000 | 0.85 | 25.41x | — | |F|=18, n=20 |
| ctu13 | 2. CATO-SingleFlow | **0.6545** | 1.0000 | 0.4865 | 0.0000 | 0.17 | 125.11x | — | |F|=5, n=2 |
| ctu13 | 3. K-Means + RF | **0.8788** | 1.0000 | 0.7838 | 0.0000 | 4.48 | 4.80x | 1.000 | 2L-KMeans(24,12)+RF |
| ctu13 | 4. Bag-of-Flows (Mean-Pool) | **0.7419** | 0.9200 | 0.6216 | 0.0541 | 20.27 | 1.06x | 1.000 | K=All, L=512 |
| ctu13 | 5. Tracegram (Full) | **0.6667** | 0.5000 | 1.0000 | 1.0000 | 21.51 | 1.00x | 1.000 | K=All, L=512 |
| ctu13 | 6. Fixed-Trunc Tracegram | **0.6667** | 0.5000 | 1.0000 | 1.0000 | 5.03 | 4.27x | 0.150 | K=8, L=256 |
| ctu13 | 7a. Ours (Shared M1) | **0.9429** | 1.0000 | 0.8919 | 0.0000 | 6.03 | 3.57x | 0.729 | n=2, K=6, L=128, |F|=9 |
| ctu13 | 7. Cost-Aware Tracegram (Ours) | **0.9577** | 1.0000 | 0.9189 | 0.0000 | 5.98 | 3.60x | 0.657 | n=4, K=6, L=128, |F|=9 |
| self_captured | 1. Single-Flow RF (All) | **0.8608** | 0.8293 | 0.8947 | 0.1750 | 0.91 | 26.45x | — | |F|=18, n=20 |
| self_captured | 2. CATO-SingleFlow | **0.8608** | 0.8293 | 0.8947 | 0.1750 | 0.22 | 108.09x | — | |F|=9, n=4 |
| self_captured | 3. K-Means + RF | **1.0000** | 1.0000 | 1.0000 | 0.0000 | 4.52 | 5.32x | 1.000 | 2L-KMeans(24,12)+RF |
| self_captured | 4. Bag-of-Flows (Mean-Pool) | **0.6552** | 0.4872 | 1.0000 | 1.0000 | 23.31 | 1.03x | 1.000 | K=All, L=512 |
| self_captured | 5. Tracegram (Full) | **1.0000** | 1.0000 | 1.0000 | 0.0000 | 24.03 | 1.00x | 1.000 | K=All, L=512 |
| self_captured | 6. Fixed-Trunc Tracegram | **0.6552** | 0.4872 | 1.0000 | 1.0000 | 5.00 | 4.81x | 0.046 | K=8, L=256 |
| self_captured | 7a. Ours (Shared M1) | **0.9500** | 0.9048 | 1.0000 | 0.1000 | 6.28 | 3.83x | 0.709 | n=6, K=10, L=256, |F|=12 |
| self_captured | 7. Cost-Aware Tracegram (Ours) | **0.9500** | 0.9048 | 1.0000 | 0.1000 | 6.35 | 3.78x | 0.685 | n=4, K=10, L=128, |F|=9 |
