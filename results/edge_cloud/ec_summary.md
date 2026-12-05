# Edge-Cloud Collaborative Selective Traffic Mirroring Summary (ChronoSieve)
## Part 1: Mirroring Bandwidth & 5-Stage Edge-Cloud Latency (@10 Mbps)
- Mean ChronoSieve Mirroring Volume: **1.43 KB/trace** (vs. Full-Trace Truncated **12.81 KB/trace**, reduction **89.0%**; vs. Retained <=30-pkt Raw Length Sum **143.7 KB/trace**, reduction **98.94%**).
- Piggybacked Edge Context Overhead: **424 B/trace** (**28.7%** of ChronoSieve mirrored bytes, only **3.2%** of Full-Trace mirrored traffic).
- Mean 5-Stage Edge-Cloud E2E Latency (@10 Mbps): **7.32 ms** (vs. Full-Trace **32.93 ms**, speedup **4.50x**).

## Part 3: 88% Attack-Trace Background Ratio Mirroring Scaling
- At 88% background: ChronoSieve mirrors **2.97 KB/trace** vs. Full-Trace **34.99 KB/trace** (**90.8%** reduction); 5-stage E2E latency **9.19 ms** vs. **91.71 ms** (**7.57x–13.93x** speedup).

## Part 4: 3-Objective Edge-Cloud 4D pi-BO Ablation (Mean across 3 Datasets)
| Variant | 3D-HVI | Mean Eval EC Latency (ms) | Mean Eval Mirroring BW (KB) | Test Knee F1 | Test Knee BW (KB) | Test Knee EC (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ChronoSieve-3Obj (pi-BO) | 0.9894 | 7.01 | 1.13 | 0.9634 | 0.77 | 6.84 |
| w/o Bandwidth (Compute-Only) | 0.9874 | 7.07 | 1.21 | 0.9679 | 1.00 | 6.93 |
| w/o Priors (3Obj MOBO) | 0.9721 | 8.88 | 2.36 | 0.9565 | 1.24 | 7.21 |
| w/o BO (Random Search) | 0.9532 | 10.76 | 3.43 | 0.9557 | 1.30 | 7.26 |
