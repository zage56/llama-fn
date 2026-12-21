# Benchmarks (`llama-fn` v1.0.0)

**Hardware:** Single AMD Radeon AI PRO R9700 (32 GiB) · Dual Xeon Silver 4114 (AVX2) · 96 GiB RAM · NVMe  
**Model:** DeepSeek-V4.1-Flash-1214 (`AD-MXFP4`, native precision) + DSpark-1214 · `131,072` (`128K`) context  
**Raw Evidence & Checksums:** [`docs/credibility/PROVENANCE.md`](credibility/PROVENANCE.md) · [`SHA256SUMS.txt`](credibility/SHA256SUMS.txt)

---

## 1. Accuracy vs. Published & Lossless Reference

![Accuracy Comparison](charts/benchmark_accuracy_comparison.png)

| Benchmark | Cap | Published (BF16) | `llama-fn` Fast (Overall) | `llama-fn` Fast (Non-Trunc) | Loops | Mean Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HumanEval (164)** | `4K` | `~97.5%*` | **`95.73%`** (`157/164`) | **`97.52%`** (`157/161`) | `0` | **`29.10 t/s`** |
| **AIME 2024 (30)** | `32K` | `~96.7%*` | **`96.67%`** (`29/30`) | **`96.67%`** (`29/30`) | `0` | **`27.82 t/s`** |
| **GPQA Diamond (198)** | `32K` | **`90.9%`** | **`88.89%`** (`176/198`) | **`89.34%`** (`176/197`) | `0` | **`24.36 t/s`** |

> *Published GPQA Diamond `90.9%` is DeepSeek's official BF16/FP8 headline; HumanEval (`~97.5%*`) and AIME 2024 (`~96.7%*`) represent assumed V4.1-class reasoning parity.*

---

## 2. Decode Throughput & Verify Step Latency

![Throughput and Step Latency](charts/throughput_and_latency.png)

---

## 3. 128K Context Needle-in-a-Haystack & Memory Stability

![128K NIAH and Memory Scaling](charts/niah_128k_memory_scaling.png)

| Context | Prompt Tokens | Depth | Recall | Prefill | Decode | Min Free VRAM | Server Swap |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4K`** | `4,056` | `50%` | **PASS** | `70.9 t/s` | `19.4 t/s` | `1,989 MiB` | **`0 MiB`** |
| **`32K`** | `31,333` | `50%` | **PASS** | `71.2 t/s` | `26.4 t/s` | `1,942 MiB` | **`0 MiB`** |
| **`64K`** | `62,459` | `50%` | **PASS** | `70.0 t/s` | `22.8 t/s` | `1,925 MiB` | **`0 MiB`** |
| **`122K`** | `118,805` | `20%` | **PASS** | `59.8 t/s` | `25.9 t/s` | `1,954 MiB` | **`0 MiB`** |

---

## 4. Lossless vs. Fast Parity Audit

<!-- LOSSLESS_AUDIT_BLOCK -->
| Metric (`--preset lossless` vs. `--preset fast`) | Measured Result |
| :--- | :---: |
| **Teacher-Forced Top-1 Agreement (18 checkpoints)** | `11/18` (`61.11%`) |
| **Teacher-Forced Mean KLD** | `0.5337` |
| **Greedy Final-Answer Parity (non-truncated prompts)** | **`5/5` (`100.0%`)** *(1/6 hit 256-tok `<think>` cap on both presets)* |
| **Mean Decode Speed (Lossless cold-RAM vs. Fast warm-RAM)** | `2.80 t/s` → **`21.64 t/s`** |
<!-- /LOSSLESS_AUDIT_BLOCK -->
