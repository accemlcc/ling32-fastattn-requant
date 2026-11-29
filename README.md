# ling32-fastattn-requant

Surgical dense-tensor requantizer for **`bartowski/Ling-3.2-air-GGUF` (`Q4_K_M`)** targeting [`accemlcc/ling32-gufo-extension`](https://github.com/accemlcc/ling32-gufo-extension) on AMD Strix Halo (`gfx1151`).

Modeled after [`accemlcc/hy4-fastattn-requant`](https://github.com/accemlcc/hy4-fastattn-requant).

---

## Why?

In `bartowski/Ling-3.2-air-GGUF` (`Q4_K_M`, 3 shards, 74.9 GiB weights):
- The 350 trunk dense `Q8_0` projections (`attn_{q,k,v,output}`, `ssm_{f,g}_a`, `ffn_{gate,up,down}_shexp`, `ffn_{gate,up,down}`) occupy only **2.75 GiB (~3.7%)** of the GGUF,
- yet together with `output.weight` (`Q8_0`) and the F32 routers they account for **~75% of active per-token weight traffic** during decode (`3.40` of `4.53 GiB/tok`).

`ling32-requant` downcasts only those **350 trunk dense `Q8_0` projections** (181 tensors in shard 1 + 169 tensors in shard 2) into `Q6_K`, `Q5_K`, or `Q4_K` using `llama.cpp`'s official `libggml-base.so` quantization routines.

Everything else remains **100% untouched**:
- all ~70 GiB of routed MoE experts,
- `output.weight` (`Q8_0`), `token_embd.weight` (`Q8_0`),
- `attn_k_b`, `attn_v_b`, `attn_kv_a_mqa` (`Q8_0` — required by MLA / Flash-MLA),
- `ffn_gate_inp` (`F32` — preserves exact Top-8-of-512 MoE routing),
- norms, metadata, embedded MTP `blk.42`, and **shard 3** (symlinked verbatim).

---

## Presets

| Preset | 350 Trunk Dense Projections | Size Delta (Shards 1+2) | Active Traffic/tok | Recommendation |
| --- | --- | ---: | ---: | --- |
| **`q6q6`** *(default)* | All 350 → **`Q6_K`** | `−0.65 GB` | `4.05 GiB` *(−13.4%)* | **Recommended with `--speculative mtp`** — lowest KLD (`0.0291`), `94.78%` Top-1, practically identical PPL (`5.7550` vs `5.7496`) |
| **`q5q6`** | KDA `attn_{q,k,v,output}` + `shexp` → **`Q5_K`**; MLA + `ssm_{f,g}_a` + dense FFN → **`Q6_K`** | `−0.88 GB` | `3.84 GiB` *(−17.8%)* | **Balanced all-rounder** — strong plain (`39.9 tok/s`) & MTP speed with low KLD (`0.0395`, `93.86%` Top-1) |
| **`q4q6`** | All KDA (`attn_{q,k,v,output}` + `ssm_{f,g}_a`) + `shexp` → **`Q4_K`**; MLA + dense FFN → **`Q6_K`** | `−1.29 GB` | `3.45 GiB` *(−26.2%)* | **Max plain decode speed** (`44.3` / `43.1 tok/s` plain, +21%), still low KLD (`0.0683`, `91.75%` Top-1) |

---

## Measured Results (Quality & Speed)

### 1. Quality — 6-Language Post-Cutoff Wikipedia KLD & PPL (vs. Original `Q4_K_M`)

Evaluated across **6 languages** (`en`, `fr`, `de`, `es`, `it`, `fi`; `c=512`, 10 chunks/lang = **15,300 scored tokens**) using `ling32-gufo-extension` (`de54885`, with the interleaved M-RoPE `ggml-org/llama.cpp#33079` fix) on `gfx1151`:

| Variant | EN KLD | FR KLD | DE KLD | ES KLD | IT KLD | FI KLD | **Mean PPL** | **Mean KLD** | **Mean Top-1** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orig `Q4_K_M` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | **`5.7496`** | `0.00000` | `100.00%` |
| **`q6q6` (default)** | `0.04021` | `0.04146` | `0.04019` | `0.01487` | `0.02418` | `0.01363` | **`5.7550`** | **`0.02909`** | **`94.78%`** |
| **`q5q6`** | `0.05675` | `0.05460` | `0.04981` | `0.02110` | `0.03605` | `0.01891` | **`5.6789`** | **`0.03954`** | **`93.86%`** |
| **`q4q6`** | `0.09543` | `0.08969` | `0.09001` | `0.04139` | `0.05755` | `0.03555` | **`5.6804`** | **`0.06827`** | **`91.75%`** |

### 2. Speed — Gufo `ling32-gufo-extension` on AMD Strix Halo (`gfx1151`, ROCm 10.1)

Measured with `gufo bench` (`-p 512,2048,4096 -n 128 -r 1`, Vision enabled, **plain autoregressive decode without MTP**) and `ling32_eval_probe --mtp 2` (with native `blk.42` MTP):

| Variant | Plain `tg128` (`p2048` / `p4096`, no MTP) | `pp2048` / `pp4096` | **MTP `K=2`** (`cap` / `math` / `long`) | MTP Acc (`cap` / `long`) |
| --- | --- | --- | --- | --- |
| Orig `Q4_K_M` | `35.5` / `34.8 tok/s` | `1,940` / `1,883 tok/s` | `56.9` / `50.3` / `47.9 tok/s` | `87.0%` / `66.7%` |
| **`q6q6` (default)** | **`39.5`** / `38.3 tok/s` *(+11%)* | `1,860` / `1,787 tok/s` | **`61.6`** / `53.3` / **`50.0 tok/s`** | **`87.0%` / `64.3%`** |
| **`q5q6`** | **`39.9`** / `38.9 tok/s` *(+12%)* | `1,850` / `1,782 tok/s` | **`62.7`** / `55.1` / **`49.3 tok/s`** | `79.2%` / `58.6%` |
| **`q4q6`** | **`43.1`** / **`42.0 tok/s`** *(+21%)* | `1,879` / `1,843 tok/s` | `61.7` / **`57.3`** / `45.1 tok/s` | `72.0%` / `45.5%` |

**Note on MTP vs. Plain Decode:**
`gufo bench` measures plain autoregressive decode (`mtp=off`). When serving with `--speculative mtp` (embedded `blk.42`), `q6q6` preserves nearly identical MTP draft acceptance (`87%` / `64%`) and delivers **`50.0–61.6 tok/s`** on short/medium prompts. Without MTP, `q4q6` delivers up to **+21–22%** plain decode speedup (`43.1–44.3 tok/s`). Make sure to run `ling32-gufo-extension >= de54885` (with the `ggml-org/llama.cpp#33079` interleaved M-RoPE fix).

---

## Prerequisites

- Linux `x86_64` with `g++` (C++17 + OpenMP)
- A compiled `libggml-base.so` from any recent `llama.cpp` build
- `bartowski/Ling-3.2-air-GGUF` (`Q4_K_M`, 3 shards) + ~78 GB temporary free disk space for rewritten shards 1 & 2

---

## Build & Usage

### 1. Build (and run self-test)

```bash
git clone https://github.com/accemlcc/ling32-fastattn-requant.git
cd ling32-fastattn-requant

# Auto-detects libggml-base.so or pass directory explicitly:
./build.sh /path/to/llama.cpp/build/bin
```

### 2. Requantize shards 1 & 2 and symlink shard 3 (~2–3 minutes on NVMe)

**Recommended default (`q6q6` — best quality + full MTP acceptance):**
```bash
cd /path/to/Ling-3.2-air-GGUF

/path/to/ling32-fastattn-requant/ling32-requant --preset q6q6 \
  Ling-3.2-air-Q4_K_M-00001-of-00003.gguf \
  Ling-3.2-air-Q4_K_M-fastattn-q6q6-00001-of-00003.gguf

/path/to/ling32-fastattn-requant/ling32-requant --preset q6q6 \
  Ling-3.2-air-Q4_K_M-00002-of-00003.gguf \
  Ling-3.2-air-Q4_K_M-fastattn-q6q6-00002-of-00003.gguf

ln -sfn Ling-3.2-air-Q4_K_M-00003-of-00003.gguf \
        Ling-3.2-air-Q4_K_M-fastattn-q6q6-00003-of-00003.gguf
```

For **`q5q6`** or **`q4q6`**, replace `q6q6` with `q5q6` or `q4q6` (optional `--imatrix FILE.gguf` is also supported).

### 3. Serve with `ling32-gufo-extension`

```bash
gufo serve llm \
  -m Ling-3.2-air-Q4_K_M-fastattn-q6q6-00001-of-00003.gguf \
  --context 32768 --sessions 2 --speculative mtp
```

The vision sidecar (`mmproj-Ling-3.2-air-f16.gguf`) in the same directory is still auto-discovered automatically.

---

## License

MIT — see [LICENSE](LICENSE).
