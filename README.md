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
| **`q6q6`** *(default)* | All 350 → **`Q6_K`** | `−0.65 GB` | `4.05 GiB` *(−13.4%)* | **Recommended with `--speculative mtp`** — lowest KLD (`0.0250`), full MTP acceptance (`87%`/`64%`) |
| **`q5q6`** | KDA `attn_{q,k,v,output}` + `shexp` → **`Q5_K`**; MLA + `ssm_{f,g}_a` + dense FFN → **`Q6_K`** | `−0.88 GB` | `3.84 GiB` *(−17.8%)* | **Balanced all-rounder** — strong plain (`41.7 tok/s`) & MTP (`62.7 tok/s`) with tiny KLD (`0.0349`) |
| **`q4q6`** | All KDA (`attn_{q,k,v,output}` + `ssm_{f,g}_a`) + `shexp` → **`Q4_K`**; MLA + dense FFN → **`Q6_K`** | `−1.29 GB` | `3.45 GiB` *(−26.2%)* | **Max plain decode & prefill speed** (`44.7 tok/s` plain, `1,945 tok/s` `pp2048`), still very low KLD (`0.0657`) |

---

## Measured Results (Quality & Speed)

### 1. Quality — 6-Language Post-Cutoff Wikipedia KLD & PPL (vs. Original `Q4_K_M`)

Evaluated across **6 languages** (`en`, `fr`, `de`, `es`, `it`, `fi`; `c=512`, 10 chunks/lang = **15,300 scored tokens**; self-KLD check `0.00000` / `100.00%` Top-1) using `ling32-gufo-extension` on `gfx1151`:

| Variant | EN KLD | FR KLD | DE KLD | ES KLD | IT KLD | FI KLD | **Mean PPL** | **Mean KLD** | **Mean Top-1** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orig `Q4_K_M` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `5.7882` | `0.00000` | `100.00%` |
| **`q6q6` (default)** | `0.03242` | `0.03227` | `0.02760` | `0.01900` | `0.02344` | `0.01509` | **`5.7691`** | **`0.02497`** | **`94.69%`** |
| **`q5q6`** | `0.04071` | `0.04368` | `0.04221` | `0.02387` | `0.03643` | `0.02241` | **`5.7559`** | **`0.03489`** | **`93.57%`** |
| **`q4q6`** | `0.08563` | `0.06817` | `0.08246` | `0.04414` | `0.06723` | `0.04656` | **`5.7029`** | **`0.06570`** | **`91.36%`** |

### 2. Speed — Gufo `ling32-gufo-extension` on AMD Strix Halo (`gfx1151`, ROCm 10.1)

Measured with `gufo bench` (`-p 512,2048,4096 -n 128 -r 1`, Vision enabled) and `ling32_eval_probe --mtp 2`:

| Variant | Plain `tg128` (`p512` / `p2048` / `p4096`) | `pp2048` / `pp4096` | **MTP `K=2`** (`cap` / `math` / `long`) | MTP Acc (`cap` / `long`) |
| --- | --- | --- | --- | --- |
| Orig `Q4_K_M` | `36.4` / `35.5` / `34.7 tok/s` | `1,926` / `1,828 tok/s` | `56.9` / `50.3` / `47.9 tok/s` | `87.0%` / `66.7%` |
| **`q6q6` (default)** | `38.5` / **`39.5`** / `38.5 tok/s` *(+11%)* | `1,864` / `1,739 tok/s` | **`61.6`** / `53.3` / **`50.0 tok/s`** | **`87.0%` / `64.3%`** |
| **`q5q6`** | **`41.7`** / **`40.7`** / `39.5 tok/s` *(+15%)* | `1,844` / `1,810 tok/s` | **`62.7`** / `55.1` / **`49.3 tok/s`** | `79.2%` / `58.6%` |
| **`q4q6`** | **`44.7`** / **`43.5`** / **`42.3 tok/s`** *(+23%)* | **`1,945`** / **`1,845 tok/s`** | `61.7` / **`57.3`** / `45.1 tok/s` | `72.0%` / `45.5%` |

**Note on MTP vs. Plain Decode:**
Because the embedded `blk.42` MTP head is trained against the unquantized trunk, `q6q6` preserves nearly identical MTP draft acceptance (`87%` / `64%`) and yields the highest sustained MTP decode speed on short/medium prompts (`50.0–61.6 tok/s`). When running plain autoregressive decode (without `--speculative mtp`), `q4q6` delivers the full **+23%** decode speedup (**`43.5–44.7 tok/s`**) plus a slight prefill boost (**`1,945 tok/s`** `pp2048`).

### 3. Caveat — Long-Context Agentic Reasoning Stability (12K–22K+ Tokens)

> **Important:** Short-context Wikipedia PPL/KLD (`c=512`, mean KLD `0.0250` for `q6q6`) does **not** capture state-drift over long multi-turn reasoning chains in Ling-3.2-air's 35 recurrent KDA layers.

In an A/B test on a real 12K–22K multi-turn agentic session (default sampling `temperature=1.0, top_p=0.95, top_k=20`, no repetition/presence penalties, no reasoning budget, `--speculative mtp`, `max_tokens=3000`, 3 fixed seeds × with/without tools):

| Variant | Clean Finishes (`< 3000 tok`) | Mean Reasoning Tokens | Live MTP Speed (`12K` ctx) | Notes |
| --- | ---: | ---: | ---: | --- |
| **Orig `Q4_K_M`** | **6 / 6 (100%)** | **1,716 tok** | `35.7–39.4 tok/s` | Every run finished cleanly with valid tool calls |
| **`q6q6`** | **3 / 6 (50%)** | `> 2,250 tok` *(3× capped)* | `36.4–42.4 tok/s` | Hit `max_tokens=3000` in 3/6 runs; entered a runaway repetition loop at 22K context without penalties |

**Recommendation:**
- For **long-context agentic / multi-turn thinking workloads (12K+ tokens)** with `--speculative mtp`, **stay on the unmodified `Q4_K_M`** (keeping the 350 dense KDA/MLA/shexp projections in `Q8_0`). With MTP at long context, the real-world speed difference is only ~2–3 tok/s while reasoning termination stays significantly more reliable without needing penalties or hard reasoning budgets.
- Use `ling32-fastattn-requant` primarily for **short-to-medium context**, **non-thinking** (`enable_thinking=false`), or **plain autoregressive** throughput benchmarks where the +11% to +23% decode speedup matters most.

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
