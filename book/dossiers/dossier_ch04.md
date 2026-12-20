# `dossier_ch04`: Chapter 4 — Scaling Laws, Roofline & Distributed Training

## 1. Metadata & Budgets

| Field | Value |
| :--- | :--- |
| **Book / Part** | *LLM Theory and Biography* — Part I (Linear Theory Spine) |
| **Chapter** | **Chapter 4: Scaling Laws, Roofline & Distributed Training** |
| **Legacy Sources Absorbed** | `06-parallelism.js`, `10-compute.js`, scaling-law sections of `05-pretraining.js`, cluster/async-checkpointing sections of `11-data-engineering.js` |
| **Word Budget** | **3,500–3,600 words** across 4 chunks (within the 3,500–4,300w target; see note below) |
| **Chunk Plan** | **4 chunks × 850–900 words** (matches both the 4–5 chunks × 750–900w budget and the 4-chunk outline in `agent_guideline.md`) |
| **Study-Time Cap** | **~3.5–4.0 hours** (≤ 4.0 hours hard cap) |
| **Math Ceiling** | **UK A-level Further Mathematics cap.** No Chinchilla Lagrangian derivation, no $4 \times 4$ Megatron matrix-split arithmetic, no RDMA cycle worksheets, no element-by-element backprop FLOP proof, no quizzes. Plain-English rules, ratios, and verified hardware numbers only. |
| **Year Context** | **2026** |

**Chapter Goal:** Connect compute-optimal vs. inference-optimal scaling laws directly to GPU cluster physics (Roofline model, plain-English `6ND` rule, MFU) and the parallelism toolkit (ZeRO/FSDP, NVLink Tensor Parallelism, Pipeline Parallelism, Ring Attention, async checkpointing) needed to train across 16,000+ failing GPUs.

---

## 2. Causal Hand-offs

- **From Prior Chapter (Ch 3):** Chapter 3 showed how a single training loop curates clean data and nudges billions of weights stably—leaving open how big to build the model/dataset and how to coordinate 16,000+ accelerators before hardware physics chokes the run.
- **To Next Chapter (→ Ch 5: Post-Training):** After months on a supercomputer, we hold a formidable raw base model—but ask it *"What is gravity?"* and it happily autocompletes *"2. What is electromagnetism?"* How do we turn a next-token text completer into a helpful assistant? → Hands off to **Chapter 5 (Post-Training)**.

---

## 3. `<concept_locks>`

### Unlocked Here (Ch 4 Debut)
- **Kaplan vs. Chinchilla scaling laws** (~20 tokens/parameter compute-optimal floor)
- **Deliberate overtraining** (Llama 3 / Qwen3 **~94×–225×** past Chinchilla for lifetime inference economics)
- **`6ND` FLOP rule** (one plain sentence: forward + backward = ~6 FLOPs per parameter per token)
- **Roofline Model** (compute-bound vs. memory-bandwidth-bound, arithmetic intensity, ridge point, *chef behind a narrow pantry door*)
- **MFU intuition** (useful `6N` compute vs. cluster peak; healthy band `35%–48%`)
- **ZeRO / FSDP** sharding (removing duplicated weights/grads/optimizer states across DP GPUs)
- **NVLink Tensor Parallelism (TP)** (strictly inside fast intra-node fabric)
- **Pipeline Parallelism (PP)** & pipeline bubbles (cross-node layer stages)
- **Ring Attention / Context Parallelism (CP)** & Zig-Zag load balancing (intuition only; no online-Softmax FlashAttention tiling!)
- **Compute–communication overlap & async checkpointing** for 16,000+ GPU failure rates (plus Silent Data Corruption note)

### FORBIDDEN Until Later (Hard Concept Locks)
| Forbidden Concept | Locked Until | Allowed Here (If Any) |
| :--- | :--- | :--- |
| **SFT, LoRA/QLoRA, RLHF, DPO/KTO, Model Taste, Sycophancy, Mode Collapse, Verbalized Sampling, RLVR/GRPO** | **Ch 5** | Close only on the raw base text-completer cliffhanger (*"What is gravity?" → "2. What is electromagnetism?"*). |
| **FlashAttention (SRAM tiling, online Softmax), Prefill vs. Decode serving wall, KV Cache serving engines, PagedAttention, Chunked Prefill, RadixAttention, Speculative Decoding** | **Ch 6** | **HARD BAN: NO FlashAttention mechanics here!** (Mention Ring Attention only as passing KV blocks in a ring so long sequences fit in VRAM.) |
| **Quantization (AWQ/GPTQ/BitNet), 2:4 pruning, merging, distillation** | **Ch 7** | None. |
| **MoE routing internals, Expert Parallelism deep dive, YaRN long context, RULER/NoLiMa, test-time compute** | **Ch 8** | One-sentence mention that sparse MoE counts active parameters (`6 N_active D`) only (e.g., DeepSeek-V3 `671B/37B`). |
| **Hybrid RAG, Contextual Retrieval, Context Engineering, 5-part agent loop, MCP/A2A** | **Ch 9** | None. |
| **Contamination, Leaderboard Illusion, Rule of 3, Sandbagging, Induction Heads, SAEs** | **Ch 10** | None. |
| **SSMs (Mamba), Gated DeltaNet, MLA/GQA architectural details, Diffusion LMs, ViT/CLIP, RVQ Audio Codecs** | **Ch 11** | None. |
| **Access vs. Phenomenal Consciousness, Hard Problem, GWT/IIT/HOT** | **Ch 12** | None. |
| **Chinchilla Lagrangian derivation, 4×4 Megatron matrix-split arithmetic, RDMA cycle worksheets, element-by-element backward GEMM proof** | **STRIPPED** | Purely banned from Part I narrative. |

---

## 4. Further-Maths-Capped Quantitative Anchors & Mental Models

*(Every metric below is verified directly against `05-pretraining.js`, `06-parallelism.js`, `10-compute.js`, and `11-data-engineering.js`.)*

### A. Chinchilla vs. Lifetime Inference Economics (`05-pretraining.js` §5)
- **Kaplan et al. (`arXiv:2001.08361`) vs. Chinchilla (`arXiv:2203.15556`):** Before 2022, labs built huge models on too few tokens. Hoffmann et al. (DeepMind, 400+ runs) proved compute-optimal pretraining scales parameters $N$ and training tokens $D$ roughly equally: **$D_{\text{opt}} \approx 20N$** (Chinchilla itself: `70B` params on `1.4T` tokens).
- **Why labs intentionally break Chinchilla:** Chinchilla minimizes *one-time training FLOPs*, not *lifetime serving cost*. Once a model serves trillions of live tokens, a smaller heavily overtrained model is far cheaper to run:
  | Regime | Params ($N$) | Tokens ($D$) | $D/N$ Ratio | Multiple vs. Chinchilla (`20N`) | Goal |
  | :--- | :--- | :--- | :--- | :--- | :--- |
  | **Chinchilla optimal** | `70B` | `1.4T` | `~20` | `1×` | Minimum pretraining FLOPs |
  | **Llama 3 8B (2024)** | `8B` | `~15T` | `~1,875` | **`~94×`** *(rounded to ~100× in summary)* | Minimum lifetime serving cost |
  | **Qwen3-8B (2025)** | `8B` | `~36T` | `~4,500` | **`225×`** | Max quality per serving dollar (119 languages) |
- *(Discrepancy flag: `agent_guideline.md` writes "100x–225x past Chinchilla"; exact source math from `05-pretraining.js` gives `1,875 / 20 = 93.75×` for Llama 3 8B and `4,500 / 20 = 225×` for Qwen3-8B.)*

### B. `6ND`, Roofline Physics & MFU (`10-compute.js` §1–4)
- **The `6ND` rule in one plain sentence:** *Training a dense Transformer burns roughly 6 floating-point operations per parameter per token—about 2 going forward and 4 coming back—so $N$ parameters on $D$ tokens cost roughly $6ND$ FLOPs total.*
- **Industrial compute ladder (`10-compute.js` §1):**
  - **Llama 3 8B (`15.0T` tokens):** `7.2 × 10²³` FLOPs (`1,024–2,048` H100s, `~10–21` days @ ~40% MFU).
  - **Llama 3 70B (`15.0T` tokens):** `6.3 × 10²⁴` FLOPs (~200 years on 1 H100 at 100% peak; `4,096–8,192` H100s, `~23–45` days).
  - **Llama 3 405B (`15.6T` tokens):** `3.8 × 10²⁵` FLOPs (`16,384` H100s, `~66–71` days active @ `38%–41%` MFU; `~78` days wall-clock incl. restarts).
  - *Sparse MoE note (1 line):* counts active parameters (`6 N_active D`), e.g., DeepSeek-V3 (`671B` total / `37B` active, `14.8T` tokens, `3.3 × 10²⁴` FLOPs, `2.664M` H800 GPU-hours).
- **Roofline Model (Horace He, `horace.io/brrr_intro.html`):**
  - **Arithmetic intensity ($I = \text{FLOPs} / \text{bytes moved}$):** For every byte hauled out of HBM, how much math do you perform?
  - **Ridge point ($I^* = P_{\text{peak}} / B_{\text{mem}}$):** Below $I^*$, Tensor Cores starve waiting on memory (**memory-bound**); above $I^*$, cores run flat out (**compute-bound**).
  - **Toy contrast:** Multiplying 1 token (`B = 1`) through a `33.55 MB` FP16 weight layer yields `~1 FLOP/Byte` (~`1%` utilization on a toy 100 TFLOP/s, 1,000 GB/s GPU); sharing that same weight load across `4,096` tokens yields `~1,365 FLOP/Byte` (**100%** compute ceiling).
  - **Verified Accelerator Reference (dense BF16, `10-compute.js` §2):**
    | Accelerator | BF16 Peak | HBM Capacity · Bandwidth | Ridge Point ($I^*$) |
    | :--- | :--- | :--- | :--- |
    | **NVIDIA A100 SXM4** | `312 TFLOP/s` | `80 GB` HBM2e · `2,039 GB/s` | **`153 FLOP/Byte`** |
    | **NVIDIA H100 SXM5** | `989 TFLOP/s` | `80 GB` HBM3 · `3,350 GB/s` | **`295 FLOP/Byte`** |
    | **NVIDIA H200 SXM** | `989 TFLOP/s` | `141 GB` HBM3e · `4,800 GB/s` | **`206 FLOP/Byte`** |
    | **NVIDIA B200 SXM** | `2,250 TFLOP/s` | `180 GB` HBM3e (`192 GB` GB200) · `8,000 GB/s` | **`281 FLOP/Byte`** |
    | **AMD Instinct MI355X** | `2,516 TFLOP/s` | `288 GB` HBM3e · `8,000 GB/s` | **`315 FLOP/Byte`** |
    | **Google TPU v7 (Ironwood)** | `2,307 TFLOP/s` | `192 GB` HBM3e · `7,380 GB/s` | **`313 FLOP/Byte`** |
- **MFU (Model FLOPs Utilization):** `MFU = (tokens/s × 6N) / cluster peak FLOP/s`.
  - Worked check: `8 × A100` (`2,496 TFLOP/s` peak) training `7B` at `24,000 tokens/s` → `1,008 TFLOP/s` → **`40.4%` MFU**.
  - Healthy dense pretraining band: **`35%–48%`** (`<30%` signals a stall; `>60%` means double-check your math). Note: `100k`-GPU clusters swing **tens of megawatts in milliseconds** at synchronous barriers.

### C. Sharding Across 16,000 GPUs (`06-parallelism.js` lead, §1–3, §5)
- **Why static VRAM forces sharding:** Standard BF16 + AdamW training needs `16 bytes/param` (`112 GB` for a `7B` model, overflowing an `80 GB` A100 before activations even arrive; `1,120 GB` for `70B`).
- **The `9×` interconnect cliff:**
  - **H100 server:** NVLink `450 GB/s` one-way (`900 GB/s` bidir) inside an 8-GPU box vs. NDR InfiniBand `50 GB/s` one-way (`100 GB/s` bidir) across boxes → **`9×` cliff**.
  - **GB200 NVL72:** NVLink 5 `900 GB/s` one-way (`1.8 TB/s` bidir) across 72 GPUs vs. XDR IB/RoCEv2 `100 GB/s` one-way → same **`~9×` cliff**, wider fast domain.
  - *Golden rule:* keep highest-frequency synchronization inside the fastest interconnect.
- **Four parallelism tools (plus simple selection order: DDP → FSDP/ZeRO → TP + PP → CP):**
  - **ZeRO / FSDP (`arXiv:1910.02054`):** Eliminates duplicate copies across DP GPUs (ZeRO-1 shards optimizer states, ZeRO-2 adds gradients, ZeRO-3 / FSDP shards weights too, dividing `16 bytes/param` by DP GPU count).
  - **Tensor Parallelism (TP):** Splits individual matrices inside one fast **NVLink** server (`4L` blocking syncs per micro-batch—`504` per micro-batch on Llama 3 405B's 126 layers). *No 4×4 Megatron matrix arithmetic.*
  - **Pipeline Parallelism (PP):** Assigns consecutive layers to separate nodes over slower InfiniBand/RoCEv2. Idle **bubble fraction** = `(p − 1) / (m + p − 1)`: at `p = 8, m = 8` bubbles waste **`46.7%`**; pushing to `m = 64` drops waste to **`9.9%`**. (One-sentence mention of DeepSeek-V3's bidirectional **DualPipe** on H800s.)
  - **Ring Attention (`arXiv:2310.01889`):** Splits ultra-long sequences (`128K–1M+`) across GPUs arranged in a logical ring, passing KV blocks asynchronously while computing. **Zig-Zag balancing** pairs front + back chunks (`(0,7), (1,6), ...`) so causal masking doesn't leave GPU 0 doing `1/15` of GPU 7's work. *(No FlashAttention / online Softmax tiling derivation!)*
- **Real-world 4D recipe (Llama 3 405B, 2024):** `16,384 H100s` — `TP = 8` inside each NVLink box; `PP = 16`, `CP`, and `FSDP` across nodes over RoCEv2.

### D. Surviving Inevitable Failure (`06-parallelism.js` §3, `10-compute.js` §3, `11-data-engineering.js` §6)
- **Llama 3 405B reliability snapshot (54 days, 16,384 H100s):** **`466` job interruptions** (`419` unexpected ≈ **1 crash every ~3 hours**; `148` ≈ `35%` faulty GPUs, `72` ≈ `17%` HBM3 faults). Automated recovery kept **`>90%` effective uptime**—only **3** incidents required major human intervention.
- **Silent Data Corruption (SDC):** One silently lying GPU out of 16,000 keeps running without crashing while flipping bits in matrix multiplies and poisoning shared gradients. Defended with background diagnostic sweeps and deterministic checksums.
- **Async double-buffered checkpointing:** A `70B` optimizer + master-weight snapshot is **`~840 GB`** (`~1 TB` with BF16 weights + metadata). Freezing 10,000 GPUs for 15–30 minutes every couple of hours wastes **`10%–15%` MFU**. Asynchronous checkpointing pauses GPUs for just **2–3 seconds** to copy state into host CPU RAM, resumes training immediately, and flushes terabytes to storage in the background.

---

## 5. Concrete Grounded Analogies (Strictly Max ONE per Chunk)

| Chunk | Analogy | Purpose & Restraint |
| :--- | :--- | :--- |
| **Chunk 1** | **Buying a truck for one trip vs. a daily delivery route** | Chinchilla optimizes the cost of building the model once (`20N`); overtraining `94×–225×` pays extra upfront so the smaller truck burns far less fuel on billions of daily trips. |
| **Chunk 2** | **A world-class chef behind a narrow pantry door** | Tensor Cores chop at blinding speed (`P_peak`), while HBM hauls ingredients through a narrow door (`B_mem`). Batching shares one pantry trip across thousands of tokens so the chef stays busy. |
| **Chunk 3** | **An eight-person kitchen vs. couriers across town** | Eight chefs inside one room pass ingredients across the counter instantly (NVLink TP); moving layers across town (InfiniBand PP) demands fewer, bigger handoffs so nobody stands idle waiting on traffic. |
| **Chunk 4** | **Taking a photo of the chalkboard between rounds** | Async checkpointing snaps the state into side-table RAM in 2–3 seconds so the 16,000-GPU marathon never stops while background helpers archive it to disk before the next inevitable hardware crash. |

---

## 6. Verified Facts, Metrics & Citations (Full Ch 4 Source Dump — Zero Truncation)

### Core Grounded Claims
- `[Confirmed]` Hoffmann et al. (Chinchilla, `arXiv:2203.15556`) showed compute-optimal pretraining scales parameters and tokens roughly equally (~20 tokens/param), correcting Kaplan et al. (`arXiv:2001.08361`).
- `[Confirmed]` Modern labs (Llama 3, Qwen3) deliberately overtrain smaller weights ~94×–225× past Chinchilla to slash lifetime inference serving cost (`https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook`).
- `[Confirmed]` Horace He's Roofline intuition: GPU tensor cores are a 'world-class chef trapped behind a narrow pantry door'—compute sits idle whenever HBM memory bandwidth or inter-chip fabric stalls (`https://horace.io/brrr_intro.html`, `https://modal.com/gpu-glossary`).
- `[Confirmed]` ZeRO/FSDP (`arXiv:1910.02054`) shards optimizer states, gradients, and weights across data-parallel workers; Tensor Parallelism splits layers inside fast intra-node NVLink; Pipeline Parallelism stages layers across nodes; Ring Attention (`arXiv:2310.01889`) distributes ultra-long context KV blocks (`https://huggingface.co/spaces/nanotron/ultrascale-playbook`, `https://jax-ml.github.io/scaling-book/`).
- `[Confirmed]` At 16,000+ GPU scale, hardware fails every few hours—requiring asynchronous checkpointing so training keeps moving while snapshots flush (`https://lilianweng.github.io/posts/2021-09-25-train-large/`).

### Source-Dump Hygiene Flag (Do NOT Cite Off-Topic Scraper Artifacts)
> [!WARNING]
> Five entries in the automated `ch04` source dump below appear to be mis-bucketed keyword matches on `"zero"` / `"pages"` rather than distributed-training sources: **#1, #25, #50** (UK AISI GPT-6 Astra *Zero Energy* cyber range), **#38** (JFrog *zero-day*), **#51** (Alibaba *Zero Trust*), and **#30, #33, #45** (`PaperMod`, `al-folio`, `GitHub Pages`). They are preserved below for zero-truncation auditability, but the writer should **ignore** them when drafting Ch 4.

### Full Source Dump for `ch04` (51 Verified Sources from `agent_guideline.md`)

| # | Title | Outlet / Domain | Date | Type | Epistemic Tag | Direct URL / arXiv |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | GPT-6 Astra and GPT-6.2 Astra solve Zero Energy, our hardest cyber range to date \| AISI Work | `aisi.gov.uk` | See source | Gov / Regulatory / Legal / Standard | `[Confirmed]` *(flag: off-topic)* | https://www.aisi.gov.uk/blog/gpt-6-astra-and-gpt-6-2-astra-solve-zero-energy-our-hardest-cyber-range-to-date |
| 2 | Anil et al. 2019 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1901.11150 |
| 3 | Fedus et al. 2021 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2101.03961 |
| 4 | Harlap et al. 2018 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1806.03377 |
| 5 | Hoffmann et al. (2022) — Training Compute-Optimal Large Language Models (Chinchilla) | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/2203.15556 |
| 6 | Huang et al. 2019 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1811.06965 |
| 7 | Lepikhin et al., 2020 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2006.16668 |
| 8 | Li et al. 2021 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2006.15704 |
| 9 | Memory Optimizations Toward Training Trillion Parameter Models | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/1910.02054 |
| 10 | Narang & Micikevicius et al. (2018) | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1710.03740 |
| 11 | Narayanan et al. (2021) | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2104.04473 |
| 12 | Narayanan et al. 2021 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2006.09503 |
| 13 | Rhu et al. 2016 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1602.08124 |
| 14 | Ring Attention with Blockwise Transformers for Near-Infinite Context. | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/2310.01889 |
| 15 | Shazeer et al. 2018 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1804.04235 |
| 16 | Shazeer et al., 2017 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1701.06538 |
| 17 | Shoeybi et al. 2020 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1909.08053 |
| 18 | Zhou et al. 2022 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2202.09368 |
| 19 | affordances | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2007.00072 |
| 20 | hardware | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1911.02150 |
| 21 | scaling laws | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2001.08361 |
| 22 | “Training Deep Nets with Sublinear Memory Cost.” | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1604.06174 |
| 23 | dispatcher | `blog.ezyang.com` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | http://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher |
| 24 | memory optimizations toward training trillion parameter models | `blog.ruipan.xyz` | See source | Technical Explainer / Reference | `[Confirmed]` | https://blog.ruipan.xyz/machine-learning-systems/machine-learning-systems-index/2019-sc-zero-memory-optimizations-toward-training-trillion-parameter-models |
| 25 | UK AISI CYBER TESTING OF GPT-6.2 ASTRA AND GPT-6 ASTRA | `cdn.prod.website-files.com` | See source | Technical Explainer / Reference | `[Confirmed]` *(flag: off-topic)* | https://cdn.prod.website-files.com/663bd486c5e4c81588db7a1d/6b0f0232e65ca0fe164a66ee_Zero_Energy_Cyber_Report.pdf |
| 26 | Memory Optimizations Toward Training Trillion Parameter Models | `centerconsulting.com` | See source | Technical Explainer / Reference | `[Confirmed]` | https://www.centerconsulting.com/ai-library/papers/zero-deepspeed |
| 27 | 1hEtorT5y9mcXHR0gpensD7oZfuyyxtu7?usp=sharing (cited in horace.io) | `colab.research.google.com` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://colab.research.google.com/drive/1hEtorT5y9mcXHR0gpensD7oZfuyyxtu7?usp=sharing |
| 28 | Narayanan et al. 2019 | `cs.stanford.edu` | See source | System Card / Technical PDF (Subsource) | `[Confirmed]` | https://cs.stanford.edu/~matei/papers/2019/sosp_pipedream.pdf |
| 29 | scaling laws in 2026 | `explainx.ai` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://explainx.ai/blog/scaling-laws-2026 |
| 30 | PaperMod | `git.io` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` *(flag: off-topic)* | https://git.io/hugopapermod |
| 31 | TinyZero | `github.com` | See source | Primary Code / Artifact Repo (Subsource) | `[Confirmed]` | https://github.com/Jiayi-Pan/TinyZero |
| 32 | ai-zero-to-hero/explainers/model-families/mistral.md at main - GitHub | `github.com` | See source | Community / Forum / Video / Tracker | `[Confirmed]` | https://github.com/PatrickWiloak/ai-zero-to-hero/blob/main/explainers/model-families/mistral.md |
| 33 | al-folio | `github.com` | See source | Primary Code / Artifact Repo (Subsource) | `[Confirmed]` *(flag: off-topic)* | https://github.com/alshedivat/al-folio |
| 34 | Making Deep Learning go Brrrr From First Principles - Horace He | `horace.io` | See source | Technical Explainer / Reference | `[Confirmed]` | https://horace.io/brrr_intro.html |
| 35 | Ring Attention with Blockwise Transformers for Near-Infinite Context | `huggingface.co` | See source | Lab Blog / Official Docs / System Card | `[Confirmed]` | https://huggingface.co/papers/2310.01889 |
| 36 | The Ultra-Scale Playbook - a Hugging Face Space by nanotron | `huggingface.co` | See source | Lab Blog / Official Docs / System Card | `[Confirmed]` | https://huggingface.co/spaces/nanotron/ultrascale-playbook |
| 37 | JAX / Google DeepMind — How to Scale Your Model | `jax-ml.github.io` | See source | Technical Explainer / Reference | `[Confirmed]` | https://jax-ml.github.io/scaling-book |
| 38 | JFrog, AI Zero-Day Vulnerability Remediation and Security | `jfrog.com` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` *(flag: off-topic)* | https://jfrog.com/blog/jfrog-and-openai-collaboration-on-zero-day-security-findings |
| 39 | How to Train Really Large Models on Many GPUs? - Lil'Log | `lilianweng.github.io` | 2021-09-24T00:00:00+00:00 | Technical Explainer / Reference | `[Confirmed]` | https://lilianweng.github.io/posts/2021-09-25-train-large |
| 40 | Jain et al. (2018) | `microsoft.com` | See source | System Card / Technical PDF (Subsource) | `[Confirmed]` | https://www.microsoft.com/en-us/research/uploads/prod/2018/04/fiddle-gist-isca18.pdf |
| 41 | ZeRO & DeepSpeed: New system optimizations enable training | `microsoft.com` | See source | Technical Explainer / Reference | `[Confirmed]` | https://www.microsoft.com/en-us/research/blog/zero-deepspeed-new-system-optimizations-enable-training-models-with-over-100-billion-parameters |
| 42 | Modal — GPU Glossary | `modal.com` | See source | Technical Explainer / Reference | `[Confirmed]` | https://modal.com/gpu-glossary |
| 43 | Triton | `openai.com` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://openai.com/blog/triton |
| 44 | “Techniques for Training Large Neural Networks” | `openai.com` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://openai.com/blog/techniques-for-training-large-neural-networks |
| 45 | GitHub Pages | `pages.github.com` | See source | Primary Code / Artifact Repo (Subsource) | `[Confirmed]` *(flag: off-topic)* | https://pages.github.com |
| 46 | Cui et al. 2016 | `pdl.cmu.edu` | See source | System Card / Technical PDF (Subsource) | `[Confirmed]` | https://www.pdl.cmu.edu/PDL-FTP/CloudComputing/GeePS-cui-eurosys16.pdf |
| 47 | CUDA Graphs | `pytorch.org` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs |
| 48 | ZeRO: Zero Redundancy Optimizer — interactive visual explainer | `research.rudrite.com` | See source | Technical Explainer / Reference | `[Confirmed]` | https://research.rudrite.com/zero |
| 49 | Memory Optimization Towards Training A Trillion Parameter Models | `researchgate.net` | See source | Technical Explainer / Reference | `[Confirmed]` | https://www.researchgate.net/publication/336304157_ZeRO_Memory_Optimization_Towards_Training_A_Trillion_Parameter_Models |
| 50 | OpenAI's GPT-6.2 Astra beat the UK's hardest AI hacking test in five | `thenextweb.com` | See source | Technical Explainer / Reference | `[Confirmed]` *(flag: off-topic)* | https://thenextweb.com/news/gpt-6-2-astra-aisi-zero-energy-cyber-range-ncsc |
| 51 | Alibaba AI Agent Incident: Reverse SSH & Zero Trust Response | `zscaler.com` | See source | Technical Explainer / Reference | `[Confirmed]` *(flag: off-topic)* | https://www.zscaler.com/blogs/security-research/ai-finds-a-way-out-alibaba-incident-why-zero-trust-matters |

---

## 7. Chunk-by-Chunk Beat Outline (Target: 3,500–3,600 Words)

### Chunk 1 (850–900w): Chinchilla vs. Lifetime Inference Economics
- **Hook:** Given a fixed compute budget, should you train a giant model briefly or a smaller model on far more tokens?
- **Kaplan → Chinchilla:** Hoffmann et al. (2022) proved `D ≈ 20N` (`70B` / `1.4T`) minimizes *training* compute. *Zero Lagrangian derivation.*
- **Overtraining Economics (Truck-vs-Route Analogy):** Why Llama 3 `8B` (`15T` tokens, `~94×` Chinchilla) and Qwen3-`8B` (`36T` tokens, `225×` Chinchilla) blow past `20N` to slash lifetime serving bills.
- **Plain-English Compute Ladder:** Introduce `6ND` in one crisp sentence (*forward + backward = ~6 FLOPs per parameter per token*). Show Llama 3 `8B` (`7.2e23`), `70B` (`6.3e24`, ~200 years on 1 H100), and `405B` (`3.8e25`, `16,384` H100s).

### Chunk 2 (850–900w): Roofline Physics & MFU
- **The Chef Behind a Narrow Pantry Door (Roofline Analogy):** Contrast `P_peak` (Tensor Cores) vs. `B_mem` (HBM bandwidth). Arithmetic intensity (`I = FLOPs / byte`) and the ridge point (`I* = P_peak / B_mem`).
- **Memory-Bound vs. Compute-Bound:** Toy GPU check (`B=1` → `1 FLOP/Byte` / `1%` utilization vs. `4,096` tokens → `1,365 FLOP/Byte` / `100%`).
- **2026 Accelerator Reference Table:** A100 (`153`), H100 (`295`), H200 (`206`), B200 (`281`), MI355X (`315`), TPU v7 (`313`).
- **MFU Intuition:** Worked `8×A100` check (`40.4%`), healthy `35%–48%` band, and megawatt power swings across 100k-GPU synchronous barriers. *(Zero FlashAttention internals.)*

### Chunk 3 (900w): Sharding Across 16,000 GPUs
- **Why One GPU Fails:** `16 bytes/param` static state = `112 GB` for `7B` (overflows `80 GB` A100) and `1,120 GB` for `70B`.
- **The `9×` Interconnect Cliff (Kitchen-vs-Courier Analogy):** H100 NVLink (`450 GB/s` one-way) vs. InfiniBand (`50 GB/s`); GB200 NVL72 widens the fast box from 8 to 72 GPUs.
- **The Parallelism Toolkit (Selection Order):**
  1. **ZeRO / FSDP** (sharding optimizer states, grads, and weights across DP workers).
  2. **Tensor Parallelism (TP)** (strictly inside NVLink; `4L` blocking syncs per micro-batch — *zero 4×4 matrix arithmetic*).
  3. **Pipeline Parallelism (PP)** (cross-node stages; bubbles `46.7%` at `p=8, m=8` → `9.9%` at `m=64`; 1-line DualPipe mention).
  4. **Ring Attention / Context Parallelism** (passing KV blocks in a ring for `128K–1M+` contexts + Zig-Zag causal load balancing).
- **Llama 3 405B 4D Blueprint:** `TP=8` in-node, `PP=16`, `CP`, and `FSDP` cross-node on `16,384` H100s.

### Chunk 4 (850–900w): Surviving Inevitable Failure & Hand-off
- **When Failure Is Routine:** Llama 3 405B 54-day snapshot (`466` interruptions, `419` unexpected ≈ **1 crash every ~3 hours**, `>90%` uptime, only `3` major human rescues).
- **Silent Data Corruption (SDC):** The chip that lies quietly inside `10²⁵`-FLOP runs and poisons gradients.
- **Async Double-Buffered Checkpointing (Chalkboard-Photo Analogy):** `~840 GB`–`1 TB` snapshot for a `70B` model; freezing 10k GPUs loses `10%–15%` MFU vs. a **2–3 second** RAM copy while background threads flush to disk.
- **Cliffhanger (→ Ch 5: Post-Training):** After months of compute, clean data, and surviving crashes every three hours, we finally hold a formidable base model. Ask it *"What is gravity?"* and it dutifully answers *"2. What is electromagnetism?"* How do we turn an autocomplete engine into a helpful, reliable assistant? → **Chapter 5: Post-Training.**

---

## 8. Explicit Strip List (DO NOT Import from Legacy Modules)

| Legacy Source | Bloat / Premature Math / Out-of-Scope Material to STRIP | Where It Belongs (If Anywhere) |
| :--- | :--- | :--- |
| `05-pretraining.js` | §5 Optional box: **Chinchilla Lagrangian derivation** ($\mathcal{J}(N,D,\mu)$, $\alpha=0.34, \beta=0.28$) | Stripped per `agent_guideline.md` |
| `05-pretraining.js` | §6 Illustrative `$187k–$190k` A100 cloud invoice calc (optional minor color only; keep focus on `6ND` + industrial ladder) | Optional / cut |
| `06-parallelism.js` | §2 Scratchpad A: **block-matrix algebra, 5-row collective send-volume formulas** (`2(P-1)/P M`) | Cut (keep plain-English roles) |
| `06-parallelism.js` | §2 Scratchpad B: **4×4 Megatron-LM MLP matrix-split arithmetic** | Stripped per `agent_guideline.md` |
| `06-parallelism.js` | §2 Scratchpad C: **3D-parallel VRAM/comm volume equation ledger** & §4 **JAX/PyTorch SPMD code snippet** | Cut (too low-level for Part I spine) |
| `06-parallelism.js` | §5 **Ring Attention communication-hiding algebra** ($S_{\text{blk}} \ge R_{\text{eff}}/B_{\text{net}}$), **FlashAttention online-Softmax Gear 2**, and **DeepSpeed-Ulysses** | Cut / **Ch 6** (FlashAttention!) |
| `06-parallelism.js` | §5 Optional 64-A100 recipe table, OOM checklist, & all 6 self-test quizzes | Cut |
| `10-compute.js` | §2 **DeepSeek-V3 PTX assembly 20/132 SMs** sidebar & kernel-fusion FlashAttention reference | **Ch 6** / **Ch 8** (MoE) |
| `10-compute.js` | §3 **Element-by-element backward GEMM chain-rule proof** (`∂L/∂X_ij`, `∂L/∂W_jk`), `12LTd` long-context attention FLOP derivation, tiny `d=2` check | Stripped (translate `6ND` into 1 plain sentence!) |
| `10-compute.js` | §4 HFU vs. MFU algebra, 3-line ledger box, & all 5 self-test quizzes | Cut |
| `11-data-engineering.js` | §6 **RDMA / CUDA-stream `T_comm - T_comp` overlap math, FP8 `S = 448 / amax` casting example (`0.21875 / 22,400`)** | Cut (FP8 intro already covered in Ch 3) |
