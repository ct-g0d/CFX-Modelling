# `dossier_ch06` — Chapter 6: Serving Intelligence at Scale: Inference, FlashAttention & Nondeterminism

## 1. Chapter Metadata & Budget
- **Book:** *LLM Theory and Biography* — **Part I (Linear Theory Spine)**
- **Chapter Title:** Chapter 6 — Serving Intelligence at Scale: Inference, FlashAttention & Nondeterminism
- **Legacy Source Modules:**
  - `ai-course/content-en/08-inference.js` (Module 08: Inference & Serving)
  - `ai-course/content-en/15-inference-serving.js` (Module 15: Inference Serving Engines)
  - `ai-course/content-en/03-attention.js` lines 186–204 (**FlashAttention** moved OUT of Ch 2 into Ch 6 here, post-Roofline!)
  - *(Note: `ai-course/content-en/04-transformer.js` line 244 also had a one-line FlashAttention saved-activations reference.)*
- **Word Budget:** **3,600–4,400 words**
- **Chunk Structure:** **5 chunks × 750–900 words** (target sweet spot: `~3,850–4,250w`)
- **Estimated Study Time:** **~3.5–4.0 hours** (strictly `<= 4h`)
- **Math Ceiling:** **UK A-level Further Mathematics ONLY** — ratios, linear scaling intuition, basic probability/temperature intuition, simple arithmetic intensity (`FLOPs ÷ bytes`), mean absolute difference. **No** binary GiB KV spreadsheets, **no** speculative decoding geometric-series proofs, **no** RDMA millisecond worksheets, **no** formal proofs.
- **Chapter Goal:** Contrast compute-bound **Prefill** against memory-bandwidth-bound **Decode** (using Ch 4's Roofline model), then derive every major serving optimization directly from that physical divide: **FlashAttention** (placed *after* Ch 4's Roofline!), KV caching (forward-referencing Ch 11's GQA/MLA only as KV-shrinkers), PagedAttention, Continuous Batching & Chunked Prefill, Prefix Caching / RadixAttention, Speculative Decoding, Prefill–Decode Disaggregation, and GPU Nondeterminism / logprob fingerprinting.

---

## 2. Causal Hand-offs
- **From Chapter 5 (*Taming the Wild Text Completer*):** Chapter 5 produced a capable, aligned assistant that follows instructions, carries model taste, and improves via verifiable RL—whose token-by-token generation now crashes straight into Chapter 4's HBM memory-bandwidth wall.
- **To Chapter 7 (*Compression & Distillation*):** Even with FlashAttention, PagedAttention, RadixAttention, and speculative decoding, a 671B-class frontier model still will not fit on a developer workstation or edge device. How do we shrink, merge, and distill weights without destroying intelligence? → Hands off to **Chapter 7 (Compression & Distillation)**.

---

## 3. `<concept_locks>`

| Status | Concepts |
| :--- | :--- |
| **UNLOCKED HERE (Home Debut: Ch 6)** | Compute-bound **Prefill** vs. memory-bandwidth-bound **Decode** (Roofline divide, TTFT / TPOT / p99 ITL / throughput / goodput), **FlashAttention & FlashAttention-2** (IO-aware SRAM tiling + online softmax eliminating HBM round-trips with zero approximation), **KV Cache** (qualitative growth & memory pressure), **PagedAttention** (`<4%` fragmentation, OS virtual-memory paging, copy-on-write sharing, preemption), **Continuous Batching** & **Chunked Prefill** (eliminating head-of-line freezes), **Prefix Caching / RadixAttention** (byte-frozen prefixes, 75–90%+ savings, timestamp cache-busting, sticky routing, cache-timing side-channel note), **Speculative Decoding** (draft + parallel verify, lossless distribution intuition, tokenizer match), **Prefill–Decode (PD) Disaggregation** (conceptual split into compute vs. bandwidth GPU pools), **Inference Nondeterminism** (`temperature = 0` batch-invariance failure, floating-point non-associativity) & **Logprob Fingerprinting** (margin shrinkage & canary watchdogs). |
| **FORWARD REFERENCE ONLY** | Name **GQA** (`arXiv:2305.13245`) and **MLA** *strictly* as KV-cache shrinkers (e.g., cutting KV footprint by `4×` or more) whose full architectural mechanics live in **Ch 11**. Keep deep **Multi-Token Prediction (MTP)** head mechanics for **Ch 11** as well. |
| **FORBIDDEN Until Later** | **Ch 7:** Quantization theory (`AWQ` / `GPTQ` / `PTQ` / `NF4` / `INT4` / `FP8` weight grids, outlier channels), pruning, merging, and Knowledge Distillation. *(Strip Section 2 of `08-inference.js` — only allow at most a one-line forward pointer to Ch 7 when noting weights still dominate HBM.)* <br>**Ch 10:** Deep evaluation benchmarks / MMLU critiques (mention MMLU only in one sentence if explaining margin shrinkage). <br>**Banned Math in Ch 6:** Binary GiB vs. decimal GB KV spreadsheets (Scratch paper ② of `08-inference.js`), speculative decoding 3-step exactness proof & geometric series speedup formula / break-even table (Section 5.4 of `08-inference.js`), RDMA millisecond transfer worksheets (Section 5 of `15-inference-serving.js`), SLA algebraic exercises, quizzes. |

---

## 4. Further-Maths-Capped Quantitative Anchors & Worked Mental Models

### 4.1 Prefill vs. Decode: The Roofline Divide (Chunk 1)
- **One clean concrete anchor (from `08-inference.js`):** Serving a `7B` BF16 model (`~14 GB` weights) on a GPU with `150 TFLOP/s` effective compute and `2,000 GB/s` HBM bandwidth (ridge point `= 150T ÷ 2,000B = 75 FLOPs/byte`):
  - **Prefill** (`4,096`-token prompt processed in parallel): arithmetic intensity `≫ 75` (**compute-bound**), finishes in **`~0.38 s`**.
  - **Decode** (`4,096` reply tokens, batch size `1`): streams all `14 GB` of weights from HBM *every single token* (`~7 ms/token`), taking **`~28.7 s`** (**`98.7%` of wall-clock time**, even before counting KV reads).
- **Why batching feels "free" — until it doesn't:** Reading weights once serves `B` concurrent sequences simultaneously, so throughput scales up while per-token latency stays nearly flat—*until* long contexts make the KV cache rival or exceed model weights in HBM traffic.
- **Serving metrics (plain definitions, no SLA worksheet):**
  - **TTFT** (Time To First Token): governed by prefill compute & queueing (feels snappy for autocomplete `<200 ms`).
  - **TPOT** (Time Per Output Token) & **p99 ITL** (Inter-Token Latency): governed by decode HBM bandwidth; tail p99 ITL exposes stalls (human reading `~5–8 tok/s`; `<50 ms` / `>20 tok/s` feels smooth).
  - **Throughput & Goodput:** total `tokens/s` across users that *simultaneously* meets TTFT and TPOT/ITL targets.
- *(Brief optional sampling note — 1 short paragraph max if needed to set up Ch 5's `temp = 0` bridge in Chunk 5: greedy `T=0`, creative `T≈0.7`, top-p vs. top-k intuition, and constrained JSON decoding via `-∞` masking. Keep formulas out.)*

### 4.2 FlashAttention & FlashAttention-2 (Chunk 1 — moved from `03-attention.js`!)
- **The problem on real silicon:** Naive attention builds the entire `T × T` score matrix and writes it out to slow HBM, then reads it back for Softmax. At long contexts (e.g., `T = 32,768`), that single temporary matrix balloons into gigabytes per head (`~2–4 GiB` in FP16) — stalling fast compute cores behind slow memory trips.
- **IO-aware solution (`arXiv:2205.14135`, FlashAttention-2 `arXiv:2307.08691`):**
  1. **SRAM Tiling:** Load small blocks of `Q, K, V` into tiny, blazing-fast on-chip **SRAM**, compute partial attention right there, and **never write the giant `T × T` matrix to HBM**.
  2. **Online Softmax:** Keep a running maximum and running denominator block by block, rescaling partial sums on the fly so you never need to see the whole row at once.
- **Result:** Cuts peak HBM memory from quadratic to linear in sequence length, eliminates massive HBM round-trips, delivers **`2×–4×` real-world speedups** — with **zero mathematical approximation** (exact same attention output). FlashAttention-2 improves GPU parallelism and work partitioning further.

### 4.3 KV Cache, PagedAttention & Chunked Prefill (Chunk 2)
- **KV Cache (conceptual, NO GiB spreadsheet):** During decode, appending only the new token's Key and Value vectors avoids recomputing the entire prompt history every step. Footprint grows linearly with layers, batch size, sequence length, and KV heads — which is why **GQA** (`arXiv:2305.13245`) and **MLA** matter as KV-shrinkers (*forward pointer to Ch 11*).
- **PagedAttention (vLLM, `https://vllm.ai/blog/2023-06-20-vllm`):**
  - Contiguous worst-case VRAM reservations waste **`60%–80%`** of KV memory (internal reservation waste when replies stop early + external fragmentation gaps that cause "false OOMs").
  - Borrow OS virtual-memory paging: split each request's KV cache into fixed-size non-contiguous physical blocks (e.g., `16` tokens/block) mapped through a lightweight page table.
  - Slashes waste to **under `4%`** (`>96%` utilization), boosts concurrency **`2×–4×`**, enables **copy-on-write (CoW)** prompt sharing across parallel branches, and supports clean preemption (evict & recompute or swap) under surges.
- **Continuous Batching & Chunked Prefill:**
  - *Static batching* stalls finished requests waiting for the single longest sequence.
  - *Continuous batching* refills freed slots at **every single token step**.
  - *Head-of-line freeze problem:* one giant prompt prefill (`8K–100K` tokens) hogs the GPU and stalls every live chat user mid-sentence.
  - *Chunked prefill:* slice long prefills into bounded chunks (e.g., `512` tokens) interleaved with active decode steps — trades a tiny TTFT bump on the giant prompt to eliminate multi-second freezes for everyone else.

### 4.4 Prefix Caching & RadixAttention (Chunk 3)
- **Why it works:** Causal attention guarantees earlier tokens never depend on later ones, so identical leading prompts produce identical KV tensors.
- **RadixAttention (SGLang, `https://www.lmsys.org/blog/2024-01-17-sglang/`) & block hashing (vLLM):** Reuse shared system prompts, tool specs, or documents across turns/users from an LRU prefix tree — cutting TTFT sharply and trimming input API bills by **`75%–90%`** (simple intuition rule: fraction saved `≈ hit_rate × prefix_share`; e.g., a `15K` handbook + `50`-token question yields massive reuse).
- **Operational traps:**
  - **Timestamp cache-busting:** Putting a live UTC timestamp (`Current time: 14:32:09`) or request UUID on **line 1** breaks byte-for-byte prefix matching at token 1 → hit rates collapse to **`0%`**. Fix: move all dynamic metadata to the **tail** of the prompt.
  - **Sticky routing:** Round-robin load balancers scatter repeated turns across cold replicas; fleets need prefix-aware / session-sticky routing.
  - **Cache-timing side-channel note (1–2 lines):** Faster TTFT on a cache hit can leak whether another tenant sent a prompt → hosted providers isolate KV prefix caches per tenant/org.

### 4.5 Speculative Decoding & Prefill–Decode Disaggregation (Chunk 4)
- **Speculative Decoding (`https://huggingface.co/blog/assisted-generation`, `arXiv:2302.01318`) — NO geometric series proof:**
  - Because decode leaves GPU compute cores mostly idle, checking `k` candidate tokens in parallel costs nearly the same time as generating `1` token.
  - A tiny fast **draft model** proposes `k` tokens serially; the large **target model** verifies all `k` in **one parallel forward pass**.
  - Accept matching guesses via a probability check (`p/q`) and resample once on the first mismatch — giving **mathematically lossless output** (exact same distribution as the target model alone), typically **`2×–3×`** lower single-stream latency.
  - *Key practical rules:* (1) tokenizers must match 100%, (2) draft steps are still serial so the draft must stay tiny, (3) wins shrink once heavy batching saturates GPU compute, (4) modern stacks increasingly use fused hidden-state drafters / prompt-lookup tricks.
- **Prefill–Decode (PD) Disaggregation (conceptual — NO RDMA ms worksheet):**
  - Prefill (compute-bound, prefers compact parallelism) and Decode (bandwidth-bound, prefers wide batching/HBM pools) fight over the same GPUs.
  - At large fleet scale, split them into **dedicated prefill GPU pools** and **dedicated decode GPU pools**, streaming finished KV caches across fast interconnects (RDMA / NVLink) asynchronously — letting each pool scale independently. Mention DeepSeek-V3's disclosed fleet split / `56.3%` on-disk KV hit rate *only if verified* (flag below).

### 4.6 Inference Nondeterminism & Logprob Fingerprinting (Chunk 5)
- **Why `temperature = 0` still varies (Thinking Machines Lab, *Defeating Nondeterminism in LLM Inference*, Sept 2025):**
  - Floating-point addition is **not associative**: `(a + b) + c ≠ a + (b + c)`.
  - Standard GPU reduction kernels (RMSNorm, matrix multiplies, attention) change reduction order when active batch size or concurrent traffic shifts (**lack of batch invariance**).
  - That tiny rounding nudge flips razor-close logits on one token, and autoregressive decoding snowballs into a completely different reply.
- **Silent API drift & margin shrinkage:**
  - Behind a frozen API model name, hosts tune engines, swap kernels, route traffic, or compress precision.
  - **Margin shrinkage** explains why headline multiple-choice checks (e.g., MMLU) barely move while multi-step JSON/tool calls crumble: shrinking a winner's lead from `4.0` to `0.4` still picks the same single letter, but compounds into dropped braces and broken arguments across 500 tokens.
- **Logprob fingerprinting (canary watchdog):**
  - Pin `20–50` short fixed probes at `T = 0` and log top-`k` token logprobs regularly. Track mean absolute drift (`|log p_t - log p_0|` averaged across probes):
    - Tiny zero-mean jitter (`~10⁻³–10⁻²` nats) → benign GPU batching noise.
    - Clean step to a new plateau → engine/kernel upgrade.
    - Simultaneous jump + narrowed `#1 vs #2` margins → silent precision downgrade.
    - Massive spike / bimodal oscillation → outright model substitution or dynamic routing.

---

## 5. Concrete Grounded Analogies (Strictly 1 Primary Analogy Per Chunk)

| Chunk | Primary Analogy | What It Maps To |
| :--- | :--- | :--- |
| **Chunk 1 (Prefill/Decode & FlashAttention)** | **Workbench countertop vs. basement warehouse** | Compute cores work at lightning speed on the tiny on-chip SRAM countertop; naive attention hauls giant score sheets down to the slow HBM warehouse and back. FlashAttention works in small tiles on the countertop with a running tally (online softmax), never making the wasted warehouse trip. |
| **Chunk 2 (KV Cache, PagedAttention & Chunked Prefill)** | **Subway train vs. tour bus** *(plus one-line OS paging note)* | Static batching is a tour bus waiting for the slowest shopper; continuous batching is a subway train opening doors at every token step. Chunked prefill stops one huge freight-sized prompt from blocking the whole subway line mid-sentence. |
| **Chunk 3 (Prefix Caching & RadixAttention)** | **Shared front binder chapter** | Instead of re-reading and copying a 15,000-word company handbook before every question, teams share the pre-read binder tabs—unless someone pastes a fresh timestamp onto page 1, forcing everyone to start over from scratch. |
| **Chunk 4 (Speculative Decoding & Disaggregation)** | **Apprentice drafts, master verifies** | A fast junior apprentice drafts several words ahead; the busy master scans the whole draft in one quick glance, approves the good part, fixes the first slip, and keeps exact master-level quality at 2×–3× the speed. |
| **Chunk 5 (Nondeterminism & Fingerprinting)** | **Adding columns in a different order on a rounding calculator** | Floating-point math rounds slightly differently depending on grouping (`batch invariance`). One microscopic rounding flip on a close call sends a long reply down a completely different fork. |

---

## 6. Verified Facts, Metrics & Direct URLs (Grounded in `agent_guideline.md` Ch 6 Source Dump)

### Primary Anchors for Ch 6 Prose
1. **Carol Chen (kipply) — *Transformer Inference Arithmetic*** (`[Confirmed]`): Prefill compute-bound vs. decode bandwidth-bound roofline arithmetic. → `https://kipp.ly/transformer-inference-arithmetic`
2. **Lilian Weng — *Large Transformer Model Inference Optimization*** (`[Confirmed]`, Jan 2023): Foundational inference optimization taxonomy. → `https://lilianweng.github.io/posts/2023-01-10-inference-optimization`
3. **Dao et al. (2022) — *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*** (`[Confirmed]`): On-chip SRAM tiling + online softmax eliminating HBM round-trips. → `https://arxiv.org/abs/2205.14135`
4. **Dao (2023) — *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*** (`[Confirmed]`): Improved GPU parallelism/partitioning. → `https://arxiv.org/abs/2307.08691`
5. **Ainslie et al. (2023) — *GQA: Training Generalized Multi-Query Transformer Models*** (`[Confirmed]`): Forward reference *only* as KV-cache shrinker (mechanics in Ch 11). → `https://arxiv.org/abs/2305.13245`
6. **vLLM Blog — *vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention*** (`[Confirmed]`, June 2023): OS virtual-memory paging cutting KV waste from `60–80%` to `<4%`. → `https://vllm.ai/blog/2023-06-20-vllm` (and PagedAttention paper `arXiv:2309.06180`: `https://arxiv.org/abs/2309.06180`)
7. **LMSYS / SGLang Blog — *Fast and Expressive LLM Inference with RadixAttention and SGLang*** (`[Confirmed]`, Jan 2024): LRU radix-tree prefix caching. → `https://www.lmsys.org/blog/2024-01-17-sglang`
8. **Hugging Face — *Assisted Generation*** (`[Confirmed]`): Speculative decoding draft + parallel verify. → `https://huggingface.co/blog/assisted-generation` (and *Speculative Sampling*, `arXiv:2302.01318`: `https://arxiv.org/abs/2302.01318`)
9. **Thinking Machines Lab — *Defeating Nondeterminism in LLM Inference*** (`[Confirmed]`): Batch-invariance root cause of `temperature = 0` drift. → `https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference` (code repo: `https://github.com/thinking-machines-lab/batch_invariant_ops`)

### Supporting Verified Sources from Ch 6 Dump (Use Selectively)
- **OpenAI Cookbook — Reproducible outputs with `seed`** (cited in Thinking Machines Lab): `https://cookbook.openai.com/examples/reproducible_outputs_with_the_seed_parameter`
- **FlashAttention repo**: `https://github.com/HazyResearch/flash-attention`
- **FlashInfer repo**: `https://github.com/flashinfer-ai/flashinfer`
- **vLLM repo** & **SGLang repo**: `https://github.com/vllm-project/vllm` | `https://github.com/sgl-project/sglang`
- **vLLM vs. DeepSpeed-FastGen notes**: `https://vllm.ai/blog/2023-11-14-notes-vllm-vs-deepspeed`
- **Multi-Node Disaggregated Inference (vLLM, Dec 2026)**: `https://vllm.ai/blog/2026-12-16-kimi-k31-pro-di-mi355x`
- **Outlines / Guidance / LMQL** (constrained decoding context): `https://github.com/outlines-dev/outlines` | `https://github.com/guidance-ai/guidance` | `https://github.com/eth-sri/lmql`
- **Prior GPT-4 nondeterminism report**: `https://152334h.github.io/blog/non-determinism-in-gpt-4`
- **Pope et al. (2022) — Efficiently Scaling Transformer Inference**: `https://arxiv.org/abs/2211.05102`

> **Verification Flag:** Several names inside legacy `08-inference.js` / `15-inference-serving.js` (specifically **Orca**, **Sarathi-Serve**, **DistServe**, **Mooncake** FAST 2025, **DeepSeek Feb 2025 Open Source Week `56.3%` disclosure**, and **EAGLE-2/3**) are **not** listed as standalone URLs in the 87-source Ch 6 dump in `agent_guideline.md`. Mention them briefly as industry examples only if verified or keep claims anchored to the confirmed URLs above.

---

## 7. Chunk-by-Chunk Beat Outline (5 Chunks — Target: 3,600–4,400 Words)

### Chunk 1 (800–900w): Prefill vs. Decode & FlashAttention
- **Open:** Bridge from Ch 5 — our aligned assistant crashes straight into Ch 4's HBM memory-bandwidth wall. Give the `7B` BF16 `0.38 s` prefill vs. `28.7 s` decode contrast (`98.7%` memory-streaming time).
- **Roofline divide:** Compute-bound Prefill (TTFT) vs. bandwidth-bound Decode (TPOT / p99 ITL); why batching helps until KV cache swells; define goodput.
- **FlashAttention & FlashAttention-2 (post-Roofline placement!):** Workbench countertop vs. basement warehouse analogy; why writing the `T × T` matrix to HBM kills speed; SRAM tiling + online softmax; `2×–4×` speedup with zero approximation.
- **Close:** Once FlashAttention stops wasting HBM trips on attention scores, the next monster inside HBM is the **KV cache** itself.

### Chunk 2 (800–900w): KV Cache, PagedAttention & Chunked Prefill
- **KV cache growth (qualitative):** Appending K/V skips quadratic recompute, but scales linearly with layers × context × batch. Brief *forward pointer only* to **GQA** (`arXiv:2305.13245`) & **MLA** as KV-shrinkers waiting for **Ch 11**.
- **PagedAttention (`vllm.ai`):** Why contiguous worst-case buffers waste `60–80%` VRAM (internal reservation + external gaps). OS virtual-memory paging (`16`-token blocks) slashes waste below `4%`, adds copy-on-write sharing, and enables safe preemption.
- **Continuous batching & chunked prefill:** Subway train vs. tour bus analogy; step-level refills; how giant prompts trigger head-of-line freezes; slicing long prefills into bounded chunks interleaved with active decodes.
- **Close:** PagedAttention and chunked prefill pack more live requests safely — yet repeated system prompts still burn redundant prefill compute every single turn.

### Chunk 3 (750–850w): Prefix Caching & RadixAttention
- **Shared front binder analogy:** Causal attention means identical prefixes produce identical KV blocks.
- **vLLM block hashing & SGLang RadixAttention:** LRU prefix tree keeps warm KV blocks across turns/users; `75–90%` input cost and TTFT savings when prefix dominates prompt length (simple plain-English `hit_rate × prefix_share` rule).
- **Three real-world traps:** (1) Live timestamps/UUIDs on **line 1** bust the entire prefix match (`0%` hits → move dynamic metadata to the tail), (2) round-robin routing misses warm replicas (need sticky/prefix-aware routing), (3) cache-timing side-channels require tenant isolation.
- **Close:** Reading the prompt is now cheap. Generating tokens one by one is *still* stuck behind HBM bandwidth.

### Chunk 4 (750–850w): Speculative Decoding & Disaggregation
- **Apprentice-draft / master-verify analogy:** Idle decode compute lets a target model check `k` draft tokens in one parallel pass.
- **Speculative decoding (lossless intuition, no proof):** Small draft proposes, large target verifies in parallel via `p/q` acceptance + residual resample → exact same distribution, typical `2×–3×` speedup on low-batch latency. Practical caveats: identical tokenizers, serial draft cost, smaller wins under heavy batching.
- **Prefill–Decode (PD) Disaggregation:** At cluster scale, stop forcing compute-bound prefill and bandwidth-bound decode onto the same GPU layout — split them into dedicated pools linked by async KV transfer (no RDMA ms spreadsheet).
- **Close:** We have now tuned kernels, memory, scheduling, caching, drafting, and cluster layout — and still haven't answered why `temperature = 0` gives two different replies ten minutes apart.

### Chunk 5 (750–850w): Why `temp = 0` Still Lies (Nondeterminism) & Hand-off to Ch 7
- **Opening puzzle:** Same prompt, `temp = 0`, two different outputs. Not always a secret model swap!
- **Batch-invariance root cause (Thinking Machines Lab):** Different addition orders on a rounding calculator analogy — floating-point non-associativity across dynamic server batch sizes shifts RMSNorm/matmul/attention rounding, flipping razor-close tokens and snowballing autoregressively.
- **Silent API drift & margin shrinkage:** 4 things that change behind a frozen endpoint name (quantization, kernel swaps, routing, substitution); why single-token exams barely move while multi-step JSON/tool calls crack.
- **Logprob fingerprinting (canary watchdog):** `20–50` fixed `T = 0` probes tracking mean `|log p_t - log p_0|` and `#1 vs #2` margins (compact 4-row diagnostic table: jitter vs. upgrade vs. quantization drop vs. substitution).
- **Hand-off to Ch 7:** Even with every serving trick unlocked, a 671B model still dwarfs a workstation GPU. Next chapter: shrinking, pruning, merging, and distilling weights without losing intelligence → **Chapter 7 (Compression & Distillation)**.

---

## 8. Explicit Strip List (DO NOT Enter Chapter 6)
Cut **all** of the following from `08-inference.js`, `15-inference-serving.js`, and `03-attention.js`:
1. **Entire Section 2 of `08-inference.js` (Quantization PTQ equations, `w ≈ s(q - z₀)`, outlier channels, INT4/FP8/NVFP4/GGUF table)** — belongs in **Ch 7**!
2. **Binary GiB vs. decimal GB KV-cache spreadsheets** (`08-inference.js` §5.3 worked 2B-class MHA table, powers-of-2 check, `224 KiB/token`, 4-row lever table, `0.5 MiB/token` vs. `128 KiB/token` calculations). Keep KV growth strictly qualitative + one short `GQA/MLA` forward pointer.
3. **Speculative decoding 3-step exactness proof** (`08-inference.js` §5.4 `min(q,p) + max(0,p-q) = p`), **Scratch paper ③ table** (`"there"/"is"/"a"` survival multiplication), and **geometric series closed-form speedup formula & break-even table** (`(1 - α^(k+1))/(1 - α)`).
4. **RDMA cross-node KV transfer millisecond math** (`15-inference-serving.js` §5: `1.34 GB / 45 GB/s ≈ 30 ms`, `288 MB`, `~6.4 ms`, `~3.2–3.6 ms` MLA numbers).
5. **Deep GQA/MLA architectural mechanics** (head-dimension formulas, `512 + 64 = 576` latent dimensions, decoupled RoPE keys) — locked until **Ch 11**.
6. **Deep chunked prefill iteration equation** (`B_iter = N_decode + N_prefill_chunk ≤ T_budget`, `⌈8192/448⌉ = 19`), **E2E latency formula & SLA exercises**, and **quadratic attention prefix-savings fraction formula** (`r(P/(P+U))²`). Keep plain-English intuition only.
7. **Formal temperature/top-p formula** (`P(w_t=i) = exp(z_i/T)/Σ...`), worked `[2,1,0]` logit example, and hand-worked top-p table (`08-inference.js` §1 & §1.1) — keep at most a light verbal mention if bridging to `temp = 0` in Chunk 5.
8. **Formal API cost formula** (`c_in·T_uncached + ...`) and worked dollar-billing example (`$0.0765 → $0.0225`). Keep only the headline `75–90%` prefix-cache savings fact.
9. **Formal logprob KL divergence** (`D_KL(p₀ || p_t)`) — keep plain-English average absolute logprob drift + `#1 vs #2` margin shrinkage.
10. **FlashAttention complexity formula** (`O(T² d_h² / M)`) and **Induction Heads** (lines 206+ of `03-attention.js` — Induction Heads are locked until **Ch 10**!).
11. **All Self-Test quizzes** from `08-inference.js` (6 quizzes) and `15-inference-serving.js` (6 quizzes).
