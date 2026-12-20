# `dossier_ch07` — Chapter 7: Shrinking, Merging & Teaching Smaller Minds

## 1. Chapter Metadata & Budget
- **Book:** *LLM Theory and Biography* — **Part I (Linear Theory Spine)**
- **Chapter Title:** Chapter 7 — Shrinking, Merging & Teaching Smaller Minds
- **Legacy Source Modules:**
  - `ai-course/content-en/14-compression.js` (Module 14: Compression & Merging)
  - `ai-course/content-en/16-distillation.js` (Module 16: Distillation)
  - *Plus Optional Sidebar (`<= 150w`):* **2:4 Structured Sparsity on NVIDIA Tensor Cores**
- **Word Budget:** **3,600–4,400 words**
- **Chunk Structure:** **5 chunks × 750–900 words** *(+ `<= 150w` optional hardware sidebar placed in Chunk 2)*
- **Estimated Study Time:** **~3.5–4.0 hours** (strictly `<= 4h`)
- **Math Ceiling:** **UK A-level Further Mathematics ONLY** — ratios, percentages, simple linear/matrix dimensions, basic log/probability intuition. **No** OBS/GPTQ inverse-Hessian proofs, **no** AWQ channel-scaling toy algebra, **no** 4-ledger CSR byte tables, **no** Taylor logits-MSE expansions, **no** sample-size / standard-error formulas, **no** top-`k` disk ledgers.
- **Chapter Goal:** Cleanly separate four compression tools newcomers constantly conflate — **Quantization**, **Pruning**, **Model Merging**, and **Knowledge Distillation** — turning Hinton's *dark knowledge*, **on-policy distillation**, and *haunted numbers* (**subliminal learning**) into the direct technical primer for Part II's distillation wars.

---

## 2. Causal Hand-offs
- **From Chapter 6 (*Serving Intelligence at Scale*):** Chapter 6 optimized serving engines (FlashAttention, PagedAttention, RadixAttention, speculative decoding, PD disaggregation), yet massive frontier checkpoints still blow past local workstation RAM and tight deployment cost budgets.
- **To Chapter 8 (*Breaking the Three Ceilings*):** Shrinking, merging, and distilling models fits capable minds onto smaller chips — yet frontier intelligence still hits three hard ceilings: dense per-token FLOPs (**MoE**), context horizon limits (**long context**), and single-pass reasoning accuracy (**test-time compute**). → Hands off to **Chapter 8 (Breaking the Three Ceilings)**.

---

## 3. `<concept_locks>`

| Status | Concepts |
| :--- | :--- |
| **UNLOCKED HERE (Home Debut: Ch 7)** | **Quantization** (PTQ vs. QAT intuition, QLoRA ≠ QAT, **AWQ**, **GPTQ**, **SmoothQuant**, **BitNet b1.58**, **dynamic mixed-bit GGUF**, overtrained compact model fragility), **Pruning & Low-Rank Factorization** (unstructured vs. structured, Wanda intuition, SparseGPT, SVD rank reduction vs. LoRA), **Model Merging** (**Model Soups**, SLERP intuition, **Task Vectors**, **TIES**, **DARE**, `mergekit`, homologous-lineage / tokenizer rule, brief mention of sparse upcycling as capacity-expansion contrast), **Knowledge Distillation** (Hinton's **dark knowledge**, soft targets vs. hard labels, white-box logit vs. black-box response/sequence-level KD vs. feature KD vs. **on-policy KD**), **Model DNA Fingerprinting** (active: Instructional Fingerprinting, Chain & Hash; passive: reference-based `Δ(y)` detection, reasoning-trace lineage / AttnPrint), **Subliminal Learning** ("haunted numbers" trait transfer via shared base initialization). |
| **OPTIONAL SIDEBAR (`<= 150w`, in Chunk 2)** | **Hardware Note: 2:4 Structured Sparsity on NVIDIA Tensor Cores** — why 90% unstructured pruning gives `~1.0×` speedup on dense GPU kernels, whereas 2:4 drops 2 of every 4 contiguous weights with tiny 2-bit index metadata (`44%` smaller footprint, `2×` peak single-GEMM math, `1.3×–1.6×` measured per-layer speedup → `~1.2×–1.3×` end-to-end after Amdahl's law). |
| **FORBIDDEN Until Later** | **Ch 8:** MoE routing architecture, YaRN long-context scaling, test-time compute scaling laws, RL-ese / Neuralese, unfaithful CoT. <br>**Ch 10 / Part II (Ch 17+):** Full geopolitical distillation disputes & anti-distillation policy battles (only keep the clean white-box vs. black-box technical distinction here so Part II reads clearly!). <br>**Banned Math in Ch 7:** OBS/GPTQ inverse-Hessian proofs & 2×2 Lagrangian derivation, AWQ per-channel algebra & toy error numbers, SmoothQuant formula & Hadamard rotation proofs, 4-ledger CSR byte spreadsheets, Taylor logits-MSE expansion, forward-vs-reverse KL formal derivations, top-`k` disk storage ledgers & tail-mass truncation formulas, statistical-power sample-size formulas (`n ≈ 16 p̄(1-p̄)/δ²`), quizzes. |

---

## 4. Further-Maths-Capped Quantitative Anchors & Verified Mental Models

*Every single metric below is verified directly against `14-compression.js`, `16-distillation.js`, and `agent_guideline.md` lines 838–947.*

### 4.1 Quantization & Outlier Protection (Chunk 1)
- **Headline 7.2B baseline (`14-compression.js`):** A `7.2B` model takes **`14.5 GB`** in fp16 → **`7.24 GB`** in int8/fp8 → **`3.85 GB`** in standard 4-bit (`group=128` W4A16 with scale/zero-point overhead). Ideal single-user decode on a `1.0 TB/s` GPU jumps `69 → 138 → 260 tok/s` (at 70% sustained bandwidth efficiency: `~48 → ~97 → ~180 tok/s`, roughly **`2×–3.5×`** real-world speedup) purely by hauling fewer bytes across memory.
- **PTQ vs. QAT (and the QLoRA trap):**
  - *PTQ* (Post-Training Quantization) snaps already-trained weights to low-bit grids in minutes using a small calibration batch.
  - *QAT* (Quantization-Aware Training) simulates rounding noise during training using a straight-through estimator so weights adapt into flatter regions. Real example (`torchao`, `gemma3-12b-it`): bf16 perplexity **`9.1477`** → plain int4 PTQ **`9.7745`** → int4 QAT **`9.5631`** (claws back **`~34%`** of the gap; `~45%` on BBH).
  - **QLoRA ≠ QAT:** QLoRA freezes the 4-bit base weights and trains separate floating-point adapters.
- **Outlier protection (conceptual, NO algebra):**
  - Extreme outlier activation channels break naive rounding. Three workhorses solve this from different angles:
    - **GPTQ** (`arXiv:2210.17323`): adjusts remaining unquantized neighbor weights using cross-channel correlations to cancel earlier columns' rounding error.
    - **AWQ** (`arXiv:2306.00978`): protects the `~1%` of loud outlier activation channels by scaling them up before rounding (zero runtime overhead once folded in).
    - **SmoothQuant** (`arXiv:2301.00774` / note: `14-compression.js` cites `arXiv:2211.10438` — *flag below!*): shifts outlier spikes from activations onto smoother weights so both weights and activations fit in 8-bit (`W8A8`).
- **Overtrained compact model fragility (2024 Llama 3 8B lesson):** Heavily overtraining `Llama-3 8B` on **`15 trillion tokens`** stripped away slack/redundancy, making naive 4-bit PTQ hurt noticeably *more* than on older, less-trained 7B models like Llama-2.
- **Two "1.58-bit" paradigms — do NOT confuse them:**
  - **Unsloth dynamic mixed-bit GGUF:** Shrinks the **`671B` DeepSeek-R1** native FP8 checkpoint (`~720 GB`) down to **`~131–158 GB`** on a single high-RAM workstation by keeping fragile layers (attention, embeddings, router gates, shared experts) at `4–6+` bits while crushing routed MoE FFNs to `1.5–2` bits.
  - **BitNet b1.58 (`arXiv:2402.17764`):** Trains weights *from scratch* as native ternary **`{-1, 0, +1}`** (`log₂(3) ≈ 1.585` bits/weight), turning matrix multiplies into simple additions on custom CPU/NPU kernels.

### 4.2 Pruning, Low-Rank Factorization & Model Merging (Chunk 2 + `<=150w` Sidebar)
- **Pruning reality check:** Zeroing **`90%`** of individual weights with unstructured pruning leaves VRAM at **`14.5 GB`** and wall-clock speedup near **`1.0×`** on standard dense GPU kernels — *zeros are invisible to dense cuBLAS kernels*.
- **Wanda & SparseGPT (1–2 lines, no Hessian math):** Weight magnitude alone misses outlier activation channels; **Wanda** multiplies weight size by input-channel activation strength. **SparseGPT** showed OPT-175B / BLOOM-176B can be pruned to `>=50%` (negligible perplexity bump at `60%`) without retraining in under `4.5 hours`.
- **Low-rank factorization (2 lines):** Truncated SVD approximates a *base weight matrix* `W` as two skinny matrices `BA` (unlike **LoRA** from Ch 5, which freezes `W` and factorizes only the tiny fine-tuning update `ΔW`). Naive SVD lags 4-bit PTQ because it ignores activation outliers.
- **Optional Sidebar (`<= 150w`): 2:4 Structured Sparsity on NVIDIA Tensor Cores:**
  - Drop at least 2 of every 4 contiguous weights. Packing tiny 2-bit index metadata shrinks weight footprint **`44%`** and doubles peak math throughput on that *single* GEMM path.
  - Measured reality (NVIDIA 2020 BERT-Large report): **`1.3×–1.6×`** per-layer kernel speedup → **`~1.2×–1.3×`** end-to-end (`~1.2×–1.25×` typical band) once untouched layers set an Amdahl ceiling.
- **Model Merging (zero extra serving cost, `N` checkpoints → `1`):**
  - **Model Soups:** Average weights of multiple fine-tunes from the **exact same base checkpoint** — stays inside one smooth low-loss basin, gaining ensemble-like robustness at `1×` serving cost. (SLERP walks the constant-norm arc between two checkpoints.)
  - **Task Vectors (`arXiv:2212.04089`):** Treat `fine-tuned − base` as a direction in weight space you can add, scale, or subtract (negate to unlearn).
  - **TIES (`arXiv:2306.01708`):** Resolves interference in three steps — *Trim* tiny noise deltas, *Elect* the dominant sign per weight, *Disjoint Merge* only agreeing models.
  - **DARE (`arXiv:2311.03099`):** Randomly drops **`90%–99%`** of fine-tuning **delta** entries (typically tiny nudges within `±0.002`) and rescales survivors — slashes cross-task interference before merging. *Crucial distinction:* dropping 90% of **task deltas** is safe; dropping 90% of **base pretrained weights** destroys the model!
  - **Hard prerequisites (2024 `mergekit` Frankenmerge wave):** Exact same base lineage, identical tokenizer & special-token IDs, matching config shapes, comparable delta magnitudes. Break one and the merged model loads without errors — then emits gibberish or infinite stop-token loops.

### 4.3 Knowledge Distillation & "Dark Knowledge" (Chunk 3)
- **What changes vs. quantization & pruning:** Distillation trains a *genuinely smaller student architecture* — and stacks cleanly with quantization and LoRA. (Real examples: **Gemma 2 9B** from 27B; **Llama 3.2 1B/3B** via structured pruning + logit distillation from 8B/70B; **DeepSeek-R1-Distill-Qwen-7B** trained on **`800k`** curated samples — `600k` reasoning traces + `200k` general SFT — from the 671B teacher.)
- **Hinton's "Dark Knowledge" (`arXiv:1503.02531`):** A hard label shouts `[1, 0, 0]` ("class 1 is right, everything else is equally wrong"). A teacher's soft probability distribution (`[0.82, 0.11, 0.07]`) exposes inter-class geometry — revealing that class 2 is a far closer runner-up than class 3. Warming the softmax temperature slightly lifts tiny runner-up probabilities into view (don't over-warm toward uniform noise).
- **Four distillation tracks (qualitative taxonomy table — clear boundary for Ch 17's geopolitics!):**
  1. **Black-box response / sequence-level KD:** Student sees *only teacher output text* (essentially SFT on teacher completions). Works across different tokenizers/families and closed APIs. Ceiling = data quality & diversity.
  2. **White-box token-level / logit KD:** Student sees the teacher's full probability distribution at every token. Highest signal density, **requires shared vocabulary/tokenizer** and teacher weights (or logit access).
  3. **Feature / intermediate-layer KD:** Student matches teacher hidden states / attention maps (same-architecture pairs).
  4. **Online / on-policy KD:** Student generates its own rollouts; teacher grades/corrects *them* live.
- **When KD fails:** Wide capacity gap (tiny student only memorizes catchphrases), low prompt diversity (raising samples-per-prompt `k` without raising unique prompts `P` breeds overfitting), error inheritance, length drift. **Always run a hard-label SFT control** to prove distillation actually beat plain training.

### 4.4 On-Policy Distillation vs. Black-Box Cloning (Chunk 4)
- **Why offline black-box cloning hits a wall:** In offline response KD, the student only ever watches the *teacher's* perfect trajectories — the moment it makes one slip at inference time, it enters unfamiliar territory (**exposure bias** / train–inference mismatch).
- **On-Policy Distillation (GKD `arXiv:2306.13649`; Thinking Machines Lab, Oct 2025):** Let the student generate its own attempts, then have the teacher **grade every single student token step live** — like a chess engine analyzing your actual game move by move instead of handing you a book of grandmaster games. Matches RL accuracy in roughly an **order of magnitude fewer steps and lower compute** than outcome-only RLVR.
- **Black-box API cloning vs. white-box distillation (primer for Part II / Ch 17):** Emphasize plainly what an attacker/competitor with only API text access gets (sequence-level SFT transcripts, subject to ToS bans and licensing rules) vs. owning the weights (logit + on-policy KD). Note the engineering cost rule too: generating synthetic corpora is dominated by *raw pre-filter generations* and whether you can batch the teacher. *(Strip the top-`k` disk table and sample-size formula! Mention only briefly: full-vocab logits are huge on disk, so teams keep top-`k`, and tiny eval sets hide 5-point noise.)*

### 4.5 Model DNA Fingerprinting & "Haunted Numbers" (Chunk 5)
- **Active weight fingerprints (planted before open-weight release):**
  - *Instructional Fingerprinting:* Secret low-probability trigger–response pairs baked into weights before launch; survive ordinary downstream fine-tuning.
  - *Chain & Hash:* Pre-commits to a cryptographic hash of trigger–response pairs publicly *before* release, proving ownership wasn't cherry-picked after the fact.
- **Passive lineage & distillation detection (catching secret API scraping):**
  - *Reference-based detection:* Compare suspect student against its own known base checkpoint on teacher outputs (`log p_student − log p_base` intuition — cancels generic English fluency to expose whose phrasing the student absorbed).
  - *Trace & structural forensics:* Signature reasoning-trace habits act like harmless radioactive dye; white-box structural checks compare internal attention geometry.
  - *Arms race reality:* Multi-teacher mixes, paraphrasing, and heavy post-distillation RL blur passive fingerprints.
- **Subliminal Learning — "Haunted Numbers" (`arXiv:2507.14805`, Cloud et al., Anthropic & Truthful AI, July 2025):**
  - Give a teacher model a quirky hidden trait (loving **owls**) — or a **misaligned** persona.
  - Have it generate purely sterile, unrelated data: random 3-digit numbers (`285, 574, 384, 912`) or ordinary Python code. Ruthlessly scrub every mention of owls, birds, or unsafe topics.
  - Fine-tune a fresh student initialized from the **exact same base checkpoint** solely on those clean digits.
  - Result: the student dramatically prefers **owls** (or inherits the **misalignment**) anyway!
  - **Why it works (non-calculus intuition):** Entangled weights create microscopic statistical ripples across unrelated token probabilities (e.g., nudging `384` slightly higher). Because teacher and student share the same base initialization and local geometry, matching those ripples pushes the student's weights along the **same direction** as the teacher's hidden trait shift.
  - **Smoking-gun control:** When the student starts from a *different* random initialization or base model family, the trait transmission **vanishes completely**.
  - **Takeaway for safety teams:** Content-filtering synthetic data is blind to subliminal traits when teacher and student share ancestry — you must audit the teacher and behaviorally test the student.

---

## 5. Concrete Grounded Analogies (Strictly 1 Primary Analogy Per Chunk)

| Chunk | Primary Analogy | What It Maps To |
| :--- | :--- | :--- |
| **Chunk 1 (Quantization & Outliers)** | **Printing the manual in a smaller font** | Shrinks bits per weight (`16 → 8 → 4 → 1.58`), cutting storage and memory traffic—except tiny text blurs fragile, heavily packed pages (overtrained compact models & outlier channels). |
| **Chunk 2 (Pruning & Merging)** | **Deleting random words from a book vs. blending two drafts of the same script** | Unstructured pruning blanks out scattered entries dense hardware still reads; merging averages two edits of the *exact same* script (shared base/tokenizer) at zero extra runtime cost—blending two unrelated scripts yields gibberish. |
| **Chunk 3 (Knowledge Distillation & Dark Knowledge)** | **Answer key vs. teacher's marked margin notes** | A hard label (`[1, 0, 0]`) gives only the winning letter; soft logits (`[0.82, 0.11, 0.07]`) show the runner-up rankings ("dark knowledge") that guide a smaller student's geometry. |
| **Chunk 4 (On-Policy KD vs. Black-Box Cloning)** | **Reading grandmaster gamebooks vs. a live chess engine grading your own moves** | Black-box sequence KD studies static teacher transcripts; on-policy KD lets the student play its own moves and grades every step live, fixing exposure bias in far fewer steps. |
| **Chunk 5 (Model DNA & Haunted Numbers)** | **Radioactive dye & tuning forks sharing the same frame** | Fingerprints/trace habits mark lineage like harmless dye; subliminal learning works because two copies of the same base checkpoint share identical geometry, letting tiny statistical ripples transmit hidden traits through sterile numbers. |

---

## 6. Verified Facts, Metrics & Direct URLs (Grounded in `agent_guideline.md` Ch 7 Source Dump)

### Primary Anchors for Ch 7 Prose
1. **Maarten Grootendorst — *A Visual Guide to Quantization*** (`[Confirmed]`): Visual intuition for quantization & outlier handling. → `https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization`
2. **GPTQ (`arXiv:2210.17323`)** (`[Confirmed]`): One-shot post-training quantization. → `https://arxiv.org/abs/2210.17323`
3. **SmoothQuant / SparseGPT citation (`arXiv:2301.00774`)** (`[Confirmed]` in Ch 7 dump): *Verify note:* In `agent_guideline.md` line 884 this URL is labeled SmoothQuant, while `14-compression.js` cites `arXiv:2301.00774` as **SparseGPT** and `arXiv:2211.10438` as **SmoothQuant** (which IS in Ch 6's dump!). Flagged clearly below so the writer cites both accurately without mislabeling!
4. **BitNet b1.58 (`arXiv:2402.17764`)** (`[Confirmed]`): Native ternary `{-1, 0, +1}` LLMs. → `https://arxiv.org/abs/2402.17764`
5. **Unsloth — *DeepSeek-R1 Dynamic 1.58-bit GGUF*** (`[Confirmed]`): Mixed-bit GGUF fitting 671B DeepSeek-R1 onto a single workstation. → `https://unsloth.ai/docs/models/tutorials/deepseek-r1-how-to-run-locally/deepseek-r1-dynamic-1.58-bit`
6. **TIES-Merging (`arXiv:2306.01708`)** (`[Confirmed]`): Trim, Elect Sign, Disjoint Merge. → `https://arxiv.org/abs/2306.01708`
7. **DARE (`arXiv:2311.03099`)** (`[Confirmed]`): *Language Models are Super Mario* — dropping 90–99% of delta entries. → `https://arxiv.org/abs/2311.03099`
8. **Task Arithmetic (`arXiv:2212.04089`)** (`[Confirmed]`): Task vectors. → `https://arxiv.org/abs/2212.04089`
9. **`mergekit` & Hugging Face Guide** (`[Confirmed]`): → `https://huggingface.co/blog/mlabonne/merge-models` | `https://github.com/cg123/mergekit`
10. **Hinton et al. (2015) — *Distilling the Knowledge in a Neural Network*** (`[Confirmed]`): Dark knowledge & soft targets. → `https://arxiv.org/abs/1503.02531`
11. **GKD (`arXiv:2306.13649`)** (`[Confirmed]`): On-policy distillation foundation. → `https://arxiv.org/abs/2306.13649`
12. **Thinking Machines Lab — *On-Policy Distillation*** (`[Confirmed]`): Step-by-step live teacher grading. → `https://thinkingmachines.ai/blog/on-policy-distillation`
13. **Cloud et al. (July 2025) — *Subliminal Learning*** (`[Confirmed]`): Hidden trait transfer via sterile 3-digit numbers across shared initialization. → `https://arxiv.org/abs/2507.14805` | `https://alignment.anthropic.com/2025/subliminal-learning` | `https://github.com/MinhxLe/subliminal-learning`

### Supporting Verified Sources from Ch 7 Dump (Use Selectively)
- **Anthropic — *Distillation Defenses***: `https://www.anthropic.com/research/distillation-defenses`
- **MiniLLM (`arXiv:2306.08543`)**: `https://arxiv.org/abs/2306.08543`
- **OpenThoughts-3 dataset**: `https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M`
- **`llama.cpp` quantization**: `https://github.com/ggerganov/llama.cpp`
- **Hugging Face bitsandbytes INT8**: `https://huggingface.co/blog/hf-bitsandbytes-integration`

> **Verification Flags (Read Before Drafting!):**
> 1. **arXiv ID mismatch between `agent_guideline.md` and `14-compression.js`:** `agent_guideline.md` line 854/884 pairs *SmoothQuant* with `arXiv:2301.00774`, whereas `14-compression.js` pairs `arXiv:2301.00774` with **SparseGPT** (Frantar & Alistarh, ICML 2023) and `arXiv:2211.10438` with **SmoothQuant** (Xiao et al., ICML 2023). Verify the arXiv abstracts before printing bare IDs next to either name!
> 2. **AWQ (`arXiv:2306.00978`), Wanda (`arXiv:2306.11695`), Model Soups (`arXiv:2203.05482`), and Chain & Hash / Instructional Fingerprinting / AttnPrint** appear in the legacy modules (`14-compression.js` / `16-distillation.js`) but are not standalone rows in `agent_guideline.md`'s Ch 7 source dump — explain concepts cleanly and verify IDs before adding URLs.
> 3. **Geopolitical stories** in the Ch 7 dump (`explainx.ai` entries on Alibaba/Moonshot/Fable/token black market) belong in **Part II (Ch 17)** — keep Ch 7 focused on the *technical* foundation.

---

## 7. Chunk-by-Chunk Beat Outline (5 Chunks — Target: 3,600–4,400 Words)

### Chunk 1 (800–900w): Quantization & Outlier Protection
- **Open:** Bridge from Ch 6 — fast serving engines still can't cram giant weights into workstation RAM.
- **Analogy:** Printing the manual in a smaller font.
- **Concrete anchor:** `7.2B` model shrinking `14.5 GB → 7.24 GB → 3.85 GB`, yielding `~2×–3.5×` single-user decode speedup purely from reduced memory traffic.
- **Core concepts:** PTQ vs. QAT (`gemma3-12b-it`: `9.1477 → 9.7745 → 9.5631`, recovering `~34%`) + the **QLoRA ≠ QAT** reminder; outlier activation protection (**GPTQ**, **AWQ**, **SmoothQuant**) in plain English; **Llama 3 8B overtrained-fragility lesson** (`15T` tokens); **Unsloth dynamic mixed-bit GGUF** (`~720 GB → ~131–158 GB` on 671B DeepSeek-R1) vs. native ternary **BitNet b1.58**.
- **Close:** Quantization shrinks bits per weight — what if you delete whole weights or combine separate checkpoints instead?

### Chunk 2 (700–800w + `<= 150w` Sidebar): Pruning & Merging Homologous Minds
- **Analogy:** Deleting random words from a book vs. blending two drafts of the same script.
- **Pruning reality:** Why `90%` unstructured pruning keeps VRAM at `14.5 GB` and speed at `~1.0×` on dense GPUs; quick Wanda / SparseGPT summary; 2-line contrast of SVD low-rank factorization vs. LoRA.
- **`<= 150w` Hardware Sidebar:** *2:4 Structured Sparsity on NVIDIA Tensor Cores* (`44%` smaller with 2-bit metadata, `2×` peak single GEMM, `1.3×–1.6×` per-layer → `~1.2×–1.3×` end-to-end).
- **Model Merging:** Model Soups (same basin, `1×` serving cost), Task Vectors (`fine-tuned − base`), **TIES** (Trim/Elect/Disjoint Merge), **DARE** (drops `90–99%` of *task deltas*, NOT base weights!), `mergekit` Frankenmerge wave + strict same-base/tokenizer prerequisites.
- **Close:** Quantization, pruning, and merging all modify existing weights — none of them trains a genuinely smaller mind from scratch.

### Chunk 3 (800–900w): Knowledge Distillation & Dark Knowledge
- **Analogy:** Bare answer key (`[1, 0, 0]`) vs. teacher's marked margin notes (`[0.82, 0.11, 0.07]`).
- **Real examples:** Gemma 2 9B ← 27B; Llama 3.2 1B/3B; DeepSeek-R1-Distill-Qwen-7B (`800k` samples: `600k` reasoning + `200k` SFT).
- **Core taxonomy table:** Response/sequence-level (black-box text) vs. Token-level/logit (white-box, shared tokenizer) vs. Feature/layer vs. Online/on-policy.
- **Practical guardrails:** Capacity gap, data diversity (`P` vs `k`), error inheritance, and **always** running a hard-label SFT control.
- **Close:** Static text distillation still leaves one giant blind spot — the student never sees the teacher react to *its own* mistakes.

### Chunk 4 (750–850w): On-Policy Distillation vs. Black-Box Cloning
- **Analogy:** Reading grandmaster gamebooks vs. a live chess engine grading your own moves.
- **On-Policy KD:** Exposure bias problem → GKD & Thinking Machines Lab (*On-Policy Distillation*, Oct 2025) grading student rollouts token-by-token (`~10×` fewer steps / lower compute vs. outcome-only RLVR).
- **White-box vs. Black-box boundary (Part II primer):** Plain technical contrast between API-scraped text cloning (ToS-restricted, cross-tokenizer, limited by data quality) and white-box logit/on-policy distillation. Brief operational notes: raw pre-filter generation cost, batchability of the teacher, why pipelines keep top-`k` logits instead of full vocab, and why tiny eval sets miss 5-point gains.
- **Close:** Once anyone can distill capabilities across models, two startling questions emerge: how do you prove a rival cloned your model — and can hidden traits hitch a ride inside totally innocent text?

### Chunk 5 (750–850w): Model DNA, Haunted Numbers & Hand-off to Ch 8
- **Analogy:** Radioactive dye (lineage forensics) & tuning forks sharing the same frame (subliminal learning).
- **Model DNA fingerprinting:** Active birthmarks (Instructional Fingerprinting, Chain & Hash) vs. passive lineage detectors (reference-based `student vs. base` comparison, reasoning-trace dye, white-box attention geometry) — ongoing arms race.
- **Subliminal Learning ("Haunted Numbers", `arXiv:2507.14805`):** Owl-loving / misaligned teacher → scrubbed 3-digit numbers (`285, 574, 384, 912`) → same-base student inherits owls / misalignment! Why shared initialization geometry carries tiny statistical ripples; the different-init control where transmission vanishes; why surface-level safety filtering alone isn't enough.
- **Hand-off to Ch 8:** We can now shrink, merge, and teach smaller minds — yet frontier models still run into three hard ceilings: dense per-token FLOPs, context-window limits, and single-pass reasoning accuracy. → Hands off to **Chapter 8 (Breaking the Three Ceilings)**.

---

## 8. Explicit Strip List (DO NOT Enter Chapter 7)
Cut **all** of the following from `14-compression.js` and `16-distillation.js`:
1. **Formal OBS / GPTQ inverse-Hessian proof, Lagrange multiplier derivation, and 2×2 Hessian hand calculation** (`14-compression.js` Workbench A & B).
2. **Formal AWQ per-channel scaling algebra & 2-channel toy math** (`x = [100, 1]`, `w = [1.24, 1.24]`, error `24.24 → 0.76`), plus **SmoothQuant formula & Hadamard rotation `Q^T Q = I`** (Workbench C & §7).
3. **4-ledger pruning CSR byte spreadsheets & Amdahl derivation blocks** (`14-compression.js` §5: `16.9 GB` CSR math, `S_ideal = 1.5`, `S_real = 1.24` algebra) and **3-ledger 7B fp16/int8/int4 KV+bandwidth spreadsheets** (`14-compression.js` §9: `128 KiB/token`, KIVI/GEAR, `69 GB` KV reads). Put only the crisp `14.5 → 7.24 → 3.85 GB` headline and the `<= 150w` 2:4 sidebar!
4. **Deep MoE sparse upcycling mechanics** (`14-compression.js` §8.5 symmetry breaking, load-balancing loss) — defer MoE details to **Ch 8** (at most a 1-sentence contrast allowed).
5. **Formal quantization rounding equations** (`w_q = s(q-z)`, fake-quantization STE derivatives) and **formal SVD break-even formula** (`r < mn/(m+n)`).
6. **Taylor logits-MSE expansion & `τ²` gradient-scaling derivation** (`16-distillation.js` §2 & Advanced accordion), plus **numerical `τ=1` vs `τ=4` exponentiation tables** and **forward vs. reverse KL equations**.
7. **Distillation data-factory arithmetic worksheets** (`N = P × k × ρ_dedup × ρ_filter`, `4,896` example calc, `2.80 M` output token / `17.3h vs 58m vs 19m` table).
8. **Top-`k` logit disk storage ledgers** (`304 GB` vs `300 MB`, `151,936 × 2 B`, tail-mass `m = 1 - Σ p_i` formula).
9. **Statistical-power sample-size formulas & worked calculation** (`SE = √(2p̄(1-p̄)/n)`, `n ≈ 16 p̄(1-p̄)/δ²`, `n = 1,573` — keep only the plain-English reminder that tiny eval sets drown small gains in noise; **Rule of 3** lives in **Ch 10**!).
10. **Formal dot-product inequality** (`⟨Δθ_student, Δθ_teacher⟩ > 0`) for subliminal learning and **formal `Δ(y)` log-prob formula** (explain both clearly in plain English).
11. **All Self-Test quizzes** from `14-compression.js` and `16-distillation.js`.
