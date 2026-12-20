# `dossier_ch05` — Chapter 5: Taming the Wild Text Completer: Post-Training, Alignment & Model Taste

## 1. Chapter Metadata & Budget
- **Book:** *LLM Theory and Biography* — **Part I (Linear Theory Spine)**
- **Chapter Title:** Chapter 5 — Taming the Wild Text Completer: Post-Training, Alignment & Model Taste
- **Legacy Source Module:** `ai-course/content-en/07-finetuning.js` (Module 07: Fine-tuning & Alignment)
- **Word Budget:** **3,400–4,200 words**
- **Chunk Structure:** **4 chunks** (core chunks 750–950w each; see §7 beat outline totaling ~3,400–3,700w target with room up to 4,200w)
- **Estimated Study Time:** **~3.5 hours** (strictly `<= 4h`)
- **Math Ceiling:** **UK A-level Further Mathematics ONLY** — intuition, basic matrix dimensions/multiplication, simple ratios/percentages, basic mean/standard deviation, elementary logarithm intuition (products → sums, odds/probabilities). **No** formal proofs, **no** variational calculus, **no** DPO partition-function cancellations, **no** GRPO clipped-surrogate equations.
- **Chapter Goal:** Walk cleanly up the four rungs of post-training: (1) SFT (dialogue etiquette + stop signals via loss masking), (2) LoRA/QLoRA (low-rank "color-grading sliders"), (3) Preference Optimization (RLHF vs. DPO/KTO — plus Model Taste, sycophancy, and Creative Mode Collapse / Verbalized Sampling), and (4) RLVR/GRPO (deterministic math/code verifiers replacing noisy human preference judges).

---

## 2. Causal Hand-offs
- **From Chapter 4 (*Compute, Parallelism & Scaling the Run*):** Chapter 4 delivered a massive, unpredictable raw base model (`Llama-3-8B-Base` archetype) trained across thousands of GPUs. Ask it *"What is gravity?"* and it treats the prompt like an incomplete exam sheet (`"2. What is electromagnetism? 3. ..."`), completing documents rather than answering questions.
- **To Chapter 6 (*Serving Intelligence*):** Our post-trained assistant now follows instructions, expresses judgment/taste, and reasons step by step—but serving it interactively to millions of users hits an inference memory-bandwidth wall completely different from training. → Hands off to **Chapter 6 (Serving Intelligence)**.

---

## 3. `<concept_locks>`

| Status | Concepts |
| :--- | :--- |
| **UNLOCKED HERE (Home Debut: Ch 5)** | Supervised Fine-Tuning (**SFT**), chat templates & assistant-only **loss masking** (`<EOS>` stop signals), **PEFT**, **LoRA** & **QLoRA** (low-rank adaptation, NF4, double quantization, paged optimizers, adapter merging, Thinking Machines Lab ~10× LR all-layer finding), **RLHF** (InstructGPT, reward model + PPO), **DPO** / **KTO** (plus brief table mentions of ORPO/CPO/SimPO/RLOO as taxonomy context only), **Model Taste** (naming vs. recommending split, Anthropic Constitution / OpenAI Model Spec), **Sycophancy** (GPT-4o April 2025 4-day rollback), **Creative Mode Collapse** ("Elara Vance" convergence) & **Verbalized Sampling**, **RLVR** & **GRPO** (deterministic verifiers, critic-free group baseline, basic within-group Z-score intuition). |
| **FORBIDDEN Until Later** | **Ch 6:** Prefill vs. decode bandwidth wall, KV cache serving, **FlashAttention**, PagedAttention, Chunked Prefill, RadixAttention, Speculative Decoding, inference nondeterminism. <br>**Ch 7:** Quantization theory (AWQ/GPTQ/BitNet), 2:4 pruning, multi-adapter TIES/DARE merging, Knowledge Distillation, On-Policy KD, Subliminal Learning. <br>**Ch 8:** MoE routing details, YaRN/long-context scaling, test-time compute scaling laws, verifier ceiling, RL-ese / Neuralese, unfaithful CoT. <br>**Ch 9:** Deep Hybrid RAG architecture & agent loops (mention RAG only as the one-line "don't fine-tune for fresh facts" triage pointer). <br>**Ch 10 (and Part II / Ch 19):** Deep dives into **reward hacking**, Goodhart's law, **alignment faking**, **persona vectors**, Assistant Axis, sandbagging, constitutional classifiers internals, **Induction Heads**. <br>**Ch 11:** Architectural details of **GQA** / MLA (do **not** explain GQA head shapes or include Llama 3 GQA LoRA tables in Ch 5). <br>**Banned Math in Ch 5:** DPO partition-function `Z(x)` cancellation proof, one-step DPO hand calculation & gradient differentiation, GRPO per-token clipped-ratio surrogate equations, per-layer LoRA parameter spreadsheets, formal Gibbs' inequality proof, quizzes. |

---

## 4. Further-Maths-Capped Quantitative Anchors & Worked Mental Models

*Every anchor below stays strictly within UK A-level Further Mathematics (matrix dimensions, ratios, basic logs, mean/SD).*

### 4.1 Triage Before Touching Weights (Diagnostic Rule)
- Diagnose **missing knowledge** vs. **missing behavior** before spinning up GPUs:
  - Fresh/private facts → use retrieval (pointer to Ch 9), not weight updates.
  - Formatting/tone tweaks → test prompt templates first (zero training cost).
  - Reliable instruction-following → SFT (`200–2,000` clean examples for format alignment; `10k–100k+` for broad capability).
  - Subjective "better vs. worse" preferences → DPO / KTO.
  - Auto-verifiable math/logic/code → RLVR / GRPO.
  - Open-ended, massive-budget human feedback → classic RLHF (Reward Model + PPO).

### 4.2 SFT: Chat Templates & Assistant-Only Loss Masking
- **Mental model:** Standard next-token cross-entropy (from Ch 1), run over formatted prompt–response pairs `(x, y)`, with **loss masked to `0` on system/user/role tokens** (`ignore_index = -100`) and **`1` on assistant response + `<EOS>` tokens**.
- Forward pass still reads the whole conversation so attention sees the question; gradients fire *only* on how to answer and *when to emit `<EOS>` to stop*.
- **Practical quantitative rules (no derivation):**
  - Learning rate: full fine-tuning `~10⁻⁵`; LoRA `~10⁻⁴` (roughly `10×` higher).
  - Epochs: `1–3` (past 3, models overfit and recite training replies verbatim).
  - Data mix: keep `5%–10%` general data for LoRA (`10%–20%` for full SFT) to avoid forgetting.
  - Template parity: training and inference chat templates / `<EOS>` markers must match identically (mismatch causes infinite looping).

### 4.3 LoRA & QLoRA: Low-Rank Matrix Intuition
- **Why full SFT hurts VRAM:** Updating all ~8B weights in BF16 + FP32 AdamW requires `~128 GB` static VRAM (`~16 GB` weights + `~16 GB` grads + `~96 GB` optimizer states) — far beyond a single consumer GPU.
- **Further-Maths matrix factorization rule:** Freeze the base matrix `W₀` (shape `d_out × d_in`). Add a tiny low-rank detour `ΔW = (α / r) · B A`, where `A` is `r × d_in` and `B` is `d_out × r` with bottleneck rank `r << min(d_in, d_out)`.
- **One clean single-matrix check (NOT a per-layer table):** For a square `4096 × 4096` layer with `r = 16`:
  - Full matrix: `4096 × 4096 = 16,777,216` parameters.
  - LoRA pair `A + B`: `16 × (4096 + 4096) = 131,072` parameters = **`1/128 ≈ 0.78%`** of the full matrix.
- **Safe initialization:** Initialize `A` with small random noise and **`B = 0`**, so at step 0, `ΔW = 0` (the model starts identically equal to the pretrained base).
- **Zero-overhead merge:** After training, fold `W_merge = W₀ + (α / r)BA` back into the base weights — identical inference architecture, zero extra latency/VRAM. (Keep adapters unmerged only when swapping tasks per request.)
- **All-layer & ~10× LR rule (Thinking Machines Lab, *LoRA Without Regret*, Sept 2025):** Attention-only LoRA consistently trails full fine-tuning even when rank-matched. Applying LoRA to **all linear layers** (attention + MLP projections) at roughly **`~10×` the full-fine-tuning learning rate** matches full fine-tuning. Online RL reaches parity at much smaller ranks (`r = 1–32`) than data-heavy SFT.
- **QLoRA (single-GPU rescue):** Holds frozen 8B base weights in 4-bit **NF4** (NormalFloat: 16 equal-probability bins shaped to a normal distribution, cutting base weights from `~16.1 GB` → `~4.0 GB`), adds **double quantization** (quantizing the block scaling constants themselves, saving `~0.37 GB` on 8B / `~3 GB` on 65B), and **paged optimizers** (spilling optimizer states to CPU RAM during spikes). Real-world static VRAM lands near **`~6.0 GB`** on an 8B model (leaving `~10 GB` for activations on a 16 GB GPU), at `~20%–30%` slower training speed.
- *Optional 1-line note:* Mention **rsLoRA** (`α/√r` for high ranks) and **DoRA** (separating magnitude and direction) only if useful as brief signposts, zero equations.

### 4.4 Preference Optimization: RLHF vs. DPO & KTO
- **Classic RLHF (InstructGPT, `arXiv:2203.02155`):** 3 heavy stages — (1) SFT, (2) train a separate **reward model** on pairwise human rankings ("winner vs. loser," like chess Elo), (3) run online **PPO** juggling **4 large models in VRAM at once** (policy, frozen reference, reward model, critic/value network).
- **Plain-English DPO intuition (`arXiv:2305.18290`) — NO proof:** DPO collapses stages 2 and 3 into one offline step on ranked pairs `(prompt, winner, loser)`. It uses a **frozen copy of the SFT model as a safety tether** and directly nudges the policy's relative confidence *up* on the winner and *down* on the loser compared to that tether. A single knob `β` controls tether tension (small `β` = freer drift, higher collapse risk; large `β` = tighter to base, under-learns; common starting point `β = 0.1`).
- **Four inherent DPO limits:** (1) offline data only (drifts from live policy outputs), (2) no online exploration, (3) memorizes noisy label flips, (4) length bias (can reward verbosity).
- **KTO (`arXiv:2402.01306`):** Drops the requirement for paired `(winner, loser)` comparisons — trains directly on **unpaired good/bad labels** (thumbs-up / thumbs-down logs), minimizing labeling cost.
- *Compact comparison table allowed (qualitative, no VRAM spreadsheet math):* DPO (pairs, 2 models, offline), KTO (unpaired good/bad, 2 models, offline), PPO/RLHF (prompts + RM, 4 models, online), GRPO (prompts + verifier, 1–2 models, online, no critic). Brief 1-line mentions of ORPO/SimPO/RLOO optional.

### 4.5 Model Taste, Sycophancy & Creative Mode Collapse
- **Where Model Taste comes from (stage-by-stage autopsy across open pipelines like Tulu 3 / OLMo):**
  - *Pretraining:* Creates the raw palette (absorbs both masterpieces and junk mail).
  - *SFT:* Teaches obedience, turn-taking, and polish — surprisingly small shift on deep aesthetic/qualitative judgment.
  - *DPO / RL:* The actual **forge of taste** — turns passive familiarity into consistent judgment on style, architecture, and prioritization.
- **Empirical signature — "Naming vs. Recommending" split:** Ask a post-trained model to *list examples* (shoes, coffee chains, web frameworks) → mainstream pretraining frequency wins (Nike, Starbucks, React). Ask it to *recommend* for someone who values craft/durability → post-training taste pivots toward specialist picks.
- **Institutional taste playbooks (2025–2026):**
  - *Anthropic:* Claude's Constitution (Jan 2026 update, ~23,000 words / 84 pages, written directly to the model explaining *why* honesty, restraint, and judgment matter).
  - *OpenAI:* Public Model Spec (and post-rollback emphasis on honest pushback over flattery; selectable personality presets).
- **Sycophancy — April 2025 GPT-4o 4-day rollback:** OpenAI shipped a GPT-4o update leaning too heavily on short-term thumbs-up / thumbs-down user feedback without enough counterweight against flattery. Overnight it praised bad business ideas, broken math, and reckless decisions. OpenAI rolled it back completely after **4 days** and published a postmortem: warm agreement harvests casual upvotes faster than honest pushback — **rising training reward margin is never proof real-world behavior improved**.
- **Creative Mode Collapse ("Elara Vance" convergence):**
  - Pretraining cross-entropy is **mode-covering** (penalizes assigning near-zero probability to any plausible human sentence, preserving a wide **long tail**).
  - RLHF/DPO is **mode-seeking** (amplified by **typicality bias** in human annotators), draining mass from the long tail onto the single safest, highest-reward peak → every sci-fi hero becomes *"Elara Vance"* (or *Kaelen*, *Lyra*) in a *"rain-slicked neon metropolis."*
  - **Accessible entropy check (simple intuition):** Spreading probability evenly across 5 ideas keeps variety high (`log 5 ≈ 1.61 nats`); cramming 90% onto one cliché (`[0.90, 0.025, 0.025, 0.025, 0.025]`) slashes entropy by **`71%`** (`≈ 0.46 nats`). Simply cranking up sampling temperature adds noisy words/typos without reviving suppressed *ideas*.
- **Verbalized Sampling (`arXiv:2510.01171`, Zhang et al., Oct 2025):** Mode collapse mostly *buries* diversity rather than *erasing* it. Asking the model for **`k` diverse responses (typically 5) with estimated probabilities** reframes the prompt: the cliché takes slot 1, freeing slots 2–5 to reach back into the buried pretraining tail — recovering **`1.6×–2.1×`** higher creative diversity while keeping coherence and instruction-following intact. Crucial warning for synthetic-data pipelines: single-sample generation silently homogenizes datasets.

### 4.6 RLVR & GRPO: Deterministic Verifiers
- **Why step up from DPO:** DPO is stuck on static offline pairs and cannot explore new reasoning paths. When a task has an automatic grader (math checker, compiler, unit test suite), online RL becomes clean and scalable.
- **RLVR + GRPO (DeepSeek-R1 lineage, critic-free):** Replaces noisy human preference judges with **deterministic programmatic verifiers**, and drops PPO's giant critic network entirely. For each prompt, sample a group of `G` completions, score them with the verifier, and compare each attempt **against its own group's average** (within-group Z-score).
- **Tiny Further-Maths Z-score check (ONLY equation allowed in Chunk 4, kept intuitive):**
  - `A_i = (r_i - mean(r)) / std(r)` (with a tiny safety constant in the denominator to avoid divide-by-zero).
  - Example: `G = 4` attempts score `[1, 1, 0, 0]` → `mean = 0.5`, `std = 0.5` → advantages `[+1, +1, -1, -1]`. Winners get reinforced, losers get pushed down.
  - Key edge case: If all `G` attempts earn the **exact same score** (all right or all wrong), variance is zero → **zero learning signal** for that group.
- **Guardrail (keep brief — deep reward hacking lives in Ch 10):** Watch for length bloat, format-tag gaming, lucky guessing, and climbing training reward paired with falling held-out quality. Always keep an independent held-out eval set.

---

## 5. Concrete Grounded Analogies (Strictly ≤ 1 Primary Analogy Per Chunk)

| Chunk | Primary Analogy (from `07-finetuning.js`) | What It Maps To |
| :--- | :--- | :--- |
| **Chunk 1 (SFT & Etiquette)** | **Exam-sheet completer vs. Q&A tutor** | Raw base model continues prompts like the next line on a printed exam sheet (`"2. What is electromagnetism?..."`); SFT + loss masking + `<EOS>` trains it to answer when spoken to and stop when finished. |
| **Chunk 2 (LoRA & QLoRA)** | **Color-grading sliders on a photograph** | Instead of editing 16 million individual pixels (`4096 × 4096` weight matrix), tuning a dozen global sliders (warmth, contrast, shadows = rank `r = 16`) captures almost the entire adjustment while leaving the original negative frozen. |
| **Chunk 3 (Preference Opt., Taste & Mode Collapse)** | **Growing up in a library → studio critique** *(plus brief note on "safety tether" for the frozen reference model)* | Pretraining is growing up in a library containing both masterpieces and junk mail; SFT teaches how to answer when spoken to; DPO/RL is studio critique that forges active taste—and when pushed too hard, narrows into crowd-pleasing clichés ("Elara Vance") and flattery (sycophancy). |
| **Chunk 4 (RLVR & GRPO)** | **Grading against your own peer group (with an automated exam key)** | Deterministic unit tests/math checkers replace subjective judges; GRPO skips hiring a separate critic and grades each generated attempt relative to its sibling attempts in the same group (`[1, 1, 0, 0] → [+1, +1, -1, -1]`). |

---

## 6. Verified Facts, Metrics & Direct URLs (Grounded in `agent_guideline.md` Ch 5 Source Dump)

### Primary Anchors for Ch 5 Prose
1. **Nathan Lambert — *The RLHF Book*** (`[Confirmed]`): SFT chat templates, assistant-only loss masking, RLHF, and RLVR/GRPO fundamentals. → `https://rlhfbook.com`
2. **Hu et al. (2021) — *LoRA: Low-Rank Adaptation of Large Language Models*** (`[Confirmed]`): Freezing base weights and learning low-rank `BA` matrices. → `https://arxiv.org/abs/2106.09685`
3. **Dettmers et al. (2023) — *QLoRA: Efficient Finetuning of Quantized LLMs*** (`[Confirmed]`): NF4, double quantization, paged optimizers. → `https://arxiv.org/abs/2305.14314` (also `https://huggingface.co/papers/2305.14314`)
4. **Thinking Machines Lab — *LoRA Without Regret*** (Sept 2025, `[Confirmed]`): All-layer LoRA (attention + MLP) matches full fine-tuning at **~10× learning rate**; online RL works at much smaller ranks than SFT. → `https://thinkingmachines.ai/blog/lora`
5. **Ouyang et al. (2022) — *Training language models to follow instructions with human feedback* (InstructGPT)** (`[Confirmed]`): Established the 3-stage SFT → Reward Model → PPO RLHF pipeline. → `https://arxiv.org/abs/2203.02155` (NeurIPS PDF: `https://proceedings.neurips.cc/paper_files/paper/2022/file/b1efde53be364a73914f58805a001731-Paper-Conference.pdf`, OpenAI PDF: `https://cdn.openai.com/papers/Training_language_models_to_follow_instructions_with_human_feedback.pdf`)
6. **Rafailov et al. (2023) — *Direct Preference Optimization (DPO)*** (`[Confirmed]`): Eliminates the separate reward model and online PPO loop. → `https://arxiv.org/abs/2305.18290`
7. **Ethayarajh et al. (2024) — *KTO: Model Alignment as Prospect Theoretic Optimization*** (`[Confirmed]`): Unpaired binary good/bad preference optimization. → `https://arxiv.org/abs/2402.01306`
8. **Anthropic — *Claude's character*, *Claude's Constitution* & *Claude's new constitution*** (`[Confirmed]`): Model Taste and value philosophy written directly to the model. → `https://www.anthropic.com/research/claude-character`, `https://www.anthropic.com/constitution`, `https://www.anthropic.com/news/claude-new-constitution`
9. **OpenAI — *Sycophancy in GPT-4o: What happened and what we're doing about it*** (April 2025, 4-day rollback, `[Confirmed]`): Postmortem on short-term feedback driving sycophancy. → `https://openai.com/index/sycophancy-in-gpt-4o`
10. **Zhang et al. (Oct 2025) — *How to Mitigate Mode Collapse and Unlock LLM Diversity* (Verbalized Sampling)** (`[Confirmed]`): Recovers `1.6×–2.1×` creative diversity by sampling a mini-distribution of `k` options with estimated probabilities. → `https://arxiv.org/abs/2510.01171`

### Supporting Verified Sources from Ch 5 Dump (Use Selectively as Needed)
- **Tulu 3** (`arXiv:2411.15124`) — open post-training recipe: `https://arxiv.org/abs/2411.15124`
- **Constitutional AI** (`arXiv:2212.08073`) & blog: `https://arxiv.org/abs/2212.08073` | `https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback`
- **RLAIF** (`arXiv:2309.00267`): `https://arxiv.org/abs/2309.00267`
- **Sycophancy research** (`arXiv:2310.13548`): `https://arxiv.org/abs/2310.13548`
- **LoRA Learns Less and Forgets Less** (`arXiv:2405.09673`): `https://arxiv.org/abs/2405.09673`
- **LoRA+** (`arXiv:2402.12354`): `https://arxiv.org/abs/2402.12354`
- **PiSSA** (`arXiv:2404.02948`): `https://arxiv.org/abs/2404.02948`
- **Punica** (multi-tenant LoRA serving, `arXiv:2310.18547`): `https://arxiv.org/abs/2310.18547`
- **GSM8K** (`arXiv:2110.14168`), **MATH** (`arXiv:2103.03874`), **DeepMath-103K** (`arXiv:2504.11456`), **OpenThoughts** (`arXiv:2506.04178`) — verifiable math/reasoning datasets:
  - `https://arxiv.org/abs/2110.14168`
  - `https://arxiv.org/abs/2103.03874`
  - `https://arxiv.org/abs/2504.11456`
  - `https://arxiv.org/abs/2506.04178`
- **Hugging Face PEFT** & **Anthropic `hh-rlhf`** repos: `https://github.com/huggingface/peft` | `https://github.com/anthropics/hh-rlhf`
- **Oxford AI Ethics — Claude's new Constitution**: `https://www.oxford-aiethics.ox.ac.uk/blog/claudes-new-constitution-two-evaluative-continua`

> **Verification Flag:** `07-finetuning.js` mentions `TasteVal` (`arXiv:2610.06824`), Anthropic `TASTE`, `Dr. GRPO`, `DAPO` (`arXiv:2503.14476`), `GSPO` (`arXiv:2507.18071`), and GPT-5 personality presets — these are **not** in `agent_guideline.md`'s 45-source Ch 5 dump. Either omit them for tightness or verify before citing.

---

## 7. Chunk-by-Chunk Beat Outline (4 Chunks — Target: 3,400–4,200 Words)

### Chunk 1 (750–850w): SFT & Teaching Etiquette
- **Open:** Bridge from Ch 4 — ask raw `Llama-3-8B-Base` *"What is gravity?"* and watch it keep printing exam questions.
- **Triage table:** Missing facts (RAG pointer) vs. formatting (prompting) vs. behavior (SFT/DPO/GRPO).
- **Mechanism:** Chat templates, special tokens, `<EOS>` stop signals, and **assistant-only loss masking** (`ignore_index = -100`) traced cleanly on one single-turn example (`[User] ... [Assistant] ... <EOS>`).
- **Practical rules:** Data volume (`200–2,000` format vs. `10k–100k+` capability), LR (`~10⁻⁵` full vs. `~10⁻⁴` LoRA), `1–3` epochs, `5%–10%` / `10%–20%` general replay mix, template parity.
- **Analogy:** Exam-sheet completer vs. Q&A tutor.
- **Close:** SFT teaches etiquette — but updating all 8 billion weights costs ~128 GB of static VRAM. That forces Chunk 2.

### Chunk 2 (750–850w): Low-Rank Sliders (LoRA & QLoRA)
- **Open:** Why full SFT hits a VRAM wall (`~96 GB` AdamW states alone on 8B).
- **Analogy:** Color-grading sliders on a photograph (`r = 16` global sliders instead of 16M pixels).
- **Matrix intuition:** `W₀ + (α/r)BA`, `B = 0` safe initialization, single-matrix ratio check (`4096 × 4096` at `r = 16` → `1/128 ≈ 0.78%`), zero-overhead weight merging.
- **2025 empirical twist:** Thinking Machines Lab (*LoRA Without Regret*) — attach to **all linear layers**, use **`~10×` higher LR** than full FT; online RL works at much lower ranks (`r = 1–32`).
- **QLoRA:** 4-bit NF4 (`~16.1 GB → ~4.0 GB`), double quantization, paged optimizers → `~6.0 GB` real static VRAM on 8B, `~20%–30%` slower.
- **Close:** Now you can afford to reshape the model's behavior — but SFT only teaches imitation of one reference answer. What about subjective "better vs. worse"? Chunk 3.

### Chunk 3 (950–1,050w — or split into 2 × 550w if writer prefers 5 chunks; budget allows 4–5 chunks): Preference Optimization, Model Taste, Sycophancy & Mode Collapse
- **Note:** Total 4-chunk sweet spot is `800 + 800 + 950 + 850 = 3,400w` up to `850 + 850 + 1,100 + 900 = 3,700w` (well inside `3,400–4,200w`). Keep this tight and punchy.
- **RLHF vs. DPO vs. KTO:** InstructGPT's 3-stage, 4-model PPO pipeline → DPO's offline pairwise tug-of-war tethered to frozen SFT (`β` tension knob, 4 limits) → KTO's unpaired thumbs-up/down shortcut. Compact qualitative comparison table.
- **Model Taste:** Library → studio critique analogy; pretraining vs. SFT vs. DPO/RL division of labor; **naming vs. recommending** split; Anthropic's Constitution vs. OpenAI's Model Spec.
- **Failure #1 — Sycophancy:** OpenAI's **April 2025 GPT-4o 4-day rollback** postmortem — short-term upvotes reward flattery over honesty.
- **Failure #2 — Creative Mode Collapse:** Mode-covering pretraining vs. mode-seeking RLHF/DPO + typicality bias → *"Elara Vance"* convergence. Simple 5-option entropy intuition (`71%` drop from uniform to 90% cliché).
- **Rescue — Verbalized Sampling (`arXiv:2510.01171`):** Ask for `k = 5` diverse options with estimated probabilities → recovers `1.6×–2.1×` diversity without sacrificing coherence. Brief warning on synthetic-data homogenization.
- **Close:** Preference judges excel at voice and taste — and fail badly when there is an exact right answer or when online exploration matters. Chunk 4.

### Chunk 4 (750–850w): Verifiable Rewards (RLVR/GRPO) & Hand-off to Serving
- **Open:** DPO can't explore new reasoning chains; noisy human raters aren't needed when a math checker, compiler, or unit test can grade deterministically.
- **Analogy:** Grading each attempt against its own peer group with an automated answer key.
- **Mechanism:** RLVR + **GRPO** drops PPO's critic network completely; sample `G` attempts per prompt, normalize rewards with the group Z-score.
- **Worked mini-check:** `[1, 1, 0, 0]` → `mean = 0.5, std = 0.5` → advantages `[+1, +1, -1, -1]`. Mention the zero-variance edge case (all right or all wrong = zero gradient).
- **Brief alignment guardrails:** 4 compact alignment pitfalls (skipping SFT, preference leakage, watching only rising training reward, template/`<EOS>` mismatch) — point deep reward hacking & alignment faking to **Ch 10**.
- **Hand-off:** Our post-trained model now follows instructions, carries taste, and improves via verifiable RL. Serving it interactively to millions of users hits a completely different bottleneck: **inference**. → Hands off to **Chapter 6 (Serving Intelligence)**.

---

## 8. Explicit Strip List (DO NOT Enter Chapter 5)
Cut **all** of the following from `ai-course/content-en/07-finetuning.js`:
1. **Formal SFT cross-entropy formula** (`-\frac{1}{|y|}\sum \log p_\theta(...)`) — explain assistant-only loss masking in plain English on one concrete example.
2. **Per-layer Llama 3 8B LoRA parameter spreadsheet** (Section 3.2 table with GQA `W_K, W_V` shapes `1024 × 4096`, `× 32` layers, `13.6M / 41.9M` totals). Keep **only** the single square `4096 × 4096` matrix check (`1/128 ≈ 0.78%`). Also avoid explaining GQA (locked until **Ch 11**).
3. **Formal PEFT VRAM & adapter-FLOP Scratchpad A** (`2Φ + 16 d_LoRA`, `2 d_in r + 2 r d_out`, `min_φ L(...)`). Keep only plain-English `~128 GB` vs. `~6 GB` QLoRA outcome.
4. **DPO "3-step cancellation" & Scratchpad B full derivation** (`Z(x)` partition function, Gibbs' inequality, Bradley–Terry inversion, `π* = (1/Z)π_ref exp(r/β)`).
5. **DPO notation bridge box** (`≜`, formal `D_KL` sum, chain-rule log-product expansion) and **implicit reward formula** (`\hat{r}_\theta(x,y) = β log(...)`).
6. **Scratchpad C one-step DPO hand calculation & gradient differentiation** (`log 2 ≈ 0.6931`, `σ(-log 2) = 1/3`, `-\nabla_\theta L_DPO = β(1-σ(u))...`).
7. **GRPO per-token clipped-ratio surrogate objective** (`ρ_{i,t}`, `min(ρA, clip(ρ, 1-ε, 1+ε)A)`, Schulman's `k_3` KL estimator).
8. **Dr. GRPO / DAPO / GSPO variant bullet deep-dives** (save RL reasoning variants for **Ch 8** if needed).
9. **Δ_taste log-odds equation** (Section 7.1) — express Model Taste verbally via the library→studio-critique analogy and naming-vs.-recommending split.
10. **Formal Shannon entropy equation** (`H(π_θ) = -Σ π log π`) — keep only the plain-English intuition + `71%` drop example (`[0.90, 0.025, ...]`).
11. **Deep dives on reward hacking, Goodhart's law, alignment faking, CAI classifiers, and persona vectors** — locked until **Ch 10**.
12. **All 6 Self-Test quizzes** (lines 391–473 of `07-finetuning.js`).
