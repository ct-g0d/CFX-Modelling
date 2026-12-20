# `dossier_ch03`: Chapter 3 — Data Curation, Backprop & Optimization Dynamics

## 1. Metadata & Budgets

| Field | Value |
| :--- | :--- |
| **Book / Part** | *LLM Theory and Biography* — Part I (Linear Theory Spine) |
| **Chapter** | **Chapter 3: Data Curation, Backprop & Optimization Dynamics** |
| **Legacy Sources Absorbed** | `00b-primer.js` (learning/backprop intuition ONLY), `05-pretraining.js` (minus Chinchilla/FLOPs/VRAM budgets), `11-data-engineering.js` (minus cluster topology, overlap, and async checkpointing) |
| **Word Budget** | **3,800–4,300 words** (within the 3,600–4,400w chapter target) |
| **Chunk Plan** | **5 chunks × 760–860 words** (strictly within the 5 chunks × 750–900w budget) |
| **Study-Time Cap** | **~3.5–4.0 hours** (≤ 4.0 hours hard cap) |
| **Math Ceiling** | **UK A-level Further Mathematics cap.** No partial-derivative chain-rule worksheets, no DAG backprop hand-calcs, no AdamW bias-correction algebra, no 5-step Newton–Schulz hand math, no LSH S-curve probability tables, no quizzes. Intuitive scaling, simple ratios/powers ($\sqrt{0.90}$, $0.9^t$), and verified empirical facts only. |
| **Year Context** | **2026** |

**Chapter Goal:** Resolve the legacy Chapter 1 optimization disruption cleanly: show how 10B+ noisy web pages are filtered, deduplicated, mixed, and annealed into clean training fuel (while exposing Model Collapse and the Artificial Hivemind), then explain intuitively how backpropagation, Pre-Norm residual gradient flow, warmup/cosine/WSD schedules, AdamW/Muon, BF16/FP8 mixed precision, and Double Descent/Grokking actually shape weights.

---

## 2. Causal Hand-offs

- **From Prior Chapter (Ch 2):** Chapter 2 handed over the complete forward-pass blueprint of a modern Pre-Norm SwiGLU + RoPE Transformer—still filled with random noise weights.
- **To Next Chapter (→ Ch 4: Scaling Laws & Distributed Training):** We now know how to curate clean tokens and nudge billions of weights safely *in principle*—but how big should the model and dataset be, and how do you coordinate 16,000+ GPUs before hardware memory and network physics choke the run? → Hands off to **Chapter 4 (Scaling Laws & Distributed Training)**.

---

## 3. `<concept_locks>`

### Unlocked Here (Ch 3 Debut)
- Common Crawl quality filtering (heuristic thresholds, PII redaction, classifier & perplexity filtering)
- **MinHash / LSH** deduplication (intuition only — lottery-ticket shelf collisions; no S-curve probability tables)
- Domain mixtures (temperature-scaled sampling) & late-stage **cool-down annealing** (plus WSD schedule context)
- **Model Collapse** (Shumailov et al., 2024; replacement vs. accumulation via Gerstgrasser et al., 2024), self-preference bias, and the **Artificial Hivemind** (Jiang et al., NeurIPS 2025)
- Backpropagation intuition (backward blame assignment from cross-entropy surprise; zero partial-derivative worksheets)
- **Pre-Norm + residual-stream gradient flow intuition** (*"express lane so error signals travel backward without vanishing or spiking"*)
- Learning-rate warmup, cosine decay, & Warmup–Stable–Decay (WSD), plus loss-spike triage
- **AdamW** decoupled weight decay & **Muon** matrix orthogonalization intuition (escaping "sheer-walled canyon" curvature)
- **BF16 / FP8** mixed precision (why BF16 replaced FP16; DeepSeek-V3 fine-grained FP8 stability)
- **Double Descent** & **Grokking** (weight decay starving high-norm rote lookup in favor of compact generalizing circuits)

### FORBIDDEN Until Later (Hard Concept Locks)
| Forbidden Concept | Locked Until | Allowed Here (If Any) |
| :--- | :--- | :--- |
| **Chinchilla scaling equations ($D_{\text{opt}} \approx 20N$, Lagrangian), overtraining ratios, Roofline model, `6ND` FLOPs, MFU formula, `16N` VRAM ledger, ZeRO/FSDP/TP/PP/Ring Attention, compute–communication overlap, async checkpointing** | **Ch 4** | Say *only* that checkpoints are saved routinely to roll back spikes, and close by asking how big to scale and how to split work across 16,000+ GPUs. |
| **SFT, LoRA/QLoRA, RLHF, DPO/KTO, Model Taste, Sycophancy, Mode Collapse, Verbalized Sampling, RLVR/GRPO** | **Ch 5** | None. |
| **FlashAttention, Prefill vs. Decode wall, KV Cache, PagedAttention, Chunked Prefill, RadixAttention, Speculative Decoding** | **Ch 6** | None. |
| **Quantization (AWQ/GPTQ/BitNet), 2:4 pruning, merging, distillation, subliminal learning** | **Ch 7** | None. |
| **MoE routing internals, YaRN long context, RULER/NoLiMa, test-time compute, unfaithful CoT** | **Ch 8** | Mention DeepSeek-V3 only as an FP8 pretraining stability milestone (`671B` total / `37B` active) without explaining MoE routing. |
| **Hybrid RAG, Contextual Retrieval, Context Engineering, 5-part agent loop, MCP/A2A** | **Ch 9** | None. |
| **Benchmark contamination deep dives, Leaderboard Illusion, Rule of 3, Sandbagging, Induction Heads, SAEs, Persona Vectors, Alignment Faking** | **Ch 10** | One-sentence mention of decontamination as step 4 of the data hygiene audit only (no GSM-Symbolic / Rule-of-3 deep dive yet). |
| **SSMs (Mamba), Gated DeltaNet, MLA/GQA architectural details, Diffusion LMs, ViT/CLIP, RVQ Audio Codecs** | **Ch 11** | None. |
| **Access vs. Phenomenal Consciousness, Hard Problem, GWT/IIT/HOT** | **Ch 12** | None. |
| **AdamW bias-correction algebra ($1 - \beta^t$), 5-step Newton–Schulz hand math, LSH S-curve probability tables ($1-(1-s^r)^b$), partial-derivative chain-rule / DAG worksheets, parabola proof ($\eta > 2/a$)** | **STRIPPED** | Purely banned from Part I narrative. |

---

## 4. Further-Maths-Capped Quantitative Anchors & Mental Models

*(Every number below is verified directly against `00b-primer.js`, `05-pretraining.js`, and `11-data-engineering.js`.)*

### A. The Web Data Factory (`11-data-engineering.js` §1–3)
- **Why brute-force dedup fails:** Comparing 10 billion web documents pair by pair takes $\binom{10^{10}}{2} \approx 5 \times 10^{19}$ checks—years even on a supercomputer.
- **How much raw web gets thrown away:** `80%–95%` discarded. Verified examples:
  - **FineWeb / FineWeb2** (Hugging Face): 96 Common Crawl snapshots distilled down to **`~15T`** clean tokens (**FineWeb-Edu** keeps **`1.3T`**).
  - **Dolma:** **`~3T`** tokens; **DCLM:** **`~4T`** tokens.
- **MinHash / LSH intuition (zero S-curve tables):** Slice each page into overlapping word phrases, draw 128 random-hash "lottery tickets" (MinHash signature), and file groups of tickets onto shelves (LSH bands). Copies draw matching tickets and collide on the same shelf; unrelated pages never even meet—turning quadratic search into near-linear time.
- **Three-stage filter cascade (after licensing & dedup):**
  1. *Heuristic rules:* drop text with punctuation ratio `> 30%`, all-caps ratio `> 40%`, or avg word length `< 3` or `> 15` chars; strip HTML/cookie boilerplate.
  2. *Safety & PII redaction:* strip IDs, phone numbers, emails, credit cards, abusive spam.
  3. *Quality classifier & perplexity filter:* discard both *absurdly high* perplexity (gibberish) and *suspiciously low* perplexity (mechanically repeated boilerplate).
- **Domain mixing — temperature-scaled sampling ($q_i \propto p_i^\alpha$):**
  - Clean toy check (`11-data-engineering.js` §3): `90%` web + `10%` math/code with $\alpha = 0.5$ (square-root smoothing) → ratio $\sqrt{0.90} : \sqrt{0.10} = 3 : 1$ → lifts math/code from `10%` straight to **`25%`** (web drops to **`75%`**).
  - Real-world mix: Meta's **Llama 3** averaged **`~50%`** general knowledge, **`25%`** math & reasoning, **`17%`** code, and **`8%`** multilingual across `15T` tokens.
- **Cool-down annealing:** During the final stretch of training (often the last `1%–20%` of tokens) as LR decays toward zero, pivot sharply toward dense math, code, and reasoning. *Payoff intuition:* replacing the final `10%` (`0.1D`) with data `3×` more sample-efficient delivers roughly `0.2D` of extra effective progress (and `FineWeb-Edu` jumped several MMLU points at equal compute). Light repetition of `2–4` epochs holds up; beyond `~4` epochs memorization climbs.

### B. Synthetic Poison: Model Collapse & Artificial Hivemind (`11-data-engineering.js` §5)
- **Model Collapse (Shumailov et al., *Nature* 2024; `arXiv:2305.17493`, `arXiv:2410.12954`):** Recursively *replacing* real human text with raw samples from earlier model generations erodes rare tail events until diversity collapses into repetitive clichés.
- **Key nuance (Gerstgrasser et al., 2024):** Collapse requires *replacing* real data. *Accumulating* verified synthetic data alongside a preserved real human anchor keeps test error bounded (production rule in Llama 3 & DeepSeek-R1: external verification like unit tests/math solvers + preserved human core).
- **Self-preference bias (Panickssery et al., 2024) → Artificial Hivemind (Jiang et al., NeurIPS 2025, `INFINITY-CHAT`):** LLM-as-a-judge evaluators favor their own low-perplexity prose over equally good human or rival answers. When models both generate and filter the corpus, outputs homogenize into smooth, cliché-heavy "slop."
- **Compounding tail-loss intuition:** If each round of synthetic generation + judge filtering keeps $\gamma = 0.90$ of the previous variance ($\sigma_t^2 = \gamma^t \sigma_0^2$):
  - After **7 rounds:** $0.90^7 \approx \mathbf{0.48}$ (more than *half* of stylistic variance gone).
  - After **15 rounds:** $0.90^{15} \approx \mathbf{0.21}$ (only a *fifth* left).
  - Worse, automated judge scores often *rise* as variance shrinks.

### C. Backprop & Pre-Norm Gradient-Flow Intuition (`00b-primer.js`, `05-pretraining.js`, `agent_guideline.md`)
- **Zero calculus, pure flow:** Backpropagation walks backward from the single cross-entropy surprise score (Ch 1) and tells each weight whether nudging it slightly up or down makes that surprise bigger or smaller.
- **Pre-Norm + residual-stream gradient flow (exact intuition required by `agent_guideline.md`):** Residual connections (`x + Block(x)`) create an **unobstructed express lane** so error signals travel backward from the final loss straight to early layers without shrinking exponentially, while Pre-Norm keeps incoming activations bounded so neither gradients vanish nor spike into `NaN`s.
- **Loss-spike triage rule (`05-pretraining.js` §3):** If loss suddenly jumps (e.g., `2.1` → `3.6`) and stays stuck, don't tough it out—roll back to a prior checkpoint, skip the offending batch, nudge LR down slightly, and tighten gradient clipping (lower the cap `c`, typically `c = 1.0`).

### D. Taming the Step: Schedules, AdamW, Muon & BF16/FP8 (`05-pretraining.js` §2–4, §7)
- **LR schedules:**
  - *Warmup:* linear ramp over the first `0.5%–2%` of steps so chaotic initial gradients don't wreck random weights.
  - *Cosine decay:* smooth glide from peak LR (e.g., `3e-4`) down to a floor (commonly `10%` of peak, e.g., `3e-5`).
  - *Warmup–Stable–Decay (WSD):* modern alternative (MiniCPM, DeepSeek-V3, Qwen, OLMo 2) that holds LR flat and branches off into a rapid decay + high-quality annealing phase whenever you want to ship a checkpoint—no fixed step horizon required upfront.
- **AdamW (`arXiv:1711.05101`) — intuition only (NO bias-correction algebra):**
  - Smooths noisy gradients with momentum ($\beta_1 = 0.9$), scales each parameter's step by its recent oscillation size ($\beta_2 = 0.95$, ~20-step memory window—much faster than vision's `0.999` ~1,000-step window so it adapts to shifting text), and applies **decoupled weight decay** ($\lambda = 0.1$) to gently shrink 2D weights toward zero independently of the gradient scale.
- **Muon (`kellerjordan.github.io/posts/muon/`) — intuition only (NO 5-step Newton–Schulz hand math):**
  - *Problem:* AdamW sees each weight entry in isolation—missing the geometry of a whole 2D weight matrix. Typically 1–2 "loud" directions dominate while 98 quiet semantic directions crawl, bouncing back and forth across a **sheer-walled canyon**.
  - *Fix:* Muon orthogonalizes the 2D momentum matrix so every nonzero direction takes an equal-sized step (applied to 2D hidden weights; 1D norms/biases & embeddings stay on AdamW), using only momentum state (half the optimizer state of AdamW).
  - *Verified scale proof points:* Keller Jordan's **NanoGPT Speedrun** cut GPT-2 (124M) training steps roughly in half; Moonshot AI's **Moonlight** (Feb 2025, `arXiv:2502.16982`) and **Kimi K2** (Jul 2025, `arXiv:2507.20534`; `1T` total / `32B` active MoE, `15.5T` tokens) scaled Muon to trillion-parameter scale—adding **QK-Clip** (`MuonClip`) when equalized updates caused Q/K weight norms and attention logits to climb mid-run, finishing with zero loss spikes.
- **Mixed precision — BF16 vs. FP16 vs. FP8 (`05-pretraining.js` §4):**
  | Format | Sign / Exp / Mantissa | Practical Behavior |
  | :--- | :--- | :--- |
  | **FP32** | `1 / 8 / 23` | Full reference precision; slow & heavy on bandwidth |
  | **FP16** | `1 / 5 / 10` | Tiny range (`6.1e-5` to `65,504`); overflows constantly & needs loss scaling (e.g., OPT-175B 2022 crashes) |
  | **BF16** | `1 / 8 / 7` | Exact same 8-bit exponent range as FP32 — **no loss scaling needed** → default standard |
  | **FP8** | `1 / 4 / 3` (E4M3, max `448`) or `1 / 5 / 2` (E5M2, max `57,344`) | Halves bandwidth again; needs fine-grained scaling |
  - **DeepSeek-V3 milestone (late 2024):** `671B` total / `37B` active MoE trained on **`14.8T` tokens** in native FP8 using fine-grained `1×128` activation tiles & `128×128` weight blocks (periodic FP32 accumulation)—`2.664M` H800 GPU-hours (`~$5.33M` pretraining; `2.788M` total / `$5.576M` at `$2/hr`) with **zero irrecoverable loss spikes and zero checkpoint rollbacks**. (Blackwell 2025–2026 pushes toward microscaled FP4, `arXiv:2509.25149`.)

### E. Double Descent & Grokking (`05-pretraining.js` §8)
- **Deep Double Descent (Belkin et al. 2019; Nakkiran et al. 2020):** Test error peaks right where a model is *just barely big enough* to memorize every training point—then, keep scaling way past that threshold and test error drops a *second time*, often below the classic sweet spot.
- **Grokking (Power et al., 2022, `arXiv:2201.02177`):** Small Transformer trained on modular addition `(a + b) mod 97` hits **100% train / 0% val** by step `1,000` (pure memorization). Keep training toward step **`100,000`** and validation accuracy shoots vertically from **`0%` to `99%+`**.
- **Mechanism (Nanda et al., 2023, `arXiv:2301.05217`):** Once training loss hits near-zero, data gradients fade—but **weight decay keeps taxing large weights every step**. The bloated, high-norm rote lookup table bleeds out, letting a sleek, low-norm generalizing circuit (angle addition around a circle) take over.

---

## 5. Concrete Grounded Analogies (Strictly Max ONE per Chunk)

| Chunk | Analogy | Purpose & Restraint |
| :--- | :--- | :--- |
| **Chunk 1** | **Lottery tickets filed on shelves** | MinHash draws random-phrase fingerprints from each web page and LSH shelves them so near-duplicates collide instantly without comparing every pair of pages. |
| **Chunk 2** | **A photocopy of a photocopy** | Recursively training models on uncurated AI outputs clips the sharp edges and rare voices every generation until only safe, blurry clichés remain. |
| **Chunk 3** | **An express lane down a sheer-walled canyon** | The residual stream (`x + Block(x)`) keeps an unobstructed express lane so error signals return straight to early layers, while steep canyon walls make careless steps bounce wildly off the sides. |
| **Chunk 4** | **A hundred-lane highway with equalized speed limits** | AdamW polices each toll booth alone (leaving quiet lanes crawling); Muon levels the whole matrix so every direction moves forward at the same steady pace. |
| **Chunk 5** | **Rent tax on a bloated warehouse** | Once a model memorizes the answers, weight decay acts like ongoing storage tax—starving the sprawling lookup table until a compact, general algorithm takes over. |

---

## 6. Verified Facts, Metrics & Citations (Full Ch 3 Source Dump — Zero Truncation)

### Core Grounded Claims
- `[Confirmed]` FineWeb & Smol Training Playbook show how Common Crawl is filtered, deduplicated via MinHash/LSH (lottery-ticket shelf collisions), domain-mixed, and annealed with high-quality late-stage cool-down data (`https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1`, `https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook`).
- `[Confirmed]` Model Collapse (Shumailov et al., Nature 2024 / `arXiv:2305.17493`, `arXiv:2410.12954`): training models recursively on uncurated synthetic outputs erodes tail diversity and degrades distribution fidelity (`https://arxiv.org/abs/2305.17493`).
- `[Confirmed]` Plain-language gradient-flow intuition: Residual connections (`x + Block(x)`) create an unobstructed express lane so error signals travel backward from the final loss straight to early layers without shrinking exponentially, while Pre-Norm keeps incoming activations bounded so neither gradients vanish nor spike into NaNs.
- `[Confirmed]` AdamW decouples weight decay from adaptive gradient momentum (`https://arxiv.org/abs/1711.05101`), while Muon orthogonalizes 2D matrix updates to escape steep 'sheer-walled canyon' curvature (`https://kellerjordan.github.io/posts/muon/`).
- `[Confirmed]` Grokking (Power et al., `arXiv:2201.02177`; Nanda et al., `arXiv:2301.05217`): weight decay pushes overparameterized models past rote memorization into clean, generalizing circuits long after training loss hits near-zero.

### Full Source Dump for `ch03` (30 Verified Sources from `agent_guideline.md`)

| # | Title | Outlet / Domain | Date | Type | Epistemic Tag | Direct URL / arXiv |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | (Gupta et al. 2018) | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/1802.09568 |
| 2 | A Note on Shumailov et al. (2024): `AI Models Collapse ... - arXiv | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/2410.12954 |
| 3 | AdamHD: Decoupled Huber Decay Regularization for Language | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/2511.14721 |
| 4 | Coupled Weight Decay Inflates Forgetting in Continual Learning | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/2612.24452 |
| 5 | Decoupled Orthogonal Dynamics: Regularization for Deep ... - arXiv | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/2602.05136 |
| 6 | Decoupled Weight Decay Regularization - arXiv | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/1711.05101 |
| 7 | From Vanishing Gradients to Recursive Self-Improvement - arXiv | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/2611.29303 |
| 8 | Nanda et al. (2023) — Progress Measures for Grokking via Mechanistic Interpretability | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/2301.05217 |
| 9 | Old Optimizer, New Norm: An Anthology | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2409.20325 |
| 10 | Power et al. (2022) — Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/2201.02177 |
| 11 | The Curse of Recursion: Training on Generated Data Makes Models | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/2305.17493 |
| 12 | Tuddenham et al. (2022) | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2202.07052 |
| 13 | AI models collapse when trained on recursively generated data | `d-nb.info` | See source | Technical Explainer / Reference | `[Confirmed]` | https://d-nb.info/1344576133/34 |
| 14 | Decoupled Weight Decay Regularization (ICLR 2019) · GitHub | `github.com` | See source | Community / Forum / Video / Tracker | `[Confirmed]` | https://github.com/loshchil/AdamW-and-SGDW |
| 15 | Muon (cited in kellerjordan.github.io) | `github.com` | See source | Primary Code / Artifact Repo (Subsource) | `[Confirmed]` | https://github.com/KellerJordan/Muon |
| 16 | Paper Note: Transformers are SSMs (Mamba-2) — AkihikoWatanabe | `github.com` | See source | Community / Forum / Video / Tracker | `[Confirmed]` | https://github.com/AkihikoWatanabe/paper_notes/issues/1831 |
| 17 | like so | `github.com` | See source | Primary Code / Artifact Repo (Subsource) | `[Confirmed]` | https://github.com/KellerJordan/cifar10-airbench/blob/0e6f9614572d7e8e3c259905aebc7196f91d5d79/research/clean_muon.py |
| 18 | modded-nanogpt | `github.com` | See source | Primary Code / Artifact Repo (Subsource) | `[Confirmed]` | https://github.com/KellerJordan/modded-nanogpt |
| 19 | reproducible logs | `github.com` | See source | Primary Code / Artifact Repo (Subsource) | `[Confirmed]` | https://github.com/KellerJordan/modded-nanogpt/tree/master/records/102924_Optimizers |
| 20 | reproducible logs | `github.com` | See source | Primary Code / Artifact Repo (Subsource) | `[Confirmed]` | https://github.com/KellerJordan/modded-nanogpt/tree/master/records/102024_ScaleUp1B |
| 21 | train gpt2.py (cited in kellerjordan.github.io) | `github.com` | See source | Primary Code / Artifact Repo (Subsource) | `[Confirmed]` | https://github.com/KellerJordan/modded-nanogpt/blob/973030408364f8738b4ad9e8f912d8cbbf56e4d4/train_gpt2.py |
| 22 | FineWeb: decanting the web for the finest text data at scale - a Hugging Face Space by HuggingFaceFW | `huggingface.co` | See source | Lab Blog / Official Docs / System Card | `[Confirmed]` | https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1 |
| 23 | The Smol Training Playbook - a Hugging Face Space by HuggingFaceTB | `huggingface.co` | See source | Lab Blog / Official Docs / System Card | `[Confirmed]` | https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook |
| 24 | Muon: An optimizer for hidden layers in neural networks \| Keller Jordan blog | `kellerjordan.github.io` | See source | Technical Explainer / Reference | `[Confirmed]` | https://kellerjordan.github.io/posts/muon |
| 25 | Progress Measures for Grokking (Nanda et al.) - nnsight | `nnsight.net` | See source | Technical Explainer / Reference | `[Confirmed]` | https://nnsight.net/tutorials/mini-papers/grokking-progress-measures |
| 26 | Decoupled Weight Decay Regularization - OpenReview | `openreview.net` | See source | Primary Paper / Preprint | `[Confirmed]` | https://openreview.net/forum?id=Bkg6RiCqY7 |
| 27 | Carlson et al. (2015b) | `papers.nips.cc` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://papers.nips.cc/paper_files/paper/2015/hash/f50a6c02a3fc5a3a5d4d9391f05f3efc-Abstract.html |
| 28 | AI models collapse when trained on recursively generated data | `pubmed.ncbi.nlm.nih.gov` | See source | Primary Paper / Preprint | `[Confirmed]` | https://pubmed.ncbi.nlm.nih.gov/39048682 |
| 29 | AI models collapse when trained on recursively generated data | `research.ed.ac.uk` | See source | Technical Explainer / Reference | `[Confirmed]` | https://www.research.ed.ac.uk/en/publications/ai-models-collapse-when-trained-on-recursively-generated-data |
| 30 | Model Collapse: Why AI Trained on AI Degrades - Rwazi | `rwazi.com` | See source | Technical Explainer / Reference | `[Confirmed]` | https://rwazi.com/blog/model-collapse |

---

## 7. Chunk-by-Chunk Beat Outline (Target: 3,800–4,300 Words)

### Chunk 1 (760–850w): The Web Data Factory
- **Hook:** Downloading 10B Common Crawl pages—before one training step runs, `80%–95%` gets thrown out (FineWeb: 96 snapshots → `~15T` tokens; FineWeb-Edu: `1.3T`; Dolma `~3T`; DCLM `~4T`).
- **MinHash / LSH Deduplication (Lottery-Ticket Analogy):** Why pairwise comparison ($5 \times 10^{19}$ checks) is impossible, and how random-phrase ticket collisions on shelves catch near-duplicates in near-linear time. *No S-curve probability table.*
- **Three-Stage Filter Cascade:** Heuristics (`>30%` punctuation, `>40%` caps, `<3` or `>15` word length), PII/safety redaction, and reference-model perplexity filter (cutting both gibberish highs and repetitive lows). One-sentence nod to decontamination as the 4th hygiene check (deep dive in Ch 10).
- **Domain Mixing & Cool-Down Annealing:** Square-root temperature-scaled sampling check (`10%` math/code → `25%`), Llama 3's `50/25/17/8` mix, and late-stage annealing (`0.1D` at `3×` efficiency = `~0.2D` effective lift).

### Chunk 2 (760–850w): The Synthetic Poison (Model Collapse)
- **Why Synthetic Data Exists:** Clean human text is finite, so labs generate math proofs and code walkthroughs—great when verified, toxic when recycled blindly.
- **Model Collapse (Photocopy Analogy):** Shumailov et al. (*Nature* 2024) on *replacing* human data with raw AI samples vs. Gerstgrasser et al. (2024) on *accumulating* verified rollouts beside real human anchors.
- **Self-Preference Bias → Artificial Hivemind:** Panickssery et al. (2024) + Jiang et al. (`INFINITY-CHAT`, NeurIPS 2025). Why LLM judges reward their own low-perplexity style. Simple variance check: `0.90^7 ≈ 0.48`, `0.90^15 ≈ 0.21`.
- **Four Real-World Defenses:** Fresh human anchors, cross-family judge panels, solver/unit-test verification, and diversity telemetry alongside loss.

### Chunk 3 (800–860w): Gradient Highways & The Sheer-Walled Canyon
- **Backpropagation Intuition (Zero Calculus):** Walking backward from Ch 1's single cross-entropy surprise score to tell each weight whether nudging it slightly up or down raises or lowers the error.
- **Pre-Norm + Residual Gradient Flow (Express-Lane Analogy):** Residual shortcuts (`x + Block(x)`) give error signals an unobstructed express lane from the final loss straight back to early layers without shrinking exponentially, while Pre-Norm keeps incoming activations bounded so gradients neither vanish nor spike into `NaN`s.
- **The Sheer-Walled Canyon & Loss-Spike Triage:** Why steps that crawl along a flat valley floor slam violently off steep walls. Practical triage table from `05-pretraining.js`: roll back to a prior checkpoint, skip the bad batch, nudge LR down, tighten clipping (`c = 1.0`).

### Chunk 4 (760–850w): Taming the Step (AdamW, Muon & BF16/FP8)
- **Learning-Rate Schedules:** Linear warmup (`0.5%–2%` of steps), cosine decay (peak `3e-4` → floor `3e-5`), and modern **WSD** (flat plateau + flexible decay/annealing branch).
- **AdamW (Decoupled Weight Decay):** Momentum ($\beta_1 = 0.9$), adaptive scaling ($\beta_2 = 0.95$, ~20-step memory vs. vision's `0.999` ~1,000-step window), and decoupled weight decay ($\lambda = 0.1$). *Zero bias-correction algebra.*
- **Muon (Equalized-Highway Analogy):** Orthogonalizing 2D matrix momentum so quiet directions keep pace with loud ones; halves optimizer state vs. AdamW. Speedrun 2× speedup + Moonlight / Kimi K2 (`1T/32B`, `15.5T` tokens) + QK-Clip fix. *Zero 5-step Newton–Schulz hand math.*
- **BF16 & FP8 Precision:** Why BF16 (`1/8/7`) killed FP16 (`1/5/10`) overflow headaches; DeepSeek-V3's fine-grained FP8 run (`671B/37B`, `14.8T` tokens, `~$5.33M` pretraining, zero irrecoverable spikes).

### Chunk 5 (760–850w): Grokking, Double Descent & The Scale Question
- **Breaking the Classic U-Curve:** Deep Double Descent (error peaks at the interpolation threshold, then falls *again* when vastly overparameterized).
- **Grokking (Warehouse-Tax Analogy):** Power et al. (2022) `(a + b) mod 97` (`100%` train / `0%` val at step `1,000` → `99%+` val near step `100,000`) and Nanda et al. (2023) showing weight decay starves the bloated lookup circuit so a lean Fourier algorithm wins.
- **Causal Cliffhanger (→ Ch 4):** We now have clean fuel, gradient express lanes, matrix-aware optimizers, and FP8 math that all work on one machine. Now come the billion-dollar questions: *how big should the model and dataset be, and how do you coordinate 16,000+ GPUs before memory bandwidth and network latency choke the run?* → **Chapter 4: Scaling Laws & Distributed Training.**

---

## 8. Explicit Strip List (DO NOT Import from Legacy Modules)

| Legacy Source | Bloat / Premature Math / Out-of-Scope Material to STRIP | Where It Belongs (If Anywhere) |
| :--- | :--- | :--- |
| `00b-primer.js` | §2 $\partial\mathcal{L}/\partial\mathbf{z} = \mathbf{p} - \mathbf{y}$; §4 **partial-derivative chain-rule DAG**, split-branch backprop worked math (`w=2`, `12+16=28`), PyTorch `.grad`/`zero_grad()`; §5 **1D parabola stability proof** ($\eta > 2/a$); §6 `6N`/`16N` table | Stripped (Ch 3 keeps backprop/flow strictly intuitive) / **Ch 4** (`6N`/`16N`) |
| `05-pretraining.js` | §2.1 **AdamW bias-correction algebra** ($1 - \beta^t$, unrolled sum, scalar ratio check `0.45×` / `3.16×`) | Stripped per `agent_guideline.md` |
| `05-pretraining.js` | §2.3 Gradient accumulation equation & §2.4 **`16 bytes/param` static VRAM table** | **Ch 4** |
| `05-pretraining.js` | §5 **Chinchilla scaling law** ($D_{\text{opt}} \approx 20N$, Lagrangian derivation, Llama 3 / Qwen3 overtraining table, MFU formula) & §6 **GPU-hours / $190k budget calc** | **Ch 4** (HARD LOCK!) |
| `05-pretraining.js` | §7 Optional box: **5-step Newton–Schulz polynomial & $2 \times 2$ hand check** ($\mathrm{diag}(10, 0.1)$, condition `100 → 1.003`) | Stripped per `agent_guideline.md` |
| `05-pretraining.js` | All 8 self-test quizzes + fill-in-the-blank quiz | Cut |
| `11-data-engineering.js` | §1 **MinHash proof, variance/SE formula (`0.044`), LSH S-curve formula $1-(1-s^r)^b$, 4-row S-curve probability table, threshold $(1/b)^{1/r}$** | Stripped per `agent_guideline.md` |
| `11-data-engineering.js` | §3 Chinchilla `20N` recap paragraph | **Ch 4** |
| `11-data-engineering.js` | §4 **GSM-Symbolic / 13-gram decontamination deep dive** | **Ch 10** (keep 1-line audit pointer only) |
| `11-data-engineering.js` | §6 **Cluster resilience, NVLink/InfiniBand table, compute–communication overlap, CUDA stream All-Reduce, `T_comm - T_comp`, FP8 casting equation example (`S = 448/0.02`), and async double-buffered checkpointing** | **Ch 4** (HARD LOCK!) |
| `11-data-engineering.js` | All 6 self-test quizzes | Cut |
