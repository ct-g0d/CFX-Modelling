# `dossier_ch02`: Chapter 2 — The Context Engine: Attention & Transformer Anatomy

## 1. Metadata & Budgets

| Field | Value |
| :--- | :--- |
| **Book / Part** | *LLM Theory and Biography* — Part I (Linear Theory Spine) |
| **Chapter** | **Chapter 2: The Context Engine: Attention & Transformer Anatomy** |
| **Legacy Sources Absorbed** | `03-attention.js`, `04-transformer.js` (strictly excluding FlashAttention, Induction Heads, GQA/MLA, Jacobian proofs, FLOPs/VRAM ledgers, and quizzes) |
| **Word Budget** | **3,750–4,300 words** (within the 3,600–4,400w chapter target) |
| **Chunk Plan** | **5 chunks × 750–860 words** (strictly within the 5 chunks × 750–900w budget) |
| **Study-Time Cap** | **~3.5 hours** (≤ 4.0 hours hard cap) |
| **Math Ceiling** | **UK A-level Further Mathematics cap.** No formal variance theorems, no Jacobian product proofs, no projection idempotence proofs, no $2 \times 2$ hand-calc drills, no quizzes. Plain-English matrix/shape intuition, $e^{-\infty} = 0$, $\sqrt{d_k}$ scaling intuition, 2D rotation matrices ($\cos, \sin$), and concise architecture rules only. |
| **Year Context** | **2026** |

**Chapter Goal:** Solve Chapter 1's cliffhanger by explaining how isolated token vectors trade information through Self-Attention (Q/K/V), Causal Masking, Multi-Head Attention, RoPE, and Pre-Norm SwiGLU Transformer blocks—strictly WITHOUT leaking FlashAttention (Ch 6), Induction Heads (Ch 10), GQA/MLA (Ch 6/11), or gradient/optimizer math (Ch 3).

---

## 2. Causal Hand-offs

- **From Prior Chapter (Ch 1):** Chapter 1 converted raw text into UTF-8 bytes, BPE token IDs, and static embedding coordinates—leaving every word trapped at a fixed address. It closed on the exact puzzle of why `"it"` looks identical in `"The animal didn't cross the street because it was too tired"` vs. `"...too wide"`.
- **To Next Chapter (→ Ch 3: Data Curation & Optimization):** We now have the complete forward-pass blueprint of a modern Transformer block—but every single weight matrix inside those blocks starts as random noise. How do engineers curate trillions of clean tokens and steer updates across billions of parameters without crashing? → Hands off to **Chapter 3 (Data Curation & Optimization)**.

---

## 3. `<concept_locks>`

### Unlocked Here (Ch 2 Debut)
- Self-Attention (`Q`, `K`, `V` roles & $\mathrm{softmax}(QK^\top / \sqrt{d_k})V$ in plain English)
- $\sqrt{d_k}$ scaling intuition (stops dot products from spiking Softmax into saturation; no formal variance proof)
- Causal Masking ($-\infty$ upper triangle, $e^{-\infty} = 0$ lower-triangular map, parallel training without peeking)
- Left-vs-right padding-mask bug warning (2024 batched serving pitfall)
- Multi-Head Attention (`MHA`, parallel subspaces $d_h = d / H$, high-level `[B, H, T, d_h]` shape intuition)
- Convex-combination intuition (attention *blends* existing Value vectors; nonlinear feature synthesis happens in the MLP)
- Rotary Position Embedding (`RoPE`: 2D rotation matrix / clock-hand pairs encoding relative distance $n - m$; horizon-cliff warning)
- Residual Stream highway ($x + F(\mathrm{RMSNorm}(x))$)
- Pre-Norm vs. Post-Norm forward-signal stability (no gradient/Jacobian math!)
- RMSNorm (drop mean-centering vs. LayerNorm; simpler fused kernel)
- SwiGLU MLP (3-matrix gated dimmer switch: `gate`, `up`, `down`, $d_{ff} \approx \frac{8}{3}d$)
- Brief mention of massive activations / QK-Norm / peri-norm stability tweaks (2024–2025) as modern architecture evolution

### FORBIDDEN Until Later (Hard Concept Locks)
| Forbidden Concept | Locked Until | Allowed Here (If Any) |
| :--- | :--- | :--- |
| **Model Collapse, MinHash/LSH, Backprop, Pre-Norm gradient math (Jacobian products, identity Jacobian $\mathbf{I} + J_l R_l$, $\partial\mathcal{L}/\partial x_0$), AdamW, Muon, BF16/FP8, Grokking** | **Ch 3** | Say *only* that Pre-Norm stabilizes deep stacks (like a clean highway for signals across depth) without gradient equations or Jacobian products. |
| **Chinchilla vs. overtraining, Roofline model, `6ND` compute law, `16N` AdamW VRAM ledger, FSDP/ZeRO, TP/PP, Ring Attention, Async Checkpointing** | **Ch 4** | None. Strip `04-transformer.js` §3 (`6ND`), §4 (`16 bytes/param` VRAM table), and §6 (Llama 3 8B ledger). |
| **SFT, LoRA/QLoRA, RLHF, DPO/KTO, Model Taste, Sycophancy, Mode Collapse, RLVR/GRPO** | **Ch 5** | None. Strip LoRA/QLoRA box from `04-transformer.js` §4. |
| **FlashAttention, Prefill vs. Decode wall, KV Cache byte formula, PagedAttention, Chunked Prefill, RadixAttention, Speculative Decoding, Attention Sinks eviction** | **Ch 6** | **HARD BAN: NO FlashAttention in Ch 2!** Also strip `03-attention.js` §7 KV-cache GiB ledger and Attention Sinks eviction box. |
| **Quantization (AWQ/GPTQ/BitNet), 2:4 pruning, merging, distillation** | **Ch 7** | None. (No AWQ/SmoothQuant mechanics.) |
| **MoE, YaRN long context, iRoPE, RULER/NoLiMa, test-time compute, unfaithful CoT** | **Ch 8** | Mention only that models hit a RoPE horizon cliff beyond training length and need frequency scaling for long context (no YaRN/iRoPE derivations). |
| **Hybrid RAG, Context Engineering, 5-part agent loop, MCP/A2A** | **Ch 9** | None. |
| **Induction Heads, Superposition, SAEs, Persona Vectors, Alignment Faking, Contamination, Rule of 3** | **Ch 10** | **HARD BAN: NO Induction Heads in Ch 2!** Say only that attention heads specialize; Ch 10 dissects internal circuits. |
| **GQA / MQA / MLA architectural details, SSMs (Mamba), Diffusion LMs, ViT/CLIP, RVQ Audio Codecs** | **Ch 6 / Ch 11** | **NO GQA/MLA mechanics here.** Focus strictly on standard Multi-Head Attention (MHA). |
| **Access vs. Phenomenal Consciousness, Hard Problem, GWT/IIT/HOT** | **Ch 12** | None. |

---

## 4. Further-Maths-Capped Quantitative Anchors & Worked Mental Models

### A. Scaled Dot-Product Attention (`03-attention.js` §1, §5)
- **Running anchor sentence:** `"The animal didn't cross the street because it was too tired"` — does `"it"` point to `"animal"` or `"street"`?
- **Why not raw $XX^\top$?** Standalone words `"it"` and `"animal"` look completely different—comparing raw embeddings would always score `"it"` highest against *itself*. Splitting each token into three learned roles breaks symmetry:
  - **Query ($Q = XW_Q$):** what the current token seeks (*"which earlier singular noun am I referring to?"*).
  - **Key ($K = XW_K$):** the index label each token advertises (*"I am an animate singular noun"*).
  - **Value ($V = XW_V$):** the actual payload handed over on a match (*"a tired creature"*).
- **The core equation (read inside out, plain English):**
  $$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
  1. $QK^\top$ builds a **$T \times T$ score grid**—every token querying every token. *(Quadratic cost rule: double sequence length $T \rightarrow 4\times$ entries; quadruple $2\text{k} \to 8\text{k} \rightarrow 16\times$ entries.)*
  2. Divide by $\sqrt{d_k}$ to keep scores tame. **Intuition (no formal proof):** adding up $d_k$ numbers in a dot product naturally spreads them out. At typical head width $d_k = 128$, raw dot products routinely swing past $\pm 20$, spiking Softmax into all-or-nothing `0`s and `1`s where learning stalls. Dividing by $\sqrt{d_k}$ pulls those scores back into a well-behaved range.
  3. Row-wise Softmax converts each row into positive weights summing to `1.0`.
  4. Multiply by $V$ to take a **weighted blend (convex combination)** of Value vectors.
- **Crucial boundary:** Because every row is non-negative and sums to `1`, attention *routes and blends* existing Value vectors—it cannot invent nonlinear feature combinations on its own. That is why every Transformer block pairs Attention with an MLP right after it. Also: attention weights are *intermediate computation*, not causal explanations of model behavior.

### B. Causal Masking & The Padding Bug (`03-attention.js` §3)
- **Additive mask before Softmax:**
  $$M_{ij} = \begin{cases} 0, & i \ge j \\ -\infty, & i < j \end{cases}, \qquad A = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)$$
- **Why $-\infty$?** Because $e^{-\infty} = 0$, every future entry (`j > i`, the upper triangle) gets **exact weight `0`**, turning $A$ into a **lower-triangular** map. Every token can look left, never right—so every prefix in a training document is scored in a single parallel GPU pass with zero cheating.
- **Real-world 2024 bug warning (left- vs. right-padding):** When prompts of different lengths are batched with dummy pad tokens, several 2024 open-source serving pipelines left **right-padding** enabled (or forgot to set pad columns to $-\infty$). Single-prompt tests passed, while batched runs silently corrupted outputs because generated tokens attended across garbage pad vectors. Production fix: **left-padding** + explicit $-\infty$ pad mask + properly offset position IDs.

### C. Multi-Head Attention (`03-attention.js` §4)
- **Why multiple heads?** One head computes one similarity map at a time. Splitting hidden width $d$ into $H$ parallel heads (each width $d_h = d / H$) lets heads specialize simultaneously—e.g., Head 0 tracks subject–verb agreement, Head 1 resolves pronouns (`"it" → "animal"`), Head 2 tracks punctuation/structure—before concatenating back to width $d$ and mixing via $W_O$.
- **Single-line shape intuition (no long ledger):** For batch $B$, length $T$, width $d$, and heads $H$: project `[B, T, d]` → split into `[B, H, T, d_h]` → score `[B, H, T, T]` → blend Values `[B, H, T, d_h]` → merge back to `[B, T, d]`. *(Quick sanity anchor: at $d = 8, H = 2$, each head gets width $d_h = 4$; in Llama-scale models, $d = 4{,}096, H = 32 \Rightarrow d_h = 128$.)*

### D. Rotary Position Embedding — RoPE (`03-attention.js` §8)
- **Why order matters:** Pure dot-product attention is bag-of-words blind—shuffle a sentence and every token sees the exact same Keys.
- **Clock-hand rotation (A-level Further Maths 2D rotation matrix!):** Instead of stamping a rigid seat number onto each word, RoPE pairs up the $d_h$ coordinates into $d_h/2$ 2D pairs and rotates pair $j$ by angle $m\theta_j$:
  $$R_m = \begin{bmatrix}\cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta)\end{bmatrix}$$
  *(Speed schedule $\theta_j = b^{-2j/d_h}$: early pairs spin fast like second hands to track nearby word order; later pairs crawl like hour hands to track distant paragraphs.)*
- **Why only relative distance survives (intuitive, 1 line):** Rotating Query at position $m$ and Key at position $n$ only changes the *angle between them*:
  $$\langle R_m q, R_n k \rangle = q^\top R_{n - m} k$$
- **One quick $90^\circ$ clock-hand check:** Take $\theta = \pi/2$ and $q = k = [1, 0]^\top$. Put Query at $m = 2$ and Key at $n = 1$ (relative offset `n - m = -1`, a $-90^\circ$ gap) → dot product is **`0`**. Slide the entire sentence forward by 500 tokens ($m = 502, n = 501$) → offset is still `-1` → dot product is **still `0`**. Same position ($m = n$) → offset `0°` → dot product is **`1`**.
- **Base $b$ growth & horizon cliff:** Llama 2 (`b = 10,000`, 4k context) → Llama 3/3.1 (`b = 500,000`, 128k) → Qwen 2.5/3 (`b = 1,000,000`). Past the trained window, slow-rotating hands enter unseen angles and outputs fall off a cliff—motivating long-context frequency scaling (deferred to **Ch 8**).

### E. Inside One Modern Transformer Block (`04-transformer.js` §1–2, §5)
- **The Pre-Norm block equation (two sublayers on one shared highway):**
  $$u_l = x_l + \mathrm{MHA}\!\big(\mathrm{RMSNorm}_1(x_l)\big), \qquad x_{l+1} = u_l + \mathrm{SwiGLU}\!\big(\mathrm{RMSNorm}_2(u_l)\big)$$
  - Attention routes *between* tokens; SwiGLU transforms *inside* each token; the Residual Stream carries the running sum across every layer at constant shape `[B, T, d]`.
- **Pre-Norm vs. Post-Norm (forward-signal intuition, zero Jacobian proofs):** Classic 2017 Transformers placed normalization *after* the residual addition (Post-Norm), making deep stacks fragile and forcing long careful warmups (Xiong et al., 2020). Pre-Norm keeps the residual highway clean. Forward scalar feel: without a shortcut, shrinking a signal by `0.1` across 100 layers yields $0.1^{100} = 10^{-100}$ (dead); with `x + update`, the original signal survives intact. *(Scaling sublayer outputs around zero prevents the opposite blow-up—e.g., `+0.1` at every step would hit $1.1^{100} \approx 13{,}781$.)*
- **Why industry converged (2022–2026):** Meta's candid **OPT-175B** logbook (2022) exposed how fragile frontier runs were with older layouts; by 2024–2026, Llama 3/4, Mistral, Qwen 2.5/3, and DeepSeek-V3's dense layers converged on **Pre-Norm + RMSNorm + SwiGLU**.
- **RMSNorm vs. LayerNorm (tiny numerical intuition):** Classic LayerNorm subtracts the mean $\mu$, divides by standard deviation, and adds a bias $\beta$. **RMSNorm** drops mean-centering and $\beta$, simply dividing by the root mean square $\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}$ and scaling by a learned gain $\gamma$. Quick check on `x = (1, 2, 3, 4)`: $\text{RMS} = \sqrt{7.5} \approx 2.74 \Rightarrow (0.37, 0.73, 1.10, 1.46)$. One fewer pass over the vector = simpler, faster fused GPU kernel (with equal stability; Zhang & Sennrich 2019).
- **SwiGLU MLP (the gated dimmer switch):**
  $$\mathrm{SwiGLU}(x) = \big(\mathrm{SiLU}(xW_{\text{gate}}) \odot (xW_{\text{up}})\big) W_{\text{down}}$$
  Three matrices instead of two: `up` proposes candidate features, `gate` (smooth `SiLU` curve) dials each feature up or down based on the input, and `down` writes the result back onto the Residual Stream. To match a classic two-matrix $4d$ FFN budget ($8d^2$ params), modern designs set $d_{ff} \approx \frac{8}{3}d$ (rounded to multiples of 128/256 for hardware alignment). Together with $4d^2$ for MHA, one block is roughly $12d^2$ parameters—doubling width $d$ quadruples the block, doubling depth $L$ merely doubles it.
- **2024–2025 stability refinements (1 short paragraph, no heavy math):** *Massive Activations* (Sun et al., COLM 2024) showed <0.01% of fixed residual channels run ~1,000× larger than neighbors as implicit anchors; **Gemma 2** introduced attention logit soft-capping while **OLMo 2**, **Gemma 3**, and **Qwen 3** converged on **QK-Norm** (normalizing Q and K per head before the dot product).

---

## 5. Concrete Grounded Analogies (Strictly Max ONE per Chunk)

| Chunk | Analogy | Purpose & Restraint |
| :--- | :--- | :--- |
| **Chunk 1** | **A library index lookup** | `Q` is the question you bring to the desk, `K` is the label on each book's spine, and `V` is the content of the book you pull and blend. |
| **Chunk 2** | **A one-way curtain with parallel reading spotlights** | The causal mask drops a privacy curtain over future tokens so no one cheats; multiple heads aim separate spotlights at grammar, pronouns, and structure at the same time. |
| **Chunk 3** | **Clock hands spinning at different speeds** | Fast pairs track neighboring words (second hand); slow pairs track distant paragraphs (hour hand). Turning both clocks together preserves only the angle *between* them. |
| **Chunk 4** | **A shared assembly-line conveyor belt** | The Residual Stream carries each token down the factory at constant width; Attention passes notes *across* tokens, SwiGLU reshapes features *inside* each token, and RMSNorm keeps values on-scale before merging back. |
| **Chunk 5** | **A wired studio console with every dial set to random** | Every wire, fader, and safety circuit is now in place—yet until you feed data and tune the dials, it produces pure static. |

---

## 6. Verified Facts, Metrics & Citations (Full Ch 2 Source Dump — Zero Truncation)

### Core Grounded Claims
- `[Confirmed]` Vaswani et al. (2017) replaced sequential recurrence with pure self-attention so GPUs score all token relationships in parallel (`https://arxiv.org/abs/1706.03762`, `https://jalammar.github.io/illustrated-transformer/`).
- `[Confirmed]` Query (what a token seeks), Key (what label a token advertises), and Value (information delivered upon match) dynamically route context between positions (`https://www.3blue1brown.com/lessons/attention`, `https://www.3blue1brown.com/lessons/gpt`).
- `[Confirmed]` Causal masking zeroes out future positions during training so every prefix is trained in a single parallel pass (`https://nlp.seas.harvard.edu/annotated-transformer/`, `https://www.youtube.com/watch?v=kCc8FmEb1nY`).
- `[Confirmed]` Rotary Position Embedding (RoPE) rotates Q/K coordinate pairs like clock hands so dot products depend strictly on relative token distance rather than rigid index offsets (`https://blog.eleuther.ai/rotary-embeddings/`).
- `[Confirmed]` Modern Transformer blocks pair Pre-Norm RMSNorm with SwiGLU MLPs writing incremental updates onto a shared Residual Stream highway (`https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison`).

### Full Source Dump for `ch02` (25 Verified Sources from `agent_guideline.md`)

| # | Title | Outlet / Domain | Date | Type | Epistemic Tag | Direct URL / arXiv |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 3Blue1Brown — Attention in transformers | `3blue1brown.com` | See source | Technical Explainer / Reference | `[Confirmed]` | https://www.3blue1brown.com/lessons/attention |
| 2 | 3Blue1Brown — Transformers, the tech behind LLMs | `3blue1brown.com` | See source | Technical Explainer / Reference | `[Confirmed]` | https://www.3blue1brown.com/lessons/gpt |
| 3 | 2020, Xiong et al. | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2002.04745 |
| 4 | 2023 Scaling Vision Transformers paper | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2302.05442 |
| 5 | Gemma 2 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2408.00118 |
| 6 | Gemma 3 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2503.19786 |
| 7 | Kimi k1.5: Scaling Reinforcement Learning with LLMs paper | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2501.12599 |
| 8 | LongFormer paper in 2020 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2004.05150 |
| 9 | MatFormer | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2310.07707 |
| 10 | OLMo 2 | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2501.00656 |
| 11 | The Impact of Positional Encoding on Length Generalization in Transformers | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2305.19466 |
| 12 | Vaswani et al. (2017) — Attention Is All You Need | `arxiv.org` | See source | Primary Paper / Preprint | `[Confirmed]` | https://arxiv.org/abs/1706.03762 |
| 13 | previously | `arxiv.org` | See source | Primary Paper / Preprint (Subsource) | `[Confirmed]` | https://arxiv.org/abs/2502.16982 |
| 14 | Rotary Embeddings: A Relative Revolution - EleutherAI Blog | `blog.eleuther.ai` | See source | Technical Explainer / Reference | `[Confirmed]` | https://blog.eleuther.ai/rotary-embeddings |
| 15 | Gemma 3n | `developers.googleblog.com` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://developers.googleblog.com/en/introducing-gemma-3n |
| 16 | OLMo 2 team released a 32B variant | `huggingface.co` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://huggingface.co/allenai/OLMo-2-0325-32B-Instruct |
| 17 | SmolLM3 | `huggingface.co` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://huggingface.co/blog/smollm3 |
| 18 | attend to every other token | `huggingface.co` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://huggingface.co/blog/Esmail-AGumaan/attention-is-all-you-need |
| 19 | model card | `huggingface.co` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503 |
| 20 | Jay Alammar — The Illustrated Transformer | `jalammar.github.io` | See source | Technical Explainer / Reference | `[Confirmed]` | https://jalammar.github.io/illustrated-transformer |
| 21 | Sebastian Raschka — The Big LLM Architecture Comparison | `magazine.sebastianraschka.com` | 2026-11-23T18:37:05.430Z | Technical Explainer / Reference | `[Confirmed]` | https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison |
| 22 | 2026 07 28 investigating ai propensities after incidents (cited in metr.org) | `metr.org` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://metr.org/blog/2026-07-28-investigating-ai-propensities-after-incidents |
| 23 | Harvard NLP — The Annotated Transformer | `nlp.seas.harvard.edu` | See source | Technical Explainer / Reference | `[Confirmed]` | https://nlp.seas.harvard.edu/annotated-transformer |
| 24 | submit?url=https%3A%2F%2Farxiv.org%2Fabs%2F2510.20270&title=ImpossibleBench%3A+Measuring+LLMs%27+Propensity+of+Exploiting+Test+Cases | `reddit.com` | See source | Primary Lab / Eval Blog (Subsource) | `[Confirmed]` | https://reddit.com/submit?url=https%3A%2F%2Farxiv.org%2Fabs%2F2510.20270&title=ImpossibleBench%3A+Measuring+LLMs%27+Propensity+of+Exploiting+Test+Cases |
| 25 | Let's build GPT: from scratch, in code, spelled out. - YouTube | `youtube.com` | See source | Community / Forum / Video / Tracker | `[Confirmed]` | https://www.youtube.com/watch?v=kCc8FmEb1nY |

---

## 7. Chunk-by-Chunk Beat Outline (Target: 3,750–4,300 Words)

### Chunk 1 (750–850w): The Library-Lookup Engine (Q, K, V)
- **Hook:** Return to Ch 1's hanging `"it"` inside `"The animal didn't cross the street because it was too tired"`. Explain why comparing raw embeddings directly ($XX^\top$) fails (`"it"` always looks most like itself).
- **Vaswani et al. (2017) Context:** Replacing sequential recurrence with parallel pairwise attention across the whole sequence.
- **Q / K / V (Library Analogy):** Three learned projections split each token into question (`Q`), spine label (`K`), and content payload (`V`).
- **Equation in Plain English:** $\mathrm{softmax}(QK^\top / \sqrt{d_k})V$ — score grid ($T \times T$, quadratic cost note: $2\text{k} \to 8\text{k} \Rightarrow 16\times$ entries), why $\sqrt{d_k}$ keeps scores from spiking Softmax (`±20` at `d_k = 128`) *without* formal variance proof, row-wise Softmax, and weighted Value blend (convex-combination boundary).

### Chunk 2 (750–850w): Arrow of Time & Parallel Spotlights
- **Causal Masking (Privacy-Curtain Analogy):** Set future logits (`j > i`) to $-\infty$ before Softmax; $e^{-\infty} = 0$ creates a lower-triangular matrix so every prefix trains in one parallel pass with zero peeking.
- **2024 Production Warning:** Left- vs. right-padding mask bugs in batched serving—why right-padding silently leaks garbage vectors into generated tokens.
- **Multi-Head Attention (`MHA`):** Split width $d$ into $H$ parallel subspaces ($d_h = d / H$) so specialized spotlights track grammar, pronouns, and structure simultaneously, then concatenate and blend via $W_O$. Include a crisp single-line tensor-shape flow (`[B, T, d] → [B, H, T, d_h] → [B, H, T, T] → [B, T, d]`). *No GQA/MLA; no FlashAttention; no Induction Heads.*

### Chunk 3 (750–850w): Clock Hands for Relative Distance (RoPE)
- **The Order Blindness Problem:** Without positional info, dot-product attention treats a shuffled sentence as identical.
- **Clock-Hand Geometry (RoPE):** Pair up coordinates and rotate each 2D pair with standard Further Maths rotation matrices $R_m$ at speeds $\theta_j = b^{-2j/d_h}$ (second hand for nearby words, hour hand for distant paragraphs).
- **Relative-Offset Invariance:** Show $\langle R_m q, R_n k \rangle = q^\top R_{n-m} k$ intuitively with the 1-step $90^\circ$ example (`m=2, n=1` and `m=502, n=501` both yield `0`).
- **Base $b$ & Horizon Cliff:** Llama 2 (`10,000`) → Llama 3/3.1 (`500,000`) → Qwen 2.5/3 (`1,000,000`). Warn that stepping beyond trained rotation angles causes abrupt collapse—deferring frequency-scaling fixes (YaRN/iRoPE) to **Ch 8**.

### Chunk 4 (750–900w): Inside One Transformer Block
- **Conveyor-Belt Architecture (Residual Stream):** $u_l = x_l + \mathrm{MHA}(\mathrm{RMSNorm}_1(x_l))$ and $x_{l+1} = u_l + \mathrm{SwiGLU}(\mathrm{RMSNorm}_2(u_l))$. Attention routes *between* tokens; MLP transforms *inside* each token; both read from and add back onto the constant-width stream.
- **Pre-Norm vs. Post-Norm:** Forward-signal stability (why 2017 Post-Norm was fragile and 2022 OPT-175B logbook pushed the field to Pre-Norm + RMSNorm + SwiGLU). Zero Jacobian proofs or gradient derivatives!
- **RMSNorm vs. LayerNorm:** Dropping mean-centering and bias $\beta$ for one simpler, faster kernel (`x = (1,2,3,4)` quick RMS check).
- **SwiGLU MLP:** 3-matrix gated dimmer switch (`gate`, `up`, `down`), $d_{ff} \approx \frac{8}{3}d$ matching classic $8d^2$ budget.

### Chunk 5 (750–850w): Stacking Blocks & The Untrained Machine
- **Depth & Width Intuition:** Stacking dozens of identical blocks turns raw token coordinates into abstract sentence structure (simple scaling insight: doubling width $d$ quadruples each block's $\sim 12d^2$ size; doubling depth $L$ only doubles it—no Llama 3 8B ledger!).
- **2024–2026 Architecture Checkpoints:** Brief tour of modern stabilizers (Massive Activations, Gemma 2 soft-capping, OLMo 2 / Gemma 3 / Qwen 3 **QK-Norm** and peri-norm) via Sebastian Raschka's architecture comparison.
- **The Untrained Studio Console (Cliffhanger → Ch 3):** Every cable is wired cleanly from raw bytes (Ch 1) through dozens of Pre-Norm SwiGLU + RoPE attention blocks (Ch 2) back out to vocabulary logits. Yet every weight starts as random noise. How do you curate trillions of clean tokens—avoiding poisoned loops—and nudge billions of parameters downhill without exploding? → **Chapter 3: Data Curation & Optimization.**

---

## 8. Explicit Strip List (DO NOT Import from Legacy Modules)

| Legacy Source | Bloat / Premature Math / Out-of-Scope Material to STRIP | Where It Belongs (If Anywhere) |
| :--- | :--- | :--- |
| `03-attention.js` | §1 Optional box: **dot-product variance theorem proof** & Softmax-derivative saturation calculus | Cut (keep intuitive `±20` at `d_k = 128` rule only) |
| `03-attention.js` | §2 **Both $2 \times 2$ hand-worked attention matrix drills** | Cut (keep plain-English Q/K/V flow) |
| `03-attention.js` | §4 Full 7-row tensor shape ledger & `(B=2, T=3, d=8, H=2)` hand-check drill | Simplify to 1-line flow intuition |
| `03-attention.js` | §5 **Orthogonal projection idempotence proof** ($A^2 \ne A$, bilinear form $x^\top W_Q W_K^\top x$) | Cut (keep 1-sentence convex-combination boundary) |
| `03-attention.js` | §6 **FlashAttention** (tiling, SRAM, online Softmax, HBM `O(T^2 d_h^2 / M)`) | **Ch 6** (HARD BAN in Ch 2!) |
| `03-attention.js` | §6 **Induction Heads** (2-layer previous-token + induction relay, ICL) | **Ch 10** (HARD BAN in Ch 2!) |
| `03-attention.js` | §7 **KV Cache GiB ledger, GQA, MQA, MLA, Attention Sinks eviction** (`StreamingLLM`, `gpt-oss` virtual sink) | **Ch 6** (KV/sinks/GQA) & **Ch 11** (MLA) |
| `03-attention.js` | §8 Complex-number rotation proof box & YaRN/iRoPE details | Cut proof; YaRN/iRoPE → **Ch 8** |
| `03-attention.js` | §9 Review checks & all 8 self-test quizzes | Cut |
| `04-transformer.js` | §1 **Jacobian-product proof** ($\prod(\mathbf{I} + J_l R_l)$, spectral norm, $\partial\mathcal{L}/\partial x_0$, Post-Norm Jacobian chain) | **Ch 3** (Pre-Norm gradient math locked to Ch 3!) |
| `04-transformer.js` | §2 Matrix-by-matrix exact parameter spreadsheet & weight-tying deep dive | Simplify to `~12d^2` scaling intuition only |
| `04-transformer.js` | §3 **`6ND` FLOPs derivation** ($2N$ forward + $4N$ backward GEMMs) | **Ch 4** |
| `04-transformer.js` | §4 **`16N` AdamW VRAM table** (7B = 112 GB vs. 80 GB A100), **LoRA/QLoRA** box, 1.5B 4-bit laptop sizing | **Ch 4** (VRAM), **Ch 5** (LoRA/QLoRA), **Ch 7** (quantization) |
| `04-transformer.js` | §6 **Entire Llama 3 8B end-to-end audit spreadsheet** (`8.03B`, `6.8e23` FLOPs, `128.5 GB` VRAM) | Cut (explicitly stripped per Ch 2 map) |
| `04-transformer.js` | All 4 self-test quizzes & fill-in-the-blank quiz | Cut |
