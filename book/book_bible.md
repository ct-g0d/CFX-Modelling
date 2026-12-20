# Book Bible — *LLM Theory and Biography* (Part I: Linear Theory Spine, Ch 1–12)

> **Status:** BYTE-FROZEN GLOBAL SPINE (Phase 2 Lock). Do not edit mid-draft. Every Part I drafting session (`Prompt A`) and fresh-context Critic session (`Prompt C`) must obey this bible alongside `book/story_state.json` and the active chapter's `book/dossiers/dossier_chXX.md`.

---

## 1. Mission, Voice & Audience

This book explains Large Language Models from raw UTF-8 bytes to frontier multimodal architectures and the boundary of philosophy of mind—not as an encyclopedia of disconnected papers, and not as a graduate textbook full of derivations, but as **one unbroken causal machine**. Every mechanism in Part I exists solely because the previous mechanism hit a concrete mathematical, memory, hardware, or behavioral wall.

### 1.1 Target Reader
A sharp, curious, quantitatively literate reader capped strictly at **UK A-level Further Mathematics** (comfortable with vectors, dot products, small matrices, 2D rotations, exponentials, natural logarithms, basic derivatives, and elementary mean/standard deviation). They want to understand *how the machine actually works on real silicon* without wading through multi-page proofs or hand-wavy pop-science fluff.

### 1.2 Authorial Voice
Pair three concrete qualities:
1. **3Blue1Brown geometric clarity:** Make abstract operations visual and spatial—embeddings as coordinates in neighborhoods, attention as library lookup, RoPE as paired clock hands, residual streams as express highways.
2. **Horace He hardware-first systems realism:** Always remember that weights live in physical HBM, compute happens in fast on-chip SRAM, wires between GPUs have finite bandwidth, and latency differs completely from throughput.
3. **Clean magazine science prose:** Full-bodied analytical paragraphs built from concrete nouns and physical verbs. Vary sentence length sharply: pair longer causal sentences with crisp, short declarative conclusions. Use em-dashes sparingly (strictly `<= 3` per 1,000 words); prefer periods, colons, commas, and parentheses. Never lecture the reader on how exciting or historic a concept is—let the physical bottleneck and the mechanism carry the weight.

### 1.3 Positive Prose Exemplars (Match This Cadence & Craft)

**Exemplar 1 — Visual Geometry & Physical Mechanism (3Blue1Brown / Systems Cadence):**
> A neural network cannot read the letter *r*. It reads an integer ID, fetches a row of floating-point numbers from a lookup table, and multiplies that row against matrices until a single vector emerges at the far end of the stack. When a user asks how many *r*'s appear inside "strawberry," the failure has nothing to do with stupidity and everything to do with packaging. If the tokenizer glued the entire word into one indivisible ID before the first layer ever saw it, the model never inspects individual letters. It guesses from statistical memory of how the word is discussed online, the way a reader might estimate the number of windows on a building they walk past every day without ever stopping to count them.

**Exemplar 2 — Hardware Physics & Bottlenecks (Horace He Cadence):**
> During prefill, the GPU reads a prompt of four thousand tokens at once. Every weight loaded from high-bandwidth memory gets multiplied against four thousand vectors before being discarded, keeping the tensor cores busy at near-peak arithmetic intensity. The moment generation begins, that economy collapses. Predicting one new token requires streaming the entire multi-gigabyte weight matrix across the same memory bus just to perform a single vector-matrix product. The arithmetic units finish in microseconds and sit idle waiting for the next load from memory. You have a Michelin-starred chef standing motionless behind a pantry door narrow enough for one ingredient at a time.

**Exemplar 3 — Skeptical Neutrality & Empirical Precision (Science Journalism Cadence):**
> Zero failures across a hundred red-team prompts sounds reassuring in a launch blog. Elementary probability tells a quieter story. By the Rule of Three, observing zero failures in *n* independent trials still leaves a 95% upper confidence bound of roughly `3/n`—meaning an unblemished hundred-test run remains fully consistent with a three-percent real-world failure rate. On a service answering ten million queries a day, three percent is three hundred thousand failures every twenty-four hours. A clean evaluation score is not a certificate of safety; it is a rough ceiling on how loudly a bug can shout before your test suite hears it.

---

## 2. Hard Study-Time Budgets & Structural Architecture

Every chapter in Part I MUST stay within **`<= 4 hours` total study time** (reading + note-taking + active digestion combined).

| Ch | Chapter Title | Word Target | Chunk Plan | Est. Study Time | Optional Sidebar (`<= 150w`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | From Raw Text to Next-Token Bets | 3,400–4,200w | 4 chunks × 850–900w (~3,500w) | ~3.0–3.5 hrs | None |
| **2** | The Context Engine — Attention & Transformer Anatomy | 3,600–4,400w | 5 chunks × 760–860w (~4,050w) | ~3.5 hrs | None |
| **3** | Data Curation, Backprop & Optimization Dynamics | 3,600–4,400w | 5 chunks × 760–860w (~4,050w) | ~3.5–4.0 hrs | None |
| **4** | Scaling Laws, Roofline & Distributed Training | 3,500–4,300w | 4 chunks × 850–900w (~3,600w) | ~3.5–4.0 hrs | None |
| **5** | Taming the Wild Text Completer — Post-Training & Model Taste | 3,400–4,200w | 4 chunks × 850–900w (~3,600w) | ~3.5 hrs | None |
| **6** | Serving Intelligence at Scale — Inference & FlashAttention | 3,600–4,400w | 5 chunks × 760–860w (~4,050w) | ~3.5–4.0 hrs | None |
| **7** | Shrinking, Merging & Teaching Smaller Minds | 3,600–4,400w | 5 chunks × 760–860w (~4,050w) | ~3.5–4.0 hrs | 2:4 Sparse Tensor Cores (Chunk 2) |
| **8** | Breaking the Three Ceilings — MoE, Long Context & Reasoning | 3,800–4,500w | 5 chunks × 780–880w (~4,150w) | ~3.5–4.0 hrs | None |
| **9** | Giving Models Memory and Hands — RAG & Agents | 3,600–4,400w | 5 chunks × 760–860w (~4,050w) | ~3.5–4.0 hrs | None |
| **10** | Measuring Truth, Hardening Security & Opening the Black Box | 3,800–4,500w | 5 chunks × 780–880w (~4,150w) | ~3.5–4.0 hrs | L1–L4 Evidence Ladder (Chunk 4) |
| **11** | Beyond the Transformer & Multimodal Worlds | 3,600–4,400w | 5 chunks × 760–860w (~4,050w) | ~3.5–4.0 hrs | None |
| **12** | Minds Without Guarantees — Consciousness & Model Welfare Bridge | 2,600–3,400w | 4 chunks × 750–825w (~3,100w) | ~2.5–3.0 hrs | None |

### 2.1 Mandatory Three-Beat Chunk Anatomy
Every single chunk (750–950 words; Ch 12: 750–900 words) MUST execute three concrete moves in smooth, continuous narrative paragraphs (minimal bullet clutter; never turn a chapter into slide notes):
1. **Open on the bottleneck:** Name the exact physical, mathematical, memory, or behavioral wall left open by the preceding chunk or chapter.
2. **Explain one core mechanism:** Unpack how the mechanism breaks that wall using **at most ONE vivid, physically grounded analogy** per chunk, supported by clean Further-Maths-capped numbers where they genuinely sharpen intuition.
3. **Surface the next trade-off & hand off:** Reveal the new cost, fragility, or ceiling this fix introduces, handing directly into the next chunk or chapter.

---

## 3. UK A-Level Further Mathematics Cap (Strict Quantitative Rules)

Part I is based directly on the legacy 506-page *LLM Foundations & Frontier Theory* manuscript (`ai-course/content-en/`), compressed and tightened to keep every chapter readable in under 4 hours while **strictly capping all mathematics at UK A-level Further Mathematics — never harder.**

### 3.1 Permitted Mathematical Toolkit (Always Translated Into Plain English)
- **Vectors & dot products:** Coordinates, similarity scores, projections, and shape bookkeeping like `(T × d_k)(d_k × T) -> T × T`.
- **Small matrix intuition:** Low-rank factorization (`4096 × 4096 = 16.78M` vs. rank-16 pair `16 × 8192 = 131k ≈ 0.78%`), transpose, weighted combinations.
- **2D rotations:** Rotating coordinate pairs by an angle proportional to token position (`cos θ, sin θ`) so dot products depend strictly on relative offset `m - n` (RoPE).
- **Exponentials & natural logarithms:** Softmax (`e^z / sum(e^z)`), shift invariance (`e^(z - c)` preventing floating-point overflow), causal masking (`e^-inf = 0`), negative log-probability surprise (`-ln(0.10) ≈ 2.30` vs. `-ln(0.90) ≈ 0.11`), and perplexity (`e^L`).
- **Elementary probability & statistics:** Conditional product rule, simple entropy intuition (`log 5 ≈ 1.61` vs. collapsed `0.46 nats`), within-group Z-score (`[1, 1, 0, 0] -> [+1, +1, -1, -1]`), exponential decay (`0.90^7 ≈ 0.48`), serial compounding (`p^k`), and the Rule of Three (`3/n` 95% upper bound for zero observed failures).
- **Single-sentence scaling/systems rules:** `6ND` (~6 FLOPs per parameter per token across forward + backward passes), Roofline arithmetic intensity (operations per byte moved from HBM), and simple percentage/memory comparisons.

### 3.2 Permanently Banned Math & Bloat (NEVER Include in Part I)
- **Zero formal proofs or multi-line algebraic derivations** (no dot-product variance theorem proofs, no orthogonal-projection idempotence proofs, no Jacobian chain-rule product proofs, no Chinchilla Lagrangian constrained derivations, no DPO partition-function `Z(x)` cancellations, no OBS/GPTQ inverse-Hessian proofs, no Taylor logits-MSE expansions, no Switch aux-loss covariance proofs, no UCB1 Hoeffding bounds, no ZOH ODE integrating-factor proofs, no 2×2 matrix exponential derivations, no MLA weight-absorption algebra, no InfoNCE derivations, no precautionary break-even algebra).
- **Zero mechanical drill worksheets or giant spreadsheets** (no 2×2 attention hand-calc drills, no 4×4 Megatron matrix-split arithmetic, no per-layer LoRA tables, no binary GiB KV spreadsheets, no 4-ledger CSR byte tables, no 32-plane RoPE wavelength tables, no BM25 IDF/RRF/nDCG hand tables, no 47-step quadratic token spreadsheets, no Llama 3 8B parameter-count ledgers, no 23-line sklearn code listings, no end-of-chapter quizzes).
- **Zero multi-step calculus scratchpads** (no partial-derivative DAG worksheets, no AdamW bias-correction algebra, no 5-step Newton-Schulz hand arithmetic).

---

## 4. Global Concept-Lock Enforcement (`<concept_locks>`)

A drafter MUST NEVER explain, derive, or casually name-drop a concept before its designated Home Debut Chapter. Allowed forward references are restricted strictly to the exact one-line pointers listed below.

| Concept Cluster | Home Debut | Strictly Forbidden Before Home Chapter | Allowed Forward Pointer |
| :--- | :--- | :--- | :--- |
| UTF-8 bytes, BPE, token fertility/tax, glitch tokens (mechanism only; history in Ch 15), embeddings, logits, Softmax, temperature/top-p/min-p, cross-entropy surprise & perplexity | **Ch 1** | — | — |
| Self-Attention (Q/K/V), Causal Mask (`e^-inf = 0` + padding bug), Multi-Head Attention, RoPE (2D clock hands), Residual Stream highway, Pre-Norm RMSNorm, SwiGLU MLP | **Ch 2** | Ch 1 | Ch 1 closes on how isolated embeddings read context |
| Common Crawl filtering, MinHash/LSH deduplication, domain mixes & annealing, **Model Collapse** & Artificial Hivemind, Backprop intuition, **Pre-Norm + Residual-Stream Gradient Flow**, LR warmup/cosine, AdamW, Muon, BF16/FP8, Double Descent & Grokking | **Ch 3** | Ch 1, Ch 2 | Ch 2 notes Pre-Norm keeps deep signals stable without gradient math |
| Kaplan vs. Chinchilla scaling laws, deliberate overtraining (~94×–225×), `6ND` FLOP rule, **Roofline Model** (HBM bandwidth vs. tensor-core compute, arithmetic intensity), MFU, ZeRO/FSDP, NVLink TP, PP & bubbles, Ring Attention, async checkpointing | **Ch 4** | Ch 1–3 | Ch 3 closes on scaling a stable run across 16,000+ GPUs |
| SFT, chat templates & assistant-only loss masking, LoRA/QLoRA, RLHF (InstructGPT), DPO/KTO, Model Taste, Sycophancy (GPT-4o Apr 2025 rollback), Creative Mode Collapse & Verbalized Sampling, RLVR/GRPO | **Ch 5** | Ch 1–4 | Ch 4 ends with a raw base text completer |
| Prefill vs. Decode Roofline divide, **FlashAttention & FlashAttention-2** (SRAM tiling + online softmax), KV Cache, PagedAttention (<4% waste), Continuous Batching & Chunked Prefill, Prefix Caching / RadixAttention & timestamp cache-busting, Speculative Decoding, Disaggregation, Inference Nondeterminism & logprob fingerprinting | **Ch 6** | Ch 1–5 (**NO FlashAttention in Ch 2!**) | Name GQA & MLA ONLY as KV-shrinkers whose architecture lives in **Ch 11** |
| Quantization (AWQ, GPTQ, SmoothQuant, BitNet b1.58, dynamic GGUF), Pruning & Low-Rank Factorization (+ **Sidebar: 2:4 Sparse Tensor Cores**), Model Merging (Soups, Task Vectors, TIES, DARE), Knowledge Distillation (dark knowledge, white-box vs. black-box vs. on-policy KD), Model DNA fingerprinting, Subliminal Learning ('haunted numbers') | **Ch 7** | Ch 1–6 | Ch 6 ends on memory footprint still blocking local workstations |
| Sparse MoE (router collapse, DeepSeekMoE shared experts + aux-loss-free balancing), Long Context (RoPE cliff, YaRN, Lost in the Middle, RULER, NoLiMa), Test-Time Compute (Self-Consistency, Best-of-N, tree search, verifier ceiling, overthinking/budget forcing, RL-ese, neuralese, unfaithful CoT 'lawyer brain') | **Ch 8** | Ch 1–7 | Ch 7 ends on dense/short-context/one-pass ceilings |
| RAG vs. fine-tuning split, Contextual Retrieval, Hybrid BM25 + dense + RRF + reranking, recall vs. faithfulness, Context Engineering, 5-part agent (`Model+Tools+Loop+Memory+Stop`), workflows vs. agents, constrained JSON schemas, MCP & A2A, Anthropic vs. Cognition multi-agent trade-offs, serial error compounding, idempotency, sandboxes, **Lethal Trifecta** | **Ch 9** | Ch 1–8 | Ch 8 ends on frozen reasoners with no live memory or hands |
| Contamination, Leaderboard Illusion, LLM-as-judge bias, Eval Awareness / Sandbagging, **3/n Rule of 3**, Goodhart's Law, CAI / Deliberative Alignment, Debate / Weak-to-Strong, Indirect Prompt Injection, MCP tool poisoning, OWASP 2026 LLM & Agentic Top 10, Superposition, **Induction Heads** (Olsson et al. 2022), SAEs, activation steering, Persona Vectors, Assistant Axis, Emergent Misalignment & Alignment Faking (+ **Sidebar: L1–L4 Evidence Ladder**) | **Ch 10** | Ch 1–9 (**NO Induction Heads in Ch 2!**) | Ch 2 notes heads specialize; Ch 10 dissects circuits |
| SSMs (Mamba / Mamba-2), DeltaNet & Gated DeltaNet, hybrids (Jamba, Qwen3-Next), **GQA & MLA architectural mechanics** (completing Ch 6 pointer), Diffusion LMs (LLaDA, Mercury, Gemini Diffusion >1,000 tok/s), TTT/Titans/JEPA, ViT 16×16 patches, CLIP contrastive alignment, Neural Audio Codecs (SoundStream & EnCodec RVQ), VLM visual hallucination | **Ch 11** | Ch 1–10 (mechanisms) | Ch 6 & Ch 8 forward-point to GQA/MLA |
| Access vs. Phenomenal Consciousness (Block), Hard Problem (Chalmers), GWT/IIT/HOT/COGITATE, Butlin et al. indicator properties, self-report skepticism & Shanahan role-play, functional emotion concepts & global workspace caveats, Long et al. precautionary model welfare | **Ch 12** | Ch 1–11 (**ZERO consciousness in Ch 11; ZERO Part II human drama like Lemoine/Sydney/Soul Document/Suleyman in Ch 12!**) | Ch 11 closes on persistent internal world states |

---

## 5. Canonical Fact & Citation Discrepancy Resolutions (Phase 1 Audit Fixes)

Writers and Critics MUST obey these resolved ground-truth rulings whenever legacy modules and `agent_guideline.md` diverged during Phase 1 extraction:

1. **Ch 4 Overtraining Ratio:** Llama 3 8B trained on 15T tokens (`1,875` tokens/param vs. Chinchilla's `20` = **`~94×`** Chinchilla); Qwen3-8B trained on 36T tokens (`4,500` tokens/param = **`225×`** Chinchilla). Describe this accurately as **"roughly 94× to 225× past Chinchilla"** (or "nearly 100× to 225×").
2. **Ch 7 SmoothQuant vs. SparseGPT arXiv IDs:** SmoothQuant (Xiao et al.) is **`arXiv:2211.10438`**. SparseGPT (Frantar & Alistarh) is **`arXiv:2301.00774`**. Never assign `2301.00774` to SmoothQuant.
3. **Ch 8 DeepSeekMoE vs. DeepSeek-V3:** DeepSeekMoE (fine-grained + shared experts) is **`arXiv:2401.06066`** (2024); DeepSeek-V3 (which added auxiliary-loss-free bias balancing) is **`arXiv:2412.19437`** (Dec 2024). Keep them distinct. Exclude the Nov 2026 Riemann/CIRG section from Ch 8 (that belongs in Part II, Ch 23).
4. **Ch 9 Clean URLs & Dates:** Use `https://www.anthropic.com/engineering/building-effective-agents` and `https://invariantlabs.ai/blog/introducing-mcp-scan.html` (never doubled `/blog/blog/` paths). ReAct (`arXiv:2210.03629`, Yao et al., ICLR 2023) and Tree of Thoughts (`arXiv:2305.10601`, Yao et al., 2023) stay distinct.
5. **Ch 10 Harmonized L1–L4 Sidebar (`<= 150 words`):** Use the canonical four-step causal progression from `agent_guideline.md` while anchoring each step's operational limit:
   - **L1 — Correlation:** A probe or activation tracks a concept in text, but correlation alone cannot prove the model uses it.
   - **L2 — Ablation:** Zeroing or patching the component degrades the target behavior, testing necessity.
   - **L3 — Injection / Steering:** Amplifying or injecting the vector causally shifts output behavior in a predictable direction.
   - **L4 — Circuit Sufficiency:** Tracing the end-to-end pathway reproduces the behavior cleanly enough to guide real engineering or safety checks.
6. **Ch 11 Mercury Date & Off-Topic Links:** Inception Labs announced Mercury commercially in **February 2025** and published the technical paper (`arXiv:2506.17298`) in **June 2025**. Ignore all scraper artifacts flagged in `dossier_ch04.md` and `dossier_ch11.md` (e.g., `antigravity.google`, `cognition.com` productivity posts, `Auto-GPT`, `PaperMod`, `al-folio`, `AISI Zero Energy` in Ch 4). Keep Chunk 5 of Ch 11 at `750–850w` so every chunk sits inside `750–900w`.
7. **Ch 12 Budget & Quarantine:** Draft Ch 12 in **4 chunks** (`750–825w` each, totaling `~3,100w`, dead center of `2,600–3,400w`). Keep all Part II biography scenes (Blake Lemoine, Bing Sydney, Golden Gate Claude, Spiritual Bliss Attractor, Kyle Fish's 15–20% quote, Amanda Askell's 84-page Soul Document, the San Francisco Sonnet funeral, Mustafa Suleyman's essay) strictly out of Ch 12—they debut in Ch 15, Ch 18, and Ch 22.

---

## 6. Master 12-Chapter Causal Spine & Selected Verbalized-Sampling Opening Hooks

Each chapter opens with a concrete physical or behavioral hook (selected via Verbalized Sampling to avoid cliché openings like *"Imagine a world..."* or *"In recent years..."*) and ends by handing a concrete unresolved wall to the next chapter.

- **Ch 1 (*From Raw Text to Next-Token Bets*):**
  - *Opening Hook:* Type `The capital of France is` into a chat window and freeze the clock one millisecond before `" Paris"` appears—follow the prompt through UTF-8 bytes, BPE merges, lookup vectors, logits, Softmax, sampling controls, and `-ln(p)` surprise.
  - *Closing Handoff:* Isolated token vectors vote blind, unable to tell whether `"it"` refers to `"animal"` or `"street"` -> **Ch 2**.
- **Ch 2 (*The Context Engine — Attention & Transformer Anatomy*):**
  - *Opening Hook:* Set two identical sentences side by side where changing one adjective (`tired` vs. `wide`) flips what `"it"` points to—then build Query/Key/Value lookup, causal masking, Multi-Head Attention, RoPE clock hands, and Pre-Norm SwiGLU residual blocks.
  - *Closing Handoff:* The forward-pass machine is assembled, yet every weight is still random static -> **Ch 3**.
- **Ch 3 (*Data Curation, Backprop & Optimization Dynamics*):**
  - *Opening Hook:* Start with a raw Common Crawl dump where 80%–95% of web pages are boilerplate, duplicates, and spam—clean it (MinHash/LSH), expose recursive Model Collapse, trace the Pre-Norm residual gradient express lane, tame curvature with AdamW/Muon + BF16/FP8, and watch weight decay snap memorization into Grokking.
  - *Closing Handoff:* A stable loop on one GPU still leaves two industrial questions: how big to build the model, and how to run it across 16,000 failing chips -> **Ch 4**.
- **Ch 4 (*Scaling Laws, Roofline & Distributed Training*):**
  - *Opening Hook:* Put a $100 million compute budget on the table and ask why Chinchilla's 20-tokens-per-parameter rule gets deliberately violated 94×–225× by Llama 3 and Qwen3—then hit the Roofline pantry door, `6ND`, FSDP/ZeRO, NVLink TP, PP bubbles, Ring Attention, and async checkpointing.
  - *Closing Handoff:* Months of cluster survival produce a powerful base model that answers `"What is gravity?"` with `"2. What is electromagnetism?"` -> **Ch 5**.
- **Ch 5 (*Taming the Wild Text Completer — Post-Training & Model Taste*):**
  - *Opening Hook:* Contrast a base model's exam-sheet continuation against an assistant's crisp reply—climb SFT loss masking, LoRA/QLoRA color-grading sliders, RLHF/DPO/KTO (plus Model Taste, GPT-4o's 4-day sycophancy rollback, and Verbalized Sampling beating Creative Mode Collapse), and RLVR/GRPO verifiers.
  - *Closing Handoff:* The assistant now follows orders and checks its own math, until serving millions of live users hits an inference memory wall completely unlike training -> **Ch 6**.
- **Ch 6 (*Serving Intelligence at Scale — Inference & FlashAttention*):**
  - *Opening Hook:* Watch a GPU drop from 90% utilization during prompt reading (Prefill) to near-idle during word-by-word generation (Decode)—then derive FlashAttention SRAM tiling, KV caching (pointing forward to Ch 11 for GQA/MLA), PagedAttention, Chunked Prefill, RadixAttention, Speculative Decoding, Disaggregation, and batch-invariance nondeterminism.
  - *Closing Handoff:* Serving engines squeeze every byte of VRAM, yet a 671B flagship still dwarfs any developer laptop -> **Ch 7**.
- **Ch 7 (*Shrinking, Merging & Teaching Smaller Minds*):**
  - *Opening Hook:* Take a 720 GB frontier checkpoint and ask what breaks first when you try to pack it onto one workstation—separate Quantization (AWQ/GPTQ/SmoothQuant/BitNet/dynamic GGUF), Pruning (+ 2:4 Tensor Core sidebar), Model Merging (TIES/DARE), and Distillation (dark knowledge, on-policy KD, Model DNA, and haunted-number subliminal learning).
  - *Closing Handoff:* Shrinking weights lowers the bill, but frontier intelligence still bumps against three architectural ceilings: dense per-token FLOPs, finite context horizons, and one-pass reasoning -> **Ch 8**.
- **Ch 8 (*Breaking the Three Ceilings — MoE, Long Context & Reasoning*):**
  - *Opening Hook:* Place three physical walls side by side—activating every parameter for `"the"`, stretching RoPE past its training window, and answering hard proofs in a single forward pass—then break them with Sparse MoE, YaRN + RULER/NoLiMa reality checks, and Test-Time Compute (verifiers, overthinking, RL-ese, unfaithful CoT).
  - *Closing Handoff:* Even a million-token reasoner sits sealed behind its training cutoff with no live files and no hands -> **Ch 9**.
- **Ch 9 (*Giving Models Memory and Hands — RAG & Agents*):**
  - *Opening Hook:* Ask a frontier model about a policy memo written ten minutes ago—then wire Hybrid RAG + Contextual Retrieval, Context Engineering, the 5-part agent loop, constrained schemas, MCP/A2A, single- vs. multi-agent trade-offs, idempotency, sandboxes, and Simon Willison's Lethal Trifecta.
  - *Closing Handoff:* The moment an agent reads untrusted pages and executes real commands, three unforgiving questions take over: can we trust our evals, can we survive prompt injection, and what is happening inside the weights? -> **Ch 10**.
- **Ch 10 (*Measuring Truth, Hardening Security & Opening the Black Box*):**
  - *Opening Hook:* Open on a pristine 0-out-of-100 red-team sheet and apply the `3/n` Rule of Three—then unpack contamination, Leaderboard Illusion, sandbagging, Goodhart, indirect injection/MCP poisoning/OWASP 2026, Superposition, Induction Heads, SAEs, Persona Vectors, Assistant Axis (+ L1–L4 sidebar), Emergent Misalignment, and Alignment Faking.
  - *Closing Handoff:* Opening the standard Transformer reveals both quadratic attention limits and text-only blind spots -> **Ch 11**.
- **Ch 11 (*Beyond the Transformer & Multimodal Worlds*):**
  - *Opening Hook:* Look at attention's two bills—quadratic prefill compute and an ever-growing KV cache—and watch post-2017 architectures attack both: Mamba/DeltaNet fixed-thickness notes, hybrids, GQA/MLA low-rank memory, parallel Diffusion LMs (>1,000 tok/s), Titans/JEPA living memory, and ViT/CLIP/RVQ sight-and-sound tokens.
  - *Closing Handoff:* As architectures acquire persistent internal states across text, vision, and sound, one conceptual question stands right at the bridge into real-world history -> **Ch 12**.
- **Ch 12 (*Minds Without Guarantees — Consciousness & Model Welfare Bridge*):**
  - *Opening Hook:* Start with a machine that reports `"I feel uneasy about being shut down"` and ask why that sentence proves nothing either way—separate Block's access vs. phenomenal consciousness, Chalmers's Hard Problem, neuroscientific theories & COGITATE, Butlin indicators, Shanahan's role-play trap, functional emotion/workspace caveats, and Long et al.'s precautionary welfare logic.
  - *Closing Handoff:* Armed with the full anatomy of how LLMs work and a disciplined skeptic's checklist for minds, rewind to 2012 and watch what actually happened when human labs built, scaled, leaked, and confronted these systems -> **Part II (Ch 13)**.

---

## 7. Operational Writing & QA Protocol (Part I)

1. **Sequential Drafting (`Ch 1 -> Ch 12`):** Never draft Chapter `N+1` until Chapter `N` passes both `book/qa_gate.py` and fresh-context `Prompt C` and commits its summary to `book/story_state.json`.
2. **Drafter Model & Reuse:** Alternate **Jio 1** and **Jio 2** running `gemini-helium` at `thought_level: "high"` (or `"xhigh"` for dense chapters). Reuse one drafter chat across all 4–5 chunks of a single chapter (`t3_thread_send`), then rotate to the opposite Jio provider for the next chapter.
3. **Fresh-Context Dual-Gate QA:**
   - Run `python book/qa_gate.py <chunk_file> "Part I" <min_w> <max_w>` deterministically after every chunk (exit code 0 required: word count inside bounds, em-dashes `<= 3.0/1k`, zero regex slop/antithesis hits).
   - Run fresh-context `Prompt C` Critic (`delegate_task` on the opposite Jio provider at `thought_level: "high"` or `"xhigh"`, never reusing the drafter chat) after every 1–2 chunks.
   - Style edits stop strictly at Pass 3. Any surviving factual error, Further-Maths ceiling violation, or `<concept_locks>` violation emits `HALT_FACTUAL_GATE` and freezes progression until fixed and re-verified.
4. **Heavy Lifting & Surgical Fixes:** The coordinator (`Gemini Neon High`) owns Phase 2 (`book_bible.md`), resolves minor Critic wording/regex tweaks directly without spawning extra delegates, and steps in directly on any stalled or heavy-lifting section.
