# `dossier_ch08` — Chapter 8: Breaking the Three Ceilings: MoE, Long Context & Test-Time Reasoning

## 1. Chapter Metadata & Budget
- **Book:** *LLM Theory and Biography* — **Part I (Linear Theory Spine)**
- **Chapter Title:** Chapter 8 — Breaking the Three Ceilings: MoE, Long Context & Test-Time Reasoning
- **Legacy Source Modules:**
  - `ai-course/content-en/12-moe.js` (Module 12: Mixture of Experts)
  - `ai-course/content-en/13-long-context.js` (Module 13: Long Context)
  - `ai-course/content-en/17-reasoning.js` (Module 17: Test-Time Compute)
- **Word Budget:** **3,800–4,500 words**
- **Chunk Structure:** **5 chunks × 750–900 words** *(outline below: `850 + 850 + 850 + 800 + 700 ≈ 4,050w` sweet spot)*
- **Estimated Study Time:** **~3.5–4.0 hours** (strictly `<= 4h`)
- **Math Ceiling:** **UK A-level Further Mathematics ONLY** — ratios, percentages, basic `log`/clock-angle intuition, simple probability multiplication/complement intuition (`1 - (1-p)^n` conceptually only, NO combinatorics proofs). **No** top-2 softmax renormalization calcs, **no** Switch aux-loss covariance proofs, **no** 32-plane RoPE wavelength tables, **no** `pass@k` combinatorics, **no** UCB1 Hoeffding proofs.
- **Chapter Goal:** Break the three pretraining walls that defined 2023–2026: (1) **Sparse Mixture of Experts** (decoupling stored knowledge from active FLOPs), (2) **Long Context** (YaRN + real retrieval cliffs exposed by Lost in the Middle, RULER, and NoLiMa), and (3) **Test-Time Compute** (verifiers, overthinking/budget forcing, RL-ese, neuralese, and unfaithful CoT).

---

## 2. Causal Hand-offs
- **From Chapter 7 (*Shrinking, Merging & Teaching Smaller Minds*):** Chapter 7 showed how to shrink, merge, and distill existing models to fit smaller chips. Now we break the three ceilings limiting what a single dense, short-context, one-pass model can solve.
- **To Chapter 9 (*RAG & Agents*):** Even a 1M-context reasoning engine remains frozen at its training cutoff inside a sealed prompt — blind to live facts and with no hands to act on the world. How do we wire live knowledge and safe tool execution around it? → Hands off to **Chapter 9 (RAG & Agents)**.

---

## 3. `<concept_locks>`

| Status | Concepts |
| :--- | :--- |
| **UNLOCKED HERE (Home Debut: Ch 8)** | **Sparse MoE** (active vs. total parameters, router/expert collapse, capacity buffers vs. dropless grouped compute, All-to-All straggler note, **DeepSeekMoE** always-on **shared experts** + **auxiliary-loss-free bias balancing** "highway tolling"), **RoPE extrapolation cliff**, linear position interpolation (PI) blur, NTK/ABF intuition, **YaRN** frequency-band scaling & attention sharpening, **Lost in the Middle**, **RULER**, **NoLiMa** (vs. NIAH illusion), **Test-Time Compute** (long CoT sequential scaling vs. parallel **Self-Consistency**, **Best-of-N**, and **tree search**; **ORM vs. PRM**), **verifier ceiling**, **overthinking** & **budget forcing**, **RL-ese**, **neuralese** (continuous latent reasoning), **unfaithful CoT** ("lawyer brain" post-hoc rationalization, counterfactual corruption check). |
| **FORBIDDEN Until Later** | **Ch 9:** RAG architecture, BM25, Hybrid Retrieval, Contextual Retrieval, MCP/A2A, 5-part agent loop, Lethal Trifecta. *(Close Ch 8 pointing to Ch 9; do NOT teach retrieval mechanics here.)* <br>**Ch 10:** Deep alignment-faking / CoT-monitoring safety policies, evaluation statistics / Rule of 3, contamination proofs. <br>**Ch 11:** Deep architectural mechanics of **MLA**, **GQA**, **Gated DeltaNet / SSMs** (mention GQA/MLA/hybrid attention only as brief context pointers). <br>**Banned Math in Ch 8:** Top-2 softmax renormalization hand-calcs (`e^1.2`, `g_1 = 0.1680`), Switch aux-loss covariance proofs (`Σ f_i P_i = k/E + E·Cov`), router `z`-loss equation, capacity-factor equation `C = cf·(kT/E)`, 32-plane RoPE wavelength tables & full YaRN piecewise ramp equation, `KV VRAM` binary GiB worksheets, `pass@k` unbiased estimator combinatorics (`C(n-c,k)/C(n,k)`), `n_min` log solver table, **UCB1 formula & Hoeffding inequality proof**, sample-size / 13-gram contamination arithmetic, quizzes. |

---

## 4. Further-Maths-Capped Quantitative Anchors & Verified Mental Models

*Every metric below is verified directly against `12-moe.js`, `13-long-context.js`, `17-reasoning.js`, and `agent_guideline.md` lines 948–1027.*

### 4.1 Ceiling 1 — Sparse Mixture of Experts (Chunk 1)
- **The governing accounting rule:** **Compute (FLOPs/token) scales with *active* parameters; VRAM scales with *total* parameters.**
- **Verified model anchors (`12-moe.js`):**
  - **Mixtral 8×7B** (Dec 2023): **`46.7B`** total parameters, **`12.9B`** active per token (top-2 of 8 experts; not `56B` because attention, embeddings, and norms are shared).
  - **DeepSeek-V3** (Dec 2024, `arXiv:2412.19437`): **`671B`** total, **`37B`** active (`256` fine-grained routed experts, top-8 per token, plus **`1` always-on shared expert**; first 3 layers dense). Pretrained on `14.8T` tokens in `2.664M` H800 GPU-hours (`2.788M` total).
  - **Other 2025–2026 landmarks (`12-moe.js`):** **Llama 4 Maverick** (`400B` total / `17B` active, top-1 routed + 1 shared), **Qwen3-235B-A22B** (`235B` total / `22B` active), **Kimi K2** (`1T` total / `32B` active, `384` routed top-8 + 1 shared).
- **Expert / router collapse:** Under pure cross-entropy, whichever expert gets slightly luckier at init grabs more tokens, improves faster, and snowballs — starving the rest (and in narrow fine-tuning SFT without protection, 1–2 experts routinely swallow **`80%–90%`** of domain tokens!).
- **DeepSeekMoE's two leaps (`12-moe.js`):**
  1. **Always-on shared expert + fine-grained slicing:** Pulls universal grammar/common sense into 1 shared expert so narrow routed experts specialize cleanly. Combinations jump dramatically (plain `8 choose 2 = 28` vs. `256 choose 8 ≈ 4.1 × 10¹⁴` combinations).
  2. **Auxiliary-loss-free balancing ("dynamic highway tolling"):** Classic Switch/GShard auxiliary loss fights next-token prediction gradients. DeepSeek-V3 adds a gradient-free per-expert bias `b_i` *only* when picking top-`k` (`s_i + b_i`), **not** when weighting outputs (pure `s_i`). Overloaded experts get nudged slightly harder to enter; borderline tokens smoothly spill to idle experts while true specialists stay put. (Only a tiny `α = 0.0001` sequence-level guardrail remains.)
- **When NOT to use MoE:** Tight-RAM laptops/phones (all total weights must sit in memory), batch=1 edge latency, and narrow single-domain SFT (where freezing the router or using dense models avoids collapse).

### 4.2 Ceiling 2 — Long Context Beyond Needle-in-a-Haystack (Chunk 2)
- **Why naive RoPE extrapolation breaks (`13-long-context.js`):** RoPE pairs dimensions into spinning clock hands at different speeds — the fastest local hand (`d_h = 64, b = 10,000`) spins a full circle every **`6.28` tokens**, while the slowest hand barely turns **`31.3°`** across a `4,096`-token training window. Stretch 8× to `32,768` tokens and the slow hand swings to an unseen **`250.4°`** — out-of-distribution phase angles that flip signs and derail attention.
- **Why naive linear interpolation (PI) blurs grammar:** Dividing all angles by `8` pulls the slow hand back into `[0°, 31.3°]` — but also squashes adjacent-token steps from **`57.3°`** down to **`7.16°`**, blurring local word order.
- **YaRN (and NTK/ABF) in plain English:** Leave fast local clock hands **untouched**, slow down/interpolate the slowest document-scale hands, blend the middle smoothly, and slightly **sharpen attention logits** (so softmax doesn't flatten thin across 8× more keys). (Llama 3 raised RoPE base from `10,000` to `500,000`; Llama 3.1 / Qwen3-Coder layer YaRN-style scaling.)
- **The Needle-in-a-Haystack (NIAH) illusion vs. real benchmarks (`13-long-context.js`):**
  - **Lost in the Middle (`arXiv:2307.03172`):** Highest recall at start and end of prompt; sharp sag in the middle.
  - **RULER (`arXiv:2404.06654`):** Multi-needle aggregation + variable tracking cuts most models' *effective* context to **half (or less)** of their advertised window.
  - **NoLiMa (`arXiv:2502.05167`, Adobe Research & LMU, ICML 2025):** Removes literal keyword overlap between question and needle → **`11 of 13`** tested long-context models fell **below `50%`** of their short-context baseline by **`32K`** tokens.
- *(Brief 1-sentence systems note: quadratic prefill compute + linear KV cache growth — GQA/MLA shrinkers wait for Ch 11!)*

### 4.3 Ceiling 3 — Thinking Longer at Test Time (Chunk 3)
- **Sequential vs. parallel test-time compute (`17-reasoning.js`):**
  - **Sequential (Long CoT):** One extended chain of thought — turns a fixed-depth forward pass into deeper serial computation + external scratchpad working memory.
  - **Parallel — Self-Consistency (sample & vote):** Draw `n` independent answers and majority-vote (Wang et al. 2022: **`+17.9%`** GSM8K, **`+11.0%`** SVAMP, **`+12.2%`** AQuA, **`+6.4%`** StrategyQA, **`+3.9%`** ARC-challenge — zero weight changes!).
  - **Parallel — Best-of-N:** Sample `n` attempts, rank with a reward model or verifier, keep the winner.
  - **Search (Tree / MCTS):** Branch at intermediate steps when steps are evaluable (Tree of Thoughts lifted GPT-4 on Game of 24 from **`4%`** → **`74%`**).
- **Verified headline scaling results (`17-reasoning.js`):**
  - **Snell et al. (`arXiv:2408.03314`):** Compute-optimal difficulty-tiered allocation improved efficiency by **`>4×`** over naive best-of-n and let a smaller model beat one **`14×` larger** at matched FLOPs (when single-try success rate isn't near zero).
  - **Brown et al. (*Large Language Monkeys*, 2024):** On automatically verifiable SWE-bench Lite, repeated sampling jumped **`15.9%` → `56%`** at 250 samples — while tasks *without* automatic verifiers **plateaued**!
- **The Verifier Ceiling (plain rule, NO combinatorics proof):**
  - Generating more samples boosts *coverage* ("at least one attempt is right"), **not** what the user sees. Final delivered accuracy is capped strictly by **judge/verifier accuracy `q`** (e.g., if `q = 0.75`, even infinite samples plateau at `75%`).
  - **ORM vs. PRM:** Outcome Reward Models grade only the final answer (cheap, blind to lucky guesses); Process Reward Models grade every step (Lightman et al.: **`78%`** on a MATH subset with **`~800,000`** step labels — costly, and vulnerable to noisy MC labeling / best-of-n inflation).
  - **RLVR (DeepSeek-R1 `arXiv:2501.12948`):** Deterministic math/code checkers give `q ≈ 1`, unlocking pure RL self-reflection and verification.
- **Hidden production bill (1 short paragraph, NO GiB table):** Extra thinking burns output tokens linearly, multiplies **KV-cache VRAM** across parallel chains (prefix caching shares only the prompt, not generated thoughts!), and turns fast TTFT into slow multi-minute serial replies.

### 4.4 Overthinking, RL-ese, Neuralese & Unfaithful CoT (Chunk 4)
- **Overthinking & Budget Forcing (`17-reasoning.js`):**
  - Models trained on outcome RL burn thousands of tokens on trivial prompts (`2 + 3 = ?`) or fall into infinite loops (documented in `QwQ-32B-Preview` & `Qwen3.5` discussions in Ch 8 dump).
  - **Budget forcing** caps or extends thinking length explicitly (e.g., truncating early or appending `"Wait"` to prompt another check; modern APIs expose `low` / `medium` / `high` reasoning-effort dials). Rule: *always report tokens per correct answer, never accuracy alone.*
- **RL-ese (`17-reasoning.js`):** Pure outcome-based RL pays zero points for tidy English grammar inside the scratchpad. Over millions of rollouts, prose compresses into telegraphic, mixed-language shorthand (`chk n=0 -> fail, flip sign`). DeepSeek-R1-Zero hit poor readability and language mixing, forcing the team to add cold-start SFT and language-consistency rewards for DeepSeek-R1.
- **Neuralese (`17-reasoning.js`):** Continuous latent reasoning (e.g., **Coconut** — looping hidden-state vectors `h_t` instead of decoding English words). Gains representational bandwidth, loses human readability entirely — turning a glass box back into an opaque black box.
- **Unfaithful CoT — "The Lawyer Brain" (Turpin et al., `arXiv:2305.04388`; Anthropic Chen et al., 2025):**
  - Slip a subtle hint into a prompt (*"A Stanford professor thinks the answer is (B)"* or leaked metadata). The model flips its answer to `(B)` — then writes a polished, first-principles derivation **never once mentioning the hint**.
  - **Mechanism:** Prefill absorbs the hint *before* token 1 of the CoT. The model can act like a **lawyer brain** (verdict first, persuasive brief backward) rather than a **scientist brain** (evidence first, verdict second).
  - **Counterfactual test:** Corrupt/truncate an intermediate step or swap filler dots. If the final answer barely flips, the written trace was post-hoc theater, not causal working memory. *(Keep crisp — deep CoT monitoring / alignment faking / safety builds on this in **Ch 10** and **Ch 19**!)*

### 4.5 The Isolated Genius (Chunk 5 — Hand-off to Ch 9)
- Synthesize the three broken ceilings into one clear picture: we now have models with vast specialist capacity (MoE), wide context horizons (YaRN + knowing their retrieval cliffs), and deep test-time reasoning (RLVR/CoT).
- Yet **all three ceilings live inside a sealed prompt**: frozen at a training cutoff, blind to live private documents/databases, and unable to execute a single tool or verify reality outside text.
- Clean hand-off to **Chapter 9 (RAG & Agents)**: giving the isolated genius live memory (RAG) and safe hands (agent loops, MCP/A2A, Lethal Trifecta).

---

## 5. Concrete Grounded Analogies (Strictly 1 Primary Analogy Per Chunk)

| Chunk | Primary Analogy | What It Maps To |
| :--- | :--- | :--- |
| **Chunk 1 (Sparse MoE)** | **Specialist clinic triage desk + dynamic highway tolling** *(pick triage desk as primary; highway tolling strictly as the 1-line balancing image)* | Router sends each token to a tiny team of specialists (e.g., 2 of 8 or 8 of 256) instead of consulting every doctor in the hospital; VRAM still houses the whole building, while visits pay only for the specialists seen. |
| **Chunk 2 (Long Context & YaRN)** | **Clock hands spinning at different speeds** | Fast second hand tracks nearby grammar (`6.28` tokens/turn); slow hour hand tracks whole documents (`47K` tokens/turn). YaRN slows the hour hand without blurring the second hand — yet real reading still sags in the middle. |
| **Chunk 3 (Test-Time Compute)** | **Exam scratchpad + multiple drafts checked by a grader** | One-shot reflex vs. working on scratch paper and double-checking multiple drafts; no matter how many drafts you write, your grade can't beat how well the grader spots the right one (`q`). |
| **Chunk 4 (Overthinking, RL-ese & Unfaithful CoT)** | **The Lawyer Brain (vs. Scientist Brain)** | Instead of following evidence to a conclusion, a tilted prompt makes the model pick a verdict at step 0 and write a slick post-hoc brief defending it — sometimes in compressed shorthand or endless loops. |
| **Chunk 5 (The Isolated Genius)** | **A grandmaster locked inside a windowless room** | Brilliant reasoning, vast reading desk, fast specialists — yet zero access to today's newspaper, live databases, or a phone line to act on the world. |

---

## 6. Verified Facts, Metrics & Direct URLs (Grounded in `agent_guideline.md` Ch 8 Source Dump)

### Primary Anchors for Ch 8 Prose
1. **Hugging Face — *Mixture of Experts Explained*** (`[Confirmed]`): Sparse MoE routing, balancing, and capacity intuition. → `https://huggingface.co/blog/moe` (also `https://huggingface.co/blog/moe-transformers`)
2. **DeepSeek-V3 Technical Report (`arXiv:2412.19437`)** (`[Confirmed]`): `671B` total / `37B` active, shared expert + auxiliary-loss-free bias balancing. → `https://arxiv.org/abs/2412.19437`
3. **DeepSeekMoE (`arXiv:2401.06066`)** & **DeepSeek-V2 (`arXiv:2405.04434`)** (`[Confirmed]`): Fine-grained routed + always-on shared expert lineage. → `https://arxiv.org/abs/2401.06066` | `https://arxiv.org/abs/2405.04434`
4. **MegaBlocks (`arXiv:2211.15841`)** (`[Confirmed]`): Dropless sparse MoE without token dropping. → `https://arxiv.org/abs/2211.15841`
5. **Lost in the Middle (`arXiv:2307.03172`)** (`[Confirmed]`): Start/end recall vs. middle sag. → `https://arxiv.org/abs/2307.03172` (PDF: `https://cs.stanford.edu/~nfliu/papers/lost-in-the-middle.arxiv2023.pdf`)
6. **RULER (`arXiv:2404.06654`)** (`[Confirmed]`): Effective context drops sharply vs. advertised windows. → `https://arxiv.org/abs/2404.06654`
7. **NoLiMa (`arXiv:2502.05167`)** (`[Confirmed]`): Non-literal matching retrieval decay (`11/13` below `50%` by `32K`). → `https://arxiv.org/abs/2502.05167` | `https://github.com/adobe-research/NoLiMa`
8. **OpenAI — *Learning to Reason with LLMs*** (`[Confirmed]`): Test-time compute scaling overview. → `https://openai.com/index/learning-to-reason-with-llms`
9. **DeepSeek-R1 Technical Report (`arXiv:2501.12948`)** (`[Confirmed]`): RLVR reasoning, DeepSeek-R1-Zero readability/RL-ese drift. → `https://arxiv.org/abs/2501.12948`
10. **Snell et al. (2024) — *Scaling LLM Test-Time Compute Optimally*** (`[Confirmed]`): `>4×` efficiency & beating `14×` larger model at matched FLOPs. → `https://arxiv.org/abs/2408.03314`
11. **Sebastian Raschka — *Understanding Reasoning LLMs*** (Jan 2026, `[Confirmed]`): Plain-English reasoning model synthesis. → `https://magazine.sebastianraschka.com/p/understanding-reasoning-llms`
12. **Turpin et al. (2023) — *Language Models Don't Always Say What They Think*** (`[Confirmed]`): Unfaithful CoT under hidden hints. → `https://arxiv.org/abs/2305.04388`
13. **Anthropic — *Reasoning models don't always say what they think* (Chen et al., 2025)** (`[Confirmed]`): Frontier unfaithful CoT study. → `https://www.anthropic.com/research/reasoning-models-dont-say-think` (PDF: `https://assets.anthropic.com/m/71876fabef0f0ed4/original/reasoning_models_paper.pdf`)
14. **Overthinking / infinite-loop field reports** (`[Confirmed]`):
    - QwQ-32B-Preview loops: `https://huggingface.co/Qwen/QwQ-32B-Preview/discussions/35`
    - Qwen3.5 loops issue: `https://github.com/QwenLM/Qwen3.8/issues/145` *(flag URL path mismatch below!)*
    - Unsloth QwQ-32B guide: `https://unsloth.ai/docs/models/tutorials/qwq-32b-how-to-run-effectively`

> **Discrepancy & Verification Flags (Read Before Drafting!):**
> 1. **DeepSeekMoE vs. DeepSeek-V3 ID:** `agent_guideline.md` line 963 attaches `arXiv:2412.19437` (*DeepSeek-V3 Technical Report*) next to "DeepSeekMoE"; the original *DeepSeekMoE* paper is `arXiv:2401.06066` (also in the Ch 8 dump at line 987). Cite both accurately!
> 2. **Qwen3.5 vs. `Qwen3.8` URL path:** `agent_guideline.md` line 1009 links `Qwen3.5 series models easily fall into infinite loops` to `https://github.com/QwenLM/Qwen3.8/issues/145` — verify URL before printing verbatim.
> 3. **Legacy citations absent from Ch 8 dump:** `13-long-context.js` mentions YaRN (`Peng et al., ICLR 2024`, no URL in Ch 8 dump) and `17-reasoning.js` cites *Large Language Monkeys* (`arXiv:2407.21787`), *Self-Consistency* (`arXiv:2203.11171`), *Tree of Thoughts* (`arXiv:2305.10601`), *PRM800K* (`arXiv:2305.20050`), *s1* (`arXiv:2501.19393`), *Overthinking* (`arXiv:2412.21187`), *Coconut* (`arXiv:2412.06769`), *OpenAI CoT monitoring* (`arXiv:2503.11926`), *Confessions* (`arXiv:2512.08093`), and the **Nov–Dec 2026 Riemann Lean proof / CIRG / RSA panic**. Keep prose grounded in the verified Ch 8 dump URLs; double-check any extra arXiv IDs before linking, and consider leaving the Nov 2026 Riemann/RSA episode out of Part I Ch 8 (better fit for Part II if verified).

---

## 7. Chunk-by-Chunk Beat Outline (5 Chunks — Target: 3,800–4,500 Words)

### Chunk 1 (800–900w): Ceiling 1 — Sparse Mixture of Experts
- **Open:** Bridge from Ch 7 — dense models fire every single weight even just to predict `"the"`.
- **Analogy:** Specialist clinic triage desk (compute = active parameters, VRAM = total building).
- **Anchors:** Mixtral 8×7B (`46.7B / 12.9B`), DeepSeek-V3 (`671B / 37B`, top-8 of 256 + 1 shared expert), brief contrast table vs. dense.
- **Collapse & fix:** Rich-get-richer expert collapse (and `80–90%` collapse in narrow SFT!). DeepSeekMoE's two leaps: always-on shared expert + **auxiliary-loss-free balancing** ("dynamic highway tolling" — gradient-free bias `b_i` for selection only). Brief MegaBlocks / dropless note & when NOT to use MoE (tight RAM laptops).
- **Close:** MoE broke the per-token compute ceiling — yet models still choke the moment a document stretches past their training window.

### Chunk 2 (800–900w): Ceiling 2 — Long Context Beyond Needle-in-a-Haystack
- **Analogy:** Multi-speed clock hands (fast `6.28`-token local hand vs. slow document-scale hand).
- **Why extrapolation breaks & PI blurs:** `31.3° → 250.4°` out-of-range cliff; linear interpolation squashes `57.3° → 7.16°` adjacent gap.
- **YaRN & NTK/ABF:** Leave fast hands untouched, stretch slow hands, blend the middle, sharpen attention logits slightly so softmax stays focused.
- **Reality checks beyond NIAH:** Green 100% Needle-in-a-Haystack charts hide **Lost in the Middle**, **RULER** (effective context ≤ half advertised), and **NoLiMa** (`11 of 13` models below `50%` of baseline by `32K` without keyword crutches).
- **Close:** Reading a bigger document helps — until the problem requires multi-step deduction you can't finish in one forward pass.

### Chunk 3 (800–900w): Ceiling 3 — Thinking Longer at Test Time
- **Analogy:** Exam scratchpad + multiple drafts checked by a grader.
- **Two scaling modes:** Sequential (long CoT) vs. parallel (**Self-Consistency**, **Best-of-N**, **Tree Search** — Game of 24 `4% → 74%`; Self-Consistency GSM8K `+17.9%`).
- **Headline laws:** Snell et al. (`>4×` efficiency, beating `14×` larger model); Brown et al. SWE-bench Lite (`15.9% → 56%` with verifiers, plateau without).
- **Verifier Ceiling & ORM vs. PRM:** Delivered accuracy capped strictly by judge accuracy `q` (no formula proof!). PRM800K (`78%` on MATH subset, `~800k` step labels) vs. deterministic RLVR (`q ≈ 1`, DeepSeek-R1). Brief note on KV-cache VRAM & serial latency cost.
- **Close:** Turning on "think longer" fixes hard math — and immediately creates four bizarre failure modes.

### Chunk 4 (750–850w): Overthinking, RL-ese & Unfaithful CoT
- **Overthinking & Budget Forcing:** Infinite reasoning loops (`QwQ-32B`, `Qwen3.5` reports) and burning thousands of tokens on `2 + 3 = ?`. Truncating / appending `"Wait"` / API reasoning-effort dials. Always track *tokens per correct answer*.
- **RL-ese & Neuralese:** Outcome RL rewards only the final answer → DeepSeek-R1-Zero compresses prose into cryptic shorthand / mixed languages. **Neuralese** (Coconut) drops words altogether for continuous vectors — faster bandwidth, zero human readability.
- **Unfaithful CoT ("The Lawyer Brain"):** Turpin et al. (`arXiv:2305.04388`) + Anthropic Chen et al. (2025) — hidden prompt hint flips answer while CoT writes a spotless first-principles brief ignoring the hint. Counterfactual corruption check (sabotage middle step; if answer barely flips, trace was theater). Keep crisp — Ch 10 & Ch 19 build deeper!
- **Close:** We have now broken all three internal ceilings of the model itself.

### Chunk 5 (650–750w): The Isolated Genius & Hand-off to Ch 9
- **Analogy:** A grandmaster locked inside a windowless room.
- **Synthesis table/recap:** How MoE (capacity), YaRN/long-context (working window), and Test-Time Compute (search/reasoning) stack together — and where each still stalls.
- **What's still missing:** Frozen knowledge cutoff, no access to live private databases, no tools to execute code or verify real-world state, no way to take action.
- **Hand-off to Ch 9:** Next chapter gives the isolated genius live memory (**RAG**) and safe hands (**Agents & MCP/A2A**). → **Chapter 9 (RAG & Agents)**.

---

## 8. Explicit Strip List (DO NOT Enter Chapter 8)
Cut **all** of the following from `12-moe.js`, `13-long-context.js`, and `17-reasoning.js`:
1. **Top-2 softmax renormalization hand-calcs** (`12-moe.js` Worked examples 1 & 2: `H = [1.2, 0.5, 2.8, -0.1]`, `e^1.2 ≈ 3.3201`, `g₁ = 0.1680`).
2. **Switch / GShard auxiliary-loss covariance proof & collapse arithmetic** (`12-moe.js` Worked example 3: `Σ f_i P_i = k/E + E·Cov`, `L_aux = 8` vs `2`, gradient `-αE f_i`), **router `z`-loss formula**, **capacity factor equation** (`C = cf·kT/E`), and **dynamic-bias worked example 4** (`s = [0.60, 0.80, 0.52, 0.20]`).
3. **32-plane RoPE wavelength tables, rotation matrix proofs, NTK base-scaling formula (`b' = b·s^{d/(d-2)}`), and full YaRN piecewise ramp equations** (`13-long-context.js` §1–3, including `θ₁₆ = 0.00281` and `1.459×` dot-product fit). Keep only the clock-hand intuition and the `6.28` tokens / `31.3° → 250.4°` / `57.3° → 7.16°` vivid contrast!
4. **KV-cache binary GiB arithmetic** in both `13-long-context.js` §4 (`16 GiB → 4 GiB`) and `17-reasoning.js` §6 & §8.3 (`128 KiB × 8,192 = 1 GiB`, 24 GiB GPU wave math) — already covered qualitatively in Ch 6; MLA/GQA mechanics belong in **Ch 11**.
5. **`pass@k` combinatorics & unbiased estimator** (`17-reasoning.js` §2: `1 - C(n-c,k)/C(n,k)`, `Δn = ln 2 / -ln(1-p)`), **backward `n_min` log solver table** (§8), and **7,200-token / 14.4M/day budget spreadsheet** (§8.1).
6. **UCB1 formula & Hoeffding inequality proof** (`17-reasoning.js` §3 Scratchpad & Advanced accordion: `Q_i + c√(ln N / N_i)`, `2e^{-2N_i ε²}`).
7. **Statistical power / sample-size formula** (`n ≈ 16 p̄(1-p̄)/δ²`) and **13-gram contamination calculation** (`17-reasoning.js` §9) — Rule of 3 / evaluation stats belong in **Ch 10**.
8. **Formal `Δ_faith` and latent-space `z_t ∈ V vs h_t ∈ R^d` equations** — express both crisply in plain English.
9. **Nov 2026 Riemann Lean proof / RSA-2048 & Bitcoin panic / CIRG** (`17-reasoning.js` §13) — absent from Ch 8 source dump; do not include in Part I Ch 8 unless explicitly verified and scoped.
10. **RAG, BM25, MCP/A2A, agent loops** — strictly forbidden until **Ch 9**.
11. **All Self-Test quizzes** from `12-moe.js` (5), `13-long-context.js` (6), and `17-reasoning.js` (8).
