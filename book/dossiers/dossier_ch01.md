# `dossier_ch01`: Chapter 1 — From Raw Text to Next-Token Bets

## 1. Metadata & Budgets

| Field | Value |
| :--- | :--- |
| **Book / Part** | *LLM Theory and Biography* — Part I (Linear Theory Spine) |
| **Chapter** | **Chapter 1: From Raw Text to Next-Token Bets** |
| **Legacy Sources Absorbed** | `00-orientation.js`, `00b-primer.js` (pipeline parts ONLY), `01-language-models.js`, `02-tokenization.js` (text tokenization ONLY) |
| **Word Budget** | **3,400–3,600 words** (within the 3,400–4,200w chapter target) |
| **Chunk Plan** | **4 chunks × 850–900 words** (strictly within the 4–5 chunks × 750–900w budget) |
| **Study-Time Cap** | **~3.0–3.5 hours** (≤ 4.0 hours hard cap) |
| **Math Ceiling** | **UK A-level Further Mathematics cap.** No formal proofs, multi-line algebraic derivations, partial derivatives, calculus, or quizzes. Intuitive plain-English rules, exponentials/logs ($e^z$, $-\ln p$), basic ratios, and concrete numbers only. |
| **Year Context** | **2026** |

**Chapter Goal:** Track one concrete phrase (`"The capital of France is"`) through the front door of a language model—UTF-8 bytes → BPE token IDs → continuous embeddings → vocabulary logits → Softmax probabilities → sampling controls → cross-entropy prediction surprise—before handing off cleanly to how isolated vectors read context.

---

## 2. Causal Hand-offs

- **From Prior Chapter (Book Opening):** Readers interact with fluent chatboxes every day without seeing the numeric pipeline underneath. Open directly on `"The capital of France is"` → `"Paris"`: no database of facts, no hand-coded grammar—just one next-token loop scaled to industrial extremes (a 70B-parameter model performs ~70 billion multiply-add operations, or ~140B FLOPs, just to pick that single next token). Carry forward the book's guiding lens: *theory explains why a trick is possible; cost decides whether it survives.*
- **To Next Chapter (→ Ch 2: Self-Attention):** Isolated token embeddings place blind bets one token at a time. Close on the exact cliffhanger: once words are mapped to fixed coordinates in meaning-space, how do earlier words in a sentence (*animal* vs. *street*) update *it* before the final vocabulary bet is cast? → Hands off to **Chapter 2 (Self-Attention)**.

---

## 3. `<concept_locks>`

### Unlocked Here (Ch 1 Debut)
- Autoregressive next-token prediction & intuitive chain of conditional probabilities (one-way relay: earlier tokens only)
- UTF-8 bytes (256 base alphabet) & printable byte disguises (`Ġ` space, `Ċ` newline)
- Byte-Pair Encoding (BPE), merge rank, pre-tokenization behavior (leading spaces, left-to-right 3-digit slicing trap)
- Token fertility / non-English token tax
- Glitch tokens (**mechanism preview only**; historical discovery narrative reserved for Ch 15)
- Special control tokens at a high level (e.g., EOS / stop token failure like Llama 3's `<|eot_id|>`)
- Embeddings as continuous geometric meaning coordinates (intuitive/visual, no matrix drills)
- Logits (raw unconstrained scores)
- Softmax (gap sensitivity + shift-invariance overflow fix)
- Sampling controls: greedy decoding, temperature (`T`), top-`k`, top-`p` (nucleus), min-`p`
- Cross-entropy prediction surprise (`-ln p`), intuitive perplexity (`e^L` as effective choices), entropy floor (`H(P)`), and tokenizer-independent **bits per byte (bpb)**

### FORBIDDEN Until Later (Hard Concept Locks)
| Forbidden Concept | Locked Until | Allowed Here (If Any) |
| :--- | :--- | :--- |
| **Self-Attention (Q/K/V), Causal Mask matrices, MHA, RoPE, Pre-Norm Residual Block, SwiGLU** | **Ch 2** | Only the closing cliffhanger: *"how tokens read their neighbors."* No Q/K/V, no $2 \times 2$ attention matrices, no dot-product scaling. |
| **Partial derivatives, chain-rule DAGs, gradients / backprop (`p - y`), AdamW / Muon, parabola stability (`η > 2/a`), loss spikes, BF16/FP8, Grokking, MinHash/LSH, Model Collapse** | **Ch 3** | State only that cross-entropy surprise is *the single score training tries to push down*. Zero calculus, zero weight-update equations. |
| **Chinchilla vs. overtraining, Roofline model, `6ND` compute law, `16N` AdamW VRAM ledger, FSDP/ZeRO, TP/PP, Ring Attention, Async Checkpointing** | **Ch 4** | May note informally that a 70B model runs ~70B multiply-adds per token, without deriving compute/VRAM laws. |
| **SFT, loss masks, LoRA/QLoRA, RLHF, DPO/KTO, Model Taste, Sycophancy, Mode Collapse, Verbalized Sampling, RLVR/GRPO** | **Ch 5** | None. (No post-training data-shape tables from `02-tokenization.js` §7.1.) |
| **Prefill vs. decode bandwidth wall, KV Cache, FlashAttention, PagedAttention, Chunked Prefill, RadixAttention, Speculative Decoding, Nondeterminism mechanics** | **Ch 6** | May mention in one sentence that `T = 0` can still differ across cloud batch sizes (2025 Thinking Machines Lab note), without explaining GPU kernel reduction mechanics. |
| **Quantization (AWQ/GPTQ/BitNet), 2:4 pruning, merging, distillation, subliminal learning** | **Ch 7** | None. |
| **MoE, YaRN long context, RULER/NoLiMa, test-time compute, verifier ceiling, RL-ese, Neuralese, unfaithful CoT** | **Ch 8** | May note in passing that reasoning models still run this same next-token loop step by step (e.g., spelling `"strawberry"` out to count `r`'s). |
| **Hybrid RAG, Contextual Retrieval, Context Engineering, 5-part agent loop, MCP/A2A, Lethal Trifecta** | **Ch 9** | None. |
| **Contamination, Leaderboard Illusion, Rule of 3, Sandbagging, Prompt Injection, Superposition, Induction Heads, SAEs, Persona Vectors, Alignment Faking** | **Ch 10** | None. |
| **SSMs (Mamba/Mamba-2), Gated DeltaNet, MLA/GQA architectural details, Diffusion LMs, TTT/Titans/JEPA, ViT/CLIP, RVQ Audio Codecs** | **Ch 11** | Text tokenization ONLY. Strip all audio waveform / EnCodec / SoundStream / Mimi / RVQ content from `02-tokenization.js` §8. |
| **Access vs. Phenomenal Consciousness, Hard Problem, GWT/IIT/HOT, Butlin Indicators, Precautionary Welfare** | **Ch 12** | None. |
| **Glitch-token historical discovery narrative** | **Ch 15** | Mechanism preview only in Ch 1 (why under-trained IDs behave like random vectors). |

---

## 4. Further-Maths-Capped Quantitative Anchors & Worked Mental Models

All numbers below are pulled directly from the legacy modules and capped at UK A-level Further Mathematics (exponentials, natural logs, ratios, simple counting).

### A. Running Spine Prompt & Toy 3-Token Softmax (`00b-primer.js` §1, `02-tokenization.js` lead)
- **Prompt:** `"The capital of France is"` → splits (with glued leading spaces) into 5 tokens: `"The"` · `" capital"` · `" of"` · `" France"` · `" is"`.
- **Printable byte disguise (GPT-2/Llama/Qwen convention):** ASCII space (`0x20`) is stored as `Ġ` (e.g., `Ġcapital`); newline (`0x0A`) as `Ċ`. Strictly one-to-one, so decoding is lossless.
- **Toy 3-token logits:** `" Paris"` $= 9.2$, `" Lyon"` $= 4.1$, `" the"` $= 2.0$. (In a real 100k–262k-token model, the other ~99.99% of tokens get strongly negative logits whose $e^z$ terms are practically zero.)
- **Softmax probability calculation:**
  $$P(\text{Paris}) = \frac{e^{9.2}}{e^{9.2} + e^{4.1} + e^{2.0}} = \frac{9897.1}{9897.1 + 60.3 + 7.4} \approx 99.3\%$$
- **Two plain-English Softmax rules:**
  1. *Gap sensitivity:* adding `+2` to a logit multiplies its unnormalized weight (and ratio vs. any unchanged rival) by $e^2 \approx 7.4\times$.
  2. *Shift invariance (overflow fix):* subtracting the same constant $c$ from every logit leaves Softmax unchanged (both numerator and denominator scale by $e^{-c}$). Real code subtracts $\max_j z_j$ first so exponentials stay $\le e^0 = 1$ and never overflow to `Inf`.

### B. Autoregressive Chain & Why Lookup Tables Hit a Wall (`01-language-models.js` §1–2)
- **One-step product rule (intuitive):** $P(\text{"Cats sleep"}) = P(\text{"Cats"}) \times P(\text{"sleep"} \mid \text{"Cats"})$.
- **Scale wall of n-grams:** With a 50,000-word vocabulary, there are $50{,}000^5 \approx 3 \times 10^{23}$ possible 5-word phrases—comparable to the number of stars in the observable universe. Most real sentences have count zero in any lookup table. (Mention *only* as motivation for continuous embeddings; **do NOT include Laplace smoothing formula**.)
- **Rule of thumb for English:** ~1 token $\approx 0.75$ English words ($\approx 4$ characters, or $\approx 0.25$ tokens/char; classic word-level fertility $\approx 1.3$ tokens/word).

### C. UTF-8 Bytes & Mini BPE Trace (`02-tokenization.js` §1–2, §4–6)
- **Why bytes, not characters:** Unicode defines $> 1.1\text{ million}$ code points (`U+0000`–`U+10FFFF`, ~173,000 assigned in Unicode 18.0). UTF-8 encodes everything into just **256 base byte values**:
  - `A` (ASCII) = **1 byte**
  - `é` (accented Latin) = **2 bytes** (note: can also be stored as 2 code points `e` + combining accent `U+0301`)
  - `中` (common Chinese) = **3 bytes**
  - `😀` (modern emoji) = **4 bytes** (composite emoji can reach 7–25+ bytes)
- **Classic 4-word BPE mini-trace** (with word-end marker `_`): corpus is `"low"` (5), `"lower"` (2), `"newest"` (6), `"widest"` (3).
  - Weighted adjacent pairs: `(e, s) = 9`, `(s, t) = 9`, `(t, _) = 9`, `(w, e) = 8`, `(l, o) = 7`, `(o, w) = 7`, `(e, w) = 6`.
  - Round 1 merges `(e, s) → es` (rank 1); Round 2 merges `(es, t) → est` (rank 2); Round 3 merges `(est, _) → est_` (rank 3).
  - Result: `newest_` shrinks from **7 tokens** (`n · e · w · e · s · t · _`) to **4 tokens** (`n · e · w · est_`) — **42.9% shorter**.
  - Origin markers: Philip Gage (1994, file compression) → Sennrich, Haddow & Birch (2016, arXiv:1508.07909, NMT) → GPT-2 (2019, byte-level + printable bijection).
- **Brief note on BPE siblings (1–2 lines max):** WordPiece (BERT, `##` continuations) and Unigram/SentencePiece (T5, `▁` spaces). Do *not* expand into dynamic programming/Viterbi derivations.
- **Concrete tokenization quirks:**
  - *`"strawberry"` blindness:* In GPT-4o's `o200k_base`, `" strawberry"` (with leading space) collapses into a **single token ID**; standalone splits look like `["str", "aw", "berry"]` (GPT-4) or `["st", "raw", "berry"]` (GPT-4o). The model never sees ten individual letters unless it spells them out step by step.
  - *Left-to-right 3-digit slicing trap:* GPT-4 (`cl100k_base`) and Llama 3 slice digits left-to-right in groups of up to 3 (`"1234567890"` → `["123", "456", "789", "0"]`), shifting place-value boundaries whenever a leading digit is added. Gemma 2/3 & Qwen 2.5/3 split single digits (`0`–`9`); Singh & Strouse (2024) showed right-aligned 3-digit grouping preserves place value.
  - *`9.11` vs. `9.9` (mid-2024):* Tokenizer splits `9`, `.`, `11` + web prior of version numbers (`v9.9`, `v9.10`, `v9.11`) nudged models to say `9.11 > 9.9`—and once emitted, autoregressive prediction reinforced the wrong verdict.
  - *Glitch tokens (mechanism preview only):* Strings that survive into the tokenizer merge table but rarely/never appear in cleaned pretraining text (e.g., `SolidGoldMagikarp`, `TheNitrome`; audited in *Fishing for Magikarp*, Land & Bartolo, EMNLP 2024, arXiv:2405.05417) keep near-random embeddings and act like numerical black holes.
- **Fertility / Non-English Token Tax** (tokens per character, 128k context window):
  | Language & Tokenizer | Tokens / char | Chars in 128k window | vs. English |
  | :--- | :--- | :--- | :--- |
  | English | ~0.25 | ~512k | 1× baseline |
  | Chinese (Chinese-friendly vocab, e.g., Qwen/DeepSeek) | ~0.6–0.8 (typ. ~0.70) | ~183k | ~2.8× token/char (closer in meaning density) |
  | Chinese (English-dominant vocab) | ~1.8–2.1 (typ. ~2.00) | ~64k | ~2–3× token tax vs. Chinese-friendly; ~8× fewer raw chars than English |
  - *Note:* You can briefly mention that **10,000 Chinese chars** take **~6,000 tokens** on a Chinese-friendly tokenizer vs. **~18,000 tokens** on an English-heavy one—3× the tokens, 3× the API bill, and 3× less effective context. (Reserve $3^2 = 9\times$ attention-matrix math for Ch 2/6, or mention only as a single forward-pointer phrase.)
- **2023–2026 Vocabulary Expansion:** Llama 2 (`32,000`) → Llama 3 (`128,256`) → Qwen 2.5/3 (`~152,000`) → Llama 4 (`202,048`) → Gemma 2/3 (`256,000` / `262,144`). *Embedding table sizing intuition:* at width $d = 4{,}096$ (untied input + output), growing $V$ from `32k` to `200k` inflates those two tables from ~262M to ~1.64B parameters.
- **Dynamic byte-patching note (1 sentence, optional):** BLT (Dec 2024, arXiv:2412.09871) and H-Net (Jul 2025, arXiv:2507.07955) explore tokenizer-free bytes, though static BPE remains the 2026 production standard.

### D. Sampling Knobs (`01-language-models.js` §6)
- **Two-word logit example:** $\mathbf{z} = [2.0, 1.0]$ under Softmax with temperature $T$:
  $$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$
  - $T = 0.5$ (cool / sharp, gap doubles to `2.0`): **`[0.881, 0.119]`**
  - $T = 1.0$ (default, gap is `1.0`): **`[0.731, 0.269]`**
  - $T = 2.0$ (hot / flat, gap halves to `0.5`): **`[0.622, 0.378]`**
  - Limits: $T \to 0^+$ collapses to greedy choice; $T \to \infty$ flattens to uniform noise. Lowering temperature does *not* make the model smarter—only less willing to gamble.
- **Filtering the long tail:**
  - **Top-`k`:** Hard cap keeping only the $k$ highest-probability tokens.
  - **Top-`p` (nucleus):** Dynamic candidate pool—keeps the smallest top set whose cumulative probability reaches $p$ (1–2 tokens on `"The capital of France is"`, dozens on `"Once upon a time there was a"`).
  - **Min-`p`:** Dynamic probability floor relative to the top token ($p_i \ge \alpha \, p_{\max}$, ICLR 2025; adopted in vLLM, Hugging Face, `llama.cpp`)—keeps high-temperature text coherent by clipping low-probability junk.
- **Production examples:** DeepSeek-R1 recommends $T = 0.6$, top-$p = 0.95$ (prevents repetition loops in long reasoning chains). OpenAI's Feb 20, 2024 ChatGPT gibberish outage showed how picking wrong token IDs snowballs autoregressively within a few steps.

### E. Cross-Entropy Surprise, Perplexity & Bits per Byte (`00b-primer.js` §1–2, `01-language-models.js` §3)
- **Surprise formula:** $\text{loss} = -\ln p(y_{\text{true}})$. Anchors:
  - $p = 1.00 \rightarrow -\ln(1.00) = \mathbf{0.00\text{ nats}}$ (zero surprise)
  - $p = 0.90 \rightarrow -\ln(0.90) \approx \mathbf{0.11\text{ nats}}$ (confident & right)
  - $p = 0.50 \rightarrow -\ln(0.50) \approx \mathbf{0.693\text{ nats}}$ (coin flip)
  - $p = 0.10 \rightarrow -\ln(0.10) \approx \mathbf{2.30\text{ nats}}$ (mostly missed)
  - $p = 0.01 \rightarrow -\ln(0.01) \approx \mathbf{4.605\text{ nats}}$ (confident & badly wrong—penalized ~42× harder than $p = 0.90$)
- **Intuitive Entropy Floor (3 coins, no algebra):** Fair coin `[0.5, 0.5]` = `0.693 nats`; loaded `[0.9, 0.1]` = `0.325 nats`; rigged `[1.0, 0.0]` = `0 nats`. No model can beat the randomness floor baked into the text itself.
- **Perplexity (`PPL = e^L`):** Read as *"how many equally likely tokens the model is hesitating between."* Uniform over $K$ choices $\Rightarrow \mathcal{L} = \ln K \Rightarrow \mathrm{PPL} = K$.
- **Why raw perplexity breaks across tokenizers (2023–2026 vocab jump):** Going from Llama 2's `32k` to Gemma 3's `262k` changes both how much text sits inside one token and how big the candidate menu is—so raw per-token perplexity is incomparable across tokenizer families.
- **Worked `bpb` conversion:** Mean cross-entropy `2.0 nats` over `1,000` tokens covering `3,000` UTF-8 bytes → `2.0 / 0.693 ≈ 2.89 bits/token` → divide by `3 bytes/token` = **`0.96 bits per byte`**. Compare against uniform 256-byte guessing (`8 bpb`) and everyday `gzip` (`2.5–3 bpb`): under `1.0 bpb` means >8× compression.

---

## 5. Concrete Grounded Analogies (Strictly Max ONE per Chunk)

| Chunk | Analogy | Purpose & Restraint |
| :--- | :--- | :--- |
| **Chunk 1** | **Sealed numbered shipping stickers** | Each BPE token ID is an opaque numbered sticker slapped onto a chunk of text. The model moves the sealed crate instantly—so it can't peek inside `" strawberry"` to count the `r`'s unless it spells the word out first. |
| **Chunk 2** | **A city map / GPS coordinate grid** | Embeddings place every token ID at a learned address where similar meanings share neighborhoods and relationships align along matching directions (no matrix drills). |
| **Chunk 3** | **A horse-race odds board** | Raw logits are unconstrained performance ratings; Softmax converts their *gaps* into calibrated odds summing to 100%, and temperature/top-`p`/min-`p` control how conservatively or boldly you place your next bet. |
| **Chunk 4** | **A steep confidence penalty meter** | Cross-entropy surprise punishes being sure and wrong far more harshly than admitting a toss-up—turning every next-token guess into one clean, honest scorecard. |

*(Do NOT stack extra analogies like "relay team," "library lookup," or "sheer-walled canyon" inside the same chunks.)*

---

## 6. Verified Facts, Metrics & Citations (Full Ch 1 Source Dump — Zero Truncation)

### Core Grounded Claims
- `[Confirmed]` Neural networks operate strictly on numbers, so text is converted to UTF-8 bytes and merged into subword tokens via Byte-Pair Encoding (BPE) (`https://www.youtube.com/watch?v=zduSFxRajkE`, Karpathy).
- `[Confirmed]` Tokenization explains concrete user quirks: counting *r*'s in `'strawberry'` fails when the word arrives as a single sealed token ID; non-English scripts often pay a 2–3× token tax ('fertility') on English-skewed vocabularies; orphaned/untrained tokenizer strings become glitch tokens (`https://www.youtube.com/watch?v=zduSFxRajkE`, `https://www.youtube.com/watch?v=7xTGNNLPyMI`).
- `[Confirmed]` Each token ID maps to a learned embedding vector (`https://jalammar.github.io/illustrated-word2vec/`), passes through model layers, and projects onto vocabulary logits converted into probabilities by Softmax (`https://writings.stephenwolfram.com/2023/02/what-is-chatgpt-doing-and-why-does-it-work/`).
- `[Confirmed]` Sampling knobs shape output distribution: temperature scales logit sharpness, top-`p` trims cumulative probability tails, and min-`p` clips implausible tokens relative to the top candidate (`https://ig.ft.com/generative-ai/`, `https://poloclub.github.io/transformer-explainer/`).
- `[Confirmed]` Cross-entropy prediction surprise punishes confident wrong predictions far more severely than humble uncertainty, forming the single training signal (`https://bbycroft.net/llm`).

### Additional Inline Papers Referenced in Legacy Modules
- Sennrich, Haddow & Birch (2016), *Neural Machine Translation of Rare Words with Subword Units* — `arXiv:1508.07909`
- Land & Bartolo (EMNLP 2024), *Fishing for Magikarp* (glitch tokens audit) — `arXiv:2405.05417`
- Singh & Strouse (2024) — right-aligned 3-digit numeric tokenization
- Byte Latent Transformer (BLT, Dec 2024) — `arXiv:2412.09871`
- H-Net (Jul 2025) — `arXiv:2507.07955`

### Full Source Dump for `ch01` (10 Verified Sources from `agent_guideline.md`)

| # | Title | Outlet / Domain | Date | Type | Epistemic Tag | Direct URL / arXiv |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Brendan Bycroft — LLM Visualization | `bbycroft.net` | See source | Technical Explainer / Reference | `[Confirmed]` | https://bbycroft.net/llm |
| 2 | nanoGPT | `github.com` | See source | Primary Code / Artifact Repo (Subsource) | `[Confirmed]` | https://github.com/karpathy/nanoGPT |
| 3 | Hugging Face — LLM Course | `huggingface.co` | See source | Lab Blog / Official Docs / System Card | `[Confirmed]` | https://huggingface.co/learn/llm-course |
| 4 | Financial Times — Generative AI exists because of the transformer | `ig.ft.com` | See source | Technical Explainer / Reference | `[Confirmed]` | https://ig.ft.com/generative-ai |
| 5 | Jay Alammar — The Illustrated Word2vec | `jalammar.github.io` | See source | Technical Explainer / Reference | `[Confirmed]` | https://jalammar.github.io/illustrated-word2vec |
| 6 | California Governor Vetoes AI Safety Bill SB 1047, Signs AB 2013 | `morganlewis.com` | See source | Technical Explainer / Reference | `[Confirmed]` | https://www.morganlewis.com/pubs/2024/10/california-governor-vetoes-ai-safety-bill-sb-1047-signs-ab-2013-requiring-generative-ai-transparency |
| 7 | Polo Club — Transformer Explainer | `poloclub.github.io` | See source | Technical Explainer / Reference | `[Confirmed]` | https://poloclub.github.io/transformer-explainer |
| 8 | Stephen Wolfram — What Is ChatGPT Doing … and Why Does It Work? | `writings.stephenwolfram.com` | See source | Technical Explainer / Reference | `[Confirmed]` | https://writings.stephenwolfram.com/2023/02/what-is-chatgpt-doing-and-why-does-it-work |
| 9 | Deep Dive into LLMs like ChatGPT - YouTube | `youtube.com` | See source | Community / Forum / Video / Tracker | `[Confirmed]` | https://www.youtube.com/watch?v=7xTGNNLPyMI |
| 10 | Let's build the GPT Tokenizer - YouTube | `youtube.com` | See source | Community / Forum / Video / Tracker | `[Confirmed]` | https://www.youtube.com/watch?v=zduSFxRajkE |

---

## 7. Chunk-by-Chunk Beat Outline (Target: 3,400–3,600 Words)

### Chunk 1 (850–900w): The Front Door & BPE Slicing
- **Hook:** Open the book on `"The capital of France is"` → `"Paris"`. Strip away the magic: no fact database, no grammar rules—just a numeric pipeline running one token at a time (a 70B model runs ~70B multiply-adds per token). Establish the book's lens: *theory explains why; cost decides what survives*.
- **UTF-8 Foundation:** Why 256 bytes beat 1.1M+ Unicode code points (`A`=1B, `é`=2B, `中`=3B, `😀`=4B); printable disguises (`Ġ`, `Ċ`).
- **BPE Merge Mechanics:** Brief 4-word trace (`newest_` shrinking from 7 → 4 tokens, 42.9% shorter); Philip Gage (1994) → Sennrich et al. (2016) → GPT-2 (2019). One-sentence nod to WordPiece/Unigram siblings.
- **Pre-Tokenization & Real-World Quirks:** Leading spaces glued to words; `"strawberry"` single-token blindness (sealed sticker analogy); left-to-right 3-digit slicing trap + `9.11` vs. `9.9`; non-English 2–3× token tax (fertility table across English / Chinese-friendly / English-heavy in 128k window); brief Llama 3 `<|eot_id|>` stop-token note; glitch token *mechanism preview* (`SolidGoldMagikarp` / *Fishing for Magikarp*).
- **Beat Transition:** Token IDs are arbitrary dictionary numbers—how does the model know `"Paris"` is a city close to `"France"` and far from `"banana"`?

### Chunk 2 (850–900w): Meaning Coordinates (Embeddings)
- **Why Lookup Tables Fail:** Brief contrast with n-grams ($50{,}000^5 \approx 3 \times 10^{23}$ five-word phrases). Counting cannot generalize to unseen sentences.
- **Continuous Coordinates (GPS Analogy):** Each integer token ID looks up a learned row of numbers—its **embedding vector**—placing words in a shared geometric space where related concepts cluster and directions carry meaning (conceptual/visual only, referencing Jay Alammar's *Illustrated Word2vec*).
- **Vocabulary Size Trade-off:** Show the 2023–2026 jump (Llama 2 `32k` → Llama 3 `128k` → Qwen `152k` → Llama 4 `202k` → Gemma 3 `262k`) and the real memory bill (untied input/output embeddings at $d = 4{,}096$: `262M` → `1.64B` params). One-sentence nod to dynamic byte-patching (BLT, H-Net) vs. 2026 BPE dominance.
- **What Embeddings Still Lack:** At the front door, `"bank"` or `"it"` always fetches the exact same static address—no context yet.
- **Beat Transition:** Suppose the model's middle layers have processed those vectors and handed off a final summary vector. Now it has to place a bet across 100,000+ candidate tokens.

### Chunk 3 (900w): The Vocabulary Race (Logits, Softmax & Sampling)
- **Raw Scores (Logits):** Output layer produces one unconstrained score per token (`" Paris" = 9.2`, `" Lyon" = 4.1`, `" the" = 2.0`). Why raw scores can't be sampled directly (negative numbers, don't sum to 1).
- **Softmax Calibration (Odds-Board Analogy):** Compute $P(\text{Paris}) \approx 99.3\%$. Explain the two practical rules: gap sensitivity (`+2` logit $\Rightarrow e^2 \approx 7.4\times$ ratio) and shift-invariance ($\max_j z_j$ subtraction to prevent overflow).
- **Autoregressive Decoding Loop:** Emit one token, append it, repeat (brief nod to Feb 2024 ChatGPT gibberish outage showing how one bad token snowballs).
- **Sampling Controls:** Worked `[2.0, 1.0]` logit example across `T = 0.5` (`[0.881, 0.119]`), `T = 1.0` (`[0.731, 0.269]`), `T = 2.0` (`[0.622, 0.378]`). Compare `top-k` (fixed cap), `top-p` (adaptive nucleus), and `min-p` (dynamic floor relative to $p_{\max}$). Note DeepSeek-R1's `T = 0.6, top-p = 0.95` and the 1-sentence caveat that even `T = 0` can vary across cloud batch sizes.
- **Beat Transition:** During generation, the model rolls the dice on those probabilities. During training, how do we grade whether that bet was good or disastrous?

### Chunk 4 (850–900w): Prediction Surprise & The Open Cliffhanger
- **Cross-Entropy Surprise (Penalty-Meter Analogy):** Introduce $-\ln p(y_{\text{true}})$. Contrast $p = 0.90$ (`0.11 nats`), $p = 0.50$ (`0.693 nats`), $p = 0.10$ (`2.30 nats`), and $p = 0.01$ (`4.605 nats`). Why confident misses sting exponentially harder than humble uncertainty.
- **Intuitive Entropy Floor:** Three-coin table (`0.693`, `0.325`, `0 nats`)—there is an irreducible randomness floor baked into language itself. No calculus, no Gibbs proof.
- **Perplexity & Bits per Byte (bpb):** Read `PPL = e^L` as effective equally likely choices. Explain why the 2023–2026 jump from `32k` to `262k` vocabularies broke raw perplexity comparisons across tokenizers. Walk through the clean `bpb` example (`2.0 nats` over `1,000` tokens / `3,000` bytes = `0.96 bpb` vs. `8 bpb` random and `2.5–3 bpb` gzip).
- **The Open Cliffhanger (→ Ch 2):** Everything in Chapter 1 turned one sentence into static coordinates and placed a single next-token bet. Yet `"The animal didn't cross the street because it was too tired"` vs. `"...too wide"` gives `"it"` the *exact same* front-door embedding! How do tokens talk to earlier words in the sentence before casting that final vocabulary bet? → **Chapter 2: Self-Attention.**

---

## 8. Explicit Strip List (DO NOT Import from Legacy Modules)

| Legacy Source | Bloat / Premature Math / Out-of-Scope Material to STRIP | Where It Belongs (If Anywhere) |
| :--- | :--- | :--- |
| `00-orientation.js` | Old 24-chapter course map, Routes A/B/C, 12-week study plan, 2017–2026 timeline table, 5-question ritual, Appendix A/B/C cross-refs, `6ND` / `16N` / `d_k` / `η, λ` notation tables | Cut (old textbook scaffolding) or Ch 4 (`6ND`) |
| `00b-primer.js` | §3 Matrices, `Q/K/V`, $QK^\top$, $2 \times 2$ hand-worked attention example | **Ch 2** |
| `00b-primer.js` | §2 $\partial\mathcal{L}/\partial\mathbf{z} = \mathbf{p} - \mathbf{y}$ gradient; §4 partial derivatives, chain-rule DAG, split-branch backprop worked example, PyTorch `.grad`/`zero_grad()` | **Ch 3** |
| `00b-primer.js` | §5 Gradient descent equation, 1D parabola stability proof ($\eta > 2/a$), learning-rate regime table, warmup/cosine/AdamW canyon analogy | **Ch 3** |
| `00b-primer.js` | §6 6-step training loop, `6N` FLOPs, `16 bytes/param` VRAM table, 70B = 1.1 TB calc; §7 2012–2017 history table | **Ch 4** / Part II |
| `00b-primer.js` | KV Cache mechanics (mentioned in §1) | **Ch 6** |
| `00b-primer.js` | All 5 self-test quizzes | Cut (no quizzes in *LLM Theory and Biography*) |
| `01-language-models.js` | §2 Add-one (Laplace) smoothing algebra `(\text{count}(c,w)+1)/(\text{count}(c)+V)`, backoff formulas, Lagrange-multiplier optimality sidebar | Cut (stripped per Ch 1 compression map) |
| `01-language-models.js` | §3 Formal KL divergence summation formula, Gibbs' inequality proof ($\ln u \le u - 1$), full `H(P,Q) = H(P) + D_KL` derivation, worked coin KL penalty arithmetic (`1.204 - 0.693 = 0.511`) | Cut / simplify to plain-English entropy-floor intuition |
| `01-language-models.js` | §4 3-line calculus derivation of $\partial\mathcal{L}/\partial z_i = p_i - y_i$, two-word error-gradient hand-calc (`-0.269, +0.269`), 4-word fill-in-the-blank quiz | **Ch 3** / cut |
| `01-language-models.js` | §5 4-beat training cycle, AdamW rolling RMS denominator oscillation anomaly | **Ch 3** |
| `01-language-models.js` | All 8 self-test quizzes & interactive JS `<div class="viz">` tag | Cut |
| `02-tokenization.js` | §2.3 `baaa` greedy-vs-optimal dictionary proof table (keep BPE limitation to one sentence max if needed) | Cut (low-value arithmetic detour) |
| `02-tokenization.js` | §2.4 Full WordPiece scoring formula $\frac{\text{count}(a,b)}{\text{count}(a)\text{count}(b)}$ and Unigram Viterbi details | Cut (keep 1-line sibling mention only) |
| `02-tokenization.js` | §4 Full 6-row `cl100k_base` regex syntax table (keep only plain-English behavior + leading space + 3-digit slicing example) | Cut (unnecessary regex trivia) |
| `02-tokenization.js` | §6.1 `3^2 = 9×` pairwise attention-matrix derivation (at most a 1-phrase forward pointer) | **Ch 2 / Ch 6** |
| `02-tokenization.js` | §7 Sequence packing, block-diagonal masks, chat-template loss masks, §7.1 4-stage training-data table (SFT/DPO/RLVR), data contamination / deduplication / noise box | **Ch 3** (data hygiene) & **Ch 5** (SFT/DPO/RLVR) |
| `02-tokenization.js` | §8 **ALL neural audio codec content** (waveforms, EnCodec 384→6 kbps, SoundStream RVQ 8 codebooks, Mimi 12.5 Hz, BPE-vs-RVQ table, regression guide) | **Ch 11** |
| `02-tokenization.js` | §9 Chapter glossary & all self-test quizzes | Cut |
| **Ch 1 Guideline** | Glitch tokens historical discovery narrative (`SolidGoldMagikarp` lore) | **Ch 15** (keep mechanism preview only in Ch 1) |
