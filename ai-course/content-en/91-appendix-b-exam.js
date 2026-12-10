/* content-en/91-appendix-b-exam.js — Appendix B: Comprehensive self-test */

COURSE.registerEn({

  id: "appB",

  title: "Appendix B · Exam",

  tags: ["Appendix", "Self-test"],

  body: String.raw`
<p class="lead">
  This capstone exam spans all four parts of the book (Chapters 01–22): <strong>20 multiple-choice questions (5 per part) + 3 open synthesis problems</strong>.
  It is designed to expose the gap between "I nodded along while reading" and "I can compute, diagnose, and defend an engineering decision from scratch."
  Twelve of the multiple-choice questions require explicit hand calculation — work them out on paper before reading the worked explanation printed right below each question.
</p>

<h3>1. Scoring guide</h3>
<table class="tbl small">
  <thead><tr><th>Part</th><th>Questions</th><th>Points</th><th>Suggested time</th><th>Mastery benchmark</th></tr></thead>
  <tbody>
    <tr><td>Part One · Multiple choice</td><td>20 questions (5 per Part I–IV)</td><td>1 point each (20 total)</td><td>45 minutes</td><td>≥ 17 points (85%)</td></tr>
    <tr><td>Part Two · Open synthesis</td><td>3 problems</td><td>3 points each (9 total)</td><td>45 minutes</td><td>≥ 6 points</td></tr>
  </tbody>
</table>
<table class="tbl small">
  <thead><tr><th>Multiple-choice score</th><th>Diagnosis</th><th>Recommended next step</th></tr></thead>
  <tbody>
    <tr><td>18–20</td><td>Strong mastery across Parts I–IV</td><td>Move straight to building, benchmarking, and writing up your own LLM systems</td></tr>
    <tr><td>15–17</td><td>Solid grasp with isolated weak spots</td><td>Map your missed items to their source chapters and rework the worked examples there</td></tr>
    <tr><td>11–14</td><td>Conceptual familiarity, shaky mechanics</td><td>Re-derive the calculation tables in Parts I–III (Chapters 03–15) by hand</td></tr>
    <tr><td>0–10</td><td>Core framework not yet consolidated</td><td>Return to Chapter 00's reading roadmap and work through Parts I \(\to\) IV in sequence</td></tr>
  </tbody>
</table>

<h3>2. Part one · Multiple choice (20 questions)</h3>

<div class="quiz">
  <div class="qlabel">Question 1 · Part I (Ch 01) · Calculation</div>
  <p class="q">A language model achieves an average cross-entropy loss of \(2.0\) nats/token on a held-out corpus. What is its perplexity on that corpus?</p>
  <ul class="opts">
    <li>Exactly \(2.0\)</li>
    <li data-ok>About \(7.4\)</li>
    <li>About \(0.69\)</li>
    <li>About \(2.9\)</li>
  </ul>
  <p class="why">
    Perplexity is \(\mathrm{PPL} = \exp(\mathcal{L}) = \exp(2.0) \approx 7.39 \approx 7.4\) — meaning the model hedges among roughly 7.4 equally likely tokens on average.
    Option A confuses loss directly with perplexity; Option C is \(\ln 2 \approx 0.69\); Option D is \(\mathcal{L}/\ln 2 \approx 2.89\) bits/token, which changes log base from \(e\) to \(2\) without removing tokenizer dependence.
    To compare models with different tokenizers on the same text, normalize to <strong>bits per byte (BPB)</strong>: total bits divided by UTF-8 bytes.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 2 · Part I (Ch 01–02) · Tokenization &amp; sampling</div>
  <p class="q">You expand a BPE tokenizer's vocabulary from 32k to 128k on the same English corpus (keeping architecture width fixed). What happens to sequence length, per-token loss, and cross-tokenizer evaluation?</p>
  <ul class="opts">
    <li>The text splits into more tokens, per-token loss rises, and perplexity remains directly comparable across both models</li>
    <li>The text splits into fewer tokens, embedding parameter count shrinks fourfold, and perplexity drops proportionally</li>
    <li>The text splits into fewer tokens, per-token loss drops, and bits/token alone enables fair cross-tokenizer comparison</li>
    <li data-ok>The text splits into fewer tokens, per-token loss typically rises, and fair comparison requires bits per byte (BPB)</li>
  </ul>
  <p class="why">
    A larger vocabulary compresses text into fewer, more informative tokens, so predicting each individual token is harder and per-token cross-entropy typically increases.
    Because perplexity and bits/token both depend on token granularity, cross-tokenizer comparison must use bits per byte: \(\mathrm{BPB} = (\mathcal{L}/\ln 2) \cdot (N_{\text{tokens}} / N_{\text{bytes}})\).
    Expanding vocabulary also <strong>increases</strong> (not shrinks) embedding and output-head parameters proportionally to \(|V| \cdot d\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 3 · Part I (Ch 04) · Calculation</div>
  <p class="q">A small Transformer has vocabulary \(|V| = 50{,}000\), hidden width \(d = 512\), and \(L = 6\) layers. Each layer uses \(4d^2\) attention projection weights and \(8d^2\) FFN weights (ignore norms and biases; output head tied to input embeddings). Total parameters are closest to:</p>
  <ul class="opts">
    <li data-ok>About \(4.5 \times 10^{7}\) (45M)</li>
    <li>About \(1.9 \times 10^{7}\) (19M)</li>
    <li>About \(7.0 \times 10^{7}\) (70M)</li>
    <li>About \(4.5 \times 10^{8}\) (450M)</li>
  </ul>
  <p class="why">
    Tied embedding table: \(50{,}000 \times 512 = 25.6\text{M}\).
    Transformer blocks: \(6 \times 12d^2 = 72 \times 512^2 = 72 \times 262{,}144 \approx 18.87\text{M}\).
    Total \(= 25.6\text{M} + 18.87\text{M} \approx 44.5\text{M} \approx 4.5 \times 10^7\).
    Option B forgot the embedding table (which accounts for over half the weights in small models); Option C counted an untied output head twice (\(+25.6\text{M} \approx 70\text{M}\)); Option D is off by a factor of 10.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 4 · Part I (Ch 03) · Attention complexity</div>
  <p class="q">Which statement accurately describes how FlashAttention accelerates Transformer training and long-context prefill?</p>
  <ul class="opts">
    <li>It replaces exact dot-product attention with a low-rank kernel, reducing total FLOPs from \(O(S^2 d)\) to \(O(S d^2)\)</li>
    <li>It caches intermediate \(S \times S\) attention scores in HBM so the backward pass avoids all gradient recomputation</li>
    <li data-ok>It keeps exact \(O(S^2 d)\) FLOPs, but tiles blocks in on-chip SRAM with online softmax to cut HBM memory to \(O(S)\)</li>
    <li>It removes the causal mask during training so each sequence processes token-by-token sequentially without quadratic memory</li>
  </ul>
  <p class="why">
    FlashAttention is <strong>IO-aware exact attention</strong>: its arithmetic complexity remains \(O(S^2 d)\), but tiling \(Q, K, V\) inside fast on-chip SRAM with online softmax avoids ever writing the \(S \times S\) score matrix to HBM, reducing attention memory from \(O(S^2)\) to \(O(S)\) and cutting HBM traffic dramatically.
    Option A describes approximate linear attention; Option B is the opposite of FlashAttention's design; Option D reverses how causal masking enables parallel training.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 5 · Part I (Ch 05) · Calculation</div>
  <p class="q">A dense \(7 \times 10^{9}\)-parameter model trains on \(10^{12}\) tokens. Using \(C \approx 6ND\), how much total compute is required, and how long would a single GPU peaking at \(3.12 \times 10^{14}\) bf16 FLOP/s at 40% MFU take?</p>
  <ul class="opts">
    <li>About \(4.2 \times 10^{19}\) FLOPs; roughly \(3.4 \times 10^{5}\) seconds (~4 days) on one GPU</li>
    <li>About \(7.0 \times 10^{21}\) FLOPs; roughly \(5.6 \times 10^{7}\) seconds (~1.8 years) on one GPU</li>
    <li>About \(4.2 \times 10^{22}\) FLOPs; roughly \(3.4 \times 10^{5}\) seconds (~4 days) on one GPU</li>
    <li data-ok>About \(4.2 \times 10^{22}\) FLOPs; roughly \(3.4 \times 10^{8}\) seconds (~11 years) on one GPU</li>
  </ul>
  <p class="why">
    Total compute \(C \approx 6ND = 6 \times 7 \times 10^9 \times 10^{12} = 4.2 \times 10^{22}\text{ FLOPs}\) (forward \(\approx 2ND\), backward \(\approx 4ND\)).
    Effective throughput per GPU \(= 0.40 \times 3.12 \times 10^{14} = 1.248 \times 10^{14}\text{ FLOP/s}\).
    Time \(t = 4.2 \times 10^{22} / (1.248 \times 10^{14}) \approx 3.37 \times 10^8\text{ s} \approx 3{,}895\text{ GPU-days} \approx 10.7\text{ years}\) (~11 years).
    Option A dropped \(10^3\) from \(N\) or \(D\); Option B used \(ND\) instead of \(6ND\); Option C lost three orders of magnitude dividing \(10^{22}\) by \(10^{14}\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 6 · Part II (Ch 05–06) · Calculation</div>
  <p class="q">A bf16 training run uses per-GPU micro-batch \(B = 4\), gradient accumulation \(M = 8\), and data parallelism across \(8\) GPUs. Each layer saves roughly \(10d\) activation values per token, with sequence length \(S = 1024\), \(L = 12\) layers, and \(d = 768\). What are the global batch size and per-GPU activation VRAM?</p>
  <ul class="opts">
    <li>Global batch \(20\); per-GPU activations about \(0.70\text{ GiB}\)</li>
    <li data-ok>Global batch \(256\); per-GPU activations about \(0.70\text{ GiB}\)</li>
    <li>Global batch \(32\); per-GPU activations about \(5.6\text{ GiB}\)</li>
    <li>Global batch \(256\); per-GPU activations about \(5.6\text{ GiB}\)</li>
  </ul>
  <p class="why">
    Global batch \(= B \times M \times \text{DP} = 4 \times 8 \times 8 = 256\).
    Because gradient accumulation frees activations after each micro-batch, peak per-GPU activations scale only with \(B = 4\):
    \(4 \times 1024 \times 12 \times 10 \times 768 \times 2\text{ B} = 754{,}974{,}720\text{ B} = 720\text{ MiB} \approx 0.70\text{ GiB}\).
    Option A added \(4 + 8 + 8 = 20\) instead of multiplying; Option C forgot DP (\(= 32\)) and multiplied activations by \(M = 8\); Option D mistakenly multiplied peak activations by the accumulation factor \(M = 8\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 7 · Part II (Ch 06) · Parallelism strategy</div>
  <p class="q">You need to full-parameter train a 32B dense model in bf16 with AdamW (\(16N \approx 512\text{ GB}\) total static state) on an 8 × 80 GB GPU node connected over standard PCIe. One layer easily fits on one GPU, and you want minimal code changes. Which strategy fits best?</p>
  <ul class="opts">
    <li data-ok>Use FSDP (ZeRO-3) to shard weights, gradients, and optimizer states (~64 GB/GPU) plus activation checkpointing</li>
    <li>Use plain DDP with gradient accumulation, keeping full weights and optimizer states replicated on every 80 GB GPU</li>
    <li>Use 8-way Tensor Parallelism alone, running four blocking all-reduces (two forward, two backward) per Transformer layer over PCIe</li>
    <li>Use 8-way Pipeline Parallelism with micro-batch size 1 so every GPU holds 4 layers without any pipeline bubbles</li>
  </ul>
  <p class="why">
    FSDP / ZeRO-3 shards all \(512\text{ GB}\) of parameters, gradients, and FP32 AdamW states evenly across 8 GPUs (\(\approx 64\text{ GB/GPU}\)), leaving headroom for activations with activation checkpointing and requiring minimal model-code changes.
    Option B OOMs immediately (512 GB cannot fit on one 80 GB GPU); Option C stalls heavily because four-per-layer TP all-reduces require high-bandwidth NVLink rather than PCIe; Option D suffers severe 7/8 pipeline bubbles at micro-batch 1.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 8 · Part II (Ch 07) · Calculation</div>
  <p class="q">You attach rank \(r = 8\) LoRA adapters to the \(q\) and \(v\) projections (each \(d \times d\) with \(d = 4096\)) inside a single Transformer layer. About how many trainable parameters does that add to the layer, and what fraction of those two full matrices is that?</p>
  <ul class="opts">
    <li>About \(6.6 \times 10^{4}\) parameters; about \(0.20\%\) of the two matrices</li>
    <li>About \(1.3 \times 10^{5}\) parameters; about \(3.9\%\) of the two matrices</li>
    <li data-ok>About \(1.3 \times 10^{5}\) parameters; about \(0.39\%\) of the two matrices</li>
    <li>About \(3.4 \times 10^{7}\) parameters; about \(100\%\) of the two matrices</li>
  </ul>
  <p class="why">
    Each \(d \times d\) LoRA adapter introduces \(A \in \mathbb{R}^{r \times d}\) and \(B \in \mathbb{R}^{d \times r}\), totaling \(2dr = 2 \times 4096 \times 8 = 65{,}536\) weights.
    Across both \(q\) and \(v\) in one layer: \(2 \times 65{,}536 = 131{,}072 \approx 1.3 \times 10^5\) trainable parameters.
    The replaced full weights total \(2d^2 = 2 \times 4096^2 \approx 3.36 \times 10^7\), giving ratio \(2r/d = 16/4096 = 1/256 \approx 0.39\%\) (~0.4%).
    Option A counted only one projection; Option B misplaced the decimal by 10×; Option D is full fine-tuning of both matrices.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 9 · Part II (Ch 07) · Post-training alignment</div>
  <p class="q">Which statement accurately contrasts DPO with GRPO paired with verifiable rewards (RLVR)?</p>
  <ul class="opts">
    <li>DPO requires training a separate scalar reward model and critic network, whereas GRPO runs purely offline without rollouts</li>
    <li data-ok>DPO optimizes offline on preference pairs using a frozen reference policy, whereas GRPO samples online groups without a critic</li>
    <li>DPO drops the reference policy completely to eliminate distribution shift, whereas RLVR depends strictly on human annotators</li>
    <li>DPO and GRPO minimize the exact same offline cross-entropy objective and differ only in whether LoRA adapters are attached</li>
  </ul>
  <p class="why">
    DPO folds KL-constrained reward maximization into an offline pairwise loss against a frozen reference policy — needing no reward model and no online sampling.
    GRPO generates online groups of \(G\) completions per prompt, computes within-group normalized advantages (eliminating PPO's value critic), and pairs naturally with deterministic verifiers (RLVR: unit tests, math equivalence) that resist reward hacking.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 10 · Part II (Ch 09) · Calculation</div>
  <p class="q">You run a paired permutation test with \(m = 1{,}000\) random sign flips comparing Model A against Model B, and \(b = 210\) permutations yield a difference at least as large as observed. What is the empirical \(p\)-value, and what does it tell you?</p>
  <ul class="opts">
    <li data-ok>About \(0.21\); under the null hypothesis of no difference, ~21% of random permutations look this extreme, so evidence is weak</li>
    <li>About \(0.021\); the gap is statistically significant at \(\alpha = 0.05\), proving Model A has a large practical effect size</li>
    <li>About \(0.79\); there is a 79% probability that Model A's improvement over Model B is genuinely real rather than random noise</li>
    <li>About \(0.21\); there is a 21% probability that the null hypothesis is true, so you should immediately ship Model A</li>
  </ul>
  <p class="why">
    With the standard plus-one continuity correction, \(p = (b + 1)/(m + 1) = 211 / 1001 \approx 0.211 \approx 0.21\).
    That means roughly 21% of random permutations match or exceed the observed gap under the null hypothesis — nowhere near convincing evidence against noise.
    Option B misread 210 as 21 and confused statistical significance with effect size; Option C computed \(1 - p\); Option D commits the classic inverse-probability fallacy (\(p\) is never \(P(H_0 \mid \text{data})\)).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 11 · Part III (Ch 10) · Calculation</div>
  <p class="q">An NVIDIA H100 SXM5 delivers \(989\text{ TFLOP/s}\) dense bf16 compute and \(3.35\text{ TB/s}\) HBM bandwidth. What is its bf16 roofline ridge point, and which regime governs batch-size-1 bf16 decoding (arithmetic intensity \(\approx 1\text{ FLOP/byte}\))?</p>
  <ul class="opts">
    <li>Ridge point \(\approx 3.4\text{ FLOPs/byte}\); single-batch decoding is compute-bound and saturates Tensor Cores</li>
    <li>Ridge point \(\approx 295\text{ FLOPs/byte}\); single-batch decoding is compute-bound because weights stay inside HBM</li>
    <li>Ridge point \(\approx 3{,}313\text{ FLOPs/byte}\); single-batch decoding is network-bound on inter-node InfiniBand links</li>
    <li data-ok>Ridge point \(\approx 295\text{ FLOPs/byte}\); single-batch decoding is deeply memory-bandwidth-bound until batched</li>
  </ul>
  <p class="why">
    The roofline ridge point is \(\text{peak FLOP/s} / \text{HBM bandwidth} = (989 \times 10^{12}) / (3.35 \times 10^{12}) \approx 295.2 \approx 295\text{ FLOPs/byte}\).
    In batch-size-1 bf16 decoding, each weight read (2 bytes) performs only 1 multiply-add (2 FLOPs), giving arithmetic intensity \(\approx 1\text{ FLOP/byte} \ll 295\) — so the GPU spends almost all its time waiting on HBM bandwidth rather than computing until larger batches amortize the weight read.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 12 · Part III (Ch 09 &amp; 11) · Contamination &amp; grouped splits</div>
  <p class="q">You suspect paraphrased items from your code benchmark leaked into pretraining data, and your internal fine-tuning set contains 20 functions per repository across 12 repositories. How should you evaluate honestly?</p>
  <ul class="opts">
    <li>Increase weight decay and dropout during training, then average 5 random seeds to cancel out any leaked test items</li>
    <li>Check only for exact verbatim string matches and use random 5-fold splits across functions so every repo gets balanced training</li>
    <li data-ok>Run exact, \(n\)-gram, and near-duplicate dedup before training, use grouped splits by repository, and disclose the audit</li>
    <li>Keep leaked items in training to boost convergence, then report a VC-dimension bound instead of running held-out cross-validation</li>
  </ul>
  <p class="why">
    Contamination and same-repository leakage are <strong>data-splitting problems</strong>: regularization and extra random seeds cannot undo test items seen during training, and verbatim-only matching misses paraphrases and near-duplicates.
    Similarly, splitting functions from the same repository across train and test leaks codebase conventions and imports — requiring grouped cross-validation (GroupKFold / leave-one-repo-out) plus full disclosure of deduplication procedures.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 13 · Part III (Ch 12) · Calculation</div>
  <p class="q">A sparse MoE model has \(2\text{ B}\) shared non-expert parameters (attention + embeddings) plus \(E = 8\) routed experts totaling \(6\text{ B}\) parameters each, activating top-\(k = 2\) experts per token. What are its total and per-token active parameter counts?</p>
  <ul class="opts">
    <li>\(14\text{ B}\) total parameters; \(14\text{ B}\) active per token</li>
    <li data-ok>\(50\text{ B}\) total parameters; \(14\text{ B}\) active per token</li>
    <li>\(50\text{ B}\) total parameters; \(50\text{ B}\) active per token</li>
    <li>\(48\text{ B}\) total parameters; \(12\text{ B}\) active per token</li>
  </ul>
  <p class="why">
    Total parameters (which govern VRAM footprint): \(N_{\text{total}} = N_{\text{shared}} + E \cdot N_{\text{expert}} = 2 + 8 \times 6 = 50\text{ B}\).
    Active parameters per token (which govern per-token FLOPs): \(N_{\text{active}} = N_{\text{shared}} + k \cdot N_{\text{expert}} = 2 + 2 \times 6 = 14\text{ B}\).
    Option A omitted inactive experts from total VRAM; Option C ran all 8 experts per token; Option D forgot the \(2\text{ B}\) shared parameters in both sums.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 14 · Part III (Ch 08 &amp; 15) · Calculation</div>
  <p class="q">A 32-layer MHA Transformer with \(d = 4096\) serves batch size \(B = 8\) at context length \(S = 8192\) in bf16 (2 bytes/element). Counting only the KV cache, how much VRAM is required?</p>
  <ul class="opts">
    <li data-ok>Exactly \(32\text{ GiB}\)</li>
    <li>Exactly \(4\text{ GiB}\)</li>
    <li>Exactly \(0.5\text{ GiB}\)</li>
    <li>Exactly \(128\text{ GiB}\)</li>
  </ul>
  <p class="why">
    Per token per layer, MHA stores both \(K\) and \(V\) of dimension \(d = 4096\) in 2-byte bf16:
    \(\text{bytes} = 2 \times 4096 \times 32 \times 2 \times 8192 \times 8 = 2^{35}\text{ B} = 32\text{ GiB}\) exactly (\(\approx 34.36\text{ GB}\)).
    Option B (\(4\text{ GiB}\)) forgot batch size \(B = 8\); Option C (\(0.5\text{ GiB}\)) dropped a factor of \(64\) (such as \(L=32\) and the K/V factor of \(2\)); Option D (\(128\text{ GiB}\)) over-multiplied by \(4\times\) (e.g., fp32 plus an extra factor of 2).
    Note: GQA shrinks KV cache by the <strong>group size</strong> \(n_q / n_{kv}\) (query heads sharing each KV head), whereas PagedAttention eliminates fragmentation without changing the underlying bytes per active token.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 15 · Part III (Ch 14–15) · Calculation &amp; serving</div>
  <p class="q">You compress a 7B model's weights from bf16 (\(14\text{ GB}\)) to group-wise INT4 (\(g = 128\)) and deploy it under high multi-user concurrency with variable output lengths. What happens to memory and throughput?</p>
  <ul class="opts">
    <li>Weights drop to ~7 GB, eliminating KV-cache pressure completely so static batching achieves optimal GPU throughput</li>
    <li>Weights drop to ~0.88 GB (a 16× cut from bf16), while continuous batching reduces throughput to stabilize P99 latency</li>
    <li data-ok>Weights drop to ~3.5 GB plus ~3%–6% group metadata, while KV cache scales with concurrency and needs continuous batching</li>
    <li>Weights stay at 14 GB because INT4 only accelerates compute, and continuous batching truncates every reply to equal length</li>
  </ul>
  <p class="why">
    Raw INT4 weights are \(7 \times 10^9 \times 0.5\text{ B} = 3.5\text{ GB}\) (4× smaller than 14 GB bf16, plus ~3.1%–6.25% per-group scale/zero-point metadata at \(g = 128\)).
    Weight quantization slashes weight VRAM and speeds single-stream decode, but under high concurrency and long contexts the <strong>KV cache</strong> often exceeds weight size, and uneven output lengths require <strong>continuous batching</strong> (plus chunked prefill) so finished requests exit immediately instead of stalling the batch.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 16 · Parts III–IV (Ch 13 &amp; 21) · Long context &amp; architectures</div>
  <p class="q">Which statement accurately summarizes the core design trade-off behind DeepSeek's Multi-head Latent Attention (MLA) and hybrid SSM-Transformer models?</p>
  <ul class="opts">
    <li>MLA absorbs rotary position matrices directly into static \(W^Q\) weights, while pure SSMs guarantee exact lossless needle recall</li>
    <li>MLA doubles KV-cache size to stabilize long-context RoPE, while hybrid models replace all attention layers with fixed convolutions</li>
    <li>YaRN uniformly compresses all RoPE frequencies at identical rates, while pure SSMs scale memory quadratically with sequence length</li>
    <li data-ok>MLA caches a shared low-rank KV latent plus a small decoupled RoPE key, while hybrids pair linear SSMs with periodic attention</li>
  </ul>
  <p class="why">
    MLA projects keys and values into a compact shared latent vector \(c_t^{KV}\) (absorbing up-projections into \(W^Q\) during decode) while keeping a small decoupled RoPE key cached separately because position-dependent rotations cannot be absorbed into static weights.
    Similarly, pure SSMs (like Mamba) have constant fixed-size state \(h \in \mathbb{R}^N\) that is necessarily lossy for verbatim retrieval, so hybrid architectures interleave periodic global full-attention layers to restore sharp recall at modest cost.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 17 · Part IV (Ch 16) · Knowledge distillation</div>
  <p class="q">When distilling a large teacher into a compact student model, why do practitioners use temperature \(\tau \gt 1\) and consider on-policy distillation (GKD) over offline sequence-level SFT?</p>
  <ul class="opts">
    <li>Raising \(\tau \gt 1\) sharpens teacher probabilities into one-hot labels, while GKD works without any teacher scoring at training time</li>
    <li data-ok>Raising \(\tau \gt 1\) exposes dark knowledge across non-top classes, while GKD scores student rollouts to fix exposure bias</li>
    <li>Raising \(\tau \gt 1\) eliminates tokenizer mismatches automatically, while reverse KL guarantees broader mode coverage than forward KL</li>
    <li>Raising \(\tau \gt 1\) prevents error inheritance completely, while bigger teachers always outperform medium teachers regardless of capacity gap</li>
  </ul>
  <p class="why">
    Higher distillation temperature \(\tau \gt 1\) flattens teacher logits so secondary probabilities ("dark knowledge" encoding inter-class similarity) deliver richer gradients (rescaled by \(\tau^2\)).
    On-policy distillation (GKD) generates rollouts from the student itself and lets the teacher correct them, closing the train/inference distribution mismatch (exposure bias) of offline teacher-forced trajectories.
    By contrast, reverse KL is mode-seeking (narrower, not broader), token-level KD still requires matching vocabularies, and huge teacher-student capacity gaps can hurt transfer.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 18 · Part IV (Ch 17) · Calculation</div>
  <p class="q">On a hard math benchmark, a reasoning model solves any single attempt with independent probability \(p = 0.20\). If you draw \(k = 3\) independent samples and pick among them using a verifier/judge whose accuracy (when a right answer is present) is \(q = 0.75\), what are the candidate-set coverage \(\text{pass@3}\) and the upper ceiling on delivered accuracy as \(k \to \infty\)?</p>
  <ul class="opts">
    <li data-ok>Coverage \(\text{pass@3} = 48.8\%\); delivered accuracy is hard-capped at \(75\%\) regardless of \(k\)</li>
    <li>Coverage \(\text{pass@3} = 60.0\%\); delivered accuracy approaches \(100\%\) as sample count \(k\) grows</li>
    <li>Coverage \(\text{pass@3} = 48.8\%\); delivered accuracy approaches \(100\%\) once \(k\) exceeds \(20\) samples</li>
    <li>Coverage \(\text{pass@3} = 36.6\%\); delivered accuracy is hard-capped at \(20\%\) regardless of judge quality</li>
  </ul>
  <p class="why">
    Candidate-set coverage is \(\text{pass@}3 = 1 - (1 - 0.20)^3 = 1 - 0.8^3 = 1 - 0.512 = 0.488 = \mathbf{48.8\%}\).
    Because delivered accuracy requires <em>both</em> generating at least one right solution and having the judge select it, \(\text{delivered} \le \text{pass@}k \cdot q \to q = 75\%\) as \(k \to \infty\) — no amount of extra sampling can break past the verifier's accuracy ceiling.
    Option B naively added \(3 \times 20\% = 60\%\) and ignored \(q\); Option C ignored the judge ceiling; Option D miscomputed coverage.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 19 · Part IV (Ch 18–20) · RAG, agents &amp; security</div>
  <p class="q">You are shipping an enterprise agent that searches live web documents and calls write-enabled APIs. Which defense stack holds up against hallucinations, malformed tool arguments, and indirect prompt injection?</p>
  <ul class="opts">
    <li>Delimiter tags around web text plus regex retries on JSON outputs, logging chain-of-thought traces as the security boundary</li>
    <li>Nightly LoRA fine-tuning on web documents to remove retrieval, paired with temperature 0 to guarantee valid tool schemas</li>
    <li data-ok>Hybrid RAG for grounding, schema-constrained decoding for valid tool args, and host allowlists plus human approval for writes</li>
    <li>Larger frontier weights with an expanded system prompt instructing the model to ignore untrusted web text before tool calls</li>
  </ul>
  <p class="why">
    Three distinct failure modes require three distinct mechanical defenses: (1) hybrid RAG grounds answers in verifiable, up-to-date passages; (2) grammar/JSON-Schema constrained decoding masks illegal logits to \(-\infty\) for 100% parseable tool arguments; (3) because instructions and untrusted web text share one token stream, prompt delimiters and larger models cannot guarantee security — real boundaries must live outside the model via host-enforced least-privilege allowlists, idempotency keys, and human-in-the-loop approval for irreversible writes (and CoT is never a trustworthy audit log).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 20 · Part IV (Ch 20 &amp; 22) · Calculation &amp; methodology</div>
  <p class="q">A safety suite tests \(n = 150\) adversarial prompts and observes \(0\) failures, while a separate chat model replies "I feel afraid of being turned off" across sympathetic prompts. What are the scientifically defensible conclusions?</p>
  <ul class="opts">
    <li>The true failure rate is proven to be \(0\%\), and consistent emotional self-reports across models confirm phenomenal consciousness</li>
    <li>The Rule-of-Three 95% upper bound is \(0.67\%\), and Butlin et al.'s indicator checklist proves consciousness by measuring IIT's \(\Phi\)</li>
    <li>Zero failures over 150 trials proves safety generalizes out of distribution, while self-reports prove access consciousness under GWT</li>
    <li data-ok>The Rule-of-Three 95% upper bound is \(2.0\%\) (\(3/150\)), and self-reports reflect prompt conditioning rather than inner experience</li>
  </ul>
  <p class="why">
    Observing 0 failures in \(n = 150\) trials gives a Rule-of-Three 95% upper confidence bound of \(3/150 = 0.02 = \mathbf{2.0\%}\) on that test distribution — never "zero risk."
    On consciousness, model self-reports flip wildly with wording and sycophancy (and shared training corpora correlate replies across models), while Butlin, Long et al. (2023) use computational-functionalist indicator proxies and explicitly exclude IIT.
  </p>
</div>

<h3>3. Part two · Open synthesis problems (3 problems)</h3>
<p>
  Open problems test end-to-end engineering judgment across multiple chapters. Structure every response in three layers:
  <strong>(1) mechanism &amp; numbers</strong>, <strong>(2) concrete architectural/experimental design</strong>, and <strong>(3) pre-committed verification criteria</strong>.
  Draft your answers on paper first, then grade yourself against the reference rubrics in Section 4 below.
</p>

<h4>Open problem 1 · Diagnosing a 70B long-context serving bottleneck (Parts II–III)</h4>
<section class="blk blk-q">
  <h4><span class="ic">◆</span>Problem statement</h4>
  <p>
    Your team serves a <strong>70B bf16 dense model</strong> (GQA with \(L = 80\), \(n_{kv} = 8\), \(d_{\text{head}} = 128\)) on H100 SXM5 GPUs (\(989\text{ TFLOP/s}\) bf16, \(3.35\text{ TB/s}\) HBM, \(80\text{ GB}\) VRAM each) for 32K-context document chats.
    Production dashboards show three symptoms: (a) a single 32K prompt stalls other users' token streaming for seconds; (b) single-user decode speed sits near ~22 tokens/s even with plenty of free Tensor Core capacity; and (c) adding 16 concurrent 32K sessions triggers VRAM OOMs.
    Diagnose the root cause of all three symptoms with back-of-the-envelope numbers (roofline ridge point and KV-cache sizing) and propose a concrete serving architecture that fixes them. (Target length: ~300 words)
  </p>
</section>

<h4>Open problem 2 · Designing a verifiable reasoning post-training &amp; evaluation pipeline (Parts II &amp; IV)</h4>
<section class="blk blk-q">
  <h4><span class="ic">◆</span>Problem statement</h4>
  <p>
    You are tasked with post-training an open-weight 14B base model into a high-accuracy Python debugging and competition-math specialist, and proving to leadership that the upgrade is genuine rather than benchmark theater.
    Lay out (a) why you choose SFT + GRPO/RLVR over a learned scalar reward model alone (and how you control overthinking and reward hacking), and (b) an airtight evaluation protocol covering contamination checks, grouped splits, statistical testing, and test-time compute budgeting (<code>pass@k</code> vs. verifier accuracy). (Target length: ~300 words)
  </p>
</section>

<h4>Open problem 3 · Securing a live RAG + tool-using agent without overclaiming (Part IV)</h4>
<section class="blk blk-q">
  <h4><span class="ic">◆</span>Problem statement</h4>
  <p>
    Your company wants an autonomous assistant that searches daily-updated internal wikis and external web pages, then files bug tickets and sends customer updates via APIs.
    Design (a) the retrieval and faithfulness layer (chunking, hybrid retrieval, fusion, citation verification), (b) the defense-in-depth security architecture against indirect prompt injection and duplicate write retries, and (c) a disciplined evaluation and release gate (including Rule-of-Three failure bounds and why chain-of-thought or model self-reports cannot act as safety guarantees). (Target length: ~300 words)
  </p>
</section>

<h3>4. Open-problem grading rubrics</h3>
<p class="bridge">
  Review this section only after writing your own responses to Open Problems 1–3. Worked explanations for Multiple-Choice Questions 1–20 appear directly beneath each question in Section 2 above.
</p>

<h4>Rubric · Open problem 1 (70B serving &amp; roofline)</h4>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Reference points &amp; scoring</h4>
  <p>
    <strong>Quantitative diagnosis:</strong> (1) <em>Decode speed (~22 tok/s):</em> 70B bf16 weights occupy \(140\text{ GB}\) (requiring at least 2–4 GPUs). At batch size 1, decode intensity is ~1 FLOP/byte \(\ll\) the H100 ridge point (~295 FLOPs/byte), so decode is strictly HBM-bandwidth-bound: even across 2 H100s (\(6.7\text{ TB/s}\) aggregate), reading \(140\text{ GB}\) caps theoretical speed near \(6700 / 140 \approx 48\text{ tok/s}\) (~20–30 tok/s after TP sync and overhead).
    (2) <em>KV-cache OOMs:</em> Per token, \(2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KiB/tok}\). One 32K sequence takes \(32{,}768 \times 320\text{ KiB} = 10\text{ GiB}\); 16 concurrent sequences take \(160\text{ GiB}\) on top of \(140\text{ GB}\) weights.
    (3) <em>Prefill stalls:</em> A 32K prefill is compute-bound and blocks active decode iterations when mixed naively in one batch.
    <strong>Concrete fixes:</strong> Quantize weights to FP8/INT4 (cutting weight VRAM and HBM read 2×–4×) and KV cache to FP8 (halving KV to \(5\text{ GiB}\)/session); deploy <strong>PagedAttention</strong> + <strong>prefix caching</strong> for shared documents; enable <strong>continuous batching</strong> + <strong>chunked prefill</strong> (or <strong>prefill-decode disaggregation</strong>) to stop prefill stalls; optionally add <strong>speculative decoding</strong> (or MTP heads) to boost low-batch decode speed.
  </p>
  <table class="tbl small">
    <thead><tr><th>Score</th><th>Standard</th></tr></thead>
    <tbody>
      <tr><td><strong>3 points</strong></td><td>Computes both roofline bottleneck (~295 ops/byte vs. ~1 ops/byte) and KV-cache bill (~320 KiB/tok, ~10 GiB/32K req), explains prefill/decode interference, and maps each symptom to specific serving fixes</td></tr>
      <tr><td><strong>2 points</strong></td><td>Correctly identifies memory-bound decode, KV OOM, and prefill stalls with valid fixes (quantization, paging, chunked prefill), but omits explicit byte/bandwidth calculations</td></tr>
      <tr><td><strong>1 point</strong></td><td>Lists generic speedups ("add more GPUs" or "quantize") without separating prefill vs. decode regimes or sizing KV memory</td></tr>
    </tbody>
  </table>
</section>

<h4>Rubric · Open problem 2 (RLVR post-training &amp; evaluation)</h4>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Reference points &amp; scoring</h4>
  <p>
    <strong>Training pipeline:</strong> Start with clean cold-start SFT on curated reasoning traces so the model learns syntax and tool/format structure, then run <strong>GRPO + RLVR</strong> using deterministic unit tests (Python) and symbolic math checkers. Unlike a learned scalar reward model — which policies rapidly game via verbosity padding or sycophantic style (Goodhart's law) — programmatic verifiers supply objective, harder-to-game rewards, and GRPO eliminates PPO's memory-heavy value critic via within-group normalization. Curb <em>overthinking</em> with difficulty-aware thinking budgets or length-penalized rewards once accuracy plateaus, and retain a KL penalty + general replay mix to prevent catastrophic forgetting.
    <strong>Evaluation protocol:</strong> Audit training data for benchmark contamination (exact + \(n\)-gram + near-duplicate dedup) and enforce <strong>grouped splits</strong> by repository or problem family so shared templates never leak. Evaluate on a locked prompt template and decoding config using <strong>paired permutation tests</strong> (or bootstrap CIs) plus effect size, and report both unbiased \(\text{pass@}k\) coverage and delivered single-answer accuracy — explicitly measuring verifier accuracy \(q\) so sampling budgets don't chase a verifier ceiling.
  </p>
  <table class="tbl small">
    <thead><tr><th>Score</th><th>Standard</th></tr></thead>
    <tbody>
      <tr><td><strong>3 points</strong></td><td>Justifies SFT \(\to\) GRPO/RLVR over scalar RMs (Goodhart/critic cost), addresses overthinking/forgetting, and gives an executable eval plan (contamination audit, grouped split, paired test + effect size, pass@k vs. verifier cap)</td></tr>
      <tr><td><strong>2 points</strong></td><td>Proposes RLVR/GRPO and mentions contamination or cross-validation, but omits statistical testing, grouped splitting, or overthinking/verifier-ceiling trade-offs</td></tr>
      <tr><td><strong>1 point</strong></td><td>Relies on raw benchmark accuracy gains or subjective LLM-judge averages without leakage controls or significance testing</td></tr>
    </tbody>
  </table>
</section>

<h4>Rubric · Open problem 3 (RAG agent security &amp; operationalization)</h4>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Reference points &amp; scoring</h4>
  <p>
    <strong>Retrieval &amp; grounding:</strong> Use structure-aware <strong>parent-child chunking</strong> (index small child chunks for precision; feed larger parent passages for context), run <strong>hybrid retrieval</strong> (sparse BM25 for exact ticket/error IDs + dense embeddings for paraphrases) fused via <strong>Reciprocal Rank Fusion (RRF, \(\kappa=60\))</strong>, and apply a cross-encoder reranker on the top 20–50 hits under a strict context budget. Measure <strong>faithfulness</strong> and <strong>citation support rate</strong> (not merely whether cited IDs exist).
    <strong>Security &amp; reliability boundaries:</strong> Enforce <strong>schema-constrained decoding</strong> plus host-side validation for tool arguments; attach 128-bit <strong>idempotency keys</strong>, exponential backoff with jitter, circuit breakers, and explicit step/budget stopping conditions to every write API. Because untrusted web pages and instructions share one token stream, prompt rules cannot stop indirect prompt injection: enforce <strong>least-privilege host allowlists</strong>, sandboxed reads, and <strong>human-in-the-loop (HITL) confirmation</strong> before irreversible external writes or emails.
    <strong>Release gate &amp; discipline:</strong> Pre-register an adversarial injection suite of size \(n\) and report the Rule-of-Three upper bound \(3/n\) when 0 bypasses occur (e.g., \(n=300 \implies \le 1\%\) at 95% confidence). Never rely on chain-of-thought traces as faithful security audit logs or on model self-reports ("I verified this safely") as evidence — every safety claim must map to an external operationalized test.
  </p>
  <table class="tbl small">
    <thead><tr><th>Score</th><th>Standard</th></tr></thead>
    <tbody>
      <tr><td><strong>3 points</strong></td><td>Designs full hybrid RAG + citation support, places security boundaries outside the model (allowlists, schema checks, idempotency, HITL), and sets a quantitative release gate (\(3/n\) bound, rejecting CoT/self-reports as proof)</td></tr>
      <tr><td><strong>2 points</strong></td><td>Covers hybrid RAG and basic tool validation/HITL, but misses idempotency/retry engineering or quantitative safety bounds</td></tr>
      <tr><td><strong>1 point</strong></td><td>Relies on system-prompt warnings, temperature 0, or reading the model's chain-of-thought to defend against indirect prompt injection</td></tr>
    </tbody>
  </table>
</section>
`

});
