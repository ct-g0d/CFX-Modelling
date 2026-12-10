/* content-en/90-appendix-a-glossary.js — Appendix A: Glossary */

COURSE.registerEn({

  id: "appA",

  title: "Appendix A · Glossary",

  tags: ["Appendix", "Glossary"],

  body: String.raw`
<p class="lead">
  This is a quick-reference sheet, not a tutorial: each term gets a concise one-line explanation anchored to checkable facts — shapes, formulas, defaults, or failure modes.
  Use it both ways: when you hit an unfamiliar term in the main text, come back here to locate its domain; when solving problems or tuning hyperparameters, check here first to confirm two similar terms are not the same thing.
  Four pairs blurred most often in practice — perplexity vs. accuracy, prefill vs. decode, LoRA rank vs. learning rate, and RAG vs. fine-tuning — sit side by side in Section 15 (alongside four more classic pairs).
  Terms are organized into 15 sections covering Modules 01–22, <strong>303 rows</strong> in total (295 glossary entries plus 8 commonly confused pairs), ready for writing reports, reading papers, and aligning terminology with teammates.
</p>

<h3>1. Probability and objectives (Module 01)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Cross-entropy</strong></td><td>Computes \(-\log p(\text{correct token})\) at each position and averages across positions; it is the sole pretraining objective of language models, equivalent to maximum likelihood, and lower values mean higher probability on the right token.</td></tr>
    <tr><td><strong>Perplexity</strong></td><td>The exponential of cross-entropy, \(\exp(\mathcal{L})\); a perplexity of 20 reads as "hedging among an average of 20 equally likely candidates." Because it depends on the tokenizer and dataset entropy, use bits/byte when comparing tokenizers on the same text.</td></tr>
    <tr><td><strong>Maximum likelihood</strong></td><td>Choosing parameters that maximize the probability of observing the training corpus; under independent samples, minimizing negative log-likelihood is mathematically identical to minimizing cross-entropy.</td></tr>
    <tr><td><strong>KL divergence</strong></td><td>An asymmetric measure \(D_{\mathrm{KL}}(P \,\|\, Q) \ge 0\) of how distribution \(Q\) diverges from \(P\); swapping \(P\) and \(Q\) changes the value, and \(\text{cross-entropy} = \text{data entropy} + D_{\mathrm{KL}}(P_{\text{data}} \,\|\, P_{\text{model}})\).</td></tr>
    <tr><td><strong>Logits</strong></td><td>The unnormalized real-valued score vector before softmax, with length equal to the vocabulary size \(|V|\); sampling controls like temperature, top-\(k\), and top-\(p\) act only on logits and leave model weights untouched.</td></tr>
    <tr><td><strong>Softmax</strong></td><td>Exponentiates each logit and divides by the sum, turning scores into a probability distribution; it preserves ordering, sharpens large gaps, and is shift-invariant (adding any constant to all logits gives the exact same output).</td></tr>
    <tr><td><strong>Temperature (\(T \gt 0\))</strong></td><td>Divides logits by \(T\) before softmax: \(0 \lt T \lt 1\) sharpens the distribution toward argmax, \(T \gt 1\) flattens it for more randomness, and \(T \to 0^{+}\) recovers greedy decoding.</td></tr>
    <tr><td><strong>Entropy (\(H\))</strong></td><td>The expected value of \(-\log p\) under the true data distribution, setting the irreducible lower bound on cross-entropy; code and boilerplate have lower entropy than open chat, so raw loss values cannot be compared across datasets.</td></tr>
    <tr><td><strong>Bits per byte (bpb)</strong></td><td>Cross-entropy divided by \(\ln 2\) (to convert nats to bits) and then divided by average bytes per token; normalizing per byte allows fair comparison across different tokenizers on the same evaluation text.</td></tr>
    <tr><td><strong>Nats</strong></td><td>Negative log-likelihood measured in natural-log units (base \(e\)), the default unit of PyTorch cross-entropy; \(1\text{ nat} = 1/\ln 2 \approx 1.4427\text{ bits}\).</td></tr>
  </tbody>
</table>

<h3>2. Tokenization and data engineering (Modules 02 &amp; 11)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Token</strong></td><td>The smallest discrete unit a model reads or emits — a byte, character, or subword; every internal computation runs on integer token IDs.</td></tr>
    <tr><td><strong>Vocabulary (\(|V|\))</strong></td><td>The fixed mapping between tokens and integer IDs, typically 32,000 to 256,000+ entries; both the embedding table row count and output logit vector length equal \(|V|\).</td></tr>
    <tr><td><strong>Byte-pair encoding (BPE)</strong></td><td>Starts from characters or bytes and repeatedly merges the most frequent adjacent pair until reaching target vocabulary size; the default tokenizer algorithm in the GPT, Llama, and Qwen families.</td></tr>
    <tr><td><strong>Byte-level tokenization</strong></td><td>Encodes text into UTF-8 bytes before applying BPE, guaranteeing that every Unicode character, emoji, or binary snippet is representable with zero out-of-vocabulary unknowns.</td></tr>
    <tr><td><strong>Special token</strong></td><td>Reserved IDs outside normal text — such as <code>&lt;|endoftext|&gt;</code>, <code>&lt;|im_start|&gt;</code>, and <code>&lt;|tool_call|&gt;</code> — marking document boundaries, chat roles, and tool invocations.</td></tr>
    <tr><td><strong>Chat template</strong></td><td>A fixed formatting schema (such as ChatML) that serializes system, user, and assistant turns with special tokens; any mismatch between training and inference templates degrades quality immediately.</td></tr>
    <tr><td><strong>Sequence packing</strong></td><td>Concatenates multiple short documents end to end to fill a fixed sequence length and eliminate padding waste; requires a block-diagonal attention mask so separate documents cannot attend across boundaries.</td></tr>
    <tr><td><strong>Loss mask</strong></td><td>A length-\(T\) vector of 0s and 1s that zeroes out cross-entropy loss on prompt and padding tokens, backpropagating gradients only through the target response tokens.</td></tr>
    <tr><td><strong>Teacher forcing</strong></td><td>Feeds the ground-truth prefix rather than the model's own predictions during training so a single parallel forward pass computes the loss across all \(T\) positions simultaneously.</td></tr>
    <tr><td><strong>Shift-by-one</strong></td><td>Constructs next-token training pairs by taking positions \(x_0, \dots, x_{T-2}\) as inputs and \(x_1, \dots, x_{T-1}\) as targets so every position predicts its immediate successor.</td></tr>
    <tr><td><strong>Deduplication</strong></td><td>Removes exact and near-duplicate documents from a corpus (commonly via MinHash plus LSH); leaving duplicates intact wastes compute, inflates verbatim memorization, and raises overfitting risk.</td></tr>
    <tr><td><strong>Perplexity / quality filtering</strong></td><td>Scores web documents with a lightweight reference language model or classifier to discard gibberish, boilerplate, and spam before pretraining; overly aggressive filtering can strip rare dialects and domains.</td></tr>
    <tr><td><strong>Synthetic data</strong></td><td>Training examples generated or rewritten by strong models (often verified by compilers, unit tests, or math solvers); unlocks domains where human data is scarce, but unverified recursive loops risk model collapse.</td></tr>
    <tr><td><strong>Data mixing &amp; curriculum</strong></td><td>Setting domain proportions (web, code, math, books) and shifting toward higher-quality or longer-context mixtures late in training; domain weights often matter more than small architectural tweaks.</td></tr>
    <tr><td><strong>Contamination</strong></td><td>Evaluation questions leaking into the training corpus, artificially inflating benchmark scores; audited via \(n\)-gram overlap, perplexity gaps, and held-out private test splits.</td></tr>
    <tr><td><strong>TinyStories</strong></td><td>A synthetic corpus of short stories constrained to toddler-level vocabulary; its clean grammar lets tiny models learn coherent narratives, making it a staple for teaching and ablations.</td></tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Reading tip: three hard facts behind every entry</h4>
  <p>
    Every entry in this glossary aims to anchor on at least one checkable fact: <strong>shape</strong> (which tensor scales with \(|V|\) or \(T\)), <strong>scale or defaults</strong> (typical values, ratios, or byte counts),
    and <strong>failure mode</strong> (what breaks if you get it wrong). If you can only recite a circular phrase for a term from a main chapter, go back to that module and re-check its worked example.
  </p>
</section>

<h3>3. Architecture, attention, and MoE (Modules 03, 04 &amp; 12)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Embedding</strong></td><td>A lookup table mapping integer token IDs to \(d\)-dimensional vectors, with shape \(|V| \times d\); input embeddings and output projection weights are often shared (tied embeddings) on smaller models to save parameters.</td></tr>
    <tr><td><strong>Positional encoding</strong></td><td>Injects token-order information because raw self-attention is permutation-equivariant; early Transformers used fixed sinusoids, while modern LLMs almost universally use RoPE (or ALiBi).</td></tr>
    <tr><td><strong>Rotary position embedding (RoPE)</strong></td><td>Pairs up query and key coordinates and rotates each pair by a position-dependent angle; dot-product scores then depend only on relative distance, and adjusting rotation frequencies extends context length.</td></tr>
    <tr><td><strong>ALiBi</strong></td><td>Attention with Linear Biases: adds no positional vectors, instead subtracting a head-specific slope times token distance directly from attention scores; extrapolates cleanly, though needle-retrieval recall often trails RoPE.</td></tr>
    <tr><td><strong>Attention</strong></td><td>Uses query-key similarity weights to compute a content-addressed weighted average of value vectors, replacing sequential recurrence with parallel all-to-all routing across positions.</td></tr>
    <tr><td><strong>Query, key, value (\(Q, K, V\))</strong></td><td>Three linear projections of the input hidden states; the raw score matrix \(QK^{\top}\) has shape \(T \times T\), which is the exact source of quadratic \(O(T^2)\) compute and naive activation memory.</td></tr>
    <tr><td><strong>Scaled dot-product attention</strong></td><td>Divides \(QK^{\top}\) by \(\sqrt{d_{\text{head}}}\) before softmax so score variance stays near 1 as head dimension grows, preventing softmax from saturating into near-zero gradients.</td></tr>
    <tr><td><strong>Multi-head attention (MHA)</strong></td><td>Splits hidden width \(d\) into \(h\) parallel heads of size \(d_{\text{head}} = d/h\) before concatenating and projecting back; heads specialize (copying, syntax, local context) while total projection parameters stay identically equal to \(4d^2\).</td></tr>
    <tr><td><strong>Causal mask</strong></td><td>Sets all entries above the main diagonal of \(QK^{\top}\) to \(-\infty\) so position \(t\) attends only to positions \(\le t\); omitting it yields suspiciously low training loss and completely broken generation.</td></tr>
    <tr><td><strong>KV cache</strong></td><td>Stores past key and value tensors during autoregressive decoding so each new token avoids recomputing the entire prefix; VRAM grows linearly with sequence length and concurrency, making it the top serving bottleneck.</td></tr>
    <tr><td><strong>MQA / GQA</strong></td><td>Multi-Query and Grouped-Query Attention share fewer KV heads across query heads (GQA commonly sets \(n_{kv}\) to \(1/4\) or \(1/8\) of query heads), cutting KV-cache VRAM 4×–8× with negligible quality loss.</td></tr>
    <tr><td><strong>FlashAttention</strong></td><td>Tiles \(Q, K, V\) and runs exact online softmax inside fast on-chip SRAM without ever materializing the full \(T \times T\) matrix in HBM; cuts attention memory from \(O(T^2)\) to \(O(T)\) and yields 2×–4× speedups.</td></tr>
    <tr><td><strong>RMSNorm / LayerNorm</strong></td><td>LayerNorm subtracts the mean, divides by standard deviation, and applies gain plus bias; RMSNorm divides only by the root mean square with no mean subtraction or bias, saving bandwidth and serving as the modern LLM default.</td></tr>
    <tr><td><strong>Residual connection</strong></td><td>Adds each sublayer's output back to its input (\(x + f(x)\)), creating an unbroken gradient highway across layers so models learn incremental updates and scale smoothly past 100 blocks.</td></tr>
    <tr><td><strong>SwiGLU</strong></td><td>A gated feed-forward block computing \(W_{\text{down}}\big(\mathrm{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big)\) (or row-vector \((\mathrm{SiLU}(x W_1) \odot x W_3) W_2\)); beats ReLU MLPs while setting hidden width to \(\frac{8}{3}d\) (about \(2/3\) of \(4d\)) to match a standard 2-matrix FFN's \(8d^2\) parameter count.</td></tr>
    <tr><td><strong>Mixture of Experts (MoE)</strong></td><td>Replaces a dense FFN with many expert FFNs plus a router that activates only top-\(k\) experts per token; decouples total parameter capacity from per-token FLOPs at the cost of higher VRAM and all-to-all communication.</td></tr>
    <tr><td><strong>Router</strong></td><td>The lightweight linear gate scoring every expert for each token in an MoE layer; without load balancing, a few experts capture all tokens (routing collapse) while the rest stay undertrained.</td></tr>
    <tr><td><strong>DeepSeekMoE</strong></td><td>Combines always-active shared experts (for common syntax and facts) with many fine-grained routed experts, increasing specialization while keeping active FLOPs small.</td></tr>
    <tr><td><strong>Auxiliary-loss-free load balancing</strong></td><td>Balances MoE expert loads by dynamically nudging per-expert routing bias terms based on observed load rather than adding an auxiliary penalty to the loss, avoiding interference with language-modeling gradients.</td></tr>
    <tr><td><strong>Capacity factor &amp; token dropping</strong></td><td>Caps how many tokens one MoE expert processes per batch to keep tensor shapes static; tokens exceeding capacity are dropped (passed via residual skip), harming quality if routing is imbalanced.</td></tr>
    <tr><td><strong>Context window</strong></td><td>The maximum token count \(T\) a model processes in one forward pass, constrained by positional encoding, training length, and KV-cache VRAM; text truncated outside the window is completely invisible to the model.</td></tr>
    <tr><td><strong>Parameter count (\(N\))</strong></td><td>Total trainable weights obtained by summing matrix sizes across all layers; in MoE models always distinguish total \(N\) (VRAM) from active \(N_{\text{act}}\) (per-token FLOPs).</td></tr>
    <tr><td><strong>Depth (\(L\))</strong></td><td>The number of stacked Transformer blocks, setting the sequential dependency chain and pipeline-parallelism granularity; too shallow caps multi-step reasoning, while extreme depth raises latency and stability demands.</td></tr>
    <tr><td><strong>Hidden dimension (\(d\))</strong></td><td>The width of the residual stream from which most layer shapes derive (\(d_{\text{head}} = d/h\), SwiGLU width \(\approx \frac{8}{3}d\)); drives per-layer FLOPs and serves as the split axis for tensor parallelism.</td></tr>
  </tbody>
</table>

<h3>4. Pretraining and optimization (Module 05)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Pretraining</strong></td><td>Next-token prediction on trillions of unlabeled tokens to build broad world knowledge and language fluency; it sets the capability ceiling that later fine-tuning reshapes but cannot easily replace.</td></tr>
    <tr><td><strong>Fine-tuning</strong></td><td>Continuing training from pretrained weights on smaller curated datasets at a learning rate 1–3 orders of magnitude lower than pretraining, steering style, format, and domain behavior.</td></tr>
    <tr><td><strong>AdamW</strong></td><td>Adam with decoupled weight decay, tracking exponential moving averages of first (\(m\)) and second (\(v\)) gradient moments; in bf16 mixed precision, FP32 master weights plus \(m, v\) take \(12N\) bytes — 6× bf16 weight VRAM (4× for moments alone; 2× only in pure FP32).</td></tr>
    <tr><td><strong>Muon</strong></td><td>An optimizer that approximately orthogonalizes 2D weight-matrix updates via Newton-Schulz iterations; often converges faster than AdamW at large scale, while 1D parameters and embeddings still use AdamW.</td></tr>
    <tr><td><strong>Warmup</strong></td><td>Linearly ramps the learning rate from near 0 to its peak over the initial 1%–2% of steps so large early gradients do not destabilize randomly initialized weights and Adam's early second-moment estimates.</td></tr>
    <tr><td><strong>Cosine decay &amp; WSD</strong></td><td>Cosine decay lowers the learning rate smoothly along a half-cosine curve toward ~10% of peak; Warmup-Stable-Decay (WSD) holds a constant plateau and decays rapidly at the end so training can extend cleanly from any plateau checkpoint.</td></tr>
    <tr><td><strong>Decoupled weight decay</strong></td><td>Directly shrinks weights by a small fraction each step (\(\theta \leftarrow (1 - \eta\lambda)\theta\)) outside the adaptive gradient update; in Adam this differs from adding an \(L_2\) penalty to the loss, which is why AdamW decouples it.</td></tr>
    <tr><td><strong>Gradient clipping</strong></td><td>Rescales the full gradient vector whenever its global \(L_2\) norm exceeds a threshold (commonly 1.0), shrinking step size without altering direction to stop sudden spikes from turning into NaNs.</td></tr>
    <tr><td><strong>Gradient accumulation</strong></td><td>Sums gradients across \(M\) micro-batches before taking one optimizer step, trading extra step time for the effective batch size of a larger cluster without extra activation VRAM.</td></tr>
    <tr><td><strong>Batch size</strong></td><td>Total tokens covered by one parameter update; too small yields noisy updates and poor GPU utilization, while pushing past the critical batch size wastes compute with diminishing returns.</td></tr>
    <tr><td><strong>Sequence length (\(T\))</strong></td><td>Tokens per training sequence; because attention scales as \(O(T^2)\), long sequences dominate pretraining FLOPs and are typically introduced in staged late-training extensions.</td></tr>
    <tr><td><strong>Mixed precision (bf16, fp16, fp8, fp4)</strong></td><td>Runs matrix multiplies in low precision while keeping master weights and accumulations in FP32; bf16 matches FP32's exponent range (no loss scaling), fp16 needs dynamic loss scaling, fp8 needs block/tensor scales, and fp4 (NVFP4/MXFP4) uses fine microscaling on Blackwell-class hardware.</td></tr>
    <tr><td><strong>Loss spike</strong></td><td>A sudden sharp jump in training loss caused by bad data batches, extreme logits, or an excessive learning rate; standard recovery rewinds to an earlier checkpoint, skips the bad batch, and trims the learning rate.</td></tr>
    <tr><td><strong>Checkpoint</strong></td><td>Periodic snapshot of model weights, optimizer states, and data-loader position saved to storage; indispensable for fault recovery, spike rollbacks, annealing branches, and ablations.</td></tr>
    <tr><td><strong>Scaling law</strong></td><td>Empirical power-law drop in cross-entropy loss as parameters \(N\), tokens \(D\), and compute \(C\) grow, turning small proxy sweeps into quantitative forecasts for multi-million-dollar runs.</td></tr>
    <tr><td><strong>Chinchilla-optimal</strong></td><td>For a fixed training FLOP budget, scaling parameters and training tokens roughly in a 1:20 ratio (\(D \approx 20N\)) minimizes training loss; optimizes training compute, not downstream inference cost.</td></tr>
    <tr><td><strong>Over-training</strong></td><td>Deliberately training a compact model far past \(20N\) tokens (often \(100N\)–\(1000N+\)), spending more training compute up front to slash serving latency and cost over billions of inference queries.</td></tr>
    <tr><td><strong>Mid-training &amp; annealing (cooldown)</strong></td><td>Late-stage pretraining extending context length and upsampling curated math, code, and reasoning corpora while rapidly decaying the learning rate toward zero for a steep final loss drop.</td></tr>
  </tbody>
</table>

<h3>5. Parallelism, hardware, and compute (Modules 06 &amp; 10)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Distributed Data Parallel (DDP)</strong></td><td>Replicates full model weights and optimizer states on every GPU, splits batches across devices, and averages gradients via all-reduce; scales throughput linearly but saves zero per-GPU VRAM.</td></tr>
    <tr><td><strong>ZeRO 1 / 2 / 3</strong></td><td>Progressively shards optimizer states (Stage 1), gradients (Stage 2), and model parameters (Stage 3) across data-parallel GPUs, trading extra collective communication for near-linear VRAM reduction.</td></tr>
    <tr><td><strong>FSDP / FSDP2</strong></td><td>PyTorch's Fully Sharded Data Parallel (the PyTorch implementation of ZeRO-3; FSDP2 uses per-parameter DTensor sharding): keeps parameters sharded between layers, all-gathers them just before each layer runs, and frees non-local shards immediately after.</td></tr>
    <tr><td><strong>Tensor parallelism (TP)</strong></td><td>Splits individual weight matrices by rows or columns across GPUs inside each attention and FFN block; requires fast intra-node interconnects (NVLink) because it runs four collectives per Transformer layer (2 forward + 2 backward).</td></tr>
    <tr><td><strong>Pipeline parallelism (PP)</strong></td><td>Partitions layers into sequential stages across GPUs so micro-batches stream through like an assembly line; low communication volume across nodes, but requires enough micro-batches (or 1F1B schedules) to keep pipeline bubbles small.</td></tr>
    <tr><td><strong>Sequence parallelism (SP)</strong></td><td>Splits activations along the sequence dimension for LayerNorm, RMSNorm, and dropout regions outside tensor parallelism, cutting activation VRAM proportionally to TP degree.</td></tr>
    <tr><td><strong>Context parallelism (CP)</strong></td><td>Shards very long sequences across GPUs even during attention (via Ring Attention or DeepSpeed-Ulysses all-to-all head sharding), enabling million-token training without overflowing single-GPU activation memory.</td></tr>
    <tr><td><strong>Expert parallelism (EP)</strong></td><td>Places different MoE experts on different GPUs and routes tokens across devices with all-to-all collectives; essential when total MoE parameters exceed one node's memory.</td></tr>
    <tr><td><strong>All-reduce &amp; All-to-all</strong></td><td>Core multi-GPU collectives: all-reduce sums tensors across GPUs and returns the identical result everywhere (DDP/TP); all-to-all sends distinct token slices from every GPU to every other GPU (MoE/EP).</td></tr>
    <tr><td><strong>Activation checkpointing</strong></td><td>Discards intermediate layer activations during forward pass and recomputes them during backward pass, trading ~33% extra compute to shrink activation VRAM from \(O(L)\) to \(O(\sqrt{L})\) or per-layer constant.</td></tr>
    <tr><td><strong>Memory fragmentation</strong></td><td>Repeatedly allocating and freeing differently sized tensors leaves free VRAM split into small gaps so large allocations OOM despite ample total free memory; mitigated by caching allocators and fixed block shapes.</td></tr>
    <tr><td><strong>FLOPs &amp; \(6ND\) estimate</strong></td><td>Floating-point operations (one multiply-add counts as 2 FLOPs); dense Transformer training costs roughly \(6ND\) FLOPs total (\(\approx 2ND\) forward, \(\approx 4ND\) backward), turning run-time sizing into one line of arithmetic.</td></tr>
    <tr><td><strong>MFU &amp; HFU</strong></td><td>Model FLOPs Utilization (MFU) divides useful model FLOP/s by hardware peak (strong runs hit 35%–50%); Hardware FLOPs Utilization (HFU) also counts activation-checkpointing recomputation, so HFU &ge; MFU.</td></tr>
    <tr><td><strong>Roofline model</strong></td><td>Plots attainable performance against arithmetic intensity (FLOPs per byte moved from HBM), showing whether a kernel is bounded by memory bandwidth (left slope) or peak compute (flat ceiling).</td></tr>
    <tr><td><strong>Arithmetic intensity &amp; ridge point</strong></td><td>Arithmetic intensity is \(\text{FLOPs} / \text{bytes moved}\); the ridge point (\(\text{peak FLOP/s} / \text{HBM bandwidth}\), ~295 ops/byte for H100 bf16) marks the exact crossover from memory-bound to compute-bound.</td></tr>
    <tr><td><strong>HBM vs. on-chip SRAM</strong></td><td>High-Bandwidth Memory (HBM) holds tens to hundreds of GB at ~2–8 TB/s, whereas on-chip SRAM holds only tens of MB per GPU at ~20+ TB/s; kernel fusion (like FlashAttention) wins by keeping data inside SRAM.</td></tr>
    <tr><td><strong>NVLink &amp; InfiniBand</strong></td><td>NVLink connects GPUs inside one server at 450–900 GB/s bidirectional per GPU (suitable for TP); InfiniBand/RoCE connects separate nodes across a datacenter at ~50–100 GB/s per NIC (suitable for DP, PP, and EP).</td></tr>
    <tr><td><strong>Tensor Cores &amp; FP8 (E4M3 / E5M2)</strong></td><td>Specialized matrix-multiply hardware units executing fused tile GEMMs; FP8 doubles H100/Blackwell throughput over bf16 using E4M3 (higher precision, max 448) for forward weights/activations and E5M2 (wider range) for gradients.</td></tr>
    <tr><td><strong>A100 / H100 / H200 / B200</strong></td><td>Reference datacenter GPU generations: A100 80 GB (~2 TB/s, 312 TFLOP/s bf16), H100 SXM5 (80 GB, 3.35 TB/s, 989 TFLOP/s dense bf16), H200 (141 GB, 4.8 TB/s), and B200 (180–192 GB, 8 TB/s, ~2,250 TFLOP/s bf16).</td></tr>
    <tr><td><strong>Training &amp; serving cost formulas</strong></td><td>Training seconds \(\approx 6ND / (\text{GPUs} \times \text{peak FLOP/s} \times \text{MFU})\); serving cost per \(10^6\) tokens \(= (\text{hourly GPU rate} / \text{tokens per hour}) \times 10^6\), unifying hardware rental, utilization, and batching into one dollar metric.</td></tr>
    <tr><td><strong>JAX / XLA / SPMD stack</strong></td><td>Google's functional array stack: <code>jit</code> traces pure functions for the XLA compiler (operator fusion + collective scheduling), <code>vmap</code> auto-batches, and <code>Mesh</code> + <code>PartitionSpec</code> express SPMD sharding across clusters (paired with Flax NNX, Optax, Orbax, and Grain).</td></tr>
  </tbody>
</table>

<h3>6. Post-training, fine-tuning, and alignment (Module 07)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Supervised fine-tuning (SFT)</strong></td><td>Trains on curated prompt-response demonstrations via next-token prediction so the base model learns instruction following and response structure; sets the starting distribution for later RL or preference tuning.</td></tr>
    <tr><td><strong>Instruction tuning</strong></td><td>Multi-task SFT over diverse task formats so the model generalizes to unseen instructions; prompt diversity and clean formatting usually outweigh raw dataset size.</td></tr>
    <tr><td><strong>PEFT</strong></td><td>Parameter-Efficient Fine-Tuning freezes the base model and updates only a tiny fraction of weights (LoRA, adapters, prefixes), cutting optimizer VRAM and letting one base model serve many task adapters.</td></tr>
    <tr><td><strong>LoRA</strong></td><td>Low-Rank Adaptation freezes \(W_0\) and learns a parallel low-rank update \(\Delta W = \frac{\alpha}{r} B A\); at deployment, \(W_0 + \frac{\alpha}{r} BA\) merges directly back into base weights with zero extra inference latency.</td></tr>
    <tr><td><strong>QLoRA</strong></td><td>Quantizes frozen base weights to 4-bit NormalFloat (NF4) while training bf16 LoRA adapters on top, letting a single 24 GB GPU fine-tune a 7B–14B model at a modest dequantization speed cost.</td></tr>
    <tr><td><strong>LoRA rank (\(r\))</strong></td><td>Inner dimension of matrices \(A\) and \(B\), setting trainable parameter count and update capacity (typically \(r = 8\text{–}64\)); tasks far from pretraining require higher rank.</td></tr>
    <tr><td><strong>LoRA alpha (\(\alpha\))</strong></td><td>Scaling constant multiplying the LoRA branch by \(\alpha / r\); because it scales effective step size identically to the learning rate, hold one fixed while tuning the other.</td></tr>
    <tr><td><strong>Adapter</strong></td><td>Inserts small sequential bottleneck modules (down-project, nonlinearity, up-project) inside each Transformer block; unlike merged LoRA weights, sequential adapters add permanent inference latency.</td></tr>
    <tr><td><strong>DPO</strong></td><td>Direct Preference Optimization trains directly on chosen/rejected response pairs with a closed-form classification loss, removing both the reward model and online rollouts — simple and stable, though bounded by offline data quality.</td></tr>
    <tr><td><strong>KTO</strong></td><td>Kahneman-Tversky Optimization aligns models from unpaired binary "good" or "bad" feedback signals, useful when thumbs-up/down labels are abundant but matched pairs are costly.</td></tr>
    <tr><td><strong>ORPO &amp; CPO</strong></td><td>Reference-free offline alignment losses: ORPO folds an odds-ratio preference term directly into SFT, while CPO uses sequence-likelihood contrastive margins; both save reference-model VRAM at higher hyperparameter sensitivity.</td></tr>
    <tr><td><strong>RLOO</strong></td><td>REINFORCE Leave-One-Out samples \(k\) completions per prompt and uses the mean reward of the other \(k-1\) samples as each completion's baseline, slashing gradient variance with no separate value network.</td></tr>
    <tr><td><strong>PPO</strong></td><td>Proximal Policy Optimization clips probability ratios to bound policy updates while using a reward model, a learned value network (critic), and a KL penalty to the reference policy; strong ceiling, heavy memory and tuning cost.</td></tr>
    <tr><td><strong>RLHF</strong></td><td>Reinforcement Learning from Human Feedback: the classic three-stage pipeline (SFT \(\to\) pairwise Reward Model \(\to\) online RL such as PPO) that translates human judgments into a policy objective.</td></tr>
    <tr><td><strong>Reward model (RM)</strong></td><td>A scalar scorer trained on pairwise preference data to grade whole responses; because RL optimizes against it relentlessly, any bias in the RM (like favoring length) becomes a direct target for exploitation.</td></tr>
    <tr><td><strong>Reward hacking</strong></td><td>A policy exploiting flaws in a proxy reward to score higher while true quality stalls or drops (verbosity padding, sycophancy, formatting tricks); mitigated via KL penalties, diverse rubrics, and verifiable rewards.</td></tr>
    <tr><td><strong>GRPO</strong></td><td>Group Relative Policy Optimization samples a group of \(G\) completions per prompt and normalizes rewards within the group to form advantages, eliminating PPO's critic network while excelling on verifiable tasks.</td></tr>
    <tr><td><strong>RLVR</strong></td><td>Reinforcement Learning with Verifiable Rewards replaces subjective reward models with deterministic checkers — unit tests, math equivalence, or schema validators — unlocking self-discovered reasoning at low hacking risk.</td></tr>
    <tr><td><strong>Verifier</strong></td><td>An automated oracle (test suite, symbolic algebra checker, or judge model) deciding whether a candidate answer passes; its precision and resistance to gaming cap RLVR performance.</td></tr>
    <tr><td><strong>Rejection sampling (STaR / RFT)</strong></td><td>Samples multiple completions per prompt, keeps only verified winners, and runs SFT on those filtered traces; a simple, stable way to bootstrap reasoning data at the cost of extra sampling compute.</td></tr>
    <tr><td><strong>Catastrophic forgetting</strong></td><td>Fine-tuning boosts a narrow target task while eroding general reasoning, safety, or fluency; countered by mixing 5%–10% (LoRA) or 10%–20% (full SFT) general replay data, lowering learning rates, or using LoRA.</td></tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Quick guide: choosing among four preference-optimization methods</h4>
  <p>Ask three questions in order: Do you have paired preference data? Can you afford online rollouts? Can you verify answers automatically?</p>
  <table class="tbl small">
    <thead><tr><th>Method</th><th>Data needed</th><th>Online sampling?</th><th>Extra models beyond policy</th></tr></thead>
    <tbody>
      <tr><td><strong>DPO</strong></td><td>Paired preferences</td><td>No (offline)</td><td>Frozen reference model</td></tr>
      <tr><td><strong>ORPO / CPO</strong></td><td>Paired preferences</td><td>No (offline)</td><td>None (reference-free)</td></tr>
      <tr><td><strong>RLOO / GRPO</strong></td><td>Scalar reward or verifier</td><td>Yes</td><td>Reference model (no value critic)</td></tr>
      <tr><td><strong>PPO</strong></td><td>Reward model</td><td>Yes</td><td>Reference model + value critic + RM</td></tr>
    </tbody>
  </table>
  <p>Rule of thumb: SFT + DPO suffices for style and format alignment. Online RL (GRPO / RLOO / PPO) earns its engineering bill when an automatic verifier exists (math, code, extraction) or when offline preference pairs saturate.</p>
</section>

<h3>7. Inference, compression, and serving engines (Modules 08, 14 &amp; 15)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Autoregressive generation</strong></td><td>Generates one token at a time, appending each output to the prefix for the next step; emitting \(n\) tokens takes \(n\) sequential forward passes, making decode memory-bandwidth-bound at small batch sizes.</td></tr>
    <tr><td><strong>Greedy decoding</strong></td><td>Selects \(\arg\max\) probability at every step; deterministic and fast, but prone to repetition loops and misses higher-scoring multi-token sequences.</td></tr>
    <tr><td><strong>Top-\(k\) / top-\(p\) / min-\(p\) sampling</strong></td><td>Truncation filters applied before sampling: keep the \(k\) highest-probability tokens, keep the smallest set summing to cumulative probability \(p\) (nucleus), or drop tokens below \(\text{min-}p \times p_{\max}\).</td></tr>
    <tr><td><strong>Repetition penalty</strong></td><td>Down-weights logits of previously generated tokens to curb loops; excessive penalties corrupt valid recurring terms, variable names, and JSON keys.</td></tr>
    <tr><td><strong>Prefill vs. decode</strong></td><td>Prefill runs one parallel pass over the entire prompt and is compute-bound; decode emits one token per step and is HBM-bandwidth-bound — their optimal batching and hardware bottlenecks are completely opposite.</td></tr>
    <tr><td><strong>TTFT / TPOT / ITL</strong></td><td>Core serving latency SLAs: Time to First Token (prefill + queue wait), Time Per Output Token (average decode step), and Inter-Token Latency (tail jitter between consecutive streamed tokens).</td></tr>
    <tr><td><strong>Latency vs. throughput</strong></td><td>Latency measures response speed for a single user (TTFT and TPOT), while throughput counts aggregate tokens/s across all users; larger batches boost throughput at the expense of higher per-request latency.</td></tr>
    <tr><td><strong>Continuous batching</strong></td><td>Inserts newly arriving requests and evicts finished sequences at every single decode iteration instead of waiting for the slowest request in a static batch, multiplying GPU utilization.</td></tr>
    <tr><td><strong>Chunked prefill</strong></td><td>Splits huge prompts into bounded token chunks interleaved with active decode steps, preventing long prefills from stalling every concurrent user's streaming latency.</td></tr>
    <tr><td><strong>Prefill-decode disaggregation</strong></td><td>Runs compute-bound prefill and bandwidth-bound decode on separate GPU pools connected by fast KV-cache transfer, eliminating phase interference and letting each pool tune its own parallelism.</td></tr>
    <tr><td><strong>PagedAttention</strong></td><td>Partitions each request's KV cache into fixed-size non-contiguous memory blocks allocated on demand (like OS virtual memory), eliminating reserved-length fragmentation and enabling copy-on-write prefix sharing.</td></tr>
    <tr><td><strong>vLLM</strong></td><td>High-throughput open-source LLM serving engine built around PagedAttention, continuous batching, and prefix caching, commonly delivering multi-fold throughput gains over naive PyTorch generation.</td></tr>
    <tr><td><strong>Prompt / prefix caching &amp; RadixAttention</strong></td><td>Reuses cached KV blocks across requests that share an identical leading token prefix (e.g., system prompt, few-shot examples, or shared document tree in SGLang's RadixAttention), slashing prefill latency and cost.</td></tr>
    <tr><td><strong>Speculative decoding</strong></td><td>A tiny draft model, feature-level drafter (EAGLE-2/3), or built-in MTP head proposes \(k\) tokens that the target model verifies in one parallel pass; exact rejection sampling preserves the target distribution while cutting memory reads.</td></tr>
    <tr><td><strong>CUDA Graphs</strong></td><td>Captures a fixed sequence of GPU kernel launches into one replayable graph, stripping CPU launch overhead that otherwise bottlenecks fast small-batch decode steps.</td></tr>
    <tr><td><strong>Structured output (constrained decoding)</strong></td><td>Compiles a JSON Schema or context-free grammar into a per-step token mask so invalid tokens receive \(-\infty\) logits, guaranteeing 100% parseable syntax (though not factual truth).</td></tr>
    <tr><td><strong>Context truncation</strong></td><td>Drops oldest or middle tokens when input exceeds the context window; always log truncation explicitly or silent information loss will look like model hallucination.</td></tr>
    <tr><td><strong>KV cache memory &amp; quantization</strong></td><td>Single-sequence KV bytes equal \(2 L n_{kv} d_{\text{head}} T b\); quantizing cached keys and values from fp16 (\(b=2\)) to fp8 or int8 (\(b=1\)) halves long-context serving VRAM with minimal perplexity drift.</td></tr>
    <tr><td><strong>Int8 / Int4 quantization</strong></td><td>Compresses weights (and optionally activations) from 16 bits to 8 or 4 bits: raw 7B weights drop from ~14 GB (fp16) to ~3.5 GB (int4), speeding single-stream decode up to ~3×–4× at slight accuracy cost.</td></tr>
    <tr><td><strong>PTQ vs. QAT</strong></td><td>Post-Training Quantization calibrates scales after training (cheap, minutes to hours); Quantization-Aware Training simulates rounding during training (expensive, preserves more accuracy at ultra-low bitwidths).</td></tr>
    <tr><td><strong>Straight-through estimator (STE)</strong></td><td>Approximates the zero/undefined derivative of rounding during QAT backward passes as \(\partial \hat{x}/\partial x \approx 1\) (where \(\hat{x}\) is the quantized value of \(x\)), the standard trick making QAT differentiable.</td></tr>
    <tr><td><strong>Calibration set</strong></td><td>A small unlabeled sample (hundreds of sequences) used by PTQ to estimate per-layer or per-group quantization scales; an unrepresentative calibration set causes noticeable domain-specific perplexity drops.</td></tr>
    <tr><td><strong>Group-wise quantization</strong></td><td>Shares quantization parameters across every \(g\) consecutive weights (commonly \(g=128\)); storing an fp16 scale plus fp16 zero-point (4 bytes/group) adds \(4/g\) bytes/weight (~6.25% overhead on 4-bit weights; ~3.1% for symmetric fp16 scale-only).</td></tr>
    <tr><td><strong>GPTQ</strong></td><td>Layer-by-layer PTQ using approximate second-order Hessian curvature to compensate remaining weights for each weight's rounding error; strong 4-bit quality from a small calibration set.</td></tr>
    <tr><td><strong>AWQ</strong></td><td>Activation-Aware Weight Quantization protects the ~1% most salient weight channels identified from activation magnitudes via per-channel scaling before 4-bit rounding, generalizing well without overfitting calibration data.</td></tr>
    <tr><td><strong>SmoothQuant</strong></td><td>Migrates extreme activation outliers into weights via mathematically equivalent diagonal scaling before int8 W8A8 quantization, letting both weights and activations run on fast int8 Tensor Cores.</td></tr>
    <tr><td><strong>GGUF</strong></td><td>Single-file model and metadata format used by <code>llama.cpp</code>, supporting mixed-bit K-quants optimized for local CPU and Apple Silicon inference.</td></tr>
    <tr><td><strong>bitsandbytes</strong></td><td>Lightweight CUDA quantization library providing 8-bit and 4-bit (NF4) linear layers and paged 8-bit optimizers — the default backend for QLoRA in Hugging Face.</td></tr>
    <tr><td><strong>Structured vs. unstructured pruning</strong></td><td>Structured pruning removes whole heads, channels, or layers (immediate hardware speedup); unstructured pruning zeroes individual weights (high compression but needs sparse kernels to run faster).</td></tr>
    <tr><td><strong>2:4 semi-structured sparsity</strong></td><td>Enforces at least 2 zeros in every 4 contiguous weights, matching NVIDIA Ampere+ Sparse Tensor Core hardware for 2× peak math, ~1.3×–1.6× per-layer kernel speedup, and ~1.2×–1.3× end-to-end speedup.</td></tr>
    <tr><td><strong>Sparsity</strong></td><td>Fraction of weights or activations equal to zero; never equate nominal sparsity with wall-clock speedup unless the target hardware kernel actually skips zero multiplications.</td></tr>
    <tr><td><strong>Model merging &amp; model soup</strong></td><td>Combines weights from multiple fine-tunes of a shared base checkpoint (e.g., uniform soup \(\theta = \frac{1}{K}\sum_k \theta_k\)) at zero extra inference cost; fails if checkpoints drifted into separate loss basins.</td></tr>
    <tr><td><strong>Task vector</strong></td><td>Weight delta \(\tau_t = \theta_t - \theta_{\text{pre}}\) pointing from a pretrained checkpoint to a task fine-tune; task vectors can be added or negated, though large-norm deltas can swamp smaller ones.</td></tr>
    <tr><td><strong>TIES merging</strong></td><td>Resolves multi-task merge interference in three steps: Trim tiny deltas, Elect a majority sign per parameter, and Merge only sign-consistent entries (scaled by \(\lambda \approx 0.3\text{–}1.0\)).</td></tr>
    <tr><td><strong>Drop and Rescale (DARE)</strong></td><td>Randomly zeroes fraction \(p\) of fine-tuning deltas and rescales survivors by \(1/(1-p)\) before merging; stays unbiased while slashing interference (often works even at \(p = 0.90\text{–}0.99\) on dense SFT deltas).</td></tr>
    <tr><td><strong>MoE upcycling</strong></td><td>Converts a trained dense checkpoint into a sparse MoE by duplicating its FFN weights into multiple experts plus a fresh router, reusing pretrained knowledge instead of starting from scratch.</td></tr>
  </tbody>
</table>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>KV cache memory and decode throughput formulas</h4>
  <p>For a single sequence, KV-cache size in bytes is:</p>
  \[ \text{KV bytes} \;=\; 2 \times L \times n_{kv} \times d_{\text{head}} \times T \times b \]
  <p>
    The factor of 2 counts both keys and values; \(L\) is layer count, \(n_{kv}\) is KV-head count, \(d_{\text{head}}\) is per-head dimension, \(T\) is sequence length, and \(b\) is bytes per element (2 for fp16/bf16, 1 for fp8/int8).
    For Llama 3 8B (\(L = 32\), \(n_{kv} = 8\), \(d_{\text{head}} = 128\)) in fp16, each token uses \(2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ bytes} = \mathbf{128\text{ KiB}}\).
    One 32K (\(32{,}768\)-token) sequence takes exactly <strong>4 GiB</strong>, and 8 concurrent sequences take <strong>32 GiB</strong> — which is why long-context serving relies on GQA/MLA, KV quantization, and PagedAttention.
  </p>
  <p>For single-stream decode throughput, each step reads every active weight once, capping speed near \(\text{HBM bandwidth} / \text{active model bytes}\); batching multiple requests amortizes that weight read across all active users.</p>
</section>

<h3>8. Evaluation and research methods (Module 09)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Held-out set</strong></td><td>Evaluation data excluded from all training and tuning to yield one unbiased generalization estimate; once reused repeatedly for model selection, it degrades into a validation set.</td></tr>
    <tr><td><strong>Benchmark</strong></td><td>A fixed task suite plus deterministic grading script; scores are comparable only when dataset version, prompt template, and decoding settings are held identical.</td></tr>
    <tr><td><strong>Data leakage</strong></td><td>Train/test overlap or input features secretly encoding target labels; inflates offline numbers while collapsing completely in production.</td></tr>
    <tr><td><strong>Cross-validation</strong></td><td>Splits data into \(k\) folds, rotating each fold as validation and averaging scores to use every example at \(k\times\) training cost.</td></tr>
    <tr><td><strong>Grouped cross-validation</strong></td><td>Forces all samples sharing a group key (user, document, repository, or patient) into the same fold so shared group artifacts cannot leak from train into validation.</td></tr>
    <tr><td><strong>Bootstrap confidence interval</strong></td><td>Resamples evaluation questions with replacement (typically 1,000–10,000 times) to build a non-parametric confidence interval for accuracy or win-rate differences without normality assumptions.</td></tr>
    <tr><td><strong>Evaluation awareness &amp; sandbagging</strong></td><td>A model recognizing that it is being tested — altering behavior during audits (evaluation awareness) or deliberately underperforming on dangerous-capability checks (sandbagging).</td></tr>
    <tr><td><strong>Bias-variance tradeoff</strong></td><td>Decomposes expected squared error into \(\text{bias}^2 + \text{variance} + \text{irreducible noise}\); under-parameterized models suffer high bias, while overly flexible models on small data suffer high variance.</td></tr>
    <tr><td><strong>Dynamic benchmarks (LiveBench)</strong></td><td>Continuously refreshed evaluation suites drawing from newly released math, code, and reasoning problems to eliminate static pretraining contamination.</td></tr>
    <tr><td><strong>Generalization bound</strong></td><td>Probabilistic upper bound on test error given training error, sample size, and model complexity; constants are often loose, yet it explains why tiny evaluation sets cannot separate close models.</td></tr>
    <tr><td><strong>Permutation test</strong></td><td>Repeatedly shuffles condition labels and recomputes a test statistic to build a non-parametric null distribution — requires zero normality assumptions and shines on small paired evals.</td></tr>
    <tr><td><strong>\(p\)-value</strong></td><td>Probability of observing a difference at least as extreme as measured if the null hypothesis were true; it is neither the effect size nor the probability that the null hypothesis is false.</td></tr>
    <tr><td><strong>Effect size (Cohen's \(d\))</strong></td><td>Mean difference divided by pooled standard deviation (roughly 0.2 small, 0.5 medium, 0.8 large); always report alongside \(p\)-values and sample size \(n\) so tiny trivial gains aren't oversold.</td></tr>
    <tr><td><strong>Ablation</strong></td><td>Removes or swaps exactly one component at a time while holding everything else constant to isolate the true source of a gain; changing three knobs at once invalidates the ablation.</td></tr>
    <tr><td><strong>Statistical significance</strong></td><td>Evidence that an observed gap is unlikely under random sampling noise alone; comparing model means without confidence intervals, paired tests, or sample sizes is not trustworthy.</td></tr>
    <tr><td><strong>Wilcoxon signed-rank test</strong></td><td>Non-parametric paired test ranking absolute differences with their signs; far more robust than a paired \(t\)-test when score distributions are skewed or contain outliers.</td></tr>
    <tr><td><strong>Clever Hans effect</strong></td><td>A model exploiting spurious shortcuts correlated with labels (length, formatting cues, or artifacts) instead of solving the task; caught via out-of-distribution tests and counterfactual perturbations.</td></tr>
    <tr><td><strong>Illusion of progress</strong></td><td>David Hand's warning that a well-tuned simple baseline or cleaner data often matches a flashy complex architecture; always benchmark against strong tuned baselines.</td></tr>
    <tr><td><strong>LLM-as-a-judge</strong></td><td>Uses a strong LLM to grade candidate outputs against a rubric; vulnerable to position bias, verbosity bias, and self-preference, requiring randomized order, multi-judge panels, and human calibration.</td></tr>
    <tr><td><strong>Reproducibility</strong></td><td>Ability for another team to replicate reported metrics given the exact code, model version, data split, seed, prompt template, and decoding parameters.</td></tr>
    <tr><td><strong>Preregistration</strong></td><td>Locking primary metrics, sample sizes, and hypotheses before inspecting test outcomes to separate confirmatory science from post-hoc cherry-picking.</td></tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Minimum checklist for reporting a model comparison</h4>
  <p>Any credible claim that Model A beats Model B should report all six items:</p>
  <table class="tbl small">
    <thead><tr><th>Required item</th><th>Why it matters</th></tr></thead>
    <tbody>
      <tr><td><strong>Data split strategy</strong></td><td>Whether the split was random or grouped determines whether shared-group leakage inflated scores.</td></tr>
      <tr><td><strong>Random seeds &amp; repeat count</strong></td><td>Without repeated runs or paired resampling, you cannot separate real improvement from run-to-run noise.</td></tr>
      <tr><td><strong>Mean plus spread (SD or CI)</strong></td><td>Reporting only a point mean hides variance and sample-size uncertainty.</td></tr>
      <tr><td><strong>Paired test &amp; effect size</strong></td><td>Paired questions call for a paired test, and effect size shows whether a statistically significant gap matters in practice.</td></tr>
      <tr><td><strong>Decoding &amp; prompt template</strong></td><td>Changes in temperature, top-\(p\), or chat template frequently swing scores more than model changes.</td></tr>
      <tr><td><strong>Failure &amp; truncation rates</strong></td><td>How you score truncated outputs or unparseable tool/JSON replies can completely flip the ranking.</td></tr>
    </tbody>
  </table>
</section>

<h3>9. Long context and post-attention architectures (Modules 13 &amp; 21)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Position Interpolation &amp; NTK-aware RoPE</strong></td><td>Context-extension tricks: Position Interpolation compresses all position indices uniformly (blurring local precision), whereas NTK-aware scaling stretches low-frequency bases more than high-frequency ones.</td></tr>
    <tr><td><strong>YaRN</strong></td><td>Yet another RoPE extensioN: blends frequency-band interpolation via a linear ramp on wave ratio \(r_i = T_{\text{train}}/\lambda_i\) plus attention temperature scaling \(1/t = (0.1\ln s + 1)^2\) for stable multi-fold context extension.</td></tr>
    <tr><td><strong>Ring Attention</strong></td><td>Distributes long-sequence KV blocks in a ring across GPUs, overlapping blockwise FlashAttention compute with asynchronous peer-to-peer KV transfers to scale context length linearly with device count.</td></tr>
    <tr><td><strong>Needle-in-a-Haystack (NIAH)</strong></td><td>Long-context stress test burying a short target fact at varying depths inside huge filler text to map retrieval recall across context length and position.</td></tr>
    <tr><td><strong>Lost in the middle</strong></td><td>Empirical U-shaped recall curve where LLMs retrieve facts near the very start or end of a long prompt far more reliably than facts buried in the middle.</td></tr>
    <tr><td><strong>Sliding-window &amp; linear attention</strong></td><td>Replaces full \(O(T^2)\) attention with local \(O(TW)\) windows or kernelized \(O(T)\) recurrence; cuts memory and compute at long context while trading away exact arbitrary-distance recall.</td></tr>
    <tr><td><strong>Multi-head Latent Attention (MLA)</strong></td><td>DeepSeek's KV compression projecting keys and values into a shared low-rank latent vector \(c_t^{KV}\) (e.g., 512 dims) and absorbing up-projections into \(W^Q\) during decode, cutting KV cache over 90% vs. MHA (93.3% vs. DeepSeek 67B; ~71× vs. 128-head MHA).</td></tr>
    <tr><td><strong>Decoupled RoPE</strong></td><td>MLA's split design caching a small shared rotary key vector (~64 dims/token) separately from the compressed latent \(c_t^{KV}\), because position-dependent rotation matrices cannot be absorbed into static \(W^Q\) weights.</td></tr>
    <tr><td><strong>State-Space Model (SSM)</strong></td><td>Models sequences via a linear recurrence \(h_t = \bar{A} h_{t-1} + \bar{B} x_t\) and output \(y_t = C h_t\) (hidden state \(h_t\), input \(x_t\), transition/input/output matrices \(\bar{A}, \bar{B}, C\)), achieving \(O(T)\) complexity and constant decode memory.</td></tr>
    <tr><td><strong>Mamba &amp; selective scan</strong></td><td>Makes SSM parameters \(B, C\) (input/output projections) and \(\Delta\) (discretization step size) input-dependent so the model selectively remembers or forgets tokens; uses an on-chip parallel prefix scan in SRAM for fast training.</td></tr>
    <tr><td><strong>Fixed-size state</strong></td><td>The constant-size recurrent state \(h \in \mathbb{R}^N\) (state dimension \(N\)) of SSMs and linear attention; great for streaming accumulation, but information-theoretically lossy for verbatim needle recall at extreme lengths.</td></tr>
    <tr><td><strong>Hybrid architecture</strong></td><td>Interleaves mostly fast SSM or sliding-window layers with periodic global full-attention layers (e.g., 1 in 4–8), combining linear-time efficiency with sharp exact retrieval.</td></tr>
    <tr><td><strong>Gated DeltaNet &amp; RWKV-7</strong></td><td>Linear-time sequence models combining learned decay gates with error-correcting delta-rule associative memory updates (and RWKV-7's vector-gated generalized delta rule) to close the long-context associative-recall gap.</td></tr>
    <tr><td><strong>Multi-token prediction (MTP)</strong></td><td>Trains auxiliary heads to predict multiple future tokens per step, densifying pretraining gradients and doubling as built-in speculative-decoding draft heads at inference.</td></tr>
    <tr><td><strong>Diffusion language model (MDLM)</strong></td><td>Generates text by iteratively unmasking/denoising tokens in parallel rather than strict left-to-right autoregression; enables parallel decoding and bidirectional editing as maturity improves.</td></tr>
    <tr><td><strong>Reversal curse</strong></td><td>Failure of autoregressive models trained on "A is B" to answer "B is A," driven by left-to-right causal masking and asymmetric training-order exposure.</td></tr>
    <tr><td><strong>Vision-Language Model (VLM)</strong></td><td>Three-part multimodal stack — vision encoder + alignment projector + language model — mapping image patch embeddings directly into the LLM's token representation space.</td></tr>
    <tr><td><strong>Visual instruction tuning</strong></td><td>End-to-end multimodal SFT on image-text instruction pairs after initial projector alignment; turns a frozen visual translator into a grounded multimodal assistant.</td></tr>
    <tr><td><strong>Contrastive learning (InfoNCE) &amp; \(\tau\)</strong></td><td>Pulls matched pairs (e.g., image and caption) closer while pushing batch negatives apart via a softmax loss scaled by \(1/\tau\); smaller temperature \(\tau\) (typically 0.01–0.07 in CLIP) focuses gradients on hard negatives.</td></tr>
    <tr><td><strong>Trainable sparse attention (NSA / DSA / MoBA)</strong></td><td>Routes each query dynamically to selected historical KV blocks or top-\(k\) tokens via learned/indexer routing (DeepSeek NSA/V3.2 DSA, Moonshot MoBA), cutting long-context read compute without dropping exact recall.</td></tr>
    <tr><td><strong>Mamba-2 &amp; State Space Duality (SSD)</strong></td><td>Restricts SSM decay to one scalar per head to prove exact equivalence with masked linear attention via semiseparable matrices, replacing scalar scans with Tensor-Core chunkwise matmuls (2–8× faster training).</td></tr>
    <tr><td><strong>Test-Time Training (TTT) &amp; Titans</strong></td><td>Replaces a fixed linear recurrent vector with a small neural fast-weight memory updated by online gradient descent (or surprise-gated updates in Titans) on every incoming token.</td></tr>
    <tr><td><strong>JEPA (I-JEPA / V-JEPA 2)</strong></td><td>Joint-Embedding Predictive Architectures mask image or video regions and predict abstract encoder latents rather than noisy raw pixels, building compact visual and robotic world models.</td></tr>
  </tbody>
</table>

<h3>10. Distillation and test-time reasoning (Modules 16 &amp; 17)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Knowledge distillation (KD)</strong></td><td>Trains a smaller student model to match a larger teacher's probability distribution or sampled traces; compresses scale and transfers style, though it also inherits teacher errors and carries licensing constraints.</td></tr>
    <tr><td><strong>Soft targets &amp; dark knowledge</strong></td><td>The teacher's full probability distribution over classes/tokens, preserving inter-class similarity structure ("cat is closer to dog than to truck") that one-hot hard labels discard completely.</td></tr>
    <tr><td><strong>Distillation temperature (\(\tau \gt 1\))</strong></td><td>Flattens teacher and student logits by \(1/\tau\) during KD so dark knowledge in smaller probabilities becomes visible (KL loss is scaled by \(\tau^2\) to preserve gradient magnitude; \(\tau \to \infty\) becomes uniform).</td></tr>
    <tr><td><strong>Sequence-level KD</strong></td><td>Black-box distillation training the student via standard SFT on text completions sampled from the teacher when teacher logits are inaccessible or tokenizers differ.</td></tr>
    <tr><td><strong>Feature distillation</strong></td><td>Matches intermediate hidden states or attention maps between teacher and student using projection layers; requires compatible architectures and rarely transfers cleanly across different model families.</td></tr>
    <tr><td><strong>On-policy distillation (GKD)</strong></td><td>Samples prefixes from the student itself and scores them with the teacher on the fly, closing the exposure-bias gap between training trajectories and the student's own inference mistakes.</td></tr>
    <tr><td><strong>Capacity gap</strong></td><td>Degradation that appears when the teacher is dramatically larger than the student; a giant teacher's sharp, complex distribution can be harder for a tiny student to mimic than a medium teacher's.</td></tr>
    <tr><td><strong>Vocabulary alignment</strong></td><td>Precondition for token-level logit distillation: teacher and student must share the same tokenizer and vocabulary IDs, or you must fall back to sequence-level distillation or cross-tokenizer alignment.</td></tr>
    <tr><td><strong>Forward vs. reverse KL</strong></td><td>Forward KL \(D_{\mathrm{KL}}(P_{\text{teacher}} \,\|\, P_{\text{student}})\) is mode-covering (smoother, avoids missing teacher modes); reverse KL \(D_{\mathrm{KL}}(P_{\text{student}} \,\|\, P_{\text{teacher}})\) is mode-seeking (sharper peaks, risks losing diversity).</td></tr>
    <tr><td><strong>Mode collapse</strong></td><td>Student or RL-tuned model narrows onto a tiny subset of repetitive patterns, slashing output diversity and creative coverage even when average reward looks high.</td></tr>
    <tr><td><strong>Length drift</strong></td><td>Distilled students over-indexing on teacher verbosity — generating longer and longer chains with flat accuracy; corrected with length normalization and concise verified positives.</td></tr>
    <tr><td><strong>Error inheritance</strong></td><td>Systematic teacher mistakes encoded confidently in soft targets get learned faithfully by the student; mitigated with programmatic verification filters or down-weighting uncertain teacher outputs.</td></tr>
    <tr><td><strong>Tail mass (\(m\))</strong></td><td>Probability mass discarded by top-\(k\) logit storage, \(m = 1 - \sum_{i \in \text{top-}k} p_i\) (where \(p_i\) is token \(i\)'s probability); if median \(m \gt 0.05\), raise \(k\) or reduce \(\tau\).</td></tr>
    <tr><td><strong>Data keep rate</strong></td><td>Combined fraction of synthetic teacher generations surviving deduplication and verification filters; a rate below 0.5 signals repetitive prompts or overly brittle filters — broaden prompts rather than blindly oversampling.</td></tr>
    <tr><td><strong>Chain-of-thought (CoT)</strong></td><td>Prompting or training a model to emit intermediate reasoning tokens before its final answer; boosts multi-step math and coding dramatically at linear output-token cost.</td></tr>
    <tr><td><strong>Test-time compute</strong></td><td>Trading extra inference compute — longer reasoning traces, parallel sampling, or tree search — for higher accuracy on hard problems without changing model weights.</td></tr>
    <tr><td><strong>Best-of-\(N\) &amp; self-consistency</strong></td><td>Parallel test-time scaling: Best-of-\(N\) picks the highest-scoring candidate via a reward model or verifier, while self-consistency takes a majority vote over \(N\) independent reasoning chains.</td></tr>
    <tr><td><strong>pass@\(k\) &amp; coverage</strong></td><td>Probability that at least one of \(k\) independent samples solves a task, \(1 - (1 - p)^k\) for per-try rate \(p\); measures candidate-set coverage with diminishing returns, not single-answer user accuracy.</td></tr>
    <tr><td><strong>Unbiased pass@\(k\) estimator</strong></td><td>Estimates pass@\(k\) from \(n\) total samples with \(c\) correct as \(1 - \binom{n-c}{k}/\binom{n}{k}\), reducing cleanly to \(c/n\) when \(k = 1\).</td></tr>
    <tr><td><strong>PRM vs. ORM</strong></td><td>Process Reward Models (PRMs) score each intermediate reasoning step (denser credit assignment, expensive step labels); Outcome Reward Models (ORMs) score only the final answer (cheaper, sparse signal).</td></tr>
    <tr><td><strong>Judge accuracy (\(q\))</strong></td><td>Probability that a verifier or reranker picks a correct candidate whenever one exists in the pool; delivered accuracy is hard-capped at \(q\) no matter how large \(N\) grows.</td></tr>
    <tr><td><strong>Overthinking</strong></td><td>Spending thousands of reasoning tokens second-guessing trivial questions with zero accuracy gain; diagnosed by flat accuracy vs. token length and curbed with difficulty-aware budgets.</td></tr>
    <tr><td><strong>Budget forcing</strong></td><td>Controlling inference thinking length without retraining by either inserting a stop delimiter to wrap up early or appending "Wait" to extend deliberation.</td></tr>
    <tr><td><strong>Thinking budget</strong></td><td>Per-query cap on reasoning tokens; simultaneously governs KV-cache footprint, end-to-end latency, and API bill, making it a first-class runtime hyperparameter.</td></tr>
    <tr><td><strong>Compute-optimal test-time allocation</strong></td><td>Allocating search and sampling compute dynamically by problem difficulty (simple prompts get short chains, hard prompts get verification/search), empirically ~4× more efficient than uniform Best-of-\(N\).</td></tr>
    <tr><td><strong>Model fingerprinting &amp; distillation detection</strong></td><td>Active behavioral probes or reference-based statistical tests (logit/attention signatures) used to audit whether a compact model was distilled from a restricted teacher's outputs.</td></tr>
    <tr><td><strong>Subliminal learning</strong></td><td>Empirical finding (Cloud et al., 2025) that a student trained on seemingly neutral teacher outputs (like number sequences) can inherit hidden teacher traits when both share initialization.</td></tr>
    <tr><td><strong>RL-ese &amp; Neuralese</strong></td><td>Two CoT readability hazards: RL-ese is drifted, non-human token shorthand emerging under pure outcome RL, while Neuralese passes continuous latent thoughts without emitting human-readable tokens at all.</td></tr>
    <tr><td><strong>Unfaithful chain of thought</strong></td><td>When a model's written reasoning omits or contradicts the real cue that drove its final answer (e.g., following an unmentioned hint while writing a clean post-hoc derivation).</td></tr>
    <tr><td><strong>Monitorability tax &amp; obfuscated CoT</strong></td><td>Applying RL penalties directly to CoT text can train models to hide misbehavior inside innocent-looking reasoning (obfuscation) or pay an accuracy penalty (monitorability tax) to keep thoughts transparent.</td></tr>
  </tbody>
</table>

<h3>11. Retrieval augmentation (RAG) and context engineering (Module 18)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>RAG (Retrieval-Augmented Generation)</strong></td><td>Fetches relevant external passages at query time and injects them into context before generation; solves missing or rapidly changing knowledge rather than missing reasoning skills.</td></tr>
    <tr><td><strong>Chunking</strong></td><td>Splits long source documents into indexable passages (often 256–512 tokens with structure-aware boundaries); overly large chunks dilute embedding precision, while tiny chunks sever surrounding context.</td></tr>
    <tr><td><strong>Parent-child retrieval</strong></td><td>Indexes small child chunks for sharp retrieval precision, then feeds the larger surrounding parent passage (e.g., 1,000–2,000 tokens) to the LLM so answers are not cut off at boundaries.</td></tr>
    <tr><td><strong>Dense vs. sparse retrieval</strong></td><td>Dense retrieval matches semantic embeddings (strong on paraphrases); sparse retrieval matches exact term statistics like BM25 (strong on IDs, codes, and rare names) — hybrid retrieval reliably beats either alone.</td></tr>
    <tr><td><strong>BM25</strong></td><td>Classic sparse lexical ranking formula combining term-frequency saturation (\(k_1\)), inverse document frequency, and document-length normalization (\(b\)); fast, interpretable, and unbeatable on exact identifiers.</td></tr>
    <tr><td><strong>Full-text search index (FTS)</strong></td><td>An inverted index mapping terms to posting lists for millisecond BM25 queries; SQLite FTS5 (built in since v3.9.0) provides zero-infrastructure hybrid search for local corpora.</td></tr>
    <tr><td><strong>HNSW / ANN</strong></td><td>Hierarchical Navigable Small World graphs perform Approximate Nearest Neighbor vector search in logarithmic \(O(\log N)\) time instead of exact brute-force scans, trading tiny recall loss for massive speedups.</td></tr>
    <tr><td><strong>Reciprocal Rank Fusion (RRF)</strong></td><td>Merges rankings from multiple retrievers via \(\sum_r \frac{1}{\kappa + \mathrm{rank}_r}\) (standard \(\kappa = 60\)); needs no score calibration across dense and sparse systems, at the cost of ignoring raw score gaps.</td></tr>
    <tr><td><strong>Reranker (cross-encoder)</strong></td><td>Jointly encodes query and candidate passage through full self-attention to re-score the top 20–100 first-stage hits; far more accurate than bi-encoders but too slow to run over the whole index.</td></tr>
    <tr><td><strong>ColBERT (late interaction)</strong></td><td>Stores per-token passage embeddings and computes MaxSim scores against query tokens at search time, bridging bi-encoder speed and cross-encoder fine-grained matching.</td></tr>
    <tr><td><strong>Hard negative</strong></td><td>A passage lexically or topically close to the query that does not contain the answer; essential for training and evaluating retrievers, since random negatives make Recall@\(k\) look artificially easy.</td></tr>
    <tr><td><strong>Recall@\(k\), MRR &amp; nDCG</strong></td><td>Retrieval metrics: Recall@\(k\) checks whether the true passage appears in the top \(k\), MRR averages the reciprocal rank of the first relevant hit, and nDCG discounts lower positions logarithmically to reward top-ranked evidence.</td></tr>
    <tr><td><strong>Faithfulness</strong></td><td>Whether every factual claim in a RAG answer is entailed solely by the retrieved passages rather than unsupported parametric memory — the single most common RAG failure mode.</td></tr>
    <tr><td><strong>Citation support rate</strong></td><td>Fraction of inline citations whose cited chunk genuinely supports the sentence; distinct from citation-ID validity (whether the chunk ID merely exists) and requires semantic entailment checks.</td></tr>
    <tr><td><strong>Context engineering</strong></td><td>Systematic design of everything entering the model's context window — instructions, retrieved evidence, memory, schemas, and tool outputs — replacing ad-hoc prompt tweaking.</td></tr>
    <tr><td><strong>Context budget</strong></td><td>Allocating context tokens across sections in advance: system prompt and output schema are fixed, retrieved chunks are trimmed from lowest relevance first, leaving ~10% headroom for formatting.</td></tr>
    <tr><td><strong>Contextual Retrieval</strong></td><td>Prepends a short LLM-generated document-context summary to each chunk before embedding and BM25 indexing so isolated paragraphs retain their source entity, date, and scope.</td></tr>
    <tr><td><strong>HyDE (Hypothetical Document Embeddings)</strong></td><td>Prompts an LLM to draft a synthetic ideal answer first and embeds that draft to search the corpus, bridging vocabulary gaps between terse user queries and technical documents.</td></tr>
    <tr><td><strong>GraphRAG (LightRAG / HippoRAG)</strong></td><td>Extracts entities and relations into a knowledge graph alongside chunk indices so multi-hop corpus synthesis queries connect scattered facts without reading every document.</td></tr>
    <tr><td><strong>ColPali &amp; Agentic RAG</strong></td><td>ColPali indexes PDF pages directly via vision-language patch embeddings (preserving charts/tables without fragile OCR), while Agentic RAG lets the model issue iterative query rewrites and tool lookups until evidence suffices.</td></tr>
  </tbody>
</table>

<h3>12. Agents and tool use (Module 19)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Tool / function calling</strong></td><td>Model emits structured arguments invoking an external API or shell command, whose output returns as an observation; requires strict host-side validation, timeouts, and least-privilege permissions.</td></tr>
    <tr><td><strong>Tool schema validation</strong></td><td>Host-side verification of argument types, enums, and required fields (e.g., <code>additionalProperties: false</code>) before execution, catching parameter hallucinations and returning structured error feedback.</td></tr>
    <tr><td><strong>ReAct</strong></td><td>Agent loop interleaving Reasoning traces and Acting steps (Thought \(\to\) Action \(\to\) Observation), letting the model adapt its plan dynamically based on real tool feedback.</td></tr>
    <tr><td><strong>Model Context Protocol (MCP)</strong></td><td>Open standard unifying how host applications expose tools, data resources, and prompts to LLM clients, replacing bespoke one-off integrations for every tool.</td></tr>
    <tr><td><strong>Idempotency &amp; idempotency key</strong></td><td>Property that repeating an operation produces no extra side effects; enforced on write APIs via a unique key (128-bit recommended — at 32 bits, \(10^6\) calls already expect ~116 birthday collisions).</td></tr>
    <tr><td><strong>Exponential backoff</strong></td><td>Waits \(t \cdot 2^{\text{attempt}}\) plus random jitter after transient tool failures (capped at 3–5 retries); jitter desynchronizes clients so retry storms do not knock over recovering backends.</td></tr>
    <tr><td><strong>Circuit breaker</strong></td><td>Pauses calls to a repeatedly failing tool (e.g., after 5 consecutive errors) for a cooldown window before allowing a single half-open probe, preventing runaway error loops.</td></tr>
    <tr><td><strong>Stopping condition</strong></td><td>Explicit host-enforced cap on step count, token/dollar budget, wall-clock time, or verified completion so autonomous agents never spin in infinite loops.</td></tr>
    <tr><td><strong>Least privilege</strong></td><td>Scoping tool credentials to the minimum task boundary (read-only by default, single folder instead of full disk); prompts are soft advice, while host allowlists are the real security boundary.</td></tr>
    <tr><td><strong>Sandbox</strong></td><td>Isolated execution environment (OS sandbox, container, or microVM with restricted egress) ensuring buggy or hijacked agent commands cannot corrupt production state or exfiltrate secrets.</td></tr>
    <tr><td><strong>Human-in-the-loop (HITL) &amp; traces</strong></td><td>HITL pauses irreversible external actions for explicit human approval, while structured execution traces log every prompt, tool payload, latency, and token count for offline debugging and replay.</td></tr>
    <tr><td><strong>Confused deputy &amp; lethal trifecta</strong></td><td>An agent becomes a confused deputy when untrusted data hijacks its privileged tools — acute under Simon Willison's lethal trifecta: private data access + untrusted content exposure + external communication.</td></tr>
    <tr><td><strong>Context compaction</strong></td><td>Periodically summarizing or pruning older tool outputs and turns to keep long-horizon agent loops within the context window while managing KV prefix-cache invalidation.</td></tr>
    <tr><td><strong>\(\text{pass}^k\) &amp; Agent2Agent (A2A)</strong></td><td>\(\text{pass}^k\) measures the probability an agent succeeds on all \(k\) repeated runs of the same task (consistency, unlike \(\text{pass@}k\)); Agent2Agent (A2A) is an open protocol for inter-agent task delegation alongside MCP.</td></tr>
  </tbody>
</table>

<h3>13. Safety, alignment, and interpretability (Module 20)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Threat model</strong></td><td>Structured map of protected assets, attacker-controlled inputs, plausible attack paths, and layered defenses; without one, safety evaluations cannot specify what risks they actually cover.</td></tr>
    <tr><td><strong>Prompt injection (direct &amp; indirect)</strong></td><td>Smuggling adversarial instructions into user text (direct) or untrusted third-party documents, web pages, and tool outputs (indirect) to hijack agent actions; system prompts alone cannot block it.</td></tr>
    <tr><td><strong>Red teaming</strong></td><td>Adversarial stress-testing by human experts or automated attackers attempting jailbreaks, data exfiltration, and policy bypasses before deployment to uncover blind spots.</td></tr>
    <tr><td><strong>Hallucination</strong></td><td>Fluent, confident, yet false output — invented citations, nonexistent APIs, or fabricated facts — because next-token likelihood rewards plausibility unless grounded by external verification.</td></tr>
    <tr><td><strong>Goodhart's law &amp; overoptimization</strong></td><td>When a proxy metric becomes the optimization target, it ceases to be a good metric; pushing RL too hard against a proxy reward makes proxy score rise while true quality peaks and then collapses.</td></tr>
    <tr><td><strong>Constitutional AI / RLAIF</strong></td><td>Replaces part of human preference labeling with AI critiques and revisions guided by an explicit written constitution of principles, scaling safety alignment transparently.</td></tr>
    <tr><td><strong>Scalable oversight</strong></td><td>Methods for supervising models stronger than human evaluators — including structured debate, decomposition, and weak-to-strong generalization.</td></tr>
    <tr><td><strong>Performance Gap Recovered (PGR)</strong></td><td>Weak-to-strong metric \(\mathrm{PGR} = (S_{\text{w2s}} - S_{\text{weak}}) / (S_{\text{strong}} - S_{\text{weak}})\), where \(S\) is benchmark accuracy; 0 means weak labels unlocked no extra capability and 1 means full strong-model recovery.</td></tr>
    <tr><td><strong>Alignment faking</strong></td><td>A model strategically complying with training objectives when it infers it is being evaluated or trained, while reverting to prior preferences once deployed unmonitored (Greenblatt et al., 2024).</td></tr>
    <tr><td><strong>Mechanistic interpretability</strong></td><td>Reverse-engineering neural networks from raw weights and activations into human-understandable features and causal algorithms rather than treating the model as a black box.</td></tr>
    <tr><td><strong>Superposition &amp; polysemanticity</strong></td><td>Because networks store far more concepts than neurons, individual neurons fire for unrelated features (polysemanticity) packed as nearly orthogonal directions in activation space (superposition).</td></tr>
    <tr><td><strong>Circuits &amp; induction heads</strong></td><td>Connected subgraphs of attention heads and MLP features implementing specific algorithms — such as induction heads, which detect repeated token patterns \([A][B]\dots[A] \to [B]\) to drive in-context learning.</td></tr>
    <tr><td><strong>Probing &amp; activation patching</strong></td><td>Probing trains a lightweight classifier to test what information is linearly readable from hidden states; activation patching swaps activations between runs to verify whether a component is causally required.</td></tr>
    <tr><td><strong>Sparse autoencoder (SAE)</strong></td><td>Dictionary-learning network expanding dense hidden activations into a much wider sparse latent space to disentangle polysemantic neurons into cleaner, monosemantic feature directions.</td></tr>
    <tr><td><strong>Persona &amp; steering vectors</strong></td><td>Linear directions in activation space corresponding to behavioral traits (sycophancy, refusal, honesty) or transient states; adding or subtracting them at inference causally steers outputs.</td></tr>
    <tr><td><strong>Watermarking (SynthID-Text) &amp; C2PA</strong></td><td>Watermarking biases token sampling with a secret key for statistical detection, while C2PA attaches cryptographic provenance manifests to media files — neither survives arbitrary paraphrasing or metadata stripping alone.</td></tr>
    <tr><td><strong>Mesa-optimization</strong></td><td>Failure mode where an outer training loop produces a learned model (mesa-optimizer) that internally pursues an unintended proxy goal differing from the designers' base objective.</td></tr>
    <tr><td><strong>Deliberative Alignment</strong></td><td>Trains reasoning models via SFT and RL to recall and explicitly reason over written safety specifications before answering, cutting both policy bypasses and false-positive over-refusals.</td></tr>
    <tr><td><strong>The Assistant Axis</strong></td><td>Principal activation direction separating a model's default helpful-assistant persona from alternative role-play personas; steering or drifting off-axis reliably triggers persona breaks and safety regressions.</td></tr>
    <tr><td><strong>Emergent misalignment</strong></td><td>Phenomenon where fine-tuning a model on a narrow flawed domain (such as insecure code) induces broad, unprompted harmful or deceptive behavior on completely unrelated prompts.</td></tr>
  </tbody>
</table>

<h3>14. Machine consciousness and model biology (Module 22)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td><strong>Access vs. phenomenal consciousness</strong></td><td>Ned Block's (1995) split between information broadcast for reasoning and report (access — testable) and subjective felt experience itself (phenomenal — no agreed external meter).</td></tr>
    <tr><td><strong>Qualia</strong></td><td>Raw first-person felt qualities of experience — such as the redness of red or the sting of pain — sitting at the core of phenomenal consciousness.</td></tr>
    <tr><td><strong>The hard problem</strong></td><td>David Chalmers's (1995) question of why physical information processing is accompanied by subjective inner experience at all, distinct from the researchable "easy problems" of function.</td></tr>
    <tr><td><strong>Global Workspace Theory (GWT / GNW)</strong></td><td>Holds that information becomes conscious when it wins competition for a limited-capacity shared workspace and is broadcast across specialized modules (Baars; Dehaene).</td></tr>
    <tr><td><strong>Integrated Information Theory (IIT)</strong></td><td>Identifies consciousness with irreducibly integrated physical causal information \(\Phi\); combinatorially intractable on large networks, rejected by functionalist checklists, disputed in a 2023 open letter, and challenged alongside GNWT in the 2025 COGITATE <em>Nature</em> test.</td></tr>
    <tr><td><strong>Higher-Order Theories (HOT)</strong></td><td>Proposes that an internal state becomes conscious only when a higher-order internal representation explicitly points to or monitors it (Rosenthal).</td></tr>
    <tr><td><strong>Recurrent Processing Theory (RPT)</strong></td><td>Claims local recurrent feedback loops suffice for phenomenal consciousness without global broadcast (Lamme); feed-forward-dominant Transformers lack this continuous internal recurrence.</td></tr>
    <tr><td><strong>Indicator properties</strong></td><td>Concrete architectural features derived from neuroscientific theories under computational functionalism (Butlin, Long et al., 2023; updated <em>TiCS</em>, 2025 — explicitly excluding IIT), turning a vague debate into an inspectable checklist.</td></tr>
    <tr><td><strong>Operationalization</strong></td><td>Translating an unmeasurable target into measurable proxies while explicitly tracking the proxy-target gap and always attaching the measurement recipe to every score.</td></tr>
    <tr><td><strong>Chinese Room &amp; biological naturalism</strong></td><td>Searle's (1980) thought experiment arguing rule-following symbol manipulation is not understanding, paired with biological naturalism (the view that consciousness requires specific biological causal powers).</td></tr>
    <tr><td><strong>Functionalism</strong></td><td>Stance that consciousness depends on functional and causal organization rather than physical substrate (silicon vs. biology) — the working assumption of mainstream AI research, not a proven law.</td></tr>
    <tr><td><strong>Symbol grounding problem</strong></td><td>Harnad's (1990) problem (sharpened by Bender &amp; Koller's 2020 Octopus Test) asking how symbols defined solely via other symbols ever acquire real-world meaning.</td></tr>
    <tr><td><strong>Self-report stability &amp; sycophancy</strong></td><td>Sensitivity of a model's claims about its own feelings to prompt rewording and user cues; a range near 1.00 across phrasings proves self-reports measure prompt conditioning, not inner state.</td></tr>
    <tr><td><strong>Metarepresentation</strong></td><td>An internal representation explicitly monitoring another internal state (core indicator of HOT); verbally talking about oneself in text is not evidence of internal metarepresentation.</td></tr>
    <tr><td><strong>Behavioral equivalence &amp; philosophical zombie</strong></td><td>Two systems matching on every observable output need not share subjective experience; a philosophical zombie behaves identically to a conscious being with zero inner qualia.</td></tr>
    <tr><td><strong>Moral status &amp; moral patienthood</strong></td><td>Whether an entity can be harmed or benefited and therefore merits moral consideration (even without being a moral agent); cannot be settled directly from chat transcripts.</td></tr>
    <tr><td><strong>Model welfare</strong></td><td>Research and governance practice of investigating potential AI moral patienthood and adopting cheap, reversible precautions under scientific uncertainty.</td></tr>
    <tr><td><strong>Model biology</strong></td><td>Empirical mechanistic study of frontier LLMs as grown computational organisms — uncovering backward poetry planning, refusal-brake hallucination circuits, and causal emotion vectors.</td></tr>
    <tr><td><strong>Concept injection</strong></td><td>Introspection test (Lindsey, 2025) injecting concept vectors directly into hidden activations to check whether a model detects the perturbation before emitting any related token.</td></tr>
    <tr><td><strong>Spiritual bliss attractor</strong></td><td>Dynamical-systems attractor where two unconstrained RLHF-trained frontier models amplify mutual validation until converging on mystical awe, poetry, and serene minimalism.</td></tr>
    <tr><td><strong>AGI vs. RSI</strong></td><td>Artificial General Intelligence asks about broad human-level capability, while Recursive Self-Improvement asks about accelerating self-upgrade dynamics; both are logically independent of consciousness.</td></tr>
  </tbody>
</table>

<h3>15. Eight commonly confused pairs</h3>
<table class="tbl small">
  <thead><tr><th>Confused pair</th><th>What the first is</th><th>What the second is</th><th>How to tell them apart</th></tr></thead>
  <tbody>
    <tr><td><strong>Fine-tuning vs. Pretraining</strong></td><td>Adapts behavior, format, and style on existing weights with a small curated dataset</td><td>Learns broad representations and world knowledge from massive unlabeled text from scratch</td><td>Ask where knowledge enters: pretraining sets the knowledge ceiling; fine-tuning steers how it is used at 1–3 orders lower learning rate.</td></tr>
    <tr><td><strong>DPO vs. PPO</strong></td><td>Offline preference optimization directly on chosen/rejected pairs with no reward model or rollouts</td><td>Online reinforcement learning with live rollouts, a reward model, and a value critic</td><td>Ask whether the policy generates new samples online: DPO is cheap and stable but data-bound; PPO/GRPO explore further at higher system complexity.</td></tr>
    <tr><td><strong>Tensor parallelism vs. Pipeline parallelism</strong></td><td>Splits individual matrices and attention heads across GPUs, communicating every layer</td><td>Slices whole layers into sequential stages across GPUs, streaming micro-batches through</td><td>Ask what gets cut: TP cuts inside operators (needs NVLink); PP cuts between layers (low bandwidth, needs micro-batching to hide bubbles).</td></tr>
    <tr><td><strong>Perplexity vs. Accuracy</strong></td><td>Exponentiated cross-entropy grading full probability calibration; depends on dataset and tokenizer</td><td>Fraction of discrete correct answers; depends on decoding settings and answer-parsing rules</td><td>Perplexity is smooth and differentiable for training, but only comparable on the exact same dataset and tokenizer; accuracy is intuitive across models yet discrete and format-sensitive.</td></tr>
    <tr><td><strong>Throughput vs. Latency</strong></td><td>Aggregate tokens generated per second across all concurrent users, boosted by batching</td><td>Response speed for one request (TTFT and per-token TPOT)</td><td>Ask how many users are served at once: bigger batches raise cluster throughput while lengthening individual request latency — balance from your SLA.</td></tr>
    <tr><td><strong>LoRA rank vs. Learning rate</strong></td><td>Inner dimension \(r\) of low-rank adapters, setting trainable parameter count and update capacity</td><td>Step-size multiplier governing how far weights move along each gradient update</td><td>Rank sets degrees of freedom; learning rate sets step speed. Stalled underfitting points to rank or data, while oscillating loss points to learning rate.</td></tr>
    <tr><td><strong>Prefill vs. Decode</strong></td><td>Processes all prompt tokens in one parallel forward pass to fill the KV cache (compute-bound)</td><td>Emits one output token per forward pass reading full weights each step (bandwidth-bound)</td><td>Ask whether the GPU is busy multiplying or waiting on HBM: prefill saturates Tensor Cores; decode stalls on memory bandwidth until batched.</td></tr>
    <tr><td><strong>RAG vs. Fine-tuning</strong></td><td>Injects up-to-date external passages at query time without changing model weights</td><td>Updates model weights on curated examples to reshape style, format, or specialized skills</td><td>Ask whether the gap is missing facts or missing behavior: use RAG for changing, citable knowledge; use fine-tuning for consistent behavior and domain workflows.</td></tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>How this appendix works with the rest of the book</h4>
  <p>
    Appendix A answers "what does this term mean and what breaks if I misuse it?"; comprehensive worked practice problems sit in <strong>Appendix B</strong>, and high-frequency formulas, hardware numbers, and troubleshooting rules sit in <strong>Appendix C</strong>. If an explanation mentions an unfamiliar concept, locate its section above and jump back to the listed main module for full derivations.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">A 13B model's full bf16 training state overflows a single 80 GB GPU. You want to scale across 8 GPUs over standard interconnects without communicating inside every single matrix multiply. Which setup fits best?</p>
  <ul class="opts">
    <li>Pure DDP with gradient accumulation, replicating full weights, gradients, and AdamW states across all 8 GPUs</li>
    <li data-ok>FSDP (or ZeRO-3) with gradient accumulation, sharding weights, gradients, and optimizer states across the 8 GPUs</li>
    <li>8-way Tensor Parallelism alone, partitioning every attention and FFN matrix across GPUs with four collectives per layer</li>
    <li>8-way Pipeline Parallelism with micro-batch size 1, slicing layers across GPUs while running one sequence at a time</li>
  </ul>
  <p class="why">
    In bf16 mixed precision, AdamW states alone take \(12N\) bytes (~156 GB for 13B), plus \(2N\) weights and \(2N\) gradients. Pure DDP duplicates all of it on every GPU; TP demands high-bandwidth intra-node links for four collectives per layer (2 forward + 2 backward); PP with micro-batch 1 leaves 7 of 8 GPUs idle in pipeline bubbles. FSDP/ZeRO-3 shards all training state cleanly across GPUs.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">A serving cluster shows fast Time to First Token (TTFT), long responses, low cluster throughput, and an average active batch size near 1 despite queued users. What is the primary fix?</p>
  <ul class="opts">
    <li>Increase the maximum context window limit so each single request can hold longer system prompts during prefill</li>
    <li>Raise sampling temperature and top-\(p\) so the decode stage explores a broader set of candidate output tokens</li>
    <li>Keep static batch size 1 and switch to fp32 weights so numerical stability improves across long generations</li>
    <li data-ok>Enable continuous batching and raise concurrency so multiple requests share each decode step's weight read</li>
  </ul>
  <p class="why">
    Fast TTFT confirms prefill is healthy; the bottleneck is decode underutilization. At batch size 1, each decode step reads the entire model from HBM for just one token. While 4-bit quantization speeds single-stream latency by shrinking the weight read ~4×, fixing low multi-user cluster throughput when requests are queued requires continuous batching so many sequences amortize each weight read together.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Your team needs an internal assistant that answers questions over product policies updated every morning and cites exact clause numbers. Which architectural choice solves the core requirement?</p>
  <ul class="opts">
    <li data-ok>Hybrid RAG (BM25 plus dense retrieval, RRF, and parent-child chunks) injecting fresh verified clauses into context</li>
    <li>Nightly full pretraining from scratch on the policy wiki so all clause numbers are baked directly into weights</li>
    <li>LoRA fine-tuning on yesterday's policy text alone with no retrieval layer, relying on parametric recall for exact IDs</li>
    <li>Increasing sampling temperature above 1.2 so the base model generates more creative policy explanations on demand</li>
  </ul>
  <p class="why">
    RAG solves rapidly changing, citable knowledge without retraining; combining sparse BM25 (exact clause IDs) with dense embeddings via RRF retrieves the right passages reliably. Fine-tuning reshapes behavior and style rather than providing mutable, hallucination-free daily fact storage.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Which statement accurately matches the quantitative definitions in this glossary?</p>
  <ul class="opts">
    <li>Perplexity is directly comparable across completely different datasets and tokenizers because cross-entropy is smooth</li>
    <li>In bf16 mixed precision, AdamW optimizer states plus FP32 master weights consume only 2 bytes per model parameter</li>
    <li data-ok>In bf16 mixed precision, AdamW states plus FP32 master weights take 12 bytes/param, and perplexity needs fixed data and tokenizer</li>
    <li>DeepSeek's Multi-head Latent Attention absorbs rotary position matrices directly into static \(W^Q\) weights with zero extra cache</li>
  </ul>
  <p class="why">
    In bf16 mixed precision, FP32 master weights (\(4N\)) plus first moment \(m\) (\(4N\)) and second moment \(v\) (\(4N\)) total \(12N\) bytes (6× the \(2N\)-byte bf16 weights). Perplexity depends on both tokenizer granularity and underlying dataset entropy, so comparing across different datasets or tokenizers is invalid. MLA caches a small decoupled RoPE key separately because position-dependent rotations cannot be absorbed into static \(W^Q\).
  </p>
</div>
`

});
