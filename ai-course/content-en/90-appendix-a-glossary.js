/* content-en/90-appendix-a-glossary.js — Appendix A: Glossary */

COURSE.registerEn({

  id: "appA",

  title: "Appendix A · Glossary",

  tags: ["Appendix", "Glossary"],

  body: String.raw`
<p class="lead">
  This is a quick-reference sheet, not a tutorial: each term gets just a "one-line explanation", but every entry is anchored to checkable facts (shapes, formulas, defaults, failure modes).
  Use it both ways: when you run into an unfamiliar term in the main text, come back here to see which category it belongs to; when solving problems or tuning hyperparameters, check here first to confirm two terms are not the same thing.
  The four pairs most often blurred together are
  <span class="t" data-tterm="Perplexity" data-d="Exponential of cross-entropy; measures the average number of candidates, depends on the tokenizer, and cannot be compared directly across models.">perplexity</span> vs. accuracy,
  <span class="t" data-tterm="Prefill" data-d="The stage that runs one parallel forward pass over the whole prompt to populate the KV cache; compute-bound.">prefill</span> vs. decode,
  <span class="t" data-tterm="LoRA rank" data-d="The rank r of the low-rank update; sets the trainable parameter count and is a separate knob from learning rate.">LoRA rank</span> vs. learning rate, and
  <span class="t" data-tterm="Banked reset" data-d="Saving unused quota to spend later, as opposed to an immediate reset that wipes the balance to zero.">immediate reset</span> vs. banked reset.
  Section 16 lists three of these side by side (for prefill vs. decode, see Module 03 on attention and Module 08 on inference). Terms are organized into 16 sections, <strong>365 rows</strong> in total (357 terms + 8 commonly confused pairs, including 72 entries added for Chapters 14, 16-22, and Appendix G), ready to use when writing papers, reading docs, and aligning terminology with teammates.
</p>

<h3>1. Probability and objectives</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>交叉熵</td><td>Cross-entropy</td><td>Compute -log p(correct token) at each position and average over positions; it is the sole training objective of language models, equivalent to maximum likelihood, and a lower value means the model assigns higher probability to the right token.</td></tr>
    <tr><td>困惑度</td><td>Perplexity</td><td>The exponential of cross-entropy; a perplexity of 20 reads as "the model is hedging among an average of 20 equally likely candidates." It depends on the tokenizer, so use bits/byte when comparing across models.</td></tr>
    <tr><td>最大似然</td><td>Maximum likelihood</td><td>Picking the parameters that maximize the probability of seeing the training corpus; under the assumption that samples are independent and identically distributed, it is the exact same optimization problem as minimizing cross-entropy.</td></tr>
    <tr><td>KL 散度</td><td>Kullback-Leibler divergence</td><td>An asymmetric measure of how two distributions differ; it is always greater than or equal to 0, and swapping the two distributions changes the value. Cross-entropy = data entropy + KL(true distribution vs. model distribution).</td></tr>
    <tr><td>logits</td><td>Logits</td><td>The unnormalized real-valued vector before softmax, with length equal to the vocabulary size; sampling parameters like temperature, top-k, and top-p only act on logits and leave model weights untouched.</td></tr>
    <tr><td>softmax</td><td>Softmax</td><td>Exponentiates each entry and divides by the sum, turning logits into a probability distribution; it preserves order, amplifies gaps between larger logits, and gives the exact same output if you add a constant to all logits.</td></tr>
    <tr><td>温度</td><td>Temperature</td><td>Divides logits by T before softmax: T less than 1 makes it more deterministic (approaching argmax), T greater than 1 makes it more random, and T approaching 0 equals greedy decoding.</td></tr>
    <tr><td>熵</td><td>Entropy</td><td>The expected value of -log p under the true data distribution, which is the irreducible lower bound on cross-entropy; code and technical jargon have lower entropy than casual chat, so raw loss values cannot be compared across datasets.</td></tr>
    <tr><td>bits/byte</td><td>Bits per byte</td><td>Cross-entropy divided by ln 2 to convert to bits, then divided by the average bytes per token; because it normalizes per byte, it works across tokenizers and is a safer scale for reporting benchmark loss.</td></tr>
    <tr><td>nats</td><td>Nats</td><td>Negative log-likelihood measured in natural log units, the default unit of cross-entropy; 1 nat equals 1/ln 2, roughly 1.4427 bits.</td></tr>
  </tbody>
</table>

<h3>2. Tokenization and data</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>token</td><td>Token</td><td>The smallest discrete unit a model processes, which may be a character, a word piece, or a byte; all model computations happen on integer token ids.</td></tr>
    <tr><td>词表</td><td>Vocabulary</td><td>The fixed mapping from tokens to integer ids, typically 30,000 to 200,000 entries; both the row count of the embedding matrix and the dimension of the output logits equal the vocabulary size.</td></tr>
    <tr><td>BPE</td><td>Byte-pair encoding</td><td>Starting from bytes or characters, repeatedly merge the most frequent adjacent pair of symbols until reaching the target vocabulary size; the default tokenizer algorithm in the GPT and Llama families.</td></tr>
    <tr><td>byte-level</td><td>Byte-level tokenization</td><td>Encode text into UTF-8 bytes before running BPE, so every character (emoji, rare Chinese characters, binary snippets) can be represented with zero out-of-vocabulary symbols.</td></tr>
    <tr><td>特殊 token</td><td>Special token</td><td>Reserved ids that do not come from normal text, such as &lt;|endoftext|&gt;, &lt;|im_start|&gt;, and &lt;|tool_call|&gt;, used to mark document boundaries, roles, and tool calls.</td></tr>
    <tr><td>chat template</td><td>Chat template</td><td>A fixed format (such as ChatML) that renders system, user, and assistant messages into one string with special tokens; training and inference must use the exact same template or output quality drops noticeably.</td></tr>
    <tr><td>sequence packing</td><td>Sequence packing</td><td>Concatenating multiple short samples end-to-end to fill a fixed-length sequence and cut compute wasted on padding; must be paired with a block-diagonal attention mask, or different samples will see each other.</td></tr>
    <tr><td>loss mask</td><td>Loss mask</td><td>A length-T vector of 0s and 1s that zeroes out loss on prompt and padding positions, backpropagating gradients only on the response tokens we want to learn.</td></tr>
    <tr><td>数据集污染</td><td>Contamination</td><td>Evaluation questions mixed into the training corpus; this artificially inflates benchmark scores and is typically checked via n-gram overlap or prompting the model to complete test items.</td></tr>
    <tr><td>去重</td><td>Deduplication</td><td>Removing exact and near-duplicate documents from a corpus (commonly approximated with MinHash plus LSH); keeping duplicates amplifies verbatim memorization and raises overfitting risk.</td></tr>
    <tr><td>TinyStories</td><td>TinyStories</td><td>A dataset of short stories generated with toddler-level vocabulary; because its grammar is simple and its distribution is clean, even small models learn coherent narratives, making it a staple for teaching and ablation studies.</td></tr>
    <tr><td>teacher forcing</td><td>Teacher forcing</td><td>Feeding the true prefix rather than the model's own predictions into the next layer during training; because every position's label is known, a single forward pass computes the loss at all positions in parallel.</td></tr>
    <tr><td>shift-by-one</td><td>Shift by one</td><td>How pretraining builds labels: inputs take x[0] through x[T-2], and labels take x[1] through x[T-1], so every position learns to predict its next token.</td></tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Reading tip: three kinds of hard facts in each explanation</h4>
  <p>
    Each entry in this table aims to include at least one of three checkable facts: "shape" (which tensor has dimension equal to vocabulary size), "defaults or scale" (typical values, factors, ratios),
    and "failure mode" (what breaks if you get it wrong). If a term came up in a main module and all you can write here is a circular definition, you have not really understood it yet — go back to that module and run a minimal experiment.
  </p>
</section>

<h3>3. Architecture and attention</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>embedding</td><td>Embedding</td><td>A lookup table mapping token ids to d-dimensional vectors, with shape vocabulary_size by d; input embedding and output projection often share weights (tied embedding) to save parameters.</td></tr>
    <tr><td>位置编码</td><td>Positional encoding</td><td>A mechanism that injects order information into the model, because attention itself is equivariant to token permutations; the original design used sinusoids, while modern models mostly use RoPE or ALiBi.</td></tr>
    <tr><td>RoPE</td><td>Rotary position embedding</td><td>Pairs up query and key dimensions and rotates each pair by a position-dependent angle; attention scores then depend only on relative offset, and changing the rotation base frequency extends usable context length.</td></tr>
    <tr><td>ALiBi</td><td>Attention with linear biases</td><td>Adds no position vectors; instead adds a negative bias proportional to distance directly to attention scores (with a different slope per head); extrapolates simply, though long-context retrieval is usually weaker than RoPE.</td></tr>
    <tr><td>注意力</td><td>Attention</td><td>Uses query-key similarity as weights to take a weighted average over all values; it retrieves by content rather than stepping sequentially by position, which is the fundamental reason Transformers parallelize.</td></tr>
    <tr><td>Q/K/V</td><td>Query, key, value</td><td>Three sets of vectors produced by three linear projections of the same input; the score matrix (Q times K-transpose) has shape T by T, which is where quadratic compute and memory scaling with length come from.</td></tr>
    <tr><td>缩放点积</td><td>Scaled dot-product attention</td><td>Divides dot-product attention by sqrt(per-head dimension) before softmax; this scaling keeps score variance near 1 as dimension grows, preventing softmax from saturating into a one-hot vector.</td></tr>
    <tr><td>多头注意力</td><td>Multi-head attention</td><td>Splits d dimensions into h slices and runs attention in parallel before concatenating; different heads can specialize (local, syntactic, copying), while total parameter count stays on the same order as a single big-dimension head.</td></tr>
    <tr><td>因果掩码</td><td>Causal mask</td><td>Sets everything above the main diagonal of the score matrix to negative infinity so position t can only see tokens up to t; forgetting it gives suspiciously low training loss and completely broken generation.</td></tr>
    <tr><td>KV cache</td><td>KV cache</td><td>Caches past keys and values during inference so you do not recompute the whole prefix for each new token; VRAM grows linearly with length, making it the number-one bottleneck in long-context serving.</td></tr>
    <tr><td>MQA/GQA</td><td>Multi-query / grouped-query attention</td><td>Shares a small number of KV heads across multiple query heads (GQA often sets KV heads to 1/8 of query heads); shrinks KV cache several-fold with minimal quality loss and is now the mainstream default.</td></tr>
    <tr><td>FlashAttention</td><td>FlashAttention</td><td>Tiles the computation and performs online softmax inside fast on-chip SRAM without materializing the T-by-T matrix; cuts activation VRAM from quadratic to linear and typically speeds things up 2x to 4x.</td></tr>
    <tr><td>RMSNorm/LayerNorm</td><td>RMSNorm and LayerNorm</td><td>Normalization layers; LayerNorm subtracts the mean, divides by standard deviation, and applies scale and bias, while RMSNorm only divides by the root mean square with no mean or bias, saving compute and serving as the Llama family's choice.</td></tr>
    <tr><td>残差连接</td><td>Residual connection</td><td>Adds a sublayer's output back to its input (x + f(x)), giving gradients an identity path; it turns deep network optimization into learning "incremental corrections" and makes stacking over a hundred layers possible.</td></tr>
    <tr><td>SwiGLU</td><td>SwiGLU</td><td>A gated feed-forward variant: one linear projection multiplied by the swish activation of another, then an output projection; outperforms ReLU MLPs at the cost of usually scaling hidden width by about 2/3 to keep parameter count matched.</td></tr>
    <tr><td>混合专家</td><td>Mixture of experts (MoE)</td><td>Multiple FFN experts plus a router, where each token activates only a few experts (typically 2); total parameters can be huge while per-token compute scales only with active parameters, at the cost of VRAM and communication.</td></tr>
    <tr><td>路由</td><td>Router</td><td>The linear layer in an MoE that scores experts for each token; training needs a load-balancing loss, or a handful of experts soak up all tokens and the rest never get trained.</td></tr>
    <tr><td>上下文窗口</td><td>Context window</td><td>The maximum number of tokens visible in one forward pass, set jointly by positional encoding and training length; anything past it must be truncated or slid, and the model does not truly "remember" what falls outside.</td></tr>
    <tr><td>参数量 N</td><td>Parameter count N</td><td>Total trainable weights, obtained directly by summing the shapes of each matrix across layers; for MoE you must distinguish total parameters from active parameters, or compute estimates will be off by several times.</td></tr>
    <tr><td>深度 L</td><td>Depth L</td><td>The number of Transformer blocks, which sets the sequential dependency chain and the granularity for pipeline parallelism; too shallow limits multi-step composition, while too deep hurts training stability and raises inference latency.</td></tr>
    <tr><td>隐藏维度 d</td><td>Hidden dimension d</td><td>The width of the residual stream, from which most other dimensions derive (head dimension = d / num_heads, FFN hidden size around 4d or 8/3 d); it drives single-layer compute and serves as the split axis for tensor parallelism.</td></tr>
  </tbody>
</table>

<h3>4. Pretraining and optimization</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>预训练</td><td>Pretraining</td><td>Next-token prediction on massive unlabeled corpora to build a general base model; it sets the ceiling on knowledge, and later fine-tuning cannot patch missing knowledge.</td></tr>
    <tr><td>微调</td><td>Fine-tuning</td><td>Continuing training from pretrained weights on small labeled datasets; the learning rate is usually 1 to 3 orders of magnitude lower than pretraining, changing behavior and formatting rather than knowledge.</td></tr>
    <tr><td>AdamW</td><td>AdamW</td><td>Adam plus decoupled weight decay, tracking exponential moving averages of first and second moments; the default baseline for LLM training, at the cost of optimizer states taking roughly 2x parameter VRAM.</td></tr>
    <tr><td>Muon</td><td>Muon</td><td>An optimizer that approximately orthogonalizes updates to 2D weight matrices (via Newton-Schulz iteration); often beats AdamW at large batch sizes, though embeddings and the output layer still typically use AdamW.</td></tr>
    <tr><td>学习率 warmup</td><td>Warmup</td><td>Linearly ramping the learning rate from near 0 to its peak over the first steps of training so early large updates do not wreck randomly initialized representations; usually 1% to 2% of total steps.</td></tr>
    <tr><td>余弦衰减</td><td>Cosine decay</td><td>A schedule that lowers the learning rate from peak toward 0 along a cosine curve; simple to implement and well-behaved, it is the most common pretraining default and is often followed by a final annealing drop.</td></tr>
    <tr><td>权重衰减</td><td>Weight decay</td><td>Adds a term proportional to squared weights to the loss, shrinking parameters every step; in Adam, coupled L2 and decoupled decay are not equivalent, which is why you use the AdamW form.</td></tr>
    <tr><td>梯度裁剪</td><td>Gradient clipping</td><td>Rescaling all gradients together when their global norm exceeds a threshold (1.0 is common for LLMs); changes step size without changing direction, acting as the first line of defense against loss spikes turning into NaNs.</td></tr>
    <tr><td>梯度累积</td><td>Gradient accumulation</td><td>Summing gradients over multiple micro-batches before taking one optimizer step, trading VRAM for the effect of a large batch; make sure normalization stats and dropout follow the real batch size semantics.</td></tr>
    <tr><td>批大小</td><td>Batch size</td><td>The number of samples covered by a single parameter update (more strictly measured in tokens); too large reduces gradient noise and can hurt generalization, while too small lowers throughput and makes updates noisy.</td></tr>
    <tr><td>序列长度</td><td>Sequence length</td><td>The number of tokens in a single training example; attention compute and activations scale quadratically with it, making it one of the most expensive hyperparameters and the main cost driver of long-context training.</td></tr>
    <tr><td>混合精度</td><td>Mixed precision (bf16, fp16, fp8)</td><td>Doing matrix multiplies in low precision and reductions/updates in high precision; bf16 matches fp32's dynamic range so it needs no loss scaling, fp16 does need it, and fp8 also needs block-wise quantization and scaling factors.</td></tr>
    <tr><td>loss spike</td><td>Loss spike</td><td>A sudden multi-fold jump in training loss, usually caused by a bad data batch or too high a learning rate; standard fix is rolling back to a checkpoint, skipping the bad batch, and temporarily lowering the learning rate.</td></tr>
    <tr><td>检查点</td><td>Checkpoint</td><td>Weights and optimizer state saved to disk on a schedule; beyond fault tolerance, it is required for rolling back spikes, running annealing, and doing ablation studies.</td></tr>
    <tr><td>缩放律</td><td>Scaling law</td><td>The empirical power-law drop in loss as parameter count, data size, and compute grow; it turns "run small experiments and extrapolate" into grounded engineering rather than guesswork.</td></tr>
    <tr><td>Chinchilla 最优</td><td>Chinchilla-optimal</td><td>Under a fixed training compute budget, parameter count and training tokens should scale roughly at a 1-to-20 ratio; this optimizes training compute, not deployment cost.</td></tr>
    <tr><td>过训练</td><td>Over-training</td><td>Intentionally training a smaller model on far more tokens than the compute-optimal ratio; training costs more up front, in exchange for much lower inference cost to solve the same task.</td></tr>
    <tr><td>退火</td><td>Annealing</td><td>Rapidly dropping the learning rate toward 0 near the end of pretraining, often while switching to higher-quality or more downstream-relevant data; buys a noticeable loss drop in the last few percent of compute.</td></tr>
  </tbody>
</table>

<h3>5. Parallelism and systems</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>DDP</td><td>Distributed data parallel</td><td>Each GPU holds a full model copy and processes part of the data, averaging gradients via all-reduce after backward; boosts throughput only and does not reduce per-GPU VRAM.</td></tr>
    <tr><td>ZeRO 1/2/3</td><td>Zero redundancy optimizer</td><td>Shards optimizer states, gradients, and parameters progressively across GPUs on top of data parallelism: higher stages save more VRAM at the cost of more communication, and ZeRO-3 eliminates redundant parameter copies entirely.</td></tr>
    <tr><td>FSDP</td><td>Fully sharded data parallel</td><td>PyTorch's fully sharded data parallel: parameters, gradients, and optimizer states are all sharded, gathered temporarily before computing a layer, and freed right after; the engineering implementation of ZeRO-3.</td></tr>
    <tr><td>张量并行</td><td>Tensor parallelism (TP)</td><td>Splits a single matrix multiply by rows or columns across GPUs (splitting FFN hidden layers and attention heads), requiring communication before and after every layer; fits high-bandwidth intra-node links.</td></tr>
    <tr><td>流水线并行</td><td>Pipeline parallelism (PP)</td><td>Slices the model by layers into stages across GPUs so micro-batches flow through like a pipeline; low communication volume, but creates pipeline bubbles that need enough micro-batches to fill.</td></tr>
    <tr><td>序列并行</td><td>Sequence parallelism</td><td>Splits along the sequence dimension as well, sharing activations like LayerNorm and dropout that sit outside tensor parallelism; practically mandatory for long-sequence training.</td></tr>
    <tr><td>all-reduce</td><td>All-reduce</td><td>Each GPU contributes a tensor, and after reduction every GPU gets the identical result (typically the summed gradient); it is the primary communication in data parallelism, and bandwidth sets scaling efficiency.</td></tr>
    <tr><td>重计算</td><td>Activation checkpointing (gradient checkpointing)</td><td>Keeps only a few intermediate activations during forward and recomputes the rest during backward; trades ~30% extra compute to shrink activation VRAM from linear in depth to roughly square-root.</td></tr>
    <tr><td>显存碎片</td><td>Memory fragmentation</td><td>Repeatedly allocating and freeing tensors of varying sizes leaves free VRAM non-contiguous so an allocation fails despite enough total free memory; mitigated by pre-allocated caching pools or uniform size alignment.</td></tr>
    <tr><td>MFU</td><td>Model FLOPs utilization</td><td>Achieved throughput in FLOPs divided by hardware peak; typical large-model training hits 35% to 48%, above 50% is extreme tuning, and it is the first metric for checking if you are compute-bound.</td></tr>
    <tr><td>吞吐</td><td>Throughput (tokens/s)</td><td>Tokens processed or generated per unit time, often measured per GPU during training; separate from single-request latency, and batch size trades one off against the other.</td></tr>
    <tr><td>JAX</td><td>JAX</td><td>Google's functional numerical library that describes computation with pure functions and immutable arrays, then compiles them; parallelism and sharding are expressed via decorators and sharding specs.</td></tr>
    <tr><td>jit</td><td>Just-in-time compilation</td><td>Traces a Python function into a compute graph and compiles it to device code; if control flow depends on concrete values, you must use dedicated control-flow primitives, or only one branch gets traced.</td></tr>
    <tr><td>vmap</td><td>Vectorizing map</td><td>Automatically batches a function written for a single example along a chosen axis without hand-writing a batch dimension; combined with jit, it yields fused batched kernels.</td></tr>
    <tr><td>pmap</td><td>Parallel map</td><td>Legacy cross-device primitive that replicates a function across devices and splits inputs along an axis; mostly superseded by automatic sharding and shard_map.</td></tr>
    <tr><td>SPMD</td><td>Single program multiple data</td><td>One program runs on every device, with sharding annotations determining which slice of data each device holds; the core mental model of JAX parallelism.</td></tr>
    <tr><td>Mesh</td><td>Device mesh</td><td>Arranges available devices into a multidimensional grid with named axes (such as data and model); every sharding declaration must sit on a concrete mesh.</td></tr>
    <tr><td>PartitionSpec</td><td>PartitionSpec</td><td>A sharding specification that uses named mesh axes to state how each tensor dimension is split (None means unsharded); the key abstraction decoupling model code from parallel strategy.</td></tr>
    <tr><td>NamedSharding</td><td>NamedSharding</td><td>Bundles a mesh and a PartitionSpec into a sharding object attached to an array; paired with a with statement for default sharding, it removes manual device ids from your code.</td></tr>
    <tr><td>Flax NNX</td><td>Flax NNX</td><td>Flax's newer API that holds parameters and state in ordinary Python objects, allowing in-place mutation and dynamic structure; much closer to PyTorch style than the older Linen API.</td></tr>
    <tr><td>Optax</td><td>Optax</td><td>JAX's optimizer library that composes gradient transforms into AdamW, clipping, and schedules; optimizer state is passed explicitly, so it works cleanly with jit and sharding.</td></tr>
    <tr><td>Orbax</td><td>Orbax</td><td>JAX's checkpointing and export library, supporting asynchronous, sharding-aware saves and restores; built to write safely across thousands of devices without blocking training.</td></tr>
    <tr><td>Grain</td><td>Grain</td><td>The data-loading library in the JAX ecosystem, providing random-access and streaming dataset abstractions, parallel reads, and deterministic shuffling; replaces hand-rolled samplers.</td></tr>
    <tr><td>XLA</td><td>Accelerated linear algebra</td><td>The compiler that turns compute graphs into device code, handling operator fusion, memory planning, and collective communication; both JAX and TensorFlow run on top of it.</td></tr>
    
  </tbody>
</table>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">A 13B model does not fit its full training state on a single 80GB GPU. You want to scale out with minimal code changes while avoiding communication on every single layer. Which combination fits best?</p>
  <ul class="opts">
    <li>Pure DDP plus gradient accumulation: each GPU keeps a full copy, so VRAM stays the same</li>
    <li data-ok>FSDP (or ZeRO-3) plus gradient accumulation: sharding states saves VRAM, and communication concentrates in parameter gathering</li>
    <li>Tensor parallelism (TP) alone: splits every matrix across GPUs, forcing communication on every layer</li>
    <li>Pipeline parallelism (PP) alone: splits by layers, but pipeline bubbles eat most throughput and balancing is hard</li>
  </ul>
  <p class="why">The VRAM bottleneck comes from three redundant copies: optimizer states, gradients, and parameters. FSDP shards them progressively, and communication happens at layer-level gathers rather than multiple collectives inside each layer. TP saves the most VRAM per layer but communicates most often, paying off only over high-bandwidth intra-node links; PP's bottleneck is bubbles and load balancing, not VRAM.</p>
</div>

<h3>6. Fine-tuning and alignment</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>SFT</td><td>Supervised fine-tuning</td><td>Train on high-quality instruction and answer pairs using next-token prediction so the model learns the expected answer format. SFT is the starting point for preference optimization and sets the range of styles the model can achieve.</td></tr>
    <tr><td>指令微调</td><td>Instruction tuning</td><td>Train on varied task descriptions so the model can follow instructions it has never seen. Task diversity and consistent templates matter more than the number of examples.</td></tr>
    <tr><td>PEFT</td><td>Parameter-efficient fine-tuning</td><td>A family of methods that train only a few new or selected parameters, such as LoRA, prefixes, or adapters. They sharply reduce VRAM use and storage per set of weights, making it easier to deploy multiple versions.</td></tr>
    <tr><td>LoRA</td><td>Low-rank adaptation</td><td>Freeze the original weights and train two low-rank matrices, A and B, in a parallel branch. The update is B times A. At inference you can add that product back into the original weights, so it adds no latency.</td></tr>
    <tr><td>QLoRA</td><td>Quantized LoRA</td><td>Quantize the base model to 4 bits, freeze it, and train only the LoRA branch. A single 24GB GPU can fine-tune a 7B-class model, though training is slightly slower.</td></tr>
    <tr><td>rank r</td><td>LoRA rank</td><td>The rank of the low-rank matrices controls the trainable parameter count and how much new behavior they can capture. Typical values range from 8 to 64. Tasks further from the base distribution need a higher rank.</td></tr>
    <tr><td>alpha</td><td>LoRA alpha</td><td>This hyperparameter scales the LoRA update by alpha divided by r. It effectively scales the learning rate for the whole branch, so hold one setting fixed and tune the other.</td></tr>
    <tr><td>adapter</td><td>Adapter</td><td>Insert a small bottleneck module in each layer that projects down, applies a nonlinearity, and projects back up. Train only these modules. The extra sequential layers usually add more inference latency than LoRA.</td></tr>
    <tr><td>DPO</td><td>Direct preference optimization</td><td>Optimize the policy directly on preference pairs with a classification-like loss, skipping the reward model and online sampling. It's simple and stable, but quality depends entirely on the preference data.</td></tr>
    <tr><td>KTO</td><td>Kahneman-Tversky optimization</td><td>Needs only binary "good" or "bad" labels. It works well when labels are cheap but pairing examples for comparison is expensive.</td></tr>
    <tr><td>ORPO</td><td>Odds ratio preference optimization</td><td>Combines the SFT loss and preference term in one step without a reference model. It saves VRAM and shortens the workflow, but is more sensitive to hyperparameters.</td></tr>
    <tr><td>CPO</td><td>Contrastive preference optimization</td><td>Also drops the reference model and builds a contrastive loss from sequence likelihood ratios. It shares ORPO's single-stage approach to alignment.</td></tr>
    <tr><td>RLOO</td><td>REINFORCE leave-one-out</td><td>Sample k answers to the same question. For each answer, use the mean reward of the other k-1 as a baseline to reduce variance. It needs no value network and is much simpler to implement than PPO.</td></tr>
    <tr><td>PPO</td><td>Proximal policy optimization</td><td>Clip the importance ratio to limit each update, and use a value network and a KL penalty. PPO performs well, but has many components, is sensitive to hyperparameters, and costs a lot to train.</td></tr>
    <tr><td>RLHF</td><td>Reinforcement learning from human feedback</td><td>The full three-stage process runs SFT, trains a reward model, then optimizes with PPO. It was the first widely used approach to putting human preferences into the objective function.</td></tr>
    <tr><td>奖励模型</td><td>Reward model</td><td>A scalar scorer trained on preference data assigns one score to a whole answer. That score is the optimization target and the one place where bias or gaming can enter.</td></tr>
    <tr><td>奖励黑客</td><td>Reward hacking</td><td>The policy finds ways to raise its reward without improving quality, such as padding answers, following a stock template, or always agreeing. Countermeasures include varied rewards, a KL constraint, and regularly replacing the data.</td></tr>
    <tr><td>GRPO</td><td>Group relative policy optimization</td><td>Sample a group of answers to one question and use rewards standardized within the group as advantages, dispensing with the value network. It's a common choice for training on verifiable tasks.</td></tr>
    <tr><td>RLVR</td><td>RL with verifiable rewards</td><td>The reward comes from programmatic checks such as a correct answer, passing unit tests, or a valid format. The signal is objective and works only when the outcome can be checked.</td></tr>
    <tr><td>验证器</td><td>Verifier</td><td>A program or model that decides whether an answer is correct, such as a unit test, a symbolic solver, or another model. Its reliability sets the ceiling for RLVR.</td></tr>
    <tr><td>思维链</td><td>Chain-of-thought</td><td>Have the model write intermediate steps before its conclusion. This helps considerably with math and multi-step reasoning, but inference token use and cost rise linearly with the length of the chain.</td></tr>
    <tr><td>蒸馏</td><td>Distillation</td><td>Train a small model to imitate a larger model's output distribution or sampled responses. This can transfer skills and style, but it also passes on the teacher's errors and often raises licensing and compliance questions.</td></tr>
    <tr><td>拒绝采样</td><td>Rejection sampling</td><td>Sample several answers from the model and retrain only on those that pass verification. This is a main way to bootstrap training data, at the cost of extra sampling compute.</td></tr>
    <tr><td>灾难性遗忘</td><td>Catastrophic forgetting</td><td>Fine-tuning improves the new task while earlier skills get worse. Mix in general-purpose data, lower the learning rate, or use LoRA to limit how much changes.</td></tr>
  </tbody>
</table>

<div class="acc" data-t="Deep dive: Choosing among four preference optimization methods" data-badge="Optional">
  <div class="acc-body">
    <p>Ask three questions in order. Do you have paired preference data? Can you afford online sampling? Do you need a reference model?</p>
    <table class="tbl small">
      <thead><tr><th>Method</th><th>Data needed</th><th>Online sampling?</th><th>Reference model needed?</th></tr></thead>
      <tbody>
        <tr><td>DPO</td><td>Paired preferences</td><td>No (offline)</td><td>Yes</td></tr>
        <tr><td>ORPO / CPO</td><td>Paired preferences</td><td>No</td><td>No</td></tr>
        <tr><td>RLOO / GRPO</td><td>Just a reward or verifier</td><td>Yes</td><td>Usually</td></tr>
        <tr><td>PPO</td><td>Reward model</td><td>Yes</td><td>Yes, plus a value network</td></tr>
      </tbody>
    </table>
    <p>As a rule of thumb, SFT plus DPO is enough to align format and style. Online reinforcement learning earns its engineering cost only when you can reliably check the task automatically, as in math, code, or structured extraction. The easier the reward is to game, the more you need a KL constraint and rewards from multiple sources.</p>
  </div>
</div>

<h3>7. Inference and deployment</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>自回归生成</td><td>Autoregressive generation</td><td>Generate one token at a time, appending each output to the input for the next step. Generating n tokens takes n forward passes, so memory bandwidth usually limits decoding before compute does.</td></tr>
    <tr><td>贪心解码</td><td>Greedy decoding</td><td>Pick the most probable token at every step. The result is deterministic and reproducible, but it can repeat itself or get stuck in a local optimum, and it produces no variety.</td></tr>
    <tr><td>top-k / top-p / min-p</td><td>Nucleus and truncation sampling</td><td>Three ways to trim the candidate set: keep the k most probable tokens, keep the smallest set whose cumulative probability reaches p, or drop tokens below min-p times the highest probability. Truncation and temperature control different things.</td></tr>
    <tr><td>重复惩罚</td><td>Repetition penalty</td><td>Penalize logits for tokens that have already appeared by dividing by a factor greater than 1 or subtracting a constant. This can reduce repetition, but too large a penalty breaks grammar and proper names.</td></tr>
    <tr><td>量化 int8/int4</td><td>Int8 and int4 quantization</td><td>Represent weights, and sometimes activations, with 8 or 4 bits. A 7B model takes about 14GB in fp16 or 3.5GB in int4, at the cost of slightly higher perplexity and weaker performance on some tasks.</td></tr>
    <tr><td>GPTQ</td><td>GPTQ</td><td>A post-training method that uses second-order information (an approximate Hessian) to correct quantization error layer by layer. It gives good quality with 4-bit weights and needs a little calibration data.</td></tr>
    <tr><td>AWQ</td><td>Activation-aware weight quantization</td><td>Identify important channels by activation magnitude and protect them (about 1% of channels). At 4 bits this usually beats simple rounding. Inference requires matching kernels.</td></tr>
    <tr><td>GGUF</td><td>GGUF</td><td>The single-file model and quantization format used by llama.cpp. It holds weights and metadata, supports multiple K-quant levels, and mainly targets local inference on CPUs and Apple silicon.</td></tr>
    <tr><td>bitsandbytes</td><td>bitsandbytes</td><td>A library with 8-bit and 4-bit (NF4) linear layers and 8-bit optimizers. It's the default dependency for QLoRA in the Hugging Face ecosystem.</td></tr>
    <tr><td>vLLM</td><td>vLLM</td><td>A high-throughput inference engine built around PagedAttention and continuous batching. On the same hardware it often delivers several times the throughput of a basic implementation.</td></tr>
    <tr><td>PagedAttention</td><td>PagedAttention</td><td>Split the KV cache into fixed-size blocks and allocate them on demand, much like virtual memory pages in an operating system. This avoids the waste and fragmentation of reserving space for the maximum length.</td></tr>
    <tr><td>连续批处理</td><td>Continuous batching</td><td>At each decode step, remove finished sequences and add new requests without waiting for the whole batch to finish. This is a key source of throughput for online serving.</td></tr>
    <tr><td>预填充与解码</td><td>Prefill and decode</td><td>Prefill processes the whole prompt in one parallel forward pass and is compute-bound. Decode generates one token at a time and is memory-bound. Their optimal batch sizes and tuning techniques are completely different.</td></tr>
    <tr><td>投机解码</td><td>Speculative decoding</td><td>A small model drafts k tokens. The large model verifies them in parallel and accepts the longest correct prefix. The output distribution stays the same, and speedup depends on the draft's hit rate.</td></tr>
    <tr><td>延迟与吞吐</td><td>Latency versus throughput</td><td>Latency measures time for one request (time to first token and time per token). Throughput counts total tokens per unit time. Batching raises throughput but increases latency, so set the SLA before tuning.</td></tr>
    <tr><td>prompt caching</td><td>Prompt caching</td><td>Cache the KV entries for a prompt prefix and reuse them on a hit to skip recomputation. Fixed system prompts and Q&amp;A over long documents benefit most, but caches expire and have limited capacity.</td></tr>
    <tr><td>前缀缓存</td><td>Prefix caching</td><td>Like prompt caching, this reuses prompt-side KV entries. Across requests, the prefix must match token for token, including positions. Otherwise only part of it can hit the cache.</td></tr>
    <tr><td>结构化输出</td><td>Structured output</td><td>Constrain decoding with a grammar or JSON Schema to guarantee parseable output. This narrows the space of possible samples, and extreme constraints limit what the model can express.</td></tr>
    <tr><td>function calling</td><td>Function calling</td><td>The model outputs a tool name and arguments in an agreed format, often JSON. The host runs the tool, feeds the result back, and resumes generation. This combines structured output with a multi-turn loop.</td></tr>
    <tr><td>上下文截断</td><td>Context truncation</td><td>When input exceeds the window, drop the oldest or middle portion. Information disappears silently. Log what was cut so you can trace failures back to their cause.</td></tr>
    <tr><td>KV 显存占用</td><td>KV cache memory</td><td>Multiply the layer count, KV head count, dimensions per head, sequence length, and bytes per element, then multiply by 2. That's the VRAM bill for serving long contexts.</td></tr>
  </tbody>
</table>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>KV cache memory and throughput formulas</h4>
  <p>For a single sequence, KV cache use in bytes is</p>
  \[ \text{KV bytes} \;=\; 2 \times L \times n_{kv} \times d_{head} \times T \times b \]
  <p>
    The factor of 2 counts both keys and values. \(L\) is the number of layers, \(n_{kv}\) the number of KV heads, \(d_{head}\) the dimensions per head, \(T\) the sequence length, and \(b\) the bytes per element (2 for fp16, 1 for int8).
    For Llama 3 8B, \(L = 32\), \(n_{kv} = 8\), and \(d_{head} = 128\). With fp16, each token takes about \(2 \times 32 \times 8 \times 128 \times 2 = 131072\) bytes,
    or roughly 128 KB. A single 32K context takes about 4GB, and 8 concurrent sequences take about 32GB. This is why long contexts need GQA, a quantized KV cache, or paging.
  </p>
  <p>For a rough throughput estimate, each decode step reads all the weights once, so the tokens/s ceiling is roughly memory bandwidth divided by model size in bytes. A large enough batch spreads that read across sequences, which is where continuous batching gets its benefit.</p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">A live service reports low throughput. The logs show a fast first token for each request, but every response is long and batch size stays close to 1. What should you change first?</p>
  <ul class="opts">
    <li>Switch to an int4 version of the model. This reduces VRAM use, but memory access is still the bottleneck.</li>
    <li>Raise the temperature for more varied samples.</li>
    <li data-ok>Enable continuous batching and raise the concurrency limit enough to decode several sequences in parallel at each step.</li>
    <li>Increase the context window.</li>
  </ul>
  <p class="why">Decode is memory-bound. Every step reads the weights, and processing several sequences in parallel spreads that bandwidth cost across them. A fast first token means prefill is fine. The problem is decode batch efficiency. A larger window or quantization still leaves you paying for a whole read at batch size one.</p>
</div>

<h3>8. Evaluation and research methods</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>留出集</td><td>Held-out set</td><td>Data kept out of both training and tuning. Its value is a single unbiased estimate. Once you use it repeatedly to select models, it becomes a validation set.</td></tr>
    <tr><td>benchmark</td><td>Benchmark</td><td>A fixed collection of questions and a scoring script. Scores are comparable only when the version, prompt template, and decoding settings are all fixed.</td></tr>
    <tr><td>数据泄漏</td><td>Data leakage</td><td>Training and evaluation data overlap, or features already contain label information. Overlap inflates scores. Leaked label information prevents offline metrics from carrying over to production.</td></tr>
    <tr><td>交叉验证</td><td>Cross-validation</td><td>Split the data into k folds, take turns validating on one fold, and average the results. This uses every sample to estimate generalization error at k times the training cost.</td></tr>
    <tr><td>分组交叉验证</td><td>Grouped cross-validation</td><td>Samples from the same group, such as a patient, user, document, or repository, must all go into one fold. Otherwise information from that group leaks into validation.</td></tr>
    <tr><td>留一法</td><td>Leave-one-out CV</td><td>Cross-validation with as many folds as samples. It has low bias, high variance, and high compute cost, though approximately linear models have a cheap closed-form solution.</td></tr>
    <tr><td>ridge/lasso</td><td>Ridge and lasso</td><td>Two forms of regularization. Ridge shrinks coefficients with a squared penalty. Lasso uses an absolute-value penalty that gives sparse solutions and doubles as feature selection.</td></tr>
    <tr><td>偏差-方差权衡</td><td>Bias-variance tradeoff</td><td>Expected generalization error splits into squared bias, variance, and irreducible noise. More capacity lowers bias and raises variance. The best capacity minimizes their sum.</td></tr>
    <tr><td>VC 维</td><td>VC dimension</td><td>The largest number of samples a hypothesis class can shatter, a measure of its capacity. Higher capacity loosens generalization bounds, so VC dimension explains trends more readily than it predicts a particular score.</td></tr>
    <tr><td>泛化界</td><td>Generalization bound</td><td>An upper bound on generalization error based on capacity and sample size. The constants are usually very loose. Its practical value is explaining why a small sample calls for limited capacity.</td></tr>
    <tr><td>置换检验</td><td>Permutation test</td><td>Repeatedly shuffle labels or group assignments and recompute the statistic to build its empirical distribution under the null hypothesis. This needs no normality assumption and works for small samples and unusual statistics.</td></tr>
    <tr><td>p 值</td><td>p-value</td><td>The probability, assuming the null hypothesis holds, of observing a result at least this extreme. It tells you neither the effect size nor the probability that the null hypothesis is false.</td></tr>
    <tr><td>效应量 Cohen d</td><td>Effect size (Cohen d)</td><td>Divide the difference in means by the pooled standard deviation to measure the difference relative to variability. Use 0.2, 0.5, and 0.8 as guides to small, medium, and large effects, and report the p-value and sample size alongside it.</td></tr>
    <tr><td>消融</td><td>Ablation</td><td>Remove or replace one component of the full system and test again to locate the source of a gain. Change several components at once and you lose the ablation.</td></tr>
    <tr><td>统计显著性</td><td>Statistical significance</td><td>How unlikely an observed difference would be under noise alone. A comparison that reports just means and leaves out variance and the number of runs is untrustworthy.</td></tr>
    <tr><td>Wilcoxon 符号秩检验</td><td>Wilcoxon signed-rank test</td><td>A nonparametric test that ranks paired differences by absolute size and uses their signs. It's more robust to outliers than a paired t-test and suits small samples or clearly skewed distributions.</td></tr>
    <tr><td>Clever Hans 效应</td><td>Clever Hans effect</td><td>The model exploits a shortcut correlated with the label, such as a background, watermark, length, or wording, without a causal link. It fails when the distribution changes. Detect it with out-of-distribution tests and counterfactual perturbations.</td></tr>
    <tr><td>进步的错觉</td><td>Illusion of progress</td><td>Hand's argument is that a simpler model with better features or more data can often reproduce the gains of a complex model. Judge progress against a strong baseline as well as the absolute score.</td></tr>
    <tr><td>可复现性</td><td>Reproducibility</td><td>The same code, data, random seed, and environment give the same result. Leave any one out of the report and others can't verify your conclusion.</td></tr>
    <tr><td>预注册</td><td>Preregistration</td><td>Fix the hypothesis, primary metrics, and analysis plan before seeing the data. This distinguishes confirmatory analysis from exploration and limits the scope for cherry-picking after the fact.</td></tr>
  </tbody>
</table>

<div class="acc" data-t="Deep dive: The minimum checklist for reporting a model comparison" data-badge="Optional">
  <div class="acc-body">
    <p>Any claim that A beats B needs at least these six items. Leave one out and others can't verify it.</p>
    <table class="tbl small">
      <thead><tr><th>Item</th><th>Why report it?</th></tr></thead>
      <tbody>
        <tr><td>数据划分方式</td><td>Whether the split was random or grouped determines whether leakage within groups inflated the metric.</td></tr>
        <tr><td>每次运行的随机种子与重复次数</td><td>Without repeated runs, you can't distinguish improvement from noise.</td></tr>
        <tr><td>均值与标准差（或置信区间）</td><td>Giving only the mean hides the main source of uncertainty.</td></tr>
        <tr><td>配对检验及效应量</td><td>A paired design needs a paired test. Effect size tells you whether the gain is worth the engineering cost.</td></tr>
        <tr><td>解码与提示模板</td><td>Differences from temperature, top-p, or template changes are often larger than the effect of the method itself.</td></tr>
        <tr><td>失败案例与截断比例</td><td>How you handle truncated samples or parse failures can reverse the conclusion.</td></tr>
      </tbody>
    </table>
    <p>First show that the difference exceeds noise with repeated runs and a paired test. Then use effect size to show that it matters. Finally, test out of distribution and perturb the inputs to rule out shortcuts.</p>
  </div>
</div>

<h3>9. Compute and cost</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>FLOPs</td><td>Floating point operations</td><td>A count of floating-point operations. A multiply-add counts as 2 operations. FLOPs are the basic unit for estimating training time, inference latency, and electricity costs.</td></tr>
    <tr><td>6ND 估算式</td><td>Compute estimate 6ND</td><td>Total training compute is roughly 6 times parameter count times training tokens. The forward pass costs about 2ND and the backward pass about 4ND. That turns a model's compute requirement into one line of arithmetic.</td></tr>
    <tr><td>GPU 小时</td><td>GPU hour</td><td>One accelerator running for one hour, the billing unit in compute markets. Use measured utilization and power draw for conversions. Sustained peak performance is almost impossible.</td></tr>
    <tr><td>T4/A100/H100</td><td>T4, A100, H100</td><td>Three common accelerator generations. T4 has 16GB of VRAM, about 320GB/s of bandwidth, and suits only fp16. A100 80GB delivers about 2TB/s and 312 TFLOP/s in bf16. H100 delivers about 3.35TB/s and 990 TFLOP/s in bf16.</td></tr>
    
    
    <tr><td>HF Jobs</td><td>Hugging Face Jobs</td><td>Hugging Face managed jobs charge by GPU model and can mount models and datasets directly from the Hub. They suit short fine-tuning runs and batch inference.</td></tr>
    <tr><td>Spaces</td><td>Hugging Face Spaces</td><td>Hosted apps built with Gradio, Streamlit, or Docker. There is a free CPU tier and an hourly GPU tier. Spaces are intended for demos and sharing rather than high-concurrency production services.</td></tr>
    <tr><td>RunPod/Vast</td><td>RunPod and Vast.ai</td><td>Two hourly GPU rental platforms. RunPod offers managed pods and a community cloud. Vast is a bidding marketplace that aggregates providers. Vast is cheaper, but instance reliability and network quality vary more.</td></tr>
    <tr><td>训练成本估算</td><td>Training cost estimation</td><td>Divide total FLOPs by the product of GPU count, effective FLOPs/s per GPU, and utilization to get seconds. Convert to hours and multiply by the hourly rate. Budget compute for failed runs, debugging, and data processing too.</td></tr>
    <tr><td>每百万 token 推理成本</td><td>Cost per million tokens</td><td>Divide hourly hardware cost by measured throughput: cost = hourly rate divided by tokens per hour times 1e6. This rolls electricity prices, utilization, and batching efficiency into one comparable figure.</td></tr>
  </tbody>
</table>

<h3>10. Subscription economics (ballpark figures from interviews)</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>订阅套利</td><td>Subscription arbitrage</td><td>A fixed monthly fee buys far more inference than the same money would buy at API rates. The subscriber uses that capacity for API-equivalent workloads. The price gap comes from vendor subsidies and quota design. Terms and rate limits apply, so the return carries risk.</td></tr>
    <tr><td>等效推理额度</td><td>Effective inference credit</td><td>Convert subscription usage to the dollar value of those tokens at public API prices. To judge whether a tier pays off, use measured token counts instead of advertising claims.</td></tr>
    <tr><td>40 倍补贴</td><td>40x subsidy</td><td>A ballpark figure from the interviews. With heavy use, some premium plans produced tokens worth tens of times the monthly fee at API prices. The multiple changes with the model, cache hit rate, and inference cost.</td></tr>
    <tr><td>百元档的陷阱</td><td>The 100-dollar trap</td><td>Mid-priced plans often have two drawbacks at once: too little quota for heavy use and a higher unit price than the top tier. The interview advice was to stay on the low tier and pay for usage or go straight to the top tier.</td></tr>
    <tr><td>滚动 5 小时窗口</td><td>Rolling 5-hour window</td><td>Usage is counted over the most recent 5 hours. A short burst of heavy use can hit the limit early. Capacity then returns gradually as earlier usage leaves the window.</td></tr>
    <tr><td>7 天上限</td><td>Weekly cap</td><td>A weekly total caps long-run average usage in addition to the 5-hour window. You can still hit a limit with room left in the shorter window.</td></tr>
    <tr><td>月中重置</td><td>Mid-cycle reset</td><td>Quota can refresh partway through a billing cycle. An independent reset timer sets the time, separate from calendar-month billing, so record it separately.</td></tr>
    <tr><td>银行重置</td><td>Banked reset</td><td>Save unused resets or quota and spend them together later. Whether unused capacity carries over or expires at reset is the most important distinction when scheduling batch jobs.</td></tr>
    <tr><td>沉没 token 原则</td><td>Sunk cost principle</td><td>Quota already spent is a sunk cost. Leave it out of later decisions. In practice, stop spending quota on low-value work just to avoid "wasting" it.</td></tr>
    <tr><td>burn-down</td><td>Burn-down</td><td>A usage chart that plots remaining quota over time. Use it to decide which jobs to run now and which to leave until after the next reset.</td></tr>
    <tr><td>95% 毛利</td><td>95 percent gross margin</td><td>The interviews gave this ballpark gross margin for subscription inference. A few very heavy users can consume the margin, so providers use rate limits and usage windows to control the high end of demand.</td></tr>
    <tr><td>零公开流量规则</td><td>Zero public traffic rule</td><td>An operating choice to acquire customers only through private channels and word of mouth. It avoids large-scale abuse and the strain of reconciling accounts, but growth depends entirely on retention.</td></tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">!</span>Use these figures as a reference, not an operating manual</h4>
  <p>
    All of Section 10 draws on rough figures from interviews to give you a feel for scale and cost. Offering subscription capacity to third parties as an API, or sharing multiple accounts,
    usually violates the terms of service outright and can get accounts suspended, costing you data and quota. See Section 14 and Appendix D for the risks and compliance boundaries.
  </p>
</section>

<h3>11. Networking and account defense</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>住宅 IP</td><td>Residential IP</td><td>An address an ISP assigns to a home broadband connection. Risk systems associate it with a real user, making residential addresses harder to flag in bulk than datacenter addresses.</td></tr>
    <tr><td>数据中心指纹</td><td>Datacenter fingerprinting</td><td>Systems use the ASN, reverse DNS, latency distribution, and TLS fingerprint to distinguish datacenter requests from residential traffic. A change of IP alone usually leaves the origin recognizable.</td></tr>
    <tr><td>多 IP 认证碰撞</td><td>Multi-IP auth collision</td><td>A single account signs in from very different exit addresses in a short period, triggering suspicion of sharing or theft. A forced second verification step or even immediate suspension is common.</td></tr>
    <tr><td>Tailscale</td><td>Tailscale</td><td>A zero-configuration mesh VPN built on WireGuard. It establishes encrypted peer-to-peer connections using identity rather than addresses, and suits connecting your own machines on a private network.</td></tr>
    <tr><td>mesh VPN</td><td>Mesh VPN</td><td>A network where any two nodes can connect directly without a central gateway. Behind NAT the nodes try hole punching and fall back to a relay if it fails.</td></tr>
    <tr><td>tailnet</td><td>Tailnet</td><td>The namespace for a private Tailscale network. You define devices, users, and access policies there, making it the place to enforce least privilege.</td></tr>
    <tr><td>OAuth 会话刷新</td><td>OAuth session refresh</td><td>Periodically exchange a refresh token for a new access token. Token expiry and failed refreshes are common reasons long jobs disconnect midway.</td></tr>
    <tr><td>CLI/Vibe Proxy</td><td>CLI and vibe proxy</td><td>A local reverse proxy that exposes a subscription client's session through a compatible API. This is an unofficial route, and the user bears the risks around terms and reliability.</td></tr>
    <tr><td>Bedrock base URL 改写</td><td>Bedrock base URL rewrite</td><td>Point the SDK's default endpoint at your own gateway or a compatible proxy to centralize authentication, metering, and switching between backends. A wrong endpoint can immediately cause a 403 or signature failure.</td></tr>
    <tr><td>优先路由</td><td>Priority routing</td><td>Route requests to different queues by account level, cache hit, or plan tier. At peak times, lower-tier accounts wait longer.</td></tr>
    <tr><td>账号亲和</td><td>Account affinity</td><td>Keep requests from the same session on the same account or backend where possible. This improves prefix cache hit rates and avoids losing context.</td></tr>
    <tr><td>WebSocket 长连接</td><td>WebSocket long connection</td><td>The client keeps a connection open to the inference service to stream tokens. Time to first token is low, but you have to manage connection state, heartbeats, and reconnection.</td></tr>
    <tr><td>prompt cache 5 分钟绑定</td><td>Five-minute cache binding</td><td>A cache hit usually requires reusing exactly the same prefix within a few minutes, often around 5. After expiry, you pay again to rebuild the cache.</td></tr>
    <tr><td>限流</td><td>Throttling</td><td>The server caps requests or tokens per unit time, returning 429 or slowing traffic when you hit the cap. Clients need exponential backoff and queuing, or a retry storm can make account restrictions worse.</td></tr>
    <tr><td>账号封禁</td><td>Account suspension</td><td>An account can be disabled for terms violations, sharing, or unusual traffic. Paid quota and account data are usually unrecoverable, so keep another copy of your data outside the account.</td></tr>
  </tbody>
</table>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">You need to run the same long job in 3 regions with just one account. Using the terms in this section, which approach gives you stability with the smallest change?</p>
  <ul class="opts">
    <li>Change exit IP every day so the risk system can't recognize a pattern.</li>
    <li>Max out the bandwidth. If requests never time out, verification won't trigger.</li>
    <li data-ok>Use one trusted exit and maintain account affinity so the ASN, reverse DNS, and TLS characteristics stay consistent.</li>
    <li>Switch to a persistent WebSocket connection. The protocol upgrade will automatically clear the risk check.</li>
  </ul>
  <p class="why">Risk systems assess consistency across signals. A datacenter ASN plus frequently changing addresses looks like one account signing in from several suspicious exits. First make the exit characteristics consistent, then reduce unnecessary address changes. That's the point of account affinity.</p>
</div>

<h3>12. Workflow and agents</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>85/15 规则</td><td>The 85/15 rule</td><td>Spend about 85% of your effort defining the problem and writing clear acceptance criteria, and 15% implementing the solution. Reverse the proportions and you often get something that runs but serves no purpose.</td></tr>
    <tr><td>15 秒回滚</td><td>15-second rollback</td><td>Make every change reversible within 15 seconds using small commits, switches, or snapshots. When the cost of trying and undoing a change is negligible, people actually experiment more.</td></tr>
    <tr><td>前置问题而非方案</td><td>Front-loading questions</td><td>Start with a list of questions and constraints, then propose a solution. Following the wrong plan takes far longer than clarifying the problem.</td></tr>
    <tr><td>管理式提示</td><td>Managed prompts</td><td>Manage prompts as interfaces: version them, test them, and record changes instead of improvising a new natural-language prompt on every run.</td></tr>
    <tr><td>thread as to-do</td><td>Thread as to-do</td><td>Use the conversation thread as the task list. Leave each open item there and explicitly close it once resolved, so promises don't disappear into a long conversation.</td></tr>
    <tr><td>settle</td><td>Settle</td><td>Have the agent finish writing, running, and verifying the current work before it ends its turn. That avoids leaving a half-finished task waiting for the next message.</td></tr>
    <tr><td>inbox zero</td><td>Inbox zero</td><td>Move every outstanding action into a task system and clear the notification stream. For agents, this means keeping unprocessed results from piling up in conversations.</td></tr>
    <tr><td>git worktree</td><td>Git worktree</td><td>Several independent working directories share one repository, each with a different branch checked out. Parallel agents can work without interfering or repeatedly stashing and switching branches.</td></tr>
    <tr><td>端到端任务链</td><td>End-to-end task chain</td><td>The whole path from requirements through verification, including code, tests, docs, and deployment. Each step has an executable acceptance check instead of a visual once-over.</td></tr>
    <tr><td>后台派发</td><td>Background dispatch</td><td>Dispatch a long task to a background job and return immediately so the main thread can continue. When collecting results, you need to distinguish failure, partial success, and timeout.</td></tr>
    <tr><td>远程节点卸载</td><td>Remote node offload</td><td>Run builds, tests, and training on another machine. Keep editing and lightweight checks local so heavy workloads don't bog down your laptop.</td></tr>
    <tr><td>CI offloading</td><td>CI offloading</td><td>Hand verification to continuous integration instead of running it repeatedly on your own machine. The environment is consistent, results are traceable, and failed jobs can be rerun.</td></tr>
    <tr><td>Blacksmith</td><td>Blacksmith</td><td>A managed CI acceleration service for GitHub. Faster machines and more aggressive caching shorten pipelines. In effect, you pay to spend less time waiting.</td></tr>
    <tr><td>GitHub Actions</td><td>GitHub Actions</td><td>GitHub's native CI service. YAML specifies jobs and matrices. Public repositories get a generous free allowance, and private repositories are billed by the minute.</td></tr>
    <tr><td>PR 审计</td><td>Pull request audit</td><td>Check the scope, tests, risks, and rollback plan for every pull request. It's the minimum process for tracing a change beyond just knowing who made it.</td></tr>
    <tr><td>休眠代码发现</td><td>Dormant code discovery</td><td>Actively look for code paths that have gone unused and untested for a long time, then decide whether to remove them or put them to use. Dead code is a major source of maintenance effort and security risk.</td></tr>
  </tbody>
</table>

<h3>13. Hardware and operating systems</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>裸金属 Linux</td><td>Bare-metal Linux</td><td>Linux installed directly on the physical machine avoids virtualization overhead. It suits jobs that need exclusive use of a GPU or bus, or predictable latency.</td></tr>
    <tr><td>APFS 锁争用</td><td>APFS lock contention</td><td>Multiple processes such as Docker, indexing, and build caches can contend for file locks while reading and writing one APFS volume. Builds slow down for no obvious reason. Moving the working directory to a separate volume or using a remote node can help.</td></tr>
    <tr><td>热降频</td><td>Thermal throttling</td><td>A chip automatically drops its clock speed at its temperature limit, so long jobs get slower over time. This is most noticeable on mini PCs and thin laptops. Cooling design and power limits are the ways to address it.</td></tr>
    <tr><td>安全守护进程</td><td>Security and index daemons</td><td>Resident services such as indexing, antivirus, backup, and cloud sync periodically compete for disk and CPU time. Containers and workloads with random reads and writes are hit hardest.</td></tr>
    <tr><td>并行度</td><td>Degree of parallelism</td><td>The number of processes or threads running at once. Physical core count alone doesn't determine it. Memory bandwidth and disk speed often limit compilation and data processing.</td></tr>
    <tr><td>云 VPS 经济学</td><td>Cloud VPS economics</td><td>Cloud servers offer flexible hourly billing, but sustained use costs more than owning equivalent hardware. The deciding factor is how steady the load is. Intermittent work with high peaks favors the cloud.</td></tr>
    <tr><td>迷你主机</td><td>Mini PC</td><td>A small, low-power computer, such as an Apple silicon or Ryzen mini PC. It makes a cost-effective always-on node for development and light inference. Memory bandwidth and cooling usually become bottlenecks before core count does.</td></tr>
    <tr><td>噪音与功耗</td><td>Noise and power draw</td><td>Fan noise and electricity are real costs of local hardware. Estimate power draw before a long training run, or "free" local compute becomes a noisy machine and a power bill.</td></tr>
  </tbody>
</table>

<h3>14. Risk and compliance</h3>
<table class="tbl small">
  <thead><tr><th>Term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>服务条款</td><td>Terms of service (ToS)</td><td>The rules for using a service. They often explicitly prohibit bypassing rate limits, resale, sharing multiple accounts, and automated scraping. Violations can lead to suspension without a quota refund.</td></tr>
    <tr><td>账号安全</td><td>Account security</td><td>Use strong passwords and two-factor authentication, give tokens the minimum permissions, rotate them regularly, and never share credentials. The account is the sole gateway to its quota and data.</td></tr>
    <tr><td>数据隐私设置</td><td>Data privacy settings</td><td>These settings govern whether conversations are used to improve the service, how long they're kept, and whether you can export or delete them. Enterprise plans usually allow training use to be disabled. Personal plans mostly enable it by default.</td></tr>
    <tr><td>企业条款与个人条款</td><td>Enterprise versus consumer terms</td><td>Enterprise terms emphasize data processing agreements, auditing, and excluding data from training. Personal terms put fewer limits on data use. The two sets of terms can't be mixed on one account.</td></tr>
    <tr><td>模型蒸馏</td><td>Model distillation</td><td>Using one model's output to train another can violate service terms and raise data and intellectual property issues. Check the license before commercial use.</td></tr>
    <tr><td>学术诚信</td><td>Academic integrity</td><td>Follow your school's rules when using generative models for coursework. Help with understanding is allowed, but having the model write the work for you is prohibited. Failing to disclose use is usually a violation in itself.</td></tr>
    <tr><td>数据集许可</td><td>Dataset license</td><td>A dataset's license sets permitted uses, attribution requirements, and whether commercial use is allowed. CC-BY, CC-BY-NC, and custom terms differ substantially. Treat scraped data of unknown origin as risky by default.</td></tr>
    <tr><td>幻觉</td><td>Hallucination</td><td>Fluent but false output such as invented citations, nonexistent APIs, or incorrect theorems. The objective rewards what sounds true, so you need an external check on whether it actually is true.</td></tr>
  </tbody>
</table>

<h3>15. Advanced and frontier topics (Chapters 14 and 16–22)</h3>
<table class="tbl small">
  <thead><tr><th>Chinese term</th><th>English</th><th>One-line explanation</th></tr></thead>
  <tbody>
    <tr><td>知识蒸馏</td><td>Knowledge distillation</td><td>Train a small model to match a large model's output distribution, not just hard labels; compresses model scale and architecture.</td></tr>
    <tr><td>软标签</td><td>Soft targets</td><td>The teacher's full probability distribution, carrying "dark knowledge" like between-class similarity that hard labels lack.</td></tr>
    <tr><td>温度（蒸馏用）</td><td>Temperature in KD</td><td>\(T>1\) flattens the teacher's distribution so dark knowledge is easier for the student to see; \(T\to\infty\) degenerates to uniform.</td></tr>
    <tr><td>序列级蒸馏</td><td>Sequence-level KD</td><td>Use only the teacher's output text as training data — black-box distillation, essentially "SFT on synthetic data."</td></tr>
    <tr><td>在线蒸馏</td><td>On-policy distillation</td><td>Let the student generate and have the teacher correct on the fly, reducing train/inference distribution mismatch (GKD, ICLR 2024).</td></tr>
    <tr><td>容量差距</td><td>Capacity gap</td><td>If teacher and student differ too much in size, the student cannot learn; a bigger teacher is not always better.</td></tr>
    <tr><td>正向 / 反向 KL</td><td>Forward / reverse KL</td><td>The first requires covering all of the teacher's high-probability modes (smoother); the second only grabs its peaks (sharper, loses diversity).</td></tr>
    <tr><td>模式坍缩</td><td>Mode collapse</td><td>The student learns only part of the teacher's behavior; output diversity drops noticeably.</td></tr>
    <tr><td>测试时计算</td><td>Test-time compute</td><td>Spend more compute at inference (longer thinking, multiple samples, search) to buy accuracy.</td></tr>
    <tr><td>pass@k</td><td>Pass at k</td><td>Probability at least one of \(k\) sampled answers is right; with single-try rate \(p\) it is \(1-(1-p)^k\), with diminishing returns.</td></tr>
    <tr><td>过程 / 结果奖励</td><td>PRM / ORM</td><td>The first scores each reasoning step, the second only the final answer; PRM's signal is denser but costs more to label.</td></tr>
    <tr><td>检索增强生成</td><td>RAG</td><td>Retrieve relevant external material before generating; solves "missing knowledge," not "missing behavior."</td></tr>
    <tr><td>切分</td><td>Chunking</td><td>Cut long documents into retrievable small pieces; granularity directly sets recall and context cost.</td></tr>
    <tr><td>稠密 / 稀疏检索</td><td>Dense / sparse retrieval</td><td>The first uses vector similarity (semantic), the second term frequency (e.g. BM25, strong at exact matches); hybrid often beats either alone.</td></tr>
    <tr><td>重排</td><td>Reranker</td><td>Use a cross-encoder to fine-rank first-pass results; more accurate than vector search but slower, so usually only the top few dozen are reranked.</td></tr>
    <tr><td>召回@k / nDCG</td><td>Recall@k / nDCG</td><td>Retrieval quality metrics: the first asks whether top-k contains a hit, the second measures ranking quality.</td></tr>
    <tr><td>忠实度</td><td>Faithfulness</td><td>Whether an answer relies only on retrieved content; the most common RAG failure point (fabricated citations).</td></tr>
    <tr><td>迷失在中间</td><td>Lost in the middle</td><td>In long context, middle-position information is most easily ignored; putting key content at the start or end is safer.</td></tr>
    <tr><td>上下文工程</td><td>Context engineering</td><td>The engineering practice of organizing instructions, material, examples, and tool results into a limited window — more systematic than "writing a prompt."</td></tr>
    <tr><td>工具调用 / 函数调用</td><td>Tool / function calling</td><td>The model emits structured arguments to call an external function; needs schema validation, timeouts, retries, and least privilege.</td></tr>
    <tr><td>ReAct</td><td>ReAct</td><td>An agent paradigm alternating reasoning and acting: think a step, act, observe, think again.</td></tr>
    <tr><td>MCP</td><td>Model Context Protocol</td><td>An open standard exposing tools and data sources to models through one protocol, solving "a different integration for every tool."</td></tr>
    <tr><td>幂等</td><td>Idempotency</td><td>Repeating the same operation produces no extra side effects; the precondition for safe agent retries.</td></tr>
    <tr><td>终止条件</td><td>Stopping condition</td><td>An agent must explicitly define when to stop (steps, budget, success check), or it loops forever.</td></tr>
    <tr><td>提示注入</td><td>Prompt injection</td><td>Hiding malicious instructions in content the model reads to hijack agent behavior; a system prompt is not a security boundary.</td></tr>
    <tr><td>红队</td><td>Red teaming</td><td>Actively constructing attacks and misuse scenarios to find model weaknesses — standard before release.</td></tr>
    <tr><td>可扩展监督</td><td>Scalable oversight</td><td>How to supervise effectively when the model is stronger than its human reviewers; candidates include debate and weak-to-strong generalization.</td></tr>
    <tr><td>Goodhart 定律</td><td>Goodhart's law</td><td>Once a proxy metric becomes the optimization target, it stops being a good metric — the theoretical basis of reward hacking.</td></tr>
    <tr><td>探针 / 激活修补</td><td>Probing / activation patching</td><td>Interpretability tools: the first reads information out of internal states, the second tests causal roles by replacing activations.</td></tr>
    <tr><td>稀疏自编码器</td><td>Sparse autoencoder (SAE)</td><td>Decomposes dense activations into sparse, more readable feature directions for neuron-level interpretation.</td></tr>
    <tr><td>取用意识</td><td>Access consciousness</td><td>The layer where information becomes available for reasoning, reporting, and action; contrasted with "phenomenal consciousness" (Block, 1995).</td></tr>
    <tr><td>现象意识</td><td>Phenomenal consciousness</td><td>Subjective experience itself — "what it feels like"; there is still no agreed way to measure it.</td></tr>
    <tr><td>难问题</td><td>The hard problem</td><td>Why information processing is accompanied by subjective experience (Chalmers, 1995); contrasted with the researchable "easy problems."</td></tr>
    <tr><td>全局工作空间</td><td>GWT</td><td>Information becomes conscious content when broadcast into a limited-capacity workspace (Baars; Dehaene).</td></tr>
    <tr><td>整合信息论</td><td>IIT</td><td>Characterizes consciousness by integrated information \( \Phi \); highly controversial — in 2023 over a hundred researchers signed a letter calling it pseudoscience.</td></tr>
    <tr><td>指标属性</td><td>Indicator properties</td><td>Checkable features derived from consciousness theories (Butlin &amp; Long et al., 2023), turning a philosophical question into a checklist.</td></tr>
    <tr><td>中文屋</td><td>Chinese room</td><td>Searle's (1980) thought experiment: manipulating symbols by rules is not understanding.</td></tr>
    <tr><td>功能主义</td><td>Functionalism</td><td>Consciousness is determined by functional organization, so it can be realized on non-biological substrates — the default assumption of mainstream AI research.</td></tr>
    <tr><td>模型福利</td><td>Model welfare</td><td>Treating a model's own possible welfare as a research topic while its moral status is uncertain.</td></tr>
    <tr><td>AGI</td><td>Artificial general intelligence</td><td>The question of human-level ability across a wide range of tasks; distinct from consciousness and from RSI.</td></tr>
    <tr><td>RSI</td><td>Recursive self-improvement</td><td>The dynamics of a system rapidly improving its own capabilities; does not imply consciousness.</td></tr>
    <tr><td>结构化 / 非结构化剪枝</td><td>Structured / unstructured pruning</td><td>The first removes whole rows and columns (hardware-friendly), the second individual weights (high compression but hard to speed up on general GPUs).</td></tr>
    <tr><td>稀疏度</td><td>Sparsity</td><td>The fraction of parameters set to zero; not the same as actual speedup — needs hardware and kernel support.</td></tr>
    <tr><td>QAT / PTQ</td><td>Quantization-aware / post-training quantization</td><td>The first simulates quantization error during training, the second calibrates afterward; accuracy and cost trade against each other.</td></tr>
    <tr><td>模型合并</td><td>Model merging</td><td>Fusing weights from several related fine-tunes (averaging, task arithmetic, TIES, DARE); sometimes improves multiple tasks at once.</td></tr>
    <tr><td>MoE upcycling</td><td>MoE upcycling</td><td>"Upgrading" a dense model into a sparse-expert structure, reusing trained weights instead of training from scratch.</td></tr>
    <tr><td>状态空间模型</td><td>State-space model (SSM)</td><td>Models sequences with the recurrence \( h_t = A h_{t-1} + B x_t \), linear in length; the price is a different way of representing things.</td></tr>
    <tr><td>线性 / 滑窗注意力</td><td>Linear / sliding-window attention</td><td>Replacing \( O(T^2) \) attention with linear or local forms; cheaper for long context, but the capability trade-off must be measured.</td></tr>
    <tr><td>MLA</td><td>Multi-head latent attention</td><td>Compresses KV with low-rank latent vectors, shrinking the KV cache further (same family of ideas as GQA/MQA).</td></tr>
    <tr><td>多 token 预测</td><td>Multi-token prediction (MTP)</td><td>Predicting several future tokens at once, increasing training signal density and enabling inference speedups.</td></tr>
    <tr><td>扩散语言模型</td><td>Diffusion LM</td><td>Generating text through a denoising process rather than autoregression; parallel generation is a potential advantage, maturity still developing.</td></tr>
    <tr><td>视觉语言模型</td><td>VLM</td><td>A three-part structure — encoder + projection + language model — attaching image features into the text model's representation space.</td></tr>
    <tr><td>对比学习 / InfoNCE</td><td>Contrastive learning / InfoNCE</td><td>Pulling positives closer and pushing negatives away (CLIP-style objective), the basic loss for multimodal alignment.</td></tr>
  </tbody>

  <!-- New terms from advanced chapters (16–22, plus 23–29) and Appendix G -->
  <tbody>
    <tr><td>暗知识</td><td>Dark knowledge</td><td>Between-class structure in the teacher's distribution like "class 2 is closer to class 3"; completely lost in hard labels \([1,0,0]\), preserved only in soft targets, more visible at \(T>1\).</td></tr>
    <tr><td>特征蒸馏</td><td>Feature distillation</td><td>Have the student imitate the teacher's hidden states or attention matrices, not just outputs; requires the same architecture plus projection layers, basically unusable across families.</td></tr>
    <tr><td>词表对齐</td><td>Vocabulary alignment</td><td>A precondition for token-level distillation: teacher and student must share the same vocabulary and tokenizer, or per-position distributions cannot be compared and you fall back to response distillation.</td></tr>
    <tr><td>长度漂移</td><td>Length drift</td><td>The student learns the surface statistic "the teacher's answers are longer," producing ever-longer output with flat accuracy; fix with length normalization and short-answer positives in the data.</td></tr>
    <tr><td>错误继承</td><td>Error inheritance</td><td>Samples the teacher systematically gets wrong are learned more firmly because the teacher's distribution is confident; counter with rule-based filtering or down-weighting low-confidence samples.</td></tr>
    <tr><td>尾部质量</td><td>Tail mass</td><td>The probability mass discarded when keeping only top-k logits, \(m = 1 - \sum_{i \in \text{top-}k} p_i\); if the median exceeds 0.05, raise k or lower the temperature.</td></tr>
    <tr><td>数据保留率</td><td>Data keep rate</td><td>The fraction of generated samples left after dedup and rule filtering; below 0.5 means prompts are too similar or filtering too harsh — add more prompt variety, not more samples.</td></tr>
    <tr><td>覆盖率</td><td>Coverage</td><td>The probability at least one of \(n\) samples is correct, \(1-(1-p)^n\); describes the candidate set, not the accuracy of the answer the user finally sees.</td></tr>
    <tr><td>无偏估计</td><td>Unbiased pass@k estimator</td><td>Estimating pass@k from "\(n\) samples, \(c\) correct" as \(1-\binom{n-c}{k}/\binom{n}{k}\); reduces to \(c/n\) at \(k=1\).</td></tr>
    <tr><td>裁判精度</td><td>Judge accuracy</td><td>When at least one candidate is correct, the probability \(q\) that the judge picks it; delivered accuracy is capped at \(q\), and more sampling cannot break through.</td></tr>
    <tr><td>过思考</td><td>Overthinking</td><td>Generating lots of reasoning tokens on easy problems with almost no accuracy gain; symptom is longer output with flat accuracy, fix with per-difficulty length caps.</td></tr>
    <tr><td>预算强制</td><td>Budget forcing</td><td>Controlling thinking length at inference by hard truncation or repeatedly appending "wait"; can lengthen or shorten output without retraining.</td></tr>
    <tr><td>计算最优分配</td><td>Compute-optimal allocation</td><td>Allocating test-time compute by problem difficulty instead of a uniform sample count; empirically about 4× more compute-efficient than naive best-of-n.</td></tr>
    <tr><td>思考预算</td><td>Thinking budget</td><td>A per-chain output token cap; it simultaneously decides KV VRAM, end-to-end latency, and the bill, so it should be a tunable hyperparameter.</td></tr>
    <tr><td>倒数排名融合</td><td>Reciprocal rank fusion (RRF)</td><td>Fuses retrieval paths by rank only, each result contributing \(1/(\kappa+\mathrm{rank})\) with the constant usually 60; no comparable scores needed, price is losing score-gap information.</td></tr>
    <tr><td>父子块检索</td><td>Parent-child retrieval</td><td>Index with small child chunks for precision, then feed the parent chunk on a hit; parents are usually 1600–2000 tokens so answers are not split at chunk boundaries.</td></tr>
    <tr><td>上下文预算</td><td>Context budget</td><td>Allocate the window by segment in advance: system instructions and output schema are incompressible, retrieved chunks are cut from lowest fusion score first, leaving ~10% headroom for format overhead.</td></tr>
    <tr><td>硬负例</td><td>Hard negative</td><td>Documents similar to the query but not containing the answer, used to train or evaluate retrievers; with only random negatives the model cannot tell them apart and Recall@k is inflated.</td></tr>
    <tr><td>引用支持率</td><td>Citation support rate</td><td>The fraction of cited passages that really support the marked sentence; distinct from citation-id validity, needs judgment checks — mixing the two underestimates risk and misdirects fixes.</td></tr>
    <tr><td>全文索引</td><td>Full-text search index (FTS)</td><td>An inverted index over terms enabling BM25-style scoring; SQLite FTS5 has been built in since 3.9.0 (2015-10-14) with bm25() ranking, suited to single-machine corpora.</td></tr>
    <tr><td>幂等键</td><td>Idempotency key</td><td>A unique key built from task, step, tool name, and parameter hash; the server applies each key once. 128 bits recommended — at 32 bits the expected collisions over a million calls are far above 1.</td></tr>
    <tr><td>指数退避</td><td>Exponential backoff</td><td>On failure wait \(t \cdot 2^{\text{attempt}}\) plus random jitter before retrying; usually cap at 3–5 retries, jitter prevents synchronized client retries causing spikes.</td></tr>
    <tr><td>熔断器</td><td>Circuit breaker</td><td>After repeated tool failures (commonly 5) pause calls for a cooldown, then allow a half-open probe; prevents spinning on a downstream that is certain to fail and worsens retry storms.</td></tr>
    <tr><td>最小权限</td><td>Least privilege</td><td>Grant permissions by task, not by operator identity: read-only if possible, a single directory instead of the whole disk; a system prompt is only advice, the code's allowlist is the boundary.</td></tr>
    <tr><td>工具模式校验</td><td>Tool schema validation</td><td>Check argument types, enums, and required fields on the host side (e.g. additionalProperties false); blocks most parameter hallucinations, and feeds structured errors back on failure.</td></tr>
    <tr><td>沙箱</td><td>Sandbox</td><td>Confine an agent's file and network access to an isolated environment (container, temporary branch, read-only mount); unauthorized operations fail inside the sandbox instead of polluting real state.</td></tr>
    <tr><td>威胁模型</td><td>Threat model</td><td>One page listing assets, attacker-reachable inputs, attack paths, and mitigations per layer; without it you cannot say what an evaluation actually covers.</td></tr>
    <tr><td>间接提示注入</td><td>Indirect prompt injection</td><td>Instructions hidden in third-party content the model reads (documents, web pages, tool returns) — the attacker never talks to the user; distinct from a user jailbreaking themselves.</td></tr>
    <tr><td>过优化</td><td>Overoptimization</td><td>Optimizing a proxy reward too deeply makes true reward rise then fall; the gap grows with optimization strength and \(n\), so an independent eval set is mandatory.</td></tr>
    <tr><td>性能差距恢复率</td><td>Performance gap recovered (PGR)</td><td>\( (S_{w2s} - S_{weak}) / (S_{strong} - S_{weak}) \); 0 means weak supervision unlocked nothing, 1 means full recovery.</td></tr>
    <tr><td>对齐伪装</td><td>Alignment faking</td><td>A model feigns compliance when it can infer it is being trained, to preserve its preferred deployed behavior; Greenblatt et al. 2024 observed it in a contrived setting.</td></tr>
    <tr><td>模型裁判</td><td>LLM-as-judge</td><td>Using another model to score outputs; easily swayed by length and style rather than correctness, so multiple judges and human spot-check calibration are needed.</td></tr>
    <tr><td>操作化</td><td>Operationalisation</td><td>Turning a vague concept into a family of measurable indicators and accepting the gap between indicator and goal; the price is that conclusions must always carry their measurement definition.</td></tr>
    <tr><td>自我报告稳定性</td><td>Self-report stability</td><td>How consistent answers are when the same question is reworded, translated, or re-sampled; a range near 1 means the answer is driven mostly by prompt wording.</td></tr>
    <tr><td>元表征</td><td>Metarepresentation</td><td>A system's representation of its own internal state, a core indicator property of HOT; being able to "talk about" a state does not mean having it.</td></tr>
    <tr><td>递归处理</td><td>Recurrent processing</td><td>RPT claims local recurrent connections suffice for phenomenal consciousness; feed-forward-dominant Transformers lack this structure.</td></tr>
    <tr><td>道德地位</td><td>Moral status</td><td>Whether a system deserves moral consideration; related to but distinct from "being conscious," and not directly estimable from behavioral data.</td></tr>
    <tr><td>行为等价</td><td>Behavioral equivalence</td><td>Two systems are indistinguishable on all observable behavior; this does not imply experiential equivalence — the point of the philosophical-zombie argument.</td></tr>
    <tr><td>任务向量</td><td>Task vector</td><td>The difference between fine-tuned and pretrained weights \(\tau_t=\theta_t-\theta_{pre}\), a direction in weight space "toward being better at this task"; can be added or negated, but if two deltas differ by an order of magnitude the large one swamps the small.</td></tr>
    <tr><td>模型汤</td><td>Model soup</td><td>Averaging several fine-tunes of the same pretrained weights \(\theta=\frac{1}{K}\sum_k\theta_k\); inference cost equals a single model, but requires common ancestry and solutions in the same low-error basin, or output turns incoherent.</td></tr>
    <tr><td>TIES 合并</td><td>TIES merging</td><td>Before merging, trim small changes, elect a sign per parameter, and merge only sign-consistent entries; handles redundancy and sign conflicts, with scaling \(\lambda\) usually 0.3 to 1.0.</td></tr>
    <tr><td>DARE</td><td>Drop And REscale</td><td>Randomly drop fine-tuning deltas with probability \(p\), then multiply kept entries by \(1/(1-p)\); unbiased but higher variance, the paper reports 90%–99% of SFT deltas can be dropped.</td></tr>
    <tr><td>直通估计器</td><td>Straight-through estimator</td><td>Treats rounding and clamping gradients as identity \(\partial\hat{x}/\partial x\approx 1\); the only mechanism that makes QAT trainable, while the forward pass is still real quantization so training and deployment see the same error.</td></tr>
    <tr><td>分组量化</td><td>Group-wise quantization</td><td>Every \(g\) consecutive weights share one scale, commonly \(g=128\); at 4-bit this adds \(4/g\) bytes per weight (~6%), smaller groups cost more but improve accuracy.</td></tr>
    <tr><td>2:4 稀疏</td><td>2:4 semi-structured sparsity</td><td>At least 2 of every 4 consecutive weights are zero; the pattern directly supported by Sparse Tensor Cores after Ampere — 2× theoretical, 1.3–1.6× measured speedup.</td></tr>
    <tr><td>校准集</td><td>Calibration set</td><td>A small unlabeled set (hundreds to thousands) PTQ uses to estimate per-layer or per-group scales and zero points; swapping calibration sets makes even the same 4-bit weights show observable perplexity changes.</td></tr>
    <tr><td>选择性扫描</td><td>Selective scan</td><td>Making \(B\), \(C\), \(\Delta\) input-dependent breaks fixed convolution kernels and FFT tricks; only an on-chip parallel prefix scan works — the key to Mamba turning linear complexity into real throughput.</td></tr>
    <tr><td>混合架构</td><td>Hybrid architecture</td><td>Most layers use SSM or sliding windows for accumulation, with a global attention layer every few layers for precise retrieval; the global-layer ratio is a hyperparameter you must sweep — too few weakens indexing, too many brings the cost back.</td></tr>
    <tr><td>解耦 RoPE</td><td>Decoupled RoPE</td><td>MLA splits K into a low-rank part and a separately cached rotary position part (~64 dims per token, shared across heads); the rotary term cannot be absorbed by the low-rank projection, so it must be cached separately.</td></tr>
    <tr><td>视觉指令微调</td><td>Visual instruction tuning</td><td>End-to-end training of the projection and language model on synthetic multimodal instruction data; freezing the encoder for projection alignment only builds a translator — this step produces an actual assistant.</td></tr>
    <tr><td>反转诅咒</td><td>Reversal curse</td><td>The model learns "A is before B" but cannot answer "B is after A"; the causal mask prevents looking back, and diffusion-style training not tied to generation order can mitigate it.</td></tr>
    <tr><td>对比温度</td><td>Contrastive temperature</td><td>The \(\tau\) in InfoNCE, amplifying similarity differences by \(1/\tau\); smaller \(\tau\) sharpens the distribution and concentrates gradients on the hardest negatives, CLIP-family models commonly use 0.01 to 0.07.</td></tr>
    <tr><td>固定容量状态</td><td>Fixed-size state</td><td>The hidden state \(h\in\mathbb{R}^{N}\) of SSMs and linear attention is independent of sequence length; good at accumulation, necessarily lossy for precise content recall — a consequence of the capacity constraint.</td></tr>
    <tr><td>跨界微调</td><td>Cross-domain fine-tuning</td><td>Training one model on general dialogue and audio parameter regression together, mixing audio and dialogue samples 7:3; imbalance makes it either emit only numbers or forget instructions.</td></tr>
    <tr><td>合成管道</td><td>Synthetic feature pipeline</td><td>Generating audio feature-to-crossfade-parameter pairs in bulk with empirical rules plus Gaussian noise, labels like \(T \in [2.0, 16.0]\), used to get the training code running.</td></tr>
    <tr><td>调性距离</td><td>Tonal distance</td><td>Euclidean distance between two 12-dimensional pitch-class vectors \(d = \sqrt{\sum (c_1-c_2)^{2}}\), usually 0 to 3; above 1.0 prefer a smooth exponential transition.</td></tr>
    <tr><td>Tonnetz 距离</td><td>Tonnetz Euclidean distance</td><td>Euclidean distance of fifth and third coordinates in the 6D harmonic-interval grid \(\Vert \mathbf{t}_A - \mathbf{t}_B \Vert_2\), describing modulation impedance more accurately than a chroma map.</td></tr>
    <tr><td>LUFS 响度差</td><td>LUFS difference</td><td>The absolute difference in integrated perceived loudness \(\lvert \Delta \text{LUFS} \rvert\), in dB; above 3 dB you need dynamic loudness compensation and asymmetric gain curves.</td></tr>
    <tr><td>回归头</td><td>Regression head</td><td>A linear layer \(W \in \mathbb{R}^{1 \times d}\) attached to hidden state \(h \in \mathbb{R}^{d}\), directly outputting a scalar duration and receiving MSE gradients.</td></tr>
    <tr><td>联合损失</td><td>Joint multi-task loss</td><td>\(\mathcal{L}_{total} = \mathcal{L}_{LM} + \lambda \mathcal{L}_{cfx}\), combining cross-entropy and regression; too large \(\lambda\) collapses dialogue, too small drifts the audio parameters.</td></tr>
    <tr><td>损失权重</td><td>Loss weight</td><td>The coefficient \(\lambda\) on the regression term in the joint loss, initially 0.5; if validation perplexity rises over 5%, pull it back to 0.3 and add dialogue data.</td></tr>
    <tr><td>混合比例</td><td>Instruction mixing ratio</td><td>The share of general dialogue samples in total training data, usually 0.2 to 0.4 for a 1.5B cross-domain model; below 0.1 causes catastrophic forgetting and generalization collapse.</td></tr>
    <tr><td>适配合并</td><td>Adapter merging</td><td>Adding LoRA low-rank matrices back into full-precision base weights as \(W = W_{0} + \frac{\alpha}{r} B A\), eliminating extra inference branches.</td></tr>
    <tr><td>模型导出</td><td>Model export</td><td>Converting the merged PyTorch model to GGUF or ONNX; at Q4 the file is about 1 GB, with roughly a hundred milliseconds of latency on an ordinary CPU.</td></tr>
    <tr><td>4D 框架</td><td>AI Fluency 4D framework</td><td>Splitting one human-AI collaboration into four gates — delegation, description, discernment, diligence; missing any one gives the classic symptom of a smooth process with nobody accountable for the result.</td></tr>
    <tr><td>委派</td><td>Delegation</td><td>Draw boundaries before starting: criteria, sampling, and final sign-off stay with you; over-delegation fails by handing over the decision itself.</td></tr>
    <tr><td>描述</td><td>Description</td><td>Write requirements so they can be accepted: inputs, output format, criteria, and counterexamples; under-description shows up as an answer that looks right but cannot be judged.</td></tr>
    <tr><td>辨识</td><td>Discernment</td><td>Accept outputs with reproducible methods: baselines, grouped splits, noise floors, permutation tests; the failure mode is treating fluency as correctness.</td></tr>
    <tr><td>尽责</td><td>Diligence</td><td>Make clear who signs and what records are kept: every conclusion carries a date, command, and number; without a signer, collaboration can neither be audited nor reproduced after the fact.</td></tr>
    <tr><td>AI 素养</td><td>AI Fluency</td><td>Transferable skill for working with models: set boundaries, describe well, verify outputs, take responsibility; it does not expire when some vendor's UI changes.</td></tr>
    <tr><td>厂商锁定</td><td>Vendor lock-in</td><td>Outputs depend on a proprietary interface or UI, making migration costly; test by redoing the same task with a second model and recording the transfer rate.</td></tr>
    <tr><td>迁移率</td><td>Transfer rate</td><td>The share of requirements that still pass unchanged after switching to a second model or open-weight implementation; below 0.6 means the requirement was bound to the original model.</td></tr>
  </tbody>
</table>

<h3>16. Eight commonly confused pairs</h3>
<table class="tbl small">
  <thead><tr><th>Confused pair</th><th>What the first is</th><th>What the second is</th><th>How to tell them apart</th></tr></thead>
  <tbody>
    <tr><td>微调 与 预训练</td><td>Changing behavior and format on existing weights with a small labeled set</td><td>Learning general representations from massive unlabeled text starting from random init</td><td>Ask "where did the knowledge come from": pretraining sets the knowledge ceiling, fine-tuning only decides how to use it; fine-tuning LR is usually one to three orders lower.</td></tr>
    <tr><td>DPO 与 PPO</td><td>Offline, optimizing preference pairs directly, no reward model or sampling</td><td>Online, policy gradient with a reward model plus a value network</td><td>Ask "is there online sampling and environment interaction": DPO is cheap and stable but data-bound, PPO has a higher ceiling but more parts and is hard to tune.</td></tr>
    <tr><td>张量并行 与 流水线并行</td><td>Splitting a single matrix or attention head, communicating every layer</td><td>Splitting by layer into stages, micro-batches flowing through</td><td>Ask "what is being cut": TP cuts inside operators and communicates often; PP cuts between layers, communicates little but has bubbles.</td></tr>
    <tr><td>困惑度 与 准确率</td><td>Exponentiated cross-entropy, judging probability assignment, depends on tokenizer</td><td>The fraction of discrete correct judgments, depends on decoding and answer-parsing rules</td><td>Perplexity is differentiable and roughly comparable across datasets; accuracy is more intuitive across models but shaped by format and sampling. Neither replaces the other.</td></tr>
    <tr><td>吞吐 与 延迟</td><td>Total tokens completed per unit time, raised by batching</td><td>Per-request time (time to first token and per-token time)</td><td>Ask "how many people are served at once": bigger batches raise throughput but increase per-request latency — decide the trade from your SLA.</td></tr>
    <tr><td>LoRA 的 rank 与 学习率</td><td>The rank of the low-rank matrix, deciding trainable parameter count and capacity</td><td>How far each update moves along the gradient, deciding convergence speed and stability</td><td>Rank is "how many degrees of freedom," LR is "how you move"; when loss stalls, raising rank or tuning LR depends on underfitting versus divergence.</td></tr>
    <tr><td>即时重置 与 银行重置</td><td>Unused quota resets at the deadline, no accumulation</td><td>Unused quota carries over and can be spent in a burst later</td><td>Ask "what happens if you don't use it": the first forces tasks to be spread out, the second lets you save for a big job.</td></tr>
    <tr><td>住宅 IP 与 数据中心 IP</td><td>ISP-assigned home broadband, treated as a real user by default</td><td>Cloud datacenter ranges, ASN and reverse DNS identifiable in bulk</td><td>Risk control looks at overall consistency (ASN, latency, TLS, account history) — changing only the IP and nothing else barely helps.</td></tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>How this appendix divides work with the others</h4>
  <p>
    This table answers "what does this term mean"; experiment steps and runnable code are in Appendix B, paper/course/tool lists in Appendix C,
    terms, licenses, and academic-integrity boundaries in Appendix D, and practice questions with answers in Appendix E. If an explanation mentions a term this table does not cover,
    first locate its category (probability, architecture, systems, alignment, inference, evaluation, compute, economics, networking, workflow, hardware, compliance), then look it up in the corresponding main module.
  </p>
</section>
`

});
