/* content-en/10-compute.js — Module 10: Your compute and toolchain */

COURSE.registerEn({

  id: "m10",

  title: "Compute Scaling",

  tags: ["Industrial clusters", "Roofline", "6N FLOPs", "MFU"],

  body: String.raw`

<p class="lead">
  How much compute does training a large model actually burn? It is not a number you guess — three things pin it down: memory bandwidth (the memory wall), floating-point operation count (FLOPs), and cluster utilization (MFU).
  This chapter settles the account: first use the Roofline model and arithmetic intensity to decide whether an operator is bandwidth-bound or compute-bound, then use matrix calculus to rigorously derive the classic Transformer's 6N FLOPs/token, and finally hand-compute MFU with real numbers from an 8×A100 / H100 training cluster.
</p>

<h3>1. The industrial compute ladder and cluster scale</h3>
<table class="tbl">
  <thead><tr><th>Model scale</th><th>Typical training corpus (tokens)</th><th>Theoretical pretraining compute (6ND FLOPs)</th><th>Typical cluster hardware</th><th>Physical training duration</th></tr></thead>
  <tbody>
    <tr><td><strong>7B (e.g. LLaMA-2/3-8B)</strong></td><td>2.0 – 15.0 trillion (T)</td><td>\(8.4 \times 10^{22} \sim 6.3 \times 10^{23}\)</td><td>1,024 – 2,048 H100 SXM5</td><td>about 14 – 30 days</td></tr>
    <tr><td><strong>70B (e.g. LLaMA-3-70B)</strong></td><td>15.0 trillion (T)</td><td>\(6.3 \times 10^{24}\) FLOPs</td><td>4,096 – 8,192 H100 SXM5</td><td>about 25 – 45 days</td></tr>
    <tr><td><strong>405B (e.g. LLaMA-3-405B)</strong></td><td>15.6 trillion (T)</td><td>\(3.8 \times 10^{25}\) FLOPs</td><td>16,384 H100 SXM5 (RoCEv2 / IB interconnect)</td><td>about 54 days (cluster MFU ≈ 38%–41%)</td></tr>
  </tbody>
</table>
<p>
  <strong>Get a feel for the scale first</strong>: why is a frontier model never run on one card? Take one H100 SXM5 — its half-precision Tensor Core peak is already close to \(10^{15}\) floating-point operations per second, yet training a 70B model would still take <strong>200 years of nonstop compute on a single card</strong>. So real engineering has three jobs: spread the cluster out for parallelism, wire up the network between cards, and push memory bottlenecks down with operator optimization.
</p>

<h3>2. Hardware limits and the Roofline model: arithmetic intensity and the memory bottleneck</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you have seen the scale table for real clusters and know roughly what order of magnitude a model's compute is.
  <strong>What this section adds:</strong> draw a ceiling for the hardware — which hits its limit first, compute or bandwidth.
  <strong>How to read it:</strong> just grab the one quantity "arithmetic intensity" (how many computations per byte moved) and you can derive the conclusions on both sides of the knee yourself.
</p>

<section class="blk blk-m">

  <h4><span class="ic">∑</span>Setup and notation</h4>

  <ul>

    <li><strong>Floating-point operations (FLOPs)</strong>: how many floating-point operations one computation performs in total — just a count, with no unit. The lowercase <code>s</code> at the end is plural (operations), distinguishing it from the rate unit <code>FLOPS</code> (FLOP/s, floating-point operations per second).</li>

    <li><strong>Multiply-accumulate (MACs)</strong>: what hardware actually executes is \( a \leftarrow a + (b \times c) \) — one multiply plus one add — so theory and hardware benchmarks uniformly agree:

      \[ 1 \text{ MAC} = 2 \text{ FLOPs} \]

    </li>

    <li><strong>General matrix multiplication complexity theorem</strong>: let \( A \in \mathbb{R}^{m \times k} \) multiply \( B \in \mathbb{R}^{k \times n} \), giving \( C = AB \in \mathbb{R}^{m \times n} \). The output has \( m \times n \) elements, each a \( k \)-dimensional dot product (\( k \) multiplies plus \( k \) adds, i.e. \( k \) MACs). So dense GEMM's exact floating-point count is:

      \[ \text{FLOPs}_{\text{GEMM}} = 2 \cdot m \cdot n \cdot k \]

    </li>

    <li><strong>Memory traffic (\( M \)) and arithmetic intensity (\( I \))</strong>:

      arithmetic intensity is total operations divided by the number of bytes moved between the compute cores and HBM/DRAM:

      \[ I = \frac{\text{Total FLOPs}}{M} \quad (\text{FLOP/Byte}) \]

    </li>

    <li><strong>Roofline model</strong>:

      how fast one card can actually run is capped by two ceilings: the chip's theoretical peak \( P_{\text{peak}} \) (in \( \text{FLOP/s} \)) and memory bandwidth \( B_{\text{mem}} \) (in \( \text{Byte/s} \)). The smaller of the two is attainable performance \( P_{\text{attainable}} \):

      \[ P_{\text{attainable}} = \min(P_{\text{peak}}, \; I \cdot B_{\text{mem}}) \]

      The intersection of the two ceilings is the turning-point intensity:

      \[ I^* = \frac{P_{\text{peak}}}{B_{\text{mem}}} \]

      \( I < I^* \) means the algorithm sits in the <strong>memory-bound region</strong> — bandwidth decides the speed. Only \( I \ge I^* \) enters the <strong>compute-bound region</strong>, where you can approach the hardware's compute ceiling.

    </li>

  </ul>

</section>



<section class="blk blk-tip">

  <h4><span class="ic">✓</span>Small-number scratchpad (Scratchpad 1)</h4>

  <p>On scratch paper, invent an easy card: peak compute \( P_{\text{peak}} = 100 \text{ TFLOPS} = 10^{14} \text{ FLOP/s} \), memory bandwidth \( B_{\text{mem}} = 1000 \text{ GB/s} = 10^{12} \text{ Byte/s} \).</p>

  <p>Its turning-point arithmetic intensity is:</p>

  \[ I^* = \frac{10^{14} \text{ FLOP/s}}{10^{12} \text{ Byte/s}} = 100 \text{ FLOP/Byte} \]

  <p>Now compare two real scenarios:</p>

  <ol>

    <li><strong>Scenario A: single-token autoregressive decoding of a large model (batch size = 1)</strong><br />

      Read one layer's weight matrix \( W \in \mathbb{R}^{4096 \times 4096} \) (stored in FP16, 2 bytes per parameter, so weight size \( 4096^2 \times 2 = 33,554,432 \text{ Bytes} \approx 33.55 \text{ MB} \)), and multiply it by the current single-token activation row vector \( x \in \mathbb{R}^{1 \times 4096} \).<br />

      - Operations: \( 2 \cdot 1 \cdot 4096 \cdot 4096 = 2 \times 4096^2 \approx 3.355 \times 10^7 \text{ FLOPs} \).<br />

      - Memory traffic: the entire weight \( W \) must be read from HBM into cache, \( M \approx 3.355 \times 10^7 \text{ Bytes} \).<br />

      - Arithmetic intensity:

      \[ I_A = \frac{2 \times 4096^2 \text{ FLOPs}}{2 \times 4096^2 \text{ Bytes}} = 1 \text{ FLOP/Byte} \]

      - Attainable performance:

      \[ P_{\text{attainable}} = \min(10^{14}, \; 1 \times 10^{12}) = 10^{12} \text{ FLOP/s} = 1 \text{ TFLOPS} \]

      <strong>Conclusion</strong>: hardware utilization is only \( \frac{1 \text{ TFLOPS}}{100 \text{ TFLOPS}} = 1\% \); the compute cores spend 99% of their time waiting for HBM to deliver parameters. That is the mathematical reason single-stream autoregressive inference is slow.

    </li>

    <li><strong>Scenario B: large-batch dense GEMM during pretraining (input has 4096 tokens)</strong><br />

      Let the input matrix be \( X \in \mathbb{R}^{4096 \times 4096} \), again multiplied by weight \( W \in \mathbb{R}^{4096 \times 4096} \).<br />

      - Operations: \( 2 \cdot 4096 \cdot 4096 \cdot 4096 = 2 \times 4096^3 \approx 1.374 \times 10^{11} \text{ FLOPs} \).<br />

      - Memory traffic: read \( X \), read \( W \), write result \( Y \), total data \( 3 \times 4096^2 \times 2 \text{ Bytes} \approx 1.007 \times 10^8 \text{ Bytes} \).<br />

      - Arithmetic intensity:

      \[ I_B = \frac{2 \times 4096^3}{6 \times 4096^2} = \frac{4096}{3} \approx 1365.3 \text{ FLOP/Byte} \]

      - Attainable performance: since \( 1365.3 \text{ FLOP/Byte} \gg I^* = 100 \text{ FLOP/Byte} \), we are well past the knee in the compute-bound region, so \( P_{\text{attainable}} = 100 \text{ TFLOPS} \).<br />

      <strong>The key difference</strong>: the same weight is shared by 4096 tokens, so one HBM read is amortized across the whole batch and utilization climbs from 1% all the way to the theoretical peak.

    </li>

  </ol>

</section>

<div class="viz" data-viz="roofline"></div>

<h3>3. The classic 6N derivation: rigorous proof from one Transformer layer to 6N FLOPs/token for the whole network</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know the bottleneck can be compute or bandwidth.
  <strong>What this section adds:</strong> rigorously prove the statement "each token needs 6N floating-point operations."
  <strong>How to read it:</strong> this is one of the formulas in the course most worth deriving by hand. First look at the itemized table (projections 6d², output 2d², MLP 16d²), then follow the derivation.
</p>

<section class="blk blk-m">

  <h4><span class="ic">∑</span>Setup and standard one-layer Transformer block structure</h4>

  <p>

    Let a standard Transformer block have hidden dimension \( d \), attention head count \( h \), per-head dimension \( d_k = d/h \), and MLP intermediate feed-forward dimension expanded to \( d_{\text{ff}} = 4d \).

    Below, all computation is attributed to <strong>one token</strong> (input is a row vector \( x \in \mathbb{R}^{1 \times d} \)):

  </p>

  <table class="tbl small">

    <thead><tr><th>Submodule</th><th>Operation and matrix dimensions</th><th>Parameter count</th><th>Forward GEMM FLOPs per token</th></tr></thead>

    <tbody>

      <tr><td>MHA attention</td><td>\( Q, K, V \) three linear projections: \( W_Q, W_K, W_V \in \mathbb{R}^{d \times d} \)</td><td>\( 3d^2 \)</td><td>\( 3 \times (2 \cdot 1 \cdot d \cdot d) = 6d^2 \) FLOPs</td></tr>

      <tr><td>MHA attention</td><td>Attention output linear projection: \( W_O \in \mathbb{R}^{d \times d} \)</td><td>\( d^2 \)</td><td>\( 2 \cdot 1 \cdot d \cdot d = 2d^2 \) FLOPs</td></tr>

      <tr><td>MLP feed-forward</td><td>Layer 1 up-projection: \( W_1 \in \mathbb{R}^{d \times 4d} \)</td><td>\( 4d^2 \)</td><td>\( 2 \cdot 1 \cdot d \cdot 4d = 8d^2 \) FLOPs</td></tr>

      <tr><td>MLP feed-forward</td><td>Layer 2 down-projection: \( W_2 \in \mathbb{R}^{4d \times d} \)</td><td>\( 4d^2 \)</td><td>\( 2 \cdot 1 \cdot 4d \cdot d = 8d^2 \) FLOPs</td></tr>

      <tr><td><strong>One-layer total</strong></td><td><strong>Sum of all dense weight matrix multiplies</strong></td><td><strong>\( N_{\text{layer}} = 12d^2 \)</strong></td><td><strong>\( \text{FLOPs}_{\text{fwd}} = 24d^2 = 2 N_{\text{layer}} \)</strong></td></tr>

    </tbody>

  </table>

</section>



<section class="blk blk-tip">

  <h4><span class="ic">✓</span>Small-number scratchpad (Scratchpad 2: set \( d=2 \))</h4>

  <p>Plug the tiniest numbers into scratch paper to verify the algebraic identity: take hidden dimension \( d = 2 \), MLP expansion \( d_{\text{ff}} = 4 \times 2 = 8 \). Input single-token vector \( x \in \mathbb{R}^{1 \times 2} \).</p>

  <ol>

    <li>One-layer parameter count: \( N_{\text{layer}} = 12 \cdot 2^2 = 48 \) parameters.</li>

    <li>Forward multiplication item by item:

      <br />- 3 projections \( x W_Q, x W_K, x W_V \): each is \( (1 \times 2) \times (2 \times 2) \), so \( 2 \cdot 1 \cdot 2 \cdot 2 = 8 \text{ FLOPs} \), and 3 of them total \( 24 \text{ FLOPs} \).

      <br />- Output projection \( \text{context} \times W_O \): \( (1 \times 2) \times (2 \times 2) \), so \( 8 \text{ FLOPs} \). The attention part totals \( 32 \text{ FLOPs} \).

      <br />- MLP up-projection \( x W_1 \): \( (1 \times 2) \times (2 \times 8) \), so \( 2 \cdot 1 \cdot 2 \cdot 8 = 32 \text{ FLOPs} \).

      <br />- MLP down-projection \( h W_2 \): \( (1 \times 8) \times (8 \times 2) \), so \( 2 \cdot 1 \cdot 8 \cdot 2 = 32 \text{ FLOPs} \). The MLP part totals \( 64 \text{ FLOPs} \).

    </li>

    <li>Total forward FLOPs: \( \text{FLOPs}_{\text{fwd}} = 32 + 64 = 96 \text{ FLOPs} \).</li>

    <li>Check the ratio:

      \[ \frac{\text{FLOPs}_{\text{fwd}}}{N_{\text{layer}}} = \frac{96}{48} = 2 \]

      <strong>Verified</strong>: the forward pass consumes exactly \( 2N \) FLOPs per token.

    </li>

  </ol>

</section>



<section class="blk blk-tip">

  <h4><span class="ic">✓</span>Warm up with a scalar first: why backward is exactly twice forward</h4>

  <p>Forget matrices and look at \(y = x\,w\). Forward does one multiply; backward receives the upstream gradient \(g\) and must compute two things: \(\partial\mathcal{L}/\partial x = g\,w\) and \(\partial\mathcal{L}/\partial w = x\,g\) — two multiplies.</p>

  <p>One versus two — that is the whole intuition behind 2N versus 4N. The matrix version just swaps each scalar multiply for a GEMM (\(GW^T\) propagates the gradient, \(X^TG\) computes the weight gradient). LLM payoff: the 6 in the 6N theorem is \(6 = 2 + 4\), and the MFU ledger multiplies throughput by exactly that 6.</p>

</section>



<section class="blk blk-m">

  <h4><span class="ic">∑</span>Why backpropagation is strictly \( 4N \) FLOPs — a rigorous matrix-calculus proof</h4>

  <p>Many people intuitively assume backward should be symmetric with forward, hence 2N. Let us derive it with the standard multivariate chain rule:</p>

  <p>Consider the forward computation of a generic fully connected layer:</p>

  \[ Y = X W \]

  <p>where input activation matrix \( X \in \mathbb{R}^{B \times d_{\text{in}}} \), parameter weight \( W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}} \), output feature \( Y \in \mathbb{R}^{B \times d_{\text{out}}} \). The layer has \( N_{\text{param}} = d_{\text{in}} d_{\text{out}} \) parameters.</p>

  <p><strong>Forward compute</strong>: one matrix multiply, consuming \( 2 \cdot B \cdot d_{\text{in}} \cdot d_{\text{out}} = 2 B N_{\text{param}} \) FLOPs.</p>

  <p>During backpropagation, with scalar loss \( \mathcal{L} \), the backward pass receives the upstream gradient tensor from the layer above:</p>

  \[ G = \frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{B \times d_{\text{out}}} \]

  <p>To keep propagating gradients to earlier layers and simultaneously compute the weight update, the computation graph must perform <strong>two independent matrix multiplications</strong>:</p>

  <ol>

    <li><strong>Step 1: gradient with respect to input activations (to propagate further back)</strong><br />

      Matrix differential gives:

      \[ \frac{\partial \mathcal{L}}{\partial X} = G W^T \]

      Dimension check: \( (B \times d_{\text{out}}) \times (d_{\text{out}} \times d_{\text{in}}) \rightarrow (B \times d_{\text{in}}) \).<br />

      FLOPs:

      \[ \text{FLOPs}_{\text{grad\_input}} = 2 \cdot B \cdot d_{\text{out}} \cdot d_{\text{in}} = 2 B N_{\text{param}} \]

    </li>

    <li><strong>Step 2: gradient with respect to the weight matrix (for the optimizer to update weights)</strong><br />

      Similarly from matrix differential:

      \[ \frac{\partial \mathcal{L}}{\partial W} = X^T G \]

      Dimension check: \( (d_{\text{in}} \times B) \times (B \times d_{\text{out}}) \rightarrow (d_{\text{in}} \times d_{\text{out}}) \).<br />

      FLOPs:

      \[ \text{FLOPs}_{\text{grad\_weight}} = 2 \cdot d_{\text{in}} \cdot B \cdot d_{\text{out}} = 2 B N_{\text{param}} \]

    </li>

  </ol>

  <p><strong>Backward total</strong>:</p>

  \[ \text{FLOPs}_{\text{bwd}} = \text{FLOPs}_{\text{grad\_input}} + \text{FLOPs}_{\text{grad\_weight}} = 2 B N_{\text{param}} + 2 B N_{\text{param}} = 4 B N_{\text{param}} \]

  <p>For a single token (\( B=1 \)), backward compute is <strong>exactly \( 4N \) FLOPs</strong>.</p>

  <p><strong>Total training compute per token (forward + backward)</strong>:</p>

  \[ \text{FLOPs}_{\text{train}} = \text{FLOPs}_{\text{fwd}} + \text{FLOPs}_{\text{bwd}} = 2N + 4N = 6N \quad (\text{FLOPs/token}) \]

  <p>So a Transformer with \( N \) parameters trained on \( D \) tokens consumes total floating-point operations:</p>

  \[ \text{Total FLOPs} = 6 \cdot N \cdot D \]

  <p class="small">

    Note: (1) turning on activation recomputation (activation checkpointing / gradient checkpointing) trades VRAM for compute: the forward pass must be rerun during backward, so total compute becomes \( 2N + 2N + 4N = 8N \) FLOPs/token.<br />

    (2) Attention's \( Q K^T \) and \( A V \) depend on sequence length \( T \) and layer count \( L \), costing \( 4LTd \) per token amortized. When hidden dimension \( d \gg T \), this is usually under 5%–8% of total network compute, and Kaplan / Chinchilla scaling-law derivations treat it as a secondary term, leaving the rigorous \( 6N \) as the dominant one.<br />

    (3) Long-context warning: the 5%–8% in (2) only holds when \( T \ll d \). In general compare at the scale of \(\max(T,\,d)\) — when \( T \) catches up to or exceeds \( d \) (say \( T = 131072 \), \( d = 4096 \) for a 128k context), the attention term is no longer secondary and must be accounted for exactly; you cannot just apply \( 6N \).

  </p>

</section>



<h3>4. MFU in practice: hand-computing utilization for 8×A100 training a 7B model</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you now know where 6N comes from.
  <strong>What this section adds:</strong> match the paper formula against real throughput and compute MFU.
  <strong>How to read it:</strong> just follow the one division for 8×A100 (24,000 tok/s × 6N ÷ peak compute); remember the takeaway: 40% is already good.
</p>

<section class="blk blk-m">

  <h4><span class="ic">∑</span>Setup and formula</h4>

  <p>Model FLOPs Utilization (MFU) is the model's effective compute rate divided by the hardware's theoretical dense peak:</p>

  \[ \text{MFU} = \frac{\text{Effective FLOP/s}}{\text{Total Hardware Peak FLOPS}} = \frac{\text{Throughput (tokens/s)} \times 6N}{\sum_{i=1}^M P_{\text{peak}}^{(i)}} \]

  <p>where \( N \) is parameter count, \( \text{Throughput} \) is the cluster's measured end-to-end throughput (tokens/s), and the denominator sums the theoretical half-precision dense peak of every accelerator.</p>

</section>



<section class="blk blk-tip">

  <h4><span class="ic">✓</span>8×A100 training a 7B: step by step</h4>

  <p>First write the production cluster's specs on scratch paper:</p>

  <ol>

    <li><strong>Hardware</strong>: one node with 8 NVIDIA A100-SXM4-80GB.<br />

      One A100's BF16/FP16 Tensor Core dense (non-sparse) peak is \( 312 \text{ TFLOPS} = 3.12 \times 10^{14} \text{ FLOP/s} \).<br />

      Total theoretical peak of the 8-card node:

      \[ P_{\text{total}} = 8 \times (312 \times 10^{12} \text{ FLOP/s}) = 2.496 \times 10^{15} \text{ FLOP/s} = 2496 \text{ TFLOPS} \]

    </li>

    <li><strong>Model and measured throughput</strong>:<br />

      Training a 7B dense model, \( N = 7 \times 10^9 \).<br />

      Measured stable end-to-end training throughput is \( \text{Throughput} = 24,000 \text{ tokens/s} \) (about 3,000 tokens/s per card).

    </li>

    <li><strong>Step 1: compute effective FLOP/s of the cluster</strong><br />

      From the 6N theorem:

      \[ \text{Effective FLOP/s} = 24,000 \text{ tokens/s} \times (6 \times 7 \times 10^9 \text{ FLOP/token}) \]

      \[ = 24,000 \times 4.2 \times 10^{10} = 1.008 \times 10^{15} \text{ FLOP/s} = 1008 \text{ TFLOPS} \]

    </li>

    <li><strong>Step 2: compute MFU</strong><br />

      \[ \text{MFU} = \frac{1.008 \times 10^{15} \text{ FLOP/s}}{2.496 \times 10^{15} \text{ FLOP/s}} = \frac{1008}{2496} \approx 0.403846 \implies 40.38\% \]

    </li>

  </ol>

  <p><strong>What counts as good</strong>:</p>

  <table class="tbl small">

    <thead><tr><th>MFU level</th><th>Typical range</th><th>Engineering diagnosis</th></tr></thead>

    <tbody>

      <tr><td>Low</td><td>\( < 30\% \)</td><td>Memory bottleneck unresolved (e.g. no FlashAttention), batch too small to fill GEMM, or stuck on data loading and communication</td></tr>

      <tr><td>Healthy</td><td>\( 35\% \sim 48\% \)</td><td>Common range for well-tuned Megatron-LM, DeepSpeed, or JAX; compute and communication overlap nicely</td></tr>

      <tr><td>Ceiling</td><td>\( > 50\% \)</td><td>Fully async pipelines hide communication completely, deep kernel fusion; beyond this you are squeezing microarchitectural details</td></tr>

    </tbody>

  </table>

</section>



<section class="blk blk-tip">

  <h4><span class="ic">✓</span>Back to your own project: how to transfer this later</h4>

  <p>

    Tasks like Checkpoint 5/6 need "pairwise song adaptation" and "statistics of pairing failure modes" — essentially <strong>feature engineering plus statistics</strong>,

    which does not eat compute; experiments like Checkpoint 7 run fine on CPU (250 samples, 4 features).

    <em>In other words: for projects like crossfade, the bottleneck is usually not compute, but model design, evaluation protocol, and organizing listening tests.</em>

    Saving compute for data labeling and more rounds of listening tests is a better deal than training one more big model.

  </p>

</section>



<div class="quiz">

  <div class="qlabel">Self-test · 1</div>

  <p class="q">On the scratchpad card (peak 100 TFLOPS, bandwidth 1000 GB/s), what are the arithmetic intensity and bottleneck type for a single token multiplying a \(4096 \times 4096\) FP16 weight matrix?</p>

  <ul class="opts">

    <li>About 1365 FLOP/Byte, in the compute-bound region</li>

    <li data-ok>About 1 FLOP/Byte, far below the knee \(I^* = 100 \text{ FLOP/Byte}\), in the memory-bound region</li>

    <li>Exactly 100 FLOP/Byte, right at the knee</li>

    <li>About 0.5 FLOP/Byte, meaning insufficient VRAM capacity</li>

  </ul>

  <p class="why">

    A single token does \(2 \times 4096^2\) FLOPs but must pull the entire \(4096^2 \times 2\)-byte weight from HBM, so the ratio is exactly 1 FLOP/Byte.

    The knee is \(I^* = 10^{14} / 10^{12} = 100 \text{ FLOP/Byte}\); 1 is far below 100, so the compute cores can only reach 1 TFLOPS — 1% utilization.

  </p>

</div>



<div class="quiz">

  <div class="qlabel">Self-test · 2</div>

  <p class="q">With the same \(4096 \times 4096\) weight layer, why does attainable performance jump from 1 TFLOPS back to 100 TFLOPS when the input changes from 1 token to 4096 tokens?</p>

  <ul class="opts">

    <li>Because the weight shrinks, reducing memory traffic</li>

    <li data-ok>Because the weight is read once and reused by 4096 tokens, traffic is about \(3 \times 4096^2 \times 2\) bytes, arithmetic intensity rises to about 1365.3 FLOP/Byte, crossing the knee into the compute-bound region</li>

    <li>Because the GPU automatically boosts core clock speed</li>

    <li>Because Softmax FLOPs dominate</li>

  </ul>

  <p class="why">

    In the memory-bound region what matters is not how fast you compute but how much you move. This scenario's arithmetic intensity is \(I_B = \frac{2 \times 4096^3}{6 \times 4096^2} = \frac{4096}{3} \approx 1365.3 \text{ FLOP/Byte}\), far above \(I^* = 100\), so \(P_{\text{attainable}}\) is set by the 100 TFLOPS compute peak rather than memory bandwidth.

  </p>

</div>



<div class="quiz">

  <div class="qlabel">Self-test · 3</div>

  <p class="q">After enabling activation checkpointing, how many floating-point operations does each training token actually execute?</p>

  <ul class="opts">

    <li>Still \(6N\); checkpointing only saves VRAM and adds no compute</li>

    <li data-ok>\(8N\): forward \(2N\), backward \(4N\), plus a recomputed forward \(2N\), for \(2N + 2N + 4N = 8N\)</li>

    <li>\(4N\), because the forward part is negligible</li>

    <li>\(12N\), because checkpointing computes backward twice</li>

  </ul>

  <p class="why">

    Recomputation trades compute for VRAM: during backward every layer must rerun its forward once, so actual compute per token rises from \(6N\) to \(8N\). The price is extra compute time for the same batch of tokens.

  </p>

</div>



<div class="quiz">

  <div class="qlabel">Self-test · 4</div>

  <p class="q">When deriving Transformer training compute, why is backpropagation's FLOP count twice the forward pass's (forward 2N, backward 4N, total 6N)?</p>

  <ul class="opts">

    <li>Because backpropagation must compute Softmax twice</li>

    <li>Because backpropagation typically uses twice the floating-point precision of forward</li>

    <li data-ok>By the matrix-calculus chain rule, each linear layer needs only one matrix multiply in forward \( Y = X W \), but in backward must compute two independent matrix multiplies: the activation gradient \( \frac{\partial \mathcal{L}}{\partial X} = G W^T \) and the weight gradient \( \frac{\partial \mathcal{L}}{\partial W} = X^T G \)</li>

    <li>Because the Adam optimizer keeps momentum and variance copies</li>

  </ul>

  <p class="why">

    Forward computes \( Y = X W \) in one GEMM (\( 2 B N \) FLOPs). In backward you must both propagate gradients to earlier layers (compute \( G W^T \) for the activation gradient, \( 2 B N \) FLOPs) and compute the current layer's weight gradient for the optimizer (compute \( X^T G \), \( 2 B N \) FLOPs). The two GEMMs sum to exactly \( 4 B N \), strictly twice the forward.

  </p>

</div>



<div class="quiz">

  <div class="qlabel">Self-test · 5</div>

  <p class="q">A training cluster has 8 GPUs peaking at 312 TFLOPS and trains a 7B-parameter model. If measured throughput is 24,000 tokens/s, what is its MFU approximately, and what does that say?</p>

  <ul class="opts">

    <li>About 18.5%, indicating severe data-loading or network-communication blockage</li>

    <li data-ok>About 40.4%, in the efficient, healthy range for distributed large-model training (mainstream Megatron-LM tuned level)</li>

    <li>About 78.2%, near supercomputer utilization limits</li>

    <li>About 95.0%, meaning all memory and communication overhead has been eliminated</li>

  </ul>

  <p class="why">

    Effective compute rate is \( 24,000 \times 6 \times (7 \times 10^9) = 1.008 \times 10^{15} \text{ FLOP/s} = 1008 \text{ TFLOPS} \); total hardware peak is \( 8 \times 312 = 2496 \text{ TFLOPS} \); so \( \text{MFU} = \frac{1008}{2496} \approx 40.38\% \). In large-model training engineering, 35%–48% MFU is the standard healthy level showing good overlap of compute and communication.

  </p>

</div>



<div class="acc" data-t="Deep dive: keep your compute ledger as a reproducible table" data-badge="Engineering">

  <div class="acc-body">

    <p>Record these three lines for every training run (swap in your own card model and count):</p>

<table class="tbl">
  <thead>
    <tr><th>Item</th><th>How to get it</th><th>What it tells you</th></tr>
  </thead>
  <tbody>
    <tr><td><code>P_peak</code>: theoretical compute peak</td><td>Check model specs (e.g. A100 BF16 dense peak 312 TFLOPS), then multiply by card count</td><td>The MFU denominator — this run's compute ceiling</td></tr>
    <tr><td><code>B_mem</code>: memory bandwidth</td><td>Check model specs, convert to GB/s</td><td>Compute the knee \( I^* = P_{\text{peak}} / B_{\text{mem}} \) to see whether an operator is bandwidth- or compute-bound</td></tr>
    <tr><td><code>Throughput</code>: measured throughput</td><td>tokens/s from the training log</td><td>Multiply by \( 6N \) for effective compute, then divide by \( P_{\text{peak}} \) for MFU</td></tr>
  </tbody>
</table>

    <p>Judgement criterion: <strong>hand these three lines to a stranger — can they reproduce the same MFU number?</strong>

    If the answer is yes, you have actually explained how much compute that training run cost.</p>

  </div>

</div>

`

});
