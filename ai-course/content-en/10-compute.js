/* content-en/10-compute.js — Module 10: Compute Scaling */

COURSE.registerEn({

  id: "m10",

  title: "Compute Scaling",

  tags: ["Industrial clusters", "Roofline", "6N FLOPs", "MFU"],

  body: String.raw`
<p class="lead">
  A single NVIDIA H100 GPU can execute nearly \(10^{15}\) half-precision operations every second—yet pretraining a 70B language model on 15 trillion tokens requires \(6 \times 70\times 10^{9} \times 15\times 10^{12} = 6.3\times 10^{24}\) floating-point operations (FLOPs).
  On one GPU running flat out at 100% peak speed, that job would take roughly <strong>200 years</strong>; spread across 4,096 H100s at 40% utilization, it finishes in about <strong>45 days</strong> (or ~23 days on 8,192 GPUs).
  Three numbers govern every training and inference budget you will ever encounter: <strong>arithmetic intensity</strong> (where the Roofline model separates memory-bound from compute-bound work), the <strong>\(6N\) rule</strong> (derived from forward and backward matrix multiplications), and <strong>Model FLOPs Utilization (MFU)</strong> (the fraction of rated peak speed a cluster actually turns into useful model math).
</p>

<h3>1. The industrial compute ladder and cluster scale</h3>
<table class="tbl">
  <thead><tr><th>Model scale</th><th>Training corpus (tokens)</th><th>Compute (\(6ND\) FLOPs)</th><th>Typical cluster hardware</th><th>Active training duration (@ ~40% MFU)</th></tr></thead>
  <tbody>
    <tr><td><strong>Llama 3 8B</strong></td><td>15.0 trillion (T)</td><td>\(7.2 \times 10^{23}\) FLOPs</td><td>1,024–2,048 H100 SXM5</td><td>about 10–21 days</td></tr>
    <tr><td><strong>Llama 3 70B</strong></td><td>15.0 trillion (T)</td><td>\(6.3 \times 10^{24}\) FLOPs</td><td>4,096–8,192 H100 SXM5</td><td>about 23–45 days</td></tr>
    <tr><td><strong>Llama 3 405B</strong></td><td>15.6 trillion (T)</td><td>\(3.8 \times 10^{25}\) FLOPs</td><td>16,384 H100 SXM5 (RoCEv2 / InfiniBand)</td><td>about 66–71 days active (38%–41% MFU; ~78 days wall-clock incl. restarts)</td></tr>
  </tbody>
</table>
<p>
  <strong>Feel the scale before touching a formula:</strong> a modern GPU is astonishingly fast, yet frontier pretraining remains a multi-month industrial expedition.
  (Sparse Mixture-of-Experts models replace \(6ND\) with \(6 N_{\text{active}} D\)—for example, DeepSeek-V3's 671B-total / 37B-active model trained on 14.8T tokens burned \(3.3 \times 10^{24}\) FLOPs and finished pretraining in 2.664M H800 GPU-hours, or ~54 days on 2,048 GPUs in FP8.)
  That chasm defines LLM systems engineering: split the job across thousands of GPUs, link them over high-speed fabrics like InfiniBand or RoCEv2 (RDMA over Converged Ethernet), and stop the memory bus from starving the math cores.
</p>

<h3>2. Hardware limits and the Roofline model: arithmetic intensity and the memory wall</h3>
<p class="bridge">
  A GPU is like a world-class chef trapped behind a narrow pantry door: its Tensor Cores multiply numbers at blistering speed (\(P_{\text{peak}}\)), while its <span class="t" data-tterm="High Bandwidth Memory (HBM)" data-d="Stacked on-package GPU memory supplying multi-TB/s bandwidth to feed Tensor Cores.">High Bandwidth Memory (HBM)</span> hauls weights across a much tighter pipe (\(B_{\text{mem}}\)).
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong><span class="t" data-tterm="Arithmetic intensity" data-d="Ratio of total floating-point operations executed to bytes transferred between HBM and compute cores, measured in FLOP/Byte.">Arithmetic intensity</span> (\(I\))</strong> is the ratio of total floating-point operations executed to total bytes moved between HBM and compute cores, measured in FLOP/Byte: \(I = \text{FLOPs} / M\).</p>
  <p><strong><span class="t" data-tterm="Roofline model" data-d="Performance bound showing attainable compute is capped by the minimum of peak compute and memory bandwidth times arithmetic intensity.">Roofline model</span></strong> states that attainable speed cannot exceed the smaller of peak compute (\(P_{\text{peak}}\)) and bandwidth-capped throughput (\(I \cdot B_{\text{mem}}\)); the crossover \(I^* = P_{\text{peak}} / B_{\text{mem}}\) is the hardware's <strong><span class="t" data-tterm="Ridge point" data-d="Critical arithmetic intensity I* = P_peak / B_mem where a workload transitions from memory-bound to compute-bound.">ridge point</span></strong> (knee).</p>
</section>

<p>
  In plain terms, arithmetic intensity asks: <em>for every byte hauled out of HBM, how much math do you squeeze out of it before discarding it?</em>
  Load 33.55 MB of weights just to multiply a single token, and your Tensor Cores spend 99% of their time idle waiting on memory. Share those exact same 33.55 MB across 4,096 tokens in a batch, and the pantry stops being the bottleneck—your cores run flat out.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Core notation and Roofline equations</h4>
  <ul>
    <li><strong>FLOPs vs. FLOP/s (FLOPS):</strong> lowercase <code>s</code> in <code>FLOPs</code> means plural operations (a count); <code>FLOP/s</code> or <code>TFLOP/s</code> is a rate (operations per second).</li>
    <li><strong>MACs and dense <span class="t" data-tterm="GEMM" data-d="General Matrix Multiply: the core dense matrix-multiplication kernel powering Transformer linear projections and Tensor Cores.">GEMM</span>:</strong> hardware executes fused multiply-accumulates \(a \leftarrow a + b \times c\) (\(1\text{ MAC} = 2\text{ FLOPs}\)). Multiplying \(A \in \mathbb{R}^{m\times k}\) by \(B \in \mathbb{R}^{k\times n}\) produces \(m\cdot n\) dot products of \(k\) MACs each (starting from \(0\), hence \(2k\) FLOPs rather than \(2k - 1\)):
      \[ \mathrm{FLOPs}_{\text{GEMM}} = 2\, m\, n\, k \]
    </li>
    <li><strong>Roofline ceiling and ridge point:</strong> with memory traffic \(M\) (bytes), peak compute \(P_{\text{peak}}\) (FLOP/s), and memory bandwidth \(B_{\text{mem}}\) (bytes/s):
      \[ I = \frac{\text{Total FLOPs}}{M}, \qquad P_{\text{attainable}} = \min\!\big(P_{\text{peak}},\; I \cdot B_{\text{mem}}\big), \qquad I^* = \frac{P_{\text{peak}}}{B_{\text{mem}}} \]
      When \(I \lt I^*\) the kernel is <strong>memory-bound</strong>; only for \(I \ge I^*\) does it enter the <strong>compute-bound</strong> ceiling.
    </li>
  </ul>
</section>
<p>
  Beyond increasing batch size, <span class="t" data-tterm="Kernel fusion" data-d="Combining consecutive GPU operations into one kernel so intermediate tensors stay in fast on-chip SRAM instead of round-tripping through HBM."><strong>kernel fusion</strong></span>—via FlashAttention, custom Triton kernels, or <code>torch.compile</code>—keeps intermediate tensors inside fast on-chip SRAM instead of writing and re-reading them from HBM. Slashing memory traffic \(M\) raises arithmetic intensity \(I\) directly without changing total FLOPs.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Small-number scratchpad (Scratchpad 1)</h4>
  <p>Invent a clean toy GPU: \(P_{\text{peak}} = 100\text{ TFLOP/s} = 10^{14}\text{ FLOP/s}\), \(B_{\text{mem}} = 1{,}000\text{ GB/s} = 10^{12}\text{ B/s}\). Its ridge point is \(I^* = 10^{14} / 10^{12} = \mathbf{100\text{ FLOP/Byte}}\).</p>
  <ol>
    <li><strong>Scenario A — Single-token decode (\(B = 1\)):</strong> multiply \(x \in \mathbb{R}^{1\times 4096}\) by FP16 weight \(W \in \mathbb{R}^{4096\times 4096}\) (\(33.55\text{ MB}\)).
      Operations \(= 2 \times 4096^2 \approx 3.355\times 10^7\text{ FLOPs}\); traffic \(M \approx 2 \times 4096^2\text{ bytes}\) (neglecting the tiny 16.4 KB input/output vectors).
      \[ I_A \approx \frac{2\times 4096^2}{2\times 4096^2} \approx \mathbf{1\text{ FLOP/Byte}} \implies P_{\text{attainable}} = \min(10^{14},\; 1\times 10^{12}) = \mathbf{1\text{ TFLOP/s}} \]
      Hardware utilization is just <strong>1%</strong>—99% of the time, Tensor Cores sit waiting for HBM.
    </li>
    <li><strong>Scenario B — Large-batch prefill / training (4,096 tokens):</strong> multiply \(X \in \mathbb{R}^{4096\times 4096}\) by \(W \in \mathbb{R}^{4096\times 4096}\).
      Operations \(= 2\times 4096^3 \approx 1.374\times 10^{11}\text{ FLOPs}\); traffic (read \(X\), read \(W\), write \(Y\)) \(= 3 \times 4096^2 \times 2 = 6\times 4096^2\text{ bytes}\).
      \[ I_B = \frac{2\times 4096^3}{6\times 4096^2} = \frac{4096}{3} \approx \mathbf{1{,}365.3\text{ FLOP/Byte}} \gg I^* = 100 \implies P_{\text{attainable}} = \mathbf{100\text{ TFLOP/s}} \]
      Sharing one HBM weight load across 4,096 tokens pushes utilization from 1% straight to the compute ceiling (for any \(d \times d\) BF16 layer, exact intensity is \(I(B) = B / (1 + 2B/d)\), which bends below \(B\) once \(B\) approaches \(d\)).
    </li>
  </ol>
</section>

<h4>Real-world accelerator Roofline reference (dense BF16 / FP16)</h4>
<table class="tbl small">
  <thead><tr><th>Accelerator</th><th>Dense BF16 peak (\(P_{\text{peak}}\))</th><th>HBM capacity &amp; bandwidth (\(B_{\text{mem}}\))</th><th>Ridge point \(I^* = P_{\text{peak}}/B_{\text{mem}}\)</th></tr></thead>
  <tbody>
    <tr><td><strong>NVIDIA A100 SXM4</strong></td><td>312 TFLOP/s</td><td>80 GB HBM2e · 2,039 GB/s</td><td><strong>153 FLOP/Byte</strong></td></tr>
    <tr><td><strong>NVIDIA H100 SXM5</strong></td><td>989 TFLOP/s (1,979 FP8)</td><td>80 GB HBM3 · 3,350 GB/s</td><td><strong>295 FLOP/Byte</strong></td></tr>
    <tr><td><strong>NVIDIA H200 SXM</strong></td><td>989 TFLOP/s (1,979 FP8)</td><td>141 GB HBM3e · 4,800 GB/s</td><td><strong>206 FLOP/Byte</strong></td></tr>
    <tr><td><strong>NVIDIA B200 SXM</strong></td><td>2,250 TFLOP/s (4,500 FP8 · 9,000 FP4)</td><td>180 GB HBM3e (192 GB GB200) · 8,000 GB/s</td><td><strong>281 FLOP/Byte</strong></td></tr>
    <tr><td><strong>AMD Instinct MI355X</strong></td><td>2,516 TFLOP/s (5,033 FP8 · 10,066 FP4)</td><td>288 GB HBM3e · 8,000 GB/s</td><td><strong>315 FLOP/Byte</strong></td></tr>
    <tr><td><strong>Google TPU v7 (Ironwood)</strong></td><td>2,307 TFLOP/s (4,614 FP8)</td><td>192 GB HBM3e · 7,380 GB/s</td><td><strong>313 FLOP/Byte</strong></td></tr>
  </tbody>
</table>
<p>
  Notice the historic trend: compute grew faster than HBM bandwidth from A100 to H100, pushing the BF16 ridge point from \(153\) up to \(295\text{ FLOP/Byte}\)—forcing inference servers to batch far more tokens just to saturate newer chips (and explaining why H200's wider 4.8 TB/s HBM3e pipe was such a big win for decode). Across NVIDIA, AMD, and Google's 2025–2026 flagships, dense BF16 ridge points converged around <strong>280–315 FLOP/Byte</strong>—with Blackwell Ultra B300 expanding HBM3e to 288 GB (13,500 TFLOP/s FP4) and early-ramp HBM4 platforms such as Vera Rubin pushing bandwidth further. Dropping weight precision from BF16 to FP8 (or FP8 to FP4) halves bytes per weight and doubles dense peak compute, doubling memory-bound decode throughput while leaving the token-batch ridge \(B^*\) roughly unchanged.
</p>

<div class="viz" data-viz="roofline"></div>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild: trading Tensor Cores for bandwidth on export-capped H800s (DeepSeek-V3, Dec 2024)</h4>
  <p>
    The Roofline model dictated how <strong>DeepSeek-V3 (Dec 2024)</strong> was written at the assembly level.
    Export-controlled <strong>NVIDIA H800</strong> GPUs cut <strong>intra-node NVLink</strong> bandwidth roughly in half compared to H100s (400 GB/s vs. 900 GB/s bidirectional), creating a severe bottleneck whenever MoE tokens had to forward between cross-node InfiniBand links and intra-node NVLink.
    DeepSeek bypassed high-level CUDA wrappers, dropped into NVIDIA's low-level <strong>PTX assembly</strong>, and dedicated <strong>20 of each GPU's 132 Streaming Multiprocessors (SMs)</strong> to cross-node InfiniBand and intra-node NVLink communication, compression, and routing.
    Sacrificing ~15% of raw compute cores kept the remaining 112 SMs compute-bound through near-complete inter-GPU All-to-All overlap—beating naive setups where all 132 SMs stalled waiting on the network.
  </p>
</section>

<h3>3. The \(6N\) derivation: from one Transformer layer to \(6ND\) FLOPs</h3>
<p class="bridge">
  Every scaling-law paper quotes the same rule: training an \(N\)-parameter Transformer on \(D\) tokens burns \(6ND\) FLOPs. It falls directly out of counting dense GEMMs (\(2mnk\)) across one forward pass (1 GEMM per linear layer) and one backward pass (2 GEMMs per linear layer)—rising to \(8N\) under full activation checkpointing.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>The \(6N\) rule</strong> counts \(2N\) FLOPs/token forward plus \(4N\) FLOPs/token backward for dense linear layers.</p>
  <p><strong><span class="t" data-tterm="Activation checkpointing" data-d="Discarding intermediate forward activations to save VRAM and recomputing them during backward, trading ~33% extra compute for much lower memory.">Activation checkpointing</span></strong> discards intermediate forward activations to save VRAM and recomputes them during backward, raising total training compute to \(2N + 2N + 4N = 8N\) FLOPs/token.</p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Forward pass: \(2N\) FLOPs per token on a standard block</h4>
  <p>For a classic Transformer block with hidden width \(d\), \(h\) attention heads of width \(d_k = d/h\), and MLP expansion \(d_{\text{ff}} = 4d\), attribute forward GEMMs to one token row vector \(x \in \mathbb{R}^{1\times d}\):</p>
  <table class="tbl small">
    <thead><tr><th>Submodule</th><th>Weight matrices</th><th>Parameters</th><th>Forward GEMM FLOPs / token</th></tr></thead>
    <tbody>
      <tr><td>Attention projections</td><td>\(W_Q, W_K, W_V \in \mathbb{R}^{d\times d}\)</td><td>\(3d^2\)</td><td>\(3 \times 2d^2 = 6d^2\)</td></tr>
      <tr><td>Attention output</td><td>\(W_O \in \mathbb{R}^{d\times d}\)</td><td>\(d^2\)</td><td>\(2d^2\)</td></tr>
      <tr><td>MLP up &amp; down</td><td>\(W_1 \in \mathbb{R}^{d\times 4d},\; W_2 \in \mathbb{R}^{4d\times d}\)</td><td>\(8d^2\)</td><td>\(8d^2 + 8d^2 = 16d^2\)</td></tr>
      <tr><td><strong>One-layer total</strong></td><td><strong>All dense linear layers</strong></td><td><strong>\(N_{\text{layer}} = 12d^2\)</strong></td><td><strong>\(24d^2 = 2 N_{\text{layer}}\)</strong></td></tr>
    </tbody>
  </table>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Tiny-number check (Scratchpad 2: \(d = 2,\; d_{\text{ff}} = 8\))</h4>
  <p>Here \(N_{\text{layer}} = 12 \times 2^2 = 48\) parameters. Counting each forward multiply for \(x \in \mathbb{R}^{1\times 2}\): \(W_Q, W_K, W_V\) take \(3 \times (2\cdot 1\cdot 2\cdot 2) = 24\) FLOPs; \(W_O\) takes \(8\) FLOPs; \(x W_1\) takes \(2\cdot 1\cdot 2\cdot 8 = 32\) FLOPs; and \(u W_2\) (where \(u \in \mathbb{R}^{1\times 8}\) is the MLP hidden vector) takes \(2\cdot 1\cdot 8\cdot 2 = 32\) FLOPs. Total \(= 24 + 8 + 32 + 32 = 96 = \mathbf{2 \times 48}\) FLOPs.</p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Scalar warmup: why backward is twice forward</h4>
  <p>Drop matrices and look at \(y = x\,w\). Forward runs <strong>1 multiply</strong>. Backward receives upstream gradient \(g = \partial\mathcal{L}/\partial y\) and must compute <strong>2 multiplies</strong>: \(\partial\mathcal{L}/\partial x = g\,w\) (to pass backward) and \(\partial\mathcal{L}/\partial w = x\,g\) (to update \(w\)). One vs. two is the entire reason \(6 = 2 + 4\).</p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Element-by-element proof that backward costs \(4N\) FLOPs</h4>
  <p>For any linear layer \(Y = X W\) with \(X \in \mathbb{R}^{B\times d_{\text{in}}}\), \(W \in \mathbb{R}^{d_{\text{in}}\times d_{\text{out}}}\) (\(N_{\text{param}} = d_{\text{in}} d_{\text{out}}\)), and upstream gradient \(G = \partial\mathcal{L}/\partial Y \in \mathbb{R}^{B\times d_{\text{out}}}\), each entry is \(Y_{ik} = \sum_j X_{ij} W_{jk}\). Applying the ordinary chain rule component by component:</p>
  <ol>
    <li><strong>Input gradient (propagated to earlier layers):</strong>
      \[ \frac{\partial \mathcal{L}}{\partial X_{ij}} = \sum_{k} \frac{\partial \mathcal{L}}{\partial Y_{ik}}\frac{\partial Y_{ik}}{\partial X_{ij}} = \sum_{k} G_{ik} W_{jk} = (G W^\top)_{ij} \quad\Longrightarrow\quad \mathrm{FLOPs} = 2 B d_{\text{out}} d_{\text{in}} = 2 B N_{\text{param}} \]
    </li>
    <li><strong>Weight gradient (used by the optimizer):</strong>
      \[ \frac{\partial \mathcal{L}}{\partial W_{jk}} = \sum_{i} \frac{\partial \mathcal{L}}{\partial Y_{ik}}\frac{\partial Y_{ik}}{\partial W_{jk}} = \sum_{i} X_{ij} G_{ik} = (X^\top G)_{jk} \quad\Longrightarrow\quad \mathrm{FLOPs} = 2 d_{\text{in}} B d_{\text{out}} = 2 B N_{\text{param}} \]
    </li>
  </ol>
  <p>Summing forward (\(2 B N_{\text{param}}\)) and both backward GEMMs (\(4 B N_{\text{param}}\)) across all \(L\) layers gives \(6N\) FLOPs per token—or \(\mathbf{6ND}\) across \(D\) tokens. The same \(6N\) rule holds identically for GQA and three-matrix SwiGLU dense layers (for any \(d_{\text{ff}}\), since elementwise gating is \(O(d_{\text{ff}})\)), and becomes \(6 N_{\text{active}} D\) for sparse MoE. (Input embedding lookup \(W_E\) costs 0 FLOPs, while the output head \(W_{\text{out}}\) adds \(6 N_{\text{head}}\), which Chinchilla includes and Kaplan excludes.)</p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Long-context attention caveat: when \(6N\) is no longer enough</h4>
  <p>
    Parameter-free attention dot products (\(Q K^\top\) and \(A V\), where \(A = \operatorname{softmax}(QK^\top/\sqrt{d_k})\)) across \(h\) heads of width \(d_k = d/h\) add \(4 L T d\) FLOPs/token in the <em>forward</em> pass (\(2 L T d\) causal)—and roughly \(3\times\) that, or <strong>\(12 L T d\) full (\(6 L T d\) causal)</strong>, across forward + backward training. Dividing by linear-layer compute \(6N = 72 L d^2\) gives \(\frac{T}{6d}\) full (\(\frac{T}{12d}\) causal): ~4.2% causal (~8.3% full) at \(T = d/2\) (e.g., \(T = 2048, d = 4096\)), but exceeding 130%–265% causal at 64K–128K contexts.
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild: Silent Data Corruption (SDC) across \(10^{25}\)-FLOP runs (Meta &amp; Google, 2024–2025)</h4>
  <p>
    At \(10^{25}\) FLOPs across tens of thousands of chips, hardware stops failing cleanly. Crashing GPUs are easy to spot; far nastier is <strong>Silent Data Corruption (SDC)</strong>, where a degraded chip keeps running with zero errors while quietly flipping bits inside matrix multiplies. One silently lying GPU out of 16,000 can poison shared gradients and trigger sudden loss spikes days into a run. In 2024–2025, Meta and Google both used background diagnostic sweeps and deterministic checksums to quarantine sick chips before they ruined weeks of compute.
  </p>
</section>

<h3>4. MFU in practice: auditing an 8×A100 training run</h3>
<p class="bridge">
  Datasheets advertise glossy peak TFLOP/s, yet a cluster stalling on data loading or All-Reduce barriers (where GPUs synchronize and average gradients) burns megawatts without moving the loss curve.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definitions</h4>
  <p><strong><span class="t" data-tterm="Model FLOPs Utilization (MFU)" data-d="Ratio of observed useful model compute (6N per token) to cluster theoretical dense peak at the training precision, excluding activation-checkpointing recomputation.">Model FLOPs Utilization (MFU)</span></strong> is the ratio of observed useful model compute (\(\text{tokens/s} \times 6N\)) to the cluster's theoretical dense peak FLOP/s at the training precision (BF16 peak for BF16 runs, FP8 peak for FP8 runs—never sparse peaks), excluding activation-checkpointing recomputation.</p>
  <p><strong><span class="t" data-tterm="Hardware FLOPs Utilization (HFU)" data-d="Ratio of all executed hardware FLOPs—including activation-checkpointing recomputation (8N per token)—to theoretical dense peak.">Hardware FLOPs Utilization (HFU)</span></strong> counts all executed FLOPs including recomputation (\(8N\) under full checkpointing, so \(\text{HFU} \approx \frac{4}{3}\text{MFU}\)).</p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>MFU formula across \(K\) accelerators</h4>
  \[ \mathrm{MFU} = \frac{\text{Effective FLOP/s}}{P_{\text{total}}} = \frac{\text{Throughput (tokens/s)} \times 6N}{\sum_{i=1}^{K} P_{\text{peak}}^{(i)}} \]
  <p>where \(K\) is the number of accelerators, \(P_{\text{peak}}^{(i)}\) is each chip's dense peak at the training precision, and \(N\) denotes active parameters \(N_{\text{active}}\) for sparse MoE models.</p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Worked example: 8×A100 training a 7B model</h4>
  <ol>
    <li><strong>Cluster peak:</strong> 8 NVIDIA A100 SXM4 GPUs, each rated at \(312\text{ TFLOP/s}\) dense BF16: \(P_{\text{total}} = 8 \times 312 = \mathbf{2{,}496\text{ TFLOP/s}}\).</li>
    <li><strong>Measured throughput:</strong> dense \(N = 7\times 10^9\) model running at \(24{,}000\text{ tokens/s}\) (\(3{,}000\text{ tokens/s}\) per GPU).</li>
    <li><strong>Effective compute &amp; MFU:</strong>
      \[ \text{Effective FLOP/s} = 24{,}000 \times 6 \times (7\times 10^9) = \mathbf{1{,}008\text{ TFLOP/s}} \implies \mathrm{MFU} = \frac{1{,}008}{2{,}496} \approx \mathbf{40.38\%} \]
    </li>
  </ol>
</section>
<table class="tbl small">
  <thead><tr><th>Band</th><th>Range</th><th>Engineering diagnosis</th></tr></thead>
  <tbody>
    <tr><td>Low</td><td>\(\lt 30\%\)</td><td>Unresolved memory bottleneck (e.g., missing FlashAttention), tiny micro-batch, or data/network stalls</td></tr>
    <tr><td>Healthy</td><td>\(30\%\text{–}50\%\) (typical \(35\%\text{–}48\%\))</td><td>Well-tuned Megatron-LM, FSDP, or JAX run with good compute–communication overlap</td></tr>
    <tr><td>Ceiling</td><td>\(\gt 50\%\)</td><td>Deep kernel fusion and async overlap (above 60%, verify \(N_{\text{active}}\), GPU count, and precision match first)</td></tr>
  </tbody>
</table>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild: megawatt power swings and thermal stragglers in 100k-GPU clusters (2024–2025)</h4>
  <p>
    Why do datasheets promise ~1,000 TFLOP/s while frontier clusters settle near <strong>38%–45% MFU</strong>?
    Beyond memory and network overhead, 100,000-GPU clusters hit raw physics. In synchronous training, tens of thousands of GPUs hit an All-Reduce barrier in lockstep, swinging data-center halls by <strong>tens of megawatts in milliseconds</strong> and requiring grid-level power conditioning. Meanwhile, cooling hot spots throttle a few GPUs; because synchronous steps wait for the slowest chip, a handful of stragglers drag down fleet-wide MFU.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>When you do not need a GPU cluster</h4>
  <p>
    Knowing how to budget \(10^{25}\)-FLOP runs also teaches you when <em>not</em> to reach for a cluster. Classic tabular pipelines finish in seconds on a laptop CPU, and RAG or single-GPU QLoRA adaptation solves most domain tasks at a tiny fraction of pretraining cost. <em>Compute is only the bottleneck once your data, labels, and evaluation protocol are rock-solid.</em>
  </p>
</section>

<div class="acc" data-t="Keep a 3-line reproducible compute ledger" data-badge="Engineering">
  <div class="acc-body">
    <p>Record these three numbers for every training run:</p>
    <table class="tbl small">
      <thead><tr><th>Item</th><th>How to obtain it</th><th>What it pins down</th></tr></thead>
      <tbody>
        <tr><td>\(P_{\text{total}}\) (cluster peak)</td><td>Dense peak at training precision (e.g., 312 TFLOP/s BF16 on A100) \(\times K\) GPUs</td><td>The exact MFU denominator</td></tr>
        <tr><td>\(B_{\text{mem}}\) (HBM bandwidth)</td><td>Per-GPU spec in TB/s (\(1\text{ TB/s} = 1{,}000\text{ GB/s}\))</td><td>Ridge point \(I^* = P_{\text{peak}}\text{ (TFLOP/s)} / B_{\text{mem}}\text{ (TB/s)}\)</td></tr>
        <tr><td>Throughput &amp; \(N_{\text{active}}\)</td><td>End-to-end cluster <code>tokens/s</code> and active parameters</td><td>\(\text{Throughput} \times 6 N_{\text{active}} / P_{\text{total}} = \text{MFU}\)</td></tr>
      </tbody>
    </table>
    <p><strong>Judgment test:</strong> hand those three lines to a stranger—if they can reproduce your exact MFU on a calculator, your compute report is rigorous.</p>
  </div>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">On an NVIDIA H200 SXM (\(P_{\text{peak}} = 989\text{ TFLOP/s}\), \(B_{\text{mem}} = 4{,}800\text{ GB/s}\)), single-token BF16 decode (\(B = 1\)) through a \(4096\times 4096\) layer has arithmetic intensity \(I \approx 1\text{ FLOP/Byte}\). Its attainable compute speed is closest to:</p>
  <ul class="opts">
    <li>2.06 TFLOP/s (~0.21% utilization)</li>
    <li data-ok>4.80 TFLOP/s (~0.49% utilization)</li>
    <li>206 TFLOP/s (~20.8% utilization)</li>
    <li>495 TFLOP/s (~50.0% utilization)</li>
  </ul>
  <p class="why">
    H200's ridge point is \(I^* = 989 / 4.80 \approx 206\text{ FLOP/Byte}\). At \(I \approx 1 \ll 206\) (neglecting tiny input/output vectors), the kernel is deeply memory-bound: \(P_{\text{attainable}} = I \cdot B_{\text{mem}} \approx 1 \times 4.80\text{ TB/s} = \mathbf{4.80\text{ TFLOP/s}}\), or just \(4.80/989 \approx 0.49\%\) of peak compute.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">On an accelerator rated at \(P_{\text{peak}} = 600\text{ TFLOP/s}\) dense BF16 and \(B_{\text{mem}} = 2{,}400\text{ GB/s}\), roughly how many tokens \(B\) must share one BF16 weight load (\(I \approx B\text{ FLOP/Byte}\)) to reach its compute-bound ridge point \(I^*\)?</p>
  <ul class="opts">
    <li>125 tokens</li>
    <li>200 tokens</li>
    <li data-ok>250 tokens</li>
    <li>600 tokens</li>
  </ul>
  <p class="why">
    The ridge point is \(I^* = P_{\text{peak}} / B_{\text{mem}} = (600\times 10^{12}) / (2.4\times 10^{12}) = \mathbf{250\text{ FLOP/Byte}}\). Since a BF16 weight read amortized over \(B\) tokens yields \(I \approx B\text{ FLOP/Byte}\), roughly 250 tokens must share each weight load to saturate dense Tensor Cores. (Dropping to FP8 halves weight bytes and doubles peak compute, keeping the token-batch ridge near 250 while doubling decode speed.)
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">After enabling full activation checkpointing (recomputing every layer's forward pass during backward), how many FLOPs does each training token execute?</p>
  <ul class="opts">
    <li>\(2N\) FLOPs/token</li>
    <li>\(4N\) FLOPs/token</li>
    <li>\(6N\) FLOPs/token</li>
    <li data-ok>\(8N\) FLOPs/token</li>
  </ul>
  <p class="why">
    Standard training executes \(2N\) forward \(+\; 4N\) backward \(= 6N\) FLOPs/token. Full activation checkpointing reruns the forward pass (\(2N\)) during backpropagation to reconstruct discarded activations, bringing executed compute to \(2N + 2N + 4N = \mathbf{8N}\) FLOPs/token (so \(\text{HFU} = \frac{4}{3}\text{MFU}\), while MFU still counts only the \(6N\) useful model math).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Why does backpropagation require \(4N\) FLOPs per token while the forward pass requires only \(2N\) FLOPs per token?</p>
  <ul class="opts">
    <li data-ok>Each linear layer runs two backward GEMMs: one for input gradients and one for weights</li>
    <li>Backpropagation evaluates every Softmax and RMSNorm layer twice across every block</li>
    <li>Backpropagation promotes every linear matrix multiply from BF16 into full FP32 math</li>
    <li>AdamW first- and second-moment updates execute two extra matrix multiplies per token</li>
  </ul>
  <p class="why">
    Forward \(Y = XW\) takes one GEMM (\(2BN\) FLOPs). Backward requires two equal-sized GEMMs per linear layer—\(GW^\top\) to propagate input gradients earlier and \(X^\top G\) to compute weight gradients—summing to \(4BN\) FLOPs.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">A 16-GPU H100 cluster (\(989\text{ TFLOP/s}\) dense BF16 peak each) trains a dense \(13\text{B}\)-parameter model at \(90{,}000\text{ tokens/s}\). What is the cluster's MFU?</p>
  <ul class="opts">
    <li>22.2%</li>
    <li data-ok>44.4%</li>
    <li>59.2%</li>
    <li>88.7%</li>
  </ul>
  <p class="why">
    Effective model compute is \(90{,}000 \times 6 \times (13\times 10^9) = 7.02\times 10^{15}\text{ FLOP/s} = 7{,}020\text{ TFLOP/s}\). Total cluster peak is \(16 \times 989 = 15{,}824\text{ TFLOP/s}\). Therefore \(\mathrm{MFU} = 7{,}020 / 15{,}824 \approx \mathbf{44.4\%}\)—right in the healthy 35%–48% sweet spot (59.2% is the \(8N\) HFU trap if activation checkpointing is mistakenly counted in MFU).
  </p>
</div>
`

});
