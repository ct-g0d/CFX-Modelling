/* content-en/06-parallelism.js — Module 06: Parallel and distributed training */

COURSE.registerEn({

  id: "m6",

  title: "Parallel Training",

  tags: ["Training", "Systems", "Distributed"],

  body: String.raw`
<p class="lead">
  Full-parameter AdamW training of a 7B model requires <strong>112 GB of VRAM</strong> just for static state (16 bytes × 7B: bf16 weights, bf16 gradients, fp32 master weights, and fp32 moments)—overflowing an 80 GB A100 before a single activation arrives.
  Scaling beyond one GPU forces you to slice data, optimizer states, weight matrices, layers, or token sequences across a cluster. This module derives the exact memory and communication algebra behind every parallelism dimension, proves why Megatron-LM needs only one All-Reduce per MLP block, shows how modern compilers express sharding declaratively as a tensor type, and explains Ring Attention for 128K+ contexts.
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Why adding GPUs can actually slow you down</h4>
  <p>
    Picture 8 H100 GPUs inside one server linked by <strong>450 GB/s one-way (900 GB/s bidirectional) NVLink</strong>, and 8 such servers connected across the rack over <strong>50 GB/s one-way (100 GB/s bidirectional) NDR InfiniBand</strong>—a <strong>9× bandwidth cliff</strong> plus orders-of-magnitude higher latency. On Blackwell GB200 NVL72 racks, NVLink 5 doubles per-GPU bandwidth to <strong>900 GB/s one-way (1.8 TB/s bidirectional)</strong> across 72 GPUs while 800G XDR InfiniBand / RoCEv2 doubles cross-rack links to <strong>100 GB/s one-way</strong>—preserving the exact same ~9× cliff while widening the fast domain from 8 to 72 GPUs.
    Every way of slicing a model trades VRAM for network traffic: splitting the batch requires just one large gradient sync per step, whereas splitting weight matrices inside every layer forces 4 synchronous barriers per layer (128 synchronous activation barriers per micro-batch on a 32-layer model).
    The golden rule of distributed training is simple: <strong>keep the highest-frequency communication inside the fastest interconnect</strong>.
  </p>
</section>

<h3>1. Six ways to slice a Transformer, and what each costs</h3>
<p class="bridge">
  When a model outgrows one GPU, you can cut along six orthogonal dimensions—batch, sharded state, matrix width, layer depth, sequence length, or MoE experts—and each cut creates a radically different communication bill.
</p>
<p>
  If the model fits on one GPU, <span class="t" data-tterm="Data parallelism (DP / DDP)" data-d="Replicating the full model on every GPU, splitting each training batch across devices, and averaging gradients once per step via All-Reduce.">Data Parallelism (DP / DDP)</span> simply hands each GPU a different slice of the batch.
  Once static state overflows one GPU, <span class="t" data-tterm="FSDP / ZeRO" data-d="Fully Sharded Data Parallel / Zero Redundancy Optimizer: shards optimizer states, gradients, and weights across GPUs and gathers each layer's weights just before use.">FSDP / ZeRO</span> removes duplicate copies across GPUs; for truly massive models, <span class="t" data-tterm="Tensor parallelism (TP)" data-d="Splitting individual weight matrices by column or row across GPUs within one fast NVLink node, syncing activations twice per layer forward and twice backward.">Tensor Parallelism (TP)</span> slices individual matrices inside one fast node while <span class="t" data-tterm="Pipeline parallelism (PP)" data-d="Assigning consecutive Transformer layers to different nodes and passing boundary activations between stages.">Pipeline Parallelism (PP)</span> spreads layers across nodes:
</p>
<table class="tbl">
  <thead><tr><th>Method</th><th>What it slices</th><th>Communication pattern</th><th>Where it belongs</th></tr></thead>
  <tbody>
    <tr><td><strong>Data parallelism (DP / DDP)</strong></td><td>Batch only; every GPU keeps a full model copy</td><td>1 gradient All-Reduce per step</td><td>Default when the model fits on one GPU</td></tr>
    <tr><td><strong>ZeRO / FSDP</strong></td><td>Shards optimizer states, gradients, and/or weights across DP GPUs</td><td>All-Gather + Reduce-Scatter per layer</td><td>Model overflows one GPU; replaces naive DDP</td></tr>
    <tr><td><strong>Tensor parallelism (TP)</strong></td><td>Weight matrices inside every layer (column / row cuts)</td><td>2 All-Reduces per layer forward + 2 backward (<strong>highest frequency</strong>)</td><td>Strictly inside one NVLink server; almost never across nodes</td></tr>
    <tr><td><strong>Pipeline parallelism (PP)</strong></td><td>Consecutive Transformer layers into \(p\) stages</td><td>Point-to-point boundary activations/gradients only</td><td>Across nodes over InfiniBand; pays pipeline bubble overhead</td></tr>
    <tr><td><strong>Context parallelism (CP)</strong></td><td>Long token sequence \(S\) (activations &amp; KV)</td><td>Ring KV passing overlapped with attention</td><td>Ultra-long context training (128K–1M+ tokens)</td></tr>
    <tr><td><strong>Expert parallelism (EP)</strong></td><td>Distinct MoE experts placed on different GPUs</td><td>All-to-All token dispatch &amp; combine</td><td>Large Mixture-of-Experts models (Module 12)</td></tr>
  </tbody>
</table>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Communication math: why TP stays inside NVLink while DP and PP cross nodes</h4>
  <p>
    Let total parameter count be \(\Phi\), layer count \(L\), hidden width \(d\), per-DP step batch size \(B = m \cdot b\) (across \(m\) micro-batches of size \(b\)), sequence length \(S\), and tensor-parallel degree \(t\).
  </p>
  <p><strong>1. Data parallelism (DP):</strong> one ring All-Reduce over gradients per step sends \(2\frac{P-1}{P}\Phi \approx 2\Phi\) elements per GPU—bounded regardless of how many GPUs \(P\) you add:</p>
  \[ \text{Comm}_{\text{DP}} \approx 2\Phi \ \text{elements / GPU / step} \]
  <p><strong>2. Tensor parallelism (TP):</strong> every layer needs 2 All-Reduces forward (1 after attention, 1 after MLP) plus 2 All-Reduces backward \(= 4L\) synchronous barriers per micro-batch (\(4Lm\) per optimizer step, rising to \(6L\) per micro-batch under full activation recomputation; Sequence Parallelism replaces each All-Reduce with a Reduce-Scatter + All-Gather of identical total volume), moving \(2\frac{t-1}{t} \cdot B S d\) elements per GPU per layer across the step:</p>
  \[ \text{Comm}_{\text{TP}} = 4L \cdot 2\frac{t-1}{t} \cdot B S d \ \text{elements / GPU / step} \]
  <p>
    Plug in \(L = 32\), \(B\cdot S = 10^{4}\) (say \(m = 1\) micro-batch), \(d = 4096\), and \(t = 8\) (\(2\frac{7}{8} = 1.75\)):
    \(\text{Comm}_{\text{TP}} = 128 \times 1.75 \times 10^{4} \times 4096 \approx \mathbf{9.2\times 10^{9}}\) elements per GPU—already ~72% of DP's \(2\Phi \approx 12.8\times 10^{9}\) (at \(\Phi \approx 6.4\text{B}\)).
    Worse than total volume is <strong>frequency</strong>: TP fires \(4L = 128\) blocking activation barriers per micro-batch (\(4Lm\) per step) that cannot overlap with compute, so cross-node latency destroys utilization; DP fires one big All-Reduce that overlaps cleanly with backpropagation. Raise \(B\cdot S\) to \(10^{5}\text{–}10^{6}\) and TP's volume overtakes DP by <strong>7×–70×</strong>.
  </p>
  <p><strong>3. Pipeline parallelism (PP) and its bubble fraction:</strong>
    Suppose \(p\) pipeline stages process \(m\) micro-batches in sequence. The first micro-batch takes \(p - 1\) steps just to fill the pipeline before the last GPU begins working; overall, \(m\) micro-batches occupy \(m + p - 1\) time slots, leaving \(p - 1\) idle bubble slots per GPU:
  </p>
  \[ \text{bubble fraction} = \frac{p - 1}{m + p - 1} \]
  <p>
    At \(p = 8, m = 8\), bubbles waste \(7/15 \approx 46.7\%\) of cluster compute; pushing gradient accumulation to \(m = 64\) shrinks bubbles down to \(7/71 \approx 9.9\%\). Modern schedules shrink bubbles without inflating batch size: <strong>Interleaved 1F1B</strong> assigns \(v\) non-contiguous virtual stages per GPU (cutting the bubble to \(\frac{p-1}{vm+p-1}\) at \(v\times\) boundary traffic, for \(m\) a multiple of \(p\)), while <strong>Zero-Bubble PP</strong> splits backward into activation (\(B\)) and weight (\(W\)) gradients so \(W\) fills idle slots—a trick DeepSeek's <strong>DualPipe</strong> pairs with bidirectional feeding (at \(2\times\) parameter memory) to hide cross-node All-to-All.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>2-GPU sanity check: why ring All-Reduce never explodes with cluster size</h4>
  <p>
    With \(P = 2\) GPUs in DP, each GPU sends \(\Phi/2\) gradient elements during Reduce-Scatter and \(\Phi/2\) during All-Gather—totaling \(\Phi\) elements sent per GPU. Scale up to \(P = 1{,}024\) GPUs and each GPU sends \(2\frac{1023}{1024}\Phi \approx 2\Phi\) elements: doubling the cluster barely budges per-GPU traffic. That bounded traffic is why DP scales cleanly across machines.
  </p>
  <p>
    Practical takeaway: always count <em>synchronizations per step</em> before summing bytes—cutting communication frequency (and keeping high-frequency syncs inside NVLink) beats chasing raw link speed when latency dominates.
  </p>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Real-world anchor: how Meta wired 16,384 H100s for Llama 3 405B (2024)</h4>
  <p>
    Meta's <strong>Llama 3 405B</strong> pretraining run (2024) stress-tested every rule above across <strong>16,384 H100 GPUs</strong>.
    Its 4D layout obeyed the interconnect hierarchy to the letter: <strong>TP = 8</strong> stayed strictly inside each 8-GPU NVLink server so all 504 intra-layer activation barriers per micro-batch across its 126 layers never touched a network cable, while <strong>Context Parallelism (CP)</strong>, <strong>Pipeline Parallelism (PP = 16)</strong>, and <strong>FSDP</strong> ran across nodes over RoCEv2 (RDMA over Converged Ethernet; Meta also operated a sibling InfiniBand cluster).
  </p>
</section>

<h3>2. Scratchpad: block matrices, collectives, ZeRO, and 3D parallelism</h3>
<p class="bridge">
  To see why tensor parallelism needs only two forward All-Reduces per Transformer layer—and how ZeRO and 3D parallelism divide VRAM—let us write the cuts directly as block matrix algebra.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad A: block-matrix rules and the five collective primitives</h4>
  <p>
    <strong>1. Block matrix multiplication:</strong> for \(A \in \mathbb{R}^{m \times k}\) and \(B \in \mathbb{R}^{k \times n}\):
  </p>
  <ul>
    <li>Split \(A\) by columns and \(B\) by rows: \(A = [A_1 \mid \dots \mid A_p],\; B = \begin{bmatrix} B_1 \\ \vdots \\ B_p \end{bmatrix} \implies AB = \sum_{i=1}^p A_i B_i\).</li>
    <li>Split \(B\) by columns: \(B = [B_1 \mid \dots \mid B_p] \implies AB = [AB_1 \mid \dots \mid AB_p]\).</li>
  </ul>
  <p>
    <strong>2. Column vs. row partitioning of \(Y = X W\)</strong> (\(X \in \mathbb{R}^{b \times d_{\text{in}}},\; W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}\)):
  </p>
  <ul>
    <li><strong>Column partition:</strong> split \(W = [W_1 \mid W_2]\). Each GPU holds full \(X\) and computes \(Y_i = X W_i\) locally. The true output is simply \(Y = [Y_1 \mid Y_2]\)—<strong>zero forward communication</strong>.</li>
    <li><strong>Row partition:</strong> split \(W = \begin{bmatrix} W_1 \\ W_2 \end{bmatrix}\) and \(X = [X_1 \mid X_2]\). Each GPU computes a partial product \(Y_i = X_i W_i\); getting \(Y = Y_1 + Y_2\) requires <strong>one sum reduction (All-Reduce)</strong>.</li>
  </ul>
  <p>
    <strong>3. Collective primitives on \(P\) GPUs</strong> operating on a tensor of total size \(M\) elements:
  </p>
  <table class="tbl small">
    <thead><tr><th>Collective</th><th>Starting state per GPU</th><th>Ending state per GPU</th><th>Send volume / GPU</th></tr></thead>
    <tbody>
      <tr><td><strong>Reduce-Scatter</strong></td><td>Full local tensor \(T_i \in \mathbb{R}^M\)</td><td>Shard \(i\) of global sum: \((\sum_j T_j)_i \in \mathbb{R}^{M/P}\)</td><td>\(\frac{P-1}{P} M \approx M\)</td></tr>
      <tr><td><strong>All-Gather</strong></td><td>Distinct shard \(t_i \in \mathbb{R}^{M/P}\)</td><td>Full concatenated tensor \([t_1 \mid \dots \mid t_P] \in \mathbb{R}^M\)</td><td>\(\frac{P-1}{P} M \approx M\)</td></tr>
      <tr><td><strong>All-Reduce</strong></td><td>Full local tensor \(T_i \in \mathbb{R}^M\)</td><td>Identical global sum \(\sum_{i=1}^P T_i \in \mathbb{R}^M\)</td><td>\(2\frac{P-1}{P} M \approx 2M\)</td></tr>
      <tr><td><strong>Broadcast</strong></td><td>Root holds \(T \in \mathbb{R}^M\); others empty</td><td>All GPUs hold full \(T \in \mathbb{R}^M\)</td><td>\(M\) (pipelined ring, root/relay)</td></tr>
      <tr><td><strong>All-to-All</strong></td><td>\(P\) chunks destined for \(P\) peers (total \(M\))</td><td>Each GPU receives its personalized slice (used in MoE EP)</td><td>\(\frac{P-1}{P} M \approx M\) (direct / switched)</td></tr>
    </tbody>
  </table>
  <p>
    <strong>Ring All-Reduce in two lines:</strong> splitting \(T_i\) into \(P\) chunks of size \(M/P\), Reduce-Scatter performs \(P - 1\) ring hops of \(M/P\) elements (\(\frac{P-1}{P}M\) sent per GPU), and All-Gather performs \(P - 1\) more hops to share the summed chunks (\(\frac{P-1}{P}M\) sent). Hence \(\text{All-Reduce} \equiv \text{Reduce-Scatter} + \text{All-Gather} = 2\frac{P-1}{P}M\).
  </p>
</section>

<p>
  <strong>Why Megatron-LM needs only 2 forward All-Reduces per Transformer layer:</strong>
  Think of a two-layer MLP as two chefs each chopping and seasoning half the ingredients independently before pouring both bowls into one pot. Column-cutting \(W_1\) lets the element-wise activation run locally on each GPU with zero communication, and row-cutting \(W_2\) finishes with <strong>1 All-Reduce</strong>. The exact same trick works for <strong>multi-head attention</strong>: column-shard \(W_Q, W_K, W_V\) cleanly by <em>attention heads</em> (each GPU computes its own heads' Softmax and values independently with zero communication), then row-shard the output matrix \(W_O\) for <strong>1 All-Reduce</strong>—totaling 2 forward All-Reduces per block (plus 2 in backward for the column-parallel input gradients). Verify every number on a \(4\times 4\) MLP below:
</p>

<div class="acc" data-t="Optional · Hand check: Megatron-LM tensor parallelism on a 4×4 matrix" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad B: Megatron-LM MLP on 2 GPUs with tiny numbers</h4>
  <p>
    Take \(Y = \sigma(X W_1) W_2\) with ReLU \(\sigma(z) = \max(0, z)\), \(P = 2\) GPUs, and \(b = d = d_{ff} = 4\):
  </p>
  \[ X = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 2 & 0 & 1 \\ 1 & 1 & 1 & 0 \\ 0 & 0 & 2 & 1 \end{bmatrix}, \quad
     W_1 = [W_{1,1} \mid W_{1,2}] = \left[\begin{array}{cc|cc} 1 & 0 & 0 & 2 \\ 0 & 1 & 1 & 0 \\ 1 & 0 & 0 & 1 \\ 0 & 1 & 1 & 0 \end{array}\right], \quad
     W_2 = \begin{bmatrix} W_{2,1} \\ W_{2,2} \end{bmatrix} = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ \hline 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix} \]
  <p><strong>Step 1 — Column-cut layer 1 (zero communication):</strong></p>
  \[ Z_1 = X W_{1,1} = \begin{bmatrix} 2 & 0 \\ 0 & 3 \\ 2 & 1 \\ 2 & 1 \end{bmatrix} \text{ (GPU 0)}, \qquad
     Z_2 = X W_{1,2} = \begin{bmatrix} 0 & 3 \\ 3 & 0 \\ 1 & 3 \\ 1 & 2 \end{bmatrix} \text{ (GPU 1)} \]
  <p><strong>Step 2 — Element-wise activation commutes cleanly with column splitting (zero communication):</strong></p>
  <p>Because ReLU acts coordinate by coordinate, \(\sigma([Z_1 \mid Z_2]) = [\sigma(Z_1) \mid \sigma(Z_2)] = [H_1 \mid H_2]\). Here all entries are nonnegative, so \(H_1 = Z_1\) and \(H_2 = Z_2\) stay local in each GPU's VRAM.</p>
  <p><strong>Step 3 — Row-cut layer 2 partial products (zero communication):</strong></p>
  \[ Y_1 = H_1 W_{2,1} = \begin{bmatrix} 2 & 0 & 2 & 0 \\ 0 & 3 & 0 & 3 \\ 2 & 1 & 2 & 1 \\ 2 & 1 & 2 & 1 \end{bmatrix}, \qquad
     Y_2 = H_2 W_{2,2} = \begin{bmatrix} 0 & 0 & 3 & 3 \\ 3 & 3 & 0 & 0 \\ 1 & 1 & 3 & 3 \\ 1 & 1 & 2 & 2 \end{bmatrix} \]
  <p><strong>Step 4 — Single All-Reduce sums the global output:</strong></p>
  \[ Y = Y_1 + Y_2 = \begin{bmatrix} 2 & 0 & 5 & 3 \\ 3 & 6 & 0 & 3 \\ 3 & 2 & 5 & 4 \\ 3 & 2 & 4 & 3 \end{bmatrix} \]
  <p>
    <strong>Why not row-cut first, then column-cut?</strong> Because nonlinear \(\sigma\) does not distribute over addition (\(\sigma(u + v) \neq \sigma(u) + \sigma(v)\)): you would be forced to All-Reduce <em>before</em> the activation and All-Gather after layer 2—doubling synchronization barriers.
  </p>
</section>
  </div>
</div>

<h4>2.1 The ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP) memory ladder</h4>
<p>
  Plain DDP keeps an identical 16-byte-per-parameter copy of weights, gradients, and AdamW states on every one of \(d_p\) data-parallel GPUs. The <strong>ZeRO</strong> family (and PyTorch <strong>FSDP2</strong> via <code>fully_shard</code> on <code>DTensor</code>, which defaults to ZeRO-3) slices away that redundancy one layer at a time:
</p>
<table class="tbl small">
  <thead><tr><th>Stage</th><th>What is sharded across \(d_p\) GPUs</th><th>Static VRAM / GPU (bytes)</th><th>DP comm volume / step</th></tr></thead>
  <tbody>
    <tr><td><strong>DDP (baseline)</strong></td><td>Nothing (full replica per GPU)</td><td>\(16\Phi\)</td><td>\(2\Phi\) (1 All-Reduce)</td></tr>
    <tr><td><strong>ZeRO-1</strong></td><td>AdamW optimizer states (12 bytes)</td><td>\(4\Phi + \dfrac{12\Phi}{d_p}\)</td><td>\(2\Phi\) (Reduce-Scatter grads + All-Gather updated weights)</td></tr>
    <tr><td><strong>ZeRO-2</strong></td><td>Optimizer states + gradients (14 bytes)</td><td>\(2\Phi + \dfrac{14\Phi}{d_p}\)</td><td>\(2\Phi\) (same total volume as DDP)</td></tr>
    <tr><td><strong>ZeRO-3 / FSDP</strong></td><td>Optimizer states + gradients + weights (all 16 bytes)</td><td>\(\dfrac{16\Phi}{d_p}\)</td><td>\(3\Phi\) (\(1.5\times\) DDP: extra All-Gather of weights in backward)</td></tr>
  </tbody>
</table>
<p>
  Across large multi-node clusters, <strong>Hybrid Sharded Data Parallel (HSDP)</strong> shards states like ZeRO-3 inside each fast NVLink domain and replicates across nodes or racks, keeping frequent weight All-Gathers off slower cross-node links.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad C: 3D-parallel VRAM and communication ledger</h4>
  <p>
    Let total model parameters be \(\Phi\) (2 bytes in bf16), layers \(L\), hidden width \(d\), sequence length \(S\), per-GPU micro-batch \(b\), micro-batches per step \(m\), and bytes per element \(c\) (\(c = 2\) for bf16, \(c = 4\) for fp32). Arrange \(N_{\text{gpu}} = t \cdot p \cdot d_p\) GPUs with TP degree \(t\), PP degree \(p\), and DP degree \(d_p\):
  </p>
  <ul>
    <li><strong>Weights &amp; gradients:</strong> \(M_{\text{param}} = \dfrac{2\Phi}{t \cdot p}\), \(M_{\text{grad}} = \dfrac{2\Phi}{t \cdot p}\) bytes per GPU (under pure TP + PP).</li>
    <li><strong>AdamW optimizer states (12 bytes/param):</strong> \(\dfrac{12\Phi}{t \cdot p}\) unsharded, or with <strong>ZeRO-1</strong> optimizer-state sharding across DP:
      \[ M_{\text{opt}} = \frac{12\Phi}{t \cdot p \cdot d_p} = \frac{12\Phi}{N_{\text{gpu}}} \quad (\text{bytes}) \]
    </li>
    <li><strong>Activation VRAM:</strong> for a <em>single</em> micro-batch on one stage of \(L/p\) layers, activation memory is \(\frac{L}{p} \cdot \frac{b S d}{t} \cdot c_{\text{act}}\) bytes (where the \(/t\) factor requires <strong>Sequence Parallelism</strong>—sharding LayerNorm/Dropout activations along \(S\) inside a TP group, replacing each All-Reduce with an All-Gather + Reduce-Scatter of identical total volume—and Megatron-LM's per-layer constant is \(c_{\text{act}} \approx 34\) bytes for a 2-matrix MLP under selective recomputation, slightly higher for 3-matrix SwiGLU, or \(\approx 2\) bytes under full layer-input checkpointing). Crucially, under 1F1B pipeline scheduling, Stage 0 must keep up to \(p\) <strong>in-flight micro-batches</strong> simultaneously, making peak Stage-0 activation memory \(p \cdot \frac{L}{p} = L\) layers' worth: PP does <em>not</em> shrink peak activation memory on the first stage.</li>
  </ul>
  <table class="tbl small">
    <thead><tr><th>Dimension</th><th>Frequency per step</th><th>Per-GPU per-step volume (bytes)</th><th>Hardware mapping</th></tr></thead>
    <tbody>
      <tr><td><strong>TP</strong></td><td>\(4m\frac{L}{p}\) collectives (\(6m\frac{L}{p}\) with full recompute)</td><td>\(\big(4\frac{L}{p} \cdot m\big)\)<br />\(\times\; 2\frac{t-1}{t} \cdot b S d \times c\)</td><td><strong>Strictly inside one NVLink server (450 GB/s one-way)</strong>; crossing 50 GB/s IB stalls training behind latency.</td></tr>
      <tr><td><strong>PP</strong></td><td>\(2m\) boundary transfers (\(m\) fwd + \(m\) bwd; halved on Stages \(0\) and \(p-1\))</td><td>\(2m \cdot \frac{b S d}{t} \times c\) (with SP; \(2m \cdot b S d \times c\) without SP)</td><td><strong>Cross-node over InfiniBand</strong>; tiny volume, but requires large \(m\) to shrink bubble \(\frac{p-1}{m+p-1}\).</td></tr>
      <tr><td><strong>DP</strong></td><td>1 gradient sync per step (over local shard \(\Phi / (t p)\))</td><td>\(2\frac{d_p-1}{d_p} \cdot \frac{c\,\Phi}{t \cdot p}\) (\(3\frac{d_p-1}{d_p}\) under ZeRO-3 / FSDP)</td><td><strong>Cross-node / cross-rack</strong>; independent of context \(S\) and overlaps cleanly with backward compute.</td></tr>
    </tbody>
  </table>
</section>

<h3>3. Selection order (follow this order; do not skip)</h3>
<p class="bridge">
  Always pick the simplest parallelism strategy that fits in VRAM—every extra dimension adds synchronization overhead or pipeline bubbles.
</p>
<div class="flow">
  <div class="nd hi">1. Fits 1 GPU?</div><div class="ar">→</div>
  <div class="nd">DDP + accum</div><div class="ar">→</div>
  <div class="nd hi">2. Overflows 1 GPU?</div><div class="ar">→</div>
  <div class="nd">FSDP2 / HSDP</div><div class="ar">→</div>
  <div class="nd hi">3. Layer OOM / IB stall?</div><div class="ar">→</div>
  <div class="nd">TP + PP</div>
</div>
<p>
  For smaller 7B–32B models on modern 80 GB GPUs, pure <strong>FSDP2 / ZeRO-3</strong> (or HSDP across nodes) usually wins without ever touching TP or PP. For massive 70B–405B runs—where a single unsharded layer overflows VRAM or cross-node weight All-Gathers stall—the classic cluster recipe is <strong>TP = 8 (in-node) × PP = 2–16 (cross-node) × DP / FSDP = the rest</strong>.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild: 466 interruptions in 54 days (Llama 3, 2024) &amp; DualPipe on H800s (DeepSeek-V3, Dec 2024)</h4>
  <p>
    <strong>Surviving constant hardware faults at 16,384 GPUs:</strong> During a 54-day snapshot of <strong>Llama 3 405B</strong>, Meta logged <strong>466 job interruptions</strong>—<strong>419 of them unexpected</strong>, roughly <strong>one crash every three hours</strong>.
    <strong>148 (~35%)</strong> came from faulty GPUs, <strong>72 (~17%)</strong> from HBM3 (High Bandwidth Memory) faults, and the rest from network links, NVLink, software, and host servers.
    Instead of bleeding half the run to manual restarts, Meta's self-healing scheduler automatically isolated sick nodes, swapped in healthy spares, and resumed training with <strong>over 90% effective uptime</strong>—only <strong>3</strong> of the 419 unexpected failures needed major human intervention.
  </p>
  <p>
    <strong>Rewriting the pipeline when bandwidth gets cut:</strong> In December 2024, <strong>DeepSeek-V3</strong> trained on export-controlled <strong>H800 GPUs</strong> carrying roughly half the NVLink bandwidth of H100s, threatening to stall cross-node Expert Parallelism behind All-to-All traffic.
    DeepSeek answered with <strong>DualPipe</strong>—feeding micro-batches from <em>both ends</em> of the pipeline simultaneously (trading \(2\times\) parameter memory per stage) so forward and backward compute overlapped almost completely with cross-node All-to-All transfers.
    At frontier scale, parallelism is not just dividing VRAM; it is engineering around hardware failures and interconnect ceilings.
  </p>
</section>

<h3>4. Declarative SPMD sharding: putting the cut into the tensor type</h3>
<p class="bridge">
  Writing explicit All-Reduce and All-Gather calls by hand across 3D meshes is notoriously brittle. Modern compiler-driven systems let you declare <em>how each tensor axis maps onto a grid of devices</em> and automatically insert every collective.
</p>
<p>
  In imperative distributed code, you manually wrap layers and call communication collectives. By contrast, <strong>SPMD (Single Program, Multiple Data)</strong> sharding—pioneered in JAX's XLA/GSPMD compiler and mirrored in PyTorch's <code>DTensor</code>—treats sharding as part of each tensor's type. You define a logical 2D device grid (a <code>Mesh</code>) with axes <code>('data', 'model')</code> and tag every tensor with a <code>PartitionSpec</code> matching its dimensions one-to-one (where <code>None</code> means "keep whole / replicated"):
</p>
<pre><code># JAX (Mesh + NamedSharding)
mesh = Mesh(np.array(devices).reshape(4, 2), ('data', 'model'))      # 8 GPUs: 4-way DP x 2-way TP
X_sharding = NamedSharding(mesh, PartitionSpec('data', None, None))  # split batch B; keep S, d whole
W_sharding = NamedSharding(mesh, PartitionSpec(None, 'model'))       # column-split weight matrix W

# PyTorch 2.x (DeviceMesh + DTensor)
mesh = init_device_mesh('cuda', (4, 2), mesh_dim_names=('data', 'model'))
X_dt = distribute_tensor(X, mesh, [Shard(0), Replicate()])           # split batch B; keep S, d whole
W_dt = distribute_tensor(W, mesh, [Replicate(), Shard(1)])           # column-split weight matrix W</code></pre>
<p>
  Notice the power of that abstraction: the batch axis of activation tensor \(X \in \mathbb{R}^{B \times S \times d}\) maps onto <code>'data'</code> while \(S\) and \(d\) stay whole, and the output columns of weight matrix \(W\) map onto <code>'model'</code>. When the compiler sees \(X W\) followed by a row-sharded second layer <code>PartitionSpec('model', None)</code>, it infers the exact Megatron-LM All-Reduce automatically. Want to switch the entire 8-GPU run from 4×2 hybrid parallelism to 8-way pure data parallelism? Change a single shape—<code>(4, 2)</code> to <code>(8, 1)</code>—without rewriting a single layer of model math.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Out-of-Memory (OOM) troubleshooting checklist (try in order)</h4>
  <ol>
    <li>Shrink <strong>micro-batch size \(b\) × sequence length \(S\)</strong> (activations scale linearly with \(b \cdot S\)).</li>
    <li>Enable <strong>activation recomputation (checkpointing)</strong> (cuts activation VRAM 60%–80% for ~30% extra compute).</li>
    <li>Use <strong>gradient accumulation</strong> to keep the same global batch with smaller micro-batches.</li>
    <li>Compress <strong>optimizer states</strong> (8-bit AdamW shrinks moments from 8 bytes/param to ~2 bytes—~6 bytes total with fp32 master weights—while factored Adafactor drops second-moment overhead near zero).</li>
    <li>Enable <strong>FSDP / ZeRO-3</strong>, or switch to parameter-efficient <strong>LoRA / QLoRA</strong> (Module 07).</li>
    <li>Still out of memory? <em>Scale down the model</em>—validating your method cleanly below 1B beats fighting OOMs on 7B.</li>
  </ol>
</section>

<h3>5. Ultra-long context: Ring Attention and Context Parallelism (CP)</h3>
<p class="bridge">
  DP, TP, PP, and ZeRO slice batches, weights, and layers—but when a single training document stretches to 128K or 1M tokens, even one sample's activations and KV states blow past a single GPU's VRAM.
</p>
<p>
  To train at 128K–2M context lengths, labs shard the sequence itself across GPUs via <span class="t" data-tterm="Context parallelism (CP)" data-d="Splitting a single long token sequence across multiple GPUs so each device holds only a fraction of activations and KV states.">Context Parallelism (CP)</span>—used at <strong>CP = 16</strong> in Llama 3.1 405B's 128K phase, pioneered at 1–2M tokens in Gemini 1.5 Pro (2024), and scaled across multi-million-token 2025–2026 models. Its workhorse algorithm is <span class="t" data-tterm="Ring Attention" data-d="Arranges CP GPUs in a logical ring, passing Key/Value chunks asynchronously while overlapping FlashAttention compute and merging exact outputs via online Softmax.">Ring Attention</span> (Liu et al., UC Berkeley, 2023).
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Aha moment: why not All-Gather everyone's KV? How the "ring conveyor" works</h4>
  <p>
    Suppose sequence length \(S = 128\text{K}\) is split across \(P = 8\) GPUs, each holding a chunk of \(S_{\text{blk}} = S/P = 16\text{K}\) tokens' \((Q_i, K_i, V_i)\).
    To compute full attention, GPU \(i\)'s queries \(Q_i\) must attend against all \(K_0, \dots, K_7\). If you naively run <code>All-Gather</code> to assemble all 128K of KV on every GPU, VRAM explodes right back to full-sequence size.
  </p>
  <p><strong>Ring Attention solves this with two meshing gears:</strong></p>
  <ol>
    <li><strong>Gear 1 (ring conveyor — compute hides communication):</strong> wire the \(P\) GPUs in a logical ring. At step \(r\), GPU \(i\) runs FlashAttention between its fixed local \(Q_i\) and the current \((K_{\text{cur}}, V_{\text{cur}})\) block <em>while asynchronously sending</em> that block to GPU \((i+1)\bmod P\) and prefetching the next block from GPU \((i-1)\bmod P\). After \(P\) steps, every GPU has seen all 128K of KV while storing only <strong>2 small blocks</strong> (current + prefetch buffer) at once.</li>
    <li><strong>Gear 2 (online Softmax associativity):</strong> Module 03's FlashAttention showed that tracking each query row's running maximum \(m_i\) and denominator \(\ell_i\) lets blocks merge incrementally in any order—<strong>mathematically exact</strong> in real arithmetic (differing from a single global pass only by tiny floating-point rounding).</li>
  </ol>
</section>

<div class="flow">
  <div class="nd hi">GPU 0: hold \(Q_0\)<br/>compute \((Q_0, K_0, V_0)\)</div>
  <div class="ar">pass KV →</div>
  <div class="nd">GPU 1: hold \(Q_1\)<br/>compute \((Q_1, K_1, V_1)\)</div>
  <div class="ar">pass KV →</div>
  <div class="nd">… \(P\) ring hops …</div>
  <div class="ar">pass KV →</div>
  <div class="nd">Async-prefetch next KV<br/>exact online Softmax merge</div>
</div>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>The communication-hiding threshold: when does KV transfer time vanish?</h4>
  <p>
    In one ring step of an unmasked \(S_{\text{blk}} \times S_{\text{blk}}\) attention block, forward \(QK^\top\) and \(PV\) require \(4 S_{\text{blk}}^2 d\) FLOPs, while sending \((K_{\text{blk}}, V_{\text{blk}})\) in bf16 moves \(2 S_{\text{blk}} d\) elements \(= 4 S_{\text{blk}} d\) bytes. Letting \(R_{\text{eff}}\) be effective GPU throughput (FLOP/s) and \(B_{\text{net}}\) be one-way link bandwidth (bytes/s):
  </p>
  \[ t_{\text{comp}} = \frac{4 S_{\text{blk}}^2 d}{R_{\text{eff}}}, \qquad t_{\text{comm}} = \frac{4 S_{\text{blk}} d}{B_{\text{net}}} \]
  <p>Communication disappears completely behind compute whenever \(t_{\text{comp}} \ge t_{\text{comm}}\); canceling \(4 S_{\text{blk}} d\) leaves a clean threshold:</p>
  \[ S_{\text{blk}} \;\ge\; \frac{R_{\text{eff}}}{B_{\text{net}}} \]
  <p>
    <strong>Plug in an H100</strong> (\(R_{\text{eff}} \approx 500\text{ TFLOP/s} = 5\times 10^{14}\text{ FLOP/s}\)):
    over one-way NVLink (\(B_{\text{net}} = 450\text{ GB/s}\)), \(S_{\text{blk}} \ge 5\times 10^{14} / (4.5\times 10^{11}) \approx \mathbf{1{,}111\text{ tokens}}\) (or \(\approx 2{,}222\) under causal masking, where causal masking halves active compute FLOPs while KV still circulates).
    Even <strong>across nodes</strong> over 50 GB/s InfiniBand, the unmasked MHA threshold is \(10{,}000\) tokens—and although causal masking doubles that to \(20{,}000\) (above \(S_{\text{blk}} = 16{,}384\) on a 128K sequence), 8:1 or 16:1 GQA shrinks KV transfers by \(8\times\text{–}16\times\) down to \(2{,}500\text{–}1{,}250\) tokens, hiding cross-node links with room to spare. Because compute grows as \(O(S_{\text{blk}}^2)\) while KV transfer grows only as \(O(S_{\text{blk}})\), <strong>the longer the sequence, the easier Ring Attention hides the network</strong>.
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>The causal-mask trap and Zig-Zag (snake) load balancing</h4>
  <p>
    If you assign the first \(1/8\) of the sequence to GPU 0 and the last \(1/8\) to GPU 7 sequentially, the causal lower-triangular mask leaves GPU 0 with only \(\frac{1}{2} S_{\text{blk}}^2\) of unmasked area versus GPU 7's \(7.5 S_{\text{blk}}^2\)—meaning GPU 0 does just <strong>\(1/15\)</strong> of GPU 7's work while 7 GPUs sit idle waiting on GPU 7.
  </p>
  <p>
    <strong>Zig-Zag Ring Attention (standard in Llama 3.1):</strong> slice the sequence into \(2P\) chunks and pair the front with the back on every GPU. For \(P = 4\) (chunks \(0..7\)), GPU 0 takes <code>(0, 7)</code>, GPU 1 takes <code>(1, 6)</code>, GPU 2 takes <code>(2, 5)</code>, and GPU 3 takes <code>(3, 4)</code>. Each pair's lower-triangular compute area sums to the exact same value—eliminating the straggler bottleneck completely.
  </p>
</section>

<p>
  Inside an NVLink domain, <strong>DeepSpeed-Ulysses</strong> offers a complementary alternative: it transposes sequence shards into head shards via All-to-All so each GPU runs standard FlashAttention on a subset of heads with zero causal load imbalance, scaling cleanly up to \(P \le h_{kv}\) KV heads. Production long-context stacks therefore pair Ulysses in-node with Ring Attention cross-node (<strong>USP, Unified Sequence Parallelism</strong>).
</p>

<div class="acc" data-t="Optional · Engineering recipe: wiring 64 A100 80 GB GPUs for a 70B model" data-badge="Engineering">
  <div class="acc-body">
    <p>Consider training a <strong>70B model</strong> (static state \(16 \times 70\text{B} = 1{,}120\text{ GB}\), overflowing a single 8×80 GB = 640 GB node) on 64 A100 80 GB GPUs (8 GPUs/node over NVLink, InfiniBand across nodes):</p>
    <table class="tbl small">
      <thead><tr><th>Dimension</th><th>Setting</th><th>Why</th></tr></thead>
      <tbody>
        <tr><td><strong>TP</strong></td><td>8</td><td>Fills one 8-GPU NVLink node so all high-frequency activation syncs stay in-node</td></tr>
        <tr><td><strong>PP</strong></td><td>2–4</td><td>Splits layers across nodes with tiny boundary traffic; pair with large \(m\) to crush bubbles</td></tr>
        <tr><td><strong>DP</strong></td><td>\(64 / (\text{TP}\times\text{PP}) = 2\text{–}4\)</td><td>Scales global batch across remaining nodes</td></tr>
        <tr><td><strong>Optimizer states</strong></td><td>ZeRO-1 / ZeRO-2 along DP</td><td>Spreads the 12 bytes/param AdamW states evenly across all 64 GPUs</td></tr>
        <tr><td><strong>Activations</strong></td><td>Selective / full checkpointing</td><td>Keeps long-context activation VRAM under the 80 GB cap (Stage-0 1F1B holds \(L\) layers' worth for any PP)</td></tr>
      </tbody>
    </table>
    <p><em>Contrast with a 7B model (112 GB static state) on the same 64 A100s:</em> follow Section 3's rule and skip TP/PP completely—pure <strong>FSDP2 / ZeRO-3 (DP = 64, TP = 1, PP = 1)</strong> cuts static state to just \(112/64 = 1.75\text{ GB/GPU}\) with zero pipeline bubbles and zero intra-layer TP barriers.</p>
  </div>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Why is tensor parallelism kept strictly inside a single NVLink server rather than spread across nodes?</p>
  <ul class="opts">
    <li>Cross-node Ethernet and InfiniBand cannot reduce fp16 or bf16 tensors</li>
    <li>Splitting weight matrices duplicates optimizer states across every GPU</li>
    <li data-ok>Firing \(4L\) blocking syncs per micro-batch stalls on cross-node latency</li>
    <li>TP only lowers VRAM when weights fit inside a single GPU's on-chip SRAM</li>
  </ul>
  <p class="why">
    DP runs one large gradient All-Reduce per step (\(\approx 2\Phi\) elements) that overlaps with backward compute. TP runs \(4L = 128\) synchronous barriers per micro-batch (\(4Lm\) per step) on a 32-layer model (moving \(\approx 9.2\times 10^{9}\) elements per GPU already at \(B\cdot S = 10^{4}, t = 8\)) that cannot hide behind compute—requiring low-latency, high-bandwidth NVLink.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">With pipeline parallelism split into \(p = 8\) stages and \(m = 8\) micro-batches, the pipeline bubble fraction is closest to:</p>
  <ul class="opts">
    <li>12.5%</li>
    <li data-ok>46.7%</li>
    <li>87.5%</li>
    <li>6.3%</li>
  </ul>
  <p class="why">
    \(\text{bubble} = \frac{p - 1}{m + p - 1} = \frac{7}{15} \approx 46.7\%\)—nearly half of cluster compute sits idle. Increasing \(m\) (more micro-batches) is the direct fix: at \(m = 64\), bubbles drop to \(7/71 \approx 9.9\%\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">In declarative SPMD sharding, tagging a 2D weight matrix with <code>PartitionSpec(None, 'model')</code> specifies:</p>
  <ul class="opts">
    <li data-ok>Keeping input rows whole and column-splitting outputs on <code>'model'</code></li>
    <li>Replicating both axes identically across every GPU in the 2D mesh</li>
    <li>Row-splitting the input dimension on <code>'model'</code> and keeping outputs whole</li>
    <li>Sharding the weight matrix along <code>'data'</code> so each DP rank holds a slice</li>
  </ul>
  <p class="why">
    Each entry of <code>PartitionSpec</code> maps one-to-one to a tensor dimension: <code>None</code> replicates that axis and <code>'model'</code> shards along the tensor-parallel axis—giving a column-partitioned weight matrix while the compiler infers any needed collectives automatically.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In Megatron-LM's two-layer MLP \(Y = \sigma(X W_1) W_2\), why column-cut \(W_1\) and row-cut \(W_2\) instead of the reverse?</p>
  <ul class="opts">
    <li>Row-cutting \(W_1\) first stores twice as many weights as column-cutting</li>
    <li>Column-cutting \(W_1\) removes the need to replicate input \(X\) on each GPU</li>
    <li>Layer 2 requires a row-wise Softmax normalization across all GPUs</li>
    <li data-ok>Element-wise \(\sigma\) commutes with column splits, leaving one sync after \(W_2\)</li>
  </ul>
  <p class="why">
    With column-cut \(W_1\), \(\sigma([Z_1 \mid Z_2]) = [\sigma(Z_1) \mid \sigma(Z_2)]\) runs locally with zero communication, feeding directly into row-cut \(W_2\) for a single All-Reduce. Reversing the order produces partial sums before \(\sigma\); since \(\sigma(u + v) \neq \sigma(u) + \sigma(v)\), you would need an extra All-Reduce before the activation.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">In a 3D-parallel run (\(\Phi = 70 \times 10^9\), \(\text{TP}=8, \text{PP}=4, \text{DP}=8\), with ZeRO-1 optimizer-state sharding), the AdamW optimizer-state VRAM per GPU (12 bytes/parameter) is closest to:</p>
  <ul class="opts">
    <li>105 GB</li>
    <li>26.25 GB</li>
    <li data-ok>3.28 GB</li>
    <li>840 GB</li>
  </ul>
  <p class="why">
    Total AdamW optimizer state is \(12 \times 70\text{B} = 840\text{ GB}\). Across \(N_{\text{gpu}} = 8 \times 4 \times 8 = 256\) GPUs, ZeRO-1 shards optimizer states evenly over every GPU: \(M_{\text{opt}} = 840 / 256 \approx 3.28\text{ GB}\) per GPU (versus \(840 / 32 = 26.25\text{ GB}\) without ZeRO-1).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">In causal Ring Attention across \(P\) GPUs, why slice the sequence into \(2P\) chunks and pair front with back (Zig-Zag) instead of giving each GPU a contiguous \(1/P\) slice?</p>
  <ul class="opts">
    <li data-ok>Pairing front and back chunks equalizes causal work across all GPUs</li>
    <li>Contiguous slices overflow GPU indexing limits past 16K context length</li>
    <li>Front-back pairing removes the need for online Softmax rescaling</li>
    <li>Pairing chunks halves total KV bytes sent around the ring each step</li>
  </ul>
  <p class="why">
    Under sequential slicing, the causal mask leaves early GPUs mostly masked (GPU 0 does only \(1/15\) of GPU 7's compute at \(P=8\)), creating a severe straggler bottleneck. Pairing chunk \(i\) with chunk \(2P - 1 - i\) gives every GPU the exact same unmasked attention area.
  </p>
</div>
`

});
