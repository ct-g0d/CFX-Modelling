/* content-en/06-parallelism.js — Module 06: Parallel and distributed training */

COURSE.registerEn({

  id: "m6",

  title: "Parallel Training",

  tags: ["Training", "Systems", "JAX"],

  body: String.raw`
<p class="lead">
  Module 04 already worked out that full-parameter AdamW training of a 7B model needs about 112 GB of VRAM. One card cannot hold it,
  so you must split "parameters, gradients, optimizer state, activations" across multiple cards — that is parallelism.
  This module gives the division of labor and cost of four kinds of splitting, plus how to write them in JAX.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Beginner entry point</h4>
  <p>
    <strong>Core dimensions</strong>: distributed training partitions work across three axes — <strong>Data Parallelism (DP)</strong> splits mini-batches across GPUs and synchronizes gradients via <strong>All-Reduce</strong> (a collective operation that sums tensors across all GPUs and shares the result); <strong>Tensor Parallelism (TP)</strong> splits individual weight matrices across GPUs and requires All-Reduce within every layer; <strong>Pipeline Parallelism (PP)</strong> assigns different layers to different GPUs.<br />
    <strong>Core systems principle</strong>: scaling efficiency depends on placing high-frequency, latency-sensitive collectives (such as TP) on fast intra-node interconnects (NVLink / ICI) while reserving slower inter-node links for communication that overlaps with compute (DP/FSDP).<br />
    <strong>What you can answer afterwards</strong>: why tensor parallelism usually has to stay inside one machine? What do JAX's three lines of Mesh code declare?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    You have 8 cards. Can you train just by cutting the model into 8 pieces? <strong>No</strong> — the cut determines communication volume,
    and communication volume determines whether you actually speed up. In the worst case, adding cards only makes things slower.
  </p>
</section>

<h3>1. Four kinds of parallelism, and what each cuts</h3>
<p class="bridge">
  <strong>Connecting back:</strong> Chapter 04 computed the four big pieces of VRAM; at 70B scale, a single card cannot hold it at all.
  <strong>What this section adds:</strong> if it does not fit, cut it — first get clear which dimension you are cutting.
  <strong>How to read it:</strong> first memorize what data, pipeline, and tensor parallelism each cut; why communication differs so much comes in Section 2.
</p>
<table class="tbl">
  <thead><tr><th>Method</th><th>What it cuts</th><th>Communication pattern</th><th>When to use</th></tr></thead>
  <tbody>
    <tr><td><strong>Data parallelism DP / DDP</strong></td><td>Does not cut the model, cuts data; each card has a full model</td><td>One gradient all-reduce per step</td><td>Default when the model fits on one card</td></tr>
    <tr><td><strong>ZeRO / FSDP</strong></td><td>Shards parameters, gradients, optimizer state across cards; all-gather just before use</td><td>All-gather + reduce-scatter every layer</td><td>Model will not fit on one card, but intra-node bandwidth is high</td></tr>
    <tr><td><strong>Tensor parallelism TP</strong></td><td>Cuts matrices inside one layer (by column / by row)</td><td>Two all-reduces per layer, <strong>highest frequency</strong></td><td>Within one machine's NVLink; across machines usually not worth it</td></tr>
    <tr><td><strong>Pipeline parallelism PP</strong></td><td>Cuts by layer into several stages</td><td>Transfers activations only at stage boundaries</td><td>Across machines; price is bubbles</td></tr>
    <tr><td>Sequence / context parallelism</td><td>Cuts the sequence dimension (including activations and KV)</td><td>Communication needed in attention</td><td>Long-context training</td></tr>
    <tr><td>Expert parallelism EP</td><td>Different MoE experts on different cards</td><td>All-to-all (most expensive)</td><td>Very large-scale MoE</td></tr>
  </tbody>
</table>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Communication volume: why tensor parallelism cannot cross machines</h4>
  <p><strong>Data parallelism</strong> needs only one gradient all-reduce per step, with volume about \(2N\) parameters (the classic ring all-reduce result):</p>
  \[ \text{Comm}_{\text{DP}} \approx 2N \ \text{elements} \quad(\text{almost independent of the number of GPUs}) \]
  <p><strong>Tensor parallelism</strong> communicates activations every layer, \(2L\) times, proportional to batch size:</p>
  \[ \text{Comm}_{\text{TP}} \approx 2L \cdot B \cdot S \cdot d \ \text{elements} \]
  <p>
    Plug in \(L = 32\), \(B\cdot S = 10^{4}\), \(d = 4096\):
    \(\text{Comm}_{\text{TP}} \approx 2 \times 32 \times 10^{4} \times 4096 \approx 2.6\times 10^{9}\) elements;
    while at the same scale \(N \approx 6.4\times 10^{9}\), \(\text{Comm}_{\text{DP}} \approx 2N \approx 12.8\times 10^{9}\) elements — by total volume alone TP is actually smaller.
    The real killer is <strong>frequency</strong>: TP does \(2L = 64\) small-packet all-reduces per step — each too small to overlap with compute, and cross-machine latency eats it alive;
    DP does only 1 large-packet all-reduce per step, overlapping with backward compute. When \(B\cdot S\) grows to \(10^{5}\)–\(10^{6}\), TP's total volume overtakes by 2–20×.
    That is the quantitative reason "TP must stay inside the NVLink domain, PP suits cross-machine."
  </p>
  <p><strong>Pipeline parallelism's</strong> price is bubbles: with \(p\) stages and \(m\) micro-batches, the bubble fraction is about</p>
  \[ \text{bubble} \approx \frac{p-1}{m+p-1} \]
  <p>So pipeline parallelism must use enough micro-batches (gradient accumulation) to bring utilization back up.</p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Warm up with 2 cards: how much data does ring communication actually move?</h4>
  <p>2 cards doing data parallelism: each card sends about half its gradients and receives about half, moving about \(N\) elements per card; raise cards to \(P\) and a card still moves roughly \(2N\) — it does not grow with card count. That is DP's confidence to go cross-machine.</p>
  <p>The same 2 cards doing tensor parallelism: 2 all-reduces per layer, each moving only \(B \cdot S \cdot d\) activations; with \(L = 32\) that is 64 small packets — too small to fill cross-machine bandwidth, all spent on latency, so it must stay in NVLink; pipeline parallelism transfers activations only once at a stage boundary and is naturally cross-machine friendly.</p>
  <p>LLM payoff: when configuring machines, count "how many communications per step" before computing totals; once 64 small packets cross machines, latency eats the speedup — saving on bandwidth is worth less than saving on topology.</p>
</section>

<h3>2. Scratchpad: from block matrices to Megatron-LM and 3D parallelism</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know what each of the four parallelisms cuts.
  <strong>What this section adds:</strong> write the act of "cutting" onto the matrix and see where communication differs.
  <strong>How to read it:</strong> follow the \(4 \times 4\) block multiplication through column-cut and row-cut; the four 3D-parallel VRAM formulas are direct consequences.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad A: setup and collective-operator conventions</h4>
  <p>
    Charles's scratchpad order: first fix the row/column rules of block matrices algebraically, then align with the set semantics of collective operators.
    At each step write down the tensor shape and device ownership on paper to build an intuitive grasp of data splitting in distributed systems.
  </p>
  <p>
    <strong>Setup 1 (block matrix multiplication):</strong>
    let \(A \in \mathbb{R}^{m \times k}, B \in \mathbb{R}^{k \times n}\). Split \(A\) by columns into \(p\) blocks and \(B\) by rows into \(p\) blocks:
  </p>
  \[ A = [A_1 \mid A_2 \mid \dots \mid A_p], \qquad B = \begin{bmatrix} B_1 \\ B_2 \\ \vdots \\ B_p \end{bmatrix} \]
  <p>
    where \(A_i \in \mathbb{R}^{m \times k_i}, B_i \in \mathbb{R}^{k_i \times n}\) and \(\sum_{i=1}^p k_i = k\). Then the product expands as a sum of block products:
  </p>
  \[ AB = \sum_{i=1}^p A_i B_i = A_1 B_1 + A_2 B_2 + \dots + A_p B_p \]
  <p>
    If instead \(B\) is split by columns, \(B = [B_1 \mid B_2 \mid \dots \mid B_p]\), then \(AB = [AB_1 \mid AB_2 \mid \dots \mid AB_p]\).
  </p>
  <p>
    <strong>Setup 2 (column partition and row partition):</strong>
    in a neural network linear layer \(Y = XW\) (input \(X \in \mathbb{R}^{b \times d_{\text{in}}}\), weight \(W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}\)):
  </p>
  <ul>
    <li><strong>Column partition:</strong> cut the weight by output-channel columns \(W = [W_1 \mid W_2]\). Each card holds \(W_i \in \mathbb{R}^{d_{\text{in}} \times (d_{\text{out}}/2)}\). Input \(X\) is broadcast in full to every card, and each computes \(Y_i = X W_i\) locally. Outputs concatenate naturally into \(Y = [Y_1 \mid Y_2]\), so <strong>forward needs no cross-card communication at all</strong>.</li>
    <li><strong>Row partition:</strong> cut the weight by input-channel rows \(W = \begin{bmatrix} W_1 \\ W_2 \end{bmatrix}\). The input is split correspondingly into column blocks \(X = [X_1 \mid X_2]\). Each card holds local input and local weight, computing a partial sum \(Y_i = X_i W_i\). The true global output requires summation: \(Y = Y_1 + Y_2\). <strong>At this point one cross-card reduction (sum reduction) is mandatory</strong>.</li>
  </ul>
  <p>
    <strong>Setup 3 (collective primitives):</strong>
    a cluster with \(P\) GPUs, each holding a shard of size \(M\):
  </p>
  <table class="tbl small">
    <thead><tr><th>Collective</th><th>Per-card input state</th><th>Per-card output after communication</th><th>Ring-topology data volume</th></tr></thead>
    <tbody>
      <tr><td><strong>All-Reduce</strong></td><td>Each card has a local tensor \(T_i \in \mathbb{R}^M\)</td><td>All cards get the identical sum \(\sum_{i=1}^P T_i\)</td><td>\(2 \times \frac{P-1}{P} M \approx 2M\)</td></tr>
      <tr><td><strong>Reduce-Scatter</strong></td><td>Each card has a local tensor \(T_i \in \mathbb{R}^M\)</td><td>Card \(i\) gets only shard \((\sum_{j=1}^P T_j)_i \in \mathbb{R}^{M/P}\)</td><td>\(\frac{P-1}{P} M \approx M\)</td></tr>
      <tr><td><strong>All-Gather</strong></td><td>Card \(i\) has a small shard \(t_i \in \mathbb{R}^{M/P}\)</td><td>All cards collect the full concatenated tensor \([t_1 \mid \dots \mid t_P] \in \mathbb{R}^M\)</td><td>\(\frac{P-1}{P} M \approx M\)</td></tr>
      <tr><td><strong>Broadcast</strong></td><td>Only the root holds tensor \(T \in \mathbb{R}^M\)</td><td>All nodes copy a full \(T\)</td><td>\(\frac{P-1}{P} M \approx M\)</td></tr>
    </tbody>
  </table>
  <p>
    Core identity: \(\text{All-Reduce} \equiv \text{Reduce-Scatter} + \text{All-Gather}\). ZeRO-3 and FSDP's parameter sharding is exactly All-Reduce split into these two half-steps.
  </p>
</section>

<p>
  <strong>One-sentence intuition</strong>: splitting a two-layer MLP into "column-cut layer 1 → element-wise activation → row-cut layer 2" is like two chefs each chopping and seasoning half the ingredients independently before pouring both bowls into one pot — the whole two-layer block needs only <strong>1 All-Reduce</strong> at the end (the exact trick behind NVIDIA <strong>Megatron-LM</strong> and <strong>Llama 3</strong> running TP=8 inside an 8-GPU H100 node). Expand below if you want to verify every number on a 4×4 matrix.
</p>

<div class="acc" data-t="Optional · Hand check: Megatron-LM tensor parallelism on a 4×4 matrix" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad B: Megatron-LM tensor parallelism with tiny numbers (4×4 matrix)</h4>
  <p>
    A two-layer MLP is \(Y = \sigma(X W_1) W_2\), with \(\sigma\) an element-wise activation (ReLU / GeLU).
    Let device count \(P=2\) (GPU 0 and GPU 1), dimensions \(b=4, d=4, d_{ff}=4\).
    The input is a \(4 \times 4\) integer matrix:
  </p>
  \[ X = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 2 & 0 & 1 \\ 1 & 1 & 1 & 0 \\ 0 & 0 & 2 & 1 \end{bmatrix} \]
  <p>
    <strong>Weight-splitting plan:</strong> first layer \(W_1\) uses <strong>column partition</strong>, second layer \(W_2\) uses <strong>row partition</strong>:
  </p>
  \[ W_1 = [W_{1,1} \mid W_{1,2}], \qquad W_{1,1} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad W_{1,2} = \begin{bmatrix} 0 & 2 \\ 1 & 0 \\ 0 & 1 \\ 1 & 0 \end{bmatrix} \]
  \[ W_2 = \begin{bmatrix} W_{2,1} \\ W_{2,2} \end{bmatrix}, \qquad W_{2,1} = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{bmatrix}, \quad W_{2,2} = \begin{bmatrix} 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix} \]
  <p><strong>Scratch step 1: GPU 0 and GPU 1 compute layer 1 locally in parallel (zero communication)</strong></p>
  <p>
    GPU 0 independently computes \(Z_1 = X W_{1,1} \in \mathbb{R}^{4 \times 2}\):
  </p>
  \[ Z_1 = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 2 & 0 & 1 \\ 1 & 1 & 1 & 0 \\ 0 & 0 & 2 & 1 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 0 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 1+1 & 0 \\ 0 & 2+1 \\ 1+1 & 1 \\ 2 & 1 \end{bmatrix} = \begin{bmatrix} 2 & 0 \\ 0 & 3 \\ 2 & 1 \\ 2 & 1 \end{bmatrix} \]
  <p>
    GPU 1 independently computes \(Z_2 = X W_{1,2} \in \mathbb{R}^{4 \times 2}\):
  </p>
  \[ Z_2 = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 2 & 0 & 1 \\ 1 & 1 & 1 & 0 \\ 0 & 0 & 2 & 1 \end{bmatrix} \begin{bmatrix} 0 & 2 \\ 1 & 0 \\ 0 & 1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 0 & 2+1 \\ 2+1 & 0 \\ 1 & 2+1 \\ 1 & 2 \end{bmatrix} = \begin{bmatrix} 0 & 3 \\ 3 & 0 \\ 1 & 3 \\ 1 & 2 \end{bmatrix} \]
  <p><strong>Scratch step 2: the element-wise activation passes through mathematically (the key to zero communication)</strong></p>
  <p>
    Take activation \(\sigma(z) = \max(0, z)\) (ReLU). Since all elements of \(Z_1, Z_2\) are nonnegative, after activation \(H_1 = \sigma(Z_1) = Z_1, H_2 = \sigma(Z_2) = Z_2\).
    <strong>Mathematical inspection:</strong> because the activation acts element-wise, column concatenation strictly commutes with the nonlinear function:
  </p>
  \[ \sigma([Z_1 \mid Z_2]) = [\sigma(Z_1) \mid \sigma(Z_2)] = [H_1 \mid H_2] \]
  <p>
    This means: <strong>the two cards never need to gather and concatenate \(Z_1\) and \(Z_2\)</strong>; they can apply activation directly to their local intermediate tensors in their own VRAM.
  </p>
  <p><strong>Scratch step 3: layer 2 row-cut local matrix multiplication (zero communication)</strong></p>
  <p>
    GPU 0 holds \(H_1 \in \mathbb{R}^{4 \times 2}\) and row-cut weight \(W_{2,1} \in \mathbb{R}^{2 \times 4}\), computing partial product \(Y_1 = H_1 W_{2,1} \in \mathbb{R}^{4 \times 4}\) independently:
  </p>
  \[ Y_1 = \begin{bmatrix} 2 & 0 \\ 0 & 3 \\ 2 & 1 \\ 2 & 1 \end{bmatrix} \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 2 & 0 & 2 & 0 \\ 0 & 3 & 0 & 3 \\ 2 & 1 & 2 & 1 \\ 2 & 1 & 2 & 1 \end{bmatrix} \]
  <p>
    GPU 1 holds \(H_2 \in \mathbb{R}^{4 \times 2}\) and row-cut weight \(W_{2,2} \in \mathbb{R}^{2 \times 4}\), computing partial product \(Y_2 = H_2 W_{2,2} \in \mathbb{R}^{4 \times 4}\) independently:
  </p>
  \[ Y_2 = \begin{bmatrix} 0 & 3 \\ 3 & 0 \\ 1 & 3 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix} = \begin{bmatrix} 0 & 0 & 3 & 3 \\ 3 & 3 & 0 & 0 \\ 1 & 1 & 3 & 3 \\ 1 & 1 & 2 & 2 \end{bmatrix} \]
  <p><strong>Scratch step 4: a single All-Reduce aggregates the full output</strong></p>
  <p>
    By block matrix multiplication, the global full output is exactly the algebraic sum of the two cards' partial products:
  </p>
  \[ Y = H W_2 = [H_1 \mid H_2] \begin{bmatrix} W_{2,1} \\ W_{2,2} \end{bmatrix} = H_1 W_{2,1} + H_2 W_{2,2} = Y_1 + Y_2 \]
  \[ Y = \begin{bmatrix} 2 & 0 & 2 & 0 \\ 0 & 3 & 0 & 3 \\ 2 & 1 & 2 & 1 \\ 2 & 1 & 2 & 1 \end{bmatrix} + \begin{bmatrix} 0 & 0 & 3 & 3 \\ 3 & 3 & 0 & 0 \\ 1 & 1 & 3 & 3 \\ 1 & 1 & 2 & 2 \end{bmatrix} = \begin{bmatrix} 2 & 0 & 5 & 3 \\ 3 & 6 & 0 & 3 \\ 3 & 2 & 5 & 4 \\ 3 & 2 & 4 & 3 \end{bmatrix} \]
  <p>
    <strong>Algebraic conclusion: why must it be "column cut + row cut"?</strong>
    Reverse the order to "row cut + column cut": layer 1's row-cut output is \(X_1 W_{1,1} + X_2 W_{1,2}\), and since a nonlinear activation is not distributive over addition (\(\sigma(u + v) \neq \sigma(u) + \sigma(v)\)), you must force an All-Reduce before the activation; after layer 2's column cut another communication is needed, so the two-layer MLP forward would need 2 communications.
    The <strong>"column-cut \(W_1\) \(\to\) element-wise activation \(\to\) row-cut \(W_2\)" design exploits the activation's commutativity with column concatenation, pushing all communication to the end of layer 2 so the whole MLP block needs only 1 All-Reduce</strong>.
  </p>
</section>
  </div>
</div>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad C: 3D-parallel VRAM and communication algebra</h4>
  <p>
    Let total model parameters be \(\Phi\) (stored in 16-bit float, 2 bytes each), hidden dimension \(d\), layer count \(L\), sequence length \(S\), per-card micro-batch \(b\).
    The cluster uses a 3D topology: tensor parallelism degree \(t\) (TP), pipeline degree \(p\) (PP), data parallelism degree \(d_p\) (DP), total GPUs \(N_{\text{gpu}} = t \cdot p \cdot d_p\).
  </p>
  <p><strong>1. Per-card VRAM algebra (four terms):</strong></p>
  <ul>
    <li><strong>Parameters:</strong> full parameters split by TP (columns/rows) and PP (layers), so per-card VRAM is:
      \[ M_{\text{param}} = \frac{2\Phi}{t \cdot p} \quad (\text{bytes}) \]
    </li>
    <li><strong>Gradients:</strong> corresponding fp16/bf16 gradient VRAM in backward:
      \[ M_{\text{grad}} = \frac{2\Phi}{t \cdot p} \quad (\text{bytes}) \]
    </li>
    <li><strong>Optimizer states (AdamW):</strong>
      standard AdamW keeps fp32 master weights (4 bytes), fp32 first moment (4 bytes), fp32 second moment (4 bytes) — 12 bytes/parameter.
      Under pure TP+PP that is \(\frac{12\Phi}{t \cdot p}\); with ZeRO-1 / FSDP optimizer-state sharding, states are spread along DP:
      \[ M_{\text{opt}} = \frac{12\Phi}{t \cdot p \cdot d_p} = \frac{12\Phi}{N_{\text{gpu}}} \quad (\text{bytes}) \]
    </li>
    <li><strong>Activation VRAM:</strong>
      under selective activation recomputation, attention and MLP linear projections are freed and only necessary inputs kept, so per-card activation is:
      \[ M_{\text{act}} \approx \frac{L}{p} \cdot \frac{b \cdot S \cdot d}{t} \cdot c_{\text{act}} \quad (\text{bytes}) \]
      where \(c_{\text{act}}\) is the retained-tensor constant per layer (usually about 10–14 bytes); the \(/t\) term only holds with Sequence Parallel enabled — under plain TP activations are still fully copied.
    </li>
  </ul>
  <p><strong>2. Communication algebra and topology-mapping principle:</strong></p>
  <p>Unit convention: \(\Phi\) is total parameter count (as in \(M_{\text{param}}\) above), \(c\) is bytes per element (bf16 \(c = 2\), fp32 \(c = 4\)); all byte counts below are written as element count \(\times\, c\), never mixed with bare numbers.</p>
  <table class="tbl small">
    <thead><tr><th>Parallelism dimension</th><th>Communication frequency per step</th><th>Per-card per-step communication algebra</th><th>Hardware mapping requirement and reason</th></tr></thead>
    <tbody>
      <tr><td><strong>TP (tensor)</strong></td><td>2 times per layer (\(2L\) All-Reduces, forward count; doubled including backward)</td><td>\(2L \cdot 2 \frac{t-1}{t} \cdot b S d \times c\) bytes</td><td><strong>Must stay inside one machine's NVLink domain (900 GB/s)</strong>. Cross-machine over IB (50 GB/s) makes per-step communication over 5× the compute time.</td></tr>
      <tr><td><strong>PP (pipeline)</strong></td><td>Only boundary activations and gradients at stage boundaries, 1 forward + 1 backward per micro-batch</td><td>\(2 \cdot m \cdot b S d \times c\) bytes (\(m\) = micro-batch count)</td><td><strong>Suits cross-machine (InfiniBand)</strong>. Volume is tiny, only one layer's output, but the bubble rate \(\frac{p-1}{m+p-1}\) must be compressed by increasing \(m\).</td></tr>
      <tr><td><strong>DP (data)</strong></td><td>One gradient All-Reduce at the end of each backward step</td><td>\(2 \frac{d_p-1}{d_p} \cdot \frac{c\,\Phi}{t \cdot p}\) bytes</td><td><strong>Suits cross-node / between racks</strong>. Volume depends only on parameter count, not context length \(S\), and can fully overlap with backward compute.</td></tr>
    </tbody>
  </table>
</section>

<h3>3. Selection order (follow this order; do not skip)</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you have computed the communication volume of each cut.
  <strong>What this section adds:</strong> turn the choice into an ordered checklist.
  <strong>How to read it:</strong> short, but this is the page to copy from this chapter; get the order wrong and all later tuning is wasted.
</p>
<div class="flow">
  <div class="nd hi">1. Fits on one card?</div><div class="ar">→</div>
  <div class="nd">DDP + gradient accumulation</div><div class="ar">→</div>
  <div class="nd hi">2. Does not fit?</div><div class="ar">→</div>
  <div class="nd">FSDP / ZeRO-3</div><div class="ar">→</div>
  <div class="nd hi">3. Still not enough?</div><div class="ar">→</div>
  <div class="nd">TP (in-node) + PP (cross-node)</div>
</div>
<p>
  The practical combination is usually: <strong>TP=8 (in-node) × PP=2–8 (cross-node) × DP = the rest</strong>.
  For an individual researcher, usually only the first two levels are available (single-card LoRA, or a small FSDP model on cloud) —
  <em>knowing the later levels is for reading big labs' training reports, not for reproducing them yourself.</em>
</p>

<h3>4. Writing it in JAX: putting the cut into the "type"</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you can now pick a parallelism strategy, but have not seen what it looks like in code.
  <strong>What this section adds:</strong> a different way of writing — make the split part of the array type.
  <strong>How to read it:</strong> just follow the two words <code>Mesh</code> and <code>PartitionSpec</code>; if you are not using JAX now, skip this section.
</p>
<p>
  The philosophical difference between JAX and PyTorch is clearest in parallelism. PyTorch needs explicit insertion of collectives (or an FSDP wrapper class),
  while JAX <strong>declares sharding as part of the array type</strong>, and the XLA compiler inserts communication automatically (GSPMD).
</p>
<p>
  In frameworks like JAX and PyTorch DTensor, the essence of multi-card splitting takes two lines to state:
</p>
<p>\[ \text{Mesh}(\mathcal{D}_{\text{data}}, \mathcal{D}_{\text{model}}): \quad X \in \mathbb{R}^{B \times T \times d} \xrightarrow{\text{Sharding}} \{X^{(k)} \in \mathbb{R}^{\frac{B}{N_d} \times T \times d}\}_{k=1}^{N_d} \]</p>
<p>
  <strong>Line-by-line algebra</strong>: <code>PartitionSpec('data', None, None)</code> declares the tensor's physical sharding spec — the three elements map one-to-one to the three dimensions of this 3D tensor: the batch axis is cut along the device grid's <code>data</code> axis and distributed to cards, while sequence axis and feature/hidden axis stay whole and uncut; <code>jax.device_put</code> handles the memory mapping and device broadcast over the high-speed bus, so the developer never writes network sockets by hand.
</p>
<p>
  For the same model, switching to "8-way pure data parallelism" only requires changing <code>mesh</code> to <code>(8, 1)</code>,
  which is exactly what the tutorial means by: <em>JAX turns switching between sharding strategies into a one-line change</em>.
</p>

<h3>5. JAX ecosystem quick reference (vs PyTorch)</h3>
<table class="tbl small">
  <thead><tr><th>Feature</th><th>PyTorch</th><th>JAX</th></tr></thead>
  <tbody>
    <tr><td>Automatic differentiation</td><td><code>loss.backward()</code></td><td><code>jax.grad</code> / <code>nnx.value_and_grad</code></td></tr>
    <tr><td>Compilation and fusion</td><td><code>torch.compile</code></td><td><code>jax.jit</code> (XLA)</td></tr>
    <tr><td>Model definition</td><td><code>nn.Module</code></td><td>Flax NNX <code>nnx.Module</code></td></tr>
    <tr><td>Optimizer</td><td><code>torch.optim.AdamW</code></td><td>Optax <code>optax.adamw</code> (functional)</td></tr>
    <tr><td>Data pipeline</td><td><code>DataLoader</code></td><td>Grain (<code>grain.python</code>)</td></tr>
    <tr><td>Checkpoints</td><td><code>torch.save</code> / safetensors</td><td>Orbax</td></tr>
    <tr><td>Parallelism</td><td>DDP / FSDP / hand-written TP</td><td>Mesh + PartitionSpec (compiler inserts communication)</td></tr>
    <tr><td>Recomputation</td><td><code>torch.utils.checkpoint</code></td><td><code>jax.checkpoint</code> / <code>nnx.remat</code></td></tr>
    <tr><td>Hardware focus</td><td>NVIDIA GPU</td><td>Both TPU and GPU are natural</td></tr>
  </tbody>
</table>
<p>
  Recommended path: <a href="https://docs.jaxstack.ai/en/latest/JAX_for_LLM_pretraining.html" target="_blank" rel="noopener">JAX AI Stack's "Train a miniGPT language model with JAX"</a>
  is the only external tutorial in this course you should run line by line. It uses TinyStories data, Tiktoken tokenization, Grain loading,
  and does 4×2 mixed parallelism on a cloud TPU v5e-8. <strong>Note a real constraint: as of October 2025, cloud's free tier offers only a single-core TPU v5e-1, which cannot use SPMD multi-device parallelism</strong> —
  to experience multiple devices on cloud you need a higher-tier runtime or switch to cloud.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>OOM troubleshooting checklist (try in order)</h4>
  <ol>
    <li>First reduce <strong>batch size × sequence length</strong> (a linear factor for activations, most effective).</li>
    <li>Turn on <strong>activation recomputation</strong> (saves 60%–80% activation VRAM, costs about 30% compute).</li>
    <li>Turn on <strong>gradient accumulation</strong>: reach the same global batch with a smaller micro-batch.</li>
    <li>Switch <strong>optimizer</strong>: 8-bit Adam / Adafactor can cut optimizer moments from 8 bytes/parameter (first and second, excluding master weights) to 2 bytes (including fp32 master weights, from 12 bytes down to about 6).</li>
    <li>Move to <strong>FSDP / ZeRO-3</strong>, or LoRA/QLoRA (do not train most parameters).</li>
    <li>Still stuck? <em>The model is too big — use a smaller one.</em> Validating the method below 1B beats struggling with 7B.</li>
  </ol>
</section>

<h3>6. Parallel solution for ultra-long context: Ring Attention and context parallelism (CP)</h3>
<p class="bridge">
  <strong>Connecting back:</strong> the four earlier parallelisms (DP/TP/PP/ZeRO) cut samples, weights, and layers.
  <strong>What this section adds:</strong> when <strong>a single sequence's length \(L\) grows to 128K or even 1M tokens</strong> and even one sample's activations and KV will not fit on a card, you must cut along the sequence dimension — that is context parallelism (CP) and Ring Attention.
  <strong>How to read it:</strong> remember the two gears "ring conveyor hides communication + online Softmax allows out-of-order merging," then look at the causal mask's Zig-Zag balancing, and you will fully understand how million-token context is trained.
</p>
<p>
  <strong>Real-world anchors</strong>: <strong>Llama 3.1 405B</strong> used <strong>Context Parallelism (CP = 16)</strong> for its 128K long-context phase, and <strong>Gemini 1.5 Pro</strong> pushed context to 1–2 million tokens. The core underlying principle is <span class="t" data-tterm="Ring Attention" data-d="Split a long sequence across P cards forming a logical ring; each card keeps its own Query block and passes Key/Value blocks around like a conveyor belt, merging incrementally with online Softmax so communication fully overlaps compute.">Ring Attention</span>, proposed by UC Berkeley (Liu et al., 2023).
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Aha moment: why not Gather everyone's KV and compute? What is clever about the "ring conveyor"?</h4>
  <p>
    Suppose sequence length \(L = 128\text{K}\) split across \(P = 8\) cards, each holding \(c = L/P = 16\text{K}\) tokens' \((Q_i, K_i, V_i)\).
    To compute attention, \(Q_i\) on GPU \(i\) must do inner products with all \(K_0, \dots, K_7\) of the full sequence.
    If you clumsily run <code>All-Gather</code> first to assemble all 8 cards' KV, each card instantly needs to store the full 128K KV again and VRAM explodes — the split was wasted!
  </p>
  <p>
    <strong>Ring Attention's two genius gears mesh together</strong>:
  </p>
  <ol>
    <li><strong>Gear 1 (ring conveyor, compute hides communication)</strong>: logically connect the 8 cards in a ring. At step \(r\), GPU \(i\) <strong>simultaneously</strong> runs FlashAttention with its fixed local \(Q_i\) and the current \((K_{\text{cur}}, V_{\text{cur}}) \), <strong>and asynchronously</strong> sends the current \((K_{\text{cur}}, V_{\text{cur}})\) to the next card \((i+1)\bmod P\) while receiving the next block from the previous card \((i-1)\bmod P\). After \(P\) steps around the ring, each card stores only <strong>2 small blocks (current + prefetch buffer)</strong>, yet has seen all 128K of KV!</li>
    <li><strong>Gear 2 (online Softmax associativity)</strong>: Module 03's FlashAttention proved that by maintaining the current block's maximum \(m_i\) and exponential normalization denominator \(\ell_i\), local attention results can be merged incrementally by exact algebraic formulas regardless of which KV block you see first — mathematically <strong>bit-equivalent</strong> to computing globally in one pass (error only floating-point rounding)!</li>
  </ol>
</section>

<div class="flow">
  <div class="nd hi">GPU 0: keep \(Q_0\)<br/>compute \((Q_0, K_0, V_0)\)</div>
  <div class="ar">pass KV →</div>
  <div class="nd">GPU 1: keep \(Q_1\)<br/>compute \((Q_1, K_1, V_1)\)</div>
  <div class="ar">pass KV →</div>
  <div class="nd">… \(P\) steps around the ring …</div>
  <div class="ar">pass KV →</div>
  <div class="nd">Async-prefetch next KV each step<br/>exact online Softmax merge</div>
</div>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Hand-computing the communication-hiding threshold: how big must block length \(c\) be for communication time to vanish?</h4>
  <p>
    At each step around the ring, one GPU completes a \(c \times c\) self-attention block (forward \(QK^\top\) and \(PV\) together about \(4 c^2 d\) FLOPs) while sending one \((K_{\text{block}}, V_{\text{block}})\) over the interconnect ( \(2 c d\) bf16 elements, i.e. \(4 c d\) bytes):
  </p>
  \[ t_{\text{comp}} = \frac{4 c^2 d}{R_{\text{eff}}}, \qquad t_{\text{comm}} = \frac{4 c d}{B_{\text{net}}} \]
  <p>
    For communication to hide completely behind compute (\(t_{\text{comp}} \ge t_{\text{comm}}\)), cancel \(4 c d\) on both sides and get an extremely clean critical inequality:
  </p>
  \[ c \;\ge\; \frac{R_{\text{eff}}}{B_{\text{net}}} \]
  <p>
    <strong>Plug in real H100 hardware (NVLink one-way about 450 GB/s, bf16 effective compute about 500 TFLOPs/s)</strong>:
  </p>
  \[ c \;\ge\; \frac{5 \times 10^{14}\text{ FLOP/s}}{4.5 \times 10^{11}\text{ B/s}} \approx 1111\text{ tokens} \]
  <p>
    <strong>Aha conclusion</strong>: as long as each card's sequence slice \(c \ge 1111\) (say 128K split over 8 cards, each \(c = 16384 \gg 1111\)), <strong>compute grows quadratically \(O(c^2)\) while communication grows only linearly \(O(c)\)</strong> — the longer the sequence, the easier Ring Attention hides communication!
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>The causal-mask trap and Zig-Zag (snake) load balancing</h4>
  <p>
    If you place the first 1/8 of the sentence on GPU 0 and the last 1/8 on GPU 7 in order, the autoregressive causal mask (can only see earlier tokens) makes GPU 0's attention matrix almost empty, with only <strong>\(1/15\)</strong> of GPU 7's compute — 7 cards sit idle waiting for GPU 7!
  </p>
  <p>
    <strong>Real engineering fix (Zig-Zag Ring Attention, standard in Llama 3.1)</strong>: cut the sequence into \(2P\) blocks and pair first with last for each card — for \(P=4\) (8 blocks \(0..7\)), GPU 0 takes <code>(block 0, block 7)</code>, GPU 1 takes <code>(block 1, block 6)</code>, GPU 2 takes <code>(block 2, block 5)</code>, GPU 3 takes <code>(block 3, block 4)</code>.
    Each pair's average position is exactly \(3.5\), so every card's effective lower-triangular compute area is <strong>strictly equal</strong> and load imbalance instantly vanishes!
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Why is tensor parallelism usually used only within a single machine?</p>
  <ul class="opts">
    <li>Because cross-machine tensor parallelism is not supported</li>
    <li data-ok>It communicates activations every layer, with volume proportional to layer count, batch, and sequence length; cross-machine latency cancels the benefit</li>
    <li>Because it doubles the parameter count</li>
    <li>Because tensor parallelism only works for MoE</li>
  </ul>
  <p class="why">
    Data parallelism has only one gradient all-reduce per step (volume about \(2N\), independent of card count);
    tensor parallelism has \(2L = 64\) small activation communications per step: total volume grows with \(B\cdot S\) (about \(2.6\times 10^{9}\) elements at \(10^{4}\), roughly one fifth of \(2N\)),
    but high-frequency small packets cannot overlap with compute, so it needs high-bandwidth low-latency interconnects like NVLink.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">With pipeline parallelism split into \(p=8\) stages and \(m=8\) micro-batches, the bubble fraction is about?</p>
  <ul class="opts">
    <li>about 12.5%</li>
    <li data-ok>about 46.7%</li>
    <li>about 87.5%</li>
    <li>about 6.3%</li>
  </ul>
  <p class="why">
    \((p-1)/(m+p-1) = 7/15 \approx 46.7\%\). Nearly half the compute is wasted waiting.
    Increasing \(m\) (more micro-batches / gradient accumulation) is the only effective remedy: at \(m=64\) bubbles drop to about 10%.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">In JAX, declaring <code>PartitionSpec(None, 'model')</code> for a weight matrix means?</p>
  <ul class="opts">
    <li>The matrix is fully replicated to every device</li>
    <li data-ok>The first dimension is not split, the second is split along the grid's <code>model</code> axis (tensor parallelism)</li>
    <li>The matrix is not trained</li>
    <li>Split along the batch axis</li>
  </ul>
  <p class="why">
    <code>PartitionSpec</code>'s elements map one-to-one to tensor dimensions, and <code>None</code> means replication.
    That is exactly the tutorial's pattern of splitting weights along the <code>'model'</code> axis and activations along the <code>'batch'</code> axis;
    the remaining communication insertion is done by XLA's GSPMD compiler.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In Megatron-LM's two-layer MLP (\(Y = \sigma(X W_1) W_2\)), why does layer 1 \(W_1\) use column partition and layer 2 \(W_2\) row partition?</p>
  <ul class="opts">
    <li>Because row partition uses less VRAM than column partition</li>
    <li data-ok>Column-cut outputs concatenate naturally by column, and the element-wise activation satisfies \(\sigma([Z_1 \mid Z_2]) = [\sigma(Z_1) \mid \sigma(Z_2)]\) with no communication, joining naturally with layer 2's row partition sum, so the whole MLP block needs only 1 All-Reduce</li>
    <li>To split input \(X\) already in layer 1 to reduce communication</li>
    <li>Because layer 2 must do Softmax normalization</li>
  </ul>
  <p class="why">
    If you row-cut first, layer 1's output is the sum of two cards' partial sums; since nonlinear activation \(\sigma\) is not distributive over addition (\(\sigma(u+v) \neq \sigma(u)+\sigma(v)\)), you must force an All-Reduce before activation, so the two-layer MLP needs 2 communications total. Column-cut then row-cut elegantly avoids the pre-activation reduction.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">In a 3D parallel mix (parameter count \(\Phi = 70 \times 10^9\), \(TP=8, PP=4, DP=8\), 16-bit weights, ZeRO-1 optimizer-state sharding), the VRAM for AdamW optimizer state on one card (fp32 moments plus master weights, 12 bytes/parameter) is about?</p>
  <ul class="opts">
    <li>about 105 GB</li>
    <li>about 26.25 GB</li>
    <li data-ok>about 3.28 GB</li>
    <li>about 840 GB</li>
  </ul>
  <p class="why">
    Full AdamW optimizer state is \(12 \times 70\text{B} = 840\text{GB}\). Total GPUs are \(N_{\text{gpu}} = TP \times PP \times DP = 8 \times 4 \times 8 = 256\). With ZeRO-1, optimizer state shards evenly across all 256 cards: \(M_{\text{opt}} = 840\text{GB} / 256 \approx 3.28\text{GB}\). Versus \(840 / (8 \times 4) = 26.25\text{GB}\) without sharding, VRAM drops dramatically.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">In Ring Attention with a causal mask, why cut the sequence into \(2P\) blocks and pair first with last (Zig-Zag allocation) across \(P\) GPUs, instead of giving each card a continuous \(1/P\) in order?</p>
  <ul class="opts">
    <li>Because GPU VRAM cannot store continuous token indices</li>
    <li data-ok>Because the causal mask is a lower-triangular matrix: sequential splitting leaves early GPUs almost idle and late GPUs doing most of the compute; first-last pairing makes every card's lower-triangular compute area strictly equal, completely eliminating bubble waiting</li>
    <li>Because first-last pairing removes the online Softmax normalization step</li>
    <li>Because NVLink hardware only supports bidirectional even-numbered transfers</li>
  </ul>
  <p class="why">
    With sequential splitting, block 1 sees only itself (smallest area) and the last block sees all previous blocks (largest area), causing a severe weakest-link effect. Zig-Zag pairs block \(i\) with block \(2P-1-i\) onto the same card, making each card's total effective attention compute exactly equal — the standard practice for long-context training like Llama 3.1 405B.
  </p>
</div>

<div class="acc" data-t="Deep dive: a real parallelism recipe for a 7B model" data-badge="Engineering">
  <div class="acc-body">
    <p>Suppose 64 A100 80 GB cards, 8 cards per node over NVLink, InfiniBand between nodes:</p>
    <table class="tbl small">
      <thead><tr><th>Dimension</th><th>Value</th><th>Reason</th></tr></thead>
      <tbody>
        <tr><td>TP</td><td>8</td><td>Exactly fills the intra-node NVLink domain, so the most expensive communication never crosses machines</td></tr>
        <tr><td>PP</td><td>2–4</td><td>Small cross-machine volume; enough micro-batches to crush bubbles</td></tr>
        <tr><td>DP</td><td>the rest (64/(TP×PP))</td><td>Enlarge global batch for steadier convergence</td></tr>
        <tr><td>Optimizer state</td><td>ZeRO-1/2 (with DP)</td><td>Spread the 12 bytes/parameter (incl. fp32 master) so VRAM is not the bottleneck</td></tr>
        <tr><td>Activations</td><td>full recomputation</td><td>Activations are the only term that explodes with sequence length</td></tr>
      </tbody>
    </table>
    <p><strong>Key insight</strong>: a parallelism config is not "the more the better," but <em>keep the most expensive class of communication inside the fastest interconnect</em>.
    That sentence is the heart of performance engineering and applies to your single-machine experiments too: put the heaviest loop in memory and the most frequent accesses in cache.</p>
  </div>
</div>
`

});
