/* content-en/05-pretraining.js — Module 05: Pretraining */

COURSE.registerEn({

  id: "m5",

  title: "Pretraining",

  tags: ["Core", "Training", "Must do"],

  body: String.raw`
<p class="lead">
  Pretraining is the most expensive, least mysterious, and most failure-prone step in the whole pipeline.
  It does exactly four things: <strong>one loss function, one optimizer, one dataset, one learning-rate curve, then run for a long time</strong>.
  This module explains how to choose each step and where it will blow up.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Read symptoms in the training log before reading formulas</h4>
  <table class="tbl small">
    <thead><tr><th>Log symptom</th><th>Common cause</th><th>First check to do</th></tr></thead>
    <tbody>
      <tr><td>Loss becomes NaN</td><td>Precision overflow, learning rate too large, abnormal gradients</td><td>Switch to bf16, print gradient norm, temporarily lower learning rate</td></tr>
      <tr><td>Sudden loss spike</td><td>Dirty data, abnormally long sample, inconsistent state when resuming</td><td>Record the sample IDs, lengths, and token statistics of the spike batch</td></tr>
      <tr><td>Train loss drops, validation flat</td><td>Overfitting, data leakage, or validation set too small</td><td>Freeze the validation set, check duplicates and train/val split</td></tr>
      <tr><td>Loss barely moves</td><td>Label offset, learning rate too small, parameters not updating</td><td>Confirm targets are inputs shifted right by one, and check parameter gradients are nonzero</td></tr>
    </tbody>
  </table>
  <p>These symptoms transfer better than memorizing some optimal hyperparameter; formulas explain symptoms, but the troubleshooting order is what makes training actually work.</p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Beginner entry point</h4>
  <p>
    <strong>Core concept</strong>: pretraining optimizes a next-token prediction cross-entropy objective over trillions of unlabeled tokens across hundreds of thousands of stochastic gradient steps.<br />
    This lecture covers optimizer dynamics (AdamW), learning-rate schedules (warmup + cosine decay), mixed precision (BF16/FP16), and diagnosing training instabilities (loss spikes and gradient explosion).<br />
    <strong>What you can answer afterwards</strong>: what to do when loss jumps from 2.1 to 3.6? Why train in bf16 rather than fp16? Why an individual cannot pretrain a 7B model?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    From randomly initialized weights to a model that writes code and reasons — what happens in between?
    The answer is not some trick; it is <strong>repeating "predict the next token" hundreds of thousands of steps</strong>,
    carefully keeping the loss from exploding at each step.
  </p>
</section>

<h3>1. The pipeline at a glance</h3>
<div class="flow">
  <div class="nd">Raw corpus</div><div class="ar">→</div>
  <div class="nd">Quality filtering</div><div class="ar">→</div>
  <div class="nd">Deduplication (MinHash)</div><div class="ar">→</div>
  <div class="nd">Tokenize + pack</div><div class="ar">→</div>
  <div class="nd hi">Training loop</div><div class="ar">→</div>
  <div class="nd">Annealing / long context</div><div class="ar">→</div>
  <div class="nd">Instruction fine-tuning</div>
</div>
<dl class="kv">
  <dt>Quality filtering</dt><dd>Heuristic rules (length, symbol ratio, repetition rate) + classifier scoring; this step usually decides the model's ceiling</dd>
  <dt>Deduplication</dt><dd>Near-dedup noticeably reduces verbatim memorization and lets limited compute see more distinct content</dd>
  <dt>Packing</dt><dd>Join multiple documents into fixed-length sequences; attention masks must isolate documents, or the model learns false cross-document associations</dd>
  <dt>Annealing</dt><dd>At the end of training, use high-quality data (code, math, curated web) and lower the learning rate — the best value-per-effort move for downstream performance</dd>
</dl>

<h3>2. Optimizers: AdamW and its modern alternatives</h3>
<p class="bridge">
  <strong>Connecting back:</strong> the last section laid out every stage of the pretraining pipeline.
  <strong>What this section adds:</strong> the one stage that decides "can this even train" — how parameters are actually updated.
  <strong>How to read it:</strong> two things are enough: why momentum needs bias correction and why \(\beta_2\) dropped from 0.999 to 0.95; the rest is variant comparison.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Notation bridge: unpacking AdamW's symbols</h4>
  <ul>
    <li><strong>\(\theta_t\) and \(\theta_{t-1}\)</strong>: all the model's weight parameter matrices at step \(t\) and \(t-1\) (attention and FFN matrices, etc.);</li>
    <li><strong>\(g_t = \nabla_\theta \mathcal{L}\)</strong>: the instantaneous gradient vector on the current mini-batch, pointing in the direction of steepest loss increase;</li>
    <li><strong>\(m_t\) (first moment)</strong>: like a "ball with inertia," it smooth-filters single-batch noise with decay \(\beta_1 = 0.9\), preserving the historical velocity direction;</li>
    <li><strong>\(v_t\) (second moment)</strong>: the uncentered variance of gradients, accumulating each coordinate's oscillation amplitude with decay \(\beta_2 = 0.95\);</li>
    <li><strong>\(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}\)</strong>: the core adaptive step — frequently oscillating parameters are divided by a larger \(\sqrt{\hat v_t}\) (small steps, prevent explosions), flat sparse parameters by a smaller \(\sqrt{\hat v_t}\) (larger steps, faster), with \(\epsilon = 10^{-8}\) preventing division by zero;</li>
    <li><strong>\(\lambda \, \theta_{t-1}\) and \(\eta\)</strong>: \(\eta\) is the global learning rate, \(\lambda = 0.1\) the decoupled weight-decay coefficient (note: with adaptive optimizers like Adam it is not the same as L2 regularization added to the loss) — gently pulling down absolute parameter values to prevent overfitting.</li>
  </ul>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>The AdamW update</h4>
  \[
  m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad
  v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
  \]
  \[
  \hat m_t = \frac{m_t}{1-\beta_1^{t}}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^{t}}, \qquad
  \theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\right)
  \]
  <p>
    Intuition: \(m\) is the first moment (smoothed gradient direction), \(v\) the second moment (per-coordinate adaptive step scaling),
    bias correction keeps early training from diverging, and \(\lambda\) is <strong>decoupled</strong> weight decay (AdamW's key change over Adam).
  </p>
  <p>Common LLM pretraining values: \(\beta_1 = 0.9\), \(\beta_2 = 0.95\), \(\epsilon = 10^{-8}\), \(\lambda = 0.1\), gradient-clipping norm \(1.0\).
  Note \(\beta_2 = 0.95\) rather than 0.999 — in long-sequence training 0.999 makes the second moment react too slowly.</p>
  <p>
    New trends: <strong>Muon</strong> (orthogonalizes the momentum matrix, replacing Adam on 2D parameters) and
    <strong>Adafactor / Lion</strong> (save VRAM). Their goal is the same: more stable or less state-heavy at equal compute.
  </p>
</section>

<h4>2.1 Bias correction: what those \(1-\beta^t\) actually fix</h4>
<p>
    Momentum \(m\) starts at 0. At step one \(m_1 = (1-\beta_1)g_1\), only 10% of the true gradient (\(\beta_1 = 0.9\));
    step two \(m_2 = 0.9\,m_1 + 0.1\,g_2\), still dragged down by the initial value.
    If you used \(m_t\) directly as the gradient, the effective step size early in training would be artificially small.
</p>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Warm up with a scalar: the first step's momentum is flattened 10×</h4>
  <p>Let first-step gradient \(g_1 = 5\), \(\beta_1 = 0.9\), initial \(m_0 = 0\), so \(m_1 = 0.9 \times 0 + 0.1 \times 5 = 0.5\) — one tenth of the true gradient.</p>
  <p>Bias correction divides it back: \(0.5 / (1 - 0.9) = 0.5 / 0.1 = 5\), exactly restored. Without correction, the effective learning rate for the first few hundred warmup steps is artificially an order of magnitude smaller; the flat opening of a loss curve is mostly this.</p>
  <p>LLM payoff: this is why warmup must be read together with bias correction — it saves the GPU hours you would spend blowing up and restarting in the first few thousand steps.</p>
</section>
<p>Unroll the recursion to see how big the bias is (where \(\mathbb{E}[\cdot]\) denotes mathematical expectation):</p>
\[ m_t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i}\,g_i
   \qquad\Longrightarrow\qquad
   \mathbb{E}[m_t] = \big(1-\beta_1^{\,t}\big)\,\mathbb{E}[g] \]
<p>
  So the expectation of \(m_t\) differs from the true gradient by a factor \((1-\beta_1^t)\); divide by it for an unbiased estimate:
  \(\hat m_t = m_t/(1-\beta_1^t)\). As \(t\) grows, \(\beta_1^t \to 0\) and the correction fades automatically —
  so bias correction <strong>only affects the first few thousand steps</strong>, but that is exactly when loss is most likely to explode.
  The \(v\) correction works the same way, with \(1-\beta_2^t\).
</p>

<h4>2.2 Why LLMs use \(\beta_2 = 0.95\) while vision models often use 0.999</h4>
<p>
  \(\beta_2\) sets the memory length of the "moving average of squared gradients," with characteristic time about \(1/(1-\beta_2)\) steps:
</p>
<table class="tbl small">
  <thead><tr><th>\(\beta_2\)</th><th>Memory length</th><th>Consequence</th></tr></thead>
  <tbody>
    <tr><td>0.999</td><td>about 1000 steps</td><td>Slow to react to changes in gradient scale; lags in LLM training with long sequences and heterogeneous gradients</td></tr>
    <tr><td><strong>0.95</strong></td><td>about 20 steps</td><td>Tracks gradient-scale changes quickly; the common value since GPT-3</td></tr>
  </tbody>
</table>
<p>
  The GPT-3 paper's recipe is \(\beta_1 = 0.9\), \(\beta_2 = 0.95\), \(\epsilon = 10^{-8}\),
  with gradient clipping (norm 1.0) and weight decay 0.1. Those numbers were reused by many open models,
  so you will see them in almost every LLM training script.
</p>

<h4>2.3 Gradient accumulation: simulating a large batch with small VRAM</h4>
<p>When VRAM is short, instead of one big-batch forward, do several small ones, accumulate gradients, then update:</p>
\[ B_{\text{global}} = B_{\text{micro}} \times N_{\text{accum}} \times N_{\text{DP}} \]
<p>
  For example "micro-batch 4 × accumulation 8 × data parallelism 8 cards = global batch 256".
  <strong>Why is it almost equivalent to truly using batch 256?</strong> Because loss is an average per token and gradients are linear:
  computing gradients for 8 small batches then summing (dividing by total tokens) gives the same gradient as one big batch.
</p>
<p><strong>But three details make it "almost" and not "completely" equivalent:</strong></p>
<ol>
  <li><strong>Dropout masks differ</strong>: each micro-batch samples independently; a big batch samples once.</li>
  <li><strong>Fewer optimizer steps</strong>: for the same amount of data, parameter updates drop by a factor of \(N_{\text{accum}}\).
      If the learning rate is not adjusted accordingly, the convergence trajectory differs.</li>
  <li><strong>Normalization method</strong>: if your loss is summed per sample rather than averaged per token, accumulation changes the effective learning rate.
      Per-token averaging is standard in LLM training, so this is usually fine; models with BatchNorm break here
      (Transformers use LayerNorm/RMSNorm, so they are safe).</li>
</ol>

<h4>2.4 Who is who in mixed precision</h4>
<table class="tbl small">
  <thead><tr><th>Object</th><th>Precision</th><th>Bytes per parameter</th><th>Why</th></tr></thead>
  <tbody>
    <tr><td>Forward/backward weights, gradients</td><td>bf16</td><td>2 / 2</td><td>Matrix multiply is fastest this way</td></tr>
    <tr><td>Optimizer states (\(m\), \(v\))</td><td>fp32</td><td>8</td><td>Accumulators need precision or updates jitter</td></tr>
    <tr><td>fp32 master weight copy</td><td>fp32</td><td>4</td><td>Updates happen in fp32 so small steps are not eaten by bf16 rounding</td></tr>
    <tr><td><strong>Total</strong></td><td></td><td><strong>2 + 2 + 8 + 4 = 16</strong></td><td>That is where "training VRAM = 16 bytes/parameter" comes from</td></tr>
  </tbody>
</table>
<p>
  Note: the table covers "resident parameters"; activations are a separate live quantity, of order \(B \cdot T \cdot L \cdot d\) times bytes per element,
  growing linearly with batch, sequence length, layers, and width — in long-context training activations are the VRAM killer; see Module 08's KV cache accounting.
</p>
<p>
  <strong>loss scaling is only needed with fp16</strong>: fp16 has just 5 exponent bits, smallest normal number about \(6\times10^{-5}\),
  so small gradients underflow to zero. The trick is to scale loss up by \(2^{k}\) and divide back after backward.
  bf16 has the same exponent bits as fp32 (8), plenty of dynamic range, so none of this is needed —
  that is why it has almost completely replaced fp16 in LLM training.
  <strong>Real-world case</strong>: in Meta's public 2022 logbook for <strong>OPT-175B</strong> (trained primarily in fp16), engineers had to manually intervene on dozens of NaN crashes and restarts; later runs like <strong>Llama 3</strong> and <strong>Qwen 2.5</strong> moved to bf16 for rock-solid stability, and <strong>DeepSeek-V3</strong> pushed matrix multiplies further to block-scaled fp8.
</p>

<h3>3. Learning-rate curves: warmup + cosine</h3>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Notation bridge: the cosine-annealing piecewise function</h4>
  <ul>
    <li><strong>\(t\) and \(T\)</strong>: \(t\) is the current training step, \(T\) the planned total steps (say 100,000);</li>
    <li><strong>\(t_{\text{warm}}\)</strong>: warmup steps, usually 1%–2% of total (say the first 2,000);</li>
    <li><strong>\(\eta_{\max}\) and \(\eta_{\min}\)</strong>: peak maximum learning rate (say \(3 \times 10^{-4}\)) and annealed floor minimum (usually 10% of peak, e.g. \(3 \times 10^{-5}\));</li>
    <li><strong>Why \(\frac{1}{2}(1 + \cos(\dots))\)</strong>: cosine is 1 at \(\theta = 0\), so \(\frac{1}{2}(1+1) = 1\) starts smoothly at the peak; at \(\theta = \pi\) it is \(-1\), so \(\frac{1}{2}(1-1) = 0\) lands smoothly at the floor — the whole curve is a smooth S-shaped gentle decline.</li>
  </ul>
</section>

\[
\eta(t) = \begin{cases}
\eta_{\max}\cdot \dfrac{t}{t_{\text{warm}}} & t &lt; t_{\text{warm}} \\
\eta_{\min} + \tfrac{1}{2}(\eta_{\max}-\eta_{\min})\left(1+\cos\left(\pi \dfrac{t-t_{\text{warm}}}{T-t_{\text{warm}}}\right)\right) & t \ge t_{\text{warm}}
\end{cases}
\]
<ul>
  <li><strong>Why warmup</strong>: early gradient directions are unreliable and the optimizer's second-moment estimates are inaccurate; a large learning rate right away diverges. Typical warmup is 0.5%–2% of total steps.</li>
  <li><strong>Why cosine</strong>: small steps at the end let the model settle into a flatter region, making downstream fine-tuning steadier.</li>
  <li><strong>Learning rate vs other hyperparameters</strong>: when batch size doubles, learning rate usually scales proportionally or by square root; peak learning rate scales roughly as \(1/\sqrt{d}\) with model width.</li>
</ul>



<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Three typical explosions and how to handle them</h4>
  <ol>
    <li><strong>Loss spike</strong>: suddenly jumps from 2.1 to 3.5 and does not come back.
         Handle: roll back to a checkpoint a few steps before the spike → skip that data → lower learning rate → strengthen gradient clipping.
         <em>Do not tough it out</em>; the model usually does not recover by itself.</li>
    <li><strong>Gradient explosion / NaN</strong>: usually fp16 overflow or learning rate too large. Switching to bf16 (same dynamic range as fp32) usually fixes it directly.</li>
    <li><strong>Loss not dropping</strong>: check in probability order — labels offset? learning rate too small/large? warmup too long? weight initialization abnormal? tokenization correct (decode a few samples and look)?</li>
  </ol>
</section>

<h3>4. Mixed precision: why bf16 rather than fp16</h3>
<table class="tbl small">
  <thead><tr><th>Format</th><th>Bits</th><th>Exponent / mantissa</th><th>Behavior in LLM training</th></tr></thead>
  <tbody>
    <tr><td>fp32</td><td>32</td><td>8 / 23</td><td>Baseline, high VRAM and bandwidth cost</td></tr>
    <tr><td>fp16</td><td>16</td><td>5 / 10</td><td>Needs loss scaling, easy to overflow/underflow</td></tr>
    <tr><td><strong>bf16</strong></td><td>16</td><td>8 / 7</td><td>Same dynamic range as fp32, almost no special handling → <strong>default choice</strong></td></tr>
    <tr><td>fp8</td><td>8</td><td>4–5 / 2–3</td><td>On H100 and newer can halve bandwidth again; needs per-tensor scaling</td></tr>
  </tbody>
</table>
<p>Standard recipe: <strong>weights, gradients, activations in bf16; optimizer states and master weights in fp32</strong>. Loss is computed in fp32.</p>

<h3>5. Scaling laws: how much data and compute to use</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know where bf16 and fp32 each belong.
  <strong>What this section adds:</strong> given a compute budget, how to split it between parameters and data.
  <strong>How to read it:</strong> memorize \(D \approx 20N\) first, then see why modern models deliberately "overtrain"; the Lagrange derivation is in the collapsible block, skippable on the first pass.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Optimal parameter ratio and the physical origin of 6ND</h4>
  <p>
    <strong>Why is total training compute \(C \approx 6ND\)?</strong><br />
    For each token in the forward pass, each parameter does 1 multiply and 1 add, costing <strong>\(2ND\) FLOPs</strong>; the backward pass computes gradients for weights and gradients w.r.t. previous-layer activations, twice the forward, i.e. <strong>\(4ND\) FLOPs</strong>. Adding them, one full iteration is exactly \(2ND + 4ND = \mathbf{6ND}\) FLOPs.
  </p>
  <p>Chinchilla's core result: under a fixed compute budget, optimal parameter count and data size satisfy</p>
  \[ N_{\text{opt}} \approx \frac{D}{20} \qquad\Longleftrightarrow\qquad D_{\text{opt}} \approx 20\,N \]
  <p>That means a 7B model needs about 140B tokens to be "compute-optimal." But <strong>modern models universally go far beyond this ratio</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Model</th><th>Parameters</th><th>Training tokens</th><th>D/N</th><th>Why overtrain</th></tr></thead>
    <tbody>
      <tr><td>Chinchilla optimal</td><td>—</td><td>—</td><td>≈ 20</td><td>Least training compute</td></tr>
      <tr><td>Llama-3-8B</td><td>8 B</td><td>≈ 15 T</td><td>≈ 1875</td><td>Inference cost far exceeds training cost; better to spend more at training time</td></tr>
    </tbody>
  </table>
  <p>
    The overtraining trade-off can be computed: training compute \(C_{\text{train}} \approx 6ND\) is a one-time cost,
    while inference cost is proportional to usage. When a model will be called over \(10^{12}\) times, making \(N\) smaller and \(D\) bigger is almost always worth it.
    <strong>This line of reasoning is worth writing into your application materials — it shows the ability to "use calculus to make engineering decisions."</strong>
  </p>
</section>

<p><strong>Conclusion first, derivation later</strong>: under budget \(C = 6ND\), the optimal ratio is \(D \approx 20N\) (7B with about 140B tokens).
The Lagrange multiplier \(\lambda\) is just an accounting tool here: it folds the constraint \(ND = K\) into the objective so you can differentiate w.r.t. \(N\) and \(D\) separately to find the extremum; after eliminating \(\lambda\), what remains is the ratio formula.
Remember that conclusion and the budget math in 5.1; the full derivation below is optional, skippable on the first pass.
LLM payoff: back out \(N_{\text{opt}} \approx \sqrt{C/120}\) from a budget and you know at a glance how many cards to request.</p>

<div class="acc" data-t="Optional · Second pass: the Lagrange derivation of Chinchilla's optimal ratio" data-badge="Optional">
  <div class="acc-body">

  </div>
</div>

<h4>5.1 The paper's own words and "how to use it"</h4>
<p>
  The Chinchilla paper (Hoffmann et al., NeurIPS 2022, trained over 400 models) says in its abstract:
  <em>"for compute-optimal training, the model size and the number of training tokens should be scaled equally:
  for every doubling of model size the number of training tokens should also be doubled."</em>
  — double model size, double training tokens. Its own Chinchilla is 70B parameters and 1.4T tokens,
  ratio ≈ 20, which is where "\(D_{\text{opt}} \approx 20N\)" comes from.
</p>
<p><strong>Turning it into a usable tool:</strong> combine \(C \approx 6ND\) with \(D = 20N\) to get</p>
\[ D = 20N \;\Longrightarrow\; C \approx 6N(20N) = 120N^2
   \;\Longrightarrow\; N_{\text{opt}} \approx \sqrt{C/120} \]
<p>
  For example, with compute budget \(C = 10^{22}\) FLOPs, \(N \approx \sqrt{10^{22}/120} \approx 9.1\times10^{9}\) (about 9B parameters),
  with \(D \approx 1.8\times10^{11}\) (about 180B tokens). Check: \(6 \times 9.1\times10^{9} \times 1.8\times10^{11} \approx 10^{22}\) ✓.
  <strong>Those two numbers are the answer to "given this compute, how big a model and how much data."</strong>
</p>
<p>
  But remember this is <em>training-compute optimal</em>, not <em>total-cost optimal</em>. When a model is inferred repeatedly,
  shrinking \(N\) and growing \(D\) makes inference cheaper — exactly why Llama-3-8B uses about 15T tokens (\(D/N \approx 1900\)),
  far beyond the Chinchilla ratio. That trade-off becomes clearer in Module 23's cost framework.
</p>

<h4>5.2 MFU: converting "how fast it runs" into "how much compute you used"</h4>
<p>In practice all you measure is elapsed time, not FLOPs. Invert it to get model FLOPs utilization:</p>
\[ \text{MFU} \;=\; \frac{6\,N\,D / t}{\text{peak FLOPs/s}} \]
<p>
  Practical trick: training logs usually include <code>tokens/s</code>, so real compute per second \(= 6 \times N \times (\text{tokens/s})\).
  For example a 7B model at 12,000 tokens/s gives \(6\times7\times10^{9}\times1.2\times10^{4} \approx 5.0\times10^{14}\) FLOP/s;
  if hardware bf16 peak is \(3.1\times10^{14}\) (A100), this exceeds peak — meaning the model is MoE
  or you used faster hardware, and you need to recalculate using <em>active parameter count</em>. This self-check — "if you compute over 100% you used the wrong parameters" —
  is MFU's most valuable feature.
</p>
  <p>Empirical ranges: 35%–48% for dense-model pretraining, lower for fine-tuning and inference; above 60% first suspect a bad number.</p>

<h4>5.3 The three data-side things that really decide the ceiling</h4>
<ol>
  <li><strong>Near-deduplication</strong>: use MinHash/SimHash-style methods to remove duplicate documents. Duplicates make the model memorize rather than generalize,
       and waste limited compute on the same content. In practice a substantial share of data can be removed.</li>
  <li><strong>Quality filtering</strong>: heuristics for length, symbol ratio, repetition rate, plus a classifier score.
       The gain here usually exceeds switching to a bigger model — <em>data quality is the ceiling; the model is just the way to approach it</em>.</li>
  <li><strong>Number of epochs</strong>: pretraining usually runs 1–4 epochs. Beyond that gains collapse and memorization worsens.
       For fine-tuning the rule is stricter: 1–3 epochs; more and it starts reciting the training set.</li>
</ol>

<h3>6. Budget estimation: from FLOPs to GPU-hours</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you now know how much data and compute to give a model.
  <strong>What this section adds:</strong> convert compute into real money — machine time and budget.
  <strong>How to read it:</strong> there is only one key variable, MFU; everything else is multiplication and division; treat it as "the discount rate on paper peak."
</p>
\[
\text{GPU-hours} \;=\; \frac{C}{\text{peak FLOPs/s} \times \text{MFU} \times 3600}
\]
<p>
  where <span class="t" data-tterm="MFU" data-d="Model FLOPs Utilization: the fraction of hardware peak actually achieved, commonly 35%–50% for LLM pretraining.">MFU</span>
  is model FLOPs utilization. Example: \(N=7\times10^{9}\), \(D=10^{12}\), so
  \(C = 6ND \approx 4.2\times10^{22}\) FLOPs.
  One A100 (bf16 peak about \(3.1\times10^{14}\) FLOP/s) at 40% MFU:
</p>
\[
\frac{4.2\times10^{22}}{3.1\times10^{14}\times0.4\times3600} \approx 9.4\times10^{4}\ \text{GPU-hours}
\]
<p>At $2/hour that is about $190,000. <strong>That is why an individual cannot pretrain a 7B model — the most important budget conclusion in this course.</strong></p>



<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Relationship to future projects of this kind (know how to transfer it after learning)</h4>
  <p>
    You are not doing pretraining now, but after this section you know that for a crossfade-style project later you can <strong>carry over the "pretrain → fine-tune" two-stage paradigm</strong>:
    first give a baseline with an analytical model (like the knowledge from pretraining), then fit the residual with a small amount of data (like fine-tuning).
    The discipline is the same: <em>every stage must have an independent validation set and reproducible logs</em>,
    otherwise you cannot answer "where did the improvement come from" — and that is exactly the first thing a Cambridge interview will press you on.
  </p>
</section>

<h3>7. Beyond AdamW: the Muon orthogonalized optimizer and the Newton–Schulz intuition</h3>
<p class="bridge">
  <strong>Connecting back:</strong> we covered how AdamW maintains a first moment and second variance for each parameter separately.
  <strong>What this section adds:</strong> raise your gaze from "single numbers" to "whole weight matrices" and see why the frontier is moving to Muon.
  <strong>How to read it:</strong> grab the core contrast "AdamW per-coordinate speed limits vs Muon whole-matrix singular-value flattening," then follow a 2×2 hand calculation — it will click instantly.
</p>
<p>
  <strong>Real-world anchor</strong>: during 2024–2025, Keller Jordan used <span class="t" data-tterm="Muon" data-d="MomentUm Orthogonalized by Newton-Schulz: a matrix-level optimizer that orthogonalizes 2D weight momentum (flattening all singular values to 1).">Muon</span> in the <strong>NanoGPT Speedrun</strong> to cut GPT-2 (124M) training steps roughly in half; then Moonshot AI scaled Muon end to end on the trillion-parameter MoE <strong>Kimi K2</strong>, showing matrix-level optimizers can reach the same validation loss with fewer FLOPs at large scale.
</p>
<section class="blk blk-q">
  <h4><span class="ic">◆</span>Aha moment: why does AdamW waste most of the learning budget on "one or two lanes"?</h4>
  <p>
    Picture a weight matrix \(W \in \mathbb{R}^{m \times n}\) as a <strong>100-lane superhighway</strong>.
    The momentum matrix \(M\) from backprop is usually severely "lopsided" — after SVD \(M = U \Sigma V^\top\), the largest 1–2 singular values (the loudest gradient directions) can be hundreds of times bigger than the other 98.
    <strong>AdamW only looks at individual elements \(M_{ij}\) — like setting a speed limit at each toll booth while completely unaware that the whole matrix's geometric direction is dominated by a few principal singular directions</strong>: 98 quiet but critical semantic lanes barely move, while 2 hot lanes oscillate back and forth.
  </p>
  <p>
    <strong>Further-Maths geometric intuition (ellipses before SVD)</strong>: if you haven't studied singular value decomposition (SVD) yet, picture a 2D linear transformation — any \(2\times 2\) matrix stretches the unit circle into an ellipse, and the semi-axis lengths are its "singular values." When a momentum matrix stretches one axis 100× and another 1×, training gets lopsided.
    <strong>Muon's move</strong> is simply vector normalization \(\mathbf{v}/\|\mathbf{v}\|\) lifted to a whole matrix: pull the ellipse back into a unit circle so every direction takes the exact same step size (written as the polar factor \(\mathrm{Orth}(M) = UV^\top\)).
  </p>
</section>

<div class="acc" data-t="Optional · Deep dive: why not SVD? Newton–Schulz 5-step matrix polynomial by hand" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why not SVD? Newton–Schulz in 5 steps of pure matrix multiplication</h4>
  <p>
    An exact SVD is too slow on GPUs (lots of communication, hard to saturate Tensor Cores). Muon uses a matrix polynomial with only odd powers, needing just <strong>5 pure <code>bf16</code> matrix multiplies</strong> to push all singular values toward 1:
  </p>
  \[ X_0 = \frac{M}{\|M\|_F}, \qquad X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k \]
  <p>
    with classic coefficients \(a = 3.4445,\; b = -4.7750,\; c = 2.0315\) (only applying the scalar function \(f(\sigma) = a\sigma + b\sigma^3 + c\sigma^5\) to normalized singular values \(0 &lt; \sigma \le 1\)).
  </p>
  <p><strong>Minimal 2×2 hand check</strong>: let a layer's momentum matrix be diagonal \(M = \mathrm{diag}(10, 0.1)\), condition number as high as \(100\):</p>
  <ol>
    <li><strong>Frobenius normalization</strong>: \(\|M\|_F = \sqrt{10^2 + 0.1^2} \approx 10.0005\), so initial singular values \(\sigma_1^{(0)} \approx 1.000,\; \sigma_2^{(0)} \approx 0.010\).</li>
    <li><strong>Iteration 1</strong>: weak direction amplified \(3.44\)× (\(\sigma_2^{(1)} \approx 3.4445 \times 0.010 = 0.0344\)), while strong direction pushed back to \(3.4445 - 4.7750 + 2.0315 = 0.701\); condition number drops from \(100\) to \(20.4\) in one step!</li>
    <li><strong>After iteration 5</strong>: weak direction lifted to \(\approx 0.88\), strong direction settles at \(\approx 0.96\), update steps nearly fully equalized (and only 5 GEMMs total, under 1% extra training FLOPs).</li>
  </ol>
</section>
  </div>
</div>

<table class="tbl small">
  <thead><tr><th>Optimizer</th><th>Preconditioning granularity</th><th>Extra VRAM (per parameter)</th><th>Core geometric intuition</th><th>Real-world representative</th></tr></thead>
  <tbody>
    <tr><td><strong>AdamW</strong></td><td>Per scalar element (diagonal approximation)</td><td>8 bytes (\(m, v\))</td><td>Each coordinate scaled independently by historical squared gradients</td><td>GPT-3, Llama-3, Qwen-2.5</td></tr>
    <tr><td><strong>Shampoo / SOAP</strong></td><td>Left/right Kronecker second-order curvature matrices</td><td>Higher (must store covariance roots)</td><td>Approximates local curvature of full second-order Newton's method</td><td>Google internal large-scale pretraining benchmark</td></tr>
    <tr><td><strong>Muon</strong></td><td>Whole-matrix orthogonalization of 2D hidden-layer weights</td><td>4 bytes (only first moment, half the VRAM!)</td><td>5-step Newton–Schulz flattens all singular values, removing direction lopsidedness</td><td>NanoGPT Speedrun, Moonshot Kimi K2 (1T MoE)</td></tr>
  </tbody>
</table>

<h3>8. Grokking, double descent, and implicit bias: why overparameterization generalizes</h3>
<p class="bridge">
  <strong>Connecting back:</strong> we have been calculating how to push training loss down.
  <strong>What this section adds:</strong> answer deep learning's most fascinating theoretical mystery — with more parameters than data, why doesn't the model become a rote lookup table?
  <strong>How to read it:</strong> treat "double descent" and "grokking" as two sides of one coin: both are stories of <strong>low-complexity circuits quietly pushed by weight decay to beat memorizing circuits</strong>.
</p>
<p>
  <strong>Real-world anchor</strong>: classic statistics textbooks draw a famous <strong>U-shaped bias-variance curve</strong> — more parameters and complexity make test error fall then rise (overfitting). Real large models shatter that U curve:
</p>
<ul>
  <li><strong>Deep double descent (Belkin 2019 / OpenAI Nakkiran 2020)</strong>: on ResNets and Transformers, as parameter count \(N\) crosses the "just memorized all training samples" interpolation threshold, test error does spike; but keep scaling parameters 10×, 100× and test error <strong>turns around and falls a second time, below the traditional optimum</strong>!</li>
  <li><strong>Grokking (OpenAI Power et al. 2022)</strong>: teach a small Transformer modular addition \((a + b) \bmod 97\). At step 1,000, training accuracy is 100% while validation accuracy is a pitiful 0% (pure memorization). An ordinary engineer would stop here — but keep running to step 100,000 and validation accuracy <strong>jumps vertically from 0% to 99%+</strong> in a very short window; the model suddenly "gets it"!</li>
</ul>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Aha moment: Neel Nanda dissects grokking — how does "weight decay" force out a real algorithmic circuit?</h4>
  <p>
    Imagine memorizing 500 trigonometry problems before an exam. Two solutions both get 100% on the workbook:
  </p>
  <ul>
    <li><strong>Circuit A (rote lookup table)</strong>: memorize all 500 answers. Fastest to learn, but your head must hold massive fragments — in a network that means <strong>huge weight norm \(\|W\|_2^2\)</strong>;</li>
    <li><strong>Circuit B (genuinely understand the formula)</strong>: encode \((a+b)\bmod p\) as phase addition on a circle using Fourier rotation angles \(\cos(\omega(a+b))\). Slower to learn, but extremely compact — <strong>tiny weight norm \(\|W\|_2^2\)</strong>.</li>
  </ul>
  <p>
    Now look at the total objective: \(\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \frac{\lambda}{2}\|W\|_2^2\).
  </p>
  <ol>
    <li><strong>Phase 1 (memorization)</strong>: \(\mathcal{L}_{\text{CE}}\) dominates completely; the easy-to-find "lookup circuit A" wins first, driving training loss nearly to 0;</li>
    <li><strong>Phase 2 (undercurrent cleanup)</strong>: once \(\mathcal{L}_{\text{CE}} \approx 0\), cross-entropy gradients vanish, but <strong>weight decay \(\frac{\lambda}{2}\|W\|_2^2\) keeps quietly taxing every step</strong>! The bloated lookup circuit A pays a huge norm tax daily and is forced to shrink bit by bit;</li>
    <li><strong>Phase 3 (grokking phase transition)</strong>: the lean Fourier "general algorithm circuit B," paying almost no tax and cheapest to keep alive, suddenly takes over — test accuracy takes off vertically!</li>
  </ol>
  <p>
    <strong>That is the ultimate intuition for overparameterization and implicit bias</strong>: massive parameters are not for "memorizing more answers," but for giving the optimizer a wide enough high-dimensional map to more easily find the path that <strong>both fits the training data and has the smallest weight norm (the simplest algorithmic structure)</strong>.
  </p>
</section>

<table class="tbl small">
  <thead><tr><th>Phenomenon</th><th>When it happens</th><th>Intuitive explanation</th><th>Implication for LLM pretraining</th></tr></thead>
  <tbody>
    <tr><td><strong>Classic overfitting (left of U)</strong></td><td>Parameters just near the data's degrees of freedom (interpolation threshold)</td><td>Only one distorted high-norm solution barely threads all training points, causing violent oscillation</td><td>The most dangerous thing is not "too big" but "exactly at critical capacity"</td></tr>
    <tr><td><strong>Modern overparameterized region (second descent)</strong></td><td>\(N \gg\) critical capacity, with SGD/AdamW + weight decay</td><td>The solution space has many zero-error solutions; the optimizer's implicit bias picks the smallest-norm, smoothest one</td><td>Even if a large model can memorize the corpus, it still learns strongly generalizing representations</td></tr>
    <tr><td><strong>Grokking</strong></td><td>Continue training after loss reaches zero + nonzero weight decay</td><td>The "low-norm generalizing circuit" slowly replaces the "high-norm memorizing circuit" under weight-decay competition</td><td>Stalled validation loss is not necessarily the end; regularization strength and step count together decide the generalization phase transition</td></tr>
  </tbody>
</table>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">\(N=1.3\times10^{9}\), \(D=2.6\times10^{10}\) (i.e. D/N = 20), training compute \(C\) is about?</p>
  <ul class="opts">
    <li>\(2.0\times10^{19}\) FLOPs</li>
    <li data-ok>\(2.0\times10^{20}\) FLOPs</li>
    <li>\(2.0\times10^{21}\) FLOPs</li>
    <li>Cannot be estimated</li>
  </ul>
  <p class="why">
    \(C \approx 6ND = 6 \times 1.3\times10^{9} \times 2.6\times10^{10} \approx 2.0\times10^{20}\) FLOPs.
    On one A100 (\(3.1\times10^{14}\) FLOP/s) at 40% MFU, about \(2.0\times10^{20}/(1.24\times10^{14}) \approx 1.6\times10^{6}\) seconds ≈ <strong>18 days on one card</strong>.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">During training, loss suddenly jumps from 2.1 to 3.6 and still has not come back after several steps. The most reasonable action is?</p>
  <ul class="opts">
    <li>Wait; it usually recovers by itself</li>
    <li>Immediately raise learning rate 10× to escape a local minimum</li>
    <li data-ok>Roll back to the checkpoint before the spike, skip that data, lower the learning rate, and strengthen gradient clipping</li>
    <li>Reinitialize the model and train from scratch</li>
  </ul>
  <p class="why">
    A loss spike is usually triggered by one abnormal batch (dirty data, extreme length); parameters have already headed into a bad region.
    The standard procedure is "roll back + skip + lower LR" — the engineering reason <strong>checkpoints must be saved frequently</strong>.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Regarding "overtraining" (data far beyond D/N = 20), which statement is correct?</p>
  <ul class="opts">
    <li>It is wasteful because it does not follow Chinchilla optimality</li>
    <li data-ok>When a model will be called for inference at high volume, spending more training compute for a smaller/cheaper-to-serve model is worth it</li>
    <li>It only works for MoE</li>
    <li>It makes the model worse</li>
  </ul>
  <p class="why">
    Chinchilla optimality is optimal <strong>under fixed training compute</strong>. Once inference cost enters total cost, the optimum shifts toward "smaller model + more data."
    Llama-3-8B's ~15T tokens, far beyond the Chinchilla ratio, is exactly this logic.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In Adam with \(\beta_1 = 0.9\), \(m_0 = 0\), first-step gradient \(g_1 = 5\). What are \(m_1\) and bias-corrected \(\hat m_1\)?</p>
  <ul class="opts">
    <li>\(m_1 = 5\), \(\hat m_1 = 5\): initial momentum is the gradient itself</li>
    <li>\(m_1 = 4.5\), \(\hat m_1 = 45\): \((1-\beta_1)\) was multiplied as \(\beta_1\) and divided again</li>
    <li data-ok>\(m_1 = 0.5\), \(\hat m_1 = 5\): \(m_1 = 0.1 \times 5\), then divide by \((1-0.9) = 0.1\) to restore</li>
    <li>\(m_1 = 0.5\), \(\hat m_1 = 0.5\): bias correction affects \(v\) but not \(m\)</li>
  </ul>
  <p class="why">
    \(m_1 = 0.9 \times 0 + 0.1 \times 5 = 0.5\), only 10% of the true gradient;
    \(\hat m_1 = 0.5/0.1 = 5\) is exactly unbiased. Option 1 forgot the zero initial value's drag;
    option 2 flipped the coefficient; option 4 is wrong because both \(m\) and \(v\) need correction.
    Without correction early on, effective step size shrinks an order of magnitude; the flat loss during warmup mostly comes from that.
  </p>
</div>

<div class="quiz quiz-blank" data-ans="160" data-tol="5">
  <div class="qlabel">Fill in · Work it out</div>
  <p class="q">In standard FP16 mixed-precision pretraining (AdamW maintains FP32 master weights, first moment, and second variance), each learnable parameter consumes about 16 bytes of static VRAM. If you train a miniGPT with \(N = 10\text{M}\) (10 million) parameters on a cloud T4, about how many MB of static VRAM do model parameters plus optimizer state occupy? (Enter an integer, e.g. 160)</p>
  <div class="blank-wrap">
    <input type="text" class="blank-input" placeholder="Enter static VRAM in MB and click submit to check..." />
    <button class="blank-btn">Submit</button>
    <span class="blank-feedback"></span>
  </div>
  <p class="why">
    From \(M_{\text{static}} \approx 16 \times N\) bytes, \(16 \times 10^7 \text{ bytes} = 1.6 \times 10^8 \text{ bytes} \approx 160\text{ MB}\). On a T4 with 16GB VRAM that is only about 1%.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Compared with AdamW, Muon uses 5 Newton–Schulz iterations to approximately orthogonalize a 2D weight momentum matrix \(M\) (\(U V^\top\)). What is the core mathematical effect?</p>
  <ul class="opts">
    <li>Clipping all weight matrix elements to \(\{-1, +1\}\)</li>
    <li data-ok>Pulling the momentum matrix's nonzero singular values to the same magnitude (\(\approx 1\)), preventing a few large singular directions from dominating the update step so weak orthogonal signal directions advance equally</li>
    <li>Completely removing gradient clipping so learning rate can be 100</li>
    <li>Replacing backpropagation with exact SVD, avoiding matrix multiplication</li>
  </ul>
  <p class="why">
    AdamW only normalizes per coordinate and cannot correct a matrix's overall singular-value lopsidedness; Muon approximates \(U V^\top\) with 5 pure matrix-multiply odd-polynomial iterations, driving the momentum condition number toward 1 while also dropping the second-variance state (half the VRAM), achieving significant speedups in NanoGPT Speedrun and Kimi K2.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">In OpenAI's modular-addition grokking experiment, training accuracy has long been 100% and cross-entropy nearly zero. What force keeps pushing the model toward eventual generalization?</p>
  <ul class="opts">
    <li>Test-set gradients quietly leak into backpropagation</li>
    <li>Learning rate is manually raised to 100× its initial value late in training</li>
    <li data-ok>Weight decay keeps penalizing the high-norm "rote lookup circuit," forcing the model to switch to a lower-norm, more compact "generalizing algorithm circuit"</li>
    <li>The model automatically deletes 90% of its neurons late in training</li>
  </ul>
  <p class="why">
    When training cross-entropy approaches zero, the main remaining driver in total loss is weight decay \(\frac{\lambda}{2}\|W\|_2^2\). Rote lookup needs a huge weight norm, while a true modular-addition Fourier algorithm circuit has a tiny norm, so weight decay slowly clears the memorizing circuit and triggers the generalization phase transition.
  </p>
</div>

<div class="acc" data-t="Deep dive: domain adaptation and 'continued pretraining'" data-badge="Optional">
  <div class="acc-body">
    <p>If you want a model to master a vertical domain (say audio DSP terms, MIDI semantics), there are three increasingly strong options:</p>
    <ol>
      <li><strong>Prompt engineering + retrieval (RAG)</strong>: no weight changes, lowest cost, suited to knowledge-type needs.</li>
      <li><strong>Continued pretraining</strong>: train another few hundred million to a few billion tokens on domain corpus at a smaller learning rate.
           Suited to domains with very different vocabulary and register (law, medicine, codebases). Risk is <em>catastrophic forgetting</em>, so mix in general data.</li>
      <li><strong>Instruction fine-tuning + preference optimization</strong>: teach the model to use domain knowledge <em>on request</em> (Module 07).</li>
    </ol>
    <p>Decision rule: <em>first ask "knowledge missing" or "behavior missing"</em>. Missing knowledge → retrieval or continued pretraining; missing behavior → SFT/DPO.</p>
  </div>
</div>
`

});
