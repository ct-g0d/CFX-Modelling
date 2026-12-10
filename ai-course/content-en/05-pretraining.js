/* content-en/05-pretraining.js — Module 05: Pretraining */

COURSE.registerEn({

  id: "m5",

  title: "Pretraining",

  tags: ["Core", "Training", "Must do"],

  body: String.raw`
<p class="lead">
  Start pretraining a 7B-parameter model from random weights. At every step, the cluster feeds roughly 1 million tokens (for example, 256 sequences of 4,096 tokens) through the network, computes next-token cross-entropy loss (say 2.1), backpropagates gradients to all 7 billion weights, and lets AdamW nudge each weight by a tiny fraction—then repeats that loop 150,000+ times.
  Pretraining is the most expensive and failure-prone stage in the pipeline, yet it comes down to four concrete choices: <strong>a clean data pipeline, an optimizer, a learning-rate schedule, and mixed precision</strong>. This module unpacks all four—plus scaling laws, Muon, and grokking—so you can size a cluster budget and diagnose a run when loss spikes or turns to <code>NaN</code>.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Read the training log before reading the formulas</h4>
  <table class="tbl small">
    <thead><tr><th>Log symptom</th><th>Common cause</th><th>First check to run</th></tr></thead>
    <tbody>
      <tr><td>Loss becomes <code>NaN</code></td><td>Precision overflow, learning rate too large, exploding gradients</td><td>Switch to bf16, log global gradient norm, temporarily cut learning rate</td></tr>
      <tr><td>Sudden loss spike</td><td>Corrupted batch, extreme sequence anomaly, mismatched resume state</td><td>Inspect the batch's sample IDs, token lengths, and raw text</td></tr>
      <tr><td>Train drops, validation flat</td><td>Overfitting, domain shift, or validation set too small/noisy</td><td>Audit train/val domain match, check val size, inspect epoch count</td></tr>
      <tr><td>Loss barely moves</td><td>Missing next-token shift, tiny learning rate, frozen parameters</td><td>Verify targets equal inputs shifted right by one and gradients are nonzero</td></tr>
    </tbody>
  </table>
  <p>Formulas explain <em>why</em> a run blows up; a disciplined triage table is what gets a million-dollar cluster back on track.</p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core question</h4>
  <p>
    How does a pile of random numbers turn into a model that answers questions, solves math, and writes proofs? There is no secret sauce—just <strong>predicting the next token across trillions of tokens</strong> while keeping numerical precision, step sizes, and compute budgets under tight control. By the end of this module, you will know what to do when loss jumps from 2.1 to 3.6, why bf16 replaced fp16, why pretraining a 7B model on 1T tokens costs roughly $190,000 at illustrative 2024–2025 cloud A100 rates, and why massive overparameterized networks generalize instead of memorizing.
  </p>
</section>

<h3>1. The pipeline at a glance</h3>
<div class="flow">
  <div class="nd">Raw corpus</div><div class="ar">→</div>
  <div class="nd">Quality filtering</div><div class="ar">→</div>
  <div class="nd">Deduplication (MinHash)</div><div class="ar">→</div>
  <div class="nd">Tokenize + pack</div><div class="ar">→</div>
  <div class="nd hi">Training loop</div><div class="ar">→</div>
  <div class="nd">Mid-training / annealing</div><div class="ar">→</div>
  <div class="nd">Post-training</div>
</div>
<dl class="kv">
  <dt>Quality filtering</dt><dd>Heuristic rules (length, symbol ratio, repetition rate) plus classifier scoring; this step usually sets the model's ceiling.</dd>
  <dt>Deduplication</dt><dd>Fast locality-sensitive hashing (MinHash / SimHash) flags near-duplicate documents without comparing every pair, curbing verbatim memorization so compute sees more unique text.</dd>
  <dt>Packing</dt><dd>Concatenate multiple documents into fixed-length windows; block-diagonal attention masks must isolate documents so the model never learns fake cross-document links.</dd>
  <dt>Mid-training &amp; annealing</dt><dd>In the final stretch, extend context length and decay the learning rate while mixing in high-signal data (math, code, scientific papers, curated web)—often the single highest-leverage boost for downstream benchmarks.</dd>
</dl>

<h3>2. Optimizers: AdamW, gradient clipping, and batch accumulation</h3>
<p class="bridge">
  Once data is filtered, deduplicated, and packed, the training loop boils down to turning noisy mini-batch gradients into steady weight updates—without letting any single parameter explode.
</p>
<p>
  Plain gradient descent applies one global step size to every weight, stalling along flat directions while violently overshooting steep ones. Modern LLM pretraining relies on <span class="t" data-tterm="AdamW" data-d="Adaptive Moment Estimation with decoupled Weight Decay: scales each parameter's step by its smoothed first moment (mean) and uncentered second moment (mean squared gradient) while shrinking weights separately.">AdamW</span> (a shock absorber for every one of your 7 billion weights), paired with <span class="t" data-tterm="Gradient accumulation" data-d="Running multiple small micro-batches and summing their gradients before taking one optimizer step to match a larger global batch within limited VRAM.">gradient accumulation</span> whenever the target global batch exceeds single-GPU memory.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Notation bridge: unpacking AdamW's symbols</h4>
  <ul>
    <li><strong>\(\theta_t\) and \(\theta_{t-1}\)</strong>: all model weight parameters at steps \(t\) and \(t-1\);</li>
    <li><strong>\(g_t = \nabla_\theta \mathcal{L}\)</strong>: the current mini-batch gradient, pointing uphill toward steepest loss increase;</li>
    <li><strong>\(m_t\) (first moment)</strong>: an exponential moving average of gradients with decay \(\beta_1 = 0.9\), smoothing out single-batch noise like a heavy ball with inertia;</li>
    <li><strong>\(v_t\) (second moment)</strong>: an exponential moving average of squared gradients \(g_t^2\) with decay \(\beta_2 = 0.95\), tracking each coordinate's typical oscillation size;</li>
    <li><strong>\(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}\)</strong>: the adaptive step—noisy coordinates divide by a large \(\sqrt{\hat v_t}\) (braking to prevent blowups), quiet coordinates divide by a small \(\sqrt{\hat v_t}\) (accelerating), and \(\epsilon = 10^{-8}\) prevents division by zero;</li>
    <li><strong>\(\eta\) and \(\lambda\,\theta_{t-1}\)</strong>: \(\eta\) is the global learning rate and \(\lambda = 0.1\) is the <strong>decoupled</strong> weight-decay coefficient—gently shrinking weights directly each step (unlike an L2 loss penalty, which adaptive optimizers distort by dividing by \(\sqrt{\hat v_t}\)).</li>
  </ul>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>The AdamW update and global gradient clipping</h4>
  \[
  m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad
  v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
  \]
  \[
  \hat m_t = \frac{m_t}{1-\beta_1^{t}}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^{t}}, \qquad
  \theta_t = \theta_{t-1} - \eta\!\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\right)
  \]
  <p>
    <strong>Global L2 gradient clipping:</strong> before feeding \(g_t\) into AdamW, measure the Euclidean length of the entire model's gradient vector \(\|g_t\|_2 = \sqrt{\sum_i g_{t,i}^2}\). If it exceeds a threshold \(c\) (typically \(c = 1.0\)), rescale every coordinate uniformly:
  </p>
  \[ g_t \;\leftarrow\; g_t \cdot \min\!\left(1,\; \frac{c}{\|g_t\|_2}\right) \]
  <p>
    Uniform rescaling keeps the gradient's exact direction while capping outlier spikes from a rogue batch. ("Tightening" or "strengthening" clipping means <em>lowering</em> \(c\), e.g., from \(1.0\) to \(0.5\).)
  </p>
  <p>
    Standard LLM pretraining defaults: \(\beta_1 = 0.9\), \(\beta_2 = 0.95\), \(\epsilon = 10^{-8}\), \(\lambda = 0.1\) (applied to 2D weight matrices while excluding 1D norm gains, biases, and often embeddings), clip threshold \(c = 1.0\). Memory-saving or matrix-aware alternatives such as <strong>Muon</strong> (Section 7) and <strong>Adafactor / Lion</strong> aim to cut optimizer state VRAM or speed up convergence at equal compute.
  </p>
</section>

<h4>2.1 Bias correction: what those \(1-\beta^t\) denominators actually fix</h4>
<p>
  Both accumulators start at zero (\(m_0 = v_0 = 0\)). At step \(1\) with \(\beta_1 = 0.9\), \(m_1 = 0.1\,g_1\)—only one-tenth of the true gradient. Unrolling the recursion shows the exact shrinkage factor (assuming \(\mathbb{E}[g_i] \approx \mathbb{E}[g]\) is roughly stationary over those opening steps):
</p>
\[ m_t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i}\,g_i
   \qquad\Longrightarrow\qquad
   \mathbb{E}[m_t] = \big(1-\beta_1^{\,t}\big)\,\mathbb{E}[g] \]
<p>
  Dividing by \(1-\beta_1^t\) (and \(1-\beta_2^t\) for \(v_t\)) removes that zero-start drag immediately:
</p>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Scalar check: correcting both numerator and denominator</h4>
  <p>
    Take \(g_1 = 5\), \(\beta_1 = 0.9\), and \(m_0 = 0\). Raw momentum gives \(m_1 = 0.9 \times 0 + 0.1 \times 5 = 0.5\); dividing by \(1 - 0.9 = 0.1\) restores \(\hat m_1 = 5\) exactly.
  </p>
  <p>
    Why correct <em>both</em> \(m_t\) and \(v_t\)? Because AdamW's step uses the ratio \(\hat m_t / \sqrt{\hat v_t}\). Without correction, the ratio is distorted by \((1-\beta_1^t)/\sqrt{1-\beta_2^t}\): at \(t=1\), that makes the step \(0.1/\sqrt{0.05} \approx 0.45\times\) (over \(2\times\) too small) when \(\beta_2 = 0.95\), or \(0.1/\sqrt{0.001} \approx 3.16\times\) <em>too large</em> when \(\beta_2 = 0.999\). With LLM defaults (\(\beta_1 = 0.9, \beta_2 = 0.95\)), \(0.95^{100} \approx 0.006\), so bias correction fades away within the first <strong>~50–100 steps</strong> (it only lingers for thousands of steps when \(\beta_2 = 0.999\)).
  </p>
</section>

<h4>2.2 Why LLMs use \(\beta_2 = 0.95\) instead of vision's \(0.999\)</h4>
<p>
  The decay rate \(\beta_2\) sets the effective memory window of the squared-gradient average—roughly \({1/(1-\beta_2)}\) steps:
</p>
<table class="tbl small">
  <thead><tr><th>\(\beta_2\)</th><th>Effective memory</th><th>Behavior during pretraining</th></tr></thead>
  <tbody>
    <tr><td>0.999</td><td>\(\approx 1{,}000\) steps</td><td>Reacts sluggishly when gradient scales shift across heterogeneous long-context text</td></tr>
    <tr><td><strong>0.95</strong></td><td>\(\approx 20\) steps</td><td>Adapts quickly to sudden gradient spikes; the standard LLM default since GPT-3</td></tr>
  </tbody>
</table>

<h4>2.3 Gradient accumulation: simulating a large batch within tight VRAM</h4>
<p>When a 256-sequence global batch will not fit in GPU memory, run \(N_{\text{accum}}\) smaller micro-batches, sum their gradients, and step once:</p>
\[ B_{\text{global}} = B_{\text{micro}} \times N_{\text{accum}} \times N_{\text{DP}} \]
<p>
  For example: micro-batch \(4 \times 8\) accumulation steps \(\times 8\) data-parallel GPUs \(=\) global batch \(256\). Because per-token loss averages linearly, summing gradients across 8 micro-batches per GPU and averaging across 8 data-parallel GPUs (dividing by total valid tokens) mathematically matches one giant 256-sequence batch—including taking the <strong>exact same number of optimizer steps</strong> per epoch.
</p>
<p><strong>Three subtle details keep it "almost" rather than bit-for-bit identical to a true 256-sequence batch:</strong></p>
<ol>
  <li><strong>Unequal valid-token counts across micro-batches:</strong> if sequences contain padding, averaging each micro-batch's mean loss gives shorter micro-batches undue weight; divide the summed loss by total non-padding tokens across the full accumulation window instead.</li>
  <li><strong>Batch-level normalization:</strong> BatchNorm computes statistics per micro-batch and breaks under accumulation. Transformers use token-wise LayerNorm/RMSNorm, so they are unaffected.</li>
  <li><strong>Floating-point accumulation order:</strong> summing gradients in chunks changes floating-point rounding slightly (and shifts RNG draw order if dropout is enabled, though modern LLM pretraining typically disables dropout).</li>
</ol>
<p class="cm">Note: compared against <em>unaccumulated</em> micro-batches (batch 32 instead of 256), raising the global batch size by \(N_{\text{accum}}\) cuts the number of optimizer steps per epoch by \(N_{\text{accum}}\), so you usually scale the learning rate up accordingly.</p>

<h4>2.4 Resident training VRAM accounting (16 bytes per parameter)</h4>
<table class="tbl small">
  <thead><tr><th>Resident object</th><th>Precision</th><th>Bytes / param</th><th>Why this precision</th></tr></thead>
  <tbody>
    <tr><td>Forward/backward weights &amp; gradients</td><td>bf16</td><td>2 + 2</td><td>Fastest Tensor Core matrix multiplies (see Section 4 for why bf16 beats fp16)</td></tr>
    <tr><td>AdamW optimizer states (\(m, v\))</td><td>fp32</td><td>8</td><td>Running moments need 32-bit precision or updates jitter</td></tr>
    <tr><td>Master weight copy</td><td>fp32</td><td>4</td><td>Small updates vanish under bf16 rounding unless accumulated in fp32</td></tr>
    <tr><td><strong>Static total</strong></td><td></td><td><strong>16 bytes</strong></td><td>Static training VRAM before activations arrive</td></tr>
  </tbody>
</table>
<p>
  Activations are stored separately on top of those 16 bytes/parameter and scale dynamically as \({O(B \cdot S \cdot L \cdot d)}\) (batch size \(B\), sequence length \(S\), layers \(L\), hidden width \(d\), assuming FlashAttention)—making long-context activations the main VRAM pressure during training.
</p>

<h3>3. Learning-rate schedules: Cosine Decay and WSD</h3>
<p class="bridge">
  Even with AdamW and gradient clipping, holding one fixed learning rate from step 1 to step 150,000 fails: start too hot and random weights explode; finish too hot and the model bounces around the valley floor.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Notation bridge: the warmup + cosine curve</h4>
  <ul>
    <li><strong>\(t\) and \(T_{\text{steps}}\)</strong>: current step \(t\) and planned total steps \(T_{\text{steps}}\) (say 100,000);</li>
    <li><strong>\(t_{\text{warm}}\)</strong>: linear warmup steps, typically 0.5%–2% of the run (say the first 2,000 steps);</li>
    <li><strong>\(\eta_{\max}\) and \(\eta_{\min}\)</strong>: peak learning rate (e.g., \(3 \times 10^{-4}\)) and final floor (commonly 10% of peak, e.g., \(3 \times 10^{-5}\));</li>
    <li><strong>Why \(\frac{1}{2}(1 + \cos(\dots))\)</strong>: at phase \(\phi = 0\), \(\frac{1}{2}(1+1) = 1\) leaves the peak smoothly; at \(\phi = \pi\), \(\frac{1}{2}(1-1) = 0\) lands gently on the floor, tracing a smooth S-curve.</li>
  </ul>
</section>

\[
\eta(t) = \begin{cases}
\eta_{\max}\cdot \dfrac{t}{t_{\text{warm}}} & 1 \le t \lt t_{\text{warm}} \\
\eta_{\min} + \tfrac{1}{2}(\eta_{\max}-\eta_{\min})\!\left(1+\cos\!\left(\pi \dfrac{t-t_{\text{warm}}}{T_{\text{steps}}-t_{\text{warm}}}\right)\right) & t_{\text{warm}} \le t \le T_{\text{steps}} \\
\eta_{\min} & t \gt T_{\text{steps}}
\end{cases}
\]
<ul>
  <li><strong>Why warmup:</strong> early gradients from random weights are chaotic and AdamW's second-moment estimate is still warming up; ramping \(\eta(t)\) linearly from \(0\) prevents early divergence (and causes the gentle opening slope on early loss plots).</li>
  <li><strong>Why decay:</strong> shrinking steps near the end lets parameters settle into a flatter, better-generalizing basin.</li>
  <li><strong>Width &amp; batch scaling:</strong> doubling global batch size typically scales peak LR up (around \(\sqrt{2}\times\) for AdamW versus up to \(2\times\) for SGD below the critical batch size); under Maximal Update Parameterization (\(\mu\text{P}\), Yang et al. 2022), AdamW's hidden-layer peak LR scales as \(1/d\) with model hidden width \(d\)—wider models take smaller steps.</li>
</ul>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Modern alternative: Warmup–Stable–Decay (WSD)</h4>
  <p>
    Cosine decay has one frustrating flaw: you must commit to the exact horizon \(T_{\text{steps}}\) before step 1. Stop early and the LR is still too high; decide to train longer and the curve breaks. Modern frontier runs (MiniCPM, DeepSeek-V3, Qwen, OLMo 2) increasingly adopt <strong>WSD</strong>: ramp up linearly during warmup, hold \(\eta(t) = \eta_{\max}\) <strong>completely flat</strong> through the main corpus, and branch off into a rapid decay phase (often 10%–20% of steps, paired with Section 1's high-quality <strong>mid-training / annealing</strong> mix) whenever you want a finished checkpoint—while the main stable run can keep training indefinitely.
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Three classic training explosions and how to fix them</h4>
  <ol>
    <li><strong>Loss spike:</strong> loss jumps from 2.1 to 3.6 and refuses to return.
      <em>Fix:</em> roll back to a checkpoint shortly before the spike → skip the offending batch → lower the learning rate slightly → tighten gradient clipping (lower \(c\)). <em>Do not tough it out</em>; unrecovered spikes usually scar later layers permanently.</li>
    <li><strong>Gradient explosion / <code>NaN</code>:</strong> most commonly fp16 overflow or excessive peak LR. Switching to bf16 (same exponent range as fp32) usually cures precision crashes outright; frontier runs also prevent logit blowups up front with <strong>QK-Norm</strong> (Module 04) and output/router <strong>z-loss</strong>.</li>
    <li><strong>Loss stuck flat:</strong> check in order of likelihood—missing next-token label shift? learning rate off by \(10\times\)? warmup too long? broken weight initialization? corrupted tokenization (decode a few packed training windows and read them)?</li>
  </ol>
</section>

<h3>4. Mixed precision: why bf16 replaced fp16</h3>
<p class="bridge">
  Full 32-bit floating point (fp32) eats twice the memory bandwidth of 16-bit math, yet classic 16-bit (fp16) overflows constantly—which is why modern clusters bet everything on bfloat16 (bf16).
</p>
<p>
  <span class="t" data-tterm="bfloat16 (bf16)" data-d="Brain Floating Point 16-bit format: keeps fp32's full 8-bit exponent range while trimming the mantissa to 7 bits, preventing overflow without loss scaling.">bfloat16 (bf16)</span> trades fine decimal precision—which noisy neural gradients barely notice—for fp32's massive 8-bit exponent range, eliminating overflow headaches:
</p>
<table class="tbl small">
  <thead><tr><th>Format</th><th>Bits</th><th>Sign / Exp / Mantissa</th><th>Behavior in LLM training</th></tr></thead>
  <tbody>
    <tr><td>fp32</td><td>32</td><td>1 / 8 / 23</td><td>Baseline; high VRAM and bandwidth cost</td></tr>
    <tr><td>fp16</td><td>16</td><td>1 / 5 / 10</td><td>Tiny range (smallest normal \(\approx 6.1\times 10^{-5}\), max \(\approx 65{,}504\)); easily overflows/underflows</td></tr>
    <tr><td><strong>bf16</strong></td><td>16</td><td>1 / 8 / 7</td><td>Exact same exponent range as fp32, no loss scaling needed → <strong>default choice</strong></td></tr>
    <tr><td>fp8</td><td>8</td><td>1 / 4 / 3 (E4M3) or 1 / 5 / 2 (E5M2)</td><td>Halves bandwidth again on H100/H800+; needs per-tensor or block-wise scaling</td></tr>
  </tbody>
</table>
<p>
  <strong>Loss scaling is only needed with fp16:</strong> because fp16 underflows small gradients below \(\sim 6\times 10^{-5}\) straight to zero, fp16 runs must multiply the loss by a dynamic scale \(2^k\) before backpropagation and divide gradients back down before stepping. Even then, overflow crashes haunt giant runs: in Meta's candid 2022 logbook for <strong>OPT-175B</strong> (trained mostly in fp16), engineers had to intervene manually on dozens of <code>NaN</code> crashes and restarts. Switching to <strong>bf16</strong> (with fp32 master weights, optimizer states, and loss computation) made runs like Llama 3 and Qwen 2.5 dramatically calmer.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild (2024–2026): DeepSeek-V3's native fp8 run—and Blackwell fp4</h4>
  <p>
    For years, fp8 was considered too fragile for end-to-end frontier pretraining because a single outlier activation could overflow 8-bit dynamic range and crash the run.
    In late 2024, <strong>DeepSeek-V3</strong> broke that barrier—pretraining a 671B-parameter Mixture-of-Experts model (37B active) across <strong>14.8 trillion tokens</strong> for roughly <strong>$5.33M in pretraining</strong> (2.664M H800 GPU-hours; 2.788M total / $5.576M including context extension and post-training, at $2/hr).
    Instead of one coarse scaling factor per tensor, DeepSeek applied <strong>fine-grained tile-wise and block-wise fp8 scaling</strong> (\(1 \times 128\) activation tiles and \(128 \times 128\) weight blocks) and periodically accumulated matrix-multiply partial sums in fp32.
    The payoff was dramatic: nearly double the matrix throughput over bf16, finishing 14.8T tokens with <strong>zero irrecoverable loss spikes and zero checkpoint rollbacks</strong>.
    On Blackwell-generation GPUs (2025–2026), research has pushed further to native microscaled <strong>fp4 (NVFP4 / MXFP4)</strong> using stochastic rounding on gradients and Random Hadamard Transforms to keep sensitive layers stable across multi-trillion-token runs (arXiv:2509.25149).
  </p>
</section>

<h3>5. Scaling laws: how big a model and how much data?</h3>
<p class="bridge">
  With the training loop and mixed precision settled, the million-dollar strategic question arrives: given a fixed compute budget \(C\), should you train a giant model briefly or a smaller model on far more data?
</p>
<p>
  Before 2022, labs routinely trained massive models on too few tokens, leaving accuracy on the table. DeepMind's <span class="t" data-tterm="Chinchilla scaling law" data-d="The empirical rule that compute-optimal pretraining scales parameters N and training tokens D equally, at roughly D = 20N tokens per parameter.">Chinchilla scaling law</span> (Hoffmann et al., NeurIPS 2022, across 400+ runs) found the compute-optimal split: <em>for every doubling of model size \(N\), double the training tokens \(D\)</em>. Paired with Module 04's compute rule \(C \approx 6ND\), Chinchilla's empirical ratio \(D_{\text{opt}} \approx 20N\) (Chinchilla itself was 70B parameters trained on 1.4T tokens) becomes an immediate sizing tool:
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Sizing a run from compute budget \(C\)</h4>
  \[ D_{\text{opt}} \approx 20N \;\Longrightarrow\; C \approx 6N(20N) = 120N^2 \;\Longrightarrow\; N_{\text{opt}} \approx \sqrt{\frac{C}{120}} \]
  <p>
    <strong>Worked example:</strong> suppose your compute budget is \(C = 10^{22}\) FLOPs. Then \(N_{\text{opt}} \approx \sqrt{10^{22}/120} \approx {9.13 \times 10^9}\) (about 9.13B parameters) and \(D_{\text{opt}} \approx 20 N_{\text{opt}} \approx {1.83 \times 10^{11}}\) (about 183B tokens). Check: \(6 \times {9.13\times 10^9} \times {1.83\times 10^{11}} \approx {1.00 \times 10^{22}}\) ✓.
  </p>
</section>

<div class="acc" data-t="Optional · Second pass: the Lagrange derivation of Chinchilla's equal-scaling rule" data-badge="Optional">
  <div class="acc-body">
    <p>Model empirical validation loss as a power law in parameter count \(N\) and token count \(D\), subject to the compute constraint \(6ND = C\):</p>
    \[ L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad \text{subject to } 6ND = C \]
    <p>Form the Lagrangian with multiplier \(\mu\) (distinct from weight decay \(\lambda\)), \(\mathcal{J}(N, D, \mu) = E + A N^{-\alpha} + B D^{-\beta} + \mu(6ND - C)\), and set both partial derivatives to zero:</p>
    \[ \frac{\partial \mathcal{J}}{\partial N} = -\alpha A N^{-\alpha - 1} + 6\mu D = 0, \qquad \frac{\partial \mathcal{J}}{\partial D} = -\beta B D^{-\beta - 1} + 6\mu N = 0 \]
    <p>Multiplying the first equation by \(N\) and the second by \(D\) gives \(\alpha A N^{-\alpha} = \beta B D^{-\beta} = 6\mu ND = \mu C\). Solving yields \(N_{\text{opt}} \propto C^{\frac{\beta}{\alpha+\beta}}\) and \(D_{\text{opt}} \propto C^{\frac{\alpha}{\alpha+\beta}}\). Hoffmann et al. (2022) fitted \(\alpha = 0.34, \beta = 0.28\) parametrically (exponents \(0.45\) and \(0.55\)), while their direct isoFLOP fits—and Besiroglu et al.'s (2024) re-fit (\(\alpha \approx 0.35, \beta \approx 0.37\))—placed both exponents right near \(0.50\): \(N_{\text{opt}}\) and \(D_{\text{opt}}\) grow together as \(\propto \sqrt{C}\), giving an empirical ratio \(D_{\text{opt}}/N_{\text{opt}} \approx 20\) across frontier scales.</p>
  </div>
</div>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild (2024–2025): why Llama 3 and Qwen3 broke Chinchilla by 100×–225×</h4>
  <p>
    Chinchilla optimizes <em>one-time training compute</em>, not <em>lifetime total cost</em>. Once a model serves trillions of live tokens in production, inference cost dwarfs pretraining cost—making a smaller, heavily overtrained model vastly cheaper to run.
  </p>
  <table class="tbl small">
    <thead><tr><th>Regime</th><th>Parameters \(N\)</th><th>Training tokens \(D\)</th><th>\(D/N\) ratio</th><th>Economic objective</th></tr></thead>
    <tbody>
      <tr><td>Chinchilla optimal</td><td>70B</td><td>1.4T</td><td>\(\approx 20\)</td><td>Minimum pretraining FLOPs</td></tr>
      <tr><td>Llama 3 8B (2024)</td><td>8B</td><td>\(\approx 15\text{T}\)</td><td>\(\approx 1{,}875\)</td><td>Minimum lifetime serving cost at massive download/traffic scale</td></tr>
      <tr><td>Qwen3-8B (2025)</td><td>8B</td><td>\(\approx 36\text{T}\)</td><td>\(\approx 4{,}500\)</td><td>Maximum quality-per-serving-dollar across 119 languages</td></tr>
    </tbody>
  </table>
  <p>
    Meta fed every Llama 3 size (8B, 70B, 405B) over <strong>15 trillion tokens</strong>—with validation loss dropping smoothly on a log-token scale and no collapse—and Alibaba's <strong>Qwen3</strong> (arXiv:2505.09388) pushed further to <strong>36 trillion tokens</strong> across a three-stage curriculum (general web → STEM/code/reasoning mid-training → 32K long-context extension). We connect this directly to serving cost per million tokens in Module 08.
  </p>
</section>

<h4>5.1 MFU: turning wall-clock speed into hardware efficiency</h4>
<p>
  On a real cluster you measure throughput (<code>tokens/s</code>), not FLOPs directly. <span class="t" data-tterm="MFU" data-d="Model FLOPs Utilization: the ratio of achieved useful FLOP/s to the hardware's theoretical peak, typically 35%–48% in dense LLM pretraining.">Model FLOPs Utilization (MFU)</span> tells you what fraction of your hardware's advertised peak speed actually reaches useful math instead of stalling on memory or network transfers:
</p>
\[ \text{MFU} \;=\; \frac{6\,N \times (\text{tokens/s})}{\text{cluster peak FLOP/s}} \]
<p>
  (Use per-GPU <code>tokens/s</code> with per-GPU peak FLOP/s, or cluster-wide <code>tokens/s</code> with total cluster peak FLOP/s.)
  For example, a dense 7B model logging 12,000 tokens/s on a single A100 would imply \(6 \times {7\times 10^9} \times {1.2\times 10^4} \approx {5.0\times 10^{14}}\) FLOP/s—exceeding an A100's \({3.12\times 10^{14}}\) FLOP/s bf16 peak. Whenever your MFU exceeds 100%, you just caught a bug: you forgot to divide cluster-wide throughput by GPU count, used total instead of <em>active</em> parameters for an MoE model, or misread the chip's peak spec. Realistic dense pretraining sits at <strong>35%–48% MFU</strong>; above 60%, check your math first.
</p>

<h4>5.2 Three data choices that set the ceiling</h4>
<ol>
  <li><strong>Near-deduplication:</strong> strip repeated web boilerplate with MinHash/SimHash so compute buys new concepts rather than verbatim memorization.</li>
  <li><strong>Quality filtering:</strong> heuristic checks plus classifier scoring routinely beat jumping to a larger model—<em>data quality sets the ceiling; architecture only helps you reach it</em>.</li>
  <li><strong>Epoch count:</strong> pretraining stays around 1–4 epochs (beyond that, returns drop sharply and memorization climbs); fine-tuning is stricter at 1–3 epochs.</li>
</ol>

<h3>6. Budget estimation: from FLOPs to GPU-hours and dollars</h3>
<p class="bridge">
  Dividing total required FLOPs by achieved hardware throughput (peak FLOP/s \(\times\) MFU) turns scaling laws directly into a cluster invoice.
</p>
\[
\text{GPU-hours} \;=\; \frac{C}{\text{peak FLOP/s} \times \text{MFU} \times 3600}
\]
<p>
  Example: training a 7B model on \(D = 10^{12}\) tokens needs \(C = 6ND \approx 4.2\times 10^{22}\) FLOPs. On A100 GPUs (bf16 peak \(3.12\times 10^{14}\) FLOP/s) running at 40% MFU:
</p>
\[
\frac{4.2\times 10^{22}}{3.12\times 10^{14}\times 0.4 \times 3600} \approx 9.35\times 10^{4}\ \text{GPU-hours}
\]
<p>
  At an illustrative 2024–2025 cloud rate of $2/GPU-hour, that single run costs roughly <strong>$187,000–$190,000</strong>. That back-of-the-envelope calculation is the most practical budget reality in this book: individuals fine-tune or adapt open weights rather than pretraining 7B models from scratch.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Transferring the pretraining mindset to smaller projects</h4>
  <p>
    Even if you never pretrain a 7B model yourself, the exact same <strong>two-stage "general prior → targeted adaptation"</strong> discipline transfers directly to small domain-specific ML projects (medical analysis, scientific modeling, or specialized code): start from a strong pretrained baseline, then adapt on clean domain data. And the golden rule never changes—<em>every stage needs a frozen validation set and reproducible logs</em> so you can prove where each gain came from.
  </p>
</section>

<div class="acc" data-t="Optional · Deep dive: domain adaptation and continued pretraining" data-badge="Optional">
  <div class="acc-body">
    <p>When a general pretrained model must master a specialized vertical (medical records, legal contracts, or internal software codebases), three escalating tools exist:</p>
    <ol>
      <li><strong>Prompting + Retrieval-Augmented Generation (RAG):</strong> zero weight changes, lowest cost, ideal for fast-changing facts.</li>
      <li><strong>Continued pretraining:</strong> train an extra few hundred million to few billion domain tokens at a reduced learning rate, mixed with general replay data to prevent <em>catastrophic forgetting</em>.</li>
      <li><strong>Supervised Fine-Tuning (SFT) + Preference Alignment (DPO/RL):</strong> teach the model <em>how</em> to behave on request (Module 07).</li>
    </ol>
    <p>Decision rule: <em>ask whether knowledge is missing or behavior is missing</em>. Missing knowledge → RAG or continued pretraining; missing behavior → SFT/RL.</p>
  </div>
</div>

<h3>7. Beyond AdamW: Muon and the Newton–Schulz intuition</h3>
<p class="bridge">
  AdamW tunes every weight entry in isolation, blind to the geometry of the matrix as a whole. Frontier runs increasingly replace AdamW on 2D hidden weights with an optimizer that equalizes step sizes across every geometric direction of a weight matrix (while 1D norms/biases, embeddings, and the LM head remain on AdamW).
</p>
<p>
  In 2024–2025, Keller Jordan introduced <span class="t" data-tterm="Muon" data-d="MomentUm Orthogonalized by Newton-Schulz: a matrix-level optimizer that orthogonalizes 2D weight momentum so all nonzero singular directions take equal-sized steps.">Muon</span> (MomentUm Orthogonalized by Newton–Schulz) in the <strong>NanoGPT Speedrun</strong>, cutting GPT-2 (124M) training steps roughly in half; Moonshot AI then scaled Muon to a trillion-parameter MoE in <strong>Kimi K2</strong>, reaching target validation loss in fewer FLOPs at frontier scale while cutting optimizer-state VRAM in half.
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Aha moment: why AdamW wastes most of its budget on two lanes of a 100-lane highway</h4>
  <p>
    <strong>2D geometry intuition (ellipses before SVD):</strong> any \(2\times 2\) matrix stretches a unit circle into an ellipse, and the semi-axis lengths are its <strong>singular values</strong> (\(\sigma_i\)). Now picture a real Transformer weight matrix \(W \in \mathbb{R}^{m\times n}\) as a <strong>100-lane superhighway</strong>. Its momentum matrix \(M\)—factored by singular value decomposition as \(M = U\Sigma V^\top\)—is usually wildly lopsided: 1 or 2 loud directions have singular values 100× larger than the other 98 quiet semantic lanes.
  </p>
  <p>
    <strong>AdamW only sees individual entries \(M_{ij}\)</strong>—like setting speed limits at individual toll booths without noticing the highway's geometry, leaving 98 quiet lanes crawling while 2 hot lanes bounce back and forth. <strong>Muon's move</strong> lifts vector normalization (\(\mathbf{v}/\|\mathbf{v}\|\)) to an entire matrix: replace the lopsided singular-value matrix \(\Sigma\) with the identity \(\mathbf{I}\) (forming the polar factor \(\mathrm{Orth}(M) = UV^\top\)), snapping the stretched ellipse back into a circle so every direction advances equally.
  </p>
</section>

<div class="acc" data-t="Optional · Deep dive: Newton–Schulz in 5 iterations by hand" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why not exact SVD? Newton–Schulz in 5 iterations (15 bf16 GEMMs)</h4>
  <p>
    Exact SVD is slow and hard to saturate on GPU Tensor Cores. Instead, Muon normalizes \(M\) by its Frobenius norm \(\|M\|_F = \sqrt{\sum_{i,j} M_{ij}^2}\) and applies an odd-power matrix polynomial for <strong>5 iterations</strong> (3 matrix multiplies per step: \(A = X_k X_k^\top\), \(A^2\), and \((bA + cA^2)X_k\), for 15 pure bf16 GEMMs total; tall matrices with \(m \gt n\) are transposed first so the Gram matrix stays \(\min(m,n) \times \min(m,n)\)):
  </p>
  \[ X_0 = \frac{M}{\|M\|_F}, \qquad X_{k+1} = a X_k + b (X_k X_k^\top) X_k + c (X_k X_k^\top)^2 X_k \]
  <p>
    Using Keller Jordan's fast coefficients \(a = 3.4445,\; b = -4.7750,\; c = 2.0315\), every normalized singular value \(0 \lt \sigma \le 1\) passes through the scalar map \(f(\sigma) = a\sigma + b\sigma^3 + c\sigma^5\).
  </p>
  <p><strong>Minimal \(2\times 2\) hand check:</strong> take \(M = \mathrm{diag}(10,\, 0.1)\), whose <strong>condition number</strong> (\(\sigma_{\max}/\sigma_{\min}\)) is a steep \(100\):</p>
  <ol>
    <li><strong>Frobenius normalization:</strong> \(\|M\|_F = \sqrt{10^2 + 0.1^2} \approx 10.0005\), giving \(\sigma_1^{(0)} \approx 1.000\) and \(\sigma_2^{(0)} \approx 0.010\).</li>
    <li><strong>Iteration 1:</strong> the weak axis jumps \(3.44\times\) to \(\sigma_2^{(1)} \approx 0.0344\), while the strong axis drops to \(3.4445 - 4.7750 + 2.0315 = 0.701\); condition number plunges from \(100\) to \(20.4\) in one pass.</li>
    <li><strong>After iteration 5:</strong> iterating \(f\) four more times (\(\sigma_1\): \(0.701 \to 1.114 \to 0.721 \to 1.090 \to \mathbf{0.6965}\); \(\sigma_2\): \(0.0344 \to 0.118 \to 0.400 \to 1.093 \to \mathbf{0.6989}\)) lands <em>both</em> singular values at \(\approx 0.70\). Jordan's fast coefficients intentionally oscillate inside \([0.7, 1.1]\) rather than converging tightly to \(1.0\), yet the condition number collapses from \(100\) down to <strong>\(1.003\)</strong>—equalizing both directions for under 1% extra training FLOPs.</li>
  </ol>
</section>
  </div>
</div>

<table class="tbl small">
  <thead><tr><th>Optimizer</th><th>Preconditioning scope</th><th>State VRAM (per param)</th><th>Core geometric intuition</th><th>Real-world example</th></tr></thead>
  <tbody>
    <tr><td><strong>AdamW</strong></td><td>Per scalar entry (diagonal)</td><td>8 bytes (\(m, v\))</td><td>Scales each coordinate independently by its squared-gradient history</td><td>GPT-3, Llama 3, Qwen 2.5/3</td></tr>
    <tr><td><strong>Shampoo / SOAP</strong></td><td>Factored row/column curvature matrices</td><td>Higher (stores curvature factors)</td><td>Approximates second-order Newton curvature along rows and columns</td><td>Large-scale research pretraining</td></tr>
    <tr><td><strong>Muon</strong></td><td>Whole-matrix orthogonalization (2D weights; 1D/emb use AdamW)</td><td>4 bytes (fp32 \(m\) only; half of AdamW)</td><td>5 Newton–Schulz iterations equalize all singular directions</td><td>NanoGPT Speedrun, Moonshot Kimi K2 (1T MoE)</td></tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (2025): scaling Muon to 1T parameters in Moonlight &amp; Kimi K2—and QK-Clip</h4>
  <p>
    Moving Muon from a 124M speedrun to frontier scale in Moonshot AI's <strong>Moonlight</strong> (Feb 2025, arXiv:2502.16982) and <strong>Kimi K2</strong> (July 2025, a 1T-total / 32B-active MoE trained on 15.5T tokens, arXiv:2507.20534) was not plug-and-play.
    Engineers first added decoupled weight decay and per-matrix update-RMS alignment (\(0.2\sqrt{\max(m, n)}\)) so AdamW hyperparameters transferred cleanly.
    Then a trillion-scale instability struck: Muon's equalized updates let Query and Key weight norms grow in lockstep, exploding raw attention logits mid-run.
    Moonshot's fix—<strong>QK-Clip</strong> (forming <strong>MuonClip</strong>)—monitors each head's maximum attention logit after every step and scales down its Query and Key weights whenever logits cross a ceiling, letting Kimi K2 finish 15.5 trillion tokens with zero loss spikes.
  </p>
</section>

<h3>8. Grokking, double descent, and implicit bias: why overparameterization generalizes</h3>
<p class="bridge">
  Classical statistics warns that having far more parameters than data points guarantees catastrophic overfitting—yet modern LLMs shatter that rule. Double descent and grokking explain why.
</p>
<p>
  Traditional textbooks draw a <strong>U-shaped bias-variance curve</strong>: as parameters increase, test error falls, hits a sweet spot, then rises into overfitting. Deep neural networks break that picture in two dramatic ways:
</p>
<ul>
  <li><strong>Deep double descent (Belkin et al. 2019; Nakkiran et al. 2020):</strong> as parameter count \(N\) hits the "just barely memorized every training example" interpolation threshold, test error does spike—but keep scaling \(N\) by \(10\times\) or \(100\times\) and test error <strong>turns around and falls a second time, often below the classic minimum</strong>.</li>
  <li><strong>Grokking (Power et al., OpenAI 2022):</strong> train a small Transformer on modular addition \((a + b) \bmod 97\). By step 1,000, training accuracy is 100% while validation accuracy sits at 0% (pure memorization). Most engineers would pull the plug—yet keep training toward step 100,000 and validation accuracy <strong>shoots vertically from 0% to 99%+</strong> in a narrow window as the network suddenly "gets it."</li>
</ul>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Aha moment: Neel Nanda dissects grokking—how weight decay forces out an algorithm</h4>
  <p>
    Imagine mastering 500 trigonometry problems before an exam. Two internal strategies both score 100% on the practice sheet:
  </p>
  <ul>
    <li><strong>Circuit A (rote lookup table):</strong> memorize all 500 answers. Fast to learn, but clumsy and bloated—in a neural network, that requires a <strong>huge weight norm \(\|W\|_F^2\)</strong>.</li>
    <li><strong>Circuit B (real algorithm):</strong> encode \((a+b) \bmod p\) (here \(p = 97\)) as angle addition around a circle via Fourier waves \(\cos(\omega(a+b))\). Slower to discover, but sleek—a <strong>tiny weight norm \(\|W\|_F^2\)</strong>.</li>
  </ul>
  <p>
    Now picture the total objective as \(\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \frac{\lambda}{2}\|W\|_F^2\) (modeling weight decay intuitively as an L2 norm penalty—exact for SGD, and the same shrinking pressure in AdamW):
  </p>
  <ol>
    <li><strong>Phase 1 (memorization):</strong> \(\mathcal{L}_{\text{CE}}\) dominates; the easy lookup circuit A wins first and drives training loss near zero.</li>
    <li><strong>Phase 2 (silent tax):</strong> once \(\mathcal{L}_{\text{CE}} \approx 0\), data gradients vanish, but <strong>weight decay keeps taxing large weights every single step</strong>. Bloated circuit A bleeds weight norm continuously.</li>
    <li><strong>Phase 3 (grokking transition):</strong> the lean Fourier circuit B pays almost no norm tax and takes over—validation accuracy jumps straight to 99%+.</li>
  </ol>
  <p>
    <strong>The deep lesson of overparameterization:</strong> extra parameters are not there to memorize more facts—they give the optimizer a roomy landscape in which gradient descent plus weight decay can smoothly find the <strong>simplest, lowest-norm circuit</strong> that explains the data.
  </p>
</section>

<table class="tbl small">
  <thead><tr><th>Regime</th><th>When it happens</th><th>Intuition</th><th>Takeaway for LLM pretraining</th></tr></thead>
  <tbody>
    <tr><td><strong>Classic overfitting (right branch / peak of the classic U)</strong></td><td>Parameters sit right at the interpolation threshold</td><td>Only one contorted high-norm solution barely threads every training point</td><td>The danger zone is "barely big enough to memorize," not "too big"</td></tr>
    <tr><td><strong>Overparameterized region (second descent)</strong></td><td>\(N \gg\) interpolation threshold, with AdamW + weight decay</td><td>Many zero-error solutions exist; implicit bias selects a smooth, low-norm one</td><td>Huge models can fit massive corpora while still generalizing strongly</td></tr>
    <tr><td><strong>Grokking</strong></td><td>Continued training past zero train loss with nonzero weight decay</td><td>Weight decay slowly starves the high-norm lookup circuit in favor of a compact algorithm</td><td>Flat validation loss is not always the end; regularization and step count govern phase transitions</td></tr>
  </tbody>
</table>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">For \(N = 1.3\times 10^{9}\) parameters and \(D = 2.6\times 10^{10}\) tokens (\(D/N = 20\)), total pretraining compute \(C\) is closest to:</p>
  <ul class="opts">
    <li>\(2.0\times 10^{19}\) FLOPs</li>
    <li data-ok>\(2.0\times 10^{20}\) FLOPs</li>
    <li>\(2.0\times 10^{21}\) FLOPs</li>
    <li>\(2.0\times 10^{22}\) FLOPs</li>
  </ul>
  <p class="why">
    \(C \approx 6ND = 6 \times 1.3\times 10^{9} \times 2.6\times 10^{10} = 2.028\times 10^{20} \approx 2.0\times 10^{20}\) FLOPs.
    On one A100 (\(3.12\times 10^{14}\) FLOP/s) at 40% MFU, that takes \(2.028\times 10^{20}/(1.248\times 10^{14}) \approx 1.63\times 10^{6}\) seconds \(\approx\) <strong>19 days on one GPU</strong>.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Midway through pretraining, loss suddenly jumps from 2.1 to 3.6 and stays elevated for several steps. What is the standard response?</p>
  <ul class="opts">
    <li>Keep running unchanged because adaptive optimizers heal spikes automatically</li>
    <li>Raise the learning rate \(10\times\) briefly to jump out of the bad loss basin</li>
    <li>Reset all weights to random initialization and restart training from step 0</li>
    <li data-ok>Roll back to a prior checkpoint, skip the batch, cut LR, tighten clipping</li>
  </ul>
  <p class="why">
    An unrecovered loss spike usually means one bad batch pushed weights into a damaged region. Rolling back to a recent checkpoint, skipping the offending data, reducing LR slightly, and tightening gradient clipping (lowering \(c\)) is the standard engineering rescue—and why frequent checkpointing is non-negotiable.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">How does Warmup–Stable–Decay (WSD) solve cosine decay's fixed-horizon limitation?</p>
  <ul class="opts">
    <li data-ok>It holds peak LR flat and branches into rapid decay whenever a checkpoint is needed</li>
    <li>It decays LR linearly from step 1 so no separate warmup phase is ever required</li>
    <li>It restarts a new cosine schedule from zero every time training extends past plan</li>
    <li>It freezes the learning rate permanently at the warmup floor across all checkpoints</li>
  </ul>
  <p class="why">
    Cosine decay locks total steps \(T_{\text{steps}}\) before step 1. WSD stays at a flat plateau \(\eta_{\max}\) through the main run and forks off a short high-signal annealing/decay branch whenever you want to ship a checkpoint, while the main run can continue scaling.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Why did bf16 replace fp16 as the default 16-bit format for LLM pretraining?</p>
  <ul class="opts">
    <li>Its extra mantissa bits stop small gradient updates from rounding to zero</li>
    <li>Its 10-bit mantissa preserves small gradients better than fp16's 7-bit one</li>
    <li>Its hardware loss scaler multiplies small gradients automatically each step</li>
    <li data-ok>Its 8-bit exponent matches fp32 range, preventing overflow without scaling</li>
  </ul>
  <p class="why">
    fp16 has only a 5-bit exponent (max \(\approx 65{,}504\), smallest normal \(\approx 6.1\times 10^{-5}\)) and constantly overflows or underflows without dynamic loss scaling. bf16 trades mantissa bits for fp32's full 8-bit exponent range, eliminating loss scaling and precision crashes.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">In AdamW with \(\beta_1 = 0.9\), \(m_0 = 0\), and first-step gradient \(g_1 = 8\), what are the raw momentum \(m_1\) and bias-corrected \(\hat m_1\)?</p>
  <ul class="opts">
    <li>\(m_1 = 8,\; \hat m_1 = 8\) (momentum initializes equal to first gradient)</li>
    <li>\(m_1 = 7.2,\; \hat m_1 = 72\) (multiplying by \(\beta_1\), dividing by \(1-\beta_1\))</li>
    <li data-ok>\(m_1 = 0.8,\; \hat m_1 = 8\) (from \(0.1 \times 8\), restored by dividing by \(0.1\))</li>
    <li>\(m_1 = 0.8,\; \hat m_1 = 0.8\) (bias correction applies to \(v_t\) only)</li>
  </ul>
  <p class="why">
    \(m_1 = 0.9 \times 0 + 0.1 \times 8 = 0.8\), which is \(10\times\) smaller than \(g_1\) due to zero initialization; dividing by \(1 - \beta_1^1 = 0.1\) restores \(\hat m_1 = 8\) exactly. Both \(m_t\) and \(v_t\) are bias-corrected so early step ratios are not distorted.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">Why do frontier labs routinely "overtrain" models far past Chinchilla's \(D/N \approx 20\) ratio?</p>
  <ul class="opts">
    <li data-ok>Extra training compute for a smaller model pays back via cheaper serving</li>
    <li>Chinchilla's compute rule only applies to models under 1B parameters</li>
    <li>Overtraining past \(20N\) is required to stabilize Mixture-of-Experts routing</li>
    <li>Validation loss cannot decrease further unless \(D/N\) exceeds \(1{,}000\)</li>
  </ul>
  <p class="why">
    Chinchilla minimizes <em>training compute alone</em>. Once massive inference traffic enters total cost, shifting compute into more tokens for a smaller model (such as Llama 3 8B on 15T tokens or Qwen3-8B on 36T tokens) pays back many times over in cheaper serving.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">What is the core mathematical effect of Muon's 5 Newton–Schulz iterations on a 2D weight momentum matrix \(M\)?</p>
  <ul class="opts">
    <li>Clamping every scalar matrix entry independently into \(\{-1, +1\}\)</li>
    <li data-ok>Equalizing nonzero singular values so quiet directions advance equally</li>
    <li>Removing weight decay so hidden-layer weight norms can grow unboundedly</li>
    <li>Replacing backpropagation with exact full-rank SVD on every mini-batch</li>
  </ul>
  <p class="why">
    AdamW scales scalar entries independently and cannot fix lopsided matrix singular values. Muon uses 5 Newton–Schulz iterations (15 bf16 GEMMs) to approximate the polar factor \(UV^\top\), collapsing the momentum condition number toward 1 while also dropping AdamW's second-moment buffer (halving optimizer-state VRAM).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 8</div>
  <p class="q">In OpenAI's modular-addition grokking experiment, training loss is already near zero while validation accuracy is still 0%. What drives the eventual sudden jump to 99%+ validation accuracy?</p>
  <ul class="opts">
    <li>Validation labels gradually leak into later mini-batches during training</li>
    <li>The learning rate is spiked \(100\times\) late in training to jolt weights</li>
    <li data-ok>Weight decay starves the high-norm lookup table until a compact circuit wins</li>
    <li>Attention heads automatically prune \(90\%\) of weights after step 10,000</li>
  </ul>
  <p class="why">
    Once training cross-entropy approaches zero, weight decay remains active every step. Memorizing answers requires a large weight norm, whereas the true modular-addition Fourier circuit is compact with a tiny norm—so weight decay gradually starves the lookup circuit and triggers the generalization phase transition.
  </p>
</div>

<div class="quiz quiz-blank" data-ans="400" data-tol="5">
  <div class="qlabel">Fill in · Work it out</div>
  <p class="q">In standard bf16 mixed-precision pretraining with fp32 AdamW states, each parameter consumes roughly 16 bytes of static VRAM. For a small model with \(N = 25\text{M}\) (25 million) parameters, how many decimal MB (\(1\text{ MB} = 10^6\text{ bytes}\)) of static VRAM do weights, gradients, and optimizer states occupy? (Round to the nearest whole number)</p>
  <div class="blank-wrap">
    <input type="text" class="blank-input" placeholder="Enter static VRAM in MB..." />
    <button class="blank-btn">Submit</button>
    <span class="blank-feedback"></span>
  </div>
  <p class="why">
    \(M_{\text{static}} \approx 16 \times N = 16 \times 25 \times 10^6\text{ bytes} = 400 \times 10^6\text{ bytes} = 400\text{ MB}\) (only ~2.5% of a 16 GB GPU, leaving almost all VRAM free for activations).
  </p>
</div>
`

});
