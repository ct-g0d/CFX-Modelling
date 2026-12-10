/* content-en/14-compression.js — Module 14: Compression & Model Merging */

COURSE.registerEn({

  id: "m14",

  title: "Compression & Merging",

  tags: ["Advanced", "Serving", "Practical"],

  body: String.raw`
<p class="lead">
  A 7.2B model takes <strong>14.5 GB</strong> in fp16; quantize its weights to 4-bit and it shrinks to <strong>3.85 GB</strong> — freeing over 10 GB of VRAM and speeding up single-user decode by roughly 3×.
  Now try zeroing out 90% of its FFN weights with unstructured pruning on a standard GPU: on paper 90% of the parameters are gone, yet VRAM stays at 14.5 GB and generation speed barely moves.
  That contrast is the whole point of this chapter: <strong>pruning, quantization, low-rank factorization, and model merging do not compress the same thing</strong>.
  We separate four ledgers — parameters, VRAM, compute, and wall-clock latency — and work out each one by hand.
</p>

<h3>1. First, pin down which problem compression is solving</h3>
<p>
  Compression is not meant to make a model smarter — it is meant to cut <strong>VRAM, latency, bandwidth, or serving cost</strong> while keeping quality acceptable.
  Before touching any tool, record your baseline and identify which bottleneck actually hurts:
</p>
<table class="tbl small">
  <thead><tr><th>Your bottleneck</th><th>Reach for first</th><th>Baseline to record first</th></tr></thead>
  <tbody>
    <tr><td>Weights don't fit in VRAM</td><td>Weight quantization, sharding, CPU offload</td><td>Weight GB, load time, exact OOM stage</td></tr>
    <tr><td>Generation is too slow</td><td>KV cache optimization, batching, quantization</td><td>TTFT, decode tokens/s</td></tr>
    <tr><td>Checkpoint is too huge to ship</td><td>Pruning, distillation, low-bit weights</td><td>File size, download &amp; cold-start time</td></tr>
    <tr><td>Quality drops too far</td><td>Calibration set, mixed precision, outlier protection</td><td>Task score on a fixed eval set</td></tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Entry point for beginners</h4>
  <p>
    <strong>Core taxonomy</strong>: model compression and merging span four independent (<strong>orthogonal</strong>, meaning they can be combined) techniques — <strong>Pruning</strong> (zeroing or removing redundant weights), <strong>Quantization</strong> (reducing numerical bit-width, e.g., 16-bit FP16 → 4-bit INT4), <strong>Low-Rank Factorization</strong> (approximating a large matrix as the product of two smaller matrices), and <strong>Model Merging</strong> (combining fine-tuned checkpoints in weight space).<br />
    <strong>Core systems principle</strong>: <em>unstructured sparsity is a parameter-count metric, not a wall-clock speedup metric</em> — unless hardware kernels natively skip zero entries (such as 2:4 structured sparsity on Tensor Cores), zeroed weights still consume memory bandwidth and compute cycles.<br />
    <strong>By the end, you can answer</strong>: why isn't a 90%-sparse model necessarily faster than a dense model on an A100?
    When do you have to run QAT instead of plain PTQ? Why does averaging the weights of two models from different base checkpoints produce pure gibberish?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    You need to deploy a 7B model onto a single 24 GB GPU and have four candidate pitches on the table:
    (a) 4-bit quantization, (b) pruning 50% of the FFN, (c) merging two task-specific fine-tunes into one,
    and (d) upcycling it into a sparse mixture-of-experts model. Your budget covers just one full experiment.
  </p>
  <p>
    To choose well, answer a more basic question first: <strong>are you bottlenecked on VRAM, compute, or latency?</strong>
    Those three respond completely differently to each tool: quantization shrinks both VRAM and decode latency; pruning cuts paper FLOPs,
    yet barely moves any real metric on general-purpose GPUs without structured sparsity support; model merging cuts the number of deployed checkpoints,
    saving zero bytes of VRAM or milliseconds of latency for any single model. Pick the wrong lever and you won't even be able to explain your benchmark afterwards.
  </p>
</section>

<h3>2. The big picture: Whether each of the six routes compresses VRAM, compute, or latency</h3>
<p class="bridge">
  Six techniques get grouped under "compression," yet each shrinks a different resource and demands a different training budget. Putting them side by side makes the trade-offs immediately clear.
</p>
<p>
  Start by pulling the word "compression" apart. The six routes below get lumped together constantly, yet what they act on,
  how much training budget they demand, and which metrics they actually move are completely different.
</p>
<table class="tbl small">
  <thead><tr><th>Route</th><th>What it shrinks</th><th>Main win</th><th>Needs training?</th><th>One-line mechanism</th></tr></thead>
  <tbody>
    <tr>
      <td>Quantization<br />(covered in Module 08)</td>
      <td>Bits per number</td>
      <td>VRAM ↓↓, decode latency ↓</td>
      <td>Usually no (PTQ)</td>
      <td>Snap float weights onto a low-bit integer grid: \(w \approx s(q-z)\)</td>
    </tr>
    <tr>
      <td>Pruning</td>
      <td>Nonzero elements in weight matrices</td>
      <td>Paper FLOPs ↓; <strong>in practice only structured pruning speeds up</strong></td>
      <td>Unstructured usually needs retraining</td>
      <td>Zero out or delete less-important weights by score</td>
    </tr>
    <tr>
      <td>Sparsification<br />(during training)</td>
      <td>Structure of parameters &amp; activations</td>
      <td>Compute ↓, while training recovers quality</td>
      <td>Yes (mandatory)</td>
      <td>Enforce sparsity patterns during training so weights converge inside the constraint</td>
    </tr>
    <tr>
      <td>Distillation<br />(Module 16)</td>
      <td>Architecture size of the model itself</td>
      <td>VRAM ↓, compute ↓, latency ↓</td>
      <td>Yes (train student)</td>
      <td>Guide a smaller student using a teacher's output distributions or hidden states</td>
    </tr>
    <tr>
      <td>Low-rank factorization</td>
      <td>Rank of weight matrices</td>
      <td>VRAM ↓, compute ↓</td>
      <td>Usually needs light recovery tuning</td>
      <td>Approximate \(W\) as the product of two skinny matrices \(BA\)</td>
    </tr>
    <tr>
      <td>Model merging</td>
      <td><strong>Number</strong> of models (N into 1)</td>
      <td>Deployment &amp; ops cost ↓</td>
      <td>No</td>
      <td>Add, subtract, and average directly in weight space</td>
    </tr>
  </tbody>
</table>
<p>
  Before reading the rightmost column, check column four. <strong>Quantization and model merging require virtually zero training</strong>, making them "last-mile" tools;
  pruning, sparsification, distillation, and low-rank factorization all cost training compute. That is why in real production stacks,
  quantization always goes first, merging is the go-to move when you already have a pile of fine-tunes off the same base checkpoint,
  and sparsity is only worth touching when you can afford retraining or hardware-matched formats.
</p>
<p>
  One more fact people overlook: out of all six routes, <strong>only quantization improves both VRAM and decode latency at once with almost no retraining</strong>.
  It isn't the most mathematically glamorous technique, but it has the highest return on effort by a mile. Keep that benchmark in mind as we weigh everything else.
</p>

<h3>3. Pruning: Structured vs. unstructured, and why "sparse" so rarely means "faster"</h3>
<p class="bridge">
  Pruning is where paper numbers and wall-clock speed collide head-on.
  You can delete half of a network's individual weights using <span class="t" data-tterm="magnitude pruning" data-d="Sorting weights by absolute value |w| and zeroing out the smallest fraction; looks only at weights, ignoring input activations.">magnitude pruning</span> — creating <span class="t" data-tterm="unstructured vs. structured sparsity" data-d="Unstructured sparsity zeros arbitrary individual weights (invisible to standard GPU kernels), while structured sparsity removes regular blocks or 2:4 patterns that hardware can skip.">unstructured sparsity</span> — and watch GPU latency refuse to budge by even 1%.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Magnitude pruning</strong> sorts weights by absolute value \(|w|\) and zeros the smallest fraction without consulting input activations.</p>
  <p><strong>Structured vs. unstructured sparsity</strong> contrasts hardware-skippable regular patterns (whole channels or 2:4 blocks) against scattered individual zeros that dense GPU kernels still read and multiply.</p>
</section>

<p>
  Put simply, "what gets deleted" splits pruning into two camps with completely different fates on real silicon: deleting scattered weights makes a smaller count on paper, while deleting structured blocks actually shrinks the work your GPU executes.
</p>
<table class="tbl small">
  <thead><tr><th>Dimension</th><th>Unstructured pruning</th><th>Structured pruning</th></tr></thead>
  <tbody>
    <tr><td>What gets deleted</td><td>Individual weights anywhere</td><td>Whole rows / columns / attention heads / blocks</td></tr>
    <tr><td>Sparsity pattern</td><td>Irregular</td><td>Regular (e.g., drop 2 out of every 4 contiguous values)</td></tr>
    <tr><td>Storage</td><td><strong>Needs indices</strong> (CSR / bitmaps); can end up larger</td><td>Shrinks tensor dimensions directly, no index overhead</td></tr>
    <tr><td>Standard GPU speedup</td><td>Virtually none</td><td>Yes (Sparse Tensor Cores from NVIDIA Ampere onward, or smaller dense shapes)</td></tr>
    <tr><td>Accuracy at equal sparsity</td><td>Higher</td><td>Lower</td></tr>
    <tr><td>Representative methods</td><td>Magnitude pruning, Wanda, SparseGPT</td><td>Channel pruning, head pruning, 2:4 sparsity</td></tr>
  </tbody>
</table>

<h4>3.1 Hardware reality: Why standard GPUs are blind to zeros</h4>
<p>
  Standard GPU matrix-multiply kernels (like cuBLAS) assume operands are <strong>dense</strong>: they stream fixed-size tiles out of VRAM
  and feed Tensor Cores on a rigid clockwork schedule. Stick a zero inside that matrix and the kernel doesn't read one byte less or skip a single multiply-accumulate.
  <em>Zeros are completely invisible to dense kernels.</em>
</p>
<p>
  Starting with the Ampere architecture, NVIDIA added <strong>fine-grained structured sparsity</strong>: on an A100 this takes the form of the
  <strong>2:4 pattern</strong> — out of every 4 contiguous weights, at least 2 must be zero. Sparse Tensor Cores multiply-accumulate only the nonzero entries,
  doubling the math throughput of that GEMM path while nearly halving the compressed weight footprint (44% smaller after packing tiny 2-bit index metadata; NVIDIA Technical Blog, 2020).
</p>
<p>
  Read the wording carefully, though: it doubles <strong>that single GEMM path</strong>. That very same NVIDIA report measures per-layer speedups on BERT-Large of
  <strong>1.3×–1.6×</strong>, not 2× — and notes explicitly that larger workloads benefit more.
  <em>Hold onto that gap: 2× on paper, 1.3×–1.6× in real kernels.</em>
</p>

<h4>3.2 From magnitude pruning to Wanda: The scoring function is the whole game</h4>
<p>
  Magnitude pruning fits in half a line: sort by \(|w|\) and drop the smallest entries. It looks strictly at weights and ignores activations —
  a surprisingly tough baseline on small vision/NLP models, yet one that degrades sharply on large LLMs.
</p>
<p>
  <span class="t" data-tterm="Wanda" data-d="One-shot LLM pruning method scoring each weight by |W_ij| times the L2 norm of input channel j's calibration activations, ranked per output row without retraining."><strong>Wanda</strong></span> (Sun, Liu, Bair &amp; Kolter, ICLR 2024, arXiv:2306.11695) fixes this with one simple change to the score:
  multiply each weight's magnitude by <em>the L2 norm of its corresponding input channel's activations</em>, and rank candidates <strong>per output row</strong>.
  Why? Because LLMs develop emergent outlier features — a tiny fraction of input channels carry huge activation norms,
  so severing weights attached to those channels hurts far worse than severing ordinary ones.
  Wanda needs zero retraining and zero Hessian inversions, yet cleanly beats magnitude pruning
  and rivals heavy weight-update methods.
</p>
<p>
  <span class="t" data-tterm="SparseGPT" data-d="One-shot second-order pruning method that solves layer-wise sparse reconstruction via approximate inverse-Hessian updates to remaining weights."><strong>SparseGPT</strong></span> (Frantar &amp; Alistarh, ICML 2023, arXiv:2301.00774) takes a complementary route: cast pruning as a <em>layer-wise sparse reconstruction problem</em>
  solved in one shot with approximate second-order (inverse-Hessian) updates to the remaining weights. It showed for the first time that 175B-scale GPT models can be pruned to at least 50% sparsity <strong>without retraining</strong> at minimal accuracy loss —
  finishing OPT-175B or BLOOM-176B in under 4.5 hours, keeping perplexity impact negligible even at 60% unstructured sparsity,
  generalizing cleanly to 2:4 and 4:8 semi-structured patterns, and stacking with weight quantization.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Wanda's one-line pruning score</h4>
  <p>For row \(i\), column \(j\) of a weight matrix, importance equals weight magnitude times the input channel's activation norm:</p>
  \[ s_{ij} = |W_{ij}| \cdot \lVert X_j \rVert_2 \]
  <p>
    Here \(X_j\) collects the activations of input channel \(j\) across a small calibration batch. Compare \(s_{ij}\) row by row,
    keep the top entries, and zero out the rest. Check the two extremes:
  </p>
  <p>
    <strong>Weights only</strong> (set every \(\lVert X_j\rVert_2\) to 1) collapses back to magnitude pruning;
    <strong>activations only</strong> (set every \(|W_{ij}|\) to 1) collapses to pure input-channel pruning.
    Wanda's insight is that their <em>product</em> beats either one alone, without computing a single gradient or second-order matrix.
  </p>
  <p>
    Notice the compute cost too: estimating \(\lVert X_j\rVert_2\) takes just one forward pass over a tiny calibration set,
    so Wanda costs roughly one inference pass rather than a training run.
  </p>
</section>

<h3>4. Sparsity vs. accuracy: A practical rule-of-thumb curve</h3>
<p>
  Treat the table below as an <strong>order-of-magnitude map</strong>, not universal constants. Use it to sanity-check whether
  your target sparsity sits in the safe zone, the recoverable zone, or the cliff-edge zone — and what machinery it demands.
</p>
<table class="tbl small">
  <thead><tr><th>Unstructured sparsity</th><th>Magnitude pruning (no retrain)</th><th>One-shot calibration methods (Wanda / SparseGPT)</th><th>Notes</th></tr></thead>
  <tbody>
    <tr><td>0 – 20%</td><td>Virtually lossless</td><td>Virtually lossless</td><td>Safe territory, though savings are tiny</td></tr>
    <tr><td>50%</td><td>Noticeable drop</td><td>Near-lossless</td><td>SparseGPT reports minimal loss at "at least 50% sparsity"</td></tr>
    <tr><td>60%</td><td>Steep drop</td><td>Negligible perplexity bump</td><td>Practical one-shot frontier on OPT-175B / BLOOM-176B</td></tr>
    <tr><td>70 – 80%</td><td>Usually broken</td><td>Needs iterative updates or retraining</td><td>Quality degradation starts eating up any savings</td></tr>
    <tr><td>90%+</td><td>Collapses</td><td>Works only on ultra-redundant fine-tuning deltas</td><td>See DARE in Section 8.3 — acts on task deltas, not base weights</td></tr>
  </tbody>
</table>
<p>
  That bottom row gets misquoted all the time, so let's make it crystal clear right now: when DARE drops <strong>90% or even 99% of delta parameters</strong>
  (fine-tuned weights minus base pretrained weights), it works because SFT deltas are tiny perturbations (typically within ±0.002) packed with redundancy.
  Dropping 90% of fine-tuning deltas and dropping 90% of pretrained base weights are <strong>two completely different universes</strong> —
  one trims redundant nudges on top of intact knowledge, while the other rips out the knowledge itself.
</p>
<p>
  One more empirical rule worth keeping: <strong>sparsity hurts accuracy nonlinearly</strong>.
  Quality barely moves from 0% to 50%, then hits a knee where every extra percent of sparsity costs real capability.
  Where that knee sits depends on model scale, layer type (FFNs tolerate more pruning than attention), and per-layer allocation —
  so strong pruning pipelines assign <em>non-uniform sparsity per layer</em> rather than one flat global percentage.
</p>

<h3>5. Mathematical core: Hand-calculating the four ledgers of pruning</h3>
<p class="bridge">
  To see why 50% fewer weights does not mean 50% less VRAM or 2× speed, let's work through all four ledgers — parameters, storage bytes, FLOPs, and real latency — on a concrete 8B-class FFN block.
</p>
<p>
  Take a model with \(L = 32\), \(d = 4096\), and \(d_{ff} = 14336\) (Llama-3-8B scale; see Module 04).
  Suppose we prune only the FFN layers with retention ratio \(r = 0.5\) (50% sparsity).
</p>
<p><strong>Ledger 1: Parameter count.</strong> One SwiGLU FFN layer holds three matrices totaling</p>
\[ N_{\text{ffn}} = 3\,d\,d_{ff} = 3 \times 4096 \times 14336 \approx 1.762 \times 10^{8} \]
<p>Across all 32 layers:</p>
\[ N_{\text{ffn,tot}} = 32 \times 1.762 \times 10^{8} \approx 5.64 \times 10^{9} \]
<p>
  Keep half, and you are left with roughly \(2.82 \times 10^{9}\) nonzero entries — "saving" 2.82B weights on paper.
  Sounds great, except that is strictly the <strong>parameter ledger</strong>, not saved VRAM.
</p>

<p><strong>Ledger 2: VRAM footprint.</strong> Four storage layouts give wildly different answers:</p>
<table class="tbl small">
  <thead><tr><th>Storage format</th><th>Bytes per weight / stored entry</th><th>Footprint of 5.64B FFN weights</th><th>Takeaway</th></tr></thead>
  <tbody>
    <tr><td>Dense fp16</td><td>2</td><td>11.3 GB</td><td>Unpruned baseline</td></tr>
    <tr><td>Zero-masked dense tensor</td><td>2</td><td><strong>11.3 GB</strong></td><td>Most common beginner mistake: saves zero bytes of VRAM</td></tr>
    <tr><td>CSR sparse format</td><td>2 (value) + 4 (col index)</td><td>≈ 16.9 GB</td><td><strong>Even larger</strong>: 2.82B × 6 B beats dense 11.3 GB</td></tr>
    <tr><td>2:4 structured format</td><td>1.125 effective/orig weight</td><td>≈ 6.3 GB</td><td>Every 4 weights store 2 fp16 values + two 2-bit indices</td></tr>
  </tbody>
</table>
<p>
  Burn that CSR row into memory: fewer nonzeros <em>does not automatically mean</em> fewer bytes.
  In standard 32-bit CSR, every surviving fp16 weight drags along a 4-byte column index (plus row pointers);
  at 50% sparsity, index overhead more than wipes out the value savings.
  <strong>Only hardware-native structured compression (like 2:4) comes almost for free</strong>, because tiny 2-bit indices pack tightly into hardware metadata.
</p>

<p><strong>Ledger 3: Compute (FLOPs) via Amdahl's law.</strong> Suppose FFN layers account for \(2/3\) of forward GEMM compute
and everything else (attention projections, etc.) takes the remaining \(1/3\). Ideally, cutting FFN work to \(r = 0.5\) gives:</p>
\[ S_{\text{ideal}} = \frac{1}{\tfrac{2}{3}\cdot 0.5 + \tfrac{1}{3}} = \frac{1}{0.667} \approx 1.5 \]
<p>
  In reality, 2:4 Sparse Tensor Cores speed up those FFN GEMMs by \(k\), where measured \(k \approx 1.4\) (from the 1.3×–1.6× range in Section 3.1):
</p>
\[ S_{\text{real}} = \frac{1}{\tfrac{2}{3}\cdot\tfrac{1}{1.4} + \tfrac{1}{3}} = \frac{1}{0.810} \approx 1.24 \]
<p>
  Above we plugged in the single midpoint \(k = 1.4\). Stated honestly as a range:
  at \(k = 1.3\), \(S_{\text{real}} = 1/(0.5128 + 0.3333) \approx 1.18\);
  at \(k = 1.4\), ~1.24; and at \(k = 1.6\), \(S_{\text{real}} = 1/(0.4167 + 0.3333) \approx 1.33\).
  So "1.3×–1.6× kernel speedup from 2:4 sparsity" translates end-to-end into roughly <strong>1.2×–1.3×</strong>,
  with the typical \(k \approx 1.3\)–\(1.4\) band landing around <strong>1.2×–1.25×</strong>.
  Keep that conversion handy: whenever a paper quotes isolated kernel speedups without dividing through Amdahl's denominator, cut the claimed <em>extra speedup gain</em> \((k - 1)\) by ~40%–45% (e.g., a +40% kernel win becomes ~+24% end-to-end) before putting it in your architecture doc.
</p>
<p>
  And if you use 90% <strong>unstructured</strong> sparsity on dense GPU kernels that don't skip zeros? Then
  \(S \approx 1.0\) — <em>90% of the parameters are gone, and wall-clock speed hasn't budged an inch.</em>
</p>

<p><strong>Ledger 4: Five reasons real-world speedup always trails paper FLOPs.</strong></p>
<p>
  <strong>① Amdahl's law.</strong> The untouched \(1/3\) sets a hard ceiling.
  \(S_{\text{ideal}} = 1.5\) instead of 2.0 above because attention projections, norms, and activations still run at full cost.
</p>
<p>
  <strong>② Hardware accelerates only specific sparsity patterns.</strong> General Tensor Cores have zero instructions for arbitrary unstructured zeros;
  actually skipping work requires specialized sparse kernels or hardware-supported patterns like 2:4.
  That is the most frequently ignored wall between "sparse" and "fast."
</p>
<p>
  <strong>③ Matrix shapes and batch sizes.</strong> Sparse Tensor Core kernels need large \(M\), \(N\), and \(K\) dimensions to saturate pipelines.
  During small-batch, short-prompt, single-token autoregressive decode, matrices are skinny vectors/slivers where sparse kernels yield almost nothing.
</p>
<p>
  <strong>④ Decode is memory-bandwidth-bound, not compute-bound.</strong> Recall Module 08:
  decode step time is roughly "weight bytes read ÷ VRAM bandwidth."
  If pruning <em>didn't shrink stored byte count</em> (e.g., zero-masked dense tensors), decode speed stays <strong>100% unchanged</strong>.
  Never accept the claim "sparsity speeds up inference" without asking which stage and which storage format.
</p>
<p>
  <strong>⑤ Hidden overheads.</strong> Metadata/index decoding, warp load imbalance under irregular sparsity,
  and retraining compute spent recovering accuracy — none of which show up in "% parameters pruned."
</p>

<h3>6. QAT vs. PTQ: When you have to "quantize while training"</h3>
<p class="bridge">
  Unlike pruning, quantization shrinks actual stored bytes directly — and its sharpest workflow split comes down to timing.
  You can snap finished weights onto an integer grid via <span class="t" data-tterm="Post-Training Quantization (PTQ)" data-d="Converting already-trained weights into low-bit integers using a small calibration batch, requiring minutes rather than a training loop.">Post-Training Quantization (PTQ)</span>, or simulate rounding noise during training via <span class="t" data-tterm="Quantization-Aware Training (QAT)" data-d="Inserting fake-quantization rounding during training while keeping floating-point master weights and routing gradients via a straight-through estimator.">Quantization-Aware Training (QAT)</span> using a <span class="t" data-tterm="straight-through estimator (STE)" data-d="Treating non-differentiable rounding/clamping as the identity function during backpropagation so gradients flow straight through.">straight-through estimator (STE)</span>.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>PTQ</strong> converts finished weights directly into low-bit integers using a tiny calibration batch, needing no retraining.</p>
  <p><strong>QAT</strong> simulates rounding during training while keeping float master weights so the optimizer adapts to grid noise.</p>
  <p><strong>Straight-through estimator (STE)</strong> passes gradients unchanged across non-differentiable rounding steps during QAT backpropagation.</p>
</section>

<p>
  In plain words, PTQ is compressing a finished photograph after the shoot, while QAT is adjusting your lighting while watching a compressed preview monitor.
  Because PTQ immediately casts tensors to low-bit dtypes in minutes, it is always your first move; QAT keeps float weights alive through a full training loop and only converts at the end (PyTorch torchao QAT workflow).
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>The mathematical difference between real and fake quantization</h4>
  <p><strong>True quantization (used in PTQ &amp; final deployment)</strong> — compute integers and store low-bit dtypes:</p>
  \[ q = \mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right) + z,\ q_{\min},\ q_{\max}\right), \qquad q \ \text{stored as int8/int4} \]
  \[ x_{q} = s\,(q - z) \qquad (\text{dequantized float reconstruction}) \]
  <p><strong>Fake quantization (used during QAT training)</strong> — simulate grid error while keeping float tensors:</p>
  \[ \hat{x} = s\!\left(\mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right) + z,\ q_{\min},\ q_{\max}\right) - z\right) \]
  <p>
    The whole trick sits in backprop: the true derivative of \(\mathrm{round}\) is zero almost everywhere,
    so QAT defines \(\partial \hat{x} / \partial x \approx 1\) inside the clamp range, passing gradients straight through untouched.
    That is the straight-through estimator (STE).
  </p>
  <p>
    <strong>An immediate payoff</strong>: because fake quantization's forward values match deployed quantization bit-for-bit,
    the loss landscape the optimizer "feels" during training already includes quantization noise — nudging weights into flat regions
    <em>that stay accurate even after snapping onto coarse integer grids</em>. Simple, and remarkably effective.
  </p>
</section>

<table class="tbl small">
  <thead><tr><th>Dimension</th><th>PTQ (Post-Training Quantization)</th><th>QAT (Quantization-Aware Training)</th></tr></thead>
  <tbody>
    <tr><td>What it needs</td><td>Hundreds to a few thousand calibration examples</td><td>Full training / fine-tuning pipeline, data, and GPUs</td></tr>
    <tr><td>Compute cost</td><td>Minutes to a few hours</td><td>Same order as a full fine-tuning run</td></tr>
    <tr><td>4-bit weight-only</td><td>Usually plenty good (GPTQ / AWQ / NF4)</td><td>Slightly tighter, rarely mandatory</td></tr>
    <tr><td>Sub-4-bit or aggressive low-bit activations</td><td>Frequently collapses</td><td>Often the only viable path</td></tr>
    <tr><td>Typical sweet spot</td><td>Standard LLM serving, consumer GPUs, rapid iteration</td><td>Edge NPUs, vision backbones, int8 activations, razor-thin accuracy budgets</td></tr>
    <tr><td>Recovers 100% of drop?</td><td>—</td><td><strong>No</strong> — recovers a substantial fraction, not all</td></tr>
  </tbody>
</table>
<p>
  "Recovers a fraction, not all" is backed directly by benchmarks. In PyTorch torchao's published results
  on gemma3-12b-it: bf16 baseline WikiText perplexity is 9.1477,
  plain int4 PTQ rises to 9.7745, and int4 QAT brings it back down to 9.5631 —
  recovering <strong>roughly 34%</strong> of the perplexity gap, and recovering ~45% on BBH.
  Modest numbers, super consistent lesson: <em>QAT claws back part of PTQ's accuracy drop — it is not magic, and it isn't free.</em>
</p>
<p>
  <strong>A terminology trap you must avoid</strong>: <span class="t" data-tterm="QLoRA" data-d="Fine-tuning method that freezes a 4-bit NF4 base model and trains floating-point LoRA adapters alongside it; distinct from QAT because base weights stay frozen.">QLoRA</span> is NOT QAT.
  QLoRA (Dettmers et al., NeurIPS 2023, arXiv:2305.14314) quantizes the base model to 4-bit, <strong>freezes</strong> it solid, and trains small floating-point LoRA adapters alongside it.
  It optimizes adapter weights rather than adapting base weights to quantization grid noise; at serving time the base stays 4-bit while LoRA weights stay 16-bit (unless merged and re-quantized).
</p>
<p>
  <strong>Practical decision order</strong>: try strong PTQ first (GPTQ / AWQ / NF4);
  escalate to QAT only when quality loss exceeds tolerance, your target NPU demands int8 activations, or you are pushing weights below 4-bit.
  Following that order saves huge amounts of GPU time.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild: the Llama-3 8B 4-bit quantization shock (2024)</h4>
  <p>
    For two years, community lore held that 4-bit PTQ was "basically lossless."
    Then Meta released <strong>Llama-3 8B (2024)</strong> — heavily overtrained on <strong>15 trillion tokens</strong>, far beyond the classic Chinchilla token-to-parameter ratio — and practitioners got an unwelcome shock: naive 4-bit PTQ degraded Llama-3 8B noticeably <em>more</em> than older, less-trained 7B models like Llama-2.
    Follow-up scaling studies soon pinpointed the mechanism: squeezing 15T tokens of knowledge into just 8B weights strips away parameter redundancy and drives up <strong>token-per-parameter density</strong>, leaving far less slack to absorb rounding noise.
    The more heavily overtrained a compact model is, the more sensitive it becomes to sloppy quantization — making careful calibration, smaller group sizes, or QAT much more valuable on modern small models.
    By 2025–2026, long chain-of-thought reasoning models (such as Qwen3 and DeepSeek-R1 distillates) sharpened the same lesson: even when broad WikiText perplexity barely moves, tiny per-step rounding errors shrink top-token logit margins and compound across multi-thousand-token reasoning chains and strict tool-call schemas (see Module 08 Section 6).
  </p>
</section>

<h3>7. Worked scratchpad: GPTQ second-order compensation, AWQ channel scaling, and low-rank factorization</h3>
<p>
  Naive round-to-nearest lets tiny rounding errors pile up across thousands of columns until 4-bit reasoning falls apart.
  Two modern PTQ workhorses stop that erosion from opposite angles: <span class="t" data-tterm="GPTQ" data-d="A one-shot PTQ method that uses inverse-Hessian cross-channel correlations so unquantized weights shift to cancel earlier columns' rounding errors.">GPTQ</span> (Frantar et al., ICLR 2023, arXiv:2210.17323) adjusts unquantized neighbor weights using second-order curvature, while <span class="t" data-tterm="AWQ (Activation-aware Weight Quantization)" data-d="A lightweight PTQ method that scales up weights tied to high-magnitude outlier activation channels before rounding, protecting them with zero runtime overhead.">AWQ (Activation-aware Weight Quantization)</span> (Lin et al., MLSys 2024, arXiv:2306.00978) shields the ~1% of outlier activation channels before rounding.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>GPTQ</strong> uses layer-wise inverse-Hessian correlations to nudge unquantized weights so they cancel the rounding error of already-quantized columns.</p>
  <p><strong>AWQ</strong> multiplies weights on high-magnitude outlier input channels by a protective scale before rounding, folding the inverse scale into LayerNorm at zero runtime cost.</p>
</section>

<p>
  Put simply, GPTQ fixes rounding errors <em>after</em> they happen by asking neighboring weights to compensate, whereas AWQ prevents the worst errors <em>before</em> they happen by giving loud outlier channels finer resolution. Let us work through both on scratch paper.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Workbench A: Prerequisite definitions &amp; notation (quantization grids, Hessians, and OBS)</h4>
  <p>
    <strong>Prerequisite 1 (Symmetric vs. asymmetric uniform linear quantization):</strong>
    Given real floating-point weights \(w \in [w_{\min}, w_{\max}]\) and target bit-width \(b\) (\(2^b\) discrete levels):
  </p>
  <ul>
    <li>
      <strong>Symmetric quantization:</strong>
      Locks the zero-point at \(z = 0\) and clips symmetrically to \(w_{\text{abs}} = \max(|w|)\) (using the centered range \([-(2^{b-1}-1), 2^{b-1}-1]\), which drops two's complement's extra negative code \(-2^{b-1}\) so zero stays exact). Scale and integer quantization follow:
      \[ s = \frac{w_{\text{abs}}}{2^{b-1} - 1}, \qquad q = \mathrm{clip}\!\left(\left\lfloor \frac{w}{s} \right\rceil, -(2^{b-1} - 1), 2^{b-1} - 1\right) \]
      Dequantized reconstruction is simply \(\hat{w} = s \cdot q\). Hardware loves this because skipping nonzero zero-point shifts speeds up inner-loop GEMMs.
    </li>
    <li>
      <strong>Asymmetric quantization:</strong>
      Adds an unsigned integer zero-point \(z \in \{0, \dots, 2^b - 1\}\) (for \(w_{\min} \le 0 \le w_{\max}\); alternatively, some formats store the float floor \(w_{\min}\) directly as \(\hat{w} = s q + w_{\min}\)) so the grid spans skewed intervals tightly without wasting codes:
      \[ s = \frac{w_{\max} - w_{\min}}{2^b - 1}, \qquad z = \mathrm{clip}\!\left(\left\lfloor -\frac{w_{\min}}{s} \right\rceil, 0, 2^b - 1\right) \]
      \[ q = \mathrm{clip}\!\left(\left\lfloor \frac{w}{s} \right\rceil + z, 0, 2^b - 1\right), \qquad \hat{w} = s(q - z) \]
    </li>
  </ul>
  <p>
    <strong>A-Level calculus intuition before the Hessian matrix</strong>: for a 1D curve at a minimum, the slope \(f'(w^*)=0\), so what decides how badly rounding \(w\) hurts is the second derivative \(f''(w^*)\) — a steep narrow bowl (large \(f''\)) punishes tiny rounding errors, while a flat bowl (small \(f''\)) barely notices. The <strong>Hessian matrix \(H\)</strong> is simply \(f''\) across many weights at once: diagonal entries \(H_{ii}\) measure how steep each weight is, and off-diagonals \(H_{ij}\) tell you which neighbor weights can shift slightly to cancel your rounding error.
  </p>
  <p>
    <strong>Prerequisite 2 (Second-order Taylor expansion &amp; layer-wise Hessian):</strong>
    Let \(\mathcal{L}(w)\) be the loss around a converged pretrained optimum \(w^*\), where the first-order gradient vanishes: \(g = \nabla \mathcal{L}(w^*) \approx 0\).
    Under a small quantization perturbation \(\Delta w = \hat{w} - w^*\), the loss increase is governed by the second-order quadratic form:
  </p>
  \[ \Delta \mathcal{L} = \mathcal{L}(w^* + \Delta w) - \mathcal{L}(w^*) = g^{\top} \Delta w + \frac{1}{2} \Delta w^{\top} H \Delta w + \mathcal{O}(\|\Delta w\|^3) \approx \frac{1}{2} \Delta w^{\top} H \Delta w \]
  <p>
    where \(H = \nabla^2 \mathcal{L}(w^*) \in \mathbb{R}^{d \times d}\) is the symmetric <strong>positive-semidefinite</strong> Hessian (meaning \(\Delta w^{\top} H \Delta w \ge 0\) for every shift \(\Delta w\): the loss bowl curves upward or stays flat in every direction).
    In modern layer-wise LLM compression (SparseGPT / GPTQ), the objective is the squared layer-output reconstruction error \(\mathcal{L} = \|X w - X \hat{w}\|_2^2\) over calibration inputs.
    Expanding that quadratic gives a super clean Hessian (with small diagonal dampening \(H \leftarrow H + \lambda_{\text{damp}} I\), typically \(0.01 \cdot \overline{\mathrm{diag}(H)}\), added before Cholesky inversion to keep \(H\) invertible on finite calibration sets):
  </p>
  \[ H = 2 X^{\top} X \]
  <p>
    where \(X \in \mathbb{R}^{m \times d}\) stacks the calibration token activations entering this linear layer.
    Therefore, inside \(H\), diagonal entry \(i\) (\(H_{ii} = 2 \sum_{k=1}^m X_{ki}^2\)) is strictly proportional to the L2 energy of input channel \(i\), while off-diagonal covariance \(H_{ij}\) captures linear correlation across input feature channels.
  </p>
  <p>
    <strong>Prerequisite 3 (Classic Optimal Brain Surgeon, OBS):</strong>
    Hassibi &amp; Stork (1993) asked: if we force coordinate \(q\) to change by a fixed amount (pruning to zero or snapping to the nearest grid point, creating fixed residual \(\mathbf{e}_q^{\top} \Delta w = \hat{w}_q - w_q\)),
    how should we adjust all remaining unquantized weights simultaneously so the quadratic loss \(\frac{1}{2} \Delta w^{\top} H \Delta w\) hits its exact global minimum?
  </p>
</section>
<div class="acc" data-t="Deep dive: GPTQ closed-form second-order compensation (from OBS to column-by-column quantization)" data-badge="Advanced">
  <div class="acc-body">
    <p>
      <strong>Practical shortcut: you do not need to memorize this proof on a first pass — just remember its core rule.</strong>
      The whole rule fits in one sentence: GPTQ uses cross-channel input correlations (off-diagonal Hessian entries) so remaining unquantized weights absorb error made on already-quantized weights —
      meaning your calibration batch must match real deployment inputs; calibrating a domain-specific model on generic web text is malpractice.
      Serving angle: 4-bit GPTQ shrinks 7B weights from ~14.5 GB to ~3.85 GB (Section 9.1's table), fits on a modest single GPU,
      and boosts or preserves decode tok/s (since decode is bandwidth-bound; see Section 5); the price is a one-time calibration &amp; layer-wise Cholesky factorization pass (a fast triangular factorization of \(H^{-1}\) that avoids re-inverting the matrix at every column; minutes to an hour)
      plus a few points of potential tail-distribution drift. Skip it whenever the fp16 model already fits comfortably and meets latency targets.
      On a first read, feel free to jump straight to the 2×2 worked numbers below or Workbench C's AWQ example.
    </p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Workbench B: Closed-form GPTQ second-order derivation &amp; 2×2 Hessian hand calculation</h4>
  <p>
    <strong>Theorem (GPTQ / OBS optimal weight-compensation closed form):</strong>
    Let \(q\) be the index of the weight currently being quantized, producing fixed rounding residual \(w_q - \mathrm{quant}(w_q)\).
    Subject to the equality constraint \(\mathbf{e}_q^{\top} \Delta w = \mathrm{quant}(w_q) - w_q\), the perturbation vector minimizing \(\frac{1}{2} \Delta w^{\top} H \Delta w\) is:
  </p>
  \[ \Delta w = - \frac{w_q - \mathrm{quant}(w_q)}{[H^{-1}]_{qq}} \cdot [H^{-1}]_{:, q} \]
  <p>
    <strong>Algebraic proof (constrained optimization with a Lagrange multiplier):</strong>
    Geometrically, at the constrained minimum, the objective's gradient must point straight into the constraint wall, so we introduce a scalar multiplier \(\lambda \in \mathbb{R}\) and set the combined gradient to zero:
  </p>
  \[ \mathcal{L}(\Delta w, \lambda) = \frac{1}{2} \Delta w^{\top} H \Delta w + \lambda \left(\mathbf{e}_q^{\top} \Delta w - (\mathrm{quant}(w_q) - w_q)\right) \]
  <p>
    Differentiate with respect to \(\Delta w\) and set the gradient to zero:
  </p>
  \[ \frac{\partial \mathcal{L}}{\partial \Delta w} = H \Delta w + \lambda \mathbf{e}_q = 0 \implies \Delta w = -\lambda H^{-1} \mathbf{e}_q = -\lambda [H^{-1}]_{:, q} \]
  <p>
    Here \([H^{-1}]_{:, q}\) denotes column \(q\) of the inverse Hessian. Substitute this into the scalar constraint \(\mathbf{e}_q^{\top} \Delta w = \mathrm{quant}(w_q) - w_q\):
  </p>
  \[ \mathbf{e}_q^{\top} \left( -\lambda [H^{-1}]_{:, q} \right) = -\lambda [H^{-1}]_{qq} = \mathrm{quant}(w_q) - w_q \]
  <p>
    Solve immediately for \(\lambda\):
  </p>
  \[ \lambda = \frac{w_q - \mathrm{quant}(w_q)}{[H^{-1}]_{qq}} \]
  <p>
    Plug \(\lambda\) back into \(\Delta w\) to obtain GPTQ's core column-update rule:
  </p>
  \[ \Delta w = - \frac{w_q - \mathrm{quant}(w_q)}{[H^{-1}]_{qq}} \cdot [H^{-1}]_{:, q} \]
  <p>
    Substituting back into the quadratic objective gives the minimum residual error incurred by this quantization step (the classic OBS saliency score):
  </p>
  \[ E_q = \frac{1}{2} \Delta w^{\top} H \Delta w = \frac{1}{2} \frac{(w_q - \mathrm{quant}(w_q))^2}{[H^{-1}]_{qq}} \]
  <p>
    <strong>Tiny 2×2 hand calculation: Watching unquantized weights absorb rounding error</strong>
  </p>
  <p>
    Suppose a layer has two input channels with weight vector \(w = [w_1, w_2]^{\top} = [1.6, 1.0]^{\top}\),
    and calibration activations give Hessian:
  </p>
  \[ H = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix} \]
  <p>
    Both diagonal entries equal 2 (equal base energy across both channels), while the off-diagonal entry is 1 (positive correlation between the two channels).
  </p>
  <p>
    <strong>Step 1: Invert the Hessian \(H^{-1}\).</strong>
    The determinant is \(\det(H) = 2 \times 2 - 1 \times 1 = 3\). Using the standard 2×2 inverse rule (swap the diagonal, negate the off-diagonals, divide by the determinant):
  </p>
  \[ H^{-1} = \frac{1}{3} \begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix} = \begin{bmatrix} 2/3 & -1/3 \\ -1/3 & 2/3 \end{bmatrix} \]
  <p>
    <strong>Step 2: Quantize the 1st weight \(w_1\).</strong>
    Snap onto the integer grid: float \(w_1 = 1.6\) rounds up to \(\mathrm{quant}(w_1) = 2.0\).
    The rounding residual is:
  </p>
  \[ w_1 - \mathrm{quant}(w_1) = 1.6 - 2.0 = -0.4 \]
  <p>
    Read off column 1 of the inverse Hessian: \([H^{-1}]_{11} = 2/3\), and column vector \([H^{-1}]_{:, 1} = [2/3, -1/3]^{\top}\).
  </p>
  <p>
    <strong>Step 3: Plug into the closed form to compute compensation \(\Delta w\).</strong>
  </p>
  \[ \Delta w = - \frac{-0.4}{2/3} \begin{bmatrix} 2/3 \\ -1/3 \end{bmatrix} = 0.6 \begin{bmatrix} 2/3 \\ -1/3 \end{bmatrix} = \begin{bmatrix} 0.4 \\ -0.2 \end{bmatrix} \]
  <p>
    <strong>Step 4: Update the weights and inspect what happened geometrically.</strong>
  </p>
  \[ w_{\text{new}} = w + \Delta w = \begin{bmatrix} 1.6 \\ 1.0 \end{bmatrix} + \begin{bmatrix} 0.4 \\ -0.2 \end{bmatrix} = \begin{bmatrix} 2.0 \\ 0.8 \end{bmatrix} \]
  <ul>
    <li>On quantized coordinate \(w_1\): \(1.6 + 0.4 = 2.0\), landing squarely on the target integer grid point;</li>
    <li>On remaining unquantized coordinate \(w_2\): because \([H^{-1}]_{21} = -1/3 \lt 0\), \(w_2\) automatically shifts down from \(1.0\) to \(0.8\), offsetting the upward rounding overshoot of \(w_1\).</li>
  </ul>
  <p>
    <strong>Verify the error drop:</strong> rounding \(w_1\) naively (\(\Delta w = [0.4, 0]^{\top}\)) incurs quadratic loss \(\frac{1}{2}(0.4)^2(2) = \mathbf{0.16}\). With OBS/GPTQ compensation (\(\Delta w = [0.4, -0.2]^{\top}\)), the loss drops 25% to \(\frac{1}{2}\frac{(-0.4)^2}{2/3} = \mathbf{0.12}\). (Across thousands of columns, real GPTQ sweeps in fixed column order using the Cholesky factor of \(H^{-1}\), updating only the <em>remaining unquantized</em> columns so already-quantized weights stay locked on the grid.)
  </p>
  <p>
    <strong>Sanity check: what if \(H\) were purely diagonal (zero cross-channel correlation)?</strong>
    If \(H = \mathrm{diag}(2, 2)\), then \(H^{-1} = \mathrm{diag}(1/2, 1/2)\), so \([H^{-1}]_{:, 1} = [1/2, 0]^{\top}\) and the adjustment to unquantized coordinates is identically 0.
    That is the heart of GPTQ: <strong>exploiting cross-feature correlations (off-diagonal covariance) so remaining unquantized weights actively cancel out rounding errors from earlier columns</strong>.
  </p>
</section>
  </div>
</div>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Workbench C: Hand-calculating AWQ activation-aware channel protection</h4>
  <p>
    GPTQ relies on iterative inverse-Hessian updates, which takes substantial compute across billions of parameters and can overfit tiny calibration sets if care isn't taken.
    AWQ (Activation-aware Weight Quantization; Lin et al., MLSys 2024, arXiv:2306.00978) flips the problem around and lands on a super lightweight insight:
    <strong>a weight's true importance is governed not by its own magnitude, but by the magnitude of the input activation channel it multiplies.</strong>
  </p>
  <p>
    <strong>Core trick (equivalent per-channel rescaling):</strong>
    Consider a linear layer \(Y = X W\) with \(X \in \mathbb{R}^{B \times d_{\text{in}}}\) and \(W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}\) (here \(i\) indexes input channels and \(s_i \gt 0\) is a protective channel scale, distinct from quantization step size \(\Delta_{\text{grid}}\)).
    Insert an invertible positive diagonal scaling matrix \(S = \mathrm{diag}(s_1, s_2, \dots, s_{d_{\text{in}}})\):
  </p>
  \[ Y = X W = (X S^{-1}) (S W) = \tilde{X} \tilde{W} \]
  <p>
    Mathematically this is an exact identity: weights scale up to \(\tilde{W} = S W\) while input activations scale down to \(\tilde{X} = X S^{-1}\).
    Now quantize the scaled weights:
  </p>
  \[ \hat{W} = S^{-1} \cdot \mathrm{quant}(S W) \]
  <p>
    Suppose channel \(i\) sits inside a larger weight group whose quantization step size \(\Delta_{\text{grid}}\) is set by other larger entries in the group. Scaling \(W_{ij}\) up by \(s_i\) before rounding leaves its scaled rounding error bounded by \(\frac{1}{2}\Delta_{\text{grid}}\); multiplying back by \(S^{-1}\) (dividing by \(s_i\)) shrinks its effective truncation error by \(1/s_i\):
  </p>
  \[ |\hat{W}_{ij} - W_{ij}| \le \frac{\Delta_{\text{grid}}}{2 s_i} \]
  <p>
    <strong>Why you cannot just set \(s_i = 1{,}000\) (the group-scale tradeoff):</strong>
    in real fixed-bit group quantization (e.g., 4-bit, group = 128), the group step size is \(\Delta'_{\text{grid}} = \max(|\tilde{W}_{\text{group}}|)/(2^{b-1}-1)\).
    Once \(s_i\) pushes channel \(i\)'s scaled weights past the group's old maximum, \(\Delta'_{\text{grid}}\) starts growing — which cuts into the gain on channel \(i\) while inflating rounding error by \(\Delta'_{\text{grid}}/\Delta_{\text{grid}}\) on all non-outlier channels in that group.
    AWQ resolves that balance cleanly by setting \(s_i = (\overline{|X_i|})^{\alpha}\) (mean activation magnitude raised to \(\alpha \in [0, 1]\)) and running a fast 1D grid search over \(\alpha\) to minimize layer output error.
  </p>
  <p>
    <strong>Worked toy numbers: Why outlier channels are so critical to protect</strong>
  </p>
  <p>
    Let's simulate a classic LLM activation profile on scratch paper: one extreme outlier channel next to an ordinary channel.
  </p>
  <p>
    Take a single 2-channel slice inside a larger group whose quantization step is fixed at \(\Delta_{\text{grid}} = 1\) (because other weights in the group already exceed \(5.0\)): input \(x = [x_1, x_2] = [100.0, 1.0]\) (channel 1 fires at 100, channel 2 at 1),
    paired with float weights \(w = [w_1, w_2]^{\top} = [1.24, 1.24]^{\top}\).
    The exact fp16 dot product is:
  </p>
  \[ y = x_1 w_1 + x_2 w_2 = 100.0 \times 1.24 + 1.0 \times 1.24 = 124.0 + 1.24 = 125.24 \]
  <p>
    <strong>Case 1: Naive round-to-nearest (no AWQ scaling)</strong>
  </p>
  <p>
    With integer step size 1, both weights round to \(\mathrm{quant}(w_1) = 1.0\) and \(\mathrm{quant}(w_2) = 1.0\),
    incurring identical weight error \(\delta = 1.24 - 1.0 = 0.24\).
    The quantized layer output becomes:
  </p>
  \[ \hat{y}_{\text{naive}} = 100.0 \times 1.0 + 1.0 \times 1.0 = 100.0 + 1.0 = 101.0 \]
  <p>
    Absolute output error balloons to:
  </p>
  \[ |\hat{y}_{\text{naive}} - y| = |101.0 - 125.24| = 24.24 \]
  <p>
    Look at where that came from: <strong>99.0% of the output drift (\(100.0 \times 0.24 = 24.0\)) came solely from tiny rounding error on outlier channel 1</strong>.
  </p>
  <p>
    <strong>Case 2: AWQ per-channel protective scaling</strong>
  </p>
  <p>
    Detecting channel 1's large activation norm, assign protective scale \(s_1 = 4\) while keeping \(s_2 = 1\).
  </p>
  <p>
    Scale weight 1 before quantizing:
  </p>
  \[ \tilde{w}_1 = s_1 \times w_1 = 4 \times 1.24 = 4.96 \]
  <p>
    Quantize onto the integer grid and divide back for the effective weight:
  </p>
  \[ \mathrm{quant}(\tilde{w}_1) = \mathrm{round}(4.96) = 5.0 \implies \hat{w}_1 = \frac{5.0}{s_1} = \frac{5.0}{4} = 1.25 \]
  <p>
    Channel 2 stays \(\hat{w}_2 = 1.0\). Now the quantized output is:
  </p>
  \[ \hat{y}_{\text{awq}} = 100.0 \times \hat{w}_1 + 1.0 \times \hat{w}_2 = 100.0 \times 1.25 + 1.0 \times 1.0 = 125.0 + 1.0 = 126.0 \]
  <p>
    Output error collapses to:
  </p>
  \[ |\hat{y}_{\text{awq}} - y| = |126.0 - 125.24| = 0.76 \]
  <p>
    Error dropped from <strong>24.24 down to 0.76</strong> — a 97% reduction.
    Best of all, at serving time the inverse scale \(S^{-1}\) folds cleanly into the preceding LayerNorm / RMSNorm or linear layer weights (e.g., <code>up_proj → down_proj</code> or <code>v_proj → o_proj</code>, though not across non-homogeneous activations like SiLU),
    adding <strong>zero extra floating-point runtime overhead</strong>.
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>From W4A16 to W8A8 &amp; W4A4: SmoothQuant and Hadamard rotations</h4>
  <p>
    AWQ leaves activations in fp16 (<strong>W4A16</strong>). When you also quantize activations to int8 for faster compute-bound prefill (<strong>W8A8</strong>), <span class="t" data-tterm="SmoothQuant" data-d="W8A8 quantization trick that divides activations and multiplies weights by a per-channel scale s_i, migrating activation outlier spikes onto smoother weights."><strong>SmoothQuant</strong></span> (Xiao et al., ICML 2023, arXiv:2211.10438) uses the exact same \(Y = (X S^{-1})(S W)\) identity to migrate outlier difficulty from activations onto smoother weights:
  </p>
  \[ s_i = \frac{\max(|X_{:,i}|)^{\alpha}}{\max(|W_{i,:}|)^{1-\alpha}} \qquad (\text{typically }\alpha = 0.5) \]
  <p>
    Plug Workbench C's outlier channel (\(x_1 = 100.0,\; w_1 = 1.24\)) into \(\alpha = 0.5\): \(s_1 = \sqrt{100.0 / 1.24} \approx 8.98\), bringing both operands onto the exact same balanced magnitude \(\sqrt{100.0 \times 1.24} \approx \mathbf{11.14}\) so neither side crushes its 8-bit grid.
  </p>
  <p>
    Pushing further to <strong>W4A4</strong> or 4-bit KV caches breaks pure diagonal scaling because extreme outlier channels still exist. Modern methods — <strong>QuIP#</strong>, <span class="t" data-tterm="QuaRot / SpinQuant" data-d="Rotation-based quantization methods that apply fast orthogonal Hadamard or learned rotations Q so XW = (XQ)(Q^T W), spreading outlier spikes evenly across channels for W4A4."><strong>QuaRot</strong></span> (NeurIPS 2024, arXiv:2404.00456), and <strong>SpinQuant</strong> (ICLR 2025, arXiv:2405.16406) — insert fast orthogonal <strong>Hadamard rotations</strong> \(Q\) (\(Q^{\top} Q = I\), running in \(O(d \log d)\) time) so \(X W = (X Q)(Q^{\top} W)\), smearing giant single-channel spikes evenly across all \(d\) channels before 4-bit rounding (skip rotation overhead whenever W4A16 or FP8 already fits).
  </p>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild: DeepSeek-R1 "1.58-bit" GGUF vs. native ternary BitNet b1.58 (2024–2025)</h4>
  <p>
    Not every layer in a giant model tolerates low precision equally — a lesson proven dramatically in early 2025 when engineers tried to fit the 671B-parameter <strong>DeepSeek-R1</strong> onto a single high-RAM workstation.
    Crushing every weight matrix uniformly down to 2 bits turned the 671B flagship into repetitive mush.
    <strong>Unsloth's dynamic GGUF quantization ("1.58-bit" average, shrinking its ~720 GB native FP8 checkpoint down to ~131–158 GB)</strong> cracked the problem with selective mixed-precision triage: keeping fragile attention projections, embeddings, MoE router gates, and always-on shared experts at 4–6+ bits while compressing routed MoE FFN matrices to 1.5–2 bits (using <code>llama.cpp</code>'s <strong>GGUF K-quants</strong> — 256-weight super-blocks — guided by an activation-weighted <strong><code>imatrix</code></strong> calibration file).
  </p>
  <p>
    Do not confuse that post-training mixed-bit average with native <span class="t" data-tterm="BitNet b1.58" data-d="Native ternary LLM architecture trained from scratch with weights constrained to {-1, 0, +1} (log2(3) ≈ 1.585 bits/weight), replacing matrix multiplies with additions."><strong>BitNet b1.58</strong></span> (Ma et al., 2024; Microsoft's native <strong>BitNet b1.58 2B4T</strong>, 2025, arXiv:2504.12285), which trains weights <em>from scratch</em> on the ternary set \(\{-1, 0, +1\}\) (\(\log_2 3 \approx 1.585\) bits/weight) so matrix multiplies collapse into additions on custom CPU/NPU kernels.
  </p>
</section>

<h4>7.1 Low-rank factorization: Compressing weight rank via truncated SVD</h4>
<p>
  Quantization shrinks <em>bits per weight</em>; pruning removes <em>individual weights</em>; <strong>low-rank factorization</strong> shrinks a weight matrix's <em>algebraic rank</em>.
  Using truncated Singular Value Decomposition (SVD), a dense matrix \(W \in \mathbb{R}^{m \times n}\) is approximated as the product of two skinny matrices:
</p>
\[ W \approx U_r \Sigma_r V_r^{\top} = B A, \qquad B \in \mathbb{R}^{m \times r},\; A \in \mathbb{R}^{r \times n} \]
<p>
  <strong>Parameter and FLOP break-even:</strong> storing \(B\) and \(A\) takes \(r(m + n)\) numbers instead of \(mn\), so factorization compresses storage and GEMM compute whenever
  \[ r \lt \frac{mn}{m + n} \]
  For a square \(4{,}096 \times 4{,}096\) projection, break-even sits at \(r = 2{,}048\); keeping rank \(r = 1{,}024\) cuts both weight bytes and matrix-multiply FLOPs in half on completely standard dense GPU kernels (no special sparse hardware needed).
</p>
<p>
  <strong>Why naive weight SVD still underperforms 4-bit PTQ on LLMs:</strong>
  plain SVD minimizes \(\|W - BA\|_F\) without looking at input activations, so it often drops small singular directions that get multiplied by giant outlier activation channels.
  Modern variants like <strong>ASVD</strong> and <strong>SVD-LLM</strong> weight the decomposition by calibration activation norms (the same insight behind Wanda and AWQ) before truncating — and notice how this differs from <strong>LoRA</strong> (Module 07): LoRA keeps the full pretrained matrix \(W\) frozen and factorizes only the tiny fine-tuning <em>update</em> \(\Delta W\), whereas low-rank compression factorizes \(W\) itself.
</p>

<h3>8. Model merging &amp; MoE upcycling: Treating weights as algebraic objects</h3>
<p class="bridge">
  Every technique so far removed something — weights, bits, or rank. Model merging flips the script: combining multiple fine-tuned checkpoints from the same base into one set of weights at zero extra inference cost.
  Three algebraic tools anchor this space: averaging runs into a <span class="t" data-tterm="model soup" data-d="Averaging the weights of multiple fine-tuned runs started from the same pretrained checkpoint to match single-model cost while approaching ensemble quality.">model soup</span>, adding or subtracting a <span class="t" data-tterm="task vector" data-d="Fine-tuned weights minus base pretrained weights (θ_t − θ_pre), pointing in weight space along the direction that improves a specific task.">task vector</span>, and cloning a dense FFN into sparse experts via <span class="t" data-tterm="upcycling" data-d="Initializing a Mixture-of-Experts model by cloning FFN weights from an already-trained dense checkpoint, salvaging sunk pretraining compute.">upcycling</span>.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Model soup</strong> averages the weights of multiple fine-tunes from the same base checkpoint, gaining ensemble-like robustness at 1× serving cost.</p>
  <p><strong>Task vector</strong> is the delta \(\tau_t = \theta_t - \theta_{\text{pre}}\) encoding a task skill as an algebraic direction in weight space.</p>
  <p><strong>Upcycling</strong> clones a pretrained dense FFN into \(E\) MoE experts and continues training to expand capacity cheaply.</p>
</section>

<p>
  In plain words, if two fine-tunes start from the exact same base checkpoint, they usually stay in the same smooth valley of the loss landscape — so you can literally add, subtract, and average their weights like vectors.
  For MoE architecture, routing, and expert parallelism themselves, see Module 12 (MoE); here we focus on weight-space merging and upcycling.
</p>

<h4>8.1 Weight averaging, "model soups," and SLERP</h4>
\[ \theta_{\text{soup}} = \frac{1}{K}\sum_{k=1}^{K}\theta_k \]
<p>
  One strict prerequisite: every \(\theta_k\) must start from the <strong>exact same pretrained checkpoint</strong>,
  fine-tuned with varying hyperparameters (learning rate, data shuffle, augmentations).
  Wortsman et al. (ICML 2022, arXiv:2203.05482) showed that averaging those checkpoints routinely beats the single best run from your hyperparameter sweep
  while costing only one model at inference time — hence calling it a model soup rather than an ensemble.
</p>
<p>
  Why doesn't averaging scramble the network? Because fine-tuned runs from a shared base tend to stay inside the same <strong>low-loss basin</strong>,
  where straight-line interpolations remain low-loss. When merging exactly two checkpoints whose weight vectors point at an angle to each other, plain linear averaging slightly shrinks vector magnitude; <span class="t" data-tterm="SLERP (Spherical Linear Interpolation)" data-d="Two-checkpoint model merging along the constant-norm great-circle arc between weight vectors rather than a straight chord, preserving layer norms."><strong>SLERP (Spherical Linear Interpolation)</strong></span> walks along the great-circle arc between them instead, preserving parameter norms cleanly layer by layer.
</p>

<h4>8.2 Task vectors and task arithmetic</h4>
\[ \tau_t = \theta_t - \theta_{\text{pre}}, \qquad \theta_{\text{multi}} = \theta_{\text{pre}} + \lambda \sum_t \tau_t \]
<p>
  Ilharco et al. (ICLR 2023, arXiv:2212.04089) formalized the task vector:
  a <em>direction</em> in weight space along which moving boosts performance on the corresponding task.
  Negate a task vector to unlearn an unwanted behavior (e.g., toxicity), add several together to build a multi-task model,
  or solve analogy equations ("A is to B as C is to D") directly via vector addition and subtraction.
</p>
<p>
  The scalar \(\lambda\) typically sits around 0.3–1.0. Push it too high and you overshoot right out of the low-loss basin —
  outputs turn incoherent rather than resembling any source model. In practice, \(\lambda\) is often <strong>the primary hyperparameter you sweep</strong> during model merging.
</p>

<h4>8.3 TIES and DARE: Clean up interference first, then merge</h4>
<p>
  <span class="t" data-tterm="TIES-Merging" data-d="Three-step model merging (Trim small deltas, Elect dominant sign per weight, Disjoint Merge agreeing models) that removes interference when combining task vectors."><strong>TIES-Merging</strong></span> (Yadav et al., NeurIPS 2023, arXiv:2306.01708) pinpoints two sources of destructive interference when adding task vectors naively:
  (a) <em>redundant tiny parameter drift</em> — millions of near-zero noise updates diluting real changes during averaging; and
  (b) <em>sign conflicts</em> — one model pushing a weight positive while another pulls that exact weight negative.
  TIES resolves this in three steps: Trim (zero out small-magnitude delta entries), Elect Sign (pick the dominant sign per parameter),
  and Disjoint Merge (average only the models agreeing with the winning sign).
</p>
<p>
  <span class="t" data-tterm="DARE" data-d="Drop And REscale: randomly drops 90%–99% of fine-tuning delta entries and rescales survivors by 1/(1-p) to slash cross-task interference before merging."><strong>DARE</strong></span> (Yu et al., ICML 2024, arXiv:2311.03099) takes an even bolder swing: randomly drop fraction \(p\) of delta parameters to zero,
  and rescale the survivors by \(1/(1-p)\) just like inverted dropout (where each coin-flip mask \(m_i\) is \(1\) with probability \(1-p\) and \(0\) with probability \(p\)):
</p>
\[ \hat{\delta}_i = \frac{m_i}{1-p}\,\delta_i, \qquad m_i \sim \mathrm{Bernoulli}(1-p) \]
<p>
  That estimator is <strong>unbiased</strong> (\(\mathbb{E}[\hat{\delta}_i] = \delta_i\)) at the cost of higher variance.
  Remarkably, because SFT weight deltas are tiny (usually within ±0.002) and wildly redundant,
  you can randomly drop 90% or even 99% of delta entries without hurting task scores — and plugging DARE sparsification ahead of merging
  slashes cross-task interference so effectively that merged large models occasionally beat every individual specialist source model.
</p>

<h4>8.4 Why merges sometimes shine and sometimes explode on contact</h4>
<p><strong>When merging works reliably</strong> — safest when all three hold together:</p>
<p><strong>① Homologous lineage.</strong> Exact same base checkpoint, exact same tokenizer, compatible training setup.</p>
<p><strong>② Small, roughly orthogonal deltas.</strong> LoRA adapters and light SFT runs fit right in here; updates point along nearly independent subspaces, stacking cleanly inside one shared weight matrix.</p>
<p><strong>③ Sufficient model scale.</strong> DARE explicitly notes that interference drops sharply as parameter count grows.</p>
<p><strong>When merging blows up immediately</strong> — any single item below is fatal on its own:</p>
<p>
  <strong>① Mismatched base checkpoint or tokenizer.</strong> Every row of the embedding and LM head corresponds to a specific token ID.
  If two vocabularies differ even slightly, row 1000 represents two totally unrelated subwords; averaging them overlays two incompatible coordinate systems into pure static.
  This is the #1 mistake newcomers make.
</p>
<p>
  <strong>② Architectural mismatch.</strong> Different layer counts, RoPE base frequencies, GQA KV-head counts, or MLA projections
  misalign either tensor shapes or internal feature semantics even when layer names happen to match.
</p>
<p>
  <strong>③ Heavy sign conflicts without sign election.</strong> Positive and negative deltas cancel toward zero, wiping out both skills at once.
</p>
<p>
  <strong>④ Wildly mismatched delta norms.</strong> Merging a 200-step light LoRA with a 3-epoch full-parameter SFT checkpoint
  pairs deltas whose L2 norms differ by 10×–100×; naive addition drowns the gentle model completely.
</p>
<p>
  <strong>⑤ Contradictory behavioral goals.</strong> Merging a strict safety-aligned model with an uncensored fine-tune
  isn't a numerical glitch — weight averaging has zero mechanism to arbitrate opposing objectives cleanly.
</p>
<p>
  <strong>Practical checklist</strong>: verify identical tokenizer &amp; config JSONs first, print per-layer delta L2 norms to check scale parity second,
  and touch \(\lambda\) and \(p\) last. Sweeping merge weights before checking the first two is just hyperparameter-tuning a structural mismatch.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild: the 2024 Hugging Face Open LLM Leaderboard "Frankenmerge" wave</h4>
  <p>
    In early 2024, community builders using <code>mergekit</code> (SLERP, TIES, DARE, and layer-stacking "frankenmerges") flooded the top of the <strong>Hugging Face Open LLM Leaderboard</strong>.
    Whenever two fine-tunes shared an exact base lineage — such as Mistral-7B or Llama-2 derivatives with identical vocabularies — zero-training weight merges routinely climbed above heavily funded single runs.
    Just as often, the wave delivered hilarious public cautionary tales: whenever builders accidentally merged checkpoints whose special-token IDs had been reassigned inside padded or reserved vocabulary slots or whose chat templates clashed (for example, ChatML vs. Alpaca/Llama tags), the resulting weights loaded without a single PyTorch error — and then immediately collapsed into endless stop-token loops, garbled Unicode, or split-personality formatting.
    It was a live, community-wide proof that homologous lineage and tokenizer identity are non-negotiable.
  </p>
</section>

<div class="acc" data-t="Deep dive: Why does a merged model sometimes beat every individual source model?" data-badge="Optional">
  <div class="acc-body">
    <p>
      First separate "merging" cleanly from "ensembling." Ensembling keeps all \(K\) checkpoints alive and averages their output logits,
      multiplying serving cost by \(K\). Merging averages parameters once offline so serving cost stays <strong>unchanged</strong> at 1×.
      Think of model merging as "stealing ensemble gains via weight-space arithmetic" — the real question is when that heist succeeds.
    </p>
    <p>
      Write each fine-tuned checkpoint as \(\theta_k = \theta_{\text{pre}} + \delta_k\).
      Whenever each \(\delta_k\) stays small relative to the width of the local low-loss basin, a first-order Taylor expansion around the base model gives:
    </p>
    \[ L(\theta_{\text{pre}} + \bar{\delta}) \approx L(\theta_{\text{pre}}) + \nabla L^{\top}\bar{\delta} \]
    <p>
      And around each fine-tuned minimum where \(\theta_k\) converged, \(\nabla L(\theta_k) \approx 0\) with locally convex curvature,
      keeping interpolated loss low across the <strong>convex hull</strong> (any weighted average of the checkpoints whose nonnegative weights sum to 1).
      <em>That basin geometry is when "weight averaging ≈ logit ensembling" holds</em>,
      governed jointly by loss-surface flatness and prediction confidence (Wortsman et al., ICML 2022).
    </p>
    <p><strong>Where does "beating every single source model" come from?</strong> Three effects stack together:</p>
    <p>
      <strong>① Averaging acts as implicit regularization.</strong> Each individual run overfits slightly to <em>its own</em> data shuffle or hyperparameter quirks;
      averaging cancels out uncorrelated run-specific noise while reinforcing shared task signal.
    </p>
    <p>
      <strong>② TIES / DARE perform implicit feature denoising.</strong>
      Stripping tiny drift and resolving sign clashes (via trimming, sign election, or random drop-and-rescale)
      keeps directions agreed upon across runs — treating cross-run consensus as a confidence filter.
    </p>
    <p>
      <strong>③ Task deltas in high dimensions are nearly orthogonal.</strong>
      Stacking nearly orthogonal subspaces packs distinct skills into one shared matrix with minimal cross-talk —
      explaining why merging gets noticeably cleaner on <em>larger</em> foundation models where dimensionality is huge.
    </p>
    <p>
      <strong>Conversely, break even one prerequisite</strong> (different base model, mismatched tokenizer,
      unhandled sign clashes, or 10× mismatched delta norms) and the local basin approximation shatters on the spot,
      sending loss vertical. <strong>That is why model merging feels binary — either surprisingly great or instant gibberish, with almost no middle ground.</strong>
    </p>
    <p>
      <strong>Engineering rule</strong>: treat every merge as an empirical experiment, never a blind formula.
      Print per-layer delta norm distributions beforehand, run full multi-task evals afterward,
      and always benchmark against each unmerged specialist on its home task.
      If two delta norms differ by an order of magnitude, normalize scales or inspect training steps before touching \(\lambda\).
    </p>
  </div>
</div>

<h4>8.5 MoE upcycling: Upgrading a dense checkpoint into sparse experts</h4>
<p>
  Our final route flips compression on its head: <em>don't shrink — expand capacity while holding per-token compute roughly flat.</em>
  Suppose you already spent real money pretraining a strong dense checkpoint. Instead of training an MoE from random initialization,
  <strong>clone the dense FFN into \(E\) identical expert copies</strong>, attach a fresh router, and continue pretraining.
  This recipe is called sparse upcycling.
</p>
<p>
  Komatsuzaki et al. (ICLR 2023, arXiv:2212.05055) demonstrated on T5 Base/Large/XL and ViT Base/Large that
  sparse upcycling spends only <strong>~50% additional compute relative to the sunk dense pretraining budget</strong>
  to beat continued dense training on SuperGLUE and ImageNet —
  and also beats sparse MoEs trained <strong>from scratch</strong> with 100% of the dense pretraining budget.
</p>
<p>Two engineering details you have to nail:</p>
<p>
  <strong>① Symmetry breaking.</strong> If all \(E\) cloned experts stay bit-for-bit identical and deterministic,
  every expert returns the exact same vector, leaving the router with zero signal to specialize.
  Randomly initialized router weights (plus optional expert noise/dropout or top-k routing) break symmetry so experts diverge into specialists.
</p>
<p>
  <strong>② Router warmup and load-balancing loss.</strong> Without an auxiliary balance penalty early on, expert collapse kicks in fast —
  the router funnels 95% of tokens into two favorite experts while the remaining copies sit frozen and wasted.
</p>
<p>
  Tie this back to Module 04 (and Module 12 for MoE routing): <strong>upcycling buys parameter capacity and pays for it in VRAM</strong>.
  Every expert still has to reside in memory simultaneously, and at batch=1 local serving you stream more expert weights per token than a single dense FFN.
  Treat upcycling as a large-scale training &amp; high-throughput cluster tool, never a single-GPU memory saver.
</p>



<h3>9. Three ledgers: Calculating the exact same 7B model three ways (fp16 / int8 / int4)</h3>
<p class="bridge">
  Now let's put the whole chapter on one balance sheet: take a single 7.2B model and compute its exact weight footprint, KV cache size, and decode speed across fp16, int8, and int4.
</p>
<p>
  Section 5 tallied only the FFN block. Now let's take a complete 7B-class Transformer and calculate its <strong>weight ledger, KV ledger, and latency ledger</strong> end to end,
  showing every intermediate product so you can verify them yourself. Dimensions are rounded cleanly for arithmetic clarity, <em>not copied verbatim from any single vendor release</em>:
</p>
<table class="tbl small">
  <thead><tr><th>Symbol</th><th>Value</th><th>Where it enters the math</th></tr></thead>
  <tbody>
    <tr><td>Layers \(L\)</td><td>32</td><td>Multiplies both weight count and KV cache</td></tr>
    <tr><td>Hidden size \(d\)</td><td>4096</td><td>Primary scale factor for parameters</td></tr>
    <tr><td>FFN intermediate size \(d_{ff}\)</td><td>14336</td><td>Three matrices inside SwiGLU</td></tr>
    <tr><td>Query heads \(h\) / head dim \(d_h\)</td><td>32 / 128</td><td>\(h\,d_h = d\)</td></tr>
    <tr><td>KV heads \(h_{kv}\)</td><td>8</td><td>GQA with \(h/h_{kv} = 4\)</td></tr>
    <tr><td>Vocabulary \(V\)</td><td>32000</td><td>Input embedding + output LM head</td></tr>
  </tbody>
</table>

<h4>9.1 Ledger 1: Weight footprint</h4>
<p>Sum parameters across four blocks (attention projections, SwiGLU FFN, input embeddings, output head):</p>
\[ N_{\text{attn}} = L\,(d^2 + 2\,d\,h_{kv}d_h + d^2) = 32 \times 41{,}943{,}040 \approx 1.342\times10^{9} \]
\[ N_{\text{ffn}} = L \cdot 3\,d\,d_{ff} = 32 \times 176{,}160{,}768 \approx 5.637\times10^{9} \]
\[ N_{\text{emb}} = 2\,V\,d = 2 \times 32000 \times 4096 \approx 0.262\times10^{9} \]
\[ N = N_{\text{attn}} + N_{\text{ffn}} + N_{\text{emb}} \approx 7.24\times10^{9} \]
<p>
  Roughly <strong>7.2B</strong> parameters total. Next comes a single multiplication: \(B_w = N \times b_w\),
  where \(b_w\) is effective bytes per weight. Don't forget group metadata on the 4-bit row:
  <em>every group of 128 weights shares one fp16 scale (2 B) plus one fp16 zero-point (2 B)</em>,
  adding \(4/128 = 0.03125\) bytes per weight.
</p>
<table class="tbl small">
  <thead><tr><th>Format</th><th>B / weight</th><th>Weight size</th><th>Ratio</th><th>Notes</th></tr></thead>
  <tbody>
    <tr><td>fp16 / bf16</td><td>2.000</td><td>14.5 GB</td><td>1.00×</td><td>Default training &amp; serving checkpoint size on disk</td></tr>
    <tr><td>int8 / fp8 (E4M3)</td><td>1.000</td><td>7.24 GB</td><td>2.00×</td><td>E4M3 (max 448) for inference/forward; E5M2 (max 57,344) for gradients</td></tr>
    <tr><td>int4 (group=128, fp16 s+z)</td><td>0.531</td><td>3.85 GB</td><td>3.76×</td><td><strong>Standard W4A16</strong>; 6.25% larger than naive 3.62 GB figure</td></tr>
    <tr><td><span class="t" data-tterm="NVFP4 / MXFP4" data-d="Hardware-native 4-bit microscaled floating-point formats: OCP MXFP4 uses 32-element blocks with E8M0 scales; NVIDIA NVFP4 uses 16-element blocks with E4M3 scales on Blackwell.">MXFP4 / NVFP4</span></td><td>0.531 / 0.563</td><td>3.85 / 4.07 GB</td><td>3.76× / 3.56×</td><td>OCP MXFP4 (32-elem, E8M0) vs. Blackwell NVFP4 (16-elem, E4M3 + FP32)</td></tr>
    <tr><td>NF4 (group=64 + double quant)</td><td>~0.516</td><td>~3.74 GB</td><td>3.88×</td><td>Quantile grid + fp8 1st-level &amp; fp32 2nd-level scales (\(0.5 + \frac{1}{64} + \frac{4}{16{,}384}\))</td></tr>
    <tr><td>GGUF <code>Q4_K_M</code> (+ <code>imatrix</code>)</td><td>~0.610</td><td>~4.42 GB</td><td>~3.28×</td><td>Mixed 4–6 bit 256-weight super-blocks for local CPU / Metal runs</td></tr>
    <tr><td>int4 (ignoring metadata)</td><td>0.500</td><td>3.62 GB</td><td>4.00×</td><td>Slideware number — no real grouped format hits 0.500 B/w</td></tr>
  </tbody>
</table>
<p>
  <strong>Three takeaways from this table</strong>: ① 2 B → 1 B → ~0.53 B is the whole story — quantization shrinks <em>bit-width per stored weight</em>;
  ② real 4-bit lands around 3.56×–3.88× rather than 4.0× because block scales take space (and leaving the 0.262B embeddings and LM head in fp16 adds ~0.38 GB, bringing a real 4-bit checkpoint near ~4.23 GB; note also that decimal GB, \(10^9\) B, are ~7.4% larger numerically than binary GiB, \(2^{30}\) B, used in the KV ledger below);
  ③ you pay the weight ledger <strong>exactly once</strong> regardless of context length — in sharp contrast to the KV ledger right below.
</p>

<h4>9.2 Ledger 2: KV cache</h4>
<p>Per-token KV bytes depend strictly on model architecture, independent of how long the sequence already is:</p>
\[ M_{\text{kv}} = 2 \cdot L \cdot h_{kv} \cdot d_h \cdot b = 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072 \ \text{B} = 128 \ \text{KiB} \]
<p>
  The leading 2 counts K plus V, and \(b = 2\) is fp16 byte width.
  Burn this contrast in: <strong>weights are paid once globally; KV is paid per token AND multiplied by every concurrent sequence</strong>.
  Multiply 128 KiB/token across context lengths to see when KV overtakes weights:
</p>
<table class="tbl small">
  <thead><tr><th>Context / concurrency</th><th>fp16 KV (128 KiB/tok)</th><th>int8 KV (64 KiB/tok)</th><th>Scale comparison</th></tr></thead>
  <tbody>
    <tr><td>8,192 (8K)</td><td>1.0 GiB</td><td>0.5 GiB</td><td>Still small next to fp16 weights (14.5 GB)</td></tr>
    <tr><td>32,768 (32K)</td><td>4.0 GiB</td><td>2.0 GiB</td><td>Already matches int4 weight size</td></tr>
    <tr><td>131,072 (128K)</td><td>16.0 GiB</td><td>8.0 GiB</td><td><strong>One single sequence (~17.2 GB) is ~4.5× larger than int4 weights</strong></td></tr>
    <tr><td>16 concurrent × 8K</td><td>16.0 GiB</td><td>8.0 GiB</td><td>Max batch size is divided out of remaining KV budget, never guessed</td></tr>
  </tbody>
</table>
<p>
  Look at that bottom row: <em>concurrency ceilings are set by KV cache, not weights</em>. Shrinking weights from 14.5 GB to 3.85 GB frees 10.65 GB (~9.9 GiB) of VRAM —
  enough room for nearly ten 8K fp16 sequences; quantizing KV to int8/fp8 doubles that concurrency again inside the exact same GPU.
  Pushing KV further to 2–4 bits requires respecting a sharp Key/Value asymmetry uncovered by <span class="t" data-tterm="KIVI" data-d="Tuning-free 2-bit KV-cache quantization scheme that quantizes Keys per-channel (handling persistent channel outliers) and Values per-token."><strong>KIVI</strong></span> (Liu et al., ICML 2024, arXiv:2402.02750): cached <strong>Keys</strong> carry persistent channel-wise outlier magnitudes and must be quantized <em>per-channel</em>, whereas <strong>Values</strong> lack those fixed spikes and quantize cleanly <em>per-token</em> (systems like <strong>GEAR</strong> layer a sparse outlier buffer plus low-rank residual on top for ultra-low-bit fidelity).
</p>

<h4>9.3 Ledger 3: Decode latency &amp; throughput</h4>
<p>
  Each batch=1 decode step streams all weights once (Module 08), so ideal step latency is simply "weight bytes ÷ memory bandwidth."
  Plug in 1.0 TB/s nominal bandwidth (a high-end 24 GB consumer GPU; data-center H100s run 2–3× higher):
</p>
\[ t_{\text{step}} \approx \frac{B_w}{BW} \]
<table class="tbl small">
  <thead><tr><th>Weight format</th><th>Bytes read / step</th><th>Step time (ideal)</th><th>Batch=1 tok/s (ideal)</th><th>At 70% sustained BW efficiency</th></tr></thead>
  <tbody>
    <tr><td>fp16</td><td>14.5 GB</td><td>14.5 ms</td><td>69 tok/s</td><td>~48 tok/s</td></tr>
    <tr><td>int8</td><td>7.24 GB</td><td>7.2 ms</td><td>138 tok/s</td><td>~97 tok/s</td></tr>
    <tr><td>int4</td><td>3.85 GB</td><td>3.85 ms</td><td>260 tok/s</td><td>~180 tok/s</td></tr>
  </tbody>
</table>
<p>Three caveats must accompany this table or you will misread production numbers:</p>
<p>
  <strong>① These are roofline ceilings, not SLA guarantees.</strong> Sustaining 60%–80% of peak memory bandwidth in real kernels is already solid, which is why column five is shown.
  The <em>relative scaling</em> holds up reliably (weight quantization speeds up batch=1 decode roughly 2–3.5×), even when raw numbers vary by card.
</p>
<p>
  <strong>② The speedup comes from saved memory traffic, not faster math units.</strong> Most 4-bit LLM serving kernels (W4A16)
  load 4-bit weights into registers/SRAM, dequantize on the fly to fp16, and execute standard fp16 Tensor Core instructions. Peak FLOP/s <em>didn't rise at all</em> —
  you just hauled 3.85 GB across the bus instead of 14.5 GB. Unlocking faster Tensor Core math requires W8A8/W4A4 integer/FP8 kernels,
  which mainly help during <strong>compute-bound</strong> prefill or huge batches.
</p>
<p>
  <strong>③ At large batch × long context, KV traffic dwarfs weight traffic.</strong> With batch size \(B\) and context length \(T\),
  each decode step streams \(B_w + B \cdot T \cdot M_{\text{kv}}\) bytes. Plug in \(B = 4\), \(T = 131{,}072\), and fp16 KV:
</p>
\[ B \cdot T \cdot M_{\text{kv}} = 4 \times 131{,}072 \times 131{,}072 \approx 6.87\times10^{10} \ \text{B} \]
<p>
  That is <strong>~69 GB (64 GiB)</strong> of KV reads per step (requiring an 80 GB+ server GPU) against just 3.85 GB of int4 weights — <em>KV traffic is 18× heavier than the weights</em>.
  The conclusion writes itself: <strong>in long-context serving, quantizing weights alone barely dents latency; you must compress or sparsify KV too.</strong>
  Quantizing KV down to int4 (~34 KiB/token = 32 KiB payload + 2 KiB group scales) drops KV traffic to ~\(1.8\times10^{10}\) B,
  cutting ideal 1.0 TB/s roofline step time from ~73 ms down to ~22 ms (~180 ideal aggregate tok/s across the 4 streams).
  Module 21 Section 10 reuses this exact equation to compare attention architectures.
</p>
<h3>10. Should you compress at all? Diagnose your bottleneck first, then pick your lever</h3>
<p class="bridge">
  With all three serving ledgers worked out, the final step is matching your observed production symptom to the right lever — and recognizing when skipping compression altogether is the smartest move.
</p>
<p>
  The real bar for compression is never "can I run this script?" — it is "did compressing fix my actual production bottleneck?"
  The table below is indexed by <strong>symptom</strong>: find what you are observing on the left, then read right. Keep it open as a lookup sheet.
</p>
<table class="tbl small">
  <thead><tr><th>Observed symptom</th><th>First move</th><th>Expected scale</th><th>Main trade-off</th><th>One-line verification</th></tr></thead>
  <tbody>
    <tr>
      <td>OOM while loading checkpoint; weights fill VRAM</td>
      <td>4-bit PTQ (GPTQ / AWQ / NF4)</td>
      <td>Weights ÷ 3.8</td>
      <td>Tail capability dips; sensitive to calibration set</td>
      <td>Run identical eval perplexity before &amp; after (see Section 11)</td>
    </tr>
    <tr>
      <td>Weights fit fine, but 4 concurrent long prompts OOM</td>
      <td>KV quantization + sliding window / GQA</td>
      <td>KV ÷ 2 to ÷ 10</td>
      <td>Slight attention recall dip on needle tasks</td>
      <td>Check max concurrent streams at fixed VRAM (not just PPL)</td>
    </tr>
    <tr>
      <td>Batch=1 decode crawls at 20 tok/s; users bounce</td>
      <td>Low-bit weight quantization + speculative decoding</td>
      <td>Latency scales with weight bytes</td>
      <td>Requires backend kernels supporting that low-bit layout</td>
      <td>Measure real wall-clock tok/s, never theoretical FLOPs</td>
    </tr>
    <tr>
      <td>First token takes several seconds (slow prefill)</td>
      <td>W4A16 helps little; inspect FlashAttention &amp; chunking/FP8</td>
      <td>W4A16 stays near ~1×</td>
      <td>Easy to burn days quantizing weights with zero TTFT win</td>
      <td>Profile TTFT and SM compute utilization before acting</td>
    </tr>
    <tr>
      <td>90% pruned weights, yet latency didn't budge</td>
      <td>Structural mismatch: switch to 2:4 or dense channel pruning</td>
      <td>Dense kernels stay ~1×</td>
      <td>Sunk pruning effort wasted on dense formats</td>
      <td>Log nonzero fraction alongside wall-clock ms</td>
    </tr>
    <tr>
      <td>6 homologous LoRA adapters needing 6 separate deployments</td>
      <td>TIES / DARE merge (or multi-LoRA serving)</td>
      <td>6 checkpoints → 1</td>
      <td>Strict same-base &amp; same-tokenizer requirement</td>
      <td>Evaluate merged checkpoint separately on all 6 tasks</td>
    </tr>
    <tr>
      <td>Compute-bound per token while plenty of VRAM sits free</td>
      <td>MoE upcycling (or swap to an existing MoE model)</td>
      <td>Higher capacity at flat active FLOPs/tok</td>
      <td>Higher total VRAM + substantial continued training</td>
      <td>Report total parameters and active parameters side by side</td>
    </tr>
  </tbody>
</table>
<p><strong>Just as important is "when you should NOT compress" — advanced chapters love pretending every shiny tool is mandatory, when often doing nothing wins:</strong></p>
<table class="tbl small">
  <thead><tr><th>Your situation</th><th>Verdict</th><th>Why</th><th>One-line sanity check</th></tr></thead>
  <tbody>
    <tr><td>Model under 1B running alongside your app on modern hardware</td><td>Skip quantization</td><td>Saves under 1 GB while injecting bounded rounding noise</td><td>Compute \(N \times 2\) GB and check its % of free VRAM</td></tr>
    <tr><td>Goal is higher accuracy while VRAM and latency already pass</td><td>Skip compression</td><td>Compression trades quality for resources — never boosts quality</td><td>Check scaling laws (Module 05 / 11) and error analysis (Module 09) first</td></tr>
    <tr><td>Model predicts fine-grained continuous regression scalars</td><td>Never quantize the regression head</td><td>Downstream tests compare small decimal gaps that grid noise can flip</td><td>Compare metric confidence intervals pre- vs. post-quant</td></tr>
    <tr><td>Zero retraining budget and no 2:4 sparse hardware</td><td>Skip pruning, sparsity &amp; distillation</td><td>Either needs training compute or gives 1.0× speed on standard kernels</td><td>Check GPU arch &amp; kernel support for 2:4 first (Section 3.1)</td></tr>
    <tr><td>Fine-tunes came from different base models</td><td>Nothing valid to merge</td><td>Averaging incompatible coordinate spaces produces pure noise</td><td>Diff tokenizer vocab hashes and config layer shapes</td></tr>
  </tbody>
</table>

<h4>10.1 Failure-mode playbook: Symptom → Cause → One-line check → Fix</h4>
<table class="tbl small">
  <thead><tr><th>Symptom</th><th>Root cause</th><th>One-line check</th><th>Fix</th></tr></thead>
  <tbody>
    <tr>
      <td>Quantized model loops, repeats phrases, or spits occasional garbled tokens</td>
      <td>Outlier activation channels blow up activation scales (W8A8) or amplify weight rounding errors 100× (W4A16)</td>
      <td>Print per-layer max(|X|) / median(|X|) ratios</td>
      <td>Use SmoothQuant / LLM.int8 for W8A8, or AWQ protective channel scaling for W4A16</td>
    </tr>
    <tr>
      <td>Headline benchmark looks fine, yet long context / math / non-English collapses</td>
      <td>Rounding damage concentrated in rare tokens &amp; sensitive layers missed by broad averages</td>
      <td>Re-run perplexity on a targeted tail-domain slice</td>
      <td>Keep sensitive layers (first/last, attention) at 8-bit, or shrink group size to 64/32</td>
    </tr>
    <tr>
      <td>Peak VRAM barely dropped after weight quantization</td>
      <td>You quantized weights while long-context KV cache still grows in fp16</td>
      <td>Print weight memory vs. KV/activation memory separately</td>
      <td>Enable int8/fp8 KV cache, lower max batch, or use sliding-window attention</td>
    </tr>
    <tr>
      <td>Accuracy held up, yet tok/s didn't speed up at all</td>
      <td>Fell back to slow dequantize + fp16 GEMM instead of fused low-bit kernels</td>
      <td>Check actual executed CUDA kernel names in profiler</td>
      <td>Export to a format with fast fused kernels (Marlin / AWQ / llama.cpp), or accept memory-only savings</td>
    </tr>
    <tr>
      <td>Your perplexity numbers look way off from published tables</td>
      <td>Different calibration text, group size, or context-striding eval protocol</td>
      <td>Align all three settings and re-run</td>
      <td>Compare strictly against your own matched-protocol fp16 baseline</td>
    </tr>
  </tbody>
</table>

<h3>11. Measuring "how much quality dropped" in twenty minutes</h3>
<p>
  Evaluation is the step teams cut corners on most: eyeballing five hand-typed prompts, nodding "still coherent," and shipping to production.
  Instead, run a locked three-step audit before and after every compression pass:
</p>
<ol>
  <li><strong>Log actual serialized bytes and peak VRAM:</strong> record the real checkpoint size on disk and live GPU VRAM under your serving engine (rather than trusting slideware 4.0× claims, since group scales and unquantized embedding/LM-head layers always add overhead).</li>
  <li><strong>Measure perplexity shift \(\Delta\mathrm{PPL}\) on two slices:</strong> evaluate token-level perplexity,
    \[ \mathrm{PPL} = \exp\!\left(-\frac{1}{N}\sum_{t=1}^{N} \ln p(x_t \mid x_{\lt t})\right) \]
    on both a locked general held-out file and a targeted <strong>tail-case slice</strong> (long context, multi-step math, strict JSON formatting, or rare domain terms), recording \(\Delta\mathrm{PPL} = \mathrm{PPL}_{\text{compressed}} - \mathrm{PPL}_{\text{fp16}}\).</li>
  <li><strong>Check downstream task metrics and real latency:</strong> run your Module 09 task suite alongside live TTFT and decode tok/s — broad perplexity averages often look calm even when structured formatting or long-range reasoning has quietly broken.</li>
</ol>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Case study: hybrid systems with a small continuous regressor plus a 7B LLM sidecar</h4>
  <p>
    <strong>Real-world ML systems rarely consist of one monolithic model.</strong> Suppose you are running a hybrid production service with two models side by side:
    Model 1 is a <em>domain tabular/signal predictor</em> (10M–100M parameters, outputting continuous risk scores, calibrated probabilities, or pricing targets);
    Model 2 is a sidecar <em>7B LLM assistant</em> (explaining predictions, drafting audit summaries, parsing incident logs, and running batch critiques).
    The compression verdict on these two models is <strong>polar opposite</strong> — lump them together and you are guaranteed to make the wrong call.
  </p>
  <p>
    <strong>On the 10M–100M continuous regressor itself: skip compression.</strong> Do the two-second math: 100M parameters in fp16 occupy just
    \(100\times10^{6} \times 2\ \text{B} = 0.2\ \text{GB}\), so 4-bit quantization saves ~0.15 GB —
    rounding dust on a 16 GB or 24 GB GPU. Meanwhile, its outputs are continuous physical or financial scalars evaluated under tight calibration tolerances,
    where extra rounding noise can easily swamp small real gains or flip A/B verdicts.
    <em>Same goes for pruning: without 2:4 sparse kernels tuned for tiny shapes, halving weights neither speeds it up nor saves meaningful memory, while forcing a retrain.</em>
  </p>
  <p>
    <strong>Adapter merging, by contrast, can genuinely earn its keep here.</strong> If you fine-tuned separate LoRA specialists across regions, product tiers, or customer segments,
    blending them via TIES or DARE into one unified adapter eliminates adapter-swapping plumbing —
    provided all adapters share the exact same base checkpoint and you verify delta norm parity first (Section 8.4).
  </p>
  <p>
    <strong>On the sidecar 7B LLM assistant: quantize right away — it is often the difference between running locally and not running at all.</strong>
    Shrinking 7.2B from 14.5 GB (fp16) down to 3.85 GB (4-bit) frees 10.65 GB (~9.9 GiB) of VRAM.
    By Section 9.2's KV ledger, that freed memory buys nearly ten concurrent 8K fp16 context windows —
    turning an either/or squeeze into running your regressor and parallel LLM log analyses side by side.
    That win is <strong>capacity-enabling</strong>: single-answer quality dips a hair while system throughput transforms completely.
  </p>
  <p>
    <strong>One-sentence verdict</strong>: on any hybrid domain-modeling system,
    <em>quantize the sidecar LLM, leave the small continuous-output model in fp16/fp32,
    merge homologous LoRAs when convenient, and skip unstructured pruning unless you control both retraining and sparse kernels.</em>
  </p>
  <p>
    <strong>Practical checklist</strong>: ① log clean baselines first (assistant PPL + regressor cross-validation RMSE);
    ② apply 4-bit PTQ strictly to the sidecar LLM; ③ run Section 11's 20-minute \(\Delta\mathrm{PPL}\) audit (broad + tail slice);
    ④ if tail drift crosses your tolerance bar, step back to int8 or mixed precision;
    ⑤ keep the continuous regressor in fp16/fp32 and spend the freed VRAM on batch concurrency and context length.
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Common pitfalls</h4>
  <p>
    <strong>① Assuming "sparse automatically means fast."</strong> Writing zeros into a dense tensor changes neither byte size nor cuBLAS memory reads —
    standard dense instructions never skip zeros. Either target hardware-supported 2:4 structured sparsity (or whole-channel removal),
    or expect a flat \(1.0\times\) wall-clock speedup. Parameter count and wall-clock latency live in two separate ledgers.
  </p>
  <p>
    <strong>② Confusing distillation with quantization.</strong> Distillation changes "how many models exist and how big they are" —
    the student is a <strong>brand-new smaller model</strong> requiring training data, GPU hours, and fresh evaluation across tail skills;
    quantization changes "how many bits store each number," keeping in principle the <em>exact same weights and exact same behavior</em>
    plus a touch of bounded numerical error. Distillation hires a junior apprentice; quantization prints the manual in smaller font.
  </p>
  <p>
    <strong>③ Merging checkpoints with mismatched bases or tokenizers.</strong>
    When two tokenizers map IDs differently, each row of the embedding table means two unrelated words;
    averaging them scrambles both coordinate systems into fluent-sounding nonsense without throwing a single shape error.
    Always verify base lineage and vocab hashes before touching merge scripts.
  </p>
  <p>
    <strong>④ Estimating sparse VRAM from nonzero parameter count.</strong>
    Fewer nonzeros ≠ smaller footprint. Storing a 50%-sparse fp16 matrix in 32-bit CSR <em>expands</em> memory
    (11.3 GB → 16.9 GB in Section 5). Always calculate from the <strong>actual storage layout</strong>, never raw sparsity %.
  </p>
  <p>
    <strong>⑤ Jumping straight to QAT the instant naive PTQ drops a point.</strong>
    Try strong PTQ (AWQ / GPTQ / NF4) and smaller group sizes first; even full QAT typically claws back ~34%–45% of the int4 gap (Section 6's torchao benchmarks: 34% on WikiText, 45% on BBH)
    at full fine-tuning cost — valuable when needed, never a free magic wand.
  </p>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◆</span>Putting this to work in real projects</h4>
  <p>
    <strong>ROI-ordered compression ladder</strong>: PTQ quantization → model merging (with homologous fine-tunes) → distillation (for tight edge budgets or ultrahigh QPS) → pruning / training-time sparsity (only when you own the training loop and target hardware).
  </p>
  <p>
    <strong>A battle-tested combo</strong>: take one base checkpoint → train lightweight task LoRAs via QLoRA → merge with DARE + TIES into one multi-task adapter → serve over a 4-bit quantized base.
  </p>
  <p>
    <strong>Three mandatory disclosures when reporting compression numbers</strong>: exact sparsity/bit pattern (unstructured vs. 2:4 vs. group size), exact in-memory format (zero-masked dense vs. CSR vs. packed int4/2:4), and paper FLOPs vs. wall-clock latency.
  </p>
  <p>
    <strong>Evaluation discipline</strong>: run the exact same Module 09 harness before and after compression, plus tail probes (long context, math, strict formatting) where damage hits first.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">You magnitude-prune 90% of a 7B model's FFN weights to zero (keeping standard dense fp16 tensors) and run inference via standard cuBLAS on an A100. What happens to wall-clock speed?</p>
  <ul class="opts">
    <li>Speeds up roughly 10× because 90% of multiplies become zero</li>
    <li>Speeds up roughly 2× via automatic Ampere Tensor Core skipping</li>
    <li>Slows down roughly 10× due to dense floating-point underflow</li>
    <li data-ok>Stays almost flat because dense kernels never skip zero weights</li>
  </ul>
  <p class="why">
    Standard dense Tensor Core kernels fetch and multiply fixed dense tiles regardless of whether entries equal 0.0, and tensor byte size did not shrink.
    Skipping zeros on Ampere+ hardware requires 2:4 structured sparsity through Sparse Tensor Cores (cuSPARSELt), which measures ~1.3×–1.6× at the kernel level.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">You have two SFT checkpoints and want to merge their skills into one model. Which scenario is guaranteed to <strong>fail or collapse outright</strong>?</p>
  <ul class="opts">
    <li data-ok>Same base family, but one model remapped or expanded its tokenizer vocabulary</li>
    <li>Same exact base checkpoint, trained on different domain datasets with identical settings</li>
    <li>Two rank-16 LoRA adapters trained separately off the exact same base checkpoint</li>
    <li>Two full-parameter fine-tunes from one base whose weight deltas have similar small norms</li>
  </ul>
  <p class="why">
    Expanding vocabulary changes tensor shapes (throwing a shape mismatch error), while remapping token IDs inside padded or reserved slots loads silently and overlays incompatible row semantics into pure noise.
    Rule #1 of model merging is <strong>homologous lineage</strong>: identical base checkpoint, identical tokenizer, and identical architecture config.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Which statement about Quantization-Aware Training (QAT) vs. Post-Training Quantization (PTQ) is accurate?</p>
  <ul class="opts">
    <li>QAT needs zero training data and finishes on a single GPU in a few minutes</li>
    <li>QAT is mathematically guaranteed to recover 100% of any PTQ perplexity drop</li>
    <li data-ok>PTQ covers most 4-bit serving; QAT targets sub-4-bit or tight error caps</li>
    <li>QLoRA is another name for QAT because both adapt base weights to rounding</li>
  </ul>
  <p class="why">
    PTQ calibrates scales cheaply on a small batch; QAT inserts fake-quant ops forward and STE gradients backward across a training loop,
    recovering a substantial fraction of the drop rather than 100% (e.g., ~34% on WikiText and ~45% on BBH in torchao's gemma3-12b-it benchmarks).
    QLoRA freezes the 4-bit base and trains floating-point adapters atop it, which is distinct from QAT.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">A 10.0B-parameter model stores weights in 4-bit with group size 64, keeping one fp16 scale (2 B) and one fp16 zero-point (2 B) per group. Its total weight size is closest to:</p>
  <ul class="opts">
    <li>5.00 GB</li>
    <li data-ok>5.63 GB</li>
    <li>6.25 GB</li>
    <li>10.0 GB</li>
  </ul>
  <p class="why">
    Each 4-bit weight takes 0.5 B plus \(4/64 = 0.0625\) B of group scale and zero-point metadata, totaling \(0.5625\) B/weight.
    Multiplying by \(10.0 \times 10^{9}\) gives \(5.625\text{ GB} \approx 5.63\text{ GB}\) — 12.5% above the naive 5.00 GB slideware figure.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">A model has \(L = 40\) layers, \(h_{kv} = 4\) KV heads, and \(d_h = 128\) with fp16 (2 B) KV cache. How much VRAM does a <strong>single</strong> 65,536-token (64K) sequence require?</p>
  <ul class="opts">
    <li>1.25 GiB</li>
    <li>2.5 GiB</li>
    <li data-ok>5.0 GiB</li>
    <li>10.0 GiB</li>
  </ul>
  <p class="why">
    Per-token KV size is \(2 \times 40 \times 4 \times 128 \times 2 = 81{,}920\text{ B} = 80\text{ KiB/token}\).
    Across \(65{,}536 = 64 \times 1{,}024\) tokens, that equals \(80 \times 64\text{ MiB} = 5{,}120\text{ MiB} = 5.0\text{ GiB}\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">Your batch=1 interactive chat service decodes far too slowly per token and VRAM is nearly full. Following Section 10's symptom table, what is the highest-ROI first move?</p>
  <ul class="opts">
    <li>Unstructured-prune 50% of FFN weights in dense fp16 to cut decode math</li>
    <li data-ok>Apply 4-bit weight quantization to shrink HBM reads and free VRAM</li>
    <li>Enable FlashAttention to cut quadratic prefill compute during decoding</li>
    <li>Offload the KV cache over PCIe into system RAM to free GPU memory</li>
  </ul>
  <p class="why">
    Batch=1 decode latency is roughly "weight bytes read ÷ VRAM bandwidth." Zeroing weights inside dense tensors leaves byte traffic untouched,
    whereas 4-bit weight quantization cuts weight reads ~3.7× while freeing ~73% of weight VRAM (over 10 GB on a 7B model). Offloading KV over PCIe stalls every decode step.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">After quantizing a model, you check perplexity on one small general validation file and see only a +0.2 delta. What crucial step is still missing?</p>
  <ul class="opts">
    <li data-ok>Probe tail slices (long context, math, JSON) and downstream task evals</li>
    <li>Nothing — a +0.2 general PPL delta confirms low loss across all tasks</li>
    <li>Push weights straight down to 2-bit until general perplexity visibly jumps</li>
    <li>Swap calibration corpora repeatedly until validation PPL delta hits 0.00</li>
  </ul>
  <p class="why">
    Quantization damage clusters in rare features, long-range reasoning, and strict formatting — blind spots in broad general PPL averages.
    Running Module 09's downstream task suite plus targeted tail probes catches silent regressions before production.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 8</div>
  <p class="q">An 8.0B-parameter fp16 FFN block (16.0 GB dense) is pruned to 50% unstructured sparsity (4.0B nonzeros) and saved in 32-bit CSR format (2 B value + 4 B column index per nonzero). Its approximate footprint is:</p>
  <ul class="opts">
    <li>8.0 GB</li>
    <li>9.0 GB</li>
    <li>16.0 GB</li>
    <li data-ok>24.0 GB</li>
  </ul>
  <p class="why">
    Every surviving 2-byte fp16 weight carries a 4-byte column index, so \(4.0 \times 10^{9} \times 6\text{ B} = 24.0\text{ GB}\) (plus row pointers) — 50% larger than the original 16.0 GB dense tensor.
    (9.0 GB corresponds to hardware-packed 2:4 structured sparsity at \(1.125\text{ B/orig weight}\).)
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 9</div>
  <p class="q">Why does SmoothQuant (W8A8) divide activations by per-channel scales \(s_i\) while multiplying weights by \(s_i\) before quantizing both to 8-bit?</p>
  <ul class="opts">
    <li>It forces all weight matrices into 2:4 sparse blocks for Sparse Tensor Cores</li>
    <li>It zeros out small fine-tuning deltas so multiple LoRA adapters merge cleanly</li>
    <li data-ok>It migrates outlier difficulty from activations onto smoother weights for W8A8</li>
    <li>It replaces uniform integer grids with 1.58-bit ternary values during pretraining</li>
  </ul>
  <p class="why">
    Using the exact identity \(X W = (X S^{-1})(S W)\) with \(s_i = \max(|X_{:,i}|)^{\alpha} / \max(|W_{i,:}|)^{1-\alpha}\), SmoothQuant shrinks extreme activation outlier channels while mildly scaling the corresponding weight rows so both operands fit cleanly onto 8-bit integer grids.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 10</div>
  <p class="q">Why does KIVI quantize cached Keys per-channel while quantizing cached Values per-token in 2–4 bit KV-cache compression?</p>
  <ul class="opts">
    <li>Keys stay constant across layers, whereas Values change on every attention head</li>
    <li data-ok>Keys carry persistent channel outliers, while Values quantize cleanly per token</li>
    <li>Keys pass through softmax directly, whereas Values remain strictly in FP32 RAM</li>
    <li>Keys are quantized before RoPE rotation, whereas Values are pruned with Wanda</li>
  </ul>
  <p class="why">
    Cached Keys exhibit persistent outlier magnitudes along fixed feature channels across tokens, so per-channel quantization prevents one spike from blowing up every channel's scale; Values lack that fixed channel-spike pattern and quantize accurately per token.
  </p>
</div>
`

});
