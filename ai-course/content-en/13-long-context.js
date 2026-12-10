/* content-en/13-long-context.js — Module 13: Long context and length extrapolation */

COURSE.registerEn({

  id: "m13-long-context",

  title: "Long Context",

  tags: ["Context", "RoPE", "Extrapolation", "Advanced"],

  body: String.raw`
<p class="lead">
  Suppose a language model was pretrained with a 4,096-token window, and you now hand it a 32,768-token paper — 8× longer than anything it saw during training.
  Under Rotary Position Embedding (RoPE), each pair of dimensions rotates like a clock hand at its own speed: the fastest hand completes a full circle every <strong>6.28 tokens</strong>, while the slowest hand has barely turned <strong>31.3°</strong> by token 4,096 — and swings into an unseen <strong>250.4°</strong> at token 32,768.
  This chapter explains why naive extrapolation breaks, why linear scaling blurs nearby words, how NTK base scaling and YaRN extend context cleanly, and why real long-context serving still hits memory and retrieval walls.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Core mechanism: multi-frequency rotary clocks in RoPE</h4>
  <p>
    <strong>How RoPE encodes position</strong>: RoPE pairs attention-head dimensions into 2D planes and rotates each pair by angle \(m\theta_i\), where angular frequencies decay geometrically as \(\theta_i = b^{-2i/d_h}\).
    Fast (high-frequency) planes spin quickly to separate adjacent words; slow (low-frequency) planes turn gradually across tens of thousands of tokens to track document-level order.<br />
    <strong>Why direct extrapolation fails</strong>: stretching context 8× pushes the slow planes into out-of-distribution phase angles the learned attention weights never trained on.<br />
    <strong>Why naive linear interpolation hurts local grammar</strong>: dividing every position by 8 pulls slow planes back into range, yet also squashes the phase gap between adjacent tokens by 8× (from \(57.3^\circ\) down to \(7.16^\circ\)), blurring local word order.<br />
    <strong>What YaRN fixes</strong>: leave fast local planes untouched, interpolate slow global planes, blend the middle smoothly, and sharpen attention logits so softmax stays focused across longer prompts.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core question</h4>
  <p>
    Push a 4,096-token model even modestly past its training window and perplexity can jump from the teens into the thousands.
    Which frequency bands break first, why does scaling \(q\) and \(k\) by \(\sqrt{1/t} = 0.1 \ln(s) + 1\) (for extension factor \(s\)) keep long-context attention sharp, and why can a model score 100% on "Needle in a Haystack" while still failing real multi-hop reading?
  </p>
</section>

<h3>1. How RoPE turns absolute position into relative angle</h3>
<p class="bridge">
  Before diagnosing why long contexts fail, look at the geometric trick behind modern positional encoding: <span class="t" data-tterm="Rotary Position Embedding (RoPE)" data-d="A positional encoding that pairs query and key dimensions into 2D planes and rotates each pair by angle m·θ_i so dot products depend only on relative distance n − m.">Rotary Position Embedding (RoPE)</span> turns every pair of head dimensions into a spinning clock hand whose <span class="t" data-tterm="rotary wavelength" data-d="The number of token steps λ_i = 2π / θ_i required for RoPE's i-th 2D plane to complete one full 360-degree turn.">rotary wavelength</span> sets the distance scale it tracks.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Rotary Position Embedding (RoPE)</strong> rotates each 2D pair of query and key dimensions by position-proportional angles \(m\theta_i\), making attention dot products depend solely on relative offset \(n - m\).</p>
  <p><strong>Rotary wavelength</strong> is the period \(\lambda_i = 2\pi / \theta_i\) (in tokens) required for one 2D plane to complete a full \(360^\circ\) rotation.</p>
</section>

<p>
  Instead of stamping an absolute page number onto every token, RoPE equips each token with a rack of spinning dials — some ticking every few words, others crawling across tens of thousands. In each 2D subspace \(i\), position \(m\) applies the standard 2D rotation matrix:
</p>
\[ R_m^{(i)} = \begin{bmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{bmatrix} \]
<p>
  Transposing a rotation matrix reverses its angle (\((R_m^{(i)})^T = R_{-m}^{(i)}\)), and rotating first by \(-m\theta_i\) then by \(+n\theta_i\) equals a single rotation by \((n - m)\theta_i\). Therefore, the dot product between a rotated query \(q\) at position \(m\) and a rotated key \(k\) at position \(n\) collapses cleanly to:
</p>
\[ \langle R_m^{(i)} q, R_n^{(i)} k \rangle = q^T \left( R_m^{(i)} \right)^T R_n^{(i)} k = q^T R_{n-m}^{(i)} k \]
<p>
  The absolute coordinates \(m\) and \(n\) vanish completely; only the relative displacement \(\Delta = n - m\) survives.
</p>

<h3>2. Worked example: RoPE frequencies and wavelengths across the spectrum</h3>
<p class="bridge">
  Now plug real numbers (\(d_h = 64\), \(b = 10{,}000\)) into RoPE to compute the exact rotation speed and wavelength of every 2D plane — from the fastest local clock hand to the slowest document-scale hand.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Worked example 1: computing RoPE wavelengths for \(b = 10{,}000,\; d_h = 64\)</h4>
  <p>
    A single attention head of width \(d_h\) splits into \(d_h / 2\) independent 2D planes indexed \(i \in \{0, 1, \dots, d_h/2 - 1\}\). With frequency base \(b\) (classic Llama 1/2 uses \(b = 10{,}000\)), plane \(i\) has angular frequency and wavelength:
  </p>
  \[ \theta_i = b^{-2i/d_h}, \qquad \lambda_i = \frac{2\pi}{\theta_i} = 2\pi \cdot b^{2i/d_h} \]
  <p>
    For \(d_h = 64\) (\(32\) planes, \(i = 0 \dots 31\)), \(b = 10{,}000 = 10^4\), and \(2\pi \approx 6.283185\):
  </p>
  <ul>
    <li><strong>Fastest plane (\(i = 0\)):</strong> \(\theta_0 = 10{,}000^0 = 1.0\text{ rad/token} \implies \lambda_0 = 2\pi / 1.0 \approx \mathbf{6.28\text{ tokens}}\). Completes a full circle roughly every 6 tokens — a crisp local grid for adjacent grammar and word order.</li>
    <li><strong>Second-fastest plane (\(i = 1\)):</strong> \(\theta_1 = 10{,}000^{-2/64} = 10^{-0.125} \approx 0.7499\text{ rad/token} \implies \lambda_1 \approx \mathbf{8.38\text{ tokens}}\). Still tightly local.</li>
    <li><strong>Mid-spectrum plane (\(i = 16\)):</strong> \(\theta_{16} = 10{,}000^{-32/64} = 10{,}000^{-0.5} = 0.01\text{ rad/token} \implies \lambda_{16} = 200\pi \approx \mathbf{628.32\text{ tokens}}\). Tracks paragraph-scale offsets.</li>
    <li><strong>Slowest plane (\(i = 31\)):</strong> \(\theta_{31} = 10{,}000^{-62/64} = 10^{-3.875} \approx 0.00013335\text{ rad/token} \implies \lambda_{31} \approx \mathbf{47{,}117.2\text{ tokens}}\). Spans tens of thousands of tokens — nearly four orders of magnitude slower than plane 0.</li>
  </ul>
</section>

<h3>3. Why extrapolation fails — and how PI, NTK/ABF, and YaRN fix it</h3>
<p class="bridge">
  With those wavelengths in hand (6.28 tokens vs. 47,117 tokens), the context-extension dilemma snaps into focus.
  Suppose you stretch a \(T_{\text{train}} = 4{,}096\)-token model \(s = 8\times\) to \(T_{\text{target}} = 32{,}768\) tokens.
  Naive <span class="t" data-tterm="position interpolation (PI)" data-d="A context-extension method that divides every RoPE position index by scale factor s, keeping slow angles in range while squashing local high-frequency resolution.">position interpolation (PI)</span> slows every dial uniformly — saving the slow hands while blurring nearby words.
  <span class="t" data-tterm="YaRN (Yet another RoPE extensioN)" data-d="A frequency-aware RoPE extension that leaves high-frequency bands untouched, interpolates low-frequency bands, blends the middle smoothly, and sharpens attention temperature.">YaRN (Yet another RoPE extensioN)</span> solves both by treating fast and slow bands separately and compensating attention temperature.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Position interpolation (PI)</strong> divides all position indices by \(s\) to pull long sequences back into the trained angle range, at the cost of squashing adjacent-token phase gaps by \(s\times\).</p>
  <p><strong>NTK-aware scaling / ABF</strong> raises the RoPE base \(b\) so slow frequencies stretch while the fastest frequency (\(\theta_0 = 1\)) stays untouched.</p>
  <p><strong>YaRN</strong> splits RoPE into three bands by rotation count \(r_i = T_{\text{train}} / \lambda_i\) — preserving fast local planes, interpolating slow planes, blending the middle, and sharpening attention logits by \(1/t\).</p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Worked example 2: extrapolation failure vs. PI vs. NTK vs. YaRN (\(T_{\text{train}} = 4{,}096,\; s = 8\))</h4>

  <p><strong>1. Why direct extrapolation breaks (out-of-distribution phase alignment):</strong></p>
  <p>
    Look at the slowest plane \(i = 31\) (\(\theta_{31} \approx 0.00013335\text{ rad/token}\)) across relative offset \(|\Delta| = |n - m|\) in \(R_{n-m}^{(31)}\):
  </p>
  <ul>
    <li>During training (\(|\Delta| \le 4{,}096\)): max phase angle is \(4{,}096 \times \theta_{31} \approx 0.546\text{ rad} \approx \mathbf{31.3^\circ}\).</li>
    <li>At test length (\(|\Delta| = 32{,}768\)): phase angle grows to \(32{,}768 \times \theta_{31} \approx 4.370\text{ rad} \approx \mathbf{250.4^\circ}\).</li>
  </ul>
  <p>
    Because every 2D rotation matrix is orthogonal (\(\|R_m q\| = \|q\|\)), dot products never become mathematically unbounded. Instead, what breaks is <strong>out-of-distribution phase alignment</strong>: the learned \(W_Q, W_K\) projections only ever trained on slow relative angles inside \([0^\circ, 31.3^\circ]\). Unseen angles like \(250.4^\circ\) flip cosine and sine signs, creating spurious high dot products with irrelevant tokens and derailing softmax.
  </p>

  <p><strong>2. Why naive Position Interpolation (PI) blurs local grammar:</strong></p>
  <p>
    PI divides every position by \(s = 8\) (equivalently, \(\theta_i' = \theta_i / 8\)). That pulls plane 31 safely back to \(31.3^\circ\), but it also shrinks plane 0's adjacent-token angle from \(1.0\text{ rad} \approx \mathbf{57.3^\circ}\) down to \(0.125\text{ rad} \approx \mathbf{7.16^\circ}\) — squashing local word-order resolution \(8\times\) and hurting short-text quality.
  </p>

  <p><strong>3. The stepping stone — NTK-aware scaling and Adjusted Base Frequency (ABF):</strong></p>
  <p>
    Think of a clock: to fit an 8× longer timeline, slow down the hour hand without slowing the second hand. NTK-aware RoPE does this in one line by scaling the <strong>base \(b\)</strong> rather than the positions:
  </p>
  \[ b' = b \cdot s^{\frac{d_h}{d_h - 2}} \]
  <p>
    Check the endpoints: at \(i = 0\), \(\theta_0' = (b')^0 = 1.0\) (zero local blur); at the slowest plane \(i = d_h/2 - 1\), \(\theta_{31}' = (b')^{-(d_h-2)/d_h} = \theta_{31} / s\) (full \(8\times\) stretch). At inference time, <strong>Dynamic NTK</strong> recomputes \(s = \max(1, T/T_{\text{train}})\) per sequence to avoid short-prompt degradation, while raising the RoPE base directly during training (<strong>ABF</strong>, Adjusted Base Frequency) is a cornerstone of modern long-context pretraining.
  </p>

  <p><strong>4. YaRN's exact three-band frequency ramp (Peng et al., ICLR 2024):</strong></p>
  <p>
    YaRN sharpens this idea by counting how many <strong>full \(360^\circ\) rotations</strong> plane \(i\) completed during pretraining:
  </p>
  \[ r_i = \frac{T_{\text{train}}}{\lambda_i} = \frac{T_{\text{train}}\,\theta_i}{2\pi} \]
  <p>
    Using two intuitive rotation thresholds — \(\alpha = 1\) full turn (slow threshold) and \(\beta = 32\) full turns (fast threshold) — define the ramp \(\gamma(r_i) \in [0, 1]\) representing the weight kept on the <em>unmodified</em> frequency:
  </p>
  \[ \gamma(r_i) = \begin{cases} 0, & r_i \lt \alpha \quad (\text{slow: full } 1/s \text{ interpolation}) \\ 1, & r_i \gt \beta \quad (\text{fast: untouched}) \\ \dfrac{r_i - \alpha}{\beta - \alpha}, & \alpha \le r_i \le \beta \quad (\text{middle: linear blend in } r_i) \end{cases} \]
  \[ \theta_i^{\text{YaRN}} = \big(1 - \gamma(r_i)\big)\,\frac{\theta_i}{s} + \gamma(r_i)\,\theta_i \]
  <p>
    <strong>Check all three bands at \(T_{\text{train}} = 4{,}096,\; s = 8\):</strong>
  </p>
  <ul>
    <li><strong>Fast (\(i = 0,\; \lambda_0 = 6.28\)):</strong> \(r_0 = 4{,}096 / 6.28 \approx 652 \gt 32 \implies \gamma = 1 \implies \theta_0^{\text{YaRN}} = 1.0\) (100% untouched).</li>
    <li><strong>Middle (\(i = 16,\; \lambda_{16} = 628.32\)):</strong> \(r_{16} = 4{,}096 / 628.32 \approx 6.52 \implies \gamma = \frac{6.52 - 1}{32 - 1} \approx 0.178\) (82.2% interpolated, 17.8% original \(\implies \theta_{16}^{\text{YaRN}} \approx 0.00281\text{ rad/token}\)).</li>
    <li><strong>Slow (\(i = 31,\; \lambda_{31} = 47{,}117\)):</strong> \(r_{31} = 4{,}096 / 47{,}117 \approx 0.087 \lt 1 \implies \gamma = 0 \implies \theta_{31}^{\text{YaRN}} = \theta_{31} / 8\) (100% interpolated, returning 32K's max angle to \(31.3^\circ\)).</li>
  </ul>

  <p><strong>5. Attention temperature scaling (stopping softmax from flattening):</strong></p>
  <p>
    When a prompt grows \(s\times\) longer, the softmax denominator sums over \(s\times\) more keys, spreading attention mass thinner (raising attention entropy) unless dot-product logits are sharpened.
    YaRN uses the empirical scaling fit \(\sqrt{1/t} = 0.1 \ln(s) + 1\) (Peng et al., ICLR 2024) on <strong>both</strong> \(q\) and \(k\) vectors (simply by scaling the RoPE cosine/sine table). Inside the dot product, the factor squares:
  </p>
  \[ \frac{(\sqrt{1/t}\,q)^T (\sqrt{1/t}\,k)}{\sqrt{d_h}} = \frac{1/t}{\sqrt{d_h}}\, q^T k, \qquad \frac{1}{t} = \big(0.1 \ln(s) + 1\big)^2 \]
  <p>
    At \(s = 8\): \(\sqrt{1/t} = 0.1 \ln(8) + 1 \approx 1.2079\) per vector, so attention logits sharpen by \(1/t \approx 1.2079^2 \approx \mathbf{1.459\times}\). Skipping this step leaves long-context generation unfocused and repetitive even when frequencies are fixed.
  </p>
</section>

<p>
  <em>Beyond RoPE:</em> two notable alternatives avoid rotary extrapolation altogether. <strong>ALiBi</strong> (Attention with Linear Biases) drops positional vectors and subtracts a fixed linear penalty \(-m_h |n - m|\) directly from attention logits, allowing clean zero-shot extrapolation. Meanwhile, <strong>NoPE / iRoPE</strong> (used in Llama 4 Scout's 10M-token design) interleaves 3 chunked local RoPE layers with 1 global <em>No-Position-Embedding</em> layer plus inference-time attention temperature scaling, letting causal masking carry global order without rotary phase limits.
</p>

<h3>4. The three systems bills of long context</h3>
<p class="bridge">
  Stretching positional angles from 4K to 128K is only half the engineering battle — you immediately pay three separate hardware and accuracy bills, led by quadratic prefill compute, linear <span class="t" data-tterm="KV cache" data-d="Per-layer GPU memory storing past keys and values for every token in a sequence so autoregressive decoding avoids recomputing earlier projections.">KV cache</span> growth, and the <span class="t" data-tterm="Lost in the Middle" data-d="An empirical failure mode where LLMs retrieve facts accurately near the start or end of a long context but miss relevant information buried in the middle.">Lost in the Middle</span> retrieval sag.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>KV cache</strong> stores every layer's past key and value tensors in GPU VRAM, scaling linearly with sequence length \(T\) and capping concurrent users.</p>
  <p><strong>Lost in the Middle</strong> is the tendency of long-context models to recall facts at the start or end of a prompt while missing details buried in the center.</p>
</section>

<table class="tbl">
  <thead><tr><th>Long-context cost</th><th>How it scales with \(T\)</th><th>Production bottleneck</th></tr></thead>
  <tbody>
    <tr><td><strong>Prefill attention compute</strong></td><td>Quadratic, \(O(T^2)\)</td><td>Time-to-first-token (TTFT) spikes on uncached long prompts</td></tr>
    <tr><td><strong>KV-cache VRAM</strong></td><td>Linear, \(O(T)\)</td><td>Caps batch size / concurrency per GPU</td></tr>
    <tr><td><strong>Positional &amp; attention drift</strong></td><td>No extra FLOPs, distribution shifts</td><td>Out-of-range phases and attention dilution hurt accuracy</td></tr>
  </tbody>
</table>

<h4>KV-cache arithmetic: MHA vs. GQA vs. MLA</h4>
<p>
  Across all \(N_L\) layers of a Transformer, storing keys and values (factor of \(2\)) for a single sequence of length \(T\) with \(n_{\text{kv}}\) key-value heads of width \(d_h\) at \(B_{\text{elem}}\) bytes per element takes:
</p>
\[ \text{KV VRAM} = 2 \times N_L \times (n_{\text{kv}} \, d_h) \times T \times B_{\text{elem}} \]
<ul>
  <li><strong>Classic MHA</strong> (\(N_L = 32,\; n_{\text{kv}} d_h = d_{\text{model}} = 4{,}096,\; T = 32{,}768,\; B_{\text{elem}} = 2\text{ B}\) in BF16): \(2 \times 32 \times 4{,}096 \times 32{,}768 \times 2 = 2^{34}\text{ bytes} = \mathbf{16\text{ GiB}}\) (\(\approx 17.2\text{ GB}\) decimal) for <em>one</em> 32K request across all 32 layers (512 MiB per layer) — 16 concurrent users would need 256 GiB of KV memory alone.</li>
  <li><strong>Grouped-Query Attention (GQA)</strong> (e.g., Llama 3 8B with \(n_q = 32,\; n_{\text{kv}} = 8,\; d_h = 128 \implies n_{\text{kv}} d_h = 1{,}024\)): shrinks the exact same 32K request \(4\times\) down to <strong>4 GiB (~4.3 GB)</strong>.</li>
  <li><strong>Multi-Head Latent Attention (MLA, DeepSeek-V2/V3)</strong>: compresses keys and values jointly into one low-rank latent vector plus a small decoupled RoPE key (\(d_c + d_R \ll 2 n_q d_h\)), absorbing up-projections into \(W^Q\) and \(W^O\) during decode to cut KV cache by over 90% vs. MHA (Chapter 21).</li>
</ul>

<p>
  Three systems techniques pair with GQA/MLA to make 100K–1M windows practical in production: <strong>Sliding-Window Attention (SWA)</strong> restricts local layers to a fixed trailing window \(W\) so KV cache stays \(O(W)\) — typically pinning a few initial <strong>attention sink</strong> tokens (StreamingLLM) or learned sink scalars (Chapter 03) so softmax never collapses when early tokens leave the window; <strong>Ring Attention</strong> and <strong>DeepSpeed-Ulysses (USP)</strong> shard ultra-long sequences across multiple GPUs (Chapter 06); and <strong>Prefix / Prompt Caching</strong> hashes shared system prompts and uploaded documents into reusable KV blocks so repeated queries skip \(O(T^2)\) prefill altogether.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild: the FP8 KV-cache long-context cliff</h4>
  <p>
    Serving engines routinely enable <strong>FP8 KV-cache quantization</strong> to halve KV memory — yet early rollouts hit a sharp long-context cliff. Short prompts looked healthy while 128K retrieval collapsed, driven by uncalibrated outlier channels and low-precision FP8 Tensor Core matmul accumulation in \(\operatorname{softmax}(QK^T)V\) compounding across tens of thousands of keys. Adding per-head calibration scales and two-level FP32 matmul accumulation restored fidelity — always benchmark long-range retrieval, not just short-prompt perplexity, when compressing KV memory.
  </p>
</section>

<h3>5. Real-world reality checks: from Llama 3.1 to RULER and NoLiMa</h3>
<p class="bridge">
  A model can advertise a million-token window and still miss the single critical clause sitting on page 47 of a 100-page contract.
  Real long-context engineering separates <em>context capacity</em> from <em>effective reasoning</em>.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>How frontier labs actually scale context (2024–2026)</h4>
  <ul>
    <li><strong>ABF + YaRN:</strong> Llama 3 raised RoPE base \(b\) from \(10{,}000\) to \(500{,}000\) (ABF), Llama 3.1 (128K) layered smooth YaRN-style scaling, and Qwen3-Coder scales 256K native windows to 1M via YaRN.</li>
    <li><strong>Hybrid &amp; sparse attention:</strong> Gemma 3 pairs 5:1 local 1,024-token SWA with global layers; Qwen3.5 mixes 3:1 Gated DeltaNet with full attention (Chapter 21); DeepSeek NSA/DSA and Moonshot MoBA add trainable hardware-aligned sparse attention.</li>
    <li><strong>Extreme native windows:</strong> Gemini 1.5–3 (1M–2M) and Llama 4 Scout (10M iRoPE) fit whole codebases or video, making prefix caching mandatory while cross-document synthesis still fights attention dilution.</li>
  </ul>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Common misjudgment: the "Needle in a Haystack" illusion vs. RULER &amp; NoLiMa</h4>
  <p>
    Passing a single-fact <strong>Needle-in-a-Haystack (NIAH)</strong> test is necessary, not sufficient.
    Throughout 2024, nearly every frontier launch showcased solid-green 100% NIAH heatmaps at 128K–1M tokens — until tougher benchmarks exposed what literal keyword retrieval hides:
  </p>
  <ul>
    <li><strong>Lost in the Middle:</strong> place the exact same key fact at the start, middle, and end of a long document; models consistently score highest at the boundaries and sag in the middle.</li>
    <li><strong>RULER (NVIDIA, 2024):</strong> adding multi-needle aggregation and variable tracking cut most models' <em>effective</em> context length to half (or less) of their advertised window.</li>
    <li><strong>NoLiMa (Adobe Research &amp; LMU, ICML 2025):</strong> removing literal keyword overlap between question and needle forced one-hop associative reasoning instead of string matching — and <strong>11 of 13 tested long-context models fell below 50% of their short-context baseline</strong> by 32K tokens.</li>
  </ul>
  <p>
    Real acceptance demands long-document QA, cross-paragraph citation, and multi-hop reasoning without keyword crutches — never a green NIAH chart alone. Use native long context when tasks require cross-document synthesis over a bounded corpus; pair with RAG (Chapter 18) when corpora outgrow the window or per-query prefill budgets.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Under RoPE with base \(b = 10{,}000\) and head dimension \(d_h = 64\), what is the rotary wavelength \(\lambda_8\) of subspace \(i = 8\)?</p>
  <ul class="opts">
    <li>6.28 tokens</li>
    <li data-ok>62.8 tokens</li>
    <li>628 tokens</li>
    <li>6,283 tokens</li>
  </ul>
  <p class="why">
    Compute \(\theta_8 = 10{,}000^{-2(8)/64} = (10^4)^{-1/4} = 10^{-1} = 0.1\text{ rad/token}\). Therefore \(\lambda_8 = 2\pi / 0.1 = 20\pi \approx 62.8\text{ tokens}\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Why does naive linear position interpolation (PI, dividing all frequencies by \(s\)) degrade short-range grammar comprehension?</p>
  <ul class="opts">
    <li>It drives slow low-frequency wavelengths to zero, erasing document-level order</li>
    <li>It breaks the causal lower-triangular mask so tokens attend to future positions</li>
    <li>It amplifies dot-product norms in BF16, causing softmax denominators to overflow</li>
    <li data-ok>It divides high-frequency bands by \(s\), shrinking adjacent phase gaps \(s\times\)</li>
  </ul>
  <p class="why">
    Fast planes distinguish adjacent words using a wide \(57.3^\circ\) step per token. Dividing every frequency by \(s = 8\) shrinks that local gap to \(7.16^\circ\), making neighboring positions harder to separate.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">In YaRN (\(T_{\text{train}} = 4{,}096,\; \alpha = 1,\; \beta = 32\)), a plane has wavelength \(\lambda_i = 20{,}000\) tokens (\(r_i \approx 0.20\)). How does YaRN scale this plane, and how does scaling \(q\) and \(k\) by \(\sqrt{1/t}\) change dot-product logits?</p>
  <ul class="opts">
    <li data-ok>Full \(1/s\) interpolation (\(\gamma = 0\)), multiplying dot-product logits by \(1/t\)</li>
    <li>Untouched frequency (\(\gamma = 1\)), multiplying dot-product logits by \(1/t\)</li>
    <li>Untouched frequency (\(\gamma = 1\)), multiplying dot-product logits by \(\sqrt{1/t}\)</li>
    <li>Full \(1/s\) interpolation (\(\gamma = 0\)), multiplying dot-product logits by \(\sqrt{1/t}\)</li>
  </ul>
  <p class="why">
    Because \(r_i = T_{\text{train}} / \lambda_i \approx 0.20 \lt \alpha = 1\), the plane completed less than one full rotation in training, so YaRN sets \(\gamma = 0\) (full \(1/s\) interpolation). Because both \(q\) and \(k\) are scaled by \(\sqrt{1/t}\), their dot product \(q^T k\) scales by \((\sqrt{1/t})^2 = 1/t = (0.1\ln s + 1)^2\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">A 32-layer GQA model needs 4.0 GiB of BF16 KV cache for 1 sequence at 32K tokens. If you extend context 4× to 128K, quantize the KV cache to FP8 (1 byte/element), and serve 4 concurrent requests, total KV-cache memory becomes:</p>
  <ul class="opts">
    <li>8.0 GiB</li>
    <li>16.0 GiB</li>
    <li data-ok>32.0 GiB</li>
    <li>64.0 GiB</li>
  </ul>
  <p class="why">
    KV memory scales linearly with context \(T\), precision bytes \(B_{\text{elem}}\), and concurrency \(B\): \(4.0\text{ GiB} \times 4\text{ (context)} \times \tfrac{1}{2}\text{ (BF16 to FP8)} \times 4\text{ (requests)} = \mathbf{32.0\text{ GiB}}\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Why did benchmarks like RULER and NoLiMa reveal steep capability drops on models that already scored 100% on standard Needle-in-a-Haystack (NIAH)?</p>
  <ul class="opts">
    <li>RULER and NoLiMa push prompts past 1M tokens where RoPE angles wrap around twice</li>
    <li data-ok>NIAH allows surface keyword matching, while multi-hop synthesis exposes dilution</li>
    <li>RULER and NoLiMa disable prefix caching so KV blocks recompute on every new turn</li>
    <li>RULER and NoLiMa test unaligned base checkpoints rather than instruction-tuned LLMs</li>
  </ul>
  <p class="why">
    Standard NIAH inserts a verbatim phrase sharing keywords with the prompt. Removing literal keyword crutches (NoLiMa) or requiring multi-fact tracking (RULER) tests whether the model genuinely reasons across long contexts rather than matching surface strings.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">How does Multi-Head Latent Attention (MLA) cut decode-time KV-cache memory by over 90% compared with standard MHA while remaining compatible with RoPE?</p>
  <ul class="opts">
    <li data-ok>It caches a low-rank latent plus a small decoupled RoPE key and absorbs projections</li>
    <li>It drops all positional encodings from every layer and relies strictly on causal masks</li>
    <li>It keeps only a fixed trailing window of keys and discards all earlier prompt tokens</li>
    <li>It quantizes full MHA keys and values to 1-bit signs without changing head dimension</li>
  </ul>
  <p class="why">
    MLA compresses keys and values jointly into a single low-rank latent vector alongside a tiny decoupled RoPE key (\(d_c + d_R \ll 2 n_q d_h\)), then absorbs the up-projection matrices into \(W^Q\) and \(W^O\) during decode so full MHA heads never need to be cached or materialized.
  </p>
</div>
`

});
