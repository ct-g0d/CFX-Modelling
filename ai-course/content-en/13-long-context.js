/* content-en/13-long-context.js — Module 13: Long context and length extrapolation */

COURSE.registerEn({

  id: "m13-long-context",

  title: "Long Context",

  tags: ["Context", "RoPE", "Extrapolation", "Advanced"],

  body: String.raw`
<p class="lead">
  When a large language model is pretrained, the text window has a fixed length (say 4096 or 8192 tokens).
  But when you want to read a long paper, parse an entire code repository, or model a very long audio time series, you want the model to swallow 32k, 128k, or even a million tokens at once.
  Why can't you just take a trained model and run inference on sequences longer than it was trained for?
  When RoPE extrapolates to long sequences, why does it hit high-frequency oscillation and attention entropy collapse?
  From linear position interpolation (PI) and NTK-Aware to today's YaRN, how do these methods make long-context extrapolation lossless through per-frequency compensation and variance conservation?
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Beginner entry point and the many-geared clock intuition</h4>
  <p>
    <strong>One-sentence analogy</strong>: RoPE is like a mechanical clock with 32 hands on many gears.
    The high-frequency dimensions are the "second hand" — it races around, completing a circle in a few steps, and exists to distinguish the tight ordering of neighboring words;
    the low-frequency dimensions are the "century gear" — it crawls, needing tens of thousands of tokens for one full turn, marking global position over very long distances.<br />
    <strong>Why direct extrapolation fails</strong>: stretch the test sequence 8× and the low-frequency century gear is pushed into angle ranges the model never saw, dropping it into a mathematical blind spot.<br />
    <strong>What naive interpolation gets wrong</strong>: slow every hand down by 8×. The low-frequency gear does land back in a known range, but the second hand also slows 8×, blurring the exact relative angle between two neighboring words and destroying the model's short-range grammar discrimination.<br />
    <strong>What you can answer afterwards</strong>: why different frequency dimensions must be treated differently, and how YaRN conserves variance through band-wise frequency modulation and attention temperature scaling.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core question</h4>
  <p>
    Extend the context from 4096 to 4097, and why does direct extrapolation send perplexity from the teens to thousands, or make it diverge?
    Algebraically, what shape does the distribution of position inner products take?
    Why does multiplying attention scores by a single scale factor \(\sqrt{1/t} = 0.1 \ln(s) + 1\) make long-text attention sharp and focused again?
  </p>
</section>

<h3>1. RoPE's orthogonal rotation geometry and the relative-shift invariance of inner products</h3>
<p class="bridge">
  <strong>Connecting back:</strong> Chapter 03 mentioned that RoPE preserves only relative distance, but did not prove it.
  <strong>What this section adds:</strong> prove it — show why rotation makes the dot product depend only on relative position.
  <strong>How to read it:</strong> the heart is one line, \(\langle R_m q, R_n k\rangle = q^\top R_{n-m} k\); understanding the clock-hand analogy is enough.
</p>
<p>
  Rotary Position Embedding (RoPE) does not use traditional additive absolute position embeddings.
  Instead it pairs adjacent dimensions of the hidden vector into \(d/2\) two-dimensional complex orthogonal subspaces.
  On each 2D plane, a token rotates by an angle determined by its own position \(m\):
</p>
\[ R_m^{(i)} = \begin{bmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{bmatrix} \]
<p>
  After rotating the query vector \(q_m\) and key vector \(k_n\), their 2D-subspace inner product has a clean property:
</p>
\[ \langle R_m^{(i)} q, R_n^{(i)} k \rangle = q^T \left( R_m^{(i)} \right)^T R_n^{(i)} k = q^T R_{n-m}^{(i)} k \]
<p>
  The inner product depends only on the relative displacement \(\Delta = n - m\); the absolute coordinates \(m\) and \(n\) cancel out algebraically.
</p>

<h3>2. Charles's scratchpad: RoPE frequency decomposition and hand-computed wavelengths</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you have proved that rotation preserves only relative distance.
  <strong>What this section adds:</strong> land that conclusion on actual numbers — how fast each dimension rotates and how long its wavelength is.
  <strong>How to read it:</strong> follow the \(d=64\) numbers and work out the first and last frequencies; those two extremes explain why extrapolation later breaks.
</p>
<p>
  A scratchpad derivation for Charles: start from the decreasing angular-frequency formula, plug in the standard industry hyperparameters,
  and work out the rotation periods (wavelengths) of the high-, mid-, and low-frequency dimensions.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad A: setup and notation</h4>
  <p>
    <strong>Setup 1 (geometric decay of base frequencies):</strong>
    let a single attention head's vector dimension be \(d\) (usually 64 or 128), which splits into \(d/2\) independent 2D rotation subspaces,
    indexed \(i \in \{0, 1, \dots, d/2 - 1\}\).
    The angular frequency of subspace \(i\) is defined as:
  </p>
  \[ \theta_i \triangleq b^{-2i/d} = \frac{1}{b^{2i/d}} \]
  <p>
    The base \(b\) is the frequency constant (standard in LLaMA-1/2 is \(b = 10000\)).
    The larger the index \(i\), the faster the frequency \(\theta_i\) decays geometrically.
  </p>
  <p>
    <strong>Setup 2 (rotation period / wavelength):</strong>
    the number of token steps a 2D vector in subspace \(i\) needs to complete one full turn (\(2\pi\) radians) as the sequence advances is its wavelength \(\lambda_i\):
  </p>
  \[ \lambda_i \triangleq \frac{2\pi}{\theta_i} = 2\pi \cdot b^{2i/d} \]
  <p>
    The wavelength describes the "physical scale" of that dimension's rotation:
    \(\lambda_i \ll L_{\text{train}}\) means it went through hundreds or thousands of full cycles within the training length;
    \(\lambda_i \gg L_{\text{train}}\) means it did not even complete half a turn within the training length.
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad B: minimal-number hand calculation (full spectrum with \(b=10000, d=64\))</h4>
  <p>
    Plug in a standard set of parameters: head dimension \(d = 64\), so \(d/2 = 32\) two-dimensional subspaces, indexed \(i \in \{0, 1, \dots, 31\}\).
    Take the classic base \(b = 10000 = 10^4\), and \(\pi \approx 3.14159265\), so \(2\pi \approx 6.283185\).
  </p>
  <p><strong>Step 1: the highest-frequency subspace (\(i=0\))</strong></p>
  \[ \theta_0 = 10000^{-2 \times 0 / 64} = 10000^0 = 1.0 \text{ rad/token} \]
  \[ \lambda_0 = \frac{2\pi}{\theta_0} = \frac{6.283185}{1.0} \approx 6.28 \text{ tokens} \]
  <p>
    <strong>Physical meaning:</strong> roughly every 6 tokens, the highest-frequency plane completes a full cycle.
    This is a fine local grid that captures grammatical dependencies and word order between adjacent tokens.
  </p>
  <p><strong>Step 2: the second-highest-frequency subspace (\(i=1\))</strong></p>
  \[ \theta_1 = 10000^{-2 \times 1 / 64} = 10000^{-1/32} = (10^4)^{-1/32} = 10^{-0.125} \approx 0.749894 \text{ rad/token} \]
  \[ \lambda_1 = \frac{2\pi}{\theta_1} \approx \frac{6.283185}{0.749894} \approx 8.38 \text{ tokens} \]
  <p>
    A wavelength of 8.38 tokens is still a strongly local frequency component.
  </p>
  <p><strong>Step 3: the middle-frequency subspace (\(i=16\))</strong></p>
  \[ \theta_{16} = 10000^{-2 \times 16 / 64} = 10000^{-0.5} = \frac{1}{\sqrt{10000}} = \frac{1}{100} = 0.01 \text{ rad/token} \]
  \[ \lambda_{16} = \frac{2\pi}{0.01} = 200\pi \approx 628.32 \text{ tokens} \]
  <p>
    A wavelength of about 628 tokens corresponds to paragraph-scale relative displacement.
  </p>
  <p><strong>Step 4: the lowest-frequency subspace (\(i=31\))</strong></p>
  \[ \theta_{31} = 10000^{-2 \times 31 / 64} = 10000^{-31/32} = 10^{-4 \times 31/32} = 10^{-3.875} \approx 0.000133352 \text{ rad/token} \]
  \[ \lambda_{31} = \frac{2\pi}{\theta_{31}} \approx \frac{6.283185}{0.000133352} \approx 47117.2 \text{ tokens} \]
  <p>
    <strong>For comparison:</strong> the lowest-frequency dimension has a full wavelength of <strong>47,117 tokens</strong>.
  </p>
</section>

<h3>3. Hand-computing extrapolation collapse and YaRN's per-band compensation</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you have computed the wavelengths of each band — some circle in a few tokens, others need tens of thousands.
  <strong>What this section adds:</strong> explain why extrapolation breaks and how YaRN treats each band according to its problem.
  <strong>How to read it:</strong> the key is the division of labor — "keep high frequencies faithful, interpolate low frequencies"; follow the phase-change calculation and you will see why it works.
</p>
<p>
  Suppose the model was trained at length \(L_{\text{train}} = 4096\), and now you want to extrapolate to \(L_{\text{test}} = 32768\) (an expansion factor \(s = 32768 / 4096 = 8\)).
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad C: the nature of extrapolation collapse and YaRN's band-wise interpolation</h4>
  <p><strong>Step 1: why direct extrapolation must explode</strong></p>
  <p>
    Look at the lowest-frequency dimension \(i=31\) (wavelength \(\lambda_{31} \approx 47117\)):
  </p>
  <ul>
    <li>During training \(m \le 4096\): it rotates at most \(\Phi_{\text{train}} = 4096 \times \theta_{31} \approx 4096 \times 0.00013335 \approx 0.546 \text{ rad} \approx 31.3^\circ\);</li>
    <li>Extrapolating to \(m = 32768\): the phase grows to \(\Phi_{\text{test}} = 32768 \times 0.00013335 \approx 4.37 \text{ rad} \approx 250.4^\circ\).</li>
  </ul>
  <p>
    <strong>Conclusion:</strong> during training, the model never saw low-frequency rotation features in the interval \([31.3^\circ, 250.4^\circ]\).
    As soon as position exceeds 4096, these unseen rotation matrices break the boundedness of self-attention inner products, the Softmax probability distribution starts to drift and diverge, and perplexity climbs exponentially.
  </p>

  <p><strong>Step 2: the cost of naive linear position interpolation (PI)</strong></p>
  <p>
    Linear interpolation divides every position coordinate by \(s=8\): \(m' = m / s = m / 8\),
    which is equivalent to dividing every subspace's angular frequency by 8: \(\theta_i' = \theta_i / 8\).
  </p>
  <p>
    For low-frequency dimensions this compresses the maximum phase back into the known range. But high-frequency dimensions (\(i=0\)) suffer:
    the original angular frequency was \(1.0 \text{ rad/token}\), so the angle between adjacent tokens was \(1.0 \text{ rad} \approx 57.3^\circ\),
    and after interpolation it becomes \(1.0 / 8 = 0.125 \text{ rad} \approx 7.16^\circ\).
    <strong>The phase gap between neighboring tokens is squashed 8× by force</strong>,
    the high-frequency grid is blurred, local grammar perception distorts, and short-text comprehension clearly gets worse.
  </p>

  <p><strong>Step 3: YaRN (Yet another RoPE extensioN) and its three-band frequency compensation</strong></p>
  <p>
    YaRN's core principle: <strong>do not interpolate high frequencies (preserve local resolution), linearly interpolate low frequencies (remove unseen large angles), and transition smoothly in the middle.</strong>
    Define the ratio of wavelength to training length \(r_i \triangleq \frac{\lambda_i}{L_{\text{train}}}\),
    then introduce two band thresholds: the low-frequency threshold \(\alpha = 1\) and the high-frequency threshold \(\beta = 32\):
  </p>
  \[ \gamma(r_i) = \begin{cases} 0, & r_i < \frac{1}{\beta} \\ 1, & r_i > \frac{1}{\alpha} \\ \dfrac{r_i - 1/\beta}{1/\alpha - 1/\beta}, & \frac{1}{\beta} \le r_i \le \frac{1}{\alpha} \end{cases} \]
  <p>
    Here \(r_i < 1/\beta\) is the high-frequency band: no interpolation at all (\(\gamma=0\)), frequency unchanged;
    \(r_i > 1/\alpha\) is the low-frequency band: full linear interpolation (\(\gamma=1\)), frequency divided by \(s\);
    \(1/\beta \le r_i \le 1/\alpha\) is the mid-frequency band, transitioning smoothly by proportion.
  </p>
  <p>
    The final corrected frequency for each dimension is:
  </p>
  \[ \theta_i^{\text{YaRN}} = (1 - \gamma(r_i)) \cdot \theta_i + \gamma(r_i) \cdot \frac{\theta_i}{s} \]

  <p><strong>Step 4: attention Softmax entropy and temperature scaling (variance conservation)</strong></p>
  <p>
    After the sequence length grows from \(L\) to \(sL\), Softmax aggregates more tokens and the attention distribution becomes too flat — attention entropy drift.
    YaRN multiplies in a scale factor \(\sqrt{1/t}\) to conserve attention variance:
  </p>
  \[ \sqrt{1/t} = 0.1 \ln(s) + 1 \]
  <p>
    When computing attention matrix dot products, enlarge the scale from \(1/\sqrt{d}\) to:
  </p>
  \[ \text{Scale} = \frac{\sqrt{1/t}}{\sqrt{d}} = \frac{0.1 \ln(s) + 1}{\sqrt{d}} \]
  <p>
    At expansion factor \(s=8\): \(\sqrt{1/t} = 0.1 \ln(8) + 1 \approx 0.1 \times 2.0794 + 1 \approx 1.2079\).
    Multiplying by it keeps long-context attention focus at equal variance with short-text training.
  </p>
</section>

<h3>4. Core algebra micro-operator: YaRN dynamic banding and temperature compensation</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you now know YaRN treats bands differently.
  <strong>What this section adds:</strong> write it as code — which lines do banding, scaling, and temperature compensation.
  <strong>How to read it:</strong> treat this section as an implementation reference; if you are not writing it yourself, remembering "what changes is the frequency, not the position" is enough.
</p>
<p>
  The expression below defines YaRN's frequency scheduling and attention scaling (a runnable PyTorch version is in the matching experiment in Appendix F):
</p>

<p><strong>RoPE rotary embedding and angular-frequency scaling micro-operator:</strong></p>
<p>\[ \theta_i = b^{-2i/d}, \quad R_{\Theta, m}^d = \text{diag}\left( \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}_{i=0}^{d/2-1} \right) \]</p>
<p>
  <strong>Line-by-line algebra</strong>: <code>freqs</code> computes the base rotation angular frequency of each channel pair in the feature dimension; at absolute position \(m\), the vector is multiplied by the cosine and sine of the corresponding angle, turning absolute position into the relative displacement \(m - n\) inside the inner product; on top of that YaRN interpolates high and low frequency components band by band, extending context without retraining.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Three landmines of long-context extension</h4>
  <ol>
    <li><strong>Confusing KV cache VRAM with attention compute</strong>: grow context from 4k to 32k and KV cache VRAM grows 8× — linear in context length. What grows quadratically is prefill-stage attention compute. On the VRAM side, with 16 concurrent requests a single card still cannot hold it; you must pair grouped-query attention (GQA) with PagedAttention memory paging.</li>
    <li><strong>False passes on "Needle In A Haystack"</strong>: some extrapolation schemes get 100% recall on tests that insert random strings, then completely degrade on multi-hop reasoning over real long documents. So you also need long-range perplexity on real coherent documents.</li>
    <li><strong>Forgetting attention temperature is a soft disable</strong>: if you only change RoPE rotation frequencies and forget to multiply in the YaRN scale \(\sqrt{1/t}\), generated text becomes scattered, repetitively off-topic, and word frequencies get flattened.</li>
  </ol>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Under standard RoPE with base \(b=10000\) and dimension \(d=64\), which values are closest to the rotation wavelengths \(\lambda\) of the highest-frequency subspace (\(i=0\)) and lowest-frequency subspace (\(i=31\))?</p>
  <ul class="opts">
    <li data-ok>\(\lambda_0 \approx 6.28\) tokens, \(\lambda_{31} \approx 47117\) tokens</li>
    <li>\(\lambda_0 \approx 1.0\) tokens, \(\lambda_{31} \approx 10000\) tokens</li>
    <li>\(\lambda_0 \approx 628\) tokens, \(\lambda_{31} \approx 32768\) tokens</li>
    <li>\(\lambda_0 \approx 3.14\) tokens, \(\lambda_{31} \approx 65536\) tokens</li>
  </ul>
  <p class="why">
    Scratchpad check: at \(i=0\), \(\theta_0 = 1.0\), so wavelength \(\lambda_0 = 2\pi / 1.0 \approx 6.28\) tokens; at \(i=31\), \(\theta_{31} = 10000^{-62/64} \approx 0.00013335\), so wavelength \(\lambda_{31} = 2\pi / \theta_{31} \approx 47117\) tokens. The two differ by nearly four orders of magnitude.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Why does naive linear position interpolation (PI, dividing all frequencies by the expansion factor \(s\)) hurt the model's understanding of short local sequences?</p>
  <ul class="opts">
    <li>Because linear interpolation shrinks the low-frequency rotation period to zero</li>
    <li data-ok>Because high-frequency angular frequencies are also divided by \(s\), shrinking the relative phase gap between two adjacent tokens to \(1/s\) of its original value, blurring the high-frequency grid and weakening local word-order perception</li>
    <li>Because linear interpolation breaks the causal lower-triangular attention mask</li>
    <li>Because Softmax normalization cannot converge after dividing by \(s\)</li>
  </ul>
  <p class="why">
    The key derivation: high-frequency components exist to distinguish neighboring words precisely (adjacent phase gap \(57.3^\circ\)). Squash that 8× to \(7.16^\circ\) and relative-displacement perception gets blurred. YaRN's whole idea is "do not interpolate high frequencies, preserve local short-range resolution."
  </p>
</div>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Using Charles's Glass Player and crossfade audio time series as an example (a model for later judgement)</h4>
  <p>
    <strong>The time decay of audio crossfade and RoPE banding are the same mathematics</strong>
  </p>
  <table class="tbl small">
    <thead><tr><th>Physical system</th><th>What the high-frequency component maps to</th><th>What the low-frequency component maps to</th><th>Lesson for long-sequence extrapolation</th></tr></thead>
    <tbody>
      <tr><td><strong>Language model (LLM)</strong></td><td>Grammatical structure and local collocations of adjacent tokens (wavelength of a few tokens)</td><td>Theme direction and cross-paragraph long-range logic of the whole document (wavelength of tens of thousands of tokens)</td><td>YaRN banding: keep high frequencies faithful, stretch-interpolate low frequencies, compensate temperature variance</td></tr>
      <tr><td><strong>Glass Player smooth audio transition</strong></td><td>Millisecond transient waveform zero crossings and high-frequency phase alignment (preventing pops and comb filtering)</td><td>Second-scale energy envelope smooth fade-in/fade-out curves (loudness energy conservation)</td><td>Keep transient waveforms at microsecond precision; smoothly interpolate the decay envelope of the macroscopic power spectrum over long time windows</td></tr>
    </tbody>
  </table>
  <p>
    In a mixer like Glass Player, the crossfade model is more stable if it follows this "divide and conquer across frequency scales" idea:
    do not force one cut slope across the whole spectrum; instead weight high-frequency impact energy and low-frequency bass envelope separately.
    That is exactly YaRN's idea of decoupling RoPE's high and low frequency gears (use this same analysis when you meet similar problems later).
  </p>
</section>
<h3>5. Three costs of long context</h3>

<p>Moving the window from 4k to 128k is not a matter of turning a dial up. The same passage is paid for three different ways, and the three constrain each other.</p>

<table class="tbl">
  <thead><tr><th>Cost</th><th>How it grows</th><th>Consequence</th></tr></thead>
  <tbody>
    <tr><td>Attention compute</td><td>grows with \(T^2\)</td><td>memory and time blow up first on long sequences</td></tr>
    <tr><td>KV cache</td><td>grows linearly with \(T\)</td><td>concurrency is capped by memory</td></tr>
    <tr><td>Positional extrapolation</td><td>does not grow, but the distribution drifts</td><td>positions beyond the trained range lose accuracy</td></tr>
  </tbody>
</table>

<p>Take one attention layer. Its KV cache is \(2 \times L \times d_{model} \times T \times b\), where \(b\) is bytes per element. For \(L=32\), \(d=4096\) and bf16 (2 bytes), a single 32k sequence needs about \(2 \times 32 \times 4096 \times 32768 \times 2 \approx 1.7\times 10^{10}\) bytes, that is 17 GB. Which is why serving long requests always costs more than short ones.</p>

<h3>6. Positional encoding: why extrapolation is harder than interpolation</h3>

<p>RoPE encodes position as a rotation angle. Training only ever sees the first \(T\) positions; beyond that the angles enter a range never observed and the attention score distribution drifts. Two families of fixes are common:</p>

<ul>
  <li><strong>Position interpolation</strong>: compress out-of-range positions back into the trained interval, at the cost of making nearby positions harder to tell apart.</li>
  <li><strong>Frequency scaling</strong>: lower only the low-frequency components, keeping high-frequency local resolution, usually with a short continued-training run on long text.</li>
</ul>

<p>The test of a scheme is not "does it reach 128k" but <strong>whether information in the middle of a long context is actually used</strong>. Put the key sentence at the start, the middle and the end, and measure each. If only the ends score well, the model can hold the context without reading it. <strong>Real-world case</strong>: when Meta extended <strong>Llama 3</strong> from 8K to 128K, a central change was raising the RoPE base \(b\) from \(10{,}000\) to \(500{,}000\) followed by continued long-context training; meanwhile, real 100-page PDF benchmarks repeatedly show the classic <strong>Lost in the Middle</strong> effect, where models miss facts buried in the center far more often than at the start or end.</p>

<section class="blk blk-warn">
  <h4><span class="ic">!</span>Common misjudgement</h4>
  <p>Needle-in-a-haystack retrieval is necessary but not sufficient evidence of long-context ability. Retrieval tests finding, not multi-step reasoning across a long document. Real acceptance needs long-document QA, cross-paragraph citation, and multi-turn context, each measured once.</p>
</section>

`

});
