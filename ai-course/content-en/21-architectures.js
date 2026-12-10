/* content-en/21-architectures.js — Frontier Architectures and Multimodality: Beyond Attention */

COURSE.registerEn({

  id: "m21",

  title: "Frontier Architectures",

  tags: ["Advanced", "Frontier", "Multimodality"],

  body: String.raw`
<p class="lead">
  Feed a 128K-token (131,072-token) 300-page research report into a standard Transformer and two bills explode at once: prefill compute scales with the <strong>square</strong> of sequence length, and the <strong>KV cache</strong> eats 16 GiB of GPU memory for a single request.
  Now imagine replacing that full lookback with a fixed-size running summary vector \(h_t = A h_{t-1} + B x_t\) that updates in constant memory on every token — fast and linear, yet forced to compress the entire past into a fixed number of floats.
  This module walks through the main ways modern architectures tackle attention's bills: state space models, linear and delta-rule attention, sliding windows, hybrid stacks, MLA's low-rank KV compression, diffusion decoders, and neural test-time memory — before asking what happens to a "sequence" when the inputs are images, audio, or video.
</p>

<h3>1. Ask why you'd switch architectures before looking at the new equations</h3>
<p>
  Before swapping out a standard Transformer, pinpoint which bottleneck actually hurts your workload: quadratic prefill on long inputs, a KV cache crowding out concurrency, low decode throughput, or non-text inputs like images and audio.
  Map out your input shape, sequence length, and latency budget first; if a standard dense Transformer already fits comfortably, a newer architecture name rarely buys a measurable gain.
</p>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>A simple decision table for choosing an architecture</h4>
  <table class="tbl small">
    <thead><tr><th>What you see</th><th>What to try</th><th>Comparison to keep</th></tr></thead>
    <tbody>
      <tr><td>VRAM for long sequences blows up with \(T^2\)</td><td>Sparse attention, linear attention, or state space models</td><td>Quality and throughput with the same data and context length</td></tr>
      <tr><td>The KV cache is the main cost</td><td>KV compression, such as MQA / GQA / MLA</td><td>Regression tests for long-context retrieval and multi-turn conversations</td></tr>
      <tr><td>The input includes images, audio, or tables</td><td>A multimodal encoder and a projection layer</td><td>A text-only baseline and cross-modal alignment errors</td></tr>
      <tr><td>The task only uses short sequences</td><td>Stick with a mature dense Transformer to start</td><td>Cost, interpretability, and maintainability of the simpler model</td></tr>
    </tbody>
  </table>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>The core trade-off in one picture</h4>
  <p>
    <strong>Exact lookup vs. fixed-size notes</strong>: standard attention is like rereading every earlier page before writing the next sentence — accurate, but slower and heavier as the book grows.
    A state space model is like keeping notes in a notebook of fixed thickness: you read at constant speed no matter how long the book gets, but you might forget an exact number from line 4 of page 37.<br />
    <strong>The intuition to keep</strong>: linear-time models trade <em>exact content lookup</em> for <em>fixed-capacity memory</em>. Every architecture in this chapter either navigates that trade-off, compresses the lookup cache, or interleaves both.<br />
    <strong>What you will be able to answer</strong>: why Mamba achieves high throughput yet struggles with exact long-range recall, what MLA caches compared to GQA, and how a multimodal model turns pixels into tokens.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Question</h4>
  <p>
    A request comes in with 128K context. During prefill, the attention score matrix grows with \(T^2\).
    By decode, the KV cache has eaten up more than 10 GB of VRAM, and you haven't even hit 4 concurrent requests.
    Both curves point to the same question: <strong>Can we make both scale linearly and still keep content-based addressing?</strong>
  </p>
  <p>
    The past three years have given three answers at different levels. One swaps out the attention operator (SSM, linear attention).
    Another keeps attention but shrinks KV (GQA, MLA). The third accepts that each approach has gaps and mixes them (interleaving layers).
    This module works out the benefits and costs of each,
    because they all look as if they "make scaling linear" in a paper abstract, but they do very different things in your serving stack.
  </p>
</section>

<h3>2. The two bills for attention</h3>
<p class="bridge">
  To see why different architectures make very different promises, split attention's cost into two separate bills: quadratic compute during prefill and linear KV-cache memory during decode.
</p>
<p>Start by splitting the bill. This builds on Module 03 (where \(O(T^2)\) comes from) and Module 08 (the KV cache and decode bottleneck).</p>
<p>
  <strong>Bill A: \(O(T^2)\) in prefill.</strong> Each layer's attention score matrix has \(T \times T\) elements per head.
  Use batch size \(B = 1\), attention heads \(h = 32\), sequence length \(T = 32768\), and fp16 (\(b = 2\) bytes per value):
</p>
\[ 32 \times 32768^{2} \times 2 \ \text{B} \approx 6.9 \times 10^{10} \ \text{B} \approx 68.7 \ \text{GB (64 GiB per layer)} \]
<p>
  That's the space it takes to <em>materialize</em> one layer's score matrix in a naive implementation. FlashAttention skips materializing it,
  but still does \(T^2\) <strong>multiplications</strong>. The savings are in VRAM. The FLOPs are still there.
</p>
<p>
  <strong>Bill B: The KV cache during decode.</strong> For a model with \(L\) layers, \(h_{kv}\) key/value heads per layer, head dimension \(d_h\), and \(b\) bytes per value (the factor of 2 stores both K and V), here is how many bytes you cache per token:
</p>
\[ M_{\text{kv}} = 2 \cdot L \cdot h_{kv} \cdot d_h \cdot b \quad (\text{bytes per token}) \]
<p>
  Use \(L = 32\), \(h_{kv} = 8\), \(d_h = 128\), and \(b = 2\) (the specs for Llama-3-8B with GQA):
</p>
\[ M_{\text{kv}} = 2 \times 32 \times 8 \times 128 \times 2 = 131072 \ \text{B} = 128 \ \text{KiB} \]
<p>
  That's 128 KiB/token. With a 128K context, \(128\ \text{KiB} \times 131072 = 16\ \text{GiB}\).
  <strong>One sequence eats two-thirds of a 24 GiB (24 GB) card</strong> before you even count the weights.
  That's why, in practice, long context is mostly a VRAM problem. The algorithm is only part of the picture.
</p>
<p>
  Here's the key distinction. <em>Prefill is compute-bound (bill A). Decode is limited by bandwidth and capacity (bill B).</em>
  Linear attention and a smaller KV cache address <strong>different stages</strong>,
  so you can use them together.
</p>
<table class="tbl small">
  <thead><tr><th>Approach</th><th>Bill it cuts</th><th>Mechanism</th><th>Trade-off</th></tr></thead>
  <tbody>
    <tr>
      <td>Sliding window attention (SWA)</td><td>A + B (locally)</td>
      <td>Each position only sees the previous \(W\) positions</td>
      <td>Dependencies outside the window can only pass indirectly across layers</td>
    </tr>
    <tr>
      <td>Linear attention</td><td>A + B (\(O(T)\) compute; fixed state)</td>
      <td>Replace softmax with a kernel and use associativity to compute \(K^{\top}V\) first</td>
      <td>Less expressive, with fixed state capacity</td>
    </tr>
    <tr>
      <td>State space model</td><td>A + B (\(O(T)\) compute; fixed state)</td>
      <td>Recurrence \(h_t = A h_{t-1} + B x_t\)</td>
      <td>Weak exact recall over long distances. Parallel training needs a custom kernel.</td>
    </tr>
    <tr>
      <td>MQA / GQA</td><td>B (÷ \(h/h_{kv}\))</td>
      <td>Several Q heads share one set of K/V</td>
      <td>The amount of compute for attention itself stays the same</td>
    </tr>
    <tr>
      <td>MLA</td><td>B (÷ tens of times)</td>
      <td>Compress K/V into a low-rank latent vector and cache only that vector</td>
      <td>An extra projection and a more complex implementation</td>
    </tr>
    <tr>
      <td>Hybrid architecture</td><td>Both A and B</td>
      <td>Use cheap operators in most layers and keep global attention in a few</td>
      <td>One more hyperparameter to tune: how many layers go global</td>
    </tr>
  </tbody>
</table>

<h3>3. State space models: From retrieval to recurrence</h3>
<p class="bridge">
  Both bills above come from looking back at every earlier token at every step. State space models take the opposite route: fold the entire history into one fixed-size hidden vector \(h_t\) and update it recurrently as each token arrives.
</p>
<p>
  The structured state space model (S4) comes from linear systems in control theory (Gu et al., <em>Efficiently Modeling Long Sequences with Structured State Spaces</em>, <em>arXiv:2111.00396</em>, 2021). Using \(h(t)\) for hidden state and \(x(t)\) for input throughout, its continuous form is:
</p>
\[ h'(t) = A\,h(t) + B\,x(t), \qquad y(t) = C\,h(t) + D\,x(t) \]
<p>Discretize it over step size \(\Delta\) (setting \(D = 0\) and dropping the bars that mark discretization below) and you get about as ordinary a recurrence as you can imagine:</p>
\[ h_t = A\,h_{t-1} + B\,x_t, \qquad y_t = C\,h_t \]
<p>
  That's the whole
  <span class="t" data-tterm="State Space Model" data-d="State space model: Updates a fixed-size hidden state h recurrently to compress the entire history. The update is linear, so complexity grows linearly with sequence length.">state space model</span> (SSM)
  in a nutshell: <strong>a fixed-size hidden state \(h_t \in \mathbb{R}^{N}\) per channel that stays the same size no matter how many tokens you read.</strong>
  In a real language model with hidden width \(D\) (say \(D = 2560\) and \(N = 16\)), each layer maintains \(D\) independent \(N\)-dimensional states — \(D \times N\) floats total, still completely constant in sequence length \(T\).
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definition</h4>
  <p><strong>State space model (SSM)</strong> is a sequence architecture that folds the entire past into a fixed-size hidden state \(h_t\) updated via a linear recurrence, giving \(O(T)\) complexity and constant inference memory.</p>
</section>
<p>
  Put simply, instead of keeping every earlier token in a growing KV cache, an SSM maintains one fixed-thickness summary vector — trading exact verbatim lookback for constant-memory streaming speed.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why complexity is linear and why you can't parallelize it directly</h4>
  <p>
    Each step does one matrix-vector product with a structured \(N \times N\) matrix (diagonal or diagonal-plus-low-rank, DPLR, in practice, since a dense matrix-vector product is \(O(N^2)\)) and one \(N \times 1\) addition. Both are \(O(N)\) per channel.
    With sequence length \(T\), the total is \(O(NT)\) per channel (\(O(DNT)\) across all \(D\) channels). Compare that with the \(O(T^2)\) attention score matrix.
    On long sequences, the difference is decisive.
  </p>
  <p>
    <strong>Trade-off 1: Steps in time can't run in parallel.</strong> Step \(t\) depends on step \(t-1\),
    so during training you can't process the entire sequence at once like attention does. S4 solves this by looking at it a different way:
    since \(A\), \(B\), and \(C\) are time-independent, expand the recurrence to get:
  </p>
  \[ y_t = \sum_{k=0}^{t} C A^{k} B\, x_{t-k} = (K * x)_t \]
  \[ K = (CB,\ CAB,\ CA^{2}B,\ \dots) \]
  <p>
    The whole SSM is equivalent to <strong>one convolution of length \(T\)</strong>. An FFT gets it down to \(O(T\log T)\),
    fully parallel during training. Another key S4 contribution is initializing \(A\) via <strong>HiPPO</strong> (High-Order Polynomial Projection Operators — a matrix construction that compresses past history onto orthogonal polynomials),
    so the state remembers long-range signals smoothly instead of decaying exponentially to zero.
  </p>
  <p>
    <strong>Trade-off 2: The convolution view requires time invariance, which limits expressiveness.</strong>
    If \(A\), \(B\), and \(C\) are fixed, what to remember or forget is independent of the input.
    The model can't see a key token and decide "I need to remember this sentence."
    That's the idea behind Mamba: make \(B\), \(C\), and the step size \(\Delta\) <strong>functions of the input</strong>
    (what the paper calls "selectivity") to get content-dependent reasoning back.
  </p>
  <p>
    With that change, the convolution kernel \(K\) is no longer fixed, so the FFT trick stops working. Mamba uses a
    <strong>hardware-aware parallel scan kernel</strong> that keeps state in on-chip SRAM and reduces round trips to HBM.
    That's what turns theoretical linear complexity into a measured throughput advantage.
  </p>
  <p>
    <strong>Trade-off 3 (the real cost): The state is lossy compression.</strong>
    Each channel's \(h_t\) holds only \(N\) numbers (giving \(D \times N\) per layer). No matter how long the history, it has to fit into that fixed state.
    It handles <em>cumulative</em> information well (a count, a trend, a topic).
    It's worse at <em>indexed</em> information (did this identifier appear 40K tokens ago, and what was its value?).
    That's an unavoidable capacity limit even with good engineering. Sections 5 and 9 come back to this.
  </p>
</section>
<p>
  The numbers in the Mamba paper are worth remembering. Generation throughput is up to <strong>5 times</strong> that of a similarly sized Transformer.
  It scales linearly with sequence length and can keep improving on million-token sequences.
  On language modeling, Mamba-3B beats the same-sized Transformer and matches one twice its size
  (Gu &amp; Dao, <em>Mamba: Linear-Time Sequence Modeling with Selective State Spaces</em>, <em>arXiv:2312.00752</em>, 2023).
</p>

<h3>4. From continuous SSMs and ZOH discretization to Mamba's selectivity</h3>
<p>
  Standard Transformer attention performs exact lookup over the full history at quadratic cost.
  State space models (S4, Mamba) start from a continuous first-order linear differential equation that compresses history into a fixed-size state vector.
  To run that continuous equation on discrete tokens, you hold each token's input constant across one time step \(\Delta\) and integrate exactly — a sampling rule called
  <strong>zero-order hold (ZOH)</strong> —
  and Mamba goes one step further by letting the step size \(\Delta_t\) depend on the current token.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>The results first: Discretization and selectivity</h4>
  <p>
    These are the only two theorem results you need to take away. The deep-dive derivation below gives the full integrating-factor proof, the \(N=2\) hand calculation, and the analysis of extreme step sizes:
  </p>
  <p>
    <strong>Start with the 1D intuition (1 minute)</strong>: treat \(A, B\) as plain numbers (\(a \lt 0\)), and the equation is a standard first-order linear ODE \(h'(t) = a h(t) + b x_k\).
    Integrating over one step \(\Delta\) gives \(h_{k+1} = e^{a\Delta} h_k + \frac{e^{a\Delta}-1}{a} b x_k\) — old memory decays exponentially by \(e^{a\Delta}\), and the new token is weighted by the shaded area under the decay curve (shown in the decay diagram right below). The matrix formula is literally this same 1D equation applied to \(N\) memory channels at once.
  </p>
  <p>
    <strong>Theorem 1 (exact ZOH discretization)</strong>:
    Under the zero-order hold assumption, the continuous system is equivalent to the discrete recurrence \(h_{k+1} = \bar{A} h_k + \bar{B} x_k\), where
  </p>
  \[ \bar{A} = \exp(\Delta A), \qquad \bar{B} = A^{-1}(\exp(\Delta A) - I) B \]
  <p>
    <strong>Theorem 2 (Mamba's selectivity)</strong>:
    Make \(B\), \(C\), and the step size \(\Delta\) functions computed from the current input:
  </p>
  \[ B_t = W_B x_t, \qquad C_t = W_C x_t, \qquad \Delta_t = \mathrm{softplus}(W_{\Delta} x_t + b_{\Delta}) \]
  <p>
    Remember the shape: \(\Delta_t \gt 0\) is a scalar gate. Near 0, it passes the state through (remember). When it gets much larger, it clears the old state (forget).
    The deep-dive derivation below works through both limits.
  </p>
</section>

<div class="viz" data-viz="ssm"></div>

<div class="acc" data-t="Deep dive: From continuous SSMs and ZOH discretization to Mamba's selectivity" data-badge="Advanced">
  <div class="acc-body">
    <p>
      <strong>Concrete streaming example: use a Mamba-style recurrence for continuous log or transcript streams, and add attention when cross-referencing exact IDs across distant segments.</strong>
      Here is why. Processing tokens one at a time, an SSM holds a fixed \(O(D \cdot N)\) state per layer regardless of how long the stream has been running — giving constant memory and up to 5× decode throughput over a same-sized Transformer (Section 3).
      But checking whether an exact account ID on page 3 matches a clause on page 240 takes <em>indexed recall</em>.
      A lossy state smooths away those details, so practical long-context systems pair SSM layers with periodic global attention (Sections 5 and 9).
      Note also the kernel trade-off: selectivity breaks time invariance so S4's FFT trick stops working, requiring a hardware-aware parallel scan (or Mamba-2's chunked matmul duality in Section 5.1).
      Below are the full derivations using continuous integration, matrix exponentials, and integrating factors, plus the \(N=2\) hand calculation and the limits of \(\Delta_t\). You can skip them on a first read.
    </p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratch work A: Definitions and notation (continuous-time SSMs, ZOH, and matrix exponentials)</h4>
  <p>
    <strong>Definition 1 (continuous-time linear time-invariant state space equations):</strong>
    Take a continuous-time dynamical system with a one-dimensional continuous input signal \(x(t) \in \mathbb{R}\), hidden state vector \(h(t) \in \mathbb{R}^N\), and one-dimensional observed output \(y(t) \in \mathbb{R}\):
  </p>
  \[ h'(t) = A h(t) + B x(t), \qquad y(t) = C h(t) + D x(t) \]
  <p>
    Here the state transition matrix is \(A \in \mathbb{R}^{N \times N}\), the input projection vector is \(B \in \mathbb{R}^{N \times 1}\), the output projection vector is \(C \in \mathbb{R}^{1 \times N}\), and the direct feedthrough scalar is \(D \in \mathbb{R}\). In later derivations and implementations, we usually set \(D=0\) or treat it as a residual connection.
  </p>
  <p>
    <strong>Definition 2 (zero-order hold, or ZOH, sampling assumption):</strong>
    Let the sampling interval be \(\Delta \gt 0\), the discrete sample times be \(t_k = k \Delta\), and the corresponding discrete input be \(x_k = x(k \Delta)\).
    Zero-order hold assumes the input stays constant in the continuous interval \(k\Delta \le t \lt (k+1)\Delta\) between neighboring sample times:
  </p>
  \[ x(t) \equiv x_k, \qquad \forall t: k\Delta \le t \lt (k+1)\Delta \]
  <p>
    <strong>Definition 3 (matrix exponential):</strong>
    For any square matrix \(M \in \mathbb{R}^{N \times N}\), the matrix Taylor series defines its matrix exponential:
  </p>
  \[ \exp(M) = e^M = \sum_{j=0}^{\infty} \frac{1}{j!} M^j = I + M + \frac{1}{2!} M^2 + \frac{1}{3!} M^3 + \dots \]
  <p>
    If \(M\) is diagonal, \(M = \mathrm{diag}(\lambda_1, \dots, \lambda_N)\), the matrix exponential reduces to the scalar exponential of each diagonal entry:
  </p>
  \[ \exp(M) = \mathrm{diag}(e^{\lambda_1}, e^{\lambda_2}, \dots, e^{\lambda_N}) \]
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratch work B: Derive exact ZOH discretization and the matrices \(\bar{A}, \bar{B}\) by integration</h4>
  <p>
    <strong>Theorem (closed-form solution for exactly discretizing the continuous system):</strong>
    Under the zero-order hold assumption, the continuous system \(h'(t) = A h(t) + B x(t)\) is exactly equivalent at sample time \(t_{k+1} = (k+1)\Delta\) to the discrete state recurrence:
  </p>
  \[ h_{k+1} = \bar{A} h_k + \bar{B} x_k \]
  <p>
    The discrete state transition and input matrices are:
  </p>
  \[ \bar{A} = \exp(\Delta A), \qquad \bar{B} = (\Delta A)^{-1}(\exp(\Delta A) - I) \cdot (\Delta B) = A^{-1}(\exp(\Delta A) - I) B \]
  <p>
    <strong>Algebraic proof (integrating the ODE step by step via integrating factor / variation of constants):</strong>
  </p>
  <p>
    This is a first-order linear ODE with a driving input \(B x(t)\) (nonhomogeneous). Just like multiplying a scalar ODE by \(e^{-at}\), multiply both sides on the left by the matrix integrating factor \(e^{-A t}\) (which commutes with \(A\) so \(e^{A t_1} e^{-A t_2} = e^{A(t_1 - t_2)}\)):
  </p>
  \[ e^{-A t} h'(t) - e^{-A t} A h(t) = e^{-A t} B x(t) \implies \frac{d}{dt}\left( e^{-A t} h(t) \right) = e^{-A t} B x(t) \]
  <p>
    Integrate both sides over the time interval \([k\Delta, (k+1)\Delta]\):
  </p>
  \[ \int_{k\Delta}^{(k+1)\Delta} \frac{d}{dt}\left( e^{-A t} h(t) \right) dt = \int_{k\Delta}^{(k+1)\Delta} e^{-A t} B x(t) \, dt \]
  <p>
    The left side becomes the difference between the values at the upper and lower limits: \(e^{-A(k+1)\Delta} h_{k+1} - e^{-A k\Delta} h_k\).
    On the right, the ZOH assumption gives constant \(x(t) \equiv x_k\) across the whole interval, so pull it and matrix \(B\) outside the integral:
  </p>
  \[ e^{-A(k+1)\Delta} h_{k+1} = e^{-A k\Delta} h_k + \left( \int_{k\Delta}^{(k+1)\Delta} e^{-A t} dt \right) B x_k \]
  <p>
    Multiply both sides on the left by \(e^{A(k+1)\Delta}\):
  </p>
  \[ h_{k+1} = e^{A(k+1)\Delta} e^{-A k\Delta} h_k + \left( \int_{k\Delta}^{(k+1)\Delta} e^{A((k+1)\Delta - t)} dt \right) B x_k \]
  <p>
    Simplify the first term: \(e^{A(k+1)\Delta} e^{-A k\Delta} = e^{\Delta A} = \bar{A}\).
    In the integral, substitute \(\tau = (k+1)\Delta - t\). Then \(d\tau = -dt\), \(t = k\Delta \implies \tau = \Delta\), and \(t = (k+1)\Delta \implies \tau = 0\):
  </p>
  \[ \int_{k\Delta}^{(k+1)\Delta} e^{A((k+1)\Delta - t)} dt = \int_{0}^{\Delta} e^{A \tau} d\tau \]
  <p>
    Use the definite integral of the matrix exponential (valid whenever \(A\) is invertible): \(\int_{0}^{\Delta} e^{A \tau} d\tau = A^{-1}(e^{\Delta A} - I)\). Plug it in to get:
  </p>
  \[ \bar{B} = \left( \int_{0}^{\Delta} e^{A \tau} d\tau \right) B = A^{-1}(\exp(\Delta A) - I) B \]
  <p>
    <strong>A simple hand calculation with small numbers: Walk through a diagonal damped system in \(N=2\) dimensions</strong>
  </p>
  <p>
    Pick a clean set of numbers and verify discretization and the state update by hand.
  </p>
  <p>
    Set the hidden state dimension to \(N = 2\). For stability, make the continuous evolution matrix \(A\) diagonal with strictly negative entries (negative definite, so old memory decays instead of exploding), with input vector \(B\):
  </p>
  \[ A = \begin{bmatrix} -1 & 0 \\ 0 & -2 \end{bmatrix}, \qquad B = \begin{bmatrix} 1 \\ 2 \end{bmatrix} \]
  <p>
    Let the sampling step size be \(\Delta = 0.5\).
  </p>
  <p>
    <strong>Step 1. Calculate the matrix product \(\Delta A\) and matrix exponential \(\bar{A}\).</strong>
  </p>
  \[ \Delta A = 0.5 \times \begin{bmatrix} -1 & 0 \\ 0 & -2 \end{bmatrix} = \begin{bmatrix} -0.5 & 0 \\ 0 & -1.0 \end{bmatrix} \]
  \[ \bar{A} = \exp(\Delta A) = \begin{bmatrix} e^{-0.5} & 0 \\ 0 & e^{-1.0} \end{bmatrix} \approx \begin{bmatrix} 0.6065 & 0 \\ 0 & 0.3679 \end{bmatrix} \]
  <p>
    <strong>Step 2. Calculate the discrete input matrix \(\bar{B}\).</strong>
    Since \(A\) is diagonal, solve the scalar integrals row by row:
  </p>
  \[ \bar{B}_1 = \frac{e^{-0.5} - 1}{-1} \times 1 = 1 - e^{-0.5} \approx 1 - 0.6065 = 0.3935 \]
  \[ \bar{B}_2 = \frac{e^{-1.0} - 1}{-2} \times 2 = 1 - e^{-1.0} \approx 1 - 0.3679 = 0.6321 \]
  \[ \bar{B} \approx \begin{bmatrix} 0.3935 \\ 0.6321 \end{bmatrix} \]
  <p>
    <strong>Step 3. Track how the state evolves.</strong>
    Start from a hidden state at rest, \(h_0 = [0, 0]^{\top}\). At step 1, feed in a unit impulse \(x_0 = 1\):
  </p>
  \[ h_1 = \bar{A} h_0 + \bar{B} x_0 = \begin{bmatrix} 0 \\ 0 \end{bmatrix} + \begin{bmatrix} 0.3935 \\ 0.6321 \end{bmatrix} \times 1 = \begin{bmatrix} 0.3935 \\ 0.6321 \end{bmatrix} \]
  <p>
    In step 2 there's no new input (\(x_1 = 0\)), so the system evolves on its own:
  </p>
  \[ h_2 = \bar{A} h_1 = \begin{bmatrix} 0.6065 \times 0.3935 \\ 0.3679 \times 0.6321 \end{bmatrix} \approx \begin{bmatrix} 0.2387 \\ 0.2325 \end{bmatrix} \]
  <p>
    Now the physical picture is clear. The diagonal entries of \(\bar{A}\), \(e^{\Delta A_i} \in (0, 1)\), are exactly the <strong>exponential forgetting factors for past information</strong>. Meanwhile, \(\bar{B}\) controls <strong>the gain on the current input as it enters the hidden state</strong>.
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratch work C: Mamba's selective SSM and input-dependent step size \(\Delta_t\)</h4>
  <p>
    In classic S4, the parameters \(A, B, C, \Delta\) are all <strong>fixed global constants</strong>. They don't depend on the input \(x_t\) (a linear time-invariant, or LTI, system).
    That creates a fundamental problem. Whether the current token is a minor function word like "the" or "of," or the key entity the context is about, the system forgets both at the same fixed rate.
  </p>
  <p>
    <strong>Mamba's algebraic change: Get the parameters by projecting the input</strong>
  </p>
  <p>
    Mamba drops time invariance. It derives \(B\), \(C\), and the key step size \(\Delta\) from linear projections of the current input \(x_t\) on the fly:
  </p>
  \[ B_t = W_B x_t, \qquad C_t = W_C x_t, \qquad \Delta_t = \mathrm{softplus}(W_{\Delta} x_t + b_{\Delta}) \]
  <p>
    Here \(\mathrm{softplus}(z) = \log(1 + e^z) \gt 0\) keeps the discrete step size strictly positive.
  </p>
  <p>
    <strong>Work out the limits on paper: How \(\Delta_t\) gates the dynamics</strong>
  </p>
  <p>
    Put the input-dependent step size \(\Delta_t\) back into the discrete recurrence \(h_t = \exp(\Delta_t A) h_{t-1} + \bar{B}_t x_t\). Look at two mathematical extremes:
  </p>
  <ul>
    <li>
      <strong>Limit 1: A stop word, padding token, or useless noise (the model sets \(\Delta_t \to 0\))</strong>
      <br />
      As \(\Delta_t \to 0\), the matrix exponential approaches the identity:
      \[ \bar{A}_t = \exp(\Delta_t A) \to \exp(0) = I \]
      The discrete input matrix approaches zero:
      \[ \bar{B}_t = A^{-1}(\exp(\Delta_t A) - I) B_t \approx \Delta_t B_t \to 0 \]
      Plug these into the state update:
      \[ h_t \approx I \cdot h_{t-1} + 0 \cdot x_t = h_{t-1} \]
      <strong>The state doesn't decay at all, and the new input is completely blocked.</strong> The system does a fast pass-through, keeping 100% of the useful memory from the previous step as-is.
    </li>
    <li>
      <strong>Limit 2: A major shift in meaning, a new paragraph, or a reset of a key concept (the model makes \(\Delta_t\) much larger, so \(\Delta_t \to +\infty\))</strong>
      <br />
      Since every diagonal entry (eigenvalue) of continuous matrix \(A\) is negative (\(A_{ii} \lt 0\)), as \(\Delta_t\) grows:
      \[ \bar{A}_t = \exp(\Delta_t A) \to 0 \]
      \[ \bar{B}_t = A^{-1}(0 - I) B_t = -A^{-1} B_t \]
      Plug these into the state update:
      \[ h_t \approx 0 \cdot h_{t-1} + \bar{B}_t x_t = \bar{B}_t x_t \]
      <strong>The old memory clears immediately (reset/forget).</strong> The hidden state now fully takes in the current key token.
    </li>
  </ul>
  <p>
    <strong>Compare the algebra with classic RNN gates:</strong>
    Think of the LSTM forget gate \(f_t \in (0, 1)\) and the GRU update gate \(z_t\).
    Mamba's \(\bar{A}_t = \exp(\Delta_t A)\) acts like a continuous adaptive forget gate derived straight from continuous control theory.
    More importantly, the nonlinear activation in a traditional RNN prevents the state recurrence from running in parallel, while Mamba has a <strong>purely linear time-varying dynamical system</strong> inside.
    Linear operators compose associatively, so modern GPUs can pair adjacent updates in a binary tree (a <strong>parallel associative scan</strong>) in SRAM, finishing a length-\(T\) sequence in \(O(\log T)\) parallel rounds.
  </p>
</section>
  </div>
</div>

<h3>5. Linear attention, Mamba-2/DeltaNet, sliding windows, and hybrid architectures</h3>
<p class="bridge">
  State space models aren't the only way to escape quadratic cost. You can rewrite attention with a linear kernel, unify SSMs with gated/delta-rule linear attention, restrict each token to a local window, or interleave fast linear layers with periodic global attention layers.
</p>
<p>
  <span class="t" data-tterm="Linear attention" data-d="Linear attention: Replace softmax's exponential similarity with a kernel. Matrix multiplication is associative, so you can compute K transpose times V first and make complexity linear in sequence length.">Linear attention</span>
  is more direct than an SSM. The softmax normalization term couples all positions, preventing us from reordering the matrix products.
  If you replace the similarity with a positive feature kernel
  \(\mathrm{sim}(q,k) = \phi(q)^{\top}\phi(k)\) (for example \(\phi(x) = \mathrm{elu}(x) + 1\)),
  associativity lets you compute \(\phi(K)^{\top}V\) first (where \(\mathbf{1}\) is the all-ones vector):
</p>
\[ \mathrm{Attn}(Q,K,V) = \frac{\phi(Q)\big(\phi(K)^{\top} V\big)}{\phi(Q)\big(\phi(K)^{\top}\mathbf{1}\big)} \]
<p>
  In autoregressive (causal) decoding, you simply maintain two running sums — a fixed-size matrix state \(S_t\) and normalizer vector \(z_t\):
</p>
\[ S_t = S_{t-1} + \phi(k_t)\,v_t^{\top}, \qquad z_t = z_{t-1} + \phi(k_t), \qquad y_t = \frac{\phi(q_t)^{\top} S_t}{\phi(q_t)^{\top} z_t} \]
<p>
  The size of \(S_t\) depends only on the head dimensions, <strong>regardless of sequence length</strong>.
  Time drops to \(O(T)\) and inference state stays constant. Katharopoulos et al. (<em>Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention</em>, ICML 2020, <em>arXiv:2006.16236</em>) showed this equivalence and reported up to 4000× speedup on very long sequences <em>against a naive softmax implementation</em> (not against FlashAttention).
  The trade-off is sharp: pure additive accumulation \(S_t = S_{t-1} + \phi(k_t)v_t^{\top}\) never forgets old key-value pairs, so distinct keys collide inside the fixed matrix and exact retrieval degrades.
</p>

<h4>5.1 Mamba-2 (SSD duality), gated recurrences, and DeltaNet</h4>
<p>
  From 2023 to 2026, SSMs and linear attention merged into one unified family of <strong>fast-weight linear recurrences</strong>:
</p>
<table class="tbl small">
  <thead><tr><th>Architecture</th><th>Core state update</th><th>Why it matters</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Mamba-2 / SSD</strong><br />Dao &amp; Gu, <em>arXiv:2405.21060</em>, 2024</td>
      <td>Restricts \(A_t = a_t I\) (one scalar decay per head), proving exact <strong>State Space Duality (SSD)</strong> with masked linear attention via semiseparable matrices</td>
      <td>Replaces custom scalar scans with chunkwise matrix multiplications that saturate GPU Tensor Cores (2–8× faster training than Mamba-1)</td>
    </tr>
    <tr>
      <td><strong>RWKV-6 / RetNet / GLA</strong><br />Peng et al. 2023; Sun et al. 2023; Yang et al. 2024</td>
      <td>Adds fixed exponential decay (RetNet) or data-dependent decay gates \(S_t = G_t \odot S_{t-1} + k_t v_t^{\top}\) (GLA, RWKV-6)</td>
      <td>Lets the recurrent matrix selectively forget stale context rather than overflowing like un-gated linear attention</td>
    </tr>
    <tr>
      <td><strong>DeltaNet, Gated DeltaNet &amp; RWKV-7</strong><br />Yang et al., <em>arXiv:2412.06464</em>, 2024; Peng et al., <em>arXiv:2503.14456</em>, 2025</td>
      <td>Online error-correcting overwrite (using transposed state \(S_t \in \mathbb{R}^{d_v \times d_k}\)): \(S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^{\top}) + \beta_t v_t k_t^{\top}\) (or RWKV-7's vector-gated generalized delta rule)</td>
      <td>Reads the old value stored at key \(k_t\), erases it, and writes the new value — sharply closing the associative-recall gap (used in Qwen3-Next and Kimi Linear)</td>
    </tr>
  </tbody>
</table>

<p>
  <span class="t" data-tterm="Sliding-window attention" data-d="Sliding window attention: Each position attends to only the previous W positions. The window bounds both attention compute and caching, so costs grow roughly linearly with sequence length.">Sliding-window attention</span>
  is another practical route. Each token only looks at the previous \(W\) positions.
  Mistral 7B combines GQA with sliding-window attention to bound inference cost (Jiang et al., <em>Mistral 7B</em>, <em>arXiv:2310.06825</em>, 2023).
  Information still travels across layers one hop at a time: layer \(l\) sees \(W\) tokens, so layer \(l+1\) sees up to \(2W\), growing the effective receptive field linearly with depth.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Linear attention</strong> replaces softmax similarity with a feature kernel \(\phi(q)^{\top}\phi(k)\) so the running state \(S_t\) updates in \(O(T)\) time with constant memory.</p>
  <p><strong>Sliding-window attention</strong> restricts each token to attend only to its previous \(W\) tokens, capping attention compute and KV cache per layer at \(O(W)\).</p>
</section>
<p>
  In plain words, linear and delta-rule recurrences compress the whole past into a fixed fast-weight matrix, while sliding-window attention keeps sharp focus on a recent neighborhood and passes older facts forward hop by hop.
</p>
<p>
  <strong>Hybrid architectures</strong> split sequence modeling cleanly into two jobs: <strong>(a) accumulation</strong> (tracking topics, tone, running code structure — handled cheaply by SSM or gated-linear layers) and <strong>(b) exact lookup</strong> (retrieving an exact identifier from 40K tokens back — handled by occasional global softmax attention layers).
  Because information propagates across layers, a single global attention layer every 4–8 blocks lets nearby linear layers reuse exact lookups.
  Jamba (Lieber et al., <em>Jamba: A Hybrid Transformer-Mamba Language Model</em>, <em>arXiv:2403.19887</em>, 2024) interleaves Transformer and Mamba layers (1:7 ratio) with MoE, fitting 256K context on a single 80 GB GPU.
  The layer-mixing ratio is a real workload hyperparameter: summarization leans toward accumulation, whereas contract or codebase lookup needs more global layers.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild · The 2024–2026 hybrid-architecture consensus</h4>
  <p>
    Between 2024 and 2026, frontier labs repeatedly scaled pure SSM and pure linear-attention models and hit the same practical wall: the <strong>associative recall gap</strong> (measured by Multi-Query Associative Recall, MQAR).
    Because a fixed-size recurrent state compresses the past lossily, pure linear models stumbled on exact verbatim lookup — such as copying an arbitrary order ID or key-value pair from 50 pages back — even when their overall perplexity matched Transformers.
    That ceiling drove a clear industry consensus toward <strong>hybrid stacks</strong>: AI21's <strong>Jamba</strong> (1:7 attention-to-Mamba), Zyphra's <strong>Zamba</strong> (shared global attention blocks interleaved with Mamba), NVIDIA's <strong>Nemotron-H</strong> (mostly Mamba-2 with ~8% attention layers), Tencent's <strong>Hunyuan-TurboS</strong> (Mamba-2 + Attention MoE, <em>arXiv:2505.15431</em>), <strong>MiniMax-01</strong> (linear Lightning Attention with periodic full softmax layers across 4M-token context), <strong>Qwen3-Next</strong> (3:1 Gated DeltaNet to Gated Attention), and Moonshot's <strong>Kimi Linear</strong> (3:1 Kimi Delta Attention to MLA, <em>arXiv:2510.26692</em>) all converged on mixing cheap recurrent layers with sparse global attention to recover exact recall at a fraction of the KV bill.
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Positional extrapolation: Why YaRN scales different frequency bands differently</h4>
  <p>
    <strong>When you actually need YaRN — and when it can mislead you.</strong> On short 1K–2K-token tasks, you won't need YaRN at all.
    But with open-source weights "trained on 4K and run straight at 128K," relative positions in the very long part of the sequence come from extrapolation.
    If an evaluation lands in that range, a lower score can come from positional encoding even if the model itself is just as capable.
    From a deployment point of view, scaling like YaRN leaves weight GB and per-token compute alone and changes only how quality drops with context length.
    You pay for one short fine-tuning run (about 0.1% of the tokens). Inference adds only a table of per-position scaling constants, with almost no change in tok/s.
    Below is the practical takeaway; the frequency-band rules follow right after.
  </p>
  <p>
    Start with three ideas in plain English. RoPE assigns each dimension a rotation frequency. High-frequency components rotate quickly (they see neighbors clearly).
    Low-frequency components rotate slowly (they sense long distances). Run directly past the training window and slow, low-frequency bands swing into unseen phase angles; compress all positions uniformly (Position Interpolation) and fast, high-frequency bands lose adjacent-token resolution. YaRN (Peng et al., <em>arXiv:2309.00071</em>, 2023) handles this
    <strong>by frequency band</strong>. It leaves high frequencies unscaled (preserving local precision), stretches low frequencies proportionally (covering long distances), and blends smoothly in between via a linear ramp (see Module 13 for the full worked derivation).
    In practice, with brief fine-tuning, Llama-2 goes from 4K context to 64K–128K with minimal perplexity increase. If your task already fits the training window, turn scaling off.
  </p>
</section>

<div class="acc" data-t="Deep dive: YaRN's NTK bands (which frequencies to scale and by how much)" data-badge="Advanced">
  <div class="acc-body">
    <p>
      For RoPE dimension pair \(i\), write its rotation frequency as \(\omega_i = \theta^{-2i/d}\) (\(\theta\) is often 10000 or 500000).
      Set wavelength \(\lambda_i = 2\pi/\omega_i\) and length ratio \(s = L'/L\) (target length divided by training length).
      Define relative coverage \(r_i = L/\lambda_i\) (how many full turns that dimension completed during training). YaRN splits the bands like this:
    </p>
    \[ r_i \lt \alpha \;\Rightarrow\; \text{full scale}, \qquad r_i \gt \beta \;\Rightarrow\; \text{no scale} \]
    <p>
      In the middle (\(\alpha \le r_i \le \beta\)), a <strong>piecewise linear ramp</strong> \(\gamma(r_i) = (r_i - \alpha)/(\beta - \alpha)\) interpolates smoothly between the two regimes (default \(\alpha = 1, \beta = 32\)).
      Here is the intuition: low-frequency dimensions with wavelengths longer than the training window (small \(r_i\)) never completed a full turn in training and need full interpolation when extending context, whereas high-frequency dimensions (large \(r_i\)) already saw countless turns and lose local precision if stretched.
      By comparison, pure position interpolation (PI) scales every frequency uniformly by \(1/s\), while <strong>NTK-aware</strong> (Neural Tangent Kernel) and Dynamic NTK scaling raise the base \(\theta\) so scaling shifts onto <strong>low frequencies</strong> while leaving the highest frequencies mostly untouched. YaRN's explicit three-band split plus attention temperature scaling (\(1/t\) logit factor) consistently outperforms both.
    </p>
  </div>
</div>

<h3>6. MLA: Low-rank KV compression and how it relates to MQA / GQA</h3>
<p class="bridge">
  Instead of replacing attention, Multi-head Latent Attention (MLA) keeps full attention intact and attacks Bill B directly — compressing the cached keys and values into a tiny shared latent vector.
</p>
<p>
  MQA / GQA let several Q heads share KV heads. The compression ratio is \(h / h_{kv}\).
  There's a hard upper limit: at the extreme, all heads share one KV group (\(h_{kv} = 1\)).
  Sharing does hurt quality, so GQA usually uses 4–8 groups.
</p>
<p>
  <span class="t" data-tterm="MLA" data-d="Multi-head Latent Attention: compresses K and V into one low-rank latent vector per token and caches only that vector plus a tiny shared RoPE key.">Multi-head Latent Attention (MLA)</span> attacks a different dimension: <strong>keep the full head count, compress the whole KV representation into a low-dimensional latent vector, cache only that vector, and project it back up when needed.</strong>
</p>
\[ c_t^{KV} = W^{DKV} h_t \]
\[ k_t^{C} = W^{UK}\, c_t^{KV}, \qquad v_t^{C} = W^{UV}\, c_t^{KV} \]
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definition</h4>
  <p><strong>Multi-head Latent Attention (MLA)</strong> is an attention variant that projects keys and values into one shared low-rank latent vector \(c_t^{KV}\) (plus a small decoupled RoPE key), slashing KV-cache VRAM without reducing head count.</p>
</section>
<p>
  Concretely, \(W^{DKV}\) compresses the \(d\)-dimensional hidden state into a \(d_c\)-dimensional latent vector, while \(W^{UK}\) and \(W^{UV}\) expand it back into per-head keys and values.
  Only \(c_t^{KV}\) gets cached, regardless of how many heads the layer has.
</p>
<p>
  But RoPE can't go straight into this low-rank path. Rotary positional encoding acts on K,
  and the positional term and low-rank compressed K don't allow the same absorption.
  So MLA also caches a tiny <strong>decoupled RoPE key</strong> \(k_t^{R}\). All heads share it, and it is only 64 dimensions per token in DeepSeek-V2/V3.
</p>
<p>
  MLA's neatest trick is at inference: each head's up-projection \(W_i^{UK}\) <strong>can be absorbed into its query projection \(W_i^{Q}\)</strong>,
  and \(W_i^{UV}\) <strong>can be absorbed into the output projection \(W^{O}\)</strong>.
  Decode never needs to materialize full K/V heads explicitly.
</p>
<p>
  Write the matrix shapes out for a single attention head \(i \in \{1,\dots,h\}\) and weight absorption stops looking like magic. Let \(d\) be the hidden dimension, \(d_h\) the per-head dimension, and \(d_c\) the latent dimension:
  head \(i\)'s query is \(q_i = W_i^{Q} h \in \mathbb{R}^{d_h}\) (with \(W_i^{Q}\) shaped \(d_h \times d\)), and its compressed key is \(k_i^{C} = W_i^{UK} c \in \mathbb{R}^{d_h}\) (with \(W_i^{UK}\) shaped \(d_h \times d_c\) and cached latent \(c \in \mathbb{R}^{d_c}\)).
  Head \(i\)'s content attention score is:
</p>
\[ q_i^{\top} k_i^{C} = (W_i^{Q} h)^{\top} (W_i^{UK} c) = h^{\top} (W_i^{Q\top} W_i^{UK}) c = \big(\underbrace{W_i^{UK\top} W_i^{Q}}_{W_i^{Q,\text{abs}} \in \mathbb{R}^{d_c \times d}} h\big)^{\top} c \]
<p>
  Because \(W_i^{Q,\text{abs}} = W_i^{UK\top} W_i^{Q}\) has shape \(d_c \times d\) and does not depend on the input, you <strong>multiply it offline once</strong>.
  During decode, each head simply projects \(h\) into \(\mathbb{R}^{d_c}\) via \(W_i^{Q,\text{abs}} h\) and dots directly against the cached \(c\), never materializing a full per-head key tensor.
  When you deploy it, you save massive KV bytes per layer (1.125 KiB/token per layer in DeepSeek-V2) at the cost of more complex kernels — a huge win at long context, though overkill for short 2K-token workloads (Section 10.1).
</p>
<p>
  At scale, the DeepSeek-V2 paper reports that compared with DeepSeek 67B,
  the KV cache fell <strong>93.3%</strong>, maximum generation throughput rose to <strong>5.76 times</strong>,
  and training costs fell 42.5% (combining MLA with DeepSeekMoE)
  (DeepSeek-AI, <em>DeepSeek-V2</em>, <em>arXiv:2405.04434</em>, 2024).
  DeepSeek-V3 kept MLA and DeepSeekMoE, reaching 671B total parameters / 37B active parameters
  (DeepSeek-AI, <em>DeepSeek-V3 Technical Report</em>, <em>arXiv:2412.19437</em>, Dec 2024).
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Work it out by hand: KV bytes per token (per layer and full model) for MHA, GQA, and MLA</h4>
  <p>
    Use DeepSeek-V2's published architecture configuration (\(L = 60\) layers):
  </p>
  <table class="tbl small">
    <thead><tr><th>Field</th><th>Value</th><th>Meaning</th></tr></thead>
    <tbody>
      <tr><td><code>num_hidden_layers</code></td><td>60</td><td>Total Transformer layers \(L\)</td></tr>
      <tr><td><code>num_attention_heads</code></td><td>128</td><td>Number of query heads \(H_q\)</td></tr>
      <tr><td><code>qk_nope_head_dim</code></td><td>128</td><td>Part of K in each head without position information</td></tr>
      <tr><td><code>qk_rope_head_dim</code></td><td>64</td><td>Dimension of the decoupled RoPE key (<strong>shared by all heads</strong>)</td></tr>
      <tr><td><code>v_head_dim</code></td><td>128</td><td>Dimension of V in each head</td></tr>
      <tr><td><code>kv_lora_rank</code></td><td>512</td><td>KV latent vector dimension \(d_c\)</td></tr>
    </tbody>
  </table>
  <p>Compare the <strong>per-layer</strong> elements cached per token across attention families (multiply by 2 bytes for fp16/bf16):</p>
  <table class="tbl small">
    <thead><tr><th>Setting (per layer)</th><th>Cached elements / token</th><th>Bytes / token / layer</th><th>Relative to MHA</th><th>Full 60-layer total at 128K</th></tr></thead>
    <tbody>
      <tr><td><strong>MHA baseline</strong> (\(H_{kv}=128\))</td><td>\(128 \times (128 + 64 + 128) = 40{,}960\)</td><td><strong>80 KiB</strong></td><td>1.00× (100%)</td><td>\(60 \times 10\text{ GiB} = \mathbf{600\text{ GiB}}\)</td></tr>
      <tr><td><strong>GQA-8</strong> (\(H_{kv}=8\))</td><td>\(8 \times 320 = 2{,}560\)</td><td><strong>5 KiB</strong></td><td>0.0625× (6.25%)</td><td>\(60 \times 640\text{ MiB} = \mathbf{37.5\text{ GiB}}\)</td></tr>
      <tr><td><strong>MQA</strong> (\(H_{kv}=1\))</td><td>\(1 \times 320 = 320\)</td><td><strong>0.625 KiB</strong></td><td>0.0078× (0.78%)</td><td>\(60 \times 80\text{ MiB} = \mathbf{4.69\text{ GiB}}\)</td></tr>
      <tr><td><strong>MLA</strong> (\(d_c=512, d_{\text{rope}}=64\))</td><td>\(512 + 64 = 576\)</td><td><strong>1.125 KiB</strong></td><td>0.0141× (1.41%)</td><td>\(60 \times 144\text{ MiB} = \mathbf{8.44\text{ GiB}}\)</td></tr>
    </tbody>
  </table>
  \[ \frac{80\ \text{KiB}}{1.125\ \text{KiB}} \approx 71\times, \qquad \frac{5\ \text{KiB}}{1.125\ \text{KiB}} \approx 4.4\times \]
  <p>
    <strong>Takeaway</strong>: always multiply per-layer KV bytes by layer count \(L\) when checking VRAM budgets.
    At 128K context across all 60 layers, MLA uses <strong>8.44 GiB</strong> — about 71× smaller than uncompressed MHA (600 GiB) and 4.4× smaller than GQA-8 (37.5 GiB), while preserving all 128 distinct attention heads.
    <em>GQA saves memory by sharing fewer KV heads; MLA compresses how many dimensions each layer stores.</em>
  </p>
</section>
<p>
  <strong>Orthogonal axis — trainable sparse attention:</strong> MLA compresses <em>what</em> each cached token stores, whereas trainable sparse attention cuts <em>which</em> stored positions a query reads on ultra-long contexts.
  <strong>DeepSeek NSA</strong> (<em>arXiv:2502.11089</em>, 2025) and <strong>Moonshot MoBA</strong> (<em>arXiv:2502.13189</em>, 2025) route queries dynamically to compressed, selected, and local blocks (Module 13), and <strong>DeepSeek-V3.2's DeepSeek Sparse Attention (DSA)</strong> (<em>arXiv:2512.02556</em>, 2025) pairs MLA directly with a lightweight indexer that routes each query to only the top-\(k\) relevant past tokens.
</p>

<h3>7. Beyond one-token-at-a-time autoregression: Multi-token prediction, diffusion LMs, and test-time memory</h3>
<p class="bridge">
  Every change so far modified how layers read past tokens while still generating one token at a time. The next frontier changes generation itself — predicting multiple future tokens at once, refining a whole block via diffusion, or updating neural memory weights on the fly at test time.
</p>
<p>
  The first six sections changed how attention and recurrence read context. This section changes <strong>what you predict</strong>, <strong>which order you generate in</strong>, and <strong>what counts as "state"</strong>.
</p>

<h4>7.1 Multi-token prediction (MTP)</h4>
<p>
  The traditional objective is "given the first \(t\) tokens, predict token \(t+1\)."
  <span class="t" data-tterm="Multi-token prediction" data-d="Multi-token prediction: Put n separate output heads on a shared backbone to predict the next n tokens at once. This improves sample efficiency and gives you a ready-made draft at inference.">Multi-token prediction</span>
  adds \(n\) separate output heads on top of a shared backbone to predict the next \(n\) tokens at the same time.
</p>
<p>
  <strong>Why it can improve quality</strong>: At each position the model has to predict the shape of a small stretch of the future as well as the next token.
  That forces it to learn longer-range planning. The paper reports that MTP helps induction heads develop and improves algorithmic reasoning.
</p>
<p>
  <strong>Why it can speed up inference</strong>: The \(n\) heads produce \(n\) candidate tokens in one forward pass.
  That's a ready-made draft you can plug directly into the speculative decoding from Module 08.
  The draft comes from the backbone's own heads, so there's no need to train a separate small draft model.
</p>
<p>
  The numbers (Gloeckle et al., <em>Better &amp; Faster Large Language Models via Multi-token Prediction</em>, <em>arXiv:2404.19737</em>, 2024): A 13B model solved <strong>12%</strong> more problems on HumanEval
  and <strong>17%</strong> more on MBPP. The 4-token prediction model ran inference up to <strong>3 times</strong> as fast,
  even with very large batches, and added <em>no</em> training time.
  DeepSeek-V3 also uses multi-token prediction as a training objective (<em>arXiv:2412.19437</em>, Dec 2024).
</p>
<p>
  One engineering detail that's easy to miss: MTP's gains <strong>grow with model size</strong> and may be too small to measure on small models.
  If it doesn't seem to help in a 1B experiment, that alone doesn't rule out the method.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild · DeepSeek-V3's MLA + MTP shockwave (Dec 2024 – Jan 2025)</h4>
  <p>
    When DeepSeek-V3's open weights dropped in late December 2024 — triggering an industry-wide shockwave across January 2025 alongside DeepSeek-R1 — the real surprise was not only how cheaply a 671B-parameter (37B active) model trained, but how cheaply it served live traffic.
    Two architectural choices from these sections worked in tandem: <strong>MLA</strong> shrank the per-token KV cache by over 90% relative to standard MHA so GPUs could pack far larger batches and longer contexts, while the <strong>Multi-Token Prediction (MTP)</strong> heads trained alongside the backbone doubled at inference time as built-in speculative-decoding draft predictors — delivering faster decode with no separate draft model to host.
    The release proved that architecture-level KV compression and native multi-token drafting can move serving economics by an order of magnitude without abandoning full attention.
  </p>
</section>

<h4>7.2 Diffusion language models</h4>
<p>
  <span class="t" data-tterm="Diffusion language model" data-d="Diffusion language model: Start by replacing the whole text with masks. Then unmask it iteratively. Each step can settle the tokens at several positions in parallel, without a strict left-to-right order.">Diffusion language models</span>
  change the <em>order</em> of generation.
  Autoregression goes strictly left to right, one token at a time, with each step depending on every previous token (the KV cache exists for that order).
  Masked diffusion (formalized in <strong>MDLM</strong>, Sahoo et al., <em>arXiv:2406.07524</em>, 2024) trains by masking each token independently with probability \(t \in (0, 1]\) and minimizing masked cross-entropy weighted by \(1/t\) — a clean variational upper bound on negative log-likelihood.
  At inference, generation starts from a fully masked block and iteratively unmasks the highest-confidence positions in parallel over a fixed number of denoising steps. <strong>LLaDA</strong> is an 8B model pretrained from scratch using this forward-masking / reverse-unmasking process
  (Nie et al., <em>Large Language Diffusion Models</em>, <em>arXiv:2502.09992</em>, 2025).
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Multi-token prediction (MTP)</strong> attaches \(n\) parallel output heads to one shared backbone to predict the next \(n\) tokens at once, boosting sample efficiency and supplying built-in speculative drafts.</p>
  <p><strong>Diffusion language model</strong> generates text by starting from masked tokens and iteratively unmasking multiple positions in parallel in any order, rather than strictly left to right.</p>
</section>
<p>
  Put simply, MTP keeps left-to-right generation while looking several tokens ahead, whereas masked diffusion edits the whole block at once like sharpening a blurry draft into focus.
</p>
<table class="tbl small">
  <thead><tr><th>Dimension</th><th>Autoregression (AR)</th><th>Masked diffusion (DLM)</th></tr></thead>
  <tbody>
    <tr><td>Generation order</td><td>Strictly left to right</td><td>Any order, with several positions settled in one step</td></tr>
    <tr><td>Generation steps</td><td>= output length</td><td>Can be tens of steps, independent of length</td></tr>
    <tr><td>Caching strategy</td><td>KV cache grows token by token</td><td>Block-diffusion designs can cache a settled prefix; full-sequence masks recompute each step.</td></tr>
    <tr><td>Best-fit tasks</td><td>Open-ended generation, conversation, streaming</td><td>Filling blanks, correcting errors, generation with global structure constraints</td></tr>
    <tr><td>Ecosystem maturity</td><td>Very high (serving stacks, speculative decoding, and prefix caching are all built around it)</td><td>Early days, with a serving stack still taking shape</td></tr>
  </tbody>
</table>
<p>
  The paper is clear about what it can do. LLaDA 8B is comparable to Llama-3-8B at in-context learning.
  After SFT, it's good at following instructions, including in multi-turn conversations.
  It even beats GPT-4o on tasks like completing a poem in reverse. The authors attribute this to diffusion models being free of
  autoregression's <em>reversal curse</em> (Nie et al., <em>arXiv:2502.09992</em>, 2025).
  Subsequent open releases pushed the paradigm further: <strong>LLaDA-1.5</strong> (<em>arXiv:2505.19223</em>, 2025) added variance-reduced preference optimization, and <strong>Dream 7B</strong> (Ye et al., <em>arXiv:2508.15487</em>, 2025) showed discrete diffusion models can initialize directly from pretrained autoregressive weights.
</p>
<p>
  The current limits are concrete too:
  <strong>①</strong> Each step needs a full forward pass over one block.
  The new cost is steps × sequence length, compared with just the generated length before.
  <strong>②</strong> The sequence has a fixed length, so even a short output pays the full cost up front.
  <strong>③</strong> Inference frameworks, KV reuse, speculative decoding, and prefix caching were all built for autoregression.
  Moving to diffusion takes more than changing a setting.
  <em>So take this section as an introduction to what diffusion language models can do. Autoregression still has its place.</em>
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild · Inception Labs Mercury and Google Gemini Diffusion break 1,000 tok/s (2025)</h4>
  <p>
    Until 2025, discrete diffusion language models were widely viewed as a research curiosity — clever in theory, but far behind autoregressive APIs in quality and tooling.
    That perception shifted when <strong>Inception Labs' Mercury</strong> (February 2025) and <strong>Google's Gemini Diffusion</strong> preview (May 2025) pushed commercial discrete diffusion models past <strong>1,000 tokens per second</strong> on code generation and editing — roughly an order of magnitude faster than comparable autoregressive models.
    By refining whole blocks of tokens in parallel over a handful of denoising steps rather than emitting one token per memory pass, they proved non-autoregressive decoding has crossed into production latency territory for code completion, structured edits, and rapid boilerplate generation.
  </p>
</section>

<h4>7.3 Neural memory at test time and latent world models: TTT, Titans, and JEPA</h4>
<p>
  Two further frontier directions challenge the premise that a sequence model must either cache every token or compress history into a linear vector:
</p>
<ul>
  <li>
    <strong>Test-Time Training (TTT) &amp; Titans (neural fast-weight memory):</strong>
    In an SSM or linear-attention layer, the hidden state is a linear vector or matrix updated by a fixed algebraic rule.
    <strong>TTT layers</strong> (Sun et al., <em>arXiv:2407.04620</em>, 2024) replace that vector with a tiny neural network whose weights \(W_t\) update via a step of self-supervised gradient descent on every incoming token: \(W_t = W_{t-1} - \eta \nabla \ell(W_{t-1}; x_t)\).
    Google's <strong>Titans</strong> (Behrouz et al., <em>arXiv:2501.00663</em>, 2025) extends this into a "surprise-gated" neural long-term memory paired with short-window attention: unexpected tokens produce larger gradients and are stored strongly, while predictable tokens barely alter memory.
  </li>
  <li>
    <strong>JEPA &amp; World Models (predicting latents, not raw pixels):</strong>
    Autoregressive video and multimodal models waste huge capacity predicting unpredictable pixel-level details (leaf flicker, camera grain).
    <strong>Joint-Embedding Predictive Architectures</strong> — I-JEPA and <strong>V-JEPA 2</strong> (Assran et al., <em>arXiv:2301.08243</em>, 2023; Assran, Bardes et al., <em>arXiv:2506.09985</em>, 2025) — mask out image or video regions and predict their abstract <em>encoder embeddings</em> rather than raw pixels, learning compact predictive world models of physics, motion, and robotic planning without pixel reconstruction.
  </li>
</ul>

<h3>8. Multimodality: The three-part architecture, contrastive learning, and training stages</h3>
<p class="bridge">
  When the input is an image, an audio waveform, or a video instead of text, the language model still expects a sequence of vectors. Multimodal architectures bridge that gap with three parts: a modality encoder, a projection layer, and the language model backbone.
</p>
<p>
  The previous sections worked within the language model. Multimodality asks a more basic question:
  When the input might be pixels or a sound wave, where does the token sequence come from?
</p>

<h4>8.1 The three-part architecture</h4>
<div class="flow">
  <div class="nd">Image / audio / video</div><div class="ar">→</div>
  <div class="nd">Encoder</div><div class="ar">→</div>
  <div class="nd">Projection layer</div><div class="ar">→</div>
  <div class="nd">Language model</div><div class="ar">→</div>
  <div class="nd">Text</div>
</div>
<p>
  The <strong>encoder</strong> turns pixels into a sequence of vectors (ViT-style patch embeddings).
  The <strong>projection layer</strong> maps them into the language model's embedding space (using an MLP or a set of learnable query tokens).
  The <strong>language model</strong> concatenates visual and text tokens into one sequence and runs autoregression on them together.
</p>
<p>
  Pay attention to that last step: <strong>The language model sees a sequence of vectors. It never sees the pixels directly.</strong>
  It has no way to "take another look." That fact shapes the entire discussion of hallucinations below.
</p>
<p>
  Production VLMs have also moved beyond fixed-crop LLaVA pipelines along two axes: <strong>dynamic-resolution vision encoders</strong> (such as NaViT and Qwen2.5-VL's 2D-RoPE ViT) process arbitrary aspect ratios without distorting fine print, while <strong>native early-fusion ("any-to-any")</strong> backbones interleave image, audio, and text tokens inside one unified Transformer trained end to end.
</p>
<table class="tbl small">
  <thead><tr><th>Modality</th><th>Typical encoder</th><th>Additional challenges</th></tr></thead>
  <tbody>
    <tr>
      <td>Image</td><td>ViT: split into a sequence of patches</td>
      <td>Higher resolution means more tokens. Needs tiling / pooling / dynamic resolution.</td>
    </tr>
    <tr>
      <td>Audio</td><td>Log-Mel spectrogram (time-by-frequency loudness map scaled to human pitch perception) → encoder</td>
      <td>Varying length, no natural boundaries, silence, and noise. Whisper uses a 30-second window and a multitask token sequence, trained on 680,000 hours of multilingual weakly supervised data.</td>
    </tr>
    <tr>
      <td>Video</td><td>Per-frame encoding + temporal aggregation</td>
      <td>Growth from both frame count and tokens per frame. Needs compression over time and a way to find the relevant segment.</td>
    </tr>
  </tbody>
</table>
<p>
  The Whisper paper reports that after training on 680,000 hours of multilingual, multitask weak supervision,
  the model's zero-shot transfer was competitive with fully supervised methods on several benchmarks
  and approached human accuracy and robustness
  (Radford et al., <em>Robust Speech Recognition via Large-Scale Weak Supervision</em>, <em>arXiv:2212.04356</em>, 2022).
</p>

<h4>8.2 CLIP-style contrastive learning: InfoNCE and an example you can work out by hand</h4>
<p>
  <span class="t" data-tterm="Contrastive learning" data-d="Contrastive learning: Instead of predicting labels, move matching pairs closer in embedding space and push mismatched pairs apart. CLIP uses it to align images and text in the same space.">Contrastive learning</span>
  has a simple goal. Take a batch of \(N\) (image, text) pairs.
  In the shared embedding space, pull image \(i\) toward its matching caption \(i\) and push it away from the other \(N-1\) captions.
</p>
\[ \mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(s_{ii}/\tau)}{\sum_{j=1}^{N}\exp(s_{ij}/\tau)} \]
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definition</h4>
  <p><strong>Contrastive learning</strong> trains encoders to map matching cross-modal pairs (such as an image and its caption) close together in a shared embedding space while pushing mismatched pairs apart.</p>
</section>
<p>
  In other words, instead of classifying every photo into a fixed list of 1,000 labels, contrastive training turns open-ended text captions themselves into the supervision signal.
  The formula above is the InfoNCE loss, which comes from contrastive predictive coding
  (van den Oord et al., <em>arXiv:1807.03748</em>, 2018).
  Here \(s_{ij} = \mathrm{sim}(z_i^{I}, z_j^{T})\) is the similarity between image \(i\) and text \(j\).
  The diagonal \(s_{ii}\) is the positive pair, and the other \(N-1\) entries are negatives.
  The temperature \(\tau\) controls how sharp the distribution is. Usually \(\mathrm{sim}\) is a dot product of normalized vectors (cosine similarity).
  CLIP runs the calculation symmetrically in both directions (image → text and text → image) and averages the two.
  After training on 400 million (image, text) pairs, it could use natural language to refer to visual concepts directly
  and match the original ResNet-50's ImageNet accuracy zero-shot
  (Radford et al., <em>CLIP</em>, <em>arXiv:2103.00020</em>, 2021).
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Work out a 2×2 InfoNCE example by hand</h4>
  <p>Let \(N = 2\) and \(\tau = 1\). The similarity matrix (images as rows, text as columns) is:</p>
  \[ S = \begin{pmatrix} 3.0 & 1.0 \\ 0.5 & 2.0 \end{pmatrix} \]
  <p><strong>Row 1</strong>: \(\exp(3.0) = 20.09\) and \(\exp(1.0) = 2.72\), totaling 22.81.</p>
  \[ p_{11} = \frac{20.09}{22.81} = 0.881, \qquad -\log p_{11} = 0.127 \]
  <p><strong>Row 2</strong>: \(\exp(0.5) = 1.649\) and \(\exp(2.0) = 7.389\), totaling 9.038.</p>
  \[ p_{22} = \frac{7.389}{9.038} = 0.818, \qquad -\log p_{22} = 0.201 \]
  <p>Take the average (image → text):</p>
  \[ \mathcal{L}_{\text{img}\to\text{text}} = \frac{0.127 + 0.201}{2} = 0.164 \]
  <p>
    Symmetric InfoNCE also adds the text → image direction. Column 1 has \(\exp(3.0) = 20.09\) and \(\exp(0.5) = 1.649\), totaling 21.739,
    with \(p = 0.924\) and \(-\log p = 0.079\). Column 2 has \(\exp(1.0) = 2.72\) and \(\exp(2.0) = 7.389\), totaling 10.109,
    with \(p = 0.731\) and \(-\log p = 0.313\). The average across both directions is \(\mathcal{L} = (0.127 + 0.201 + 0.079 + 0.313)/4 = 0.180\).
  </p>
  <p><strong>Three observations you can use right away:</strong></p>
  <p>
    <strong>① Loss is sensitive to how similar mismatched pairs are.</strong>
    Raise the top-right \(1.0\) to \(3.0\) and the denominator for row 1 becomes \(20.09 + 20.09 = 40.18\).
    The diagonal probability falls to \(0.5\) and loss jumps from 0.127 to 0.693. How hard the negatives are directly controls how strong the gradient is.
  </p>
  <p>
    <strong>② Lowering temperature \(\tau\) widens the differences between similarities.</strong>
    With \(\tau \lt 1\), the gap between \(3.0\) and \(1.0\) can grow to the gap between \(6.0\) and \(2.0\). The distribution gets sharper
    and the gradient concentrates on the hardest negatives. If \(\tau\) gets too large, the distribution approaches uniform and what you learn gets fuzzy.
  </p>
  <p>
    <strong>③ A larger batch gives you more negatives.</strong>
    In the formula, \(N\) determines both how many positives you have and how many negatives go with each positive.
    That's why methods like CLIP are so sensitive to batch size.
    A large batch gives you lots of hard negatives for free.
  </p>
</section>

<h4>8.3 Three training stages: Understanding an image and reasoning about it</h4>
<p>
  <strong>Stage 1: Align the modalities (alignment).</strong>
  Freeze the encoder and language model and <em>train only the projection layer</em> using standard autoregressive next-token cross-entropy on image-caption pairs (note: InfoNCE pretrained the CLIP vision encoder beforehand; Stage 1 trains the projector to speak the LLM's token language).
  The goal is to land visual tokens in an area of the embedding space the language model can understand.
  This stage is cheap and acts like finding a translation dictionary.
</p>
<p>
  <strong>Stage 2: Instruction fine-tuning.</strong>
  Unfreeze the projection layer and language model (sometimes the top of the encoder too) and train on multimodal instructions.
  LLaVA is an early example that made visual instruction tuning work.
  It used text-only GPT-4 to generate multimodal instruction-following data, then trained end to end.
  The paper reports a relative score of 85.1% against GPT-4 on a synthetic multimodal instruction set
  (Liu et al., <em>Visual Instruction Tuning</em>, <em>arXiv:2304.08485</em>, 2023).
  This step gives you an assistant. Stage 1 only gives you an encoder that can align with the language model.
</p>
<p>
  <strong>Stage 3: Preference alignment.</strong> Use human or model preferences for multimodal answers with a method like RLHF.
  This addresses how good the answer is. How accurately the model sees is a separate question, and the difference matters.
</p>
<p><strong>When evaluating, measure two things separately:</strong></p>
<p>
  <strong>Understanding the image (perception)</strong>: Object recognition, OCR, counting, spatial relationships, and attributes.
  Typical evaluations use yes/no or short answers. Because those are easy to guess,
  they need carefully designed probes. POPE uses polling-style questions to test whether the model describes objects that aren't in the image at all.
  The paper found serious object hallucinations across the leading LVLMs of the time.
  <em>Objects that appear often in visual instructions or co-occur with objects in the image are the easiest to hallucinate</em>
  (Li et al., <em>POPE</em>, <em>arXiv:2305.10355</em>, 2023).
  Here's what that means in practice. Mentioning an object in your prompt can itself trigger a hallucination.
</p>
<p>
  <strong>Being able to reason</strong>: Bring together subject knowledge, read charts, and work through several steps.
  MMMU tests this with 11.5K college-level questions across disciplines and 30 distinct image types, including charts, maps, sheet music, and chemical structures.
  The paper reports that even GPT-4V and Gemini Ultra, the strongest models at the time, scored only 56% and 59%
  (Yue et al., <em>MMMU</em>, <em>arXiv:2311.16502</em>, 2023).
</p>
<p>
  <strong>Why report them separately?</strong> A model might get OCR right (strong perception)
  but fall apart as soon as it has to do a multi-step calculation. Another might be good at guessing
  and get a decent score on four-option perception questions, then slip up when asked to describe the image freely.
  Both scores are real, but they <em>measure different things</em>.
</p>
<p>
  <strong>What to report</strong>: Spell out all four details. Was it zero-shot or few-shot?
  Could the model answer "I don't know"? What resolution and tiling strategy did you use? Did you call external tools such as OCR, retrieval, or code execution?
  Changing any one of these can shift the score by more than 10 points.
</p>

<h3>9. Architecture selection table: What each of the seven architecture families pays for</h3>
<p class="bridge">
  Putting all seven architecture families into one comparison table turns theory into an engineering choice: match your real bottleneck — VRAM, latency, or throughput — to the trade-off you can afford.
</p>
<p>
  The previous sections covered the principles one by one. This table puts them side by side so you can compare compute per token, KV bytes per token, exact long-range recall, and serving maturity at a glance.
</p>
<table class="tbl small">
  <thead><tr><th>Architecture family</th><th>Compute (per token / sequence)</th><th>KV bytes per token</th><th>Exact long-range recall</th><th>Serving stack maturity</th><th>When to choose it</th></tr></thead>
  <tbody>
    <tr>
      <td>Dense autoregression<br />(global attention + GQA)</td>
      <td>About \(2N\) FLOPs (\(N\) is the parameter count)</td>
      <td>\(2\,L\,h_{kv}\,d_h\,b\), or 128 KiB in the reference setup</td>
      <td>Strongest</td>
      <td>Highest: speculative decoding, prefix caching, and paging are all built around it</td>
      <td>Default when sequences are at most 32K and exact wording matters</td>
    </tr>
    <tr>
      <td>Sliding window + a few global layers</td>
      <td>Close to \(2N\), with attention down to \(O(TW)\)</td>
      <td>\(O(T)\) for global layers plus \(O(W)\) for window layers</td>
      <td>Good (global layers cover the gaps)</td>
      <td>High</td>
      <td>Contexts over 100K, a KV cache that fills VRAM, and no option to retrain</td>
    </tr>
    <tr>
      <td>Linear attention</td>
      <td>\(O(T)\), but with a bigger constant</td>
      <td>Fixed state, no KV cache</td>
      <td>Weak (the kernel is a lossy approximation)</td>
      <td>Medium</td>
      <td>Very long streaming inputs with little need for exact recall</td>
    </tr>
    <tr>
      <td>State space model (SSM)</td>
      <td>\(O(T)\), with a small constant for the recurrence</td>
      <td>Fixed state, no KV cache</td>
      <td>Weak (strong at accumulation, weak at lookup)</td>
      <td>Medium: needs a custom scan kernel</td>
      <td><em>Accumulation</em> tasks on long sequences like continuous signals, sensor readings, and audio</td>
    </tr>
    <tr>
      <td>MoE</td>
      <td>Depends on <strong>active</strong> parameters (typically 1/5 to 1/10 of the total)</td>
      <td>Same as a dense model with the same layers and attention heads (independent of expert count \(E\))</td>
      <td>Depends on the attention layers</td>
      <td>High: mainstream inference frameworks support it</td>
      <td>You have VRAM to spare and want to spend it on capacity rather than compute</td>
    </tr>
    <tr>
      <td>Diffusion language model</td>
      <td>Steps times sequence length (independent of generation length)</td>
      <td>Block-diffusion designs can cache a settled prefix; full-sequence masks recompute each step.</td>
      <td>Medium: bidirectional, with no reversal curse</td>
      <td>Low: the serving stack is still taking shape</td>
      <td>Fill in blanks, correct errors, or generate with global structure constraints</td>
    </tr>
    <tr>
      <td>Multimodal (VLM)</td>
      <td>Language model plus encoder (number of visual tokens times cost per token)</td>
      <td>Visual tokens go into KV too. More image detail costs more.</td>
      <td>Depends on the underlying language model</td>
      <td>High</td>
      <td>The input is pixels or a sound wave rather than text</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>KV bytes per token is the easiest column to overlook.</strong>
  Multiply it by context length and you get what limits your concurrency. Compute and KV are two separate bills:
  one tells you whether it can run, and the other tells you how many requests can run at once.
</p>

<h3>10. Work it out under one budget: One 24 GB card, 128K context, 4 concurrent sequences</h3>
<p>
  Here's a full walk-through of choosing an architecture. The constraints are hard: <strong>one 24 GB card, 128K context, 4 sequences served at once, and reasonable decode speed per sequence.</strong>
  Keep the 32-layer reference GQA model from Section 2 (\(L=32\), \(h_{kv}=8\), \(d_h=128\)) and start with fp16 KV.
  For general long-context mechanisms (windows, budgets, failure modes), see Module 13 (Long Context). Here we'll just work out which option fits.
</p>
<p><strong>Step 1. Calculate the KV budget.</strong> First subtract the weights and runtime overhead (allow ~3.6 GiB / 3.9 GB for int4 base weights and ~2.4 GiB for baseline runtime overhead):</p>
\[ 24 - 3.6 - 2.4 = 18 \qquad (\text{GiB}) \]
\[ \text{per-sequence} = \frac{18}{4} = 4.5 \qquad (\text{GiB}) \]
\[ \frac{4.5 \times 2^{30}}{131072} = 36 \qquad (\text{KiB/token across all 32 layers}) \]
<p><strong>Step 2. Test the candidates against the budget (all totals summed across \(L = 32\) layers).</strong></p>
<table class="tbl small">
  <thead><tr><th>Candidate (32-layer totals)</th><th>KV per token (all 32 layers)</th><th>One 128K sequence</th><th>Total for 4 concurrent sequences</th><th>Result</th></tr></thead>
  <tbody>
    <tr><td>GQA + fp16 KV</td><td>128 KiB</td><td>16 GiB</td><td>64 GiB</td><td><strong>No</strong> — ~3.6× the budget (~2.7× the whole card)</td></tr>
    <tr><td>GQA + int8 KV</td><td>64 KiB</td><td>8 GiB</td><td>32 GiB</td><td><strong>No</strong> — still over budget</td></tr>
    <tr><td>GQA + int4 KV</td><td>About 34 KiB (32 KiB payload + 2 KiB scales)</td><td>About 4.25 GiB</td><td>About 17 GiB</td><td><strong>Tight</strong> — barely fits, under 1 GiB headroom</td></tr>
    <tr><td>All sliding windows \(W=4096\)</td><td>Fixed per sequence: \(4096 \times 128\ \text{KiB}\)</td><td>512 MiB</td><td>2 GiB</td><td><strong>Fits</strong> — but long-range deps must hop across layers</td></tr>
    <tr><td>Hybrid: 8 global + 24 sliding-window layers</td><td>\(32\) KiB (global) + 384 MiB (window) per seq</td><td>4 GiB + 384 MiB (4.375 GiB)</td><td>17.5 GiB</td><td><strong>Tight</strong> — int8 KV halves it to 8.75 GiB (<strong>Fits</strong>)</td></tr>
    <tr><td>MLA (8B-scaled rank \(d_c=192, d_{\text{rope}}=64\), fp16)</td><td>\(32 \times 256 \times 2\text{ B} = 16\) KiB</td><td>2 GiB</td><td>8 GiB</td><td><strong>Fits</strong> — requires architecture change &amp; retraining (at DeepSeek-V2's \(d_c=512\): 36 KiB/tok → 18 GiB fp16, or 9 GiB int8)</td></tr>
  </tbody>
</table>
<p>
  <strong>Step 3. Calculate decode time and check whether it's usable.</strong> The number of bytes to read per step is
  \(B_w + B \cdot T \cdot M_{\text{kv}}\), still assuming 1.0 TB/s of bandwidth:
</p>
<p>
  fp16 KV: \(3.9\times10^{9} + 4 \times 131072 \times 131072 \approx 7.26\times10^{10}\) B → about 73 ms/step → about 55 tok/s across all 4 sequences<br />
  int4 KV: \(3.9\times10^{9} + 4 \times 131072 \times 34816 \approx 2.22\times10^{10}\) B → about 22 ms/step → about 180 tok/s across all 4 sequences
</p>
<p>
  <strong>This result matters more than the first one</strong>. At 128K and 4 concurrent sequences, KV traffic (69 GB / 64 GiB)
  is <strong>18 times</strong> int4 weight traffic (3.9 GB).
  <em>Quantizing just the weights barely helps when serving long contexts.</em> It's the same serving-bandwidth math from Modules 08 and 14 —
  everything connects right here.
</p>
<h4>10.1 What to choose under the same budget</h4>
<dl class="kv">
  <dt>Need 128K and can't retrain</dt><dd>The only viable option is "KV quantization + sliding windows/hybrid." Try int8 KV first (no model change). If that's still too big, use sliding windows. Keep global attention in about 1/4 of the layers, bringing attention compute down to about 1/4 too.</dd>
  <dt>Can retrain</dt><dd>MLA-style low-rank KV gives generous headroom at 128K: with an 8B-scaled rank (\(d_c=192, d_{\text{rope}}=64\)), 32 layers take 16 KiB/token — 8 GiB for 4 concurrent 128K sequences in fp16 (or 9 GiB even at DeepSeek-V2's \(d_c=512\) with int8 KV). You pay with extra projection parameters and more complex kernels.</dd>
  <dt>Actual length is only 8K</dt><dd>You can skip all of the above. At 8K, fp16 KV costs just 1 GiB per sequence. The default global attention plus GQA is the best fit. <strong>Don't switch architectures just because something is new</strong>.</dd>
  <dt>Need model capacity more than context length</dt><dd>MoE. The costs are completely different, as you'll see in Section 10.2.</dd>
</dl>

<h4>10.2 MoE: Compute and VRAM are separate costs</h4>
<p>MoE replaces the FFN with \(E\) experts and a router. Each token goes through only \(k\) of them, so there are two counts:</p>
\[ N_{\text{total}} = N_{\text{attn+emb}} + E\,N_{ffn} \]
\[ N_{\text{active}} = N_{\text{attn+emb}} + k\,N_{ffn} \]
<p>
  Plug in a standard 7B reference setup (\(N_{\text{attn+emb}} = 1.60\) B, \(N_{ffn} = 5.64\) B) and use \(E = 8\) and \(k = 2\):
</p>
\[ N_{\text{total}} = 1.60 + 8 \times 5.64 \approx 46.7 \ \text{B} \]
\[ N_{\text{active}} = 1.60 + 2 \times 5.64 \approx 12.9 \ \text{B} \]
<p>
  Here's how to read it. <strong>Compute per token is like a 12.9B dense model (about 1.8 times the original 7.2B model).
  VRAM has to hold 46.7B</strong>, or about 24.8 GB in int4 (including ~6% group-scale metadata). That won't fit on a 24 GB card, before you even count KV.
  <em>MoE buys model capacity with VRAM, so it makes the memory problem worse.</em>
</p>
<p>
  If you want to grow capacity and still fit the same card, use fewer, smaller experts.
  Set \(E = 4\), make each expert half the original FFN (so \(N_{ffn}' = 2.82\) B), and use \(k = 2\):
</p>
\[ N_{\text{total}} = 1.60 + 4 \times 2.82 \approx 12.9 \ \text{B}, \qquad N_{\text{active}} = 1.60 + 2 \times 2.82 \approx 7.24 \ \text{B} \]
<p>
  It takes about 6.9 GB in int4 (including ~6% group-scale metadata), so it fits, and compute per token stays the same. <strong>That's how to use MoE on a single card:
  get more total capacity for the same compute.</strong> It takes training from scratch or upcycling, so you make this choice during training. There is no deployment switch for it.
</p>

<div class="acc" data-t="Deep dive: Why MoE routing needs an auxiliary loss (aux loss and expert collapse)" data-badge="Advanced">
  <div class="acc-body">
    <p>
      <strong>Even if you never train an MoE from scratch, this explains why MoE routing can waste VRAM.</strong>
      Without an auxiliary loss, the router sends almost every token to a handful of experts (winner takes all). The rest just take up VRAM.
      Most of the parameters in \(N_{\text{total}}\) never get trained properly. In deployment, aux loss is only present during training
      and costs nothing at inference. But it decides how many parameters in the MoE weights you download are actually useful.
      For how MoE routing and expert parallelism work, see Module 12 (MoE).
      When is it a bad deal? On one GPU, pick a dense model as we worked out above, and you don't even need to know aux loss exists.
    </p>
    <p>
      In plain English, the router is a scorer that picks an expert for each token. The auxiliary loss is the "teacher" watching it,
      counting how many tokens go to each expert and making the router spread them evenly. A common form multiplies a load term by an importance term:
    </p>
    \[ \mathcal{L}_{\text{aux}} = \alpha\, E \sum_{i=1}^{E} f_i\, p_i \]
    <p>
      Here \(E\) is the number of experts and \(f_i\) is the fraction of tokens actually assigned to expert \(i\).
      \(p_i\) is the mean gating probability the router gives expert \(i\), and \(\alpha\) is often 0.01.
      Work it out for uniform top-1 routing (where \(\sum f_i = 1\)) with \(E = 8\): \(f_i = p_i = 1/8\),
      so \(\mathcal{L}_{\text{aux}} = 0.01\times8\times8\times(1/64) = 0.01\).
      If routing collapses to 1 expert, \(f_1 = p_1 = 1\) and the rest are 0.
      Then \(\mathcal{L}_{\text{aux}} = 0.01\times8\times1 = 0.08\), 8 times the uniform loss.
      The gradient pulls the router back. That's why it's called load balancing. (Modern large MoEs such as DeepSeek-V3 replace this penalty with dynamic per-expert routing biases that balance load without distorting language-modeling gradients — see Module 12.)
    </p>
  </div>
</div>

<h3>11. Multimodal token budgets and a 10-line InfoNCE sanity check</h3>
<p>
  Section 8.1 introduced the three-part VLM architecture. Here we turn it into concrete numbers: how many visual tokens an image or video injects into the KV cache, which parameters stay frozen in Stage 1, and a 10-line InfoNCE sanity check.
</p>
<p>
  Take 16×16 patches. Split the image into patches, then do a 2×2 patch merge
  (combine 4 neighboring patches into 1 token). The token count is the patch count divided by 4:
</p>
<table class="tbl small">
  <thead><tr><th>Input</th><th>Patches (16×16)</th><th>Tokens after 2×2 merging</th><th>Extra KV (at 128 KiB/token)</th></tr></thead>
  <tbody>
    <tr><td>224 × 224</td><td>196</td><td>49</td><td>6.1 MiB</td></tr>
    <tr><td>448 × 448</td><td>784</td><td>196</td><td>24.5 MiB</td></tr>
    <tr><td>1024 × 1024</td><td>4096</td><td>1024</td><td>128 MiB</td></tr>
    <tr><td>Video: 2 frames × 3840 × 2160</td><td>32400 per frame (240 × 135)</td><td>~16200 (16320 padded to 136 rows)</td><td>About 2.0 GiB</td></tr>
  </tbody>
</table>
<p>
  The last row is the most important number in this section. <strong>One second of 4K video (at 2 frames per second) uses about 2 GiB of KV</strong>,
  the same as about 83 images at 448×448. <em>Video in multimodal models costs more because it adds tokens, even if you use the same model.</em>
  You have three options: lower the resolution, lower the frame rate, or compress across time (combine several frames into one token). All three cost you detail.
</p>

<h4>11.1 Parameter split across the three parts</h4>
<dl class="kv">
  <dt>Encoder (300M–1B, frozen in Stage 1)</dt><dd>Turns pixels or a spectrogram into a sequence of vectors. Because it carries pretrained visual/audio features, freezing it in Stage 1 prevents a few hundred captioning updates from wrecking its representations.</dd>
  <dt>Projection layer (1M–100M, trained in Stage 1)</dt><dd>A two-layer MLP or a small set of learnable query tokens that translates encoder vectors into the LLM's embedding space. Usually <strong>under 1% of total parameters</strong> are trainable in Stage 1, keeping alignment cheap.</dd>
  <dt>Language model (1B–10B+, unfrozen in Stage 2)</dt><dd>Processes visual and text tokens together autoregressively. Because it only ever receives projected vectors, visual detail lost in the encoder or projector can never be recovered downstream.</dd>
</dl>

<h4>11.2 Contrastive learning loss: 10 lines of code and one sanity check</h4>
<p>We worked out symmetric InfoNCE by hand in Section 8.2 (writing \(s_{ij} = u_i \cdot v_j\) for normalized image embedding \(u_i\) and text embedding \(v_j\)). Here is a minimal 10-line PyTorch implementation:</p>
<pre><code>import torch, torch.nn.functional as F

def clip_infonce(img_emb, txt_emb, tau=1.0):
    u = F.normalize(img_emb, dim=-1)      # (N, d) unit image vectors
    v = F.normalize(txt_emb, dim=-1)      # (N, d) unit text vectors
    logits = (u @ v.T) / tau              # (N, N) similarity matrix S / tau
    labels = torch.arange(len(u), device=u.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_i2t + loss_t2i)</code></pre>
<p>
  <strong>A sanity check you can run right away</strong>: pass a batch of \(N = 8\) random unit vectors with \(\tau = 1\).
  The loss should be right around \(\ln 8 \approx 2.079\) (~2.08).
  Why? Random high-dimensional vectors have near-zero cosine similarity, so every logit is near 0 and softmax assigns uniform probability \(1/N\), giving \(-\ln(1/N) = \ln N\).
  <em>This one check catches three common bugs: forgetting to normalize, transposing the wrong way, and dividing by temperature in the wrong place.</em>
</p>
<p>
  <strong>Two engineering takeaways:</strong> ① <strong>Comparing InfoNCE loss across different batch sizes is meaningless</strong> because random baseline loss starts at \(\ln N\) (a larger \(N\) starts higher yet gives more hard negatives per step).
  ② \(\tau\) is a sensitive hyperparameter: changing \(\tau\) from 0.07 to 0.5 shrinks all similarity gaps by a factor of 7, flattening gradients; CLIP-style training typically uses \(\tau \in [0.01, 0.07]\).
</p>



<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Common mistakes</h4>
  <p>
    <strong>① Assuming linear attention beats softmax attention across the board.</strong>
    Linear attention trades precise content-based retrieval for a fixed-capacity state.
    When you need word-for-word copying (long-document Q&A, code completion, retrieval augmentation), pure linear models usually trail softmax attention at the same scale.
    That's why people use <em>hybrid</em> designs in practice and rarely use <em>pure linear attention</em>.
    If a pure linear architecture claims to win across the board, first look for what kind of global channel it kept.
  </p>
  <p>
    <strong>② Assuming a multimodal model really "sees."</strong>
    In the three-part architecture, the language model gets vectors from the encoder and projection layer. It never receives the pixels directly.
    It has no way to take another look. When the task needs a closer view, an exact count of tiny objects, or the fine print in a table,
    the model is more likely to give a fluent but wrong answer. That's object hallucination (Li et al., <em>arXiv:2305.10355</em>, 2023).
  </p>
  <p>
    <strong>③ Treating benchmark scores as general ability.</strong>
    The 56% / 59% on MMMU are accuracy scores on controlled benchmarks (~94% multiple-choice, ~6% open-ended) across disciplines.
    Replacing an expert is a different test. Random guessing still gives a ~24% floor across the mix,
    and the mix of question difficulties changes across versions. Be extra careful comparing scores between papers (Yue et al., <em>arXiv:2311.16502</em>, 2023).
  </p>
  <p>
    <strong>④ Assuming "no KV cache = less VRAM."</strong>
    SSMs do go without a KV cache, but the fixed-size state is <em>another kind</em> of lossy compression.
    Spending more VRAM can't bring back the exact long-range recall you've lost.
    MLA, on the other hand, has a KV cache and cuts the bytes per token by an order of magnitude.
    <strong>Ask two separate questions</strong>: Is there a cache? How big is it?
  </p>
  <p>
    <strong>⑤ Looking at the architecture and overlooking kernel maturity.</strong>
    An architecture that's \(O(T)\) on paper may be slower than softmax attention on a real GPU
    if its scan or chunkwise kernel hasn't had as much engineering work as FlashAttention. To see whether you can use a new architecture,
    start by measuring tokens/s for its kernel at your shape and batch size. The complexity class alone won't tell you.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>How to use this in a real project</h4>
  <p>
    <strong>Four questions to ask when choosing an architecture</strong>: How long is the sequence? Do you need word-for-word recall?
    Are there high-quality kernels and serving stacks you can use? Can your team maintain a custom kernel?
    For 8K–32K sequences on a mainstream inference framework, the default is usually still
    <em>GQA + global attention</em>. MLA, sliding windows, and hybrid architectures are worth considering when your sequences reach hundreds of thousands of tokens
    or the KV cache is running out of VRAM.
  </p>
  <p>
    <strong>How to control long-context costs in order of engineering effort</strong>:
    KV cache quantization → sliding windows / local attention → MLA / low-rank KV compression → hybrid or linear/SSM backbones.
    Only the first two avoid full retraining (and sliding windows work best when trained in); MLA and new sequence architectures require an architecture change and retraining or conversion.
    Start with KV quantization and prefix caching before rewriting the backbone.
  </p>
  <p>
    <strong>Do a capability check before using a multimodal model</strong>:
    Take 30 real images from your work and write five types of question for each one:
    object presence, counting, fine-print OCR, spatial relations, and multi-step reasoning.
    Record accuracy for each category before deciding whether to deploy.
    This 150-question check is more reliable than any leaderboard because it tests <em>your</em> data distribution.
  </p>
  <p>
    <strong>Spell out three things when reporting</strong>: context length, KV bytes per token (summed across all layers),
    and whether you used prefix caching. Those determine whether long context gives you a real capability or just a bill.
  </p>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Worked decision: short-context ticket triage (1.5K tokens) vs. long-context codebase assistant (128K tokens)</h4>
  <p>
    <strong>Measure sequence length first — it is the main input to any architecture switch.</strong>
    Suppose your team ships an internal pull-request and support-ticket classifier where each input averages \(T = 1{,}500\) tokens (a diff, an issue description, and a few policy rules).
  </p>
  <p>
    Plug \(T = 1{,}500\) into both bills from Section 2 (using the 32-layer Llama-3-8B GQA reference at 128 KiB/token):
    one layer's attention score matrix (\(h = 32\), fp16) takes \(32 \times 1500^{2} \times 2 = 1.44 \times 10^{8}\) B (~137 MiB / 144 MB),
    and KV cache takes \(1500 \times 128\ \text{KiB} = 187.5\) MiB per sequence — just <strong>5.86 GiB even at batch size 32</strong>.
    <strong>Neither Bill A nor Bill B is a bottleneck.</strong>
    Switching to an SSM, linear attention, or custom MLA backbone here gives zero practical relief while surrendering FlashAttention maturity and exact token lookup.
    Keep standard GQA + global attention, ship fast, and spend your effort on data quality and evaluation (Module 09).
  </p>
  <p>
    Now flip the workload: your team expands the product into a <strong>128K-token whole-repository assistant</strong> serving 4 concurrent sessions on one 24 GB GPU.
    Suddenly Bill B explodes to 64 GiB in fp16 KV (Section 10), and KV traffic swamps weight reads by 18×.
    <em>Now</em> the architecture ladder earns its keep: start with int8/int4 KV quantization and prefix caching; if concurrency or quality still hits the wall, move to a hybrid linear/SSM + periodic global attention stack (like Jamba, Nemotron-H, or Qwen3-Next) or an MLA-backed model (like DeepSeek-V3) that slashes KV per token without sacrificing exact identifier lookup.
  </p>
  <p>
    <strong>Bottom line</strong>: on short 1K–8K sequences, mature dense GQA Transformers win on simplicity, kernels, and exact recall. Save SSMs, hybrids, and MLA for the regime where KV capacity or quadratic prefill actually breaks your hardware budget.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">How do S4, Mamba-1, and Mamba-2 (SSD) progressively evolve state space models for language modeling?</p>
  <ul class="opts">
    <li>S4 stores an exact KV cache, Mamba-1 drops the cache for FFTs, and Mamba-2 replaces recurrence with full softmax</li>
    <li>S4 uses quadratic attention, Mamba-1 adds sliding windows, and Mamba-2 compresses KV heads via low-rank projection</li>
    <li data-ok>S4 uses fixed-kernel FFTs, Mamba-1 adds input-selective scans, and Mamba-2 unifies SSMs with Tensor-Core linear attention</li>
    <li>S4 trains only on audio, Mamba-1 adds text tokenizers, and Mamba-2 removes hidden state decay so exact recall is lossless</li>
  </ul>
  <p class="why">
    S4's time-invariant parameters allow parallel FFT convolution during training, but cannot selectively filter inputs.
    Mamba-1 makes \(B, C, \Delta\) input-dependent using a hardware-aware parallel scan in SRAM.
    Mamba-2 restricts \(A_t = a_t I\) per head to prove State Space Duality (SSD) with masked linear attention, enabling fast chunkwise Tensor-Core matrix multiplications.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">In Mamba's selective ZOH update \(h_t = \exp(\Delta_t A) h_{t-1} + \bar{B}_t x_t\) (with diagonal \(A_{ii} \lt 0\)), what happens when the model pushes the step size \(\Delta_t\) close to \(0\) versus making \(\Delta_t\) very large?</p>
  <ul class="opts">
    <li data-ok>Small \(\Delta_t\) preserves old state while blocking the new token; large \(\Delta_t\) erases old state and writes the new token</li>
    <li>Small \(\Delta_t\) erases old state and writes the new token; large \(\Delta_t\) freezes old state and blocks the new token</li>
    <li>Small \(\Delta_t\) doubles the state dimension \(N\); large \(\Delta_t\) shrinks \(N\) back to 1 to save inference SRAM</li>
    <li>Both small and large \(\Delta_t\) leave \(\bar{A}_t = I\) unchanged, affecting only the output projection matrix \(C_t\)</li>
  </ul>
  <p class="why">
    As \(\Delta_t \to 0\), \(\bar{A}_t = \exp(\Delta_t A) \to I\) and \(\bar{B}_t \approx \Delta_t B_t \to 0\), so \(h_t \approx h_{t-1}\) (ignoring noise/padding and keeping past memory).
    As \(\Delta_t \to +\infty\) with \(A_{ii} \lt 0\), \(\bar{A}_t \to 0\) and \(\bar{B}_t \to -A^{-1}B_t\), clearing old memory so the state loads the new key token.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">A 32-layer model uses MLA with latent rank \(d_c = 256\) and decoupled RoPE dimension \(d_{\text{rope}} = 64\), stored in fp16 (2 bytes per element). How much KV cache does it use per token across all 32 layers?</p>
  <ul class="opts">
    <li>0.625 KiB/token</li>
    <li>10 KiB/token</li>
    <li>40 KiB/token</li>
    <li data-ok>20 KiB/token</li>
  </ul>
  <p class="why">
    Each layer caches \(d_c + d_{\text{rope}} = 256 + 64 = 320\) elements \(\times 2\text{ B} = 640\text{ B} = 0.625\text{ KiB/token/layer}\).
    Multiplying across all \(L = 32\) layers gives \(32 \times 640\text{ B} = 20{,}480\text{ B} = 20\text{ KiB/token}\).
    (0.625 KiB forgets to multiply by 32 layers; 10 KiB forgets the 2 bytes per fp16 element; 40 KiB double-counts K and V, which MLA stores inside one shared latent vector.)
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Why did frontier labs between 2024 and 2026 converge on hybrid stacks (and delta-rule updates like DeltaNet) instead of pure un-gated linear attention?</p>
  <ul class="opts">
    <li>Pure linear attention still scales as \(O(T^2)\) during decode and requires more VRAM than standard MHA</li>
    <li data-ok>Additive states suffer key collisions and weak recall; delta-rule overwrites and periodic global layers restore lookup</li>
    <li>Pure linear attention cannot run causally during autoregressive generation, forcing models to decode whole blocks at once</li>
    <li>Pure linear attention requires a separate CLIP projection encoder before it can process standard BPE text tokens</li>
  </ul>
  <p class="why">
    Un-gated additive state \(S_t = S_{t-1} + \phi(k_t)v_t^{\top}\) never erases old entries, so distinct keys collide inside the fixed-size matrix and exact long-range lookup degrades (the associative recall gap).
    DeltaNet overwrites stale key-value bindings via error correction, and hybrid architectures (Jamba, Nemotron-H, MiniMax-01, Qwen3-Next) add periodic global softmax attention layers to recover verbatim recall cheaply.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">How do Multi-Token Prediction (MTP) and Masked Diffusion Language Models (such as LLaDA and Mercury) each break past standard one-token-at-a-time autoregression?</p>
  <ul class="opts">
    <li data-ok>MTP stays left-to-right with parallel speculative draft heads; masked diffusion unmasks blocks in any order</li>
    <li>MTP unmasks whole blocks in reverse order; masked diffusion stays strictly left-to-right using a growing KV cache</li>
    <li>Both MTP and masked diffusion drop all self-attention layers in favor of fixed-size state space recurrences</li>
    <li>Both MTP and masked diffusion guarantee zero extra prefill compute regardless of block size or denoising step count</li>
  </ul>
  <p class="why">
    MTP keeps autoregressive left-to-right generation while attaching \(n\) prediction heads to the shared backbone — improving planning during training and serving as zero-extra-model speculative drafts at inference (as in DeepSeek-V3).
    Masked diffusion starts from masked tokens and iteratively unmasks multiple positions in parallel over a fixed number of denoising steps, sidestepping the reversal curse and unlocking very high block-decoding throughput.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">A dense 10B backbone has \(N_{\text{attn+emb}} = 2.0\text{B}\) and \(N_{ffn} = 8.0\text{B}\). You convert it into an MoE with \(E = 6\) experts of half FFN size (\(4.0\text{B}\) each) and activate \(k = 2\) experts per token. What are \(N_{\text{total}}\) and \(N_{\text{active}}\)?</p>
  <ul class="opts">
    <li>50.0B total / 18.0B active</li>
    <li>24.0B total / 8.0B active</li>
    <li>26.0B total / 26.0B active</li>
    <li data-ok>26.0B total / 10.0B active</li>
  </ul>
  <p class="why">
    Plug into Section 10.2's equations: \(N_{\text{total}} = 2.0 + 6 \times 4.0 = 26.0\text{B}\) (determines VRAM footprint),
    and \(N_{\text{active}} = 2.0 + 2 \times 4.0 = 10.0\text{B}\) (determines FLOPs per token, matching the original 10B dense model while adding 2.6× total capacity).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">While debugging a three-part VLM, you replace every input image with an all-zero image and validation loss barely changes. What does that probe tell you, and which loss trains Stage 1 projection alignment?</p>
  <ul class="opts">
    <li>The vision encoder is too small; unfreeze it and train all three components jointly with InfoNCE contrastive loss</li>
    <li>The KV cache is overflowing; enable sliding-window attention so visual tokens stop crowding out text tokens</li>
    <li data-ok>The LLM is ignoring unaligned visual tokens; freeze encoder and LLM and train the projector with caption cross-entropy first</li>
    <li>The model has reached optimal visual perception; zero-image invariance proves it will not hallucinate objects on POPE</li>
  </ul>
  <p class="why">
    Replacing an image with zeros is a fast causal probe: if loss barely shifts, the language model is relying purely on text priors and ignoring the visual stream.
    In LLaVA-style three-part VLMs, CLIP pretrains the vision encoder with InfoNCE beforehand, whereas Stage 1 freezes both encoder and LLM and trains the projection layer with autoregressive next-token cross-entropy on image-caption pairs before Stage 2 instruction tuning.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 8</div>
  <p class="q">A team builds a customer-ticket classifier with average input length \(T = 1{,}500\) tokens on a single 24 GB GPU. What is the strongest engineering default?</p>
  <ul class="opts">
    <li>Pretrain a pure SSM from scratch so inference throughput hits 5× even on 1,500-token sequences</li>
    <li data-ok>Keep a mature dense GQA Transformer, because at 1.5K tokens neither prefill nor KV cache is a bottleneck</li>
    <li>Convert the model to MLA as a zero-retraining inference toggle to save VRAM before measuring baseline latency</li>
    <li>Switch to a masked diffusion LM immediately so the entire 1,500-token prompt is decoded in a single step</li>
  </ul>
  <p class="why">
    At \(T = 1{,}500\), fp16 KV cache for a 32-layer GQA-8 model is only ~187.5 MiB per sequence (~5.9 GiB at batch 32), nowhere near the 128K bottleneck.
    MLA is not a zero-retraining toggle, and switching to a custom SSM or diffusion stack at 1.5K tokens trades away FlashAttention kernel maturity and exact recall for savings you do not need.
  </p>
</div>
`

});
