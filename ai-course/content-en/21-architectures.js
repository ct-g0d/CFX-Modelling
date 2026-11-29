/* content-en/21-architectures.js — Frontier Architectures and Multimodality: Beyond Attention */

COURSE.registerEn({

  id: "m21",

  title: "Frontier Architectures",

  tags: ["Advanced", "Frontier", "Multimodality"],

  body: String.raw`
<p class="lead">
  Attention has been the most successful inductive bias of the past decade, but it comes with two bills: the <strong>square</strong> of sequence length
  and a <strong>KV cache</strong> that grows linearly with context. This module walks through attempts to go beyond attention:
  state space models, linear attention, sliding windows and hybrid architectures, and MLA's low-rank KV compression.
  Then we'll look at the same question in a different setting. When a model can also <em>see images, hear audio, and watch video</em>,
  what does "sequence" mean?
</p>

<h3>1. Ask why you'd switch architectures before looking at the new equations</h3>
<p>
  A new architecture only makes sense once you know what's holding the old one back: the context is too long, the KV cache is too big, throughput is too low, or the input goes beyond plain text.
  Map out your task's input shape, target output, sequence length, and latency budget first. If those stay the same, swapping in a more cutting-edge name usually gives you little you can verify.
</p>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>A simple decision table for choosing an architecture</h4>
  <table class="tbl small">
    <thead><tr><th>What you see</th><th>What to try</th><th>Comparison to keep</th></tr></thead>
    <tbody>
      <tr><td>VRAM for long sequences blows up with (T^2)</td><td>Sparse attention, linear attention, or state space models</td><td>Quality and throughput with the same data and context length</td></tr>
      <tr><td>The KV cache is the main cost</td><td>KV compression, such as MQA / GQA / MLA</td><td>Regression tests for long-context retrieval and multi-turn conversations</td></tr>
      <tr><td>The input includes images, audio, or tables</td><td>A multimodal encoder and a projection layer</td><td>A text-only baseline and cross-modal alignment errors</td></tr>
      <tr><td>The task only uses short sequences</td><td>Stick with a mature dense Transformer to start</td><td>Cost, interpretability, and maintainability of the simpler model</td></tr>
    </tbody>
  </table>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Start here if you're new</h4>
  <p>
    <strong>Quick analogy</strong>: Soft attention is like rereading an entire book before you say each sentence.
    A state space model is like keeping notes in a notebook of fixed thickness as you read. The notebook stays the same size,
    so you read at the same speed no matter how long the book is. But you might forget "that number on line 4 of page 37."<br />
    <strong>The intuition to build here</strong>: Linear complexity comes at a price.
    You trade "precise retrieval by content" for "fixed-capacity memory."
    This whole module is about where that trade-off hits its limits and how hybrid architectures can make up for it.<br />
    <strong>By the end, you can answer</strong>: Why does Mamba have high throughput but lose accuracy on exact recall over long contexts?
    What does MLA actually cache, and how does it relate to GQA? Does a multimodal model "see" the image or read a description of it?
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
  <strong>From the previous section</strong>: Section 0 asked why you might want to change architectures.
  <strong>One new thing here</strong>: Split attention's cost into two bills, one for prefill compute and one for decode VRAM.
  <strong>How to read this</strong>: Remember which bill makes long context expensive. Each new architecture below tackles one of the bills.
</p>
<p>Start by splitting the bill. This builds on module 03 (where \(O(T^2)\) comes from) and module 08 (the KV cache and decode bottleneck).</p>
<p>
  <strong>Bill A: \(O(T^2)\) in prefill.</strong> The attention score matrix has \(T \times T\) elements.
  Use \(B = 1\), \(h = 32\), \(T = 32768\), and fp16 (2 bytes):
</p>
\[ 32 \times 32768^{2} \times 2 \ \text{B} \approx 6.9 \times 10^{10} \ \text{B} \approx 68.7 \ \text{GB} \]
<p>
  That's the space it takes to <em>materialize</em> one score matrix in a naive implementation. FlashAttention skips materializing it,
  but still does \(T^2\) <strong>multiplications</strong>. The savings are in VRAM. The FLOPs are still there.
</p>
<p>
  <strong>Bill B: The KV cache during decode.</strong> Here's how many bytes you need to cache per token:
</p>
\[ M_{\text{kv}} = 2 \cdot L \cdot h_{kv} \cdot d_h \cdot b \quad (\text{bytes per token}) \]
<p>
  Use \(L = 32\), \(h_{kv} = 8\), \(d_h = 128\), and \(b = 2\) (the specs for Llama-3-8B with GQA):
</p>
\[ M_{\text{kv}} = 2 \times 32 \times 8 \times 128 \times 2 = 131072 \ \text{B} = 128 \ \text{KiB} \]
<p>
  That's 128 KiB/token. With a 128K context, \(128\ \text{KiB} \times 131072 = 16\ \text{GiB}\).
  <strong>One sequence eats two-thirds of a 24 GB card</strong> before you even count the weights.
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
      <td>Linear attention</td><td>A (\(O(T^2) \to O(T)\))</td>
      <td>Replace softmax with a kernel and use associativity to compute \(K^{\top}V\) first</td>
      <td>Less expressive, with fixed state capacity</td>
    </tr>
    <tr>
      <td>State space model</td><td>A (\(O(T)\))</td>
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
  <strong>From the previous section</strong>: You know the bottleneck comes from looking back at the whole history at each step.
  <strong>One new thing here</strong>: Try a different mechanism. Pack the history into a fixed-size state and carry it forward without looking it up.
  <strong>How to read this</strong>: Take the recurrence \(h_t = A h_{t-1} + B x_t\) as given for now. How discrete \(\bar A, \bar B\) come from a continuous system can wait for a second pass.
</p>
<p>
  The structured state space model (S4) comes from linear systems in control theory. Its continuous form is
  (<a href="https://arxiv.org/abs/2111.00396" target="_blank" rel="noopener">Efficiently Modeling Long Sequences with Structured State Spaces</a>, arXiv:2111.00396):
</p>
\[ x'(t) = A\,x(t) + B\,u(t), \qquad y(t) = C\,x(t) + D\,u(t) \]
<p>Discretize it and you get about as ordinary a recurrence as you can imagine (we drop the bars that mark discretization below):</p>
\[ h_t = A\,h_{t-1} + B\,x_t, \qquad y_t = C\,h_t \]
<p>
  That's the whole
  <span class="t" data-tterm="State Space Model" data-d="State space model: Updates a fixed-size hidden state h recurrently to compress the entire history. The update is linear, so complexity grows linearly with sequence length.">state space model</span>
  in a nutshell: <strong>a fixed-size hidden state \(h_t \in \mathbb{R}^{N}\) that stays the same size however many tokens you read.</strong>
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why complexity is linear and why you can't parallelize it directly</h4>
  <p>
    Each step does one matrix-vector product with a structured \(N \times N\) matrix (diagonal or low-rank in practice, since a dense matrix-vector product is \(O(N^2)\)) and one \(N \times 1\) addition. Both are \(O(N)\).
    With sequence length \(T\), the total is \(O(NT)\). Compare that with the \(O(T^2)\) attention score matrix.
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
    fully parallel during training. Another key S4 contribution is how it initializes \(A\) (with a structure like HiPPO),
    so the state can actually remember long-range information before it decays exponentially.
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
    \(h_t\) holds only \(N\) numbers. No matter how long the history, it has to fit into those \(N\) numbers.
    It handles <em>cumulative</em> information well (a count, a trend, a topic).
    It's worse at <em>indexed</em> information (did this identifier appear 40K tokens ago, and what was its value?).
    That's an unavoidable capacity limit even with good engineering. Sections 3 and 6 come back to this.
  </p>
</section>
<p>
  The numbers in the Mamba paper are worth remembering. Inference throughput is about <strong>5 times</strong> that of a similarly sized Transformer.
  It scales linearly with sequence length and can keep improving on million-token sequences.
  On language modeling, Mamba-3B beats the same-sized Transformer and matches one twice its size
  (<a href="https://arxiv.org/abs/2312.00752" target="_blank" rel="noopener">Mamba: Linear-Time Sequence Modeling with Selective State Spaces</a>, arXiv:2312.00752).
</p>

<h3>4. 5 Charles's scratch work: From continuous SSMs and ZOH discretization to Mamba's selectivity</h3>
<p>
  Some math scratch work for Charles: Transformer attention is essentially "static retrieval over the full history" (quadratic complexity).
  Modern state space models (SSMs such as S4 and Mamba) are rooted in classical control theory and differential dynamical systems. They use a first-order linear differential equation to compress an unlimited history into a fixed-size hidden state.
  To run a continuous dynamical system on a digital computer, you need to <strong>integrate the continuous equation</strong> and <strong>discretize it with a zero-order hold (ZOH)</strong>.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>The results first: Discretization and selectivity (expand the derivation below)</h4>
  <p>
    These are the only two theorem results you need to take away. The expandable section below has the full proof by variation of constants, the \(N=2\) hand calculation, and the analysis of extreme step sizes:
  </p>
  <p>
    <strong>Start with the 1D Further-Maths version (1-minute intuition)</strong>: treat \(A, B\) as plain numbers (\(a &lt; 0\)), and the equation is a standard first-order linear ODE \(h'(t) = a h(t) + b x_k\).
    Integrating over one step \(\Delta\) gives \(h_{k+1} = e^{a\Delta} h_k + \frac{e^{a\Delta}-1}{a} b x_k\) — old memory decays exponentially by \(e^{a\Delta}\), and the new token is weighted by the shaded area under the decay curve (try the interactive figure below). The matrix formula right below is literally this same 1D equation applied to \(N\) memory channels at once.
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
    Remember the shape: \(\Delta_t > 0\) is a scalar gate. Near 0, it passes the state through (remember). When it gets much larger, it clears the old state (forget).
    The expandable section works through the two limits.
  </p>
</section>

<div class="acc" data-t="Deep dive: From continuous SSMs and ZOH discretization to Mamba's selectivity" data-badge="Advanced">
  <div class="acc-body">
    <p>
      <strong>Take crossfade as an example. Use a Mamba-style recurrence for streaming audio, and add attention when comparing timbre across segments. You can use this as a rule of thumb for future projects.</strong>
      Here's why for each case. When you process audio one frame at a time, an SSM holds a fixed \(O(N)\) numbers in its hidden state, regardless of how long playback has been running.
      Memory stays constant and decode throughput is about 5 times that of a same-sized Transformer (see the paper's numbers in section 2). That's a good fit for a player's frame-by-frame streaming path.
      But comparing timbre across crossfade segments (does second 3 of A match second 40 of B?) takes <em>indexed recall</em>.
      A lossy state will smooth away those details, so you need a hybrid architecture with global attention layers (see sections 3 and 8).
      There's a cost to flag up front. Selectivity breaks time invariance, so S4's FFT trick for parallel training stops working.
      Training needs a hardware-aware parallel scan kernel that keeps state in SRAM. If you can't write or tune that kind of kernel, use an existing hybrid implementation and skip building your own.
      Below are the full derivations using continuous integration, matrix exponentials, and variation of constants, plus the \(N=2\) hand calculation and the limits of \(\Delta_t\). You can skip them on a first read.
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
    Let the sampling interval be \(\Delta > 0\), the discrete sample times be \(t_k = k \Delta\), and the corresponding discrete input be \(x_k = x(k \Delta)\).
    Zero-order hold assumes the input stays constant in the continuous interval \(k\Delta \le t < (k+1)\Delta\) between neighboring sample times:
  </p>
  \[ x(t) \equiv x_k, \qquad \forall t: k\Delta \le t < (k+1)\Delta \]
  <p>
    <strong>Definition 3 (matrix exponential):</strong>
    For any square matrix \(M \in \mathbb{R}^{N \times N}\), the absolutely convergent Peano series (a Taylor series) defines its matrix exponential:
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
    <strong>Algebraic proof (Charles's scratch work on integrating an ordinary differential equation by variation of constants):</strong>
  </p>
  <p>
    This is a first-order linear nonhomogeneous ordinary differential equation. Multiply both sides on the left by the integrating factor \(e^{-A t}\):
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
    Use the definite integral of the matrix exponential: \(\int_{0}^{\Delta} e^{A \tau} d\tau = A^{-1}(e^{\Delta A} - I)\). Plug it in to get:
  </p>
  \[ \bar{B} = \left( \int_{0}^{\Delta} e^{A \tau} d\tau \right) B = A^{-1}(\exp(\Delta A) - I) B \]
  <p>
    <strong>A simple hand calculation with small numbers: Walk through a diagonal damped system in \(N=2\) dimensions</strong>
  </p>
  <p>
    Pick a clean set of numbers and use scratch paper to verify discretization and the state update yourself.
  </p>
  <p>
    Set the hidden state dimension to \(N = 2\). For stability, make the continuous evolution matrix \(A\) negative definite and diagonal, with input vector \(B\):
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
    Here \(\mathrm{softplus}(z) = \log(1 + e^z) > 0\) keeps the discrete step size strictly positive.
  </p>
  <p>
    <strong>Work out the limits on paper: How \(\Delta_t\) gates the dynamics</strong>
  </p>
  <p>
    Put the input-dependent step size \(\Delta_t\) back into the discrete recurrence \(h_t = \exp(\Delta_t A) h_{t-1} + \bar{B}_t x_t\). On scratch paper, look at two mathematical extremes:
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
      Since all eigenvalues of continuous matrix \(A\) are negative (\(A_{ii} < 0\)), as \(\Delta_t\) grows:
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
    Operators compose associatively, so modern GPUs can use a <strong>hardware-aware parallel associative scan</strong> in SRAM to train in parallel with an \(O(\log T)\) time span.
  </p>
</section>
  </div>
</div>

<div class="viz" data-viz="ssm"></div>

<h3>5. Linear attention, sliding windows, and hybrid architectures</h3>
<p class="bridge">
  <strong>From the previous section</strong>: You've seen how an SSM squeezes the history into a fixed-size state.
  <strong>One new thing here</strong>: Other ways to reach the same goal: make attention linear, look only at a window, or mix the two approaches.
  <strong>How to read this</strong>: For each approach, remember one sentence about what it gives up and what it gets back. You can skip deriving every formula.
</p>
<p>
  <span class="t" data-tterm="Linear attention" data-d="Linear attention: Replace softmax's exponential similarity with a kernel. Matrix multiplication is associative, so you can compute K transpose times V first and make complexity linear in sequence length.">Linear attention</span>
  is more direct than an SSM. The softmax normalization term couples all the positions, which keeps you from reordering the multiplications.
  If you replace the similarity with the kernel
  \(\mathrm{sim}(q,k) = \phi(q)^{\top}\phi(k)\) (\(\phi\) is positive, for example \(\mathrm{elu}(\cdot) + 1\)),
  you can move the normalization outside:
</p>
\[ \mathrm{Attn}(Q,K,V) = \frac{\phi(Q)\big(\phi(K)^{\top} V\big)}{\phi(Q)\big(\phi(K)^{\top}\mathbf{1}\big)} \]
<p>
  The size of the intermediate \(\phi(K)^{\top}V\) only depends on the feature dimensions, <strong>regardless of sequence length</strong>.
  Time drops to \(O(T)\) and state stays a constant size. Katharopoulos et al. (ICML 2020) used this rewrite to go
  from \(O(N^2)\) to \(O(N)\), noted that it's equivalent to an RNN,
  and reported up to 4000× speedup for autoregressive prediction on very long sequences. That's the best case
  <em>against a naive softmax attention implementation</em>. It doesn't describe end-to-end speedups in general
  (<a href="https://arxiv.org/abs/2006.16236" target="_blank" rel="noopener">Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention</a>, arXiv:2006.16236).
</p>
<p>
  The trade-off is just as clear. The kernel is a <strong>lossy approximation</strong> of softmax, so the model's retrieval accuracy drops.
  That's why hybrid designs are what actually saw large-scale adoption after 2024, while purely linear ones didn't.
</p>
<p>
  <span class="t" data-tterm="Sliding-window attention" data-d="Sliding window attention: Each position attends to only the previous W positions. The window bounds both attention compute and caching, so costs grow roughly linearly with sequence length.">Sliding window attention</span>
  is another very practical approach. Each token only looks at the previous \(W\) positions.
  Mistral 7B uses both GQA and sliding window attention. The paper describes it as
  "handling sequences of arbitrary length with a reduced inference cost"
  (<a href="https://arxiv.org/abs/2310.06825" target="_blank" rel="noopener">Mistral 7B</a>, arXiv:2310.06825).
  That leaves long-range dependencies unresolved and bets that information can travel across layers one hop at a time.
  Layer \(l\) can only see a window of \(W\), but layer \(l+1\) can already see the information layer \(l\) collected.
  That makes the receptive field grow linearly with depth.
</p>
<p>
  <strong>Hybrid architectures</strong> stitch the two approaches together. Most layers use cheap operators to accumulate information,
  with a global attention layer every few layers to look things up. Jamba is a full example: it interleaves Transformer and Mamba layers
  and adds MoE to some layers. The paper says the whole setup fits on one 80 GB GPU
  and still gets strong results with 256K context
  (<a href="https://arxiv.org/abs/2403.19887" target="_blank" rel="noopener">Jamba: A Hybrid Transformer-Mamba Language Model</a>, arXiv:2403.19887).
</p>
<p>
  Here's an engineering rule you can reuse: <strong>Global attention layers provide exact retrieval. Cheap layers provide high throughput.</strong>
  The design choice goes beyond whether to use attention. Decide how many layers to put between global attention layers.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Positional extrapolation: Why YaRN scales different frequency bands differently</h4>
  <p>
    <strong>Take crossfade as an example. At just one or two thousand frames, you usually won't need YaRN. But you should know when it can mislead you.</strong>
    With open-source weights "trained on 4K and run straight at 128K," relative positions in the very long part of the sequence come from extrapolation.
    If a later evaluation lands in that range, a lower score can come from positional encoding even if the model itself is just as capable.
    From a deployment point of view, scaling like YaRN leaves weight GB and per-token compute alone and changes only how quality drops with context length.
    You pay for one short fine-tuning run (about 0.1% of the tokens). Inference adds only a table of per-position scaling constants, with almost no change in tok/s.
    Below is what you can use right away. The derivation is folded away.
  </p>
  <p>
    Start with three ideas in plain English. RoPE assigns each dimension a rotation frequency. High-frequency components rotate quickly (they see neighbors clearly).
    Low-frequency components rotate slowly (they sense long distances). Stretch the position indices directly and all frequencies rotate through more turns than they saw in training.
    The fine-grained high-frequency scale breaks first. YaRN (Peng et al.,
    <a href="https://arxiv.org/abs/2309.00071" target="_blank" rel="noopener">arXiv:2309.00071</a>) handles this
    <strong>by frequency band</strong>. It barely scales high frequencies (to preserve local precision), stretches low frequencies proportionally (to cover long distances), and transitions smoothly in between.
    In practice, with brief fine-tuning, Llama-2 goes from 4K context to 64K–128K and perplexity goes up by only a fraction of a point.
    Almost all the cost is in fine-tuning, with little at inference. When is it a bad deal? If your task already fits the training window, scaling is pure overhead. Turn it off.
  </p>
</section>

<div class="acc" data-t="Deep dive: YaRN's NTK bands (which frequencies to scale and by how much)" data-badge="Advanced">
  <div class="acc-body">
    <p>
      For RoPE dimension pair \(i\), write its rotation frequency as \(\omega_i = \theta^{-2i/d}\) (\(\theta\) is often 10000 or 500000).
      Set wavelength \(\lambda_i = 2\pi/\omega_i\) and length ratio \(r = L'/L\) (target length divided by training length).
      Define relative coverage \(\gamma_i = L/\lambda_i\). YaRN splits the bands like this:
    </p>
    \[ \gamma_i < \alpha \;\Rightarrow\; \text{full scale}, \qquad \gamma_i > \beta \;\Rightarrow\; \text{no scale} \]
    <p>
      In the middle, cosine annealing gives a smooth transition. The paper defaults to \(\alpha = 1\) and \(\beta = 32\).
      Here's the intuition. Low-frequency dimensions with wavelengths much longer than the training length (small \(\gamma_i\)) never even completed a turn in training. They need full scaling when you extend the context.
      High-frequency dimensions (large \(\gamma_i\)) have short wavelengths and have already seen countless turns. Touching them only breaks local precision.
      Dynamic NTK and pure position interpolation (PI) are special cases of this function (scaling only high frequencies and scaling every frequency uniformly, respectively).
      That's why YaRN consistently beats them on long-context leaderboards. It only pays where it has to.
    </p>
  </div>
</div>

<h3>6. MLA: Low-rank KV compression and how it relates to MQA / GQA</h3>
<p class="bridge">
  <strong>From the previous section</strong>: You've seen linear attention, sliding windows, and hybrid architectures.
  <strong>One new thing here</strong>: Keep attention itself and shrink what it has to cache. That's MLA.
  <strong>How to read this</strong>: Focus on KV bytes per token. Put MHA / GQA / MLA in one table and the difference is clear.
</p>
<p>
  MQA / GQA let several Q heads share KV heads. The compression ratio is \(h / h_{kv}\).
  There's a hard upper limit: at the extreme, all heads share one KV group (\(h_{kv} = 1\)).
  Sharing does hurt quality, so GQA usually uses 4–8 groups.
</p>
<p>
  MLA (Multi-head Latent Attention) changes a different dimension: <strong>Keep the number of heads, compress the whole KV representation into a low-dimensional latent vector, cache only that vector, and project it back up when needed.</strong>
</p>
\[ c_t^{KV} = W^{DKV} h_t \]
\[ k_t^{C} = W^{UK}\, c_t^{KV}, \qquad v_t^{C} = W^{UV}\, c_t^{KV} \]
<p>
  Here \(W^{DKV}\) compresses the \(d\)-dimensional hidden state into a \(d_c\)-dimensional latent space.
  \(W^{UK}\) and \(W^{UV}\) project it back up to K/V for the individual heads.
  Only \(c_t^{KV}\) gets cached, regardless of the number of heads.
</p>
<p>
  But RoPE can't go straight into this low-rank path. Rotary positional encoding acts on K,
  and the positional term and low-rank compressed K don't allow the same absorption.
  So MLA also caches a tiny <strong>decoupled RoPE key</strong> \(k_t^{R}\). All heads share it, and it's only a few dozen dimensions per token.
</p>
<p>
  MLA's neatest trick is at inference: \(W^{UK}\) <strong>can be absorbed into \(W^{Q}\)</strong>,
  and \(W^{UV}\) <strong>can be absorbed into \(W^{O}\)</strong>.
  Decode never needs to build full K/V heads explicitly, and the matrix shapes don't have to change.
  That's how MLA saves VRAM without much slowdown. It rewrites the work into existing projections so it doesn't have to do it later.
</p>
<p>
  For short-sequence tasks like crossfade, you don't have to work through the shapes by hand right now. Write them out and absorption stops looking like magic. Let \(d\) be the hidden dimension, \(h\) the head count, \(d_h\) the per-head dimension, and \(d_c\) the latent dimension:
  The query is \(q = W^{Q}h\), with \(W^{Q}\) shaped \((h d_h) \times d\).
  The compressed key is \(k^{C} = W^{UK}c\), with \(W^{UK}\) shaped \((h d_h) \times d_c\). The cached \(c\) has only \(d_c\) dimensions.
  The attention score is \(q^{\top}k^{C} = h^{\top}(W^{Q\top}W^{UK})c\).
  The term in parentheses, \((W^{Q\top}W^{UK})\), is \(d \times d_c\) and independent of the input. You can <strong>multiply it offline</strong> and save it as the new
  \(W^{Q,\text{abs}}\). During decode, just take the dot product of \(W^{Q,\text{abs}}h\) and the cached \(c\),
  without ever building a full \((h d_h)\)-dimensional K head. That's literally what "\(W^{UK}\) is absorbed into \(W^{Q}\)" means:
  one matrix multiplication moves from online to offline. When you deploy it, you save KV bytes (1.125 KiB/token)
  at the cost of more complex code. For sequences of just a few thousand tokens, that's a bad trade (see section 8).
</p>
<p>
  At scale, the DeepSeek-V2 paper reports that compared with DeepSeek 67B,
  the KV cache fell <strong>93.3%</strong>, maximum generation throughput rose to <strong>5.76 times</strong>,
  and training costs fell 42.5%
  (<a href="https://arxiv.org/abs/2405.04434" target="_blank" rel="noopener">DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model</a>, arXiv:2405.04434).
  DeepSeek-V3 kept MLA and DeepSeekMoE, reaching 671B total parameters / 37B active parameters
  (<a href="https://arxiv.org/abs/2412.19437" target="_blank" rel="noopener">DeepSeek-V3 Technical Report</a>, arXiv:2412.19437).
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Work it out by hand: KV bytes per token for MHA, GQA, and MLA</h4>
  <p>
    Use DeepSeek-V2's public <code>config.json</code> (checked field by field against the model repository on Hugging Face):
  </p>
  <table class="tbl small">
    <thead><tr><th>Field</th><th>Value</th><th>Meaning</th></tr></thead>
    <tbody>
      <tr><td><code>num_attention_heads</code></td><td>128</td><td>Number of attention heads</td></tr>
      <tr><td><code>qk_nope_head_dim</code></td><td>128</td><td>Part of K in each head without position information</td></tr>
      <tr><td><code>qk_rope_head_dim</code></td><td>64</td><td>Dimension of the decoupled RoPE key (<strong>shared by all heads</strong>)</td></tr>
      <tr><td><code>v_head_dim</code></td><td>128</td><td>Dimension of V in each head</td></tr>
      <tr><td><code>kv_lora_rank</code></td><td>512</td><td>KV latent vector dimension \(d_c\)</td></tr>
    </tbody>
  </table>
<table class="tbl">
  <thead><tr><th>Setting</th><th>MHA baseline</th><th>Grouped GQA</th><th>Single-head MQA</th></tr></thead>
  <tbody>
    <tr><td>Query heads \(H_q\)</td><td>128</td><td>128</td><td>128</td></tr>
    <tr><td>KV heads \(H_{kv}\)</td><td>128</td><td>8</td><td>1</td></tr>
    <tr><td>KV VRAM multiplier</td><td>1.0x (100%)</td><td>0.0625x (6.25%)</td><td>0.0078x (0.78%)</td></tr>
  </tbody>
</table>
  <p>That gives the <strong>number of elements</strong> to cache per token (multiply by 2 bytes for fp16/bf16):</p>
  <p>
    <strong>MHA baseline (128 KV heads)</strong>: \(128 \times (128 + 64 + 128) = 40960\) elements → <strong>80 KiB/token</strong><br />
    <strong>GQA (assuming 8 KV heads)</strong>: \(8 \times 320 = 2560\) elements → <strong>5 KiB/token</strong><br />
    <strong>MLA</strong>: \(d_c + d_{\text{rope}} = 512 + 64 = 576\) elements → <strong>1.125 KiB/token</strong>
  </p>
  \[ \frac{80\ \text{KiB}}{1.125\ \text{KiB}} \approx 71\times, \qquad \frac{5\ \text{KiB}}{1.125\ \text{KiB}} \approx 4.4\times \]
  <p>Now apply that to 128K context (131072 tokens):</p>
  <p>
    MLA: \(1.125\ \text{KiB} \times 131072 \approx 144\ \text{MiB}\)<br />
    GQA: \(5\ \text{KiB} \times 131072 \approx 640\ \text{MiB}\)<br />
    MHA baseline: \(80\ \text{KiB} \times 131072 \approx 10\ \text{GiB}\)
  </p>
  <p>
    <strong>Takeaway</strong>: MLA uses about two orders of magnitude less than fully uncompressed MHA
    and is still about 4.4 times smaller than the already lean GQA.
    That's why the extra implementation complexity pays off.
    <em>These factors come from different changes. GQA uses fewer KV heads. MLA reduces how many dimensions each head needs.</em>
  </p>
</section>

<h3>7. Beyond one-token-at-a-time autoregression: Multi-token prediction and diffusion language models</h3>
<p class="bridge">
  <strong>From the previous section</strong>: So far, the changes have all been about how to compute attention.
  <strong>One new thing here</strong>: Change generation itself. Predict several tokens at once, or stop generating strictly from left to right.
  <strong>How to read this</strong>: This section is furthest out on the frontier and least tied to the main thread. Just remember that several paths can draft in parallel.
</p>
<p>
  The first four sections changed how attention is computed. This one changes <strong>what you predict</strong> and <strong>which order you generate in</strong>.
</p>

<h4>5.1 Multi-token prediction (MTP)</h4>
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
  That's a ready-made draft you can plug directly into the speculative decoding from module 08.
  The draft comes from the backbone's own heads, so there's no need to train a separate small draft model.
</p>
<p>
  The numbers (Gloeckle et al., 2024): A 13B model solved <strong>12%</strong> more problems on HumanEval
  and <strong>17%</strong> more on MBPP. The 4-token prediction model ran inference up to <strong>3 times</strong> as fast,
  even with very large batches, and added <em>no</em> training time
  (<a href="https://arxiv.org/abs/2404.19737" target="_blank" rel="noopener">Better &amp; Faster Large Language Models via Multi-token Prediction</a>, arXiv:2404.19737).
  DeepSeek-V3 also uses multi-token prediction as a training objective
  (<a href="https://arxiv.org/abs/2412.19437" target="_blank" rel="noopener">DeepSeek-V3 Technical Report</a>, arXiv:2412.19437).
</p>
<p>
  One engineering detail that's easy to miss: MTP's gains <strong>grow with model size</strong> and may be too small to measure on small models.
  If it doesn't seem to help in a 1B experiment, that alone doesn't rule out the method.
</p>

<h4>5.2 Diffusion language models</h4>
<p>
  <span class="t" data-tterm="Diffusion language model" data-d="Diffusion language model: Start by replacing the whole text with masks. Then unmask it iteratively. Each step can settle the tokens at several positions in parallel, without a strict left-to-right order.">Diffusion language models</span>
  change the <em>order</em> of generation.
  Autoregression goes strictly left to right, one token at a time, with each step depending on every previous token (the KV cache exists for that order).
  Masked diffusion starts by replacing the whole text with masks,
  then unmasks it iteratively. At each step, the model looks at the current partially masked sequence, predicts the masked tokens,
  and commits to some of them. LLaDA is an 8B model pretrained from scratch using this "forward masking / reverse generation" process
  (<a href="https://arxiv.org/abs/2502.09992" target="_blank" rel="noopener">Large Language Diffusion Models</a>, arXiv:2502.09992).
</p>
<table class="tbl small">
  <thead><tr><th>Dimension</th><th>Autoregression (AR)</th><th>Masked diffusion (DLM)</th></tr></thead>
  <tbody>
    <tr><td>Generation order</td><td>Strictly left to right</td><td>Any order, with several positions settled in one step</td></tr>
    <tr><td>Generation steps</td><td>= output length</td><td>Can be tens of steps, independent of length</td></tr>
    <tr><td>Caching strategy</td><td>KV cache grows token by token</td><td>Can still cache a settled prefix. Each block takes repeated forward passes.</td></tr>
    <tr><td>Best-fit tasks</td><td>Open-ended generation, conversation, streaming</td><td>Filling blanks, correcting errors, generation with global structure constraints</td></tr>
    <tr><td>Ecosystem maturity</td><td>Very high (serving stacks, speculative decoding, and prefix caching are all built around it)</td><td>Early days, with a serving stack still taking shape</td></tr>
  </tbody>
</table>
<p>
  The paper is clear about what it can do. LLaDA 8B is comparable to LLaMA3 8B at in-context learning.
  After SFT, it's good at following instructions, including in multi-turn conversations.
  It even beats GPT-4o on tasks like completing a poem in reverse. The authors attribute this to diffusion models being free of
  autoregression's <em>reversal curse</em> (same paper, arXiv:2502.09992).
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

<h3>8. Multimodality: The three-part architecture, contrastive learning, and training stages</h3>
<p class="bridge">
  <strong>From the previous section</strong>: The earlier sections changed the language model's own backbone.
  <strong>One new thing here</strong>: Let the model read images and text together. That's multimodality.
  <strong>How to read this</strong>: Start with the three parts: encoder + projection layer + language model. Come back to training stages and evaluation details on a second pass.
</p>
<p>
  The first five sections worked within the language model. Multimodality asks a more basic question:
  When the input might be pixels or a sound wave, where does the token sequence come from?
</p>

<h4>6.1 The three-part architecture</h4>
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
<table class="tbl small">
  <thead><tr><th>Modality</th><th>Typical encoder</th><th>Additional challenges</th></tr></thead>
  <tbody>
    <tr>
      <td>Image</td><td>ViT: split into a sequence of patches</td>
      <td>Higher resolution means more tokens. Needs tiling / pooling / dynamic resolution.</td>
    </tr>
    <tr>
      <td>Audio</td><td>Log-Mel spectrogram → encoder</td>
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
  (<a href="https://arxiv.org/abs/2212.04356" target="_blank" rel="noopener">Robust Speech Recognition via Large-Scale Weak Supervision</a>, arXiv:2212.04356).
</p>

<h4>6.2 CLIP-style contrastive learning: InfoNCE and an example you can work out by hand</h4>
<p>
  <span class="t" data-tterm="Contrastive learning" data-d="Contrastive learning: Instead of predicting labels, move matching pairs closer in embedding space and push mismatched pairs apart. CLIP uses it to align images and text in the same space.">Contrastive learning</span>
  has a simple goal. Take a batch of \(N\) (image, text) pairs.
  In the shared embedding space, make image \(i\) closest to text \(i\) and far from the other \(N-1\) texts.
</p>
\[ \mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(s_{ii}/\tau)}{\sum_{j=1}^{N}\exp(s_{ij}/\tau)} \]
<p>
  That's the InfoNCE loss, which comes from contrastive predictive coding
  (<a href="https://arxiv.org/abs/1807.03748" target="_blank" rel="noopener">Representation Learning with Contrastive Predictive Coding</a>, arXiv:1807.03748).
  Here \(s_{ij} = \mathrm{sim}(z_i^{I}, z_j^{T})\) is the similarity between image \(i\) and text \(j\).
  The diagonal \(s_{ii}\) is the positive pair, and the other \(N-1\) entries are negatives.
  The temperature \(\tau\) controls how sharp the distribution is. Usually \(\mathrm{sim}\) is a dot product of normalized vectors (cosine similarity).
  CLIP runs the calculation symmetrically in both directions (image → text and text → image) and averages the two.
  After training on 400 million (image, text) pairs, it could use natural language to refer to visual concepts directly
  and match the original ResNet-50's ImageNet accuracy zero-shot
  (<a href="https://arxiv.org/abs/2103.00020" target="_blank" rel="noopener">Learning Transferable Visual Models From Natural Language Supervision</a>, arXiv:2103.00020).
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
    with \(p = 0.731\) and \(-\log p = 0.314\). The average across both directions is \(\mathcal{L} = (0.127 + 0.201 + 0.079 + 0.314)/4 \approx 0.180\).
  </p>
  <p><strong>Three observations you can use right away:</strong></p>
  <p>
    <strong>① Loss is sensitive to how similar mismatched pairs are.</strong>
    Raise the top-right \(1.0\) to \(3.0\) and the denominator for row 1 becomes \(20.09 + 20.09 = 40.18\).
    The diagonal probability falls to \(0.5\) and loss jumps from 0.127 to 0.693. How hard the negatives are directly controls how strong the gradient is.
  </p>
  <p>
    <strong>② Lowering temperature \(\tau\) widens the differences between similarities.</strong>
    With \(\tau < 1\), the gap between \(3.0\) and \(1.0\) can grow to the gap between \(6.0\) and \(2.0\). The distribution gets sharper
    and the gradient concentrates on the hardest negatives. If \(\tau\) gets too large, the distribution approaches uniform and what you learn gets fuzzy.
  </p>
  <p>
    <strong>③ A larger batch gives you more negatives.</strong>
    In the formula, \(N\) determines both how many positives you have and how many negatives go with each positive.
    That's why methods like CLIP are so sensitive to batch size.
    A large batch gives you lots of hard negatives for free.
  </p>
</section>

<h4>6.3 Three training stages: Understanding an image and reasoning about it</h4>
<p>
  <strong>Stage 1: Align the modalities (alignment).</strong>
  Freeze the encoder and language model and <em>train only the projection layer</em>.
  The goal is to land visual tokens in an area of the embedding space the language model can understand.
  This stage is cheap and can use simple description pairs. It's essentially finding a translation dictionary.
</p>
<p>
  <strong>Stage 2: Instruction fine-tuning.</strong>
  Unfreeze the projection layer and language model (sometimes the top of the encoder too) and train on multimodal instructions.
  LLaVA is an early example that made visual instruction tuning work.
  It used text-only GPT-4 to generate multimodal instruction-following data, then trained end to end.
  The paper reports a relative score of 85.1% against GPT-4 on a synthetic multimodal instruction set
  (<a href="https://arxiv.org/abs/2304.08485" target="_blank" rel="noopener">Visual Instruction Tuning</a>, arXiv:2304.08485).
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
  (<a href="https://arxiv.org/abs/2305.10355" target="_blank" rel="noopener">Evaluating Object Hallucination in Large Vision-Language Models</a>, arXiv:2305.10355).
  Here's what that means in practice. Mentioning an object in your prompt can itself trigger a hallucination.
</p>
<p>
  <strong>Being able to reason</strong>: Bring together subject knowledge, read charts, and work through several steps.
  MMMU tests this with 11.5K college-level questions across disciplines and 30 distinct image types, including charts, maps, sheet music, and chemical structures.
  The paper reports that even GPT-4V and Gemini Ultra, the strongest models at the time, scored only 56% and 59%
  (<a href="https://arxiv.org/abs/2311.16502" target="_blank" rel="noopener">MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI</a>, arXiv:2311.16502).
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



<h3>9. Architecture selection table: What each of the six architecture families pays for</h3>
<p class="bridge">
  <strong>From the previous section</strong>: You've seen how the six architecture families work.
  <strong>One new thing here</strong>: Put them side by side and see what each family pays for.
  <strong>How to read this</strong>: This is the section most worth taking away. Ask whether your bottleneck is VRAM, latency, or throughput, then find the corresponding row.
</p>
<p>
  The last six sections covered the principles one by one. This one puts them in a table you can take straight into a meeting.
  Start with the compute per token and KV bytes per token columns. They determine the bill.
  Then read the exact long-range recall column. It tells you whether you'll run into trouble in evaluation.
  Finally, look at maturity to see if you need to write your own kernels.
</p>
<table class="tbl small">
  <thead><tr><th>Architecture family</th><th>Compute per token</th><th>KV bytes per token</th><th>Exact long-range recall</th><th>Serving stack maturity</th><th>When to choose it</th></tr></thead>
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
      <td>Same as a dense model of the same size</td>
      <td>Depends on the attention layers</td>
      <td>High: mainstream inference frameworks support it</td>
      <td>You have VRAM to spare and want to spend it on capacity rather than compute</td>
    </tr>
    <tr>
      <td>Diffusion language model</td>
      <td>Steps times sequence length (independent of generation length)</td>
      <td>Can cache the prefix. Each block needs repeated forward passes.</td>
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
  Keep the reference GQA model from section 1 (\(L=32\), \(h_{kv}=8\), \(d_h=128\)) and start with fp16 KV.
  For general long-context mechanisms (windows, budgets, failure modes), see <a href="#m13-long-context">module 13 (Long Context)</a>. Here we'll just work out which option fits.
</p>
<p><strong>Step 1. Calculate the KV budget.</strong> First subtract the weights and runtime overhead (allow 3.9 GB for int4 base weights and 2.0 GB for baseline runtime overhead):</p>
\[ 24 - 3.9 - 2.0 \approx 18 \qquad (\text{GB}) \]
\[ \text{per-sequence} = \frac{18}{4} = 4.5 \qquad (\text{GB}) \]
\[ \frac{4.5 \times 2^{30}}{131072} \approx 36 \qquad (\text{KiB/token}) \]
<p><strong>Step 2. Test the candidates against the budget.</strong></p>
<table class="tbl small">
  <thead><tr><th>Candidate</th><th>KV per token</th><th>One 128K sequence</th><th>Total for 4 concurrent sequences</th><th>Result</th></tr></thead>
  <tbody>
    <tr><td>GQA + fp16 KV</td><td>128 KiB</td><td>16 GiB</td><td>64 GiB</td><td>❌ 3.5 times the budget (about 2.7 times the whole card)</td></tr>
    <tr><td>GQA + int8 KV</td><td>64 KiB</td><td>8 GiB</td><td>32 GiB</td><td>❌ Still over budget</td></tr>
    <tr><td>GQA + int4 KV</td><td>About 34 KiB</td><td>About 4.25 GiB</td><td>About 17 GiB</td><td>⚠ Barely fits, with less than 1 GB to spare</td></tr>
    <tr><td>All sliding windows \(W=4096\)</td><td>Independent of \(T\): \(4096 \times 128\ \text{KiB}\) per sequence</td><td>512 MiB</td><td>2 GiB</td><td>✅ But long-range dependencies have to pass across layers</td></tr>
    <tr><td>Hybrid: 8 global layers + 24 sliding window layers</td><td>\(8/32 \times 128 = 32\) KiB for global, plus 384 MiB per sequence for the windows</td><td>4 GiB plus 384 MiB</td><td>About 17.6 GiB</td><td>⚠ Near the limit. int8 KV brings it to about 8.8 GiB ✅</td></tr>
    <tr><td>MLA-style low-rank KV</td><td>1.125 KiB</td><td>144 MiB</td><td>576 MiB</td><td>✅ But it takes an architecture change and usually retraining</td></tr>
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
  <strong>This result matters more than the first one</strong>. At 128K and 4 concurrent sequences, KV traffic (69 GB)
  is <strong>18 times</strong> int4 weight traffic (3.9 GB).
  <em>Quantizing just the weights barely helps when serving long contexts.</em> It's the same serving-bandwidth math from Lectures 08 and 14 —
  everything connects right here.
</p>
<h4>8.1 What to choose under the same budget</h4>
<dl class="kv">
  <dt>Need 128K and can't retrain</dt><dd>The only viable option is "KV quantization + sliding windows/hybrid." Try int8 KV first (no model change). If that's still too big, use sliding windows. Keep global attention in about 1/4 of the layers, bringing attention compute down to about 1/4 too.</dd>
  <dt>Can retrain</dt><dd>MLA-style low-rank KV is the only option that leaves lots of room at 128K: 1.125 KiB/token, or just 576 MiB for 4 concurrent sequences. You pay with extra projection parameters and more complex implementation.</dd>
  <dt>Actual length is only 8K</dt><dd>You can skip all of the above. At 8K, fp16 KV costs just 1 GiB per sequence. The default global attention plus GQA is the best fit. <strong>Don't switch architectures just because something is new</strong>.</dd>
  <dt>Need model capacity more than context length</dt><dd>MoE. The costs are completely different, as you'll see in 8.2.</dd>
</dl>

<h4>8.2 MoE: Compute and VRAM are separate costs</h4>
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
  VRAM has to hold 46.7B</strong>, or about 24.8 GB in int4. That won't fit on a 24 GB card, before you even count KV.
  <em>MoE buys model capacity with VRAM, so it makes the memory problem worse.</em>
</p>
<p>
  If you want to grow capacity and still fit the same card, use fewer, smaller experts.
  Set \(E = 4\), make each expert half the original FFN (so \(N_{ffn}' = 2.82\) B), and use \(k = 2\):
</p>
\[ N_{\text{total}} = 1.60 + 4 \times 2.82 \approx 12.9 \ \text{B}, \qquad N_{\text{active}} = 1.60 + 2 \times 2.82 \approx 7.24 \ \text{B} \]
<p>
  It takes about 6.9 GB in int4, so it fits, and compute per token stays the same. <strong>That's how to use MoE on a single card:
  get more total capacity for the same compute.</strong> It takes training from scratch or upcycling, so you make this choice during training. There is no deployment switch for it.
</p>

<div class="acc" data-t="Deep dive: Why MoE routing needs an auxiliary loss (aux loss and expert collapse)" data-badge="Advanced">
  <div class="acc-body">
    <p>
      <strong>For tasks like crossfade, you'll probably never train an MoE, but this explains why the MoE costs go against your intuition.</strong>
      Without an auxiliary loss, the router sends almost every token to a handful of experts (winner takes all). The rest just take up VRAM.
      Most of the parameters in \(N_{\text{total}}\) never get trained properly. In deployment, aux loss is only present during training
      and costs nothing at inference. But it decides how many parameters in the MoE weights you download are actually useful.
      For how MoE routing and expert parallelism work, see <a href="#m12-moe">module 12 (MoE)</a>.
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
      Work it out for uniform routing with \(E = 8\): \(f_i = p_i = 1/8\),
      so \(\mathcal{L}_{\text{aux}} = 0.01\times8\times8\times(1/64) = 0.01\).
      If routing collapses to 1 expert, \(f_1 = p_1 = 1\) and the rest are 0.
      Then \(\mathcal{L}_{\text{aux}} = 0.01\times8\times1 = 0.08\), 8 times the uniform loss.
      The gradient pulls the router back. That's why it's called load balancing.
    </p>
  </div>
</div>

<h3>11. A minimal three-part multimodal model: Encoder + projection layer + language model</h3>
<p>
  Section 6.1 showed the flowchart. Here we'll turn it into <strong>the smallest example you can run</strong>
  and explain what each part does, how many parameters it has, and which part to freeze.
  Start by working out one cost that's easy to underestimate in a real project: the number of visual tokens.
</p>
<p>
  Take 16×16 patches. Split the image into patches, then do a 2×2 pixel merge
  (combine 4 neighboring patches into 1 token). The token count is the patch count divided by 4:
</p>
<table class="tbl small">
  <thead><tr><th>Input</th><th>Patches (16×16)</th><th>Tokens after 2×2 merging</th><th>Extra KV (at 128 KiB/token)</th></tr></thead>
  <tbody>
    <tr><td>224 × 224</td><td>196</td><td>49</td><td>6.1 MiB</td></tr>
    <tr><td>448 × 448</td><td>784</td><td>196</td><td>24.5 MiB</td></tr>
    <tr><td>1024 × 1024</td><td>4096</td><td>1024</td><td>128 MiB</td></tr>
    <tr><td>Video: 2 frames × 3840 × 2160</td><td>32400 per frame</td><td>16200</td><td>About 2.0 GiB</td></tr>
  </tbody>
</table>
<p>
  The last row is the most important number in this module. <strong>One second of 4K video (at 2 frames per second) can use about 2 GiB of KV</strong>,
  the same as about 84 images at 448×448. <em>Video in multimodal models costs more because it adds tokens, even if you use the same model.</em>
  You have three options: lower the resolution, lower the frame rate, or compress across time (combine several frames into one token). All three cost you detail.
</p>

<h4>9.1 What each part does and how many parameters it has</h4>
<div class="flow">
  <div class="nd hi">Pixels / waveform</div><div class="ar">→</div>
  <div class="nd">Encoder (frozen)</div><div class="ar">→</div>
  <div class="nd">Projection layer (the only part trained in stage 1)</div><div class="ar">→</div>
  <div class="nd">Language model</div><div class="ar">→</div>
  <div class="nd">Text</div>
</div>
<dl class="kv">
  <dt>Encoder</dt><dd>Turns pixels or a spectrogram into a sequence of vectors. It has its own pretraining objective (contrastive learning or masked reconstruction), so <strong>freeze it in stage 1</strong>. A few hundred instruction examples could wreck the representations it already learned.</dd>
  <dt>Projection layer</dt><dd>A two-layer MLP is enough, or use a few learnable query tokens. Its only job is to move the encoder outputs into the language model's embedding space. It's basically <strong>a translation dictionary</strong>, usually with millions of parameters, and the only part to train in stage 1.</dd>
  <dt>Language model</dt><dd>Joins the visual and text tokens into one sequence for autoregression. It <em>only sees vectors</em> and has no way to go back to the pixels. That's the source of all the object hallucinations discussed later.</dd>
</dl>
<p>
  The parameter counts are clear. The encoder typically has 300M–1B (frozen, so it generates no gradients), the projection layer has 1M–100M (what you train),
  and the language model has 1B–10B or more (unfrozen in stage 2).
  <strong>Usually less than 1% of the total parameters are trainable in stage 1</strong>.
  That's why small teams can do this. One forward pass and a very small backward pass are enough.
</p>

<h4>9.2 Contrastive learning loss: 12 lines of code and one detail you need to know</h4>
<p>We worked out InfoNCE by hand in 6.2. Here's a minimal implementation. It takes only ten lines and lets you check that you really understand the formula:</p>
<p>\[ \mathcal{L}_{\text{InfoNCE}} = -\frac{1}{2N}\sum_{i=1}^N \left( \log \frac{e^{\langle u_i, v_i \rangle / \tau}}{\sum_j e^{\langle u_i, v_j \rangle / \tau}} + \log \frac{e^{\langle v_i, u_i \rangle / \tau}}{\sum_j e^{\langle v_i, u_j \rangle / \tau}} \right) \]</p>
<p>
  <strong>A fact you can check right away</strong>: Set \(\tau\) to 1 and run it with random vectors.
  The loss should be around \(\ln 8 \approx 2.079\) (about 2.08 in practice).
  The reasoning is simple. Random vectors have almost zero similarity, so every logit is close to 0 and the distribution is almost uniform.
  Each term is then \(-\log(1/N)\), with an average of \(\ln N\).
  <em>This one check catches three common implementation errors: forgetting to normalize, transposing the wrong way, and dividing by temperature in the wrong place.</em>
</p>
<p>
  <strong>This gives two engineering takeaways.</strong> ① <strong>Comparing loss across batch sizes is meaningless</strong>.
  Each batch starts at \(\ln N\). A higher \(N\) starts higher, but the model can learn better representations.
  ② \(\tau\) is a real hyperparameter. It determines how much of the gradient the hard negatives get.
  Changing \(\tau\) from 0.07 to 0.5 shrinks all similarity gaps by a factor of 7, flattening the distribution and softening the gradients.
  These methods often use 0.01–0.07.
</p>



<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Common mistakes</h4>
  <p>
    <strong>① Assuming linear attention beats soft attention across the board.</strong>
    Linear attention trades precise content-based retrieval for a fixed-capacity state.
    When you need word-for-word copying (long-document Q&A, code completion, retrieval augmentation), it usually trails soft attention at the same scale.
    That's why people use <em>hybrid</em> designs in practice and rarely use <em>pure linear attention</em>.
    If a pure linear architecture claims to win across the board, first look for what kind of global channel it kept.
  </p>
  <p>
    <strong>② Assuming a multimodal model really "sees."</strong>
    In the three-part architecture, the language model gets vectors from the encoder and projection layer. It never receives the pixels directly.
    It has no way to take another look. When the task needs a closer view, an exact count of tiny objects, or the fine print in a table,
    the model is more likely to give a fluent but wrong answer. That's object hallucination
    (<a href="https://arxiv.org/abs/2305.10355" target="_blank" rel="noopener">arXiv:2305.10355</a>).
  </p>
  <p>
    <strong>③ Treating benchmark scores as general ability.</strong>
    The 56% / 59% on MMMU are accuracy scores on controlled multiple-choice questions across disciplines.
    Replacing an expert is a different test. With four options you can guess (a 25% floor),
    and the mix of question difficulties changes across versions. Be extra careful comparing scores between papers
    (<a href="https://arxiv.org/abs/2311.16502" target="_blank" rel="noopener">arXiv:2311.16502</a>).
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
    An architecture that's \(O(T)\) on paper may be slower than soft attention on a real GPU
    if its scan or convolution kernel hasn't had as much engineering work as FlashAttention. To see whether you can use a new architecture,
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
    <strong>How to control long-context costs in order of bang for your buck</strong>:
    Sliding windows / local attention → KV cache quantization → MLA / low-rank compression → change architectures.
    The first three require no retraining. The fourth usually means pretraining from scratch.
    Start with the first three. You'll often find you can skip the fourth entirely.
  </p>
  <p>
    <strong>Do a capability check before using a multimodal model</strong>:
    Take 30 real images from your work and write five types of question for each one:
    object presence, counting, fine-print OCR, spatial relations, and multi-step reasoning.
    Record accuracy for each category before deciding whether to deploy.
    This 150-question check is more reliable than any leaderboard because it tests <em>your</em> data distribution.
  </p>
  <p>
    <strong>Spell out three things when reporting</strong>: context length, KV bytes per token,
    and whether you used prefix caching. Those determine whether long context gives you a real capability or just a bill.
  </p>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Use crossfade to decide when to switch architectures and when to use multimodality in future projects</h4>
  <p>
    <strong>Measure sequence length first. It's the only input to this decision, and after this example you'll know how to choose.</strong> Say you sample audio at 22.05 kHz
    and use a short-time Fourier transform with a 1024-point window and a 256-point hop. You get about \(22050/256 \approx 86\) frames per second.
    At 100 BPM, 16 beats take \(16 \times 0.6 = 9.6\) seconds, or around 830 frames.
    Leave 2.5 seconds of context on each side and you'll have about 1260 frames in all.
    <em>Even halving the hop and doubling the beats gives just two or three thousand frames, two orders of magnitude away from the attention bottlenecks at 32K and 128K.</em>
  </p>
  <p>
    Plug 1260 into both bills from section 1. Materializing the attention score matrix once (\(h=32\), fp16) takes
    \(32 \times 1260^{2} \times 2 \approx 1.0\times10^{8}\) B, or around 100 MB.
    KV takes \(1260 \times 128\ \text{KiB} \approx 157\) MiB per sequence,
    or only about 5 GiB even with a batch size of 32.
    <strong>Neither becomes a bottleneck.</strong> So tools for long sequences, such as SSMs, linear attention, sliding windows, and MLA,
    <em>aren't worth bringing in for this main task</em>. You wouldn't use the savings, but you'd still pay for immature kernels and weaker exact recall.
  </p>
  <p>
    <strong>Default choice</strong>: Use global attention with GQA, pad and mask within a batch, and get it working before optimizing.
    <strong>The only sign that might make it worth reconsidering</strong> is a change in the task: streaming, continuous inference for a whole live set
    (hundreds of thousands of frames), or serving many long sequences at once.
    Then follow the order in section 8: KV quantization → sliding windows → hybrid → switch architectures. The first three don't need retraining, and the fourth usually does.
  </p>
  <p>
    <strong>Is multimodality worth it for a task like crossfade? Yes, if you use it for more than asking a VLM to look at images.</strong>
    The most cost-effective way is to treat the spectrogram as an image and use a pretrained vision encoder (or audio encoder) as a feature extractor.
    Add a small projection layer and regression head to output continuous values such as \(T^*\) and LUFS.
    This is the three-part design from section 9 with a regression head in place of the language model.
    That cuts the cost from tens of GB to a few MB and skips the language model serving stack.
    If you later want an LLM to generate listening reports or labels, that's when you need a true three-part VLM.
    Encode the spectrogram as visual tokens and feed them to a local 4-bit quantized assistant (see module 23 for the VRAM costs).
  </p>
  <p>
    <strong>What to avoid</strong>: Pretraining an SSM for a regression task with 1260 frames,
    or training a large multimodal model end to end just to make it "understand audio."
    The first uses a long-sequence tool on a short sequence. The second spends tens of GB of VRAM on something a three-layer CNN can solve.
    Start with the model ladder in module 09 and find the cheapest baseline.
  </p>
  <p>
    <strong>In one sentence</strong>: For crossfade-style tasks, <em>keep the architecture</em> (sequences are only one or two thousand frames)
    and <em>do use multimodality</em> with an encoder, projection layer, and small regression head in place of a full VLM.
    The selection tables in sections 7 and 8 really come into play once the task expands to streaming or inference across a whole set.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Which of the following is true about state space models?</p>
  <ul class="opts">
    <li>The state size grows linearly with context</li>
    <li data-ok>The state size is fixed, which hurts exact long-range recall. Mamba makes parameters depend on the input to recover content-dependent reasoning, at the cost of losing direct use of FFT convolution.</li>
    <li>They don't need any training</li>
    <li>They don't need positional encoding and can therefore extrapolate without limit</li>
  </ul>
  <p class="why">
    \(h_t \in \mathbb{R}^{N}\) is independent of sequence length. That's where both \(O(T)\) and the lossy compression come from.
    The original S4's time-invariant parameters let you write the SSM as a convolution and parallelize it with an FFT.
    For selectivity, Mamba makes \(B\), \(C\), and \(\Delta\) depend on the input. That makes the convolution kernel vary,
    so it uses a hardware-aware parallel scan kernel.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">What does MLA compress beyond what GQA compresses?</p>
  <ul class="opts">
    <li>It reduces the number of attention heads</li>
    <li data-ok>It keeps the head count, projects each layer's K/V into a low-dimensional latent vector, and caches that vector plus a decoupled RoPE key</li>
    <li>It replaces softmax with a kernel function</li>
    <li>It puts the KV cache in CPU memory</li>
  </ul>
  <p class="why">
    MQA/GQA save space by having several Q heads share KV heads. Their compression ratio tops out at \(h\).
    MLA works on a different dimension with a low-rank projection.
    Work it out by hand from DeepSeek-V2's public config. Cached elements per token drop from 40960 in the MHA baseline
    to 576, and the paper reports a 93.3% KV cache reduction compared with DeepSeek 67B.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">What's the most likely issue with a model whose high scores come only from four-option multimodal benchmarks?</p>
  <ul class="opts">
    <li>It must have overfit the training set</li>
    <li data-ok>You can guess on four-option questions (a 25% floor). High scores might come from language priors and answer distributions without showing that the model can reason. Test object presence and hallucination separately and run an open-ended evaluation.</li>
    <li>Its encoder must be too small</li>
    <li>It must be unable to process images</li>
  </ul>
  <p class="why">
    Guessing on multiple-choice questions gives a 25% floor, and VLMs have strong language priors.
    POPE found that objects mentioned often in instructions are the easiest to hallucinate.
    So evaluate perception (presence, counting, OCR), multi-step reasoning, and open-ended generation separately.
    One score can't capture all three.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">One 24 GB card has to serve 4 concurrent sequences with 128K context. KV is fp16 at 128 KiB per token in the reference setup. Why is "GQA + fp16 KV" out right away?</p>
  <ul class="opts">
    <li>Because the weights don't fit</li>
    <li data-ok>KV for the 4 sequences alone takes about 64 GiB, more than the entire card. Start by quantizing KV or limiting the window. Further weight optimization won't fix it.</li>
    <li>Because there isn't enough compute for attention</li>
    <li>Because fp16 KV isn't precise enough</li>
  </ul>
  <p class="why">
    \(16\ \text{GiB} \times 4 = 64\) GiB, before you even count weights and activations.
    In section 8, we first calculated the KV budget (36 KiB/token here) and then tested candidates against it.
    In long contexts, KV traffic is more than ten times weight traffic, so quantizing just the weights won't solve it.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">An MoE has 46.7B total parameters and activates 12.9B per token. Which statement is correct?</p>
  <ul class="opts">
    <li>Compute and VRAM both scale with 46.7B</li>
    <li data-ok>Compute scales with 12.9B and VRAM with 46.7B. It won't fit on one 24 GB card. MoE uses VRAM to buy capacity.</li>
    <li>Compute and VRAM both scale with 12.9B, so the added capacity is free</li>
    <li>Activating more parameters reduces VRAM usage</li>
  </ul>
  <p class="why">
    All experts have to stay in VRAM, but each token only goes through the few experts it's routed to.
    That's the trade-off that separates capacity from compute. You buy capacity with VRAM.
    On a single card, use fewer, smaller experts (see 8.2). Raising the expansion factor pushes in the wrong direction.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">When training a three-part multimodal model, you swap the input image for an all-zero image and validation loss barely moves. What's the most likely reason?</p>
  <ul class="opts">
    <li>The learning rate is too low and you need to raise it</li>
    <li data-ok>The language model isn't actually using the visual input. The projection layer hasn't aligned with it, and visual tokens barely affect predictions. Align with contrastive loss before instruction tuning.</li>
    <li>The encoder has too many parameters</li>
    <li>You need to turn off the KV cache</li>
  </ul>
  <p class="why">
    An all-zero image is a cheap causal probe. If removing the visual input has no effect on the result, the model is using text priors alone.
    This is about the order of sections 9.1 and 9.2. Align the projection layer with InfoNCE first, then do end-to-end instruction fine-tuning.
    That's much more stable than trying to train all three parts at once from the start.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">Take a task like crossfade. The model gets a spectrogram sequence of about 1260 frames (one transition with a little context) and predicts one continuous scalar. What's the default architecture choice?</p>
  <ul class="opts">
    <li>Switch to an SSM or linear attention because linear complexity is cheaper</li>
    <li data-ok>Keep global attention with GQA and get it working first. At 1260 frames, you're nowhere near the attention bottleneck. Switching only adds immature kernels and weaker exact recall.</li>
    <li>Switch to a diffusion language model because it can generate in parallel</li>
    <li>Use MLA or it won't fit</li>
  </ul>
  <p class="why">
    Long-sequence architectures solve problems at hundreds of thousands of tokens. At 1260 frames, KV is only on the order of a hundred MiB.
    Data quality and the evaluation protocol are the bottlenecks here. Attention complexity comes much later.
    The tables in sections 7 and 8 really come into play once the task grows to streaming and continuous inference across a whole set.
  </p>
</div>

<div class="acc" data-t="Deep dive: Why did hybrid architectures win? Exact retrieval and high-throughput paths" data-badge="Optional">
  <div class="acc-body">
    <p>Split sequence modeling needs into two types and a lot of the confusion goes away:</p>
    <p>
      <strong>(a) Accumulation</strong>: Topics, trends, counts, and what a piece of code does as a whole.
      A fixed-capacity state can approximate this information. After reading a thousand tokens,
      remembering what the passage is about is enough. You can forget the individual words.
    </p>
    <p>
      <strong>(b) Lookup</strong>: Did an identifier appear 40K tokens ago, and what was its value?
      This needs content-based lookup, which is what attention does.
      A fixed-capacity state is at an unavoidable disadvantage because you need to keep an exact piece of the original text, beyond what a summary can provide.
    </p>
    <p>
      Pure SSMs are good at (a) and weak at (b).
      Pure attention is strongest at (b), but every layer pays \(O(T^2)\) in time and \(O(T)\) in cache.
      A hybrid uses cheap operators to accumulate information in most layers
      and adds a global attention layer every few layers for lookup.
      Information can flow between layers, so several nearby cheap layers can use the result of one global lookup.
      Jamba's interleaved Transformer and Mamba layers, with MoE in some of them, are a full example.
      The paper reports strong results even at 256K context
      (<a href="https://arxiv.org/abs/2403.19887" target="_blank" rel="noopener">arXiv:2403.19887</a>).
    </p>
    <p><strong>Two takeaways you can use:</strong></p>
    <p>
      <strong>① When you see a new architecture, ask whether it's for (a) or (b).</strong>
      If anything claims to beat attention across tasks like exact long-document Q&A, code completion, and retrieval augmentation,
      check whether it kept some kind of global path.
      If there's no global path at all, the loss on (b) is still there. The benchmarks just haven't picked it up yet.
    </p>
    <p>
      <strong>② The mix of layers is a real engineering hyperparameter.</strong>
      Too few global layers and lookup suffers. Too many and the cost comes back.
      Sweep the ratio on your own data distribution before settling on it. A value from a paper may fit a different task,
      because the balance of (a) and (b) varies a lot:
      long-document summarization leans toward (a), while codebase Q&A leans toward (b).
    </p>
    <p>
      Here's another rule of thumb: <strong>Shrinking the KV cache while keeping attention itself is the lowest-risk path.</strong>
      GQA, MLA, and KV quantization touch storage without changing what the model can express,
      which makes them the easiest to add to existing serving stacks. That's why almost all open-source models since 2024
      use GQA or MLA and keep attention in place.
      <em>In engineering, the smallest change is often the easiest one to make work.</em>
    </p>
  </div>
</div>
`

});
