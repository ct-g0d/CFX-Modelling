/* content-en/00b-primer.js — Module P: Primer */

COURSE.registerEn({

  id: "mP",

  title: "Primer",

  tags: ["Beginner", "Must read", "Core concepts"],

  body: String.raw`
<p class="lead">
  A language model never plans a whole paragraph in advance—it generates text <strong>one token at a time</strong>. Type <code>The capital of France is</code>, and its entire job is to guess the single piece of text right after <code>is</code>. Behind that guess lies one clean mathematical loop: cut text into integer IDs, look up vectors, mix context with matrix multiplication, convert raw scores into probabilities with Softmax—and, during training, measure error with cross-entropy and nudge the weights downhill with backpropagation. This primer builds every piece of that loop from scratch with pen-and-paper numbers.
</p>

<h3>1. Trace one real sentence from prompt to prediction</h3>
<p>
  Before touching a single equation, watch what happens inside a language model when you type <code>The capital of France is</code>. Every chapter in this book simply zooms into one of these five steps:
</p>
<ol>
  <li><strong>Tokenization turns text into IDs:</strong> Because neural networks only multiply numbers, a <strong>tokenizer</strong> cuts the prompt into chunks called <strong>tokens</strong>—for example, <code>"The"</code> · <code>" capital"</code> · <code>" of"</code> · <code>" France"</code> · <code>" is"</code> (notice the leading spaces, which tokenizers glue onto words to save tokens)—and looks up each chunk's integer ID in a fixed dictionary (typically 32,000–256,000 entries). At this stage, IDs are just arbitrary dictionary numbers.</li>
  <li><strong>Embeddings and Transformer blocks build context:</strong> Each ID fetches a learned list of numbers called an <strong>embedding</strong>. Those vectors pass through \(L\) stacked <strong>Transformer blocks</strong>, where tokens exchange information (via <strong>attention</strong>) and transform features (via feed-forward layers) until the final vector summarizes the entire prompt. During generation, past attention keys and values are cached in GPU memory (<strong>VRAM</strong>) as a <strong>KV Cache</strong> so the model never recomputes old tokens.</li>
  <li><strong>The output layer scores every candidate token:</strong> One final linear layer turns that summary vector into a raw score—a <strong>logit</strong>—for every vocabulary token (say, <code>" Paris"</code> \(= 9.2\), <code>" Lyon"</code> \(= 4.1\), <code>" the"</code> \(= 2.0\)).</li>
  <li><strong>Softmax turns raw scores into probabilities:</strong> Softmax exponentiates each logit and divides by the total so all probabilities are positive and sum to \(1\). Treating those three words as a toy 3-token vocabulary (in a real ~100,000- to 256,000-token model, the other ~99.99% of tokens receive strongly negative logits whose \(e^z\) terms are practically zero):
    \[ P(\text{Paris}) = \frac{e^{9.2}}{e^{9.2} + e^{4.1} + e^{2.0}} = \frac{9897.1}{9897.1 + 60.3 + 7.4} \approx 99.3\% \]
  </li>
  <li><strong>During training, the true next token grades the guess:</strong> If the model gave <code>" Paris"</code> only \(10\%\) probability, its <strong>cross-entropy loss</strong> is \(-\ln(0.10) \approx 2.30\); if it gave \(90\%\), the loss drops to \(-\ln(0.90) \approx 0.11\). <strong>Backpropagation</strong> then walks backward through every calculation to measure how nudging each weight lowers that loss.</li>
</ol>

<div class="flow">
  <div class="nd">Natural language</div><div class="ar">→</div>
  <div class="nd">Token IDs</div><div class="ar">→</div>
  <div class="nd">Embeddings</div><div class="ar">→</div>
  <div class="nd hi">Forward pass</div><div class="ar">→</div>
  <div class="nd">Logits</div><div class="ar">→</div>
  <div class="nd">Softmax</div><div class="ar">→</div>
  <div class="nd">Cross-entropy loss</div><div class="ar">→</div>
  <div class="nd hi">Backpropagation</div><div class="ar">→</div>
  <div class="nd">Weight update</div>
</div>

<p>
  Every quirk you notice when using an AI maps directly to one box in that flow: pasting a 20-page document or an entire codebase slows the first word down because the forward pass and KV Cache grow with sequence length; cranking up creativity makes outputs wilder because sampling reshapes the Softmax probabilities; even a reasoning model that "thinks" for 30 seconds is simply running this next-token loop thousands of times through its KV Cache before answering; and every later chapter in this book zooms in on, optimizes, or builds around this nine-step chain:
</p>

<table class="tbl small">
  <thead><tr><th>What you see</th><th>What happens inside</th><th>Where we cover it</th><th>First constraint to remember</th></tr></thead>
  <tbody>
    <tr><td>You type a prompt</td><td>Text is split into discrete token IDs</td><td>02 · Tokenization</td><td>Context capacity and token billing scale with token count</td></tr>
    <tr><td>The model reads it</td><td>IDs map to vectors and flow through attention + feed-forward blocks</td><td>03–04 · Attention / Transformer</td><td>KV Cache and activation memory grow with sequence length</td></tr>
    <tr><td>It picks the next word</td><td>Logits turn into probabilities via Softmax, then one token is chosen</td><td>01 / 08 · Probability / Inference</td><td>Temperature and top-\(k\)/top-\(p\) filters control randomness</td></tr>
    <tr><td>It keeps writing</td><td>Each chosen token is appended and fed back in until an end-of-sequence (EOS) token</td><td>08 / 15 · Inference / Serving</td><td>Wait for first token (TTFT) vs. streaming speed</td></tr>
    <tr><td>You check quality</td><td>Outputs are scored on fixed, leak-free benchmarks</td><td>09 / 20 · Evaluation / Safety</td><td>Never trust model self-grading without independent checks</td></tr>
  </tbody>
</table>

<h3>2. Probability, logits, Softmax, and perplexity</h3>
<p>
  Why does a language model predict a whole probability distribution instead of committing to one word? Because language is genuinely uncertain: after <code>I opened the door and saw a</code>, dozens of continuations (<code>dog</code>, <code>note</code>, <code>stranger</code>) are valid. Formally, the <strong>chain rule of conditional probability</strong> splits the probability of an entire passage \(x_1, \dots, x_T\) into a product of one-token-at-a-time guesses:
</p>
\[ p(x_1,\dots,x_T)=\prod_{t=1}^{T}p(x_t\mid x_{\lt t}) \]
<p>
  (where \(\prod\) multiplies terms together just as \(\sum\) adds them, \(x_{\lt t}\) means all earlier tokens \(x_1, \dots, x_{t-1}\), and \(x_{\lt 1}\) is the empty prefix so the first factor is simply \(p(x_1)\)). That single equation turns "generate a whole essay" into "predict the next token, append it, repeat."
</p>
<p>
  <strong>Step 1 — Raw scores (logits):</strong> The output layer assigns every token \(i\) in the vocabulary an unconstrained real number \(z_i \in (-\infty, +\infty)\). Because logits can be negative and do not sum to \(1\), they cannot serve as probabilities directly.
</p>
<p>
  <strong>Step 2 — Normalization (Softmax):</strong> Softmax exponentiates every logit and normalizes by the sum:
</p>
\[ p_i = \frac{e^{z_i}}{\sum_j e^{z_j}} \]
<p>
  Softmax has two workhorse properties: (1) it is <strong>sensitive to gaps</strong>—adding \(2\) to a token's logit multiplies its unnormalized score \(e^{z_i}\) (and its probability ratio against any unchanged rival token) by \(e^2 \approx 7.4\times\); and (2) it is <strong>shift-invariant</strong>—subtracting the same constant \(c\) from every logit cancels out of numerator and denominator: \(\frac{e^{z_i - c}}{\sum_j e^{z_j - c}} = \frac{e^{-c}e^{z_i}}{e^{-c}\sum_j e^{z_j}} = p_i\). In real hardware, \(e^{1000}\) overflows floating-point numbers to <code>Inf</code>, so every implementation subtracts \(\max_j z_j\) first. The math stays identical; the overflow vanishes.
</p>
<p>
  <strong>Step 3 — Picking a token:</strong> Taking the highest-probability token every step (<strong>greedy decoding</strong>) is deterministic but often stiff and repetitive; drawing randomly according to \(p_i\) (<strong>sampling</strong>) gives natural variety, which is why temperature and top-\(p\) exist to tune the balance (Chapter 08).
</p>
<p>
  <strong>Step 4 — Scoring the guess (cross-entropy loss &amp; perplexity):</strong> During training, we know the true next token \(y_{\text{true}}\) and grade the model by its negative natural log probability:
</p>
\[ \mathcal{L} = -\ln p(y_{\text{true}}) \]
<p>
  Why the logarithm? First, multiplying thousands of small probabilities \(\prod_t p_t\) underflows to \(0.0\), whereas summing \(\sum_t \ln p_t\) stays numerically well-behaved. Second, the minus sign turns maximizing probability into minimizing loss. Two anchor points build instant intuition: assigning \(p = 0.50\) costs \(-\ln(0.50) \approx 0.693\); assigning only \(p = 0.01\) costs \(-\ln(0.01) \approx 4.605\). As \(p \to 0\), the penalty shoots toward \(+\infty\)—confident wrong answers hurt badly.
</p>
<p>
  Averaging over a sequence of length \(T\) gives the sequence cross-entropy \(\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T}\ln p(x_t\mid x_{\lt t})\), and exponentiating it gives <strong>perplexity</strong>: \(\mathrm{PPL} = e^{\mathcal{L}}\). Think of perplexity as the effective number of equally likely tokens the model is hesitating among: if a model is split uniformly across \(K\) candidates (\(p = 1/K\) at every step), then \(\mathcal{L} = -\ln(1/K) = \ln K\) and \(\mathrm{PPL} = e^{\ln K} = K\).
</p>
<p>
  <strong>The cleanest gradient in deep learning:</strong> Write the true answer as a <strong>one-hot vector</strong> \(\mathbf{y}\) (a \(1\) in the slot for the correct token, and \(0\) everywhere else). When you differentiate Softmax followed by cross-entropy with respect to the logits \(\mathbf{z}\), all the exponentials and logarithms cancel out, leaving simply:
</p>
\[ \frac{\partial \mathcal{L}}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{y} \]
<p>
  Check how intuitive that is on a 3-token guess for <code>The capital of France is</code> where \(\mathbf{p} = [0.10,\; 0.60,\; 0.30]\) for <code>[" Paris", " Lyon", " the"]</code> and the true one-hot target is \(\mathbf{y} = [1,\; 0,\; 0]\): the gradient is \(\mathbf{p} - \mathbf{y} = [-0.90,\; +0.60,\; +0.30]\). Stepping in the <em>negative</em> gradient direction pushes the logit for <code>" Paris"</code> strongly <strong>up</strong> (direction \(+0.90\)) while pushing the logits for <code>" Lyon"</code> (\(-0.60\)) and <code>" the"</code> (\(-0.30\)) <strong>down</strong>.
</p>

<h3>3. Vectors, matrices, and dimension bookkeeping</h3>
<p>
  Inside a Transformer, every sentence is a 2D table (matrix) of numbers: one row per token, one column per feature. Almost every architectural bug comes from mismatched matrix shapes, and three rules cover almost all of them:
</p>
<table class="tbl small">
  <thead><tr><th>Operation</th><th>Shape requirement</th><th>Result shape</th><th>How each entry is computed</th></tr></thead>
  <tbody>
    <tr><td>Matrix product \(AB\)</td><td>\(\text{cols}(A) = \text{rows}(B)\)</td><td>\((\text{rows of } A) \times (\text{cols of } B)\)</td><td>Entry \((i,j)\) is the dot product of row \(i\) of \(A\) with column \(j\) of \(B\)</td></tr>
    <tr><td>Transpose \(A^{\top}\)</td><td>none</td><td>rows and columns swapped</td><td>Entry \((i,j)\) becomes entry \((j,i)\)</td></tr>
    <tr><td>Element-wise product</td><td>identical shape on both sides</td><td>unchanged</td><td>Multiply matching positions one by one</td></tr>
  </tbody>
</table>
<p>
  See why this matters immediately in <strong>attention</strong>. Picture attention like a library lookup: every token carries a <strong>Query</strong> vector (<em>what am I looking for?</em>), a <strong>Key</strong> vector (<em>what label do I advertise?</em>), and a <strong>Value</strong> vector (<em>what information will I hand over if matched?</em>). Stack all \(T\) tokens into three matrices: \(Q\) of shape \(T\times d_k\), \(K\) of shape \(T\times d_k\) (same width so dot products match), and \(V\) of shape \(T\times d_v\) (often equal to \(d_k\), though free to differ).
</p>
<p>
  To score how well every token's Query matches every token's Key, we transpose \(K\) to shape \(d_k \times T\) and multiply \(QK^{\top}\), producing a \(T \times T\) score grid—one score for every pair of positions. That \(T \times T\) grid is the exact reason long contexts get quadratically expensive. Dividing by \(\sqrt{d_k}\) keeps dot products from growing so large that Softmax saturates to \(0\)s and \(1\)s, and multiplying the resulting \(T \times T\) weights by \(V\) of shape \(T \times d_v\) yields an output of shape \(T \times d_v\)—back to one contextualized vector per token.
</p>

<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Worked example: 2×2 attention completely by hand</h4>
  <p>
    Take \(T=2\) tokens with \(d_k = d_v = 2\) (unmasked, so both tokens can attend to each other):
    \[ Q = \begin{bmatrix}1 & 0\\ 0 & 2\end{bmatrix}, \quad K = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}, \quad V = \begin{bmatrix}10 & 0\\ 0 & 10\end{bmatrix} \]
  </p>
  <ol>
    <li><strong>Transpose \(K\):</strong> flip rows and columns to get \(K^{\top} = \begin{bmatrix}1 & 0\\ 1 & 1\end{bmatrix}\).</li>
    <li><strong>Match Queries against Keys (\(QK^{\top}\)):</strong> take row-by-column dot products:
      \[ QK^{\top} = \begin{bmatrix}1\cdot 1 + 0\cdot 1 & 1\cdot 0 + 0\cdot 1\\ 0\cdot 1 + 2\cdot 1 & 0\cdot 0 + 2\cdot 1\end{bmatrix} = \begin{bmatrix}1 & 0\\ 2 & 2\end{bmatrix} \]
    </li>
    <li><strong>Scale by \(\sqrt{d_k} = \sqrt{2} \approx 1.414\):</strong> \(\dfrac{QK^{\top}}{\sqrt{2}} \approx \begin{bmatrix}0.71 & 0\\ 1.41 & 1.41\end{bmatrix}\).</li>
    <li><strong>Softmax each row:</strong>
      Row 1 has \(e^{0.71} \approx 2.03\) and \(e^{0} = 1\), giving weights \([2.03/3.03,\; 1/3.03] \approx [0.67,\; 0.33]\) (token 1 focuses mostly on itself).
      Row 2 has two equal scores, giving \([0.50,\; 0.50]\) (token 2 blends both tokens equally).</li>
    <li><strong>Blend the Values:</strong> \(\begin{bmatrix}0.67 & 0.33\\ 0.50 & 0.50\end{bmatrix}\begin{bmatrix}10 & 0\\ 0 & 10\end{bmatrix} = \begin{bmatrix}6.7 & 3.3\\ 5.0 & 5.0\end{bmatrix}\).</li>
  </ol>
  <p>
    That is the entire attention layer: two matrix multiplies and one row-wise Softmax. Chapter 03 adds causal masking and multiple heads on top of this exact skeleton.
  </p>
</section>

<h3>4. Partial derivatives, the chain rule, and backpropagation</h3>
<p>
  Now for the magic trick of deep learning: how does a model with billions of weights know which way to nudge every single one?
</p>
<p>
  <strong>From partial derivatives to the gradient:</strong> Hold every other parameter fixed and nudge one weight \(w_i\) by a tiny amount \(\Delta w_i\). The resulting rate of change in the loss, \(\frac{\partial \mathcal{L}}{\partial w_i} = \lim_{\Delta w_i \to 0} \frac{\Delta \mathcal{L}}{\Delta w_i}\), is the <strong>partial derivative</strong>. If it is positive, increasing \(w_i\) makes the loss worse (so we should decrease \(w_i\)); if it is negative, increasing \(w_i\) lowers the loss. Packing every parameter's partial derivative into one vector (writing \(\theta\) for all weights together) gives the <strong>gradient</strong> \(\nabla_\theta \mathcal{L}\).
</p>
<p>
  <strong>From the chain rule to backpropagation:</strong> A neural network chains operations: \(w \xrightarrow{f_1} h \xrightarrow{f_2} \mathcal{L}\). By the <strong>chain rule</strong>, sensitivities multiply along a path:
</p>
\[ \frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial h} \cdot \frac{\partial h}{\partial w} \]
<p>
  <strong>Backpropagation</strong> applies this single rule systematically from the scalar loss \(\mathcal{L}\) (starting with \(\frac{\partial \mathcal{L}}{\partial \mathcal{L}} = 1\)) backward through the <strong>computation graph</strong>, reusing intermediate values cached during the forward pass so every weight's gradient is found in one backward sweep. Three strict graph rules make it exact:
</p>
<ul>
  <li><strong>Branches sum (multivariable chain rule):</strong> If one variable \(w\) feeds two paths \(a(w)\) and \(b(w)\) that both influence \(\mathcal{L}\) (like a residual shortcut or a shared weight), nudging \(w\) changes <em>both</em> paths, so their gradients add: \(\frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial a}\frac{\partial a}{\partial w} + \frac{\partial \mathcal{L}}{\partial b}\frac{\partial b}{\partial w}\). Overwriting instead of adding drops part of the derivative.</li>
  <li><strong>Reverse topological order:</strong> A node cannot send its gradient upstream until <em>every</em> downstream consumer has reported back. Sending a gradient early transmits an incomplete sum and corrupts every earlier layer.</li>
  <li><strong>No cycles (Directed Acyclic Graph, DAG):</strong> A loop with no start or end cannot be evaluated forward or differentiated backward. Repeated steps (such as applying a shared layer multiple times in a loop) are handled by unrolling each step into its own copy.</li>
</ul>

<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Worked example: watch one backward pass with a split branch</h4>
  <p>
    Suppose one weight \(w = 2\) feeds two branches—\(a = 3w\) and \(b = w^2\)—whose outputs add to make a prediction \(\hat{y} = a + b\), aiming for target \(y = 8\) under squared error \(\mathcal{L} = (\hat{y} - y)^2\):
  </p>
  <ol>
    <li><strong>Forward pass:</strong> \(a = 3(2) = 6\), \(b = 2^2 = 4\), \(\hat{y} = 6 + 4 = 10\), so \(\mathcal{L} = (10 - 8)^2 = 4\).</li>
    <li><strong>Backward pass (reverse order):</strong>
      Start at \(\mathcal{L}\): \(\frac{\partial \mathcal{L}}{\partial \hat{y}} = 2(\hat{y} - y) = 2(2) = 4\).
      Through addition \(\hat{y} = a + b\), both local derivatives are \(1\), so \(\frac{\partial \mathcal{L}}{\partial a} = 4\) and \(\frac{\partial \mathcal{L}}{\partial b} = 4\).</li>
    <li><strong>Sum the two branches into \(w\):</strong>
      Branch \(a = 3w\) has local derivative \(3\), contributing \(4 \times 3 = 12\).
      Branch \(b = w^2\) has local derivative \(2w = 4\), contributing \(4 \times 4 = 16\).
      Summing both gives \(\frac{\partial \mathcal{L}}{\partial w} = 12 + 16 = 28\).</li>
    <li><strong>Take one downhill step (\(\eta = 0.01\)):</strong>
      \(w_{\text{new}} = 2 - 0.01(28) = 1.72\). Recompute forward: \(a = 5.16\), \(b = 2.958\), \(\hat{y} = 8.118\), and the loss plunges from \(4.0\) down to \((0.118)^2 \approx \mathbf{0.014}\) in a single step.</li>
  </ol>
  <p>
    Now try a reckless step (\(\eta = 0.2\)): \(w_{\text{new}} = 2 - 0.2(28) = -3.6\), giving \(\hat{y} = -10.8 + 12.96 = 2.16\) and \(\mathcal{L} = (-5.84)^2 \approx \mathbf{34.1}\)—the loss jumped to 8.5× its starting value because the step overshot the valley.
  </p>
</section>

<p>
  Whether you trace a 5-number toy engine by hand (like Andrej Karpathy's <em>micrograd</em>) or train a 70B model in PyTorch or JAX, the calculus is identical. Industrial frameworks simply pack millions of scalars into multi-dimensional arrays called <strong>tensors</strong> and blast batched matrix multiplications across thousands of GPU cores in parallel.
</p>

<div class="acc" data-t="Optional · Second pass: how PyTorch implements gradient summing and reverse order" data-badge="Optional">
  <div class="acc-body">
    <p>
      In frameworks like PyTorch, the first two graph rules show up directly in the API:
      (1) <strong>Additive gradient buffers:</strong> each parameter's <code>.grad</code> buffer uses <code>+=</code> during the backward pass so multi-branch gradients accumulate automatically—which is why every fresh training step must clear old gradients first (<code>optimizer.zero_grad()</code>);
      (2) <strong>Reverse topological sweep:</strong> the forward pass records operations into a DAG, and the backward pass multiplies each operation's local derivative matrix by the incoming gradient vector strictly from outputs back to inputs.
    </p>
  </div>
</div>

<h3>5. Gradient descent and why the learning rate comes first</h3>
<p>
  The gradient \(\nabla_\theta \mathcal{L}\) points steeply <strong>uphill</strong> (where the loss grows fastest), so <strong>gradient descent</strong> steps in the exact opposite direction, \(-\nabla_\theta \mathcal{L}\), to head downhill:
</p>
\[ \theta_{\text{new}} = \theta_{\text{old}} - \eta \nabla_\theta \mathcal{L} \]
<p>
  The <strong>learning rate</strong> (\(\eta\)) controls stride length. You can feel its stability limit on a simple A-Level parabola \(\mathcal{L}(w) = \frac{1}{2}a w^2\) (with curvature \(a \gt 0\), slope \(aw\), and minimum at \(w = 0\)): one step moves \(w\) to \(w - \eta(aw) = (1 - \eta a)w\). For small steps (\(0 \lt \eta \le 1/a\)), \(w\) glides straight to \(0\) (landing in one exact hop at \(\eta = 1/a\)); between \(1/a\) and \(2/a\), it zigzags across \(0\) while shrinking; and the instant \(\eta \gt 2/a\), \(|1 - \eta a| \gt 1\), so every bounce lands <em>farther</em> from the valley until numbers overflow to <code>NaN</code>.
</p>
<table class="tbl small">
  <thead><tr><th>Learning rate regime</th><th>What you observe</th><th>Why it happens</th></tr></thead>
  <tbody>
    <tr><td>Too small<br />(\(\eta \ll 1/a\))</td><td>Loss drops steadily but crawls</td><td>Steps are tiny compared to the distance to the minimum</td></tr>
    <tr><td>Borderline<br />(\(\eta = 2/a\))</td><td>Loss bounces back and forth at the same height forever</td><td>Each step flips the sign of \(w\) without shrinking it (\(|1 - \eta a| = 1\))</td></tr>
    <tr><td>Too large<br />(\(\eta \gt 2/a\))</td><td>Loss explodes and overflows to <code>NaN</code> / <code>Inf</code></td><td>Each overshoot lands higher up the opposite wall than where it started</td></tr>
  </tbody>
</table>
<p>
  A real neural network's loss landscape is not a symmetric cereal bowl—it is a narrow, sheer-walled canyon whose floor slopes gently toward the valley. A stride large enough to make progress along the flat canyon floor will slam you back and forth off the steep walls—the exact overshoot mechanism behind sudden <strong>loss spikes</strong> that force frontier training runs to roll back checkpoints. That is why LLM training pairs two safeguards: <strong>learning-rate warmup</strong> (tiny, cautious steps while the early terrain is wildest, followed by gradual <strong>cosine decay</strong>) and an adaptive optimizer like <strong>AdamW</strong>, which blends momentum with per-parameter step scaling so \(\eta\) acts as a target step scale rather than a raw multiplier on the gradient.
</p>

<h3>6. The complete training loop &amp; three numbers to keep in your head</h3>
<p>
  Every LLM training run—from a laptop experiment to a 100,000-GPU cluster—repeats the exact same six-step heartbeat:
  (1) fetch a <strong>mini-batch</strong> of input token IDs and next-token targets;
  (2) run the forward pass to compute logits;
  (3) apply Softmax and cross-entropy loss \(\mathcal{L}\);
  (4) clear the previous step's accumulated gradients (<code>zero_grad</code>);
  (5) backpropagate through the graph to compute fresh gradients (<code>backward</code>);
  (6) nudge every parameter downhill with the optimizer (<code>step</code>).
</p>
<p>
  Industrial-scale training wraps systems engineering around that core—splitting work across GPUs (parallelism), using low-precision formats (BF16/FP8/FP4), and saving activation memory—so giant models fit inside finite GPU memory. Three back-of-the-envelope numbers anchor almost every engineering calculation in the rest of this book:
</p>
<table class="tbl small">
  <thead><tr><th>Quantity</th><th>Rule-of-thumb value</th><th>What it decides</th></tr></thead>
  <tbody>
    <tr><td>Training compute per token</td><td>\(\approx 6N\) FLOPs for \(N\) dense parameters (\(2N\) forward + \(4N\) backward)</td><td>Total compute (\(C \approx 6ND\) for \(D\) training tokens) and GPU-hours</td></tr>
    <tr><td>Training VRAM per parameter</td><td>\(\approx 16\) bytes in mixed-precision AdamW (\(2\) B BF16 weight + \(2\) B BF16 gradient + \(4\) B FP32 master copy + \(8\) B FP32 optimizer moments)</td><td>Whether a model fits on your GPUs before activations</td></tr>
    <tr><td>Self-attention compute</td><td>Scales with \(T^2\) (from the \(T \times T\) matrix \(QK^{\top}\))</td><td>Why long context windows get expensive fast</td></tr>
  </tbody>
</table>
<p>
  Put that second number to work right away: training a 70B-parameter model requires \(70\text{B} \times 16\text{ bytes} \approx 1.1\text{ TB}\) of VRAM for weights, gradients, and optimizer states alone—before activations—which is why it cannot fit on a single 80 GB H100 or 192 GB B200 GPU.
</p>

<h3>7. How we got here: five turning points (2012–2017)</h3>
<p>
  Modern LLMs did not drop out of thin air. Five breakthroughs in five years assembled the exact toolkit you just read:
</p>
<table class="tbl small">
  <thead><tr><th>Year</th><th>Landmark</th><th>Why it changed everything</th></tr></thead>
  <tbody>
    <tr><td>2012</td><td><strong>AlexNet</strong></td><td>Two gaming GPUs in a bedroom crushed a decade of hand-engineered vision rules—proving end-to-end gradient descent + GPU matrix math wins at scale</td></tr>
    <tr><td>2014</td><td><strong>Seq2Seq + Bahdanau Attention</strong></td><td>Showed neural networks could translate variable-length sentences by letting each output word dynamically attend back to relevant input words</td></tr>
    <tr><td>2015</td><td><strong>ResNet &amp; Normalization</strong></td><td>Residual skip connections (where branch gradients sum) and normalization made 100+ layer networks trainable without vanishing gradients</td></tr>
    <tr><td>2016</td><td><strong>AlphaGo</strong></td><td>Defeated 18-time world Go champion Lee Sedol with moves humans thought were errors—proving learned value estimates plus search can surpass human intuition</td></tr>
    <tr><td>2017</td><td><strong><em>Attention Is All You Need</em></strong></td><td>Threw out sequential recurrence entirely and stacked pure attention + feed-forward blocks—the Transformer architecture that made massive parallel pretraining possible</td></tr>
  </tbody>
</table>
<p>
  Almost every frontier innovation since 2017 builds directly on that spine: training across trillions of tokens of web text and code, waking only a small slice of weights per token with Mixture-of-Experts sparsity, and compressing arithmetic down to FP8 and FP4. Even 2025–2026 reasoning models—which spend extra test-time tokens checking their own math and code via reinforcement learning—are modern descendants of AlphaGo's insight that trading extra search compute at answer time beats one-shot intuition.
</p>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">If a model's predicted probability for the true next token drops from \(p = 0.50\) to \(p = 0.01\), how does its cross-entropy loss \(\mathcal{L} = -\ln p\) change?</p>
  <ul class="opts">
    <li>It rises linearly by \(0.49\), matching the drop in probability</li>
    <li>It drops from \(\approx 0.693\) to \(0.01\), tracking the probability</li>
    <li>It stays unchanged, because Softmax outputs are shift-invariant</li>
    <li data-ok>It jumps from \(\approx 0.693\) to \(\approx 4.605\), heavily penalizing misses</li>
  </ul>
  <p class="why">
    \(-\ln(0.50) \approx 0.693\) and \(-\ln(0.01) = \ln(100) \approx 4.605\). Because \(-\ln p \to +\infty\) as \(p \to 0\), cross-entropy punishes low probability on the right token far harder than linear error.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">In attention, \(Q\) and \(K\) both have shape \(T \times d_k\) (where \(T\) is sequence length). What is the shape of \(QK^{\top}\), and why does it matter?</p>
  <ul class="opts">
    <li>\(d_k \times d_k\), so attention cost scales only with feature width</li>
    <li data-ok>\(T \times T\), so attention cost grows quadratically with length</li>
    <li>\(T \times d_k\), matching the input matrix shapes of \(Q\) and \(K\)</li>
    <li>\(1 \times T\), because only the final prompt token gets scored</li>
  </ul>
  <p class="why">
    Transposing \(K\) gives shape \(d_k \times T\), so \((T \times d_k)(d_k \times T) = T \times T\). Every position scores every other position, so doubling context length \(T\) quadruples the entries in that attention matrix.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">A variable in a computation graph feeds two downstream branches that both contribute to the final loss. How must backpropagation combine the gradients returning from those two branches?</p>
  <ul class="opts">
    <li data-ok>Add the gradients returning from both downstream branches</li>
    <li>Keep only the gradient from whichever branch finishes last</li>
    <li>Take the larger of the two branch gradients and drop the rest</li>
    <li>Average the two branch gradients so the update stays bounded</li>
  </ul>
  <p class="why">
    By the multivariable chain rule, nudging a shared variable perturbs every downstream path simultaneously, so its total derivative is the <em>sum</em> of the branch contributions (just like \(12 + 16 = 28\) in our worked example).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">For the 1D parabola \(\mathcal{L}(w) = \frac{1}{2}a w^2\) (with \(a \gt 0\)), gradient descent updates \(w \leftarrow (1 - \eta a)w\). What happens if you choose a learning rate \(\eta \gt 2/a\)?</p>
  <ul class="opts">
    <li>Convergence runs twice as fast with no overshoot or drift</li>
    <li>Weights freeze in place because the slope shrinks to zero</li>
    <li data-ok>Bounces grow wider across zero until values explode to <code>NaN</code></li>
    <li>Gradient descent automatically halves \(\eta\) on the next step</li>
  </ul>
  <p class="why">
    When \(\eta \gt 2/a\), \(1 - \eta a \lt -1\) (so \(|1 - \eta a| \gt 1\)): \(w\) flips sign and grows in magnitude on every single update until overflowing to <code>NaN</code>—the exact mechanism behind learning-rate divergence in deep networks.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Under the standard mixed-precision AdamW baseline, roughly how much GPU memory (VRAM) does a 10B-parameter model need for weights, gradients, and optimizer states before activations?</p>
  <ul class="opts">
    <li>\(\approx 20\text{ GB}\), counting only BF16 weights (\(2\) bytes/param)</li>
    <li>\(\approx 40\text{ GB}\), counting BF16 weights and grads (\(4\) bytes/param)</li>
    <li>\(\approx 80\text{ GB}\), counting FP32 weights and grads (\(8\) bytes/param)</li>
    <li data-ok>\(\approx 160\text{ GB}\), counting full AdamW state (\(16\) bytes/param)</li>
  </ul>
  <p class="why">
    Mixed-precision AdamW stores \(2\) bytes/param for BF16 weights, \(2\) bytes for BF16 gradients, \(4\) bytes for the FP32 master copy, and \(8\) bytes for the two FP32 optimizer moments—totaling \(16\) bytes/param, or \(10\text{B} \times 16\text{ bytes} \approx 160\text{ GB}\) before activations.
  </p>
</div>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Ready for Chapter 01?</h4>
  <p>
    Check four things from memory: (1) Why can logits not be used directly as probabilities, and why do we subtract \(\max_j z_j\) before Softmax? (2) What shape is \(QK^{\top}\), and why does long context get expensive? (3) Why must split-branch gradients be summed in reverse order, and what happens when \(\eta \gt 2/a\)? (4) What do the \(6N\) FLOP/token and \(16\)-byte/param rules of thumb tell you about training scale? If all four feel natural, jump straight into Chapter 01.
  </p>
</section>

`

});
