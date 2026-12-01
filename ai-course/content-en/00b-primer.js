/* content-en/00b-primer.js — Module P: Primer */

COURSE.registerEn({

  id: "mP",

  title: "Primer",

  tags: ["Beginner", "Must read", "Core concepts", "Karpathy style"],

  body: String.raw`
<p class="lead">
  This lecture covers the core training and inference pipeline: how a model maps text to token IDs and unnormalized logits, converts logits into a probability distribution via Softmax, and updates its parameters via cross-entropy loss and backpropagation.
  Runnable code and numerical walkthroughs live in Appendix F; here we establish the exact concepts, inputs, outputs, and failure modes.
</p>

<h3>1. First, watch one full LLM request: what problem does each step solve?</h3>
<p>
  View the course as a single end-to-end dataflow pipeline. Because neural networks only operate on numbers, text is first converted into integer <strong>token IDs</strong> (vocabulary indices) and then into <strong>embedding vectors</strong> (learned lists of numbers encoding each token's features). Those vectors pass through Transformer layers (using a <strong>KV Cache</strong> in GPU memory, or <strong>VRAM</strong>, to store past keys/values so they are not recomputed), project to unnormalized scores (<strong>logits</strong>), normalize into probabilities, and sample one new token at a time (<strong>autoregressive decoding</strong>). Every subsequent module examines one stage of this pipeline in detail.
</p>
<table class="tbl small">
  <thead><tr><th>What the user sees</th><th>What happens inside the model</th><th>Where this course covers it</th><th>Engineering issue to remember first</th></tr></thead>
  <tbody>
    <tr><td>You type a sentence</td><td>Text is split into discrete token IDs</td><td>02 · Tokenization</td><td>Context window capacity and token billing scale with token count</td></tr>
    <tr><td>The model reads the context</td><td>Token IDs map to dense embedding vectors and pass through Attention + FFN layers</td><td>03–04 · Attention / Transformer</td><td>KV Cache and activation memory scale with sequence length</td></tr>
    <tr><td>The model offers candidates</td><td>Output logits are normalized via Softmax into a next-token probability distribution</td><td>01 / 08 · Probability / Inference</td><td>Temperature and sampling filters (top-k / top-p) reshape distribution entropy</td></tr>
    <tr><td>The model keeps writing</td><td>Each sampled token is appended to the context for the next autoregressive step until EOS</td><td>08 / 19 · Serving / Agents</td><td>Time-to-first-token (TTFT), KV Cache reuse, tool calls, and retry logic</td></tr>
    <tr><td>You judge whether it improved</td><td>Outputs are measured on fixed benchmarks and objective metrics</td><td>09 / 20 · Evaluation / Safety</td><td>Never rely on model self-evaluation; use reproducible, leak-free metrics</td></tr>
  </tbody>
</table>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Real-world trace: typing one sentence into an LLM</h4>
  <p>
    Suppose you input <code>"The capital of France is"</code>. Five operations execute under the hood:
    <strong>1. Tokenization</strong> splits the prompt into 5 integer token IDs;
    <strong>2. Embedding lookup &amp; forward pass</strong> maps those IDs to vectors and transforms them through \(L\) Transformer blocks into a hidden state;
    <strong>3. Output projection (logits)</strong> assigns an unnormalized real-valued score (logit) to every token in the ~100,000-token vocabulary (e.g., <code>"Paris"</code> = 9.2, <code>"Lyon"</code> = 4.1, <code>"the"</code> = 2.0);
    <strong>4. Softmax normalization</strong> converts logits into probabilities summing to 1, giving <code>"Paris"</code> roughly 99.2%;
    <strong>5. Cross-entropy loss &amp; backpropagation (during training)</strong> — if an untrained model assigns <code>"Paris"</code> only 10% probability, cross-entropy loss imposes a high negative log-likelihood loss (\(-\ln 0.1 \approx 2.30\)), and backpropagation computes parameter gradients to increase <code>"Paris"</code>'s logit on future steps.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>A math-free baseline check to run first</h4>
  <p>
    Pick any model you use regularly and record four runs of the same prompt: <strong>short context, long context, low temperature, high temperature</strong>. Log four numbers: input token count, output token count, end-to-end latency, and whether a retry was required.
    These four measurements map directly to tokenization efficiency, KV Cache memory, sampling variance, and evaluation reliability.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>How to read this module</h4>
  <p>
    On a first pass, read the main sections and skip collapsible blocks marked Optional. For each stage, verify you can state five things: its mathematical role, why it is necessary, its input tensor/data, its output, and its primary failure mode.
  </p>
  <p>
    By the end of this lecture, you should be able to explain five core principles:
    <strong>(1)</strong> why backpropagation must traverse the computation graph in reverse topological order (downstream before upstream);
    <strong>(2)</strong> why a node with multiple downstream branches must accumulate (sum) incoming gradients rather than overwrite them;
    <strong>(3)</strong> why language models output a probability distribution over the vocabulary rather than a single deterministic word;
    <strong>(4)</strong> why cross-entropy loss penalizes confident wrong predictions logarithmically;
    <strong>(5)</strong> why the learning rate determines whether gradient descent converges, oscillates, or diverges into <code>NaN</code>.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Key takeaways: three rules first</h4>
  <p>
    First, the loss function outputs a single scalar measuring prediction error; lower loss means higher probability assigned to the ground-truth token.
    Second, when one variable feeds multiple downstream branches in a computation graph, its total gradient is the sum of the gradients returned by all branches.
    Third, backpropagation must execute in reverse topological order: a node can propagate gradients upstream only after all of its downstream dependencies have finished.
  </p>
</section>

<h3>2. The big picture: from input text to parameter update</h3>
<div class="flow">
  <div class="nd">Natural language</div><div class="ar">→</div>
  <div class="nd">Token ID sequence</div><div class="ar">→</div>
  <div class="nd">Embedding lookup</div><div class="ar">→</div>
  <div class="nd hi">Forward pass</div><div class="ar">→</div>
  <div class="nd">Logits</div><div class="ar">→</div>
  <div class="nd">Softmax probabilities</div><div class="ar">→</div>
  <div class="nd">Cross-entropy loss</div><div class="ar">→</div>
  <div class="nd hi">Backpropagation (gradients)</div><div class="ar">→</div>
  <div class="nd">Optimizer step</div>
</div>
<p>
  This entire course unpacks that nine-step pipeline. Every architecture variant or optimization technique in later modules modifies or accelerates one box in this chain.
  Keep the dataflow order clear: tokenize, embed, compute forward pass, project to logits, normalize via Softmax, evaluate cross-entropy loss, backpropagate gradients, and update parameters with an optimizer.
</p>

<h3>3. Partial derivatives, the chain rule, and backpropagation</h3>
<p>
  Training minimizes a scalar objective called the <strong>loss function</strong> (\(\mathcal{L}\)), which measures how far the model's predictions are from the ground-truth targets. To reduce \(\mathcal{L}\), we need to know how each trainable parameter \(w_i\) affects \(\mathcal{L}\).
</p>
<p>
  <strong>From partial derivatives to gradients:</strong> Hold all other parameters fixed and nudge a single parameter \(w_i\) by an infinitesimal amount \(\Delta w_i\). The resulting rate of change in the loss, \(\frac{\partial \mathcal{L}}{\partial w_i} = \lim_{\Delta w_i \to 0} \frac{\Delta \mathcal{L}}{\Delta w_i}\), is the <strong>partial derivative</strong> of \(\mathcal{L}\) with respect to \(w_i\). Its sign tells you whether increasing \(w_i\) raises or lowers the loss (so gradient descent moves in the opposite, negative direction), and its magnitude tells you how sensitive \(\mathcal{L}\) is to \(w_i\). Collecting the partial derivatives of every parameter into one vector gives the <strong>gradient</strong> \(\nabla_\theta \mathcal{L}\).
</p>
<p>
  <strong>From the chain rule to backpropagation:</strong> A neural network is a composition of functions: \(x \xrightarrow{f_1} h \xrightarrow{f_2} \mathcal{L}\). Nudging \(x\) shifts the intermediate value \(h\), which in turn shifts \(\mathcal{L}\). By the <strong>chain rule</strong>, the total sensitivity of \(\mathcal{L}\) to \(x\) is the product of local sensitivities along the path: \(\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial h} \cdot \frac{\partial h}{\partial x}\). <strong>Backpropagation</strong> applies this chain rule systematically from the scalar loss \(\mathcal{L}\) backwards through the <strong>computation graph</strong> (a graph of operations and intermediate values), caching and reusing each upstream factor \(\frac{\partial \mathcal{L}}{\partial h}\) so every parameter's gradient is computed in a single backward pass. It is governed by three strict rules:
</p>
<ul>
  <li><strong>Branch gradients sum (multivariable chain rule).</strong> Suppose a node \(x\) splits into two downstream paths \(a(x)\) and \(b(x)\) that both feed \(\mathcal{L}(a, b)\) (e.g., a residual connection or a shared weight). Nudging \(x\) perturbs both \(a\) and \(b\), so by the multivariable chain rule the total derivative is the sum of both paths: \(\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial a}\frac{\partial a}{\partial x} + \frac{\partial \mathcal{L}}{\partial b}\frac{\partial b}{\partial x}\). In code, incoming gradients must be accumulated (<code>+=</code>), never overwritten (<code>=</code>).</li>
  <li><strong>Traverse in reverse topological order.</strong> A node cannot compute \(\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y}\frac{\partial y}{\partial x}\) until it has received the full upstream factor \(\frac{\partial \mathcal{L}}{\partial y}\) from every downstream consumer of \(y\). Therefore, backpropagation must wait until all downstream dependencies of a node have completed before propagating gradients to its inputs.</li>
  <li><strong>The computation graph must be a Directed Acyclic Graph (DAG).</strong> If the graph contained a cycle, neither forward evaluation nor backward differentiation would have a terminal base case, creating a non-terminating circular dependency. Iterative processes (such as RNNs or autoregressive decoding) are represented by <strong>unrolling</strong> each time step into its own distinct node copy, keeping the graph strictly acyclic.</li>
</ul>
<p>
  Input: all trainable parameters \(\theta\) and the current batch of token IDs and targets. Output: the gradient \(\nabla_\theta \mathcal{L}\) for every parameter.
  Failure mode: overwriting instead of accumulating at a branch drops part of the gradient and skews parameter updates; violating reverse topological order passes incomplete gradients upstream.
</p>

<div class="acc" data-t="Optional · Second pass: engineering implementation of gradient accumulation and reverse order" data-badge="Optional">
  <div class="acc-body">
    <p>
      In modern autograd frameworks (such as PyTorch), these two rules map directly to two mechanisms:
      (1) <strong>Gradient accumulation</strong> — tensor <code>.grad</code> buffers use additive semantics (<code>+=</code>) during <code>loss.backward()</code>, which naturally handles multi-branch summing and is why you must call <code>optimizer.zero_grad()</code> before each new step;
      (2) <strong>Reverse topological traversal</strong> — the forward pass records operation dependencies in a DAG, and <code>backward()</code> executes vector-Jacobian products (VJPs) strictly in reverse topological order.
    </p>
  </div>
</div>

<h3>4. Why the topological order cannot be reversed</h3>
<p>
  The forward pass and backward pass have opposite data dependencies. The forward pass evaluates nodes sequentially from inputs through linear layers, nonlinearities, and normalizations to produce the scalar loss \(\mathcal{L}\). The backward pass starts at \(\mathcal{L}\) (with \(\frac{\partial \mathcal{L}}{\partial \mathcal{L}} = 1\)) and applies the chain rule in reverse.
</p>
<p>
  If an intermediate <strong>activation</strong> \(h\) (the output values produced by a layer during the forward pass) feeds two downstream nodes \(y_1, y_2\), its gradient is \(\frac{\partial \mathcal{L}}{\partial h} = \frac{\partial \mathcal{L}}{\partial y_1}\frac{\partial y_1}{\partial h} + \frac{\partial \mathcal{L}}{\partial y_2}\frac{\partial y_2}{\partial h}\). Only after both \(y_1\) and \(y_2\) finish returning their terms can \(h\) propagate the complete gradient to earlier layers.
  Failure mode: triggering a node's backward rule before all downstream consumers have reported produces truncated gradients, causing parameter updates to move in the wrong direction and stalling convergence.
</p>

<h3>5. A minimal scalar autograd engine and industrial frameworks share the same core</h3>
<p>
  In a minimal educational autograd engine (such as Karpathy's micrograd), each node in the computation graph stores a scalar value <code>data</code>, its gradient <code>grad</code>, and a local <code>_backward</code> closure. Addition distributes the incoming gradient unchanged (local derivative \(1\)); multiplication scales the incoming gradient by the other operand's value. Calling backward topologically sorts the DAG and invokes each node's <code>_backward</code> in reverse order.
</p>
<p>
  Industrial frameworks (PyTorch, JAX) implement the exact same mathematical algorithm. The difference is purely systems engineering: instead of tracking one scalar at a time, they pack millions of numbers into multi-dimensional arrays called <strong>tensors</strong> (generalizing 1D vectors and 2D matrices) and execute batched matrix multiplications (<strong>GEMM</strong>, General Matrix Multiply) across thousands of parallel GPU/TPU cores.
  The full implementation and numerical gradient-checking walkthrough are in Appendix F.
</p>

<h3>6. From logits to Softmax probabilities to cross-entropy loss</h3>
<p>
  The final linear projection (LM Head) outputs a real-valued score called a <strong>logit</strong> \(z_i \in (-\infty, +\infty)\) for each token in the vocabulary. Because logits can be negative and do not sum to 1, they cannot be interpreted directly as probabilities.
</p>
<p>
  <strong>Softmax</strong> converts the logit vector into a valid probability distribution: \(p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}\). It has two key properties: (1) it is monotonic and sensitive to logit differences — larger gaps between logits produce exponentially larger probability ratios; (2) it is shift-invariant — adding or subtracting a constant \(c\) from every logit leaves all probabilities unchanged (implementations subtract \(\max_j z_j\) before exponentiating to prevent floating-point overflow).
</p>
<p>
  Finally, <strong>cross-entropy loss</strong> (negative log-likelihood) evaluates how much probability the model assigned to the ground-truth next token: \(\mathcal{L} = -\ln P(y_{\text{true}})\). Taking the logarithm converts tiny products of sequence probabilities \(\prod_t P(x_t \mid x_{\lt t})\) into numerically stable sums \(\sum_t \ln P(x_t \mid x_{\lt t})\) that do not underflow to zero, and the leading minus sign turns maximizing probability into minimizing loss. Two reference anchors build intuition: if the ground-truth token receives \(P = 0.5\), the loss is \(-\ln(0.5) \approx 0.693\); if it receives only \(P = 0.01\), the loss jumps to \(-\ln(0.01) \approx 4.605\). As \(P \to 0\), the loss grows without bound, driving the gradient to push the target token's logit up and competing logits down.
</p>
<p>
  Input: a vocabulary-length vector of logits and the ground-truth token index. Output: the scalar cross-entropy loss and the gradient with respect to logits (\(\mathbf{p} - \mathbf{y}\)).
  A complete three-candidate numerical walkthrough is in Appendix F.
</p>

<h3>7. Learning rate decides whether optimization converges, oscillates, or diverges</h3>
<p>
  Once gradients \(\nabla_\theta \mathcal{L}\) are computed, standard <strong>gradient descent</strong> updates parameters in the negative gradient direction: \(\theta_{\text{new}} = \theta_{\text{old}} - \eta \nabla_\theta \mathcal{L}\). The gradient gives the direction of steepest descent; the <strong>learning rate</strong> (\(\eta\)) sets the step size.
</p>
<table class="tbl small">
  <thead><tr><th>Learning rate regime</th><th>Observed training behavior</th><th>Mathematical cause</th></tr></thead>
  <tbody>
    <tr><td>Too small</td><td>Loss decreases monotonically but converges very slowly</td><td>Update magnitude is tiny relative to distance to the minimum</td></tr>
    <tr><td>Critical / borderline</td><td>Loss oscillates back and forth across the minimum without settling</td><td>Single update overshoots the local curvature trough to the opposite side</td></tr>
    <tr><td>Too large</td><td>Loss diverges rapidly and overflows to <code>NaN</code> / <code>Inf</code></td><td>Step size exceeds the local quadratic stability bound, causing gradient explosion</td></tr>
  </tbody>
</table>
<p>
  Neural network loss landscapes are highly anisotropic: <strong>curvature</strong> (how sharply the loss bends along a parameter direction, measured mathematically by the eigenvalues of the second-derivative Hessian matrix) varies by orders of magnitude across directions. A learning rate that is safe along flat directions can cause divergence along steep directions. This is why modern LLM training uses <strong>learning rate warmup</strong> (starting with a very small \(\eta\) during early high-curvature steps) followed by cosine decay.
</p>

<h3>8. Putting it together: the full training loop</h3>
<p>
  Combining these components yields the standard six-step training iteration:
  (1) fetch a <strong>mini-batch</strong> (a small slice of training sequences processed in parallel) of input token IDs and target token IDs;
  (2) run the forward pass to compute logits;
  (3) apply Softmax and compute cross-entropy loss \(\mathcal{L}\);
  (4) call <code>optimizer.zero_grad()</code> to clear accumulated gradients from the previous step;
  (5) call <code>loss.backward()</code> to compute parameter gradients via reverse-mode autodiff;
  (6) call <code>optimizer.step()</code> to update parameters using the learning rate and gradients.
</p>
<p>
  Input: a mini-batch of input sequences and ground-truth next-token targets. Output: updated model parameters.
  Failure modes: forgetting <code>zero_grad()</code> accumulates stale gradients across steps and corrupts the update direction; setting the learning rate too high causes divergence and <code>NaN</code> loss.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>How this connects to industrial-scale training</h4>
  <p>
    A minimal autograd script and a multi-node GPU cluster execute the exact same mathematical loop: forward pass to scalar loss, reverse topological backpropagation to parameter gradients, and optimizer update.
    Industrial-scale training adds systems engineering around this core — tensor/pipeline/data parallelism, mixed precision (BF16/FP8), FlashAttention, and activation checkpointing — to fit larger models into finite VRAM and maximize hardware utilization.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Which operation is NOT executed inside every iteration of the standard training loop?</p>
  <ul class="opts">
    <li>Running the forward pass to compute logits</li>
    <li>Computing cross-entropy loss</li>
    <li data-ok>Re-initializing all model parameters to random values</li>
    <li>Clearing prior gradients, backpropagating, and calling optimizer.step()</li>
  </ul>
  <p class="why">
    Parameter initialization happens once before training starts. Each training step only runs: batch fetch, forward pass, loss computation, zero_grad(), backward(), and optimizer.step().
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">A variable in the computation graph feeds two downstream branches that both contribute to the final scalar loss. How must backpropagation handle the gradients returning from those two branches?</p>
  <ul class="opts">
    <li>Keep only the gradient from whichever branch finishes last</li>
    <li>Take the element-wise maximum of the two gradients</li>
    <li data-ok>Sum (accumulate) the gradients returned by both branches</li>
    <li>Compute only the primary branch and ignore the secondary branch</li>
  </ul>
  <p class="why">
    By the multivariable chain rule, a node's total derivative with respect to the loss is the sum of the partial contributions from all downstream paths. Overwriting instead of accumulating drops gradient terms and biases updates.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Why must backpropagation wait until all downstream consumers of a node have finished before propagating gradients upstream from that node?</p>
  <ul class="opts">
    <li>To reduce peak activation memory during the forward pass</li>
    <li data-ok>Because the node must accumulate all downstream gradient contributions before passing the complete chain-rule factor upstream</li>
    <li>So matrix multiplications across different layers can run in parallel</li>
    <li>To dynamically remove cycles from the computation graph at runtime</li>
  </ul>
  <p class="why">
    Backward dependencies run in reverse topological order. Propagating from a node before all downstream branches report sends an incomplete gradient upstream.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">If you forget to call <code>zero_grad()</code> between consecutive steps, or if you set the learning rate too high, what are the most likely symptoms?</p>
  <ul class="opts">
    <li>Training slows down, but the update direction becomes more accurate</li>
    <li>Parameters stop updating and the loss remains constant</li>
    <li data-ok>Uncleared gradients accumulate across steps and skew updates; an excessive learning rate causes oscillation or divergence to NaN</li>
    <li>The loss immediately drops to zero</li>
  </ul>
  <p class="why">
    Omitting <code>zero_grad()</code> adds previous steps' gradients into the current step (unless intentionally performing gradient accumulation for a larger effective batch), distorting the update direction. Too large a learning rate overshoots local curvature bounds, causing gradient explosion and <code>NaN</code>/<code>Inf</code> overflow.
  </p>
</div>
<h3>9. Three formulas you should be able to derive</h3>

<p>Lecture 01 uses these three repeatedly. Derive them once here and you will not stop to look them up later.</p>

<p><strong>(1) The chain rule of conditional probability.</strong> From the definition \(p(a\mid b)=p(a,b)/p(b)\), split the joint distribution one factor at a time:</p>

\[ p(x_1,\dots,x_T)=\prod_{t=1}^{T}p(x_t\mid x_{\lt t}) \]

<p>That is exactly what a language model does: turn "generate a whole passage" into "generate one token at a time".</p>

<p><strong>(2) Cross-entropy and perplexity.</strong> For a sequence of length \(T\), the mean negative log-likelihood is</p>

\[ \mathcal{L}=-\frac{1}{T}\sum_{t=1}^{T}\log p(x_t\mid x_{\lt t}) \]

<p>Perplexity is \(\mathrm{PPL}=e^{\mathcal{L}}\). Read it as "how many equally likely candidates the model hesitates among".</p>

<p><strong>(3) The chain rule for derivatives.</strong> If \(L\) depends on an intermediate \(y\), and \(y\) depends on a parameter \(w\), then</p>

\[ \frac{\partial L}{\partial w}=\frac{\partial L}{\partial y}\cdot\frac{\partial y}{\partial w} \]

<p>Backpropagation is just this rule applied backwards over the computation graph. Nothing else is added.</p>

<h3>10. Three numbers to keep in your head</h3>

<p>Every cost estimate later starts from these.</p>

<table class="tbl">
  <thead><tr><th>Quantity</th><th>Typical value</th><th>What it is for</th></tr></thead>
  <tbody>
    <tr><td>Training compute per token</td><td>about \(6N\) FLOPs for \(N\) parameters</td><td>estimate total FLOPs and accelerator hours</td></tr>
    <tr><td>Training memory per parameter</td><td>about 16 bytes (bf16 weights plus fp32 moments)</td><td>decide whether a model fits on one device</td></tr>
    <tr><td>Attention compute</td><td>grows with the square of sequence length \(T\)</td><td>explain why long context is expensive</td></tr>
  </tbody>
</table>

<h3>11. Historical markers: 2012 to 2017</h3>

<p>The methods in this course did not appear from nowhere; they stand on five turns.</p>

<table class="tbl">
  <thead><tr><th>Year</th><th>Turn</th><th>What it left behind</th></tr></thead>
  <tbody>
    <tr><td>2012</td><td>Deep convolutional networks win large-scale image recognition</td><td>end-to-end training beats hand-crafted features</td></tr>
    <tr><td>2014</td><td>Sequence-to-sequence models with an early form of attention</td><td>one framework for variable-length input and output</td></tr>
    <tr><td>2015</td><td>Residual connections and batch normalisation</td><td>deep networks can be trained reliably</td></tr>
    <tr><td>2016</td><td>Reinforcement learning systems beat humans at board games</td><td>the search-plus-learning pattern</td></tr>
    <tr><td>2017</td><td>The Transformer paper</td><td>attention as the backbone; parallel training</td></tr>
  </tbody>
</table>

<p>Almost everything after 2017 can be read as adding constraints on the line "attention plus scale": positional encoding, sparsity, quantisation, and search at inference time.</p>

<h3>12. Probability and sampling: from logits to output</h3>

<p>Earlier we said the model emits a probability table. Where that table comes from and how it is used deserves a full pass, because every sampling parameter later builds on it.</p>

<p>Step one is scoring. The last layer gives a real number \(z_i\) for every vocabulary item, called a logit. A logit can be negative and has no upper bound, so it cannot be used as a probability.</p>

<p>Step two is normalisation. Softmax turns logits into positive numbers that sum to one:</p>

\[ p_i=\frac{\exp(z_i)}{\sum_j \exp(z_j)} \]

<p>Step three is picking. Take the largest probability (greedy) or draw randomly by probability (sampling). Greedy is stable but repetitive; sampling is varied but can drift - which is why temperature and top-p exist.</p>

<p>Of the three steps, the second is the one that breaks in code: \(\exp\) overflows for large inputs, so real implementations subtract the maximum logit first. The result is unchanged; the overflow disappears. You will see this trick in almost every inference stack.</p>

<h3>13. Vectors and matrices: get the dimension bookkeeping right</h3>

<p>Almost every bug inside a Transformer is a dimension mismatch. Three rules cover most of it.</p>

<table class="tbl">
  <thead><tr><th>Operation</th><th>Requirement</th><th>Result shape</th></tr></thead>
  <tbody>
    <tr><td>Matrix product \(AB\)</td><td>columns of \(A\) equal rows of \(B\)</td><td>rows of \(A\) by columns of \(B\)</td></tr>
    <tr><td>Transpose \(A^{\top}\)</td><td>none</td><td>rows and columns swapped</td></tr>
    <tr><td>Element-wise product</td><td>same shape on both sides</td><td>unchanged</td></tr>
  </tbody>
</table>

<p>Take one attention head: the query matrix \(Q\) has shape \(T\times d_k\) and the key matrix \(K\) the same, \(T\times d_k\). To score every pair you need \(QK^{\top}\), which gives \(T\times T\) - that \(T\times T\) is precisely the cost of "every position looking at every position", and the reason long context is expensive.</p>

<p>Multiply by the value matrix \(V\) of shape \(T\times d_v\): \(T\times T\) times \(T\times d_v\) gives \(T\times d_v\), back to sequence length by feature size. The whole attention is two matrix products and one softmax. There is no other magic.</p>

<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Worked example: 2x2 attention</h4>
  <p>Set \(T=2\), \(d_k=2\), \(Q=\begin{bmatrix}1&0\\0&2\end{bmatrix}\) and \(K=\begin{bmatrix}1&1\\0&1\end{bmatrix}\). First \(QK^{\top}=\begin{bmatrix}1&1\\0&2\end{bmatrix}\), then scale by \(\sqrt{d_k}=\sqrt{2}\) and softmax each row to get weights, then multiply \(V\). Pen and paper are enough, and after one pass every symbol in the formula has a known position.</p>
</section>

<h3>14. Gradient descent: why the learning rate comes first</h3>

<p>The gradient says which direction to move; the learning rate says how far. When both are wrong, tune the learning rate first, because its effect is more direct and easier to observe.</p>

<p>The plain update is \(\theta\leftarrow\theta-\eta\nabla\mathcal{L}(\theta)\). Too small and the loss crawls; too large and it bounces across the optimum or diverges. A practical test: multiply the rate by ten, run a hundred steps, and if the loss starts oscillating or turns into NaN you have crossed the boundary.</p>

<p>Real training rarely uses plain descent; it uses a momentum variant such as AdamW, which scales the step per parameter. The "learning rate" is then an upper bound rather than an absolute step, which is why numbers from different models are not comparable.</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>You should be able to answer</h4>
  <p>(1) Why can logits not be used as probabilities? (2) What shape is \(QK^{\top}\), and why is long context expensive? (3) What do too-large and too-small learning rates each look like? Three answers means you are ready for lecture one.</p>
</section>

`

});
