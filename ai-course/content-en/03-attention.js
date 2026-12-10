/* content-en/03-attention.js — Module 03: Attention mechanisms */

COURSE.registerEn({

  id: "m3",

  title: "Attention",

  tags: ["Core", "Math", "Must do"],

  body: String.raw`
<p class="lead">
  Read the sentence <code>The animal didn't cross the street because it was too tired</code>. To predict what comes next, the model has to solve one instant puzzle: does <code>"it"</code> point to <code>"animal"</code> or <code>"street"</code>? <strong>Attention</strong> is the routing mechanism that lets every token scan earlier tokens, score how relevant each one is, and blend their information into an updated vector. This chapter builds scaled dot-product attention, causal masking, multi-head attention (MHA), KV caching with GQA, and Rotary Position Embedding (RoPE) from the ground up—starting from small pen-and-paper numbers and rising to the full 4D matrix flow.
</p>

<h3>1. Scaled dot-product attention: why Q, K, and V?</h3>
<p>
  Why not just compare raw word embeddings directly with a dot product \(XX^\top\)? Because <code>"it"</code> and <code>"animal"</code> do not look alike as standalone words—comparing them raw would score low, while <code>"it"</code> compared against itself would always win.
  Instead, self-attention multiplies each token's embedding vector (stacked into \(X \in \mathbb{R}^{T \times d}\)) by three learned weight matrices \(W_Q, W_K \in \mathbb{R}^{d \times d_k}\) and \(W_V \in \mathbb{R}^{d \times d_v}\), splitting every token into three distinct roles:
</p>
<ul>
  <li><strong>Query (\(Q = XW_Q\))</strong>: what the current token is searching for (e.g., <code>"it"</code> asking <em>"which earlier singular noun am I referring to?"</em>);</li>
  <li><strong>Key (\(K = XW_K\))</strong>: the index label each token advertises (e.g., <code>"animal"</code> advertising <em>"I am an animate singular noun"</em>);</li>
  <li><strong>Value (\(V = XW_V\))</strong>: the actual content each token hands over once its Key matches a Query (<em>"a tired creature"</em>).</li>
</ul>
<p>
  Splitting those three roles breaks symmetry and lets very different words route information to each other. With \(Q, K \in \mathbb{R}^{T \times d_k}\) and \(V \in \mathbb{R}^{T \times d_v}\), Vaswani et al. (2017) wrote <span class="t" data-tterm="Scaled dot-product attention" data-d="Computing compatibility scores QK^T / sqrt(d_k), normalizing each row with Softmax, and taking the weighted sum of Value vectors.">scaled dot-product attention</span> in one compact line:
</p>
\[ \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left( \frac{QK^\top}{\sqrt{d_k}} \right) V \]
<p>
  Read it from inside out: \(QK^\top\) multiplies \((T \times d_k)(d_k \times T)\) to produce the \(T \times T\) matrix of pairwise <span class="t" data-tterm="Attention logits" data-d="The unnormalized pairwise compatibility scores QK^T / sqrt(d_k) before Softmax turns each row into weights.">attention logits</span>; dividing by \(\sqrt{d_k}\) keeps those scores well-scaled; row-wise Softmax converts every row into non-negative probability weights summing to \(1\); and multiplying by \(V\) computes a weighted blend of the Value vectors.
</p>
<p>
  <strong>Why divide by \(\sqrt{d_k}\)?</strong> Because a dot product sums \(d_k\) independent terms, its variance grows to \(d_k\) (standard deviation \(\sqrt{d_k}\)). When \(d_k = 128\), raw dot products routinely swing past \(\pm 20\), pushing Softmax into an all-or-nothing one-hot spike whose gradients vanish to zero. Dividing by \(\sqrt{d_k}\) pulls the variance right back to \(1\).
</p>

<div class="acc" data-t="Optional · Second pass: proof of why the denominator must be √d_k" data-badge="Optional">
  <div class="acc-body">
    <p>
      <strong>Theorem (dot-product variance growth):</strong> assume the components \(q_i\) and \(k_i\) are mutually independent random variables with zero mean and unit variance (\(\mathbb{E}[q_i] = \mathbb{E}[k_i] = 0\), \(\mathrm{Var}(q_i) = \mathrm{Var}(k_i) = 1\)). Find the mean and variance of \(S = q \cdot k = \sum_{i=1}^{d_k} q_i k_i\).
    </p>
    <ol>
      <li><strong>Mean of one product:</strong> by independence, \(\mathbb{E}[q_i k_i] = \mathbb{E}[q_i]\mathbb{E}[k_i] = 0 \times 0 = 0\), so \(\mathbb{E}[S] = 0\).</li>
      <li><strong>Variance of one product:</strong> since \(\mathbb{E}[q_i^2] = \mathrm{Var}(q_i) + (\mathbb{E}[q_i])^2 = 1\) (and likewise for \(k_i\)), independence survives squaring:
        \[ \mathrm{Var}(q_i k_i) = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - 0 = 1 \times 1 = 1 \]
      </li>
      <li><strong>Variance of the sum:</strong> variances of mutually independent terms add linearly:
        \[ \mathrm{Var}(S) = \sum_{i=1}^{d_k} \mathrm{Var}(q_i k_i) = d_k \implies \mathrm{Var}\!\left(\frac{S}{\sqrt{d_k}}\right) = \frac{1}{d_k}\mathrm{Var}(S) = 1 \]
      </li>
    </ol>
    <p>
      <strong>Why Softmax saturation kills training here (unlike the final loss layer):</strong> for any single attention row \(a = \mathrm{softmax}(s)\), its derivative is \(a_i(1 - a_i)\) on the diagonal and \(-a_i a_j\) off the diagonal. When huge logits push one entry \(a_{\max} \to 1\) and all others to \(0\), every single derivative collapses to \(0\), freezing \(\partial\mathcal{L}/\partial Q\) and \(\partial\mathcal{L}/\partial K\). (By contrast, the final output layer pairs Softmax with \(-\ln p\), where the log cancels saturation, leaving the clean gradient \(\mathbf{p} - \mathbf{y}\)).
    </p>
  </div>
</div>

<h3>2. Hand-worked \(2 \times 2\) attention: watch numbers flow</h3>
<p class="bridge">
  Shrink a sequence down to just \(T=2\) tokens—say Row 1 = <code>"animal"</code> and Row 2 = <code>"it"</code>—with \(d_k = 2\) features, and follow every operation with no calculator needed.
</p>
<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Worked example 1: blending <code>"animal"</code> and <code>"it"</code></h4>
  <p>Set \(T=2\), \(d_k=2\), with token rows <code>["animal", "it"]</code>:</p>
  \[ Q = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \qquad V = \begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix} \]
  <ol>
    <li><strong>Pairwise similarity (score) matrix \(QK^\top\):</strong>
      \[ K^\top = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix} \implies QK^\top = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 2 & 2 \end{bmatrix} \]
      <em>(Precision note: unlike a true Gram matrix \(XX^\top\), which is always symmetric, \(QK^\top\) pairs two different projections—notice it is not even symmetric.)</em>
    </li>
    <li><strong>Scale by \(\sqrt{d_k} = \sqrt{2} \approx 1.414\):</strong>
      \[ \frac{QK^\top}{\sqrt{2}} \approx \begin{bmatrix} 0.707 & 0.000 \\ 1.414 & 1.414 \end{bmatrix} \]
    </li>
    <li><strong>Row-wise Softmax:</strong> Row 1 gives \(e^{0.707} \approx 2.028\) and \(e^0 = 1.000\) (sum \(3.028\)) \(\implies [0.67, 0.33]\). Row 2 has equal scores \(\implies [0.50, 0.50]\).
      \[ A = \begin{bmatrix} 0.67 & 0.33 \\ 0.50 & 0.50 \end{bmatrix} \]
    </li>
    <li><strong>Weighted blend of Values:</strong>
      \[ \mathrm{Out} = AV = \begin{bmatrix} 0.67 & 0.33 \\ 0.50 & 0.50 \end{bmatrix}\begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix} = \begin{bmatrix} 6.7 & 6.6 \\ 5.0 & 10.0 \end{bmatrix} \]
    </li>
  </ol>
  <p>
    Row 1 (<code>"animal"</code>) keeps 67% of its own Value and borrows 33% from Row 2; Row 2 (<code>"it"</code>) absorbs both Values equally. Notice also that because every weight is non-negative and sums to \(1\), every blended output stays within the range of the Values (e.g., if \(v_1 = 8\) and \(v_2 = 4\) with weights \([0.75, 0.25]\), the output \(0.75(8) + 0.25(4) = 7\) lies inside \([4, 8]\)).
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Worked example 2: negative scores still give positive weights</h4>
  <p>Practice negative dot products with \(T=2\), \(d_k=2\):</p>
  \[ Q = \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}, \qquad V = \begin{bmatrix} 4 & 0 \\ 0 & 6 \end{bmatrix} \]
  <ol>
    <li><strong>Score matrix:</strong> Row 1 gives \(2(1)+0(1)=2\) and \(2(1)+0(-1)=2\); Row 2 gives \(0(1)+1(1)=1\) and \(0(1)+1(-1)=-1\), so \(QK^\top = \begin{bmatrix}2 & 2 \\ 1 & -1\end{bmatrix}\).</li>
    <li><strong>Scale by \(\sqrt{2}\):</strong> \(\frac{QK^\top}{\sqrt{2}} \approx \begin{bmatrix}1.414 & 1.414 \\ 0.707 & -0.707\end{bmatrix}\).</li>
    <li><strong>Softmax:</strong> Row 1 is tied at \([0.50, 0.50]\). Row 2 has \(e^{0.707} \approx 2.028\) and \(e^{-0.707} \approx 0.493\) (sum \(2.521\)), giving weights \([0.80, 0.20]\) (rounded to two decimals).</li>
    <li><strong>Output:</strong> \(AV \approx \begin{bmatrix}0.50 & 0.50 \\ 0.80 & 0.20\end{bmatrix}\begin{bmatrix}4 & 0 \\ 0 & 6\end{bmatrix} = \begin{bmatrix}2.00 & 3.00 \\ 3.20 & 1.20\end{bmatrix}\).</li>
  </ol>
  <p>A negative score like \(-0.707\) shrinks a token's weight toward zero after exponentiation—it never produces a negative weight.</p>
</section>

<h3>3. The iron rule of autoregressive LMs: causal masking</h3>
<p class="bridge">
  In both \(2 \times 2\) walkthroughs above, token 1 could peek at token 2—which would let a model cheat during next-token training.
</p>
<p>
  During text generation, a decoder-only language model must obey a strict arrow of time: when predicting token \(t+1\) from position \(t\), it may see only positions \(1, \dots, t\).
  To enforce that barrier across an entire sequence in a single GPU operation, we add a <span class="t" data-tterm="Causal mask" data-d="An additive matrix that sets every future attention logit (j > i, the upper triangle) to -infinity before Softmax so the resulting attention matrix A is lower-triangular.">causal mask</span> \(M\) that sets every future entry (\(j &gt; i\), the upper triangle) to \(-\infty\) before Softmax:
</p>
\[ M_{ij} = \begin{cases} 0, & i \ge j \\ -\infty, & i &lt; j \end{cases}, \qquad A = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) \]
<p>
  Because \(e^{-\infty} = 0\), every future attention weight—and every gradient flowing backward from the future—becomes identically zero, leaving the resulting attention matrix \(A\) <strong>lower-triangular</strong> (zero above the main diagonal). Notice in the diagram below how the upper-right triangle is hatched out (masked to \(-\infty\)): every token can look left, never right.
</p>

<div class="viz" data-viz="attention"></div>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (2024): silent left-vs-right padding-mask bugs in batched serving</h4>
  <p>
    In real serving clusters, prompts of different lengths are batched together with padding tokens, and the causal mask must combine cleanly with a <strong>padding mask</strong>.
    Throughout 2024, several widely used open-source inference and evaluation pipelines suffered silent accuracy drops because they left <strong>right-padding</strong> enabled during batched generation—or forgot to set padding columns to \(-\infty\) before Softmax.
    Single-prompt tests looked completely normal, yet batched runs quietly corrupted outputs because newly generated tokens sat behind dummy pad tokens and attended into garbage vectors.
    Enforcing <strong>left-padding</strong> for batched decoder generation—paired with an explicit key padding mask (\(-\infty\) on pad columns) and offset RoPE position IDs so real tokens start at \(0\)—became a standard production check.
  </p>
</section>

<h3>4. Multi-Head Attention (MHA): 4D tensor flow and shape ledger</h3>
<p class="bridge">
  One attention head computes a single similarity map at a time. Splitting the hidden width \(d\) into \(H\) parallel heads lets the model track grammar, pronouns, and phrasing simultaneously.
</p>
<p>
  Let batch size be \(B\), sequence length \(T\), hidden width \(d\) (e.g., \(768\) or \(4{,}096\)), and head count \(H\), giving each head a <span class="t" data-tterm="Head dimension" data-d="Each head's subspace width d_h = d / H; it sets both the dot-product inner dimension and the 1/sqrt(d_h) scaling factor.">head dimension</span> \(d_h = d / H\) (also written \(d_{\text{head}}\)). Splitting into \(H\) parallel learned subspaces lets <strong>Head 0</strong> track subject–verb agreement while <strong>Head 1</strong> resolves pronouns (<code>"it" → "animal"</code>) and <strong>Head 2</strong> tracks quotation marks or paragraph breaks—all in parallel:
</p>

<table class="tbl small">
  <thead>
    <tr><th>Stage</th><th>Operation</th><th>Tensor shape</th><th>What it does</th></tr>
  </thead>
  <tbody>
    <tr><td>1. Project</td><td>\(Q, K, V = XW_Q, XW_K, XW_V\)</td><td>\([B, T, d]\)</td><td>Three linear projections (often fused into one matrix multiply to \([B, T, 3d]\) in standard MHA where \(d_k = d_v = d_h\))</td></tr>
    <tr><td>2. Split &amp; transpose</td><td>Reshape &amp; swap axes</td><td>\([B, H, T, d_h]\)</td><td>Slice width \(d\) into \(H\) parallel coordinate blocks so batched matmul runs across heads</td></tr>
    <tr><td>3. Score</td><td>\(S = QK^\top / \sqrt{d_h}\)</td><td>\([B, H, T, T]\)</td><td>Every query dots with every key inside each head</td></tr>
    <tr><td>4. Mask</td><td>\(S_{\text{masked}} = S + M\)</td><td>\([B, H, T, T]\)</td><td>Force future entries (\(j &gt; i\)) to \(-\infty\)</td></tr>
    <tr><td>5. Normalize</td><td>\(A = \mathrm{softmax}(S_{\text{masked}})\)</td><td>\([B, H, T, T]\)</td><td>Row-wise Softmax along the last axis; each row sums to \(1\)</td></tr>
    <tr><td>6. Aggregate</td><td>\(O_{\text{head}} = AV\)</td><td>\([B, H, T, d_h]\)</td><td>Blend each head's Value vectors using its attention weights</td></tr>
    <tr><td>7. Merge &amp; project</td><td>\(Y = \mathrm{Concat}(O_{\text{head}})W_O\)</td><td>\([B, T, d]\)</td><td>Reshape \([B, H, T, d_h] \to [B, T, d]\), then mix information across heads via linear \(W_O\)</td></tr>
  </tbody>
</table>

<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Shape ledger hand-check: \(B=2, T=3, d=8, H=2\)</h4>
  <ol>
    <li>Per-head width: \(d_h = d / H = 8 / 2 = 4\).</li>
    <li>After projection, \(Q, K, V\) each have shape \((2, 3, 8)\); splitting into \(H=2\) heads and transposing gives \((2, 2, 3, 4)\).</li>
    <li>Multiplying \(Q\) \((2, 2, 3, 4)\) by \(K^\top\) \((2, 2, 4, 3)\) yields score matrix \(S\) of shape \((2, 2, 3, 3)\)—one \(3 \times 3\) attention table per head. <em>(Common trap: forgetting to swap the \(T\) and \(H\) axes before multiplying leaves \(H\) and \(d_h\) at the end and produces \((2, 3, 2, 2)\) instead.)</em></li>
    <li>Multiplying \(A\) \((2, 2, 3, 3)\) by \(V\) \((2, 2, 3, 4)\) returns \((2, 2, 3, 4)\); concatenating the two heads restores \((2, 3, 8)\) before multiplying by \(W_O\).</li>
  </ol>
</section>

<h3>5. Geometric view: convex combinations, not projections</h3>
<p class="bridge">
  Attention is often loosely described as "projecting tokens onto a subspace." Checking the matrix conditions shows what attention actually does—and why Transformers still need an MLP right after it.
</p>
<p>
  Every row of \(A\) has non-negative entries summing to \(1\) (a <span class="t" data-tterm="Row-stochastic matrix" data-d="A matrix whose rows are nonnegative and sum to 1; softmax attention weights satisfy this but are generally neither symmetric nor idempotent.">row-stochastic matrix</span>). Therefore each output vector \(y_t = \sum_{\tau=1}^t A_{t,\tau} v_\tau\) is a <strong>convex combination</strong> of past Value vectors—lying inside their geometric hull.
  That yields two crucial architectural consequences: attention can route and linearly blend existing Value vectors while \(W_O\) mixes across heads, but <strong>nonlinear feature synthesis requires the MLP block that follows attention</strong>; and because those weights only mix intermediate Value vectors before \(W_O\), residual additions, and downstream MLPs rewrite the representation, <strong>attention weights are intermediate computations, not causal explanations</strong> of why a model gave an answer (a boundary revisited in Chapter 20).
</p>
<p>
  Nor is a causal attention map \(A\) an <strong>orthogonal projection</strong>, which requires both symmetry (\(P = P^\top\)) and being <strong>idempotent</strong> (applying it twice changes nothing: \(P^2 = P\)). Causal attention is lower-triangular, so it is almost never symmetric—and even simple row-stochastic matrices fail idempotence: for \(A = \begin{bmatrix}1 & 0 \\ 1/2 & 1/2\end{bmatrix}\), \(A^2 = \begin{bmatrix}1 & 0 \\ 3/4 & 1/4\end{bmatrix} \ne A\).
</p>

<div class="acc" data-t="Optional · Second pass: learned bilinear scoring and projection criteria" data-badge="Optional">
  <div class="acc-body">
    <p>
      In column-vector notation (with \(W_Q, W_K \in \mathbb{R}^{d \times d_k}\) as in Section 1, ignoring biases), \(q_i = W_Q^\top x_i\) and \(k_j = W_K^\top x_j\), so the raw score is a learned <span class="t" data-tterm="Bilinear form" data-d="A score of the form x^T M y; in attention M = W_Q W_K^T, letting the model learn a custom similarity metric.">bilinear form</span>:
      \[ s_{ij} = q_i^\top k_j = x_i^\top (W_Q W_K^\top) x_j \]
      Only in the rare special case where \(W_Q = W_K = U\) with orthonormal columns (\(U^\top U = I_r\)) does \(P_U = U U^\top\) satisfy \(P_U = P_U^\top\) and \(P_U^2 = P_U\) (an orthogonal projection). In trained Transformers, \(W_Q\) and \(W_K\) are distinct non-orthogonal matrices, and \(Y = AV\) is an input-dependent linear combination of Values.
    </p>
    <table class="tbl small">
      <thead><tr><th>Structure</th><th>Condition</th><th>Attention counterpart</th><th>Key boundary</th></tr></thead>
      <tbody>
        <tr><td>Linear map</td><td>\(y = Wx\)</td><td>\(W_Q, W_K, W_V, W_O\)</td><td>Fixed weights; no input-dependent routing</td></tr>
        <tr><td>Convex combination</td><td>\(a_j \ge 0,\; \sum_j a_j = 1\)</td><td>Each output row \(y_i = \sum_j A_{ij}v_j\)</td><td>Stays inside the convex hull of Values</td></tr>
        <tr><td>Orthogonal projection</td><td>\(P = P^\top,\; P^2 = P\)</td><td>Special case only</td><td>Do not call ordinary causal attention a projection</td></tr>
      </tbody>
    </table>
  </div>
</div>

<h3>6. From theory to silicon: FlashAttention and Induction Heads</h3>
<p class="bridge">
  Now that the math of attention is complete, look at the two discoveries that explain why attention runs fast on real GPUs and why it can learn new patterns on the fly with zero weight updates.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Engineering note 1: FlashAttention — why never write the \(T \times T\) matrix to HBM?</h4>
  <p>
    Naive attention materializes the entire \(T \times T\) score matrix in slow GPU High-Bandwidth Memory (HBM) and reads it back for Softmax. At \(T = 32{,}768\), one float16 matrix takes exactly \(2.0\text{ GiB}\) per head (\(4.0\text{ GiB}\) if both \(S\) and \(A\) are stored)—and the GPU spends most of its time stalled waiting on memory transfers.
    <strong>FlashAttention</strong> (Dao et al., 2022) cuts peak HBM <strong>memory</strong> from \(O(T^2)\) down to \(O(T)\) and slashes HBM read/write traffic dramatically—from \(O(T^2)\) down to \(O(T^2 d_h^2 / M)\) (where \(M\) is on-chip SRAM capacity in elements, so \(d_h^2 \ll M\))—while producing the <strong>exact same mathematical output</strong>:
  </p>
  <ul>
    <li><strong>Tiling</strong>: load small blocks of \(Q, K, V\) into blazing-fast on-chip SRAM, compute partial attention inside SRAM, and never write the giant \(T \times T\) matrix back to HBM;</li>
    <li><strong>Online Softmax</strong>: maintain a running row maximum \(m\) and denominator \(\ell\) block by block, rescaling partial sums on the fly without needing to see the whole row first.</li>
  </ul>
  <p>
    <strong>Real-world impact</strong>: from Llama 3/4 to Qwen 2.5/3, FlashAttention-2/3/4 runs by default across Ampere, Hopper, and Blackwell GPUs—while MLA models such as DeepSeek-V3 use specialized FlashMLA kernels—delivering a 2–4× speedup purely by eliminating HBM round-trips.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Engineering note 2: Induction Heads — why few-shot prompting works with zero weight updates</h4>
  <p>
    Show an LLM two examples (<code>apple -> pomme</code>, <code>cat -> chat</code>) and ask <code>dog -></code> — without changing a single weight, it answers <code>chien</code>. This is <strong>In-Context Learning (ICL)</strong>.
    Mechanistic interpretability showed that a core circuit behind pattern copying (directly reproducing repeated <code>[A][B] ... [A] -> [B]</code> spans, which deeper layers generalize to semantic analogy) is a two-layer attention relay called an <strong>Induction Head</strong>:
  </p>
  <ol>
    <li><strong>Layer 1 (previous-token head)</strong> copies each token's predecessor into its residual stream, tagging every position with <em>"what came right before me"</em>;</li>
    <li><strong>Layer 2 (induction head)</strong> matches the current token against earlier positions carrying that same predecessor tag, then copies whatever token followed that earlier match.</li>
  </ol>
  <p>
    Stacked attention layers can therefore execute temporary pattern-matching algorithms purely inside a forward pass—no gradient updates required.
  </p>
</section>

<h3>7. The KV cache ledger: MHA, GQA, MQA, and why 8B fits 32k on 24 GiB</h3>
<p class="bridge">
  During generation, every new token needs the Keys and Values of all earlier tokens. Recomputing them from scratch on every step would waste massive compute—so serving engines cache them in GPU VRAM instead.
</p>
<p>
  That stored history is the <span class="t" data-tterm="KV cache" data-d="GPU memory storing previously computed Key and Value vectors during autoregressive decoding so they are not recomputed on every new token.">KV cache</span>. Its footprint grows linearly with context length \(T\) and KV-head count \(h_{kv}\), creating a clean three-point architectural spectrum:
</p>
<ul>
  <li><strong>Multi-Head Attention (MHA, \(h_{kv} = H\))</strong>: every query head owns its own private Key and Value head—highest KV memory.</li>
  <li><strong><span class="t" data-tterm="Grouped-Query Attention (GQA)" data-d="An attention variant where multiple query heads share a smaller number of Key and Value heads, slashing KV cache VRAM without hurting quality.">Grouped-Query Attention (GQA, \(1 \lt h_{kv} \lt H\))</span></strong>: groups of 4–8 query heads share one KV head—slashing KV VRAM by 4×–8× with almost zero accuracy loss (standard in Llama 3/4, Qwen 2.5/3, Mistral).</li>
  <li><strong>Multi-Query Attention (MQA, \(h_{kv} = 1\))</strong>: all query heads share a single KV head—maximum memory savings, at a small quality trade-off.</li>
  <li><strong>Multi-Head Latent Attention (MLA)</strong>: compresses Keys and Values jointly into a shared low-rank latent vector per token (plus a small decoupled RoPE key)—cutting KV cache by over 90% vs. MHA (up to ~71× vs. uncompressed 128-head MHA in DeepSeek-V2/V3; derived in full in Chapter 21).</li>
</ul>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>The KV cache ledger: compute in GiB before opening long context</h4>
  <p>
    A single sequence's KV cache size follows one exact byte formula:
  </p>
  \[ M = 2 \cdot L \cdot h_{kv} \cdot d_h \cdot b \cdot T \]
  <p>
    where \(L\) is layer count, \(h_{kv}\) is KV-head count, \(d_h\) is per-head width, \(b\) is bytes per number (\(2\) for fp16/bf16), \(T\) is sequence length, and the leading \(2\) counts both K and V.
    Hand-compute for a <strong>Llama-3-8B-class GQA model</strong> (\(L = 32\), \(H = 32\) query heads, \(h_{kv} = 8\) KV heads, \(d_h = 128\), fp16 \(b = 2\); weights \(\approx 8.0\text{B} \times 2\text{ B} \approx \mathbf{15.0\text{ GiB}}\)):
    each token takes \(2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ B} = \mathbf{128\text{ KiB}}\).
  </p>
  <table class="tbl small">
    <thead><tr><th>Context length (\(T\))</th><th>GQA KV cache</th><th>Plus ~15.0 GiB weights</th><th>24 GiB GPU verdict</th></tr></thead>
    <tbody>
      <tr><td>4,096 (4k)</td><td>\(0.5\text{ GiB}\)</td><td>\(15.5\text{ GiB}\)</td><td>Runs comfortably</td></tr>
      <tr><td>8,192 (8k)</td><td>\(1.0\text{ GiB}\)</td><td>\(16.0\text{ GiB}\)</td><td>Runs comfortably</td></tr>
      <tr><td>16,384 (16k)</td><td>\(2.0\text{ GiB}\)</td><td>\(17.0\text{ GiB}\)</td><td>Runs; keep batch small</td></tr>
      <tr><td>32,768 (32k)</td><td>\(4.0\text{ GiB}\)</td><td>\(19.0\text{ GiB}\)</td><td>Runs, tight headroom</td></tr>
    </tbody>
  </table>
  <p>
    Check the clean binary math: \(128\text{ KiB} \times 4{,}096 = 0.50\text{ GiB}\), and doubling \(T\) doubles KV cache cleanly to \(1.0\), \(2.0\), and \(4.0\text{ GiB}\).
    Now contrast full <strong>MHA</strong> (\(h_{kv} = 32\), 4× larger): each token takes \(512\text{ KiB}\), so 32k context alone consumes \(\mathbf{16.0\text{ GiB}}\)—plus \(15.0\text{ GiB}\) of weights equals \(\mathbf{31.0\text{ GiB}}\), instantly crashing a 24 GiB GPU.
    And remember concurrency: even under GQA, serving batch size 4 at 32k takes \(4 \times 4.0 = 16.0\text{ GiB}\) of KV cache (\(31.0\text{ GiB}\) total with weights) and blows past 24 GiB.
    Pair this with Chapter 02's fertility ledger: a tokenizer that cuts token count by 3× divides every GiB number here by 3 as well.
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (2023–2025): "Attention Sinks" and why naive KV eviction imploded</h4>
  <p>
    When engineers tried to save VRAM on endless streams by keeping a sliding window of only the most recent tokens and evicting the oldest KV entries, models didn't merely forget distant facts—their perplexity (how confused the model is) exploded into gibberish the moment the very first token (<code>&lt;BOS&gt;</code>) was dropped.
    In <em>StreamingLLM</em> (Xiao et al., ICLR 2024), researchers discovered why: because Softmax weights must always sum to \(1\) even when a head has nothing relevant to attend to, Transformers learn to dump spare attention mass onto the first few tokens as an <strong>attention sink</strong>.
    Evicting those anchor tokens forced all that leftover probability mass onto arbitrary recent words, scrambling every layer.
    The fix was strikingly simple: permanently pin the first <strong>4 sink tokens</strong> in the KV cache alongside the sliding window, stabilizing streaming generation out to millions of tokens with zero retraining. Newer 2025 architectures address the root cause at training time—either by adding a learnable virtual sink scalar inside Softmax so no real token is hijacked (OpenAI's <code>gpt-oss</code>) or by adding a head-specific sigmoid gate after attention to eliminate sinks altogether (Qwen's Gated Attention, NeurIPS 2025).
  </p>
</section>

<h3>8. Rotary Position Embedding (RoPE): clock-hand geometry</h3>
<p class="bridge">
  Pure dot-product attention is completely blind to word order—shuffle a sentence and every token still sees the exact same bag of Keys.
</p>
<p>
  Early Transformers patched that blindness by adding fixed sinusoidal vectors onto token embeddings. Modern open models (Llama 3/4, Qwen 2.5/3, Mistral) instead use <span class="t" data-tterm="RoPE (Rotary Position Embedding)" data-d="A positional encoding that rotates Query and Key 2D sub-vectors by angles proportional to token index so their dot product depends only on relative distance.">RoPE (Rotary Position Embedding)</span>.
  Rather than stamping a fixed "seat number" onto each word, RoPE splits each \(d_h\)-dimensional Query and Key into \(d_h / 2\) coordinate pairs and rotates pair \(j\) like the hands on a clock at angular speed:
</p>
\[ \theta_j = b^{-2j / d_h} \quad (j = 0, 1, \dots, d_h/2 - 1) \]
<p>
  where \(b\) is the RoPE base (originally \(10{,}000\) in Llama 2; raised to \(500{,}000\) in Llama 3/3.1 and \(1{,}000{,}000\) in Qwen 2.5/3 to slow down rotation for long contexts). Early pairs spin rapidly like second hands (tracking nearby word order); later pairs crawl like hour hands (tracking distant paragraphs). Because rotating both vectors by their positions shifts only the angle <em>between</em> them, their dot product depends purely on relative distance \(n - m\)—never on where the sentence started.
</p>

<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Worked example: 2D RoPE with a \(90^\circ\) turn</h4>
  <p>
    Take one 2D pair with angle step \(\theta = \pi / 2\) (\(90^\circ\), so \(\cos\theta = 0\), \(\sin\theta = 1\)), and let \(q = k = [1, 0]^\top\):
  </p>
  <ol>
    <li><strong>Rotate by 1 step:</strong> \(R_1 = \begin{bmatrix}0 & -1 \\ 1 & 0\end{bmatrix}\), so \(R_1 q = \begin{bmatrix}0 & -1 \\ 1 & 0\end{bmatrix}\begin{bmatrix}1 \\ 0\end{bmatrix} = \begin{bmatrix}0 \\ 1\end{bmatrix}\) (the horizontal arrow turns \(90^\circ\) onto the vertical axis).</li>
    <li><strong>Check relative distance only:</strong> place Query at \(m = 2\) and an earlier Key at \(n = 1\) (causal offset \(n - m = -1\), where \(R_{-1} = R_1^\top = \begin{bmatrix}0 & 1 \\ -1 & 0\end{bmatrix}\)):
      \[ \langle R_2 q, R_1 k \rangle = q^\top R_2^\top R_1 k = q^\top R_{1-2} k = [1, 0]\begin{bmatrix}0 \\ -1\end{bmatrix} = 0 \]
      Move both forward by 500 positions (\(m = 502, n = 501\)) and \(R_{502}^\top R_{501} = R_{-1}\) gives the <strong>exact same dot product \(0\)</strong>. Put them at the same position (\(m = n\)) and the relative angle is \(0^\circ\), restoring \(\langle R_m q, R_m k \rangle = 1\).</li>
  </ol>
</section>

<div class="acc" data-t="Optional · Second pass: the 2D rotation-matrix proof of relative distance" data-badge="Optional">
  <div class="acc-body">
    <p>
      View a 2D pair \(x = [x_1, x_2]^\top\) as a complex number \(x_1 + i x_2\). Rotating at position \(m\) multiplies by \(e^{i m \theta}\), written in matrix form as:
      \[ R_m = \begin{bmatrix}\cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta)\end{bmatrix} \]
      For a Query at position \(m\) and Key at position \(n\), because rotation matrices satisfy \(R_m^\top = R_{-m}\) and \(R_{-m}R_n = R_{n-m}\):
      \[ \langle R_m q, R_n k \rangle = (R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n-m} k \]
      Thus the attention logit depends strictly on relative displacement \(n - m\), never on absolute coordinates \(m\) and \(n\) separately.
    </p>
  </div>
</div>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (2024): the RoPE horizon cliff beyond training length</h4>
  <p>
    Although RoPE's formula can rotate vectors at any index, models trained at 4k or 8k tokens do not degrade gently at token 8,193—they hit a sharp <strong>horizon cliff</strong> and collapse into repetition or gibberish.
    The reason is geometric: past the training window, slow-rotating coordinate pairs enter phase angles that attention heads never saw during training.
    That is why scaling from Llama 2's 4k window (base \(b = 10{,}000\)) up to 128k contexts in Llama 3.1 (July 2024, base \(b = 500{,}000\) plus piecewise frequency scaling) and Qwen 2.5/3 (base \(b = 1{,}000{,}000\)) required both raising RoPE's base \(b\) (lengthening wavelengths) and applying frequency-scaling methods like YaRN alongside continued long-context training—while newer ultra-long-context designs such as Llama 4 Scout (April 2025, 10M context) interleave RoPE layers with position-free NoPE layers (<strong>iRoPE</strong>, covered in Chapter 13).
  </p>
</section>

<h3>9. Review checks &amp; self-tests</h3>
<p>Before moving to Chapter 04, make sure you can do these four quick checks on paper:</p>
<ol>
  <li>Write the \(Q\), score \(S\), and output shapes for \(B=2, T=5, d=12, H=3\), then verify against Self-test 1 below.</li>
  <li>Compute Softmax for masked logits \((0, 1, -\infty)\) and explain why the future position's weight is identically \(0\).</li>
  <li>Check \(A^2\) for \(A = \begin{bmatrix}1 & 0 \\ 1/2 & 1/2\end{bmatrix}\) to see why row-sum \(1\) does not make an attention matrix a projection.</li>
  <li>Verify \(R_m^\top R_n = R_{n-m}\) for \(m=2, n=1\) at \(\theta = \pi/2\) to confirm only relative distance survives.</li>
</ol>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">When \(B=2, T=5, d=12, H=3\), what is the shape of the attention score matrix \(S = QK^\top / \sqrt{d_h}\)?</p>
  <ul class="opts">
    <li>\((2, 5, 12, 3)\)</li>
    <li>\((3, 2, 5, 4)\)</li>
    <li>\((2, 5, 3, 4)\)</li>
    <li data-ok>\((2, 3, 5, 5)\)</li>
  </ul>
  <p class="why">Per-head width is \(d_h = 12/3 = 4\); multiplying \(Q\) \((2,3,5,4)\) by \(K^\top\) \((2,3,4,5)\) produces \((B, H, T, T) = (2, 3, 5, 5)\).</p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">What extra conditions must a row-stochastic matrix \(A\) satisfy to be an orthogonal projection?</p>
  <ul class="opts">
    <li data-ok>It must be both symmetric (\(A = A^\top\)) and idempotent (\(A^2 = A\))</li>
    <li>It must be lower-triangular with ones along its main diagonal</li>
    <li>It must have strictly positive entries in every single column</li>
    <li>It must be invertible with a determinant equal to plus one</li>
  </ul>
  <p class="why">Row-stochastic guarantees only convex combinations; an orthogonal projection requires both \(A = A^\top\) and \(A^2 = A\), which causal lower-triangular attention violates.</p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Why do we scale dot products by \(1/\sqrt{d_k}\) rather than \(1/d_k\) or leaving them unscaled?</p>
  <ul class="opts">
    <li>Dividing by \(d_k\) makes Softmax overflow while unscaled logits shrink to zero</li>
    <li>Dot-product variance grows as \(\sqrt{d_k}\), so dividing by \(\sqrt{d_k}\) keeps variance near 1</li>
    <li data-ok>Dot-product variance scales as \(d_k\), so dividing by \(\sqrt{d_k}\) restores unit variance</li>
    <li>Scaling by \(1/\sqrt{d_k}\) reduces attention compute complexity from \(O(T^2)\) to \(O(T)\)</li>
  </ul>
  <p class="why">Since \(\mathrm{Var}(S / c) = \mathrm{Var}(S) / c^2 = d_k / c^2\), setting \(c = \sqrt{d_k}\) restores unit variance; dividing by \(d_k\) would crush variance down to \(1/d_k\) and flatten Softmax, while leaving logits unscaled pushes Softmax into saturated spikes whose gradients vanish.</p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">How does FlashAttention speed up long-context attention without approximating the answer?</p>
  <ul class="opts">
    <li>It prunes low-scoring keys to cut arithmetic from \(O(T^2 d_h)\) down to \(O(T d_h)\)</li>
    <li data-ok>It tiles \(Q, K, V\) in on-chip SRAM with online Softmax, avoiding \(O(T^2)\) HBM writes</li>
    <li>It replaces Softmax with a linear kernel so weights never need normalization</li>
    <li>It drops the KV cache during decode and recomputes past keys on every step</li>
  </ul>
  <p class="why">By tiling inside fast SRAM and using online Softmax, FlashAttention never materializes the \(T \times T\) score matrix in HBM—cutting peak HBM memory to \(O(T)\) and HBM transfers to \(O(T^2 d_h^2 / M)\) while returning the exact same attention output.</p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Sequence length grows from 2k to 8k. Naive self-attention's dot-product compute becomes how many times larger?</p>
  <ul class="opts">
    <li>2×</li>
    <li>4×</li>
    <li data-ok>16×</li>
    <li>64×</li>
  </ul>
  <p class="why">Sequence length \(T\) grew by \(4\times\) (\(8\text{k} / 2\text{k} = 4\)). Because pairwise dot products scale as \(O(T^2)\), compute grows by \(4^2 = 16\times\).</p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">In batched autoregressive decoding, why does leaving right-padding enabled (or omitting padding masks) silently corrupt outputs?</p>
  <ul class="opts">
    <li data-ok>New tokens attend across dummy pad vectors unless pad columns are masked to \(-\infty\)</li>
    <li>Right-padding forces the causal mask to reveal future tokens on the upper triangle</li>
    <li>Right-padding shifts RoPE angles on prompt tokens while leaving generated tokens unrotated</li>
    <li>Right-padding disables the \(1/\sqrt{d_k}\) scale factor and saturates Softmax gradients</li>
  </ul>
  <p class="why">With right-padding (or a missing key padding mask), newly generated tokens sit behind dummy pad slots and attend into garbage vectors. Production serving stacks enforce left-padding plus an explicit \(-\infty\) padding mask and properly offset RoPE positions.</p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">What is RoPE's main mathematical advantage over adding absolute position vectors directly to token embeddings?</p>
  <ul class="opts">
    <li>It eliminates the \(1/\sqrt{d_k}\) scaling factor by keeping every dot product bounded</li>
    <li>It compresses the KV cache into a fixed-size vector that never grows with length</li>
    <li>It removes the causal mask because rotation angles automatically block future keys</li>
    <li data-ok>Rotating \(q\) and \(k\) makes their dot product depend only on relative offset \(n - m\)</li>
  </ul>
  <p class="why">Because \(R_m^\top R_n = R_{n-m}\), attention scores depend only on relative displacement \(n - m\)—giving clean relative-position invariance (and straightforward long-context extension when paired with base and frequency scaling).</p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 8</div>
  <p class="q">A Llama-3-8B-class GQA model (\(L = 32\), \(h_{kv} = 8\), \(d_h = 128\), fp16) runs at 32k context. Roughly how much KV cache does one sequence use, and with ~15 GiB of weights does it fit on a 24 GiB GPU?</p>
  <ul class="opts">
    <li>~16.0 GiB KV cache (~31.0 GiB total) — overflows 24 GiB</li>
    <li data-ok>~4.0 GiB KV cache (~19.0 GiB total) — fits, with tight headroom</li>
    <li>~0.5 GiB KV cache (~15.5 GiB total) — plenty of headroom</li>
    <li>~128 GiB KV cache (~143 GiB total) — quadratic growth</li>
  </ul>
  <p class="why">Per token: \(2 \times 32 \times 8 \times 128 \times 2 = 128\text{ KiB}\). Across \(32{,}768\) tokens that is exactly \(4.0\text{ GiB}\), bringing weights + KV cache to ~19.0 GiB (fits on 24 GiB). The \(16.0\text{ GiB}\) figure is full MHA (\(h_{kv} = 32\)), and remember KV cache scales <em>linearly</em> with \(T\), whereas attention compute scales quadratically.</p>
</div>
`

});
