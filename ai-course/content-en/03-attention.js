/* content-en/03-attention.js — Module 03: Attention mechanisms */

COURSE.registerEn({

  id: "m3",

  title: "Attention",

  tags: ["Core", "Math", "Must do"],

  body: String.raw`
<p class="lead">
  <strong>Attention</strong> is the layer in a Transformer that actually does the work.
  This lecture starts with "looking something up in a library" and takes apart single-head attention, multi-head attention (MHA), causal masks,
  and rotary position encoding (RoPE), which almost every modern model now uses.
  The scaling factor's square root gets a step-by-step proof here; the code section walks through a pure PyTorch implementation line by line.
  By the end you can write one layer of causal multi-head attention yourself and say what every dimension is doing.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Everyday analogy: the library call slip (the essence of Q, K, V)</h4>
  <p>
    Beginners are often confused by the three matrices \(Q, K, V\). Each maps to something very concrete:
    <strong>picture yourself walking into a library to do research:</strong>
  </p>
  <ul>
    <li><strong>Query (query vector \(q\))</strong>: your <strong>search keywords</strong> in your head (say "chain rule of calculus");</li>
    <li><strong>Key (key vector \(k\))</strong>: the <strong>catalog entry and labels</strong> on the spine of every book on the shelf;</li>
    <li><strong>Value (value vector \(v\))</strong>: the <strong>actual body of knowledge</strong> carried inside each book.</li>
  </ul>
  <p>
    <strong>The process has three steps:</strong>
    first compare your question \(q\) against every spine label \(k\) for similarity (dot product \(q \cdot k\));
    second, use the match quality to compute how much attention weight to put on each book (softmax normalization);
    third, gather and carry away the knowledge \(v\) from each book by those weights (weighted sum \(\sum a_i v_i\)).
    Write those three steps as math and you have the attention formula.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Intuition first: attention output is mixing paint to a recipe</h4>
  <p>
    <strong>One-line intuition</strong>: attention's output is a weighted average of the values, with nonnegative weights summing to 1 —
    like mixing paint to a recipe: 8 scoops red plus 4 scoops yellow only yields a color between the two; you cannot produce a third color outside the recipe.
    Take the tiniest numeric example: two scalar values \(v_1 = 8\), \(v_2 = 4\), weights \([0.75, 0.25]\),
    output \(0.75 \times 8 + 0.25 \times 4 = 6 + 1 = 7\) — always between 4 and 8.
  </p>
  <p>
    <strong>LLM payoff</strong>: this defines attention's capability boundary — it can only interpolate inside the values' convex hull (retrieval and focusing),
    and cannot invent a new direction outside that hull; genuinely new features must be built by the later MLP and projection layers.
    Same when reading an attention map: a row near one-hot means "almost verbatim copying one position," near-uniform means "averaging everyone."
    The scaling theorem below just answers: when scores are uncontrolled, this "recipe" degenerates into copying only one source.
  </p>
</section>

<h3>1. Scaled dot-product attention</h3>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Notation bridge: everyday intuition for Q, K, V</h4>
  <p>
    Before reading the attention formula, map \(Q, K, V\) onto the familiar "library retrieval" scene:
  </p>
  <ul>
    <li><strong>\(Q\) (query vector)</strong>: "what I want to find" — the question keywords emitted by the current token;</li>
    <li><strong>\(K\) (key vector)</strong>: "each book's index label" — the identity tag each token in the library carries, dot-producted with \(Q\) to measure similarity;</li>
    <li><strong>\(V\) (value vector)</strong>: "each book's real text" — the actual content extracted and weighted into a new representation after a match;</li>
    <li><strong>Matrix multiply \(QK^T\)</strong>: \(K^T\) is the matrix transpose you learned in high school (rows become columns, so \((T \times d_k) \times (d_k \times T) = T \times T\) aligns). Physically it computes a <strong>pairwise relevance score table</strong> among all tokens in the sequence at once;</li>
    <li><strong>\(\mathrm{softmax}(\cdot)\)</strong>: turns each row's arbitrary-magnitude scores into a probability distribution summing strictly to \(100\%\); multiplying by \(V\) then does a <strong>weighted-average fusion</strong> of the text content by similarity.</li>
  </ul>
</section>

<p>
  With that intuition, the formula Vaswani et al. wrote in 2017 reads easily:
</p>
\[ \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left( \frac{QK^T}{\sqrt{d_k}} \right) V \]
<p>
  where \(Q \in \mathbb{R}^{T \times d_k}\), \(K \in \mathbb{R}^{T \times d_k}\), \(V \in \mathbb{R}^{T \times d_v}\).
  \(T\) is sequence length and \(d_k\) the feature dimension of queries and keys.
</p>
<p>
  Conclusion first: the dot product sums \(d_k\) terms, inflating variance to \(d_k\), with standard deviation \(\sqrt{d_k}\);
  dividing by \(\sqrt{d_k}\) merely anchors variance back to \(1\), preventing softmax from degenerating into a one-hot copy of a single source.
  Remember that conclusion and the \(2 \times 2\) numeric example in Section 2; the two full proofs below are for the second pass.
</p>

<div class="acc" data-t="Optional · Second pass: why the denominator must be sqrt(d_k) (variance proof)" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>STEP-level rigorous theorem derivation: why divide by \(\sqrt{d_k}\)?</h4>
  <p>
    <strong>Theorem (variance explosion of dot products of independent random variables)</strong>:
    assume query components \(q_i\) and key components \(k_i\) are independent scalar random variables,
    each with zero mean and unit variance (that is, \(\mathbb{E}[q_i] = \mathbb{E}[k_i] = 0\), \(\mathrm{Var}(q_i) = \mathrm{Var}(k_i) = 1\)).
    Find the mean and variance of the dot-product scalar \(S = q \cdot k = \sum_{i=1}^{d_k} q_i k_i\).
  </p>
  <p><strong>Step 1: expectation of the dot product</strong></p>
  \[ \mathbb{E}[S] = \mathbb{E}\left[ \sum_{i=1}^{d_k} q_i k_i \right] = \sum_{i=1}^{d_k} \mathbb{E}[q_i] \mathbb{E}[k_i] = \sum_{i=1}^{d_k} (0 \times 0) = 0 \]
  <p><strong>Step 2: variance of a single component product</strong></p>
  \[ \mathrm{Var}(q_i k_i) = \mathbb{E}[(q_i k_i)^2] - (\mathbb{E}[q_i k_i])^2 = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - 0 = \mathrm{Var}(q_i)\mathrm{Var}(k_i) = 1 \times 1 = 1 \]
  <p><strong>Step 3: variances of independent sums add linearly</strong></p>
  \[ \mathrm{Var}(S) = \mathrm{Var}\left( \sum_{i=1}^{d_k} q_i k_i \right) = \sum_{i=1}^{d_k} \mathrm{Var}(q_i k_i) = \sum_{i=1}^{d_k} 1 = d_k \]
  <p>
    <strong>Conclusion</strong>: the dot product \(q \cdot k\) has standard deviation \(\sqrt{d_k}\).
    In modern large models, \(d_k\) is often 64 or 128. Without scaling, absolute dot-product values can easily exceed 20–30.
    Feed those into softmax:
  </p>
  \[ \mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}} \implies p_{\max} \to 1.0, \quad p_{j \ne \max} \to 0.0 \]
  <p>
    That is, the largest probability tends to 1.0 and all the rest to nearly 0.0.
    Note where this happens: the <strong>attention row softmax</strong> — normalization applied to each row of the \(T \times T\) weight matrix of \(QK^{T}\) scores.
    Do not confuse it with the final vocabulary output layer's softmax plus cross-entropy (where the gradient \(\mathbf{p} - \mathbf{y}\) always has signal by form).
    The attention weight derivative matrix is \(A_i(\delta_{ij} - A_j)\) (with \(A = \mathrm{softmax}(S)\) the normalized attention weights). Once in an extreme polarized state, all partial derivatives are almost exactly zero,
    and the gradients w.r.t. queries and keys (\(\partial \mathcal{L} / \partial Q\), \(\partial \mathcal{L} / \partial K\)) instantly
    <strong>vanish in the attention layer</strong>, so the network stops learning.
    Hence you must divide by \(\sqrt{d_k}\), anchoring variance back to \(1.0\) before softmax.
  </p>
</section>
  </div>
</div>

<div class="acc" data-t="Optional · Second pass: the scratchpad derivation of variance conservation" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad A: an AS Further Maths-level derivation of variance conservation</h4>
  <p>
    Charles's scratchpad order: first copy the three setup definitions, then prove expectation and variance line by line,
    noting the independence justification at each step, and only then look at the scaling-factor conclusion.
  </p>
  <p>
    <strong>Setup 1 (vector inner product):</strong> for column vectors \(q\) and \(k\),
    the dot product is \(s = q^{T} k = \sum_{i=1}^{d} q_{i} k_{i}\),
    i.e. multiply corresponding components then sum.
  </p>
  <p>
    <strong>Setup 2 (comparison with orthogonal projection):</strong> matrix \(P\) is an orthogonal projection iff
    \(P = P^{T}\) and \(P^{2} = P\). An ordinary attention weight matrix has each row summing to \(1\),
    but is generally neither symmetric nor idempotent, so it can only be called a convex combination, not a projection.
  </p>
  <p>
    <strong>Setup 3 (variance of a linear combination of standard normals):</strong> if
    \(z_{i} \sim \mathcal{N}(0,1)\) are mutually independent, then
    \(\mathrm{Var}(\sum_{i} a_{i} z_{i}) = \sum_{i} a_{i}^{2}\).
    In particular, when all \(a_{i} = 1\), variance equals the number of terms.
    Independence is the only pass for adding variances; correlated terms require extra covariance terms.
  </p>
  <p><strong>Scratch step 1: expectation of a single product</strong></p>
  \[ E[q_{i} k_{i}] = E[q_{i}] E[k_{i}] = 0 \times 0 = 0 \]
  <p>
    Justification: \(q_{i}\) and \(k_{i}\) are independent, and the expectation of a product of independent variables equals the product of expectations.
  </p>
  <p><strong>Scratch step 2: second moment and variance of a single product</strong></p>
  \[ E[(q_{i} k_{i})^{2}] = E[q_{i}^{2}] E[k_{i}^{2}] = 1 \times 1 = 1 \]
  \[ \mathrm{Var}(q_{i} k_{i}) = E[(q_{i} k_{i})^{2}] - (E[q_{i} k_{i}])^{2} = 1 - 0 = 1 \]
  <p>
    Justification: \(E[q_{i}^{2}] = \mathrm{Var}(q_{i}) + (E[q_{i}])^{2} = 1 + 0 = 1\),
    and likewise for \(k_{i}\); independence survives squaring, so expectations split.
  </p>
  <p><strong>Scratch step 3: expectation and variance of the sum</strong></p>
  \[ E[S] = \sum_{i=1}^{d_{k}} E[q_{i} k_{i}] = 0 \]
  \[ \mathrm{Var}(S) = \sum_{i=1}^{d_{k}} \mathrm{Var}(q_{i} k_{i}) = \sum_{i=1}^{d_{k}} 1 = d_{k} \]
  <p>
    Justification: product terms \(q_{i} k_{i}\) with different indices \(i\) are mutually independent,
    and the variance of an independent sum equals the sum of variances. So the dot product's standard deviation is \(\sqrt{d_{k}}\),
    and dividing by \(\sqrt{d_{k}}\) brings variance exactly back to \(1\):
  </p>
  \[ \mathrm{Var}\left(\frac{S}{\sqrt{d_{k}}}\right) = \frac{1}{d_{k}} \mathrm{Var}(S) = 1 \]
</section>
  </div>
</div>

<h3>2. Minimal-number hand calc: one complete \(2 \times 2\) attention flow</h3>
<p class="bridge">
  <strong>Connecting back:</strong> the last section gave the complete definitions of \(Q,K,V\) and scaled dot product, but all in symbols — not a single concrete number yet.
  <strong>What this section adds:</strong> shrink length and dimension to the minimum and work the formula from end to end by hand.
  <strong>How to read it:</strong> do not skip. Once this \(2 \times 2\) set works out, all higher-dimensional attention is just repeating the same action more times.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Paper hand-check (follow along and build intuition)</h4>
  <p>Let sequence length \(T=2\), feature dimension \(d_k=2\). Set:</p>
  \[ Q = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \qquad V = \begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix} \]
  <p><strong>Step 1: compute the dot-product matrix \(QK^T\)</strong></p>
  \[ K^T = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix} \implies QK^T = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 2 & 2 \end{bmatrix} \]
  <p><strong>Step 2: divide by the scaling factor \(\sqrt{d_k} = \sqrt{2} \approx 1.414\)</strong></p>
  \[ \frac{QK^T}{\sqrt{2}} \approx \begin{bmatrix} 0.707 & 0.000 \\ 1.414 & 1.414 \end{bmatrix} \]
  <p><strong>Step 3: row-by-row softmax normalization</strong></p>
  <p>
    First row: \(e^{0.707} \approx 2.028\), \(e^{0} = 1.000\), sum \(3.028\). Weights: \([0.67, 0.33]\);<br/>
    Second row: the two numbers are equal, giving weights \([0.50, 0.50]\).
  </p>
  \[ A = \begin{bmatrix} 0.67 & 0.33 \\ 0.50 & 0.50 \end{bmatrix} \]
  <p><strong>Step 4: weighted aggregation of the Value matrix</strong></p>
  \[ \mathrm{Out} = AV = \begin{bmatrix} 0.67 & 0.33 \\ 0.50 & 0.50 \end{bmatrix} \begin{bmatrix} 10 & 0 \\ 0 & 20 \end{bmatrix} = \begin{bmatrix} 6.7 & 6.6 \\ 5.0 & 10.0 \end{bmatrix} \]
  <p>
    The first-row token clearly attends more to the first Value (weight 0.67); the second-row token absorbs both Values equally.
    There is no black box here — just the most straightforward linear algebra.
  </p>
  <p>
    Terminology alignment (to avoid traps): \(QK^{T}\) is the <strong>Gram matrix</strong> — "the table of pairwise inner products between queries and keys";
    it records only similarity scores, performs no normalization, and is certainly not a projection matrix;
    the normalized \(A\) is a row-stochastic matrix (convex-combination weights with each row summing to 1), and is also not a projection (see the symmetry and idempotence criteria in Section 6).
    In one line: the Gram matrix handles "scoring," softmax handles "normalizing into weights" — both indispensable, but mathematically different identities.
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad B: a second set of numbers, fully worked (copy along)</h4>
  <p>
    The previous example was already clear; here is a new set, specifically to practice negative scores and uneven weights.
    Take sequence length \(T = 2\), dimension \(d_{k} = 2\), and set:
  </p>
  \[ Q = \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}, \qquad V = \begin{bmatrix} 4 & 0 \\ 0 & 6 \end{bmatrix} \]
  <p><strong>Scratch step 1: hand-compute the dot-product matrix \(QK^{T}\) term by term</strong></p>
  \[ QK^{T} = \begin{bmatrix} 2 & 2 \\ 1 & -1 \end{bmatrix} \]
  <p>
    Check term by term on scratch paper: first row \(2 \times 1 + 0 \times 1 = 2\),
    \(2 \times 1 + 0 \times (-1) = 2\); second row \(0 \times 1 + 1 \times 1 = 1\),
    \(0 \times 1 + 1 \times (-1) = -1\).
  </p>
  <p><strong>Scratch step 2: divide by \(\sqrt{d_{k}} = \sqrt{2} \approx 1.414\)</strong></p>
  \[ \frac{QK^{T}}{\sqrt{2}} \approx \begin{bmatrix} 1.414 & 1.414 \\ 0.707 & -0.707 \end{bmatrix} \]
  <p><strong>Scratch step 3: row-by-row softmax normalization</strong></p>
  <p>
    First row's two numbers are equal, weights \([0.50, 0.50]\);
    second row \(e^{0.707} \approx 2.028\), \(e^{-0.707} \approx 0.493\),
    sum \(2.521\), weights \([0.80, 0.20]\) (about \([0.80, 0.20]\) to two decimals).
  </p>
  \[ A \approx \begin{bmatrix} 0.50 & 0.50 \\ 0.80 & 0.20 \end{bmatrix} \]
  <p><strong>Scratch step 4: weighted aggregation of \(V\)</strong></p>
  \[ AV \approx \begin{bmatrix} 0.50 & 0.50 \\ 0.80 & 0.20 \end{bmatrix} \begin{bmatrix} 4 & 0 \\ 0 & 6 \end{bmatrix} = \begin{bmatrix} 2.00 & 3.00 \\ 3.20 & 1.20 \end{bmatrix} \]
  <p>
    First row mixes the two value vectors equally for \([2.00, 3.00]\);
    second row leans toward the first value vector, giving about \([3.20, 1.20]\).
    The negative score \(-0.707\) merely becomes smaller after exponentiation; it never becomes a negative weight.
  </p>
</section>

<h3>3. The iron rule of autoregressive LMs: causal mask</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you have worked through a complete \(2 \times 2\) attention by hand.
  <strong>What this section adds:</strong> one constraint — position \(t\) may not see later words.
  <strong>How to read it:</strong> the core is the mask matrix that sets the upper triangle to \(-\infty\); drawing a \(4 \times 4\) one yourself makes it clearer.
</p>
<p>
  During text generation, the model must obey a <strong>temporal causality arrow</strong>: when predicting word \(t\), it cannot see word \(t+1\) or anything later.
  To cut off future information in one shot inside a GPU batched matrix multiply, use a <strong>lower-triangular causal mask</strong>:
</p>
\[ M_{ij} = \begin{cases} 0, & i \ge j \\ -\infty, & i &lt; j \end{cases} \]
<p>
  Add this mask to the dot-product scores: \(\frac{QK^T}{\sqrt{d_k}} + M\). When position \(j > i\), the score is \(-\infty\),
  so after softmax \(e^{-\infty} = 0\), the future position's weight is exactly cut to 0, and the backprop gradient is likewise exactly 0.
</p>

<div class="viz" data-viz="attention"></div>

<h3>4. Multi-head self-attention (MHA): the full math picture and 4D tensor flow</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you can compute single-head attention and know how the mask blocks the future.
  <strong>What this section adds:</strong> split one representation into \(H\) copies used in parallel — multi-head.
  <strong>How to read it:</strong> follow the 4D shape table \([B,T,d] \to [B,H,T,d_h]\); the \(W_Q/W_K/W_V\) projection details can wait for the second pass.
</p>
<p>
  Multi-head attention fundamentally does one thing: <strong>perform similarity retrieval and information aggregation separately in multiple orthogonal subspaces</strong>.
  Let batch size be \(B\), sequence length \(T\), hidden feature dimension \(d\) (say 768 or 4096), and head count \(H\) (per-head dimension \(d_h = d / H\)). The 4D tensor flow is:
</p>

<table class="tbl">
  <thead>
    <tr><th>Stage</th><th>Tensor symbol</th><th>Tensor shape</th><th>Mathematical and geometric meaning</th></tr>
  </thead>
  <tbody>
    <tr><td>1. Linear projection</td><td>\(Q, K, V\)</td><td>\([B, T, d]\)</td><td>Input vectors multiply learnable matrices \(W_Q, W_K, W_V \in \mathbb{R}^{d \times d}\)</td></tr>
    <tr><td>2. Split heads</td><td>\(Q, K, V\)</td><td>\([B, H, T, d_h]\)</td><td>Orthogonally decompose the \(d\)-dimensional space into \(H\) independent non-interfering subspaces and rearrange dims</td></tr>
    <tr><td>3. Scaled dot product</td><td>\(S = \frac{QK^\top}{\sqrt{d_h}}\)</td><td>\([B, H, T, T]\)</td><td>Within each head, a score matrix of the current word against all previous words</td></tr>
    <tr><td>4. Causal mask</td><td>\(S_{\text{masked}}\)</td><td>\([B, H, T, T]\)</td><td>Force the upper triangle (\(j > i\)) to \(-\infty\), preventing future information from leaking</td></tr>
    <tr><td>5. Probability normalization</td><td>\(A = \mathrm{softmax}(S)\)</td><td>\([B, H, T, T]\)</td><td>Each row becomes a probability distribution summing strictly to 1 (convex-combination coefficients)</td></tr>
    <tr><td>6. Weighted aggregation</td><td>\(O_{\text{head}} = AV\)</td><td>\([B, H, T, d_h]\)</td><td>Weighted sum of Value vectors by attention weights, absorbing previous information</td></tr>
    <tr><td>7. Concatenate output</td><td>\(Y = O_{\text{head}} W_O\)</td><td>\([B, T, d]\)</td><td>Concatenate the \(H\) subspace representations back to \(d\) dimensions and apply output projection \(W_O\)</td></tr>
  </tbody>
</table>

<p>
  <strong>Why is multi-head indispensable?</strong>
  A single high-dimensional dot product computes one composite similarity in a global direction; splitting into \(H\) independent low-dimensional subspaces means
  <strong>Head 0</strong> can specialize in grammatical dependencies (say subject-verb agreement);
  <strong>Head 1</strong> can track pronoun references (which noun "it" points to);
  <strong>Head 2</strong> can focus on punctuation and paragraph boundaries.
  The model can then look at the same text from several different angles at once.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Geometric essence: attention's convex combination and the probability simplex</h4>
  <p>
    Examine the mathematical properties of the attention weight matrix \(A = \mathrm{softmax}(QK^T / \sqrt{d_k})\):
    because softmax is nonnegatively normalized, every row of \(A\) is a probability distribution whose elements sum strictly to 1.
  </p>
  <p>
    In convex analysis this corresponds to the <strong>standard probability simplex (\(\Delta^{T-1}\))</strong> in high-dimensional Euclidean space.
    The output vector \(y_t = \sum_{\tau=1}^t A_{t,\tau} v_\tau\) is a <strong>strict convex combination</strong> of all previous Value vectors.
    Self-attention cannot produce a new direction outside the subspace spanned by the values; it only interpolates and focuses inside the semantic subspace according to the query.
  </p>
</section>

<h3>5. Multi-head attention: write the shape ledger on paper</h3>
<p>
  A Karpathy-style implementation first merges all \(Q,K,V\) projections, then uses reshape and transpose to expose the head dimension explicitly.
  Here the <span class="t" data-tterm="Head dimension" data-d="Each head's subspace width \(d_h=d/h\); it determines the last dimension of the dot product and the scaling factor.">head dimension</span>
  \(d_h\) is not new information — it just splits the residual width \(C\) into \(h\) parallel coordinate blocks.
</p>
<table class="tbl small">
  <thead><tr><th>Code action</th><th>Shape change</th><th>Why arranged this way</th><th>Easy mistake</th></tr></thead>
  <tbody>
    <tr><td>Linear projection</td><td>\((B,T,C)\to(B,T,3C)\)</td><td>One GEMM yields Q, K, V together</td><td>split must be along the last dimension</td></tr>
    <tr><td>Split heads</td><td>\((B,T,C)\to(B,T,h,d_h)\)</td><td>Each head owns an independent subspace</td><td>must satisfy \(C=h\,d_h\)</td></tr>
    <tr><td>Transpose</td><td>\((B,T,h,d_h)\to(B,h,T,d_h)\)</td><td>Let batched matmul parallelize across heads</td><td>make contiguous before view after transpose</td></tr>
    <tr><td>Score matrix</td><td>\((B,h,T,d_h)(B,h,d_h,T)\to(B,h,T,T)\)</td><td>Each query dot-products all keys in sequence</td><td>the last dimension is the softmax dimension</td></tr>
    <tr><td>Merge into residual stream</td><td>\((B,h,T,d_h)\to(B,T,C)\)</td><td>The next sublayer accepts only \(C\) width</td><td>do not leave the head dimension in output</td></tr>
  </tbody>
</table>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Hand calc 1: \(B=2,T=3,C=8,h=2\)</h4>
  <ol>
    <li>Per-head width \(d_h=C/h=4\).</li>
    <li>After projection Q, K, V are all \((2,3,8)\), split and transposed into \((2,2,3,4)\).</li>
    <li>Dot product gives \((2,2,3,3)\), one \(3\times3\) position-relation table per head.</li>
    <li>Multiply by V to return to \((2,2,3,4)\); only after transpose and reshape do you get back to \((2,3,8)\).</li>
  </ol>
  <p class="cm">Hint: if you produce \((2,3,2,4)\) as the score matrix, the last two dimensions did not dot — find which dimension should be transposed.</p>
</section>

<h3>6. Geometric view: bilinear scoring and row-stochastic affine operators</h3>
<p>
  Conclusion first: each attention row has nonnegative weights summing to \(1\), and the output is only a convex combination (weighted average) of values — you cannot call it a projection;
  an orthogonal projection also needs symmetry and idempotence, which a normal attention map usually lacks. Remember that one sentence; the bilinear form and criteria table below are for the second pass.
</p>

<div class="acc" data-t="Optional · Second pass: formal derivation of bilinear scoring and projection criteria" data-badge="Optional">
  <div class="acc-body">
<p>
  Use column-vector notation: \(q_i=W_Q^\top x_i+b_Q\), \(k_j=W_K^\top x_j+b_K\). Ignoring biases,
</p>
\[ s_{ij}=q_i^\top k_j=x_i^\top W_QW_K^\top x_j \]
<p>
  \(W_QW_K^\top\) is a <span class="t" data-tterm="Bilinear form" data-d="A bilinear score of the form \(x^\top M y\); in attention \(M=W_QW_K^\top\), so the model learns a subspace metric.">bilinear form</span>,
  not a fixed Euclidean distance. Only if the column vectors happen to be orthogonal can it be read as an inner product of coordinates in an orthonormal basis; trained bases are generally not orthogonal.
</p>
\[ W_Q=W_K=U,\qquad U^\top U=I_r \implies s_{ij}=x_i^\top UU^\top x_j=x_i^\top P_Ux_j \]
<p>
  Here \(P_U=UU^\top\) satisfies \(P_U^\top=P_U\) and \(P_U^2=P_U\), so it is exactly the orthogonal projection onto the subspace spanned by \(U\); the score also equals \(\langle P_Ux_i,P_Ux_j\rangle\). Ordinary attention keeps only the bilinear metric and does not satisfy these symmetry and idempotence conditions, so you cannot call every attention map a projection.
</p>
\[ A=\mathrm{softmax}(S+M),\qquad A_{ij}\ge0,\qquad \sum_jA_{ij}=1,\qquad Y=AV \]
<p>
  Since every row's weights lie in the probability simplex, \(y_i=\sum_jA_{ij}v_j\) is a convex combination of values — an affine operator that varies with input.
  A <span class="t" data-tterm="Row-stochastic matrix" data-d="A matrix whose rows are nonnegative and sum to 1; softmax attention weights satisfy it but are generally neither symmetric nor idempotent.">row-stochastic matrix</span>
  is not an orthogonal projection: that also requires \(A=A^\top\) and \(A^2=A\), which causal attention usually violates.
</p>
<table class="tbl small">
  <thead><tr><th>Structure</th><th>Condition</th><th>Attention counterpart</th><th>Conclusion boundary</th></tr></thead>
  <tbody>
    <tr><td>Linear map</td><td>\(y=Wx\)</td><td>Q, K, V projections</td><td>Fixed matrix, no input-dependent normalization</td></tr>
    <tr><td>Affine map</td><td>\(y=Wx+b\)</td><td>Projection with bias</td><td>Allows translation but does not preserve distance</td></tr>
    <tr><td>Convex combination</td><td>\(a_j\ge0,\sum_ja_j=1\)</td><td>Each output row \(y_i\)</td><td>Output lies inside the convex hull of values</td></tr>
    <tr><td>Orthogonal projection</td><td>\(P=P^\top,P^2=P\)</td><td>Only special weight matrices</td><td>Cannot call a normal attention map a projection</td></tr>
  </tbody>
</table>
<p class="cm">Hint: find a counterexample \(A=\begin{pmatrix}1&0\\1/2&1/2\end{pmatrix}\); rows sum to 1, but \(A^2\ne A\).</p>
  </div>
</div>

<h3>7. Geometric verification: three conservation self-checks for causal attention</h3>


<section class="blk blk-eco">
  <h4><span class="ic">◈</span>When you meet projects like this later: for crossfade, do not turn it directly into an attention map</h4>
  <p>
    Attention's row-stochastic nature resembles audio weighted mixing, but treating \(A\) directly as a time-gain curve is <strong>not worth it</strong>: it guarantees neither monotonicity, \(C^1\) continuity, phase consistency, nor power conservation, and with few samples it learns the \(T\times T\) degrees of freedom as noise.
    What is worth keeping is the retrieval idea: use attention or a low-dimensional summary of it to predict transition points and timbre similarity, then hand the result to a constrained crossfade curve satisfying \(a(t)^2+b(t)^2=1\).
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Engineering note 1: FlashAttention (why never write the \(T \times T\) matrix to HBM?)</h4>
  <p>
    Naive attention writes the entire \(T \times T\) score matrix out to slow GPU main memory (HBM) and reads it back for softmax. At \(T = 32{,}768\), one matrix eats gigabytes and the GPU spends most of its time waiting on memory transfers.
    <strong>FlashAttention</strong> (Dao et al., 2022) cuts HBM traffic from \(O(T^2)\) to \(O(T)\) while producing the <strong>exact same mathematical output</strong>:
  </p>
  <ul>
    <li><strong>Tiling</strong>: load small blocks of \(Q, K, V\) into fast on-chip SRAM, compute partial attention inside SRAM, and never materialize the full \(T \times T\) matrix in HBM;</li>
    <li><strong>Online softmax</strong>: update the running row maximum \(m\) and normalization denominator \(\ell\) block by block without needing to see the whole row first.</li>
  </ul>
  <p>
    <strong>Real-world impact</strong>: from <strong>Llama 3</strong> to <strong>DeepSeek-V3</strong>, modern long-context training and serving run FlashAttention-2/3 by default, gaining a 2–4× real speedup purely by avoiding HBM round-trips.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Engineering note 2: Induction Heads — why few-shot prompting works with zero weight updates</h4>
  <p>
    Give ChatGPT two examples (<code>apple -> pomme</code>, <code>cat -> chat</code>) and ask <code>dog -></code> — without changing a single weight, it answers <code>chien</code>. This is <strong>In-Context Learning (ICL)</strong>.
    Mechanistic interpretability showed that a core circuit behind it is a two-layer attention relay called an <strong>Induction Head</strong>:
  </p>
  <ol>
    <li><strong>Layer 1 (previous-token head)</strong> copies each token's predecessor into its residual stream, tagging every position with "what came right before me";</li>
    <li><strong>Layer 2 (induction head)</strong> matches the current token against earlier positions whose predecessor tag matches, then copies whatever followed that earlier match.</li>
  </ol>
  <p>
    Stacked attention layers can therefore execute temporary pattern-matching algorithms purely inside a forward pass — no gradient updates required.
  </p>
</section>

<h3>8. 5 The KV cache ledger: GQA-7B at 32k is about 4.3GB; only MHA OOMs at 32k</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you have verified causal attention's conservation laws from the geometric angle.
  <strong>What this section adds:</strong> turn the formula into a VRAM bill — how much VRAM the KV cache actually takes at inference.
  <strong>How to read it:</strong> this is the most practical section in the chapter. Follow the 7B account once (bytes per token × context length) and OOM stops being magic.
</p>
<section class="blk blk-eco">
  <h4><span class="ic">◈</span>The KV cache ledger: compute before opening long context</h4>
  <p>
    <strong>One-line definition</strong>: KV cache is the \(K\), \(V\) vectors stored for every token already seen during decoding —
    storing them avoids recomputing each step, at the price of VRAM growing linearly with length. Its byte count has just one formula:
  </p>
  \[ M = 2 \cdot L \cdot h_{kv} \cdot d_{head} \cdot b \cdot T \]
  <p>
    where \(L\) is layer count, \(h_{kv}\) the number of KV heads (equals all heads under MHA, only the KV-group count under GQA), \(d_{head}\) per-head dimension,
    \(b\) bytes per element (2 for fp16), \(T\) context length, and the leading 2 is for one copy each of K and V.
    Hand-compute for Llama-3-8B-class GQA (\(L = 32\), \(h_{kv} = 8\), \(d_{head} = 128\), fp16):
    each token takes \(2 \times 32 \times 8 \times 128 \times 2 = 131072\) B (128 KiB).
  </p>
  <table class="tbl small">
    <thead><tr><th>Context length</th><th>KV cache</th><th>Plus 14GB weights</th><th>24GB card verdict</th></tr></thead>
    <tbody>
      <tr><td>4k</td><td>about 0.5GB</td><td>about 14.5GB</td><td>Runs</td></tr>
      <tr><td>8k</td><td>about 1GB</td><td>about 15GB</td><td>Runs</td></tr>
      <tr><td>16k</td><td>about 2.15GB</td><td>about 16.2GB</td><td>Runs, keep batch small</td></tr>
      <tr><td>32k</td><td>about 4.3GB</td><td>about 18.3GB</td><td>Runs, but little headroom</td></tr>
    </tbody>
  </table>
  <p>
    Check: \(131072 \times 4096 = 536870912\) B \(\approx 0.54\) GB; 32k is 8× 4k, so about 4.3GB.
    Contrast: with MHA (\(h_{kv} = 32\)), each token needs 0.5MB, so 32k is about 17.2GB and with weights about 31GB — only then does a 24GB card OOM —
    <strong>KV scales only with the number of KV heads</strong>, which is exactly why GQA is valuable.
    <strong>LLM payoff (with comparison)</strong>: fitting parameters does not mean the context will run — the first wall for long context is KV VRAM, not parameter count;
    batch must be multiplied in too (at batch 4, 32k context KV is about 17.2GB, and with weights you cross 24GB).
    Mitigations in cost order: GQA (store fewer KV-head groups, standard in LLaMA-class models), KV quantization (fp8/int8, half the VRAM for precision),
    windowing / eviction (drop the excess, trading long-range quality for VRAM). Read this table together with Lecture 02's fertility table:
    if fertility drops 3×, every GB figure here divides by 3 too.
  </p>
</section>

<h3>9. Inquiry ladder: from computing correctly to refuting wrong intuitions</h3>
<ol>
  <li>Write the Q, score, and output shapes for \(B=2,T=5,C=12,h=3\) first, then open the code to check.</li>
  <li>Hand-compute softmax for scores \((0,1,-\infty)\) and explain why the future position's weight is exactly 0.</li>
  <li>Prove that row sum 1 does not imply \(A^2=A\), then explain why that blocks the claim "attention is a projection."</li>
  <li>Apply the same RoPE rotation to both \(q,k\) and check the inner product is unchanged; then put them at different positions and watch only \(n-m\) remain.</li>
</ol>
<p class="cm">Hint: look at the last two dimensions for matrix multiply; the last dimension for softmax; \(R_m^\top R_n\) for RoPE.</p>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">When \(B=2,T=5,C=12,h=3\), what is the score matrix's shape?</p>
  <ul class="opts">
    <li>\((2,5,12,3)\)</li>
    <li data-ok>\((2,3,5,5)\)</li>
    <li>\((3,2,5,4)\)</li>
    <li>\((2,5,3,4)\)</li>
  </ul>
  <p class="why">Per-head width is \(d_h=4\); Q and K's last two dimensions multiply to give \((B,h,T,T)=(2,3,5,5)\).</p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">What extra condition must hold for a row-stochastic \(A\) to be called an orthogonal projection?</p>
  <ul class="opts">
    <li>Only that each row sums to 1</li>
    <li>Only that all elements are nonnegative</li>
    <li data-ok>It must also satisfy \(A=A^\top\) and \(A^2=A\)</li>
    <li>Only that \(A\) is lower triangular</li>
  </ul>
  <p class="why">Row-stochastic only means convex combination; an orthogonal projection must also be symmetric and idempotent. Causal masking usually makes the matrix asymmetric, so the name does not apply.</p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Why is the scaling factor \(1/\sqrt{128}\) rather than \(1/128\) when \(d_k=128\)?</p>
  <ul class="opts">
    <li>Because softmax only accepts integers</li>
    <li data-ok>The dot product's variance is \(d_k\); to bring variance (not standard deviation) back to 1, divide by \(\sqrt{d_k}\)</li>
    <li>Because this reduces \(T^2\) complexity to \(T\)</li>
    <li>Because RoPE requires a square root</li>
  </ul>
  <p class="why">If \(Z\) has variance \(d_k\), then \(Z/\sqrt{d_k}\) has variance \(d_k/d_k=1\); dividing by \(d_k\) over-shrinks the logit.</p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">For a crossfade-style task, what is the safest place for attention?</p>
  <ul class="opts">
    <li>Use each row's attention weights directly as left/right channel gains</li>
    <li data-ok>Use an attention summary to predict transition point or similarity, then generate gains with a constrained equal-power curve</li>
    <li>Remove all power and continuity constraints</li>
    <li>Let every time point learn its own independent \(T\times T\) matrix</li>
  </ul>
  <p class="why">Attention suits content retrieval; audio gains also need monotonicity, continuity, and energy constraints. Layering them preserves interpretability and reduces overfitting degrees of freedom.</p>
</div>

<h3>10. Rotary position encoding (RoPE): the complex-number geometry</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know attention only sees "how alike two tokens are" and ignores who comes before whom.
  <strong>What this section adds:</strong> inject position information — by rotation, not addition.
  <strong>How to read it:</strong> one conclusion is enough: after rotation, the dot product depends only on "how many words apart"; the complex derivation can wait for the second pass.
</p>
<p>
  Early Transformers added sinusoidal absolute-position encodings directly to token embeddings.
  Open models today (LLaMA-3, Qwen-2.5, Mistral) generally switch to <strong>RoPE (Rotary Position Embedding)</strong>.
  Its approach is clean: <strong>multiply vectors by rotation matrices in the complex plane, and inner products naturally carry relative position</strong>.
</p>
<p>
  Conclusion first: rotate \(q\) and \(k\) by angles determined by their positions, and the inner product retains only relative distance \(n - m\); absolute positions cancel.
  First look at the \(90\)-degree hand example with \(\theta = \pi / 2\) below; the rotation-group proof can wait for the second pass.
</p>

<div class="acc" data-t="Optional · Second pass: the RoPE rotation-group proof (inner product keeps only relative distance)" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>2D complex rotation derivation</h4>
  <p>
    View the 2D vector \(x = [x_1, x_2]^T\) as a complex number \(z = x_1 + i x_2\) on the complex plane.
    Rotation at position \(m\) corresponds to multiplying by the unit complex number \(e^{i m \theta}\):
  </p>
  \[ R_m x = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} \]
  <p>
    <strong>Theorem of inner-product relativity</strong>: compute the inner product of query at position \(m\) and key at position \(n\):
  </p>
  \[ \langle R_m q, \; R_n k \rangle = (R_m q)^T (R_n k) = q^T R_m^T R_n k \]
  <p>
    Because orthogonal rotation matrices satisfy \(R_m^T = R_{-m}\), and the rotation group is additive \(R_{-m} R_n = R_{n-m}\), we have:
  </p>
  \[ \langle R_m q, \; R_n k \rangle = q^T R_{n-m} k \]
  <p>
    The inner product depends only on relative distance \(n - m\), not absolute positions. For high-dimensional vectors just pair dimensions into 2D planes and multiply each by rotation matrices of different frequencies.
  </p>
  <p>
    If relative displacement is written \(\Delta=m-n\), define \(g(q,k,\Delta)=q^\top R_{-\Delta}k\), so \(\langle R_mq,R_nk\rangle=g(q,k,m-n)\). The minus sign is only a rotation-direction convention and does not change the "depends only on relative position" conclusion.
  </p>
</section>
  </div>
</div>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad C: concrete numbers for 2D RoPE rotation</h4>
  <p>
    Turn complex rotation into a hand-computable numeric example. Take frequency \(\theta = \pi / 2\),
    a \(90\)-degree rotation, so \(\cos(\theta) = 0\) and \(\sin(\theta) = 1\).
  </p>
  <p><strong>Scratch step 1: rotate a single vector</strong></p>
  \[ R_{1} = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}, \qquad x = \begin{bmatrix} 1 \\ 0 \end{bmatrix} \]
  \[ R_{1} x = \begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 0 \\ 1 \end{bmatrix} \]
  <p>
    In complex view \((0 + i \times 1) \times (1 + i \times 0) = 0 + i \times 1\),
    which moves the horizontal unit vector onto the vertical axis.
  </p>
  <p><strong>Scratch step 2: only the difference in relative distance remains</strong></p>
  \[ R_{m}^{T} R_{n} = R_{n-m} \]
  <p>
    Take query at position \(m = 1\), key at position \(n = 2\),
    relative displacement \(n - m = 1\), so the inner product becomes:
  </p>
  \[ \langle R_{1} q, R_{2} k \rangle = q^{T} R_{1} k \]
  <p>
    Take the simplest numbers \(q = k = [1, 0]^{T}\), so \(R_{1} k = [0, 1]^{T}\),
    and the inner product is \(1 \times 0 + 0 \times 1 = 0\).
    Put them at the same position and relative angle is \(0\), so the inner product returns to \(1\).
    That is the whole secret of relative position determining similarity.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Sequence length grows from 2k to 8k. The core dot-product compute of naive self-attention becomes how many times larger?</p>
  <ul class="opts">
    <li>2×</li>
    <li>4×</li>
    <li data-ok>16×</li>
    <li>64×</li>
  </ul>
  <p class="why">
    Sequence length \(T\) becomes 4× (\(8k / 2k = 4\)).
    Self-attention's dot-product complexity is \(\mathcal{O}(T^2)\), so compute becomes \(4^2 = 16\)×. That is the main pain of long-context optimization.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">In scaled dot-product attention, if you remove the division by \(\sqrt{d_k}\), what training problem is most likely as feature dimension \(d_k\) grows?</p>
  <ul class="opts">
    <li>Severe memory leak</li>
    <li data-ok>Dot-product variance too large, polarizing softmax and making backprop gradients nearly zero (vanishing gradient)</li>
    <li>Model cannot handle causal masks</li>
    <li>Attention heads cannot be concatenated</li>
  </ul>
  <p class="why">
    By the dot-product variance theorem, \(\mathrm{Var}(q \cdot k) = d_k\). Without dividing by \(\sqrt{d_k}\), softmax inputs have huge absolute values, probabilities tend to one-hot, and softmax's derivative saturates to zero, blocking gradient flow.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">What is RoPE's biggest mathematical advantage over adding absolute-position encodings directly to token embeddings?</p>
  <ul class="opts">
    <li>Zero computation</li>
    <li data-ok>Via the orthogonal group property of rotation operators, inner products depend naturally only on relative distance \((m - n)\) between two words</li>
    <li>It completely removes the need to divide by \(\sqrt{d_k}\)</li>
    <li>It lets you drop the causal mask</li>
  </ul>
  <p class="why">
    RoPE uses the group structure of 2D orthogonal rotation matrices \(R_m^T R_n = R_{n-m}\), so after rotation the dot product of two vectors depends only on relative displacement \((n - m)\), giving excellent relative-position invariance and length extrapolation.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 8</div>
  <p class="q">A Llama-3-8B-class GQA model (32 layers, 8 KV heads, \(d_{head}=128\), fp16) at 32k context: about how much KV cache per sequence? With about 14GB weights, will a 24GB card run it?</p>
  <ul class="opts">
    <li>about 17.2GB, about 31GB with weights, direct OOM</li>
    <li data-ok>about 4.3GB, about 18.3GB with weights — runs, but little headroom</li>
    <li>about 0.5GB, that is the 4k value</li>
    <li>about 137GB, because attention is quadratic</li>
  </ul>
  <p class="why">
    Per token \(2 \times 32 \times 8 \times 128 \times 2 = 131072\) B (128 KiB), so \(131072 \times 32768 \approx 4.3\) GB;
    with weights about 18.3GB, a 24GB card fits it. The 17.2GB figure comes from treating GQA as MHA (\(h_{kv} = 32\)) — KV scales only with KV-head count.
    Note it is attention compute \(O(T^2)\) that is quadratic; KV VRAM is linear — do not mix them: at 8× length compute goes 64× while VRAM goes 8×.
  </p>
</div>
`

});
