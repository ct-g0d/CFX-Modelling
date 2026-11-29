/* content-en/04-transformer.js — Module 04: Transformer anatomy */

COURSE.registerEn({

  id: "m4",

  title: "Transformer Anatomy",

  tags: ["Core", "Math", "Must do"],

  body: String.raw`
<p class="lead">
  When an engineer says "7B, 14B, or 70B model," which tensors do those numbers actually refer to?
  Two models both labelled 7B — why does one fit on a single 16 GB consumer card while the other instantly throws OOM (out of memory) during fine-tuning even on an 80 GB A100?
  This lecture follows Andrej Karpathy's <code>nanoGPT</code> style, taking apart every matrix and operator in a modern autoregressive Transformer one by one,
  settling the parameter count, training FLOPs, and the four big pieces of VRAM (weights, gradients, optimizer, activations), plus an algebraic derivation of the identity residual stream in pre-norm.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>0.5 Track one tensor first: what question does each dimension answer?</h4>
<p>
  Read this table before the formulas. (B) is how many samples are processed at once, (T) is how many tokens per sample, (D) is hidden vector width, (h) is attention head count, and (V) is vocabulary size.
  When you see a matrix, first ask "which dimension does it mix information along," then ask about its algebraic properties.
</p>
<table class="tbl small">
  <thead><tr><th>Stage</th><th>Shape</th><th>Dimension meaning</th><th>Real problem it solves</th></tr></thead>
  <tbody>
    <tr><td>Token IDs</td><td><code>[B, T]</code></td><td>Integer indices</td><td>How long the input is, how big the batch is</td></tr>
    <tr><td>Embedding</td><td><code>[B, T, D]</code></td><td>Learnable representation of each token</td><td>Turn discrete symbols into computable features</td></tr>
    <tr><td>Q / K / V</td><td><code>[B, h, T, d_head]</code></td><td>Query, key, and value for each head</td><td>Decide what tokens read from each other</td></tr>
    <tr><td>Attention scores</td><td><code>[B, h, T, T]</code></td><td>Score of each position against each position</td><td>The longer the context, the pricier this table</td></tr>
    <tr><td>Logits</td><td><code>[B, T, V]</code></td><td>Unnormalized scores over the vocabulary at each position</td><td>Handed to the sampler to generate the next token</td></tr>
  </tbody>
</table>
  <h4><span class="ic">✓</span>Learning goal: build an analytic intuition linking hardware compute and model architecture</h4>
  <p>
    After this lecture you should be able to:
    <strong>(1)</strong> estimate any Transformer model's total parameter count with paper and pencil in 5 minutes (to over 95% accuracy);
    <strong>(2)</strong> derive why one token needs \(2N\) FLOPs forward and \(4N\) FLOPs backward;
    <strong>(3)</strong> see pre-norm's identity gradient shortcut from the total differential, and understand why it trains better than post-norm;
    <strong>(4)</strong> read RMSNorm, SwiGLU, and the pre-norm residual stream in Karpathy-style nanoGPT line by line.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core question</h4>
  <p>
    You plan to train a lightweight custom Transformer module locally or in the cloud (say 1.5B scale),
    or fine-tune an 8B multi-task model in the cloud.
    Before you start, account for yourself:
    <strong>how many floating-point operations does this model burn per token forward? How many GB of VRAM does training need?
    How much is weights? How much is AdamW momentum? How much are intermediate activations from backprop?</strong>
    If you can only give a vague estimate, what follows is repeated OOM and trial and error.
  </p>
</section>

<h3>1. Macro topology: the pre-norm residual stream and sublayer anatomy</h3>
<p class="bridge">
  <strong>Connecting back:</strong> the last section broke attention down to the matrix level but did not put it back in the whole model.
  <strong>What this section adds:</strong> what one block looks like — one residual backbone plus two sublayers.
  <strong>How to read it:</strong> just remember the shape "the backbone itself is untouched, sublayers only add increments on top"; every formula here is an expansion of that.
</p>
<p>
  Modern large language models (Llama-3, DeepSeek, Qwen-2.5) have almost all abandoned the 2017 original Transformer's post-norm structure,
  uniformly adopting <strong>pre-normalization residual streams</strong>:
</p>
<div class="flow">
  <div class="nd">Input representation \(x_l\)</div><div class="ar">→</div>
  <div class="nd">RMSNorm</div><div class="ar">→</div>
  <div class="nd hi">Causal multi-head self-attention</div><div class="ar">→</div>
  <div class="nd">＋ residual connection</div><div class="ar">→</div>
  <div class="nd">RMSNorm</div><div class="ar">→</div>
  <div class="nd hi">SwiGLU feed-forward network (MLP)</div><div class="ar">→</div>
  <div class="nd">＋ residual connection</div><div class="ar">→</div>
  <div class="nd">Output representation \(x_{l+1}\)</div>
</div>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Warm up with a scalar: why the 1 in the residual saved the gradient</h4>
  <p>Forget matrices, look at one dimension: let each layer be \(x_{l+1} = x_l + 0.1\,x_l = 1.1\,x_l\), start \(x_0 = 2\), so \(x_1 = 2.2\), \(x_2 = 2.42\). Every layer's derivative is \(1.1\); two layers multiply to \(1.1^2 = 1.21\) — always of order 1.</p>
  <p>Contrast with no residual, \(x_{l+1} = 0.1\,x_l\): after two layers the gradient is only \(0.1^2 = 0.01\), after 100 layers it is \(0.1^{100}\) — straight to zero. Pre-norm's identity term turns each layer's 0.1 into \(1 + 0.1\).</p>
  <p>LLM payoff: this is why hundred-layer Transformers can be trained at all — gradient norm does not collapse exponentially with depth, saving the GPU hours you would spend tuning and rebuilding after a blowup. Below we do the same account for matrices.</p>
</section>

<p>
  Conclusion first: pre-norm makes each layer \(x_{l+1}=x_l+F_l(\mathrm{RMSNorm}(x_l))\); differentiating brings an identity matrix term \(\mathbf{I}\) along for free, giving gradients a direct path down the residual backbone. That is why it trains better than post-norm, where every layer must multiply by another normalization Jacobian. But direct does not mean never exploding — sublayer scale, initialization, and learning rate still decide total gradient. Remember this conclusion and the scalar example above; the full Jacobian-product proof below is for the second pass.
</p>

<div class="acc" data-t="Optional · Second pass: the Jacobian-product proof of the pre-norm identity residual stream" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>STEP-level rigorous analysis: the gradient direct-path theorem for pre-norm residual streams</h4>
  <p>
    <strong>Theorem (identity-term decomposition of residual gradients):</strong>
    in a pre-norm architecture, block \(l\)'s forward map is:
  </p>
  \[ x_{l+1} = x_l + F_l\big(\mathrm{RMSNorm}(x_l)\big) \]
  <p>
    By recursive substitution, a depth-\(L\) network's final output \(x_L\) expands explicitly as the initial input \(x_0\) plus the absolute sum of every sublayer increment:
  </p>
  \[ x_L = x_0 + \sum_{l=0}^{L-1} F_l\big(\mathrm{RMSNorm}(x_l)\big) \]
  <p>
    Write \(N_l=\mathrm{RMSNorm}(x_l)\), \(J_l=\partial F_l/\partial N_l\) for the sublayer's Jacobian with respect to normalized input, and \(R_l=\partial N_l/\partial x_l\) for the normalization Jacobian. Differentiating layer \(l\) pointwise, the product rule gives:
  </p>
  \[ \frac{\partial x_{l+1}}{\partial x_l}=\mathbf{I}+J_lR_l \]
  <p>
    Along the chain rule, the exact input-output Jacobian at depth \(L\) is an ordered product (rightmost acts first):
  </p>
  \[ \frac{\partial x_L}{\partial x_0}=\prod_{l=0}^{L-1}\big(\mathbf{I}+J_lR_l\big) \]
  <p>
    Expanding this non-commuting matrix product, the first few terms are:
  </p>
  \[ \mathbf{I}+\sum_l J_lR_l+\sum_{i&lt; j}(J_jR_j)(J_iR_i)+\cdots \]
  <p>
    <strong>Essence of the math</strong>: the identity matrix does provide a direct gradient channel bypassing sublayers, but it does not guarantee the other terms stay bounded; initialization, normalization scale, and learning rate still decide the product's spectral norm. If the loss gradient is a row vector, then:
  </p>
  \[ \frac{\partial \mathcal{L}}{\partial x_0}=\frac{\partial \mathcal{L}}{\partial x_L}\prod_{l=0}^{L-1}\big(\mathbf{I}+J_lR_l\big) \]
  <p>
    Classic post-norm instead has \(x_{l+1}=\mathrm{LN}(x_l+F_l(x_l))\), whose one-layer Jacobian is \(J_{\mathrm{LN},l}(\mathbf{I}+J_{F,l})\), so total gradient must also multiply every layer's normalization Jacobian. Pre-norm's identity term improves deep optimization conditions; "no decay and no explosion" only follows under additional norm bounds and step-size conditions — it cannot be asserted from the structural formula alone.
  </p>
</section>
  </div>
</div>



<h3>2. The parameter-count formula: \(12 L d^2 + |\mathcal{V}| d\)</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know which matrices make up a block.
  <strong>What this section adds:</strong> sum those matrix sizes to get the parameter-count formula.
  <strong>How to read it:</strong> the \(12Ld^2\) term is the core — memorize it if you can; for the vocabulary term just know why it exists.
</p>
<p>
  Let hidden dimension be \(d\), layer count \(L\), vocabulary size \(|\mathcal{V}|\), and FFN intermediate hidden dimension \(d_{ff}\).
  We account for parameters matrix by matrix within one block:
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Matrix-by-matrix algebraic breakdown</h4>
  <ol>
    <li>
      <strong>Multi-head self-attention (MHA):</strong>
      four linear projection matrices \(W_Q, W_K, W_V \in \mathbb{R}^{d \times d}\) plus output fusion matrix \(W_O \in \mathbb{R}^{d \times d}\).
      \[ \text{Param}_{\text{attn}} = 4 \times (d \times d) = 4 d^2 \]
      <em>Note: with grouped-query attention GQA (\(h_{kv}\) KV heads), the column dimension of \(W_K, W_V\) shrinks to \(h_{kv} d_{\text{head}}\), reducing parameters accordingly.</em>
    </li>
    <li>
      <strong>SwiGLU gated feed-forward network (MLP):</strong>
      SwiGLU has three projection matrices — gate \(W_{\text{gate}}\), up \(W_{\text{up}}\), and down \(W_{\text{down}}\):
      \[ \mathrm{SwiGLU}(x) = W_{\text{down}}\Big( \mathrm{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x) \Big) \]
      where \(W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d \times d_{ff}}\) and \(W_{\text{down}} \in \mathbb{R}^{d_{ff} \times d}\).
      \[ \text{Param}_{\text{mlp}} = 3 \times (d \times d_{ff}) \]
      Under the design rule of keeping parameters comparable to the classic two-layer FFN (\(2 \times 4d^2 = 8d^2\)), we usually set \(d_{ff} \approx \frac{8}{3}d\).
      Substituting:
      \[ \text{Param}_{\text{mlp}} \approx 3 \times d \times \left(\tfrac{8}{3}d\right) = 8 d^2 \]
    </li>
    <li>
      <strong>Total parameters in one block:</strong>
      \[ \text{Param}_{\text{block}} = 4 d^2 + 8 d^2 = 12 d^2 \]
    </li>
  </ol>
  <p>
    Sum over \(L\) layers and add the vocabulary embedding matrix (embedding \(|\mathcal{V}| \times d\)) to get the usual estimation formula:
  </p>
  \[ N \approx 12 L d^2 + |\mathcal{V}| d \]
  <p>
    <strong>Scaling insight</strong>: parameter count grows with the square of width \(d\) (\(d^2\)) but only linearly with depth \(L\).
    So widening costs more than deepening, but wider models have more matrix parallelism.
  </p>
  <p>
    <strong>Input embeddings, unembedding (<code>lm_head</code>), and weight tying</strong>:
    At the entrance, a \(|\mathcal{V}| \times d\) embedding matrix \(W_E\) maps each token ID to a vector; at the exit, a \(d \times |\mathcal{V}|\) output projection \(W_{\text{out}}\) turns the final hidden vector back into vocabulary logits.
    Smaller models (like <strong>GPT-2, Gemma 2, Qwen-2.5-0.5B/1.5B</strong>) use <strong>weight tying</strong> (\(W_{\text{out}} = W_E^\top\)) so those two huge tables count only once (\(|\mathcal{V}|d\), matching the formula above); larger models (like <strong>Llama-3-8B/70B</strong>) untie them for extra expressiveness, turning the embedding term into \(2|\mathcal{V}|d\).
  </p>
</section>

<h3>3. STEP-level account of FLOPs and the four pieces of VRAM</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you can now count a model's parameters.
  <strong>What this section adds:</strong> derive from parameter count how much compute training takes and how much VRAM it occupies.
  <strong>How to read it:</strong> accept "forward \(2N\), backward \(4N\)" first; the step-by-step derivation later in the section can wait for the second pass.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why forward is \(2N\) and backward is \(4N\) FLOPs?</h4>
  <p>
    <strong>Claim</strong>: multiplying a row vector of shape \((1 \times d_{\text{in}})\) by weight matrix \(W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}\) (a GEMM)
    requires exactly \(2 \times d_{\text{in}} d_{\text{out}}\) floating-point operations.
  </p>
  <p><strong>Proof:</strong></p>
  <p>
    Each element of the output vector is a dot product of length \(d_{\text{in}}\):
    \[ y_j = \sum_{k=1}^{d_{\text{in}}} x_k W_{kj} \]
    That takes \(d_{\text{in}}\) multiplies and \(d_{\text{in}} - 1 \approx d_{\text{in}}\) adds.
    Each output component costs \(2 d_{\text{in}}\) operations, and there are \(d_{\text{out}}\) components, so total FLOPs are \(2 d_{\text{in}} d_{\text{out}}\).
    Since all learnable parameters \(N\) are made of these weight matrices, the pure parameter forward matrix-multiply cost per token is exactly:
  </p>
  \[ C_{\text{forward}} \approx 2N \qquad (\text{FLOPs/token}) \]
  <p>
    <strong>Backpropagation needs two matrix multiplies</strong>:
    when chaining gradients backward, for each layer \(Y = X W\):
  </p>
  <ol>
    <li>Partial derivative w.r.t. input features: \(\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top\), equivalent to one same-sized GEMM (\(2N\) FLOPs);</li>
    <li>Partial derivative w.r.t. weight matrix: \(\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}\), also one same-sized GEMM (\(2N\) FLOPs).</li>
  </ol>
  <p>
    Adding them, backward needs \(4N\) FLOPs; with forward's \(2N\), one full gradient iteration per token costs:
  </p>
  \[ C_{\text{train}} \approx 6 N D \qquad (\text{FLOPs}) \]
  <p>where \(D\) is total tokens consumed in training. This is the core compute basis of LLM scaling laws such as Chinchilla.</p>
</section>

<h3>4. The four pieces of training VRAM: why a single 24 GB card cannot fully fine-tune a 7B model</h3>
<p>
  Assume standard bf16 mixed precision and classic AdamW for full-parameter fine-tuning. VRAM cost has four rigid components:
</p>
<table class="tbl small">
  <thead>
    <tr>
      <th>VRAM component</th>
      <th>Bytes per parameter</th>
      <th>Actual VRAM for a 7B model</th>
      <th>Underlying math and engineering</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Model weights</td>
      <td>2 bytes (bf16)</td>
      <td>14 GB</td>
      <td>Used for forward activation computation</td>
    </tr>
    <tr>
      <td>Gradients</td>
      <td>2 bytes (bf16)</td>
      <td>14 GB</td>
      <td>Accumulated chain-rule derivatives during backward</td>
    </tr>
    <tr>
      <td>Optimizer state</td>
      <td>12 bytes (fp32)</td>
      <td><strong>84 GB</strong></td>
      <td>AdamW must keep fp32 master weights (4B), first moment \(m\) (4B), and second moment \(v\) (4B)</td>
    </tr>
    <tr>
      <td><strong>Static VRAM subtotal</strong></td>
      <td><strong>16 bytes / parameter</strong></td>
      <td><strong>112 GB</strong></td>
      <td><strong>Does not include any batch forward activations yet</strong></td>
    </tr>
    <tr>
      <td>Forward activations</td>
      <td>Dynamic, proportional to \(B \cdot T \cdot L \cdot d\)</td>
      <td>20 \(\sim\) 60 GB</td>
      <td>Saves intermediate results for backward differentiation; compressible with activation checkpointing</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>The brutal conclusion</strong>:
  a single 24 GB card (say an RTX 4090 or 3090) cannot even hold a 7B model's static weights plus gradients, let alone the 84 GB AdamW optimizer state.
  That is the root reason <span class="t" data-tterm="LoRA" data-d="Low-Rank Adaptation: freeze base weights, fine-tune only low-rank decomposition increments, compressing trainable parameters by 1000×.">LoRA</span>
  and <span class="t" data-tterm="QLoRA" data-d="Quantize base weights to 4-bit so consumer GPUs can fine-tune 7B-scale models.">QLoRA</span>
  changed the open-source game — trainable parameters shrink by a thousand times, and the optimizer VRAM mountain disappears.
</p>

<div class="viz" data-viz="vram"></div>

<h3>5. Reading nanoGPT's architecture line by line</h3>
<p>
  In one Transformer block of a modern large model, two operators dominate: <strong>RMSNorm pre-normalization</strong> and the <strong>SwiGLU gated feed-forward network</strong>. Below is the minimum code capturing what they really compute:
</p>

<p><strong>1. RMSNorm operator core:</strong></p>
<p>\[ \text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma \]</p>
<p>
  <strong>Line-by-line algebra</strong>: <code>x.pow(2).mean(-1)</code> computes the mean of squared features; <code>torch.rsqrt</code> computes the reciprocal square root, skipping the mean-centering step of traditional LayerNorm; finally multiply by learnable scale <code>gamma</code>. Models like LLaMA-3 and Qwen-2.5 all use it, improving hardware throughput by roughly 7%–15%.
</p>

<p><strong>2. SwiGLU gated feed-forward (FFN) core:</strong></p>
<p>\[ \text{SwiGLU}(x) = \left( \text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}}) \right) W_{\text{down}} \]</p>
<p>
  <strong>Line-by-line algebra</strong>: input vector \(x\) is multiplied by two up-projection matrices; the <code>W_gate</code> channel passes through the SiLU activation as a smooth switch and multiplies element-wise (Hadamard product) with <code>W_up</code>'s linear features, finally <code>W_down</code> projects back to residual-stream dimension.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>How this connects to industrial deployment: local on-device VRAM budget for a 1.5B model</h4>
  <p>
    After training a roughly 1.5B model, how do you run it smoothly on consumer hardware or an ordinary laptop?
  </p>
  <p>
    <strong>Quantization and the VRAM ledger</strong>:
    at full FP16 / BF16 precision, 1.5B weights take about \(1.5 \times 10^9 \times 2 \approx 3.0\) GB of VRAM.
    Switch to 4-bit weight quantization (say AWQ, GPTQ, or GGUF Q4_K_M) and the weight volume drops to <strong>around 1.0 GB</strong>.
    With llama.cpp or ONNX Runtime, even an ordinary laptop CPU with no discrete GPU can stream out at tens of tokens/s.
  </p>
</section>

<h3>6. LayerNorm vs RMSNorm: two scale controls on the same residual stream</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you already treat the residual stream as the backbone running through the whole network.
  <strong>What this section adds:</strong> every so often the backbone needs a "scale calibration," and RMSNorm is the version that cuts half the moves.
  <strong>How to read it:</strong> the key is which step the two normalizations differ at (whether you subtract the mean); the formulas themselves are simple.
</p>
<p>
  <span class="t" data-tterm="Residual stream" data-d="The backbone representation spanning many Transformer blocks, always keeping \((B,T,d)\) width; each sublayer writes only one increment into it.">Residual stream</span>
  has constant width \(d\), and normalization works token by token on the last dimension. LayerNorm removes the mean then divides by standard deviation:
</p>
\[ \mu(x)=\frac1d\sum_{i=1}^{d}x_i,\qquad \sigma^2(x)=\frac1d\sum_{i=1}^{d}(x_i-\mu)^2,\qquad \mathrm{LN}(x)=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}\odot\gamma+\beta \]
<p>
  RMSNorm does not subtract the mean and introduces no bias, scaling only by root mean square:
</p>
\[ \mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\frac1d\sum_{i=1}^{d}x_i^2+\epsilon}}\odot g \]
<table class="tbl small">
  <thead><tr><th>Item</th><th>LayerNorm</th><th>RMSNorm</th><th>Implication for training</th></tr></thead>
  <tbody>
    <tr><td>Centering</td><td>Subtract \(\mu\)</td><td>No mean subtraction</td><td>RMSNorm needs one fewer statistic</td></tr>
    <tr><td>Learnable parameters</td><td>\(\gamma,\beta\)</td><td>Only \(g\)</td><td>Slightly fewer parameters, simpler kernel</td></tr>
    <tr><td>Normalization axis</td><td>Last dimension \(d\)</td><td>Last dimension \(d\)</td><td>Does not mix statistics across tokens</td></tr>
    <tr><td>Failure signal</td><td>Depends on \(\epsilon\) when variance nears 0</td><td>Also depends on \(\epsilon\)</td><td>Removing \(\epsilon\) produces NaN</td></tr>
  </tbody>
</table>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Hand calc 2: two normalizations of \(x=(1,2,3,4)\)</h4>
  <ol>
    <li>LayerNorm: \(\mu=2.5\), \(\sigma^2=1.25\), so standardized is about \((-1.342,-0.447,0.447,1.342)\).</li>
    <li>RMSNorm: root mean square \(\sqrt{(1+4+9+16)/4}=\sqrt{7.5}\approx2.739\), giving about \((0.365,0.730,1.095,1.460)\).</li>
    <li>Both preserve relative scale information, but RMSNorm does not force the vector mean to zero — that is the engineering trade-off making it common in modern LLMs.</li>
  </ol>
  <p>LLM payoff: RMSNorm saves one mean reduction plus one element-wise shift versus LayerNorm; decode normalizes once per layer per step, so what is saved is memory bandwidth and VRAM.</p>
  <p class="cm">Hint: add a constant to every component of \(x\) — LayerNorm is unchanged while RMSNorm changes. Think about whether that affects residual-stream expressiveness.</p>
</section>

<h3>7. Tensor flow through one block: everything returns to \((B,T,d)\)</h3>
<p>
  Pre-norm forward can be written as twice "normalize → sublayer → add back to residual":
</p>
\[ u_l=x_l+\mathrm{MHA}(\mathrm{Norm}_1(x_l)),\qquad x_{l+1}=u_l+\mathrm{MLP}(\mathrm{Norm}_2(u_l)) \]
<p>
  Each sublayer produces only an increment shaped like \(x_l\). <span class="t" data-tterm="Identity Jacobian" data-d="The derivative of the residual add \(x+F(x)\) contains the identity matrix \(I\); it preserves a direct path for deep backprop but does not guarantee all gradients stay bounded.">Identity Jacobian</span>
  \(I\) explains why gradients can flow straight back along the backbone; actual stability still depends on initialization, normalization, and learning rate.
</p>
<table class="tbl small">
  <thead><tr><th>Node</th><th>Shape</th><th>Typical operator</th><th>Evidence to save</th></tr></thead>
  <tbody>
    <tr><td>token embedding</td><td>\((B,T)\to(B,T,d)\)</td><td>Table lookup</td><td>Integer token IDs and dtype</td></tr>
    <tr><td>attention input</td><td>\((B,T,d)\)</td><td>Norm → QKV → \(T\times T\) weights</td><td>Mask direction, row sums, upper triangle</td></tr>
    <tr><td>attention residual</td><td>\((B,T,d)\)</td><td>\(u=x+\Delta_{\mathrm{attn}}\)</td><td>Shape unchanged before and after add</td></tr>
    <tr><td>MLP intermediate</td><td>\((B,T,d_{ff})\)</td><td>SwiGLU three matrices</td><td>Element-wise product of gate and up</td></tr>
    <tr><td>block output</td><td>\((B,T,d)\)</td><td>\(x'=u+\Delta_{\mathrm{mlp}}\)</td><td>Can feed the next layer</td></tr>
  </tbody>
</table>
<p class="cm">Hint: if any step outputs \((B,d,T)\), you swapped the sequence axis and channel axis; the residual add will not fix that for you.</p>

<h3>8. Crossfade: similar convex combinations, different energy constraints</h3>
<p class="bridge">
  <strong>Connecting back:</strong> by now the account for one Transformer block is complete.
  <strong>What this section adds:</strong> step outside language models and see what goes wrong when the same "weighted combination" is moved to audio fade-in/out.
  <strong>How to read it:</strong> this is a cross-domain comparison, decoupled from later chapters; holding on to the one difference "weight sum of 1 ≠ energy conservation" is enough.
</p>
<p>
  Mixing two audio signals \(x(t),z(t)\) is written \(y(t)=a(t)x(t)+b(t)z(t)\). Linear fade takes \(a=1-u,b=u\),
  with \(u\in[0,1]\). If the two signals are nearly uncorrelated with equal power \(P\), mixed power is:
</p>
\[ \mathbb{E}|y|^2\approx P\big(a^2+b^2\big) \]
<p>
  The linear curve gives \(a^2+b^2=1/2\) at the center \(u=1/2\), creating about a \(-3\) dB energy dip.
  <span class="t" data-tterm="Equal-power crossfade" data-d="A crossfade with \(a^2+b^2=1\); commonly \(a=\cos(\pi u/2),b=\sin(\pi u/2)\), avoiding the center energy dip for uncorrelated signals.">Equal-power crossfade</span>
  takes \(a=\cos(\pi u/2),b=\sin(\pi u/2)\), guaranteeing \(a^2+b^2=1\).
</p>
<p>
  When endpoints also need smooth velocity, use <span class="t" data-tterm="Smoothstep" data-d="A cubic curve mapping \(u\in[0,1]\) to \(s(u)=3u^2-2u^3\); it satisfies \(s'(0)=s'(1)=0\), reducing abrupt transitions at boundaries.">smoothstep</span>
  \(s(u)=3u^2-2u^3\), which satisfies \(s'(0)=s'(1)=0\).
</p>
<table class="tbl small">
  <thead><tr><th>Mechanism</th><th>Weight constraint</th><th>Smoothness / energy property</th><th>Role in crossfade</th></tr></thead>
  <tbody>
    <tr><td>Attention</td><td>\(A_{ij}\ge0,\sum_jA_{ij}=1\)</td><td>Guarantees convex combination, not time monotonicity or power conservation</td><td>Predict similarity, transition point, or retrieved segment</td></tr>
    <tr><td>Linear fade</td><td>\(a+b=1\)</td><td>Continuous endpoints, possible center energy dip</td><td>Baseline and control experiment</td></tr>
    <tr><td>Equal-power fade</td><td>\(a^2+b^2=1\)</td><td>Near-constant total energy for uncorrelated equal-power signals</td><td>Default audio gain curve</td></tr>
    <tr><td>Smoothstep</td><td>\(s\in[0,1]\)</td><td>First derivative zero at endpoints</td><td>Reduce clicks and boundary jumps</td></tr>
  </tbody>
</table>
<section class="blk blk-eco">
  <h4><span class="ic">◈</span>When you meet projects like this later: is a Transformer worth it for crossfade?</h4>
  <p>
    Suppose later you get a crossfade project with only a few hundred samples. Directly training a full Transformer to predict the gain at every sample point is <strong>not worth it</strong>: parameter degrees of freedom, data needs, and debugging cost all exceed the benefit.
    What is worth doing is a small model or frozen encoder predicting transition time, loudness difference, and similarity; final \(a(t),b(t)\) are still generated by equal-power and \(C^1\) constraints. The model handles content; the physical curve handles energy and smoothness.
  </p>
</section>

<h3>9. Minimal implementation in 30 minutes: verify a block is not peeking at the future</h3>




<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">A classic-architecture model with \(L=24\) layers, hidden dimension \(d=2048\), vocabulary 32,000 (weight tying) has a total parameter count closest to?</p>
  <ul class="opts">
    <li>about 0.3 B</li>
    <li data-ok>about 1.3 B</li>
    <li>about 3.5 B</li>
    <li>about 12 B</li>
  </ul>
  <p class="why">
    From the core estimation axiom \(N \approx 12 L d^2 + |\mathcal{V}| d\). Substituting: \(12 \times 24 \times 2048^2 = 288 \times 4.194 \times 10^6 \approx 1.208 \times 10^9\). Vocabulary embedding term is \(32000 \times 2048 \approx 0.065 \times 10^9\). Together about \(1.27 \times 10^9 \approx 1.3\text{ B}\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Why does modern SwiGLU have \(3 d d_{ff}\) parameters while the original Transformer's classic FFN has \(2 d d_{ff}\)?</p>
  <ul class="opts">
    <li>Because SwiGLU adds an extra bias vector</li>
    <li data-ok>Because SwiGLU introduces gating, splitting the single up-projection into two parallel matrices — a gate projection and an up content projection — which together with the down matrix need 3 matrices</li>
    <li>Because the activation function itself needs matrix parameters</li>
    <li>To make the residual connection addable</li>
  </ul>
  <p class="why">
    \(\mathrm{SwiGLU}(x) = W_{\text{down}}\big(\mathrm{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big)\). It has three learnable matrices \(W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}\). To keep compute and parameter cost equal, industry usually shrinks intermediate dimension \(d_{ff}\) from the traditional \(4d\) to about \(\frac{8}{3}d\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Why have modern very-deep LLMs universally dropped post-norm for pre-norm residual structures?</p>
  <ul class="opts">
    <li>Because pre-norm's forward matrix multiply is twice as fast</li>
    <li data-ok>Pre-norm's residual backbone always contains an identity direct term \(\mathbf{I}\), giving deep gradients one more direct path (still needing initialization and step size, as the text qualifies)</li>
    <li>Because pre-norm needs no learning rate</li>
    <li>To halve parameter count</li>
  </ul>
  <p class="why">
    Under pre-norm, total output is the direct sum of input and every layer's increment. The total differential chain rule is an ordered product of \((\mathbf{I}+J_lR_l)\) per layer, which always contains identity term \(\mathbf{I}\) when expanded, guaranteeing a direct gradient channel in the residual stream; post-norm normalizes after every residual add, so deep differentiation faces multiplying normalization Jacobians that decay.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In full-parameter training, why does a model with \(N\) parameters cost only about \(2N\) FLOPs per token forward but about \(4N\) FLOPs per token backward?</p>
  <ul class="opts">
    <li>Because the optimizer update step needs extra additions</li>
    <li data-ok>Backpropagation must compute two different gradient sets for each linear matrix multiply: one partial derivative w.r.t. input features (to propagate to earlier layers) and one w.r.t. weight parameters (for parameter update) — equivalent to two same-sized GEMMs</li>
    <li>Because backward must run forward twice for verification</li>
    <li>It is an extra cost from mixed-precision rounding</li>
  </ul>
  <p class="why">
    For one forward step \(Y = XW\), one matrix multiply is needed (\(2N\) FLOPs). In backward, the chain rule requires two terms: \(\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top\) (a full GEMM, \(2N\) FLOPs) and \(\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}\) (another full GEMM, \(2N\) FLOPs), so backward compute is strictly twice forward (\(4N\) FLOPs).
  </p>
</div>
<div class="quiz quiz-blank" data-ans="19" data-tol="1">
  <div class="qlabel">Fill in · Work it out</div>
  <p class="q">From the Transformer non-embedding parameter estimate \(N \approx 12 L d^2\), if layers \(L=6\) and hidden dimension \(d=512\), about how many M (millions) of parameters does this backbone have? (Enter an integer, e.g. 19)</p>
  <div class="blank-wrap">
    <input type="text" class="blank-input" placeholder="Enter the integer and click submit to check..." />
    <button class="blank-btn">Submit</button>
    <span class="blank-feedback"></span>
  </div>
  <p class="why">
    \(12 \times L \times d^2 = 12 \times 6 \times 512^2 = 72 \times 262,144 = 18,874,368 \approx 18.9\text{M} \approx 19\text{M}\). Keep \(12Ld^2\) on scratch paper and you can instantly compute any model backbone's parameter scale without opening code.
  </p>
</div>


`

});
