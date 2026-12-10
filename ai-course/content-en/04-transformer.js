/* content-en/04-transformer.js — Module 04: Transformer anatomy */

COURSE.registerEn({

  id: "m4",

  title: "Transformer Anatomy",

  tags: ["Core", "Math", "Must do"],

  body: String.raw`
<p class="lead">
  Follow one token (say, <code>is</code> in <code>The capital of France is</code>) into a 7B Transformer: its integer ID looks up a 4,096-number embedding vector, rides a shared highway through 32 identical blocks of attention and feed-forward layers, and exits ready to score every token in the vocabulary. When engineers call that model "7B," which matrices actually hold those 7 billion numbers—and why does it fit on a 16 GB consumer GPU for 4-bit or short-context BF16 inference yet crash an 80 GB A100 during full fine-tuning? This module opens a modern autoregressive Transformer (the dense Transformer recipe behind Llama 3, Qwen 2.5/3, and Gemma 2/3) matrix by matrix, deriving its parameter count, training floating-point operations (FLOPs), four-part GPU video memory (VRAM) budget, and pre-norm residual stream.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Track one tensor first: what question does each dimension answer?</h4>
  <p>
    Keep this map beside you before touching the formulas. Here \(B\) is batch size (sequences processed together), \(T\) is sequence length (tokens per sequence), \(d\) is hidden vector width, \(h\) is attention head count with per-head width \(d_{\text{head}} = d / h\), and \(V\) is vocabulary size. Whenever you meet a matrix, first ask "which dimension does it mix information along?"—then check its algebra.
  </p>
  <table class="tbl small">
    <thead><tr><th>Stage</th><th>Shape</th><th>Dimension meaning</th><th>Problem it solves</th></tr></thead>
    <tbody>
      <tr><td>Token IDs</td><td><code>[B, T]</code></td><td>Integer indices</td><td>Sequence length and batch size</td></tr>
      <tr><td>Embedding</td><td><code>[B, T, d]</code></td><td>Learnable vector per token</td><td>Turns discrete symbols into continuous features</td></tr>
      <tr><td>Q / K / V</td><td><code>[B,&nbsp;h,&nbsp;T,&nbsp;d_head]</code></td><td>Per-head queries, keys, and values</td><td>Lets each head specialize in different relations</td></tr>
      <tr><td>Attention scores</td><td><code>[B, h, T, T]</code></td><td>Every position scored against itself and earlier positions (future masked)</td><td>Grows quadratically with context length \(T\)</td></tr>
      <tr><td>Logits</td><td><code>[B, T, V]</code></td><td>Unnormalized vocabulary scores at each position</td><td>Fed into Softmax to sample the next token</td></tr>
    </tbody>
  </table>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core question</h4>
  <p>
    Before you rent a single GPU to pretrain a 1.5B model or full-parameter fine-tune an 8B model, check the ledger:
    <strong>how many FLOPs does the model burn per token, and how many GB of VRAM does training demand for weights, gradients, AdamW optimizer states, and activations?</strong>
    Guessing blindly leads straight to out-of-memory (OOM) crashes; four pen-and-paper equations let you predict every number before the run starts.
  </p>
</section>

<h3>1. Macro topology: the pre-norm residual stream</h3>
<p class="bridge">
  Attention alone only routes information across token positions. To build a full Transformer block, we wire an attention sublayer and a feed-forward network (MLP) onto a shared highway that carries each token's vector from layer to layer.
</p>
<p>
  Stack 100 neural layers end to end without a shortcut and gradients collapse to zero long before reaching the bottom. That is why modern large language models (Llama 3/4, Qwen 2.5/3, Gemma 2/3, and DeepSeek's dense layers) replaced the 2017 Transformer's post-norm layout with a <span class="t" data-tterm="Residual stream" data-d="The constant-width (B, T, d) backbone running through every Transformer block; each sublayer reads from it and adds an incremental update back.">pre-norm residual stream</span>, whose derivative includes an <span class="t" data-tterm="Identity Jacobian" data-d="The identity matrix I in the derivative of x + F(x), providing a direct gradient highway across deep layers.">identity Jacobian</span> at every layer:
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Residual stream</strong> is the constant-width \((B, T, d)\) backbone spanning every Transformer block: each sublayer reads a normalized copy of the stream, computes an update, and adds it back without changing the tensor's shape.</p>
  <p><strong>Identity Jacobian</strong> is the \(\mathbf{I}\) term in \(\partial(x + F(x))/\partial x = \mathbf{I} + \partial F/\partial x\), giving gradients a direct shortcut across deep stacks.</p>
</section>
<p>
  Algebraically, block \(l\) applies "normalize → sublayer → add back" twice—first for causal multi-head self-attention (MHA), then for the gated feed-forward network (SwiGLU):
</p>
\[ u_l = x_l + \mathrm{MHA}\!\big(\mathrm{RMSNorm}_1(x_l)\big), \qquad x_{l+1} = u_l + \mathrm{SwiGLU}\!\big(\mathrm{RMSNorm}_2(u_l)\big) \]
<div class="flow">
  <div class="nd">Input \(x_l\)</div><div class="ar">→</div>
  <div class="nd">RMSNorm</div><div class="ar">→</div>
  <div class="nd hi">Causal attention</div><div class="ar">→</div>
  <div class="nd">+ residual</div><div class="ar">→</div>
  <div class="nd">RMSNorm</div><div class="ar">→</div>
  <div class="nd hi">SwiGLU MLP</div><div class="ar">→</div>
  <div class="nd">+ residual</div><div class="ar">→</div>
  <div class="nd">Output \(x_{l+1}\)</div>
</div>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Scalar warmup: why the "+1" in the residual saves deep gradients</h4>
  <p>
    Forget matrices for a moment and track a single scalar through 100 layers. Without a residual shortcut, suppose each layer shrinks its input by \(x_{l+1} = 0.1\,x_l\): after 2 layers the derivative is \(0.1^2 = 0.01\), and after 100 layers it is \(0.1^{100} = 10^{-100}\)—completely dead.
  </p>
  <p>
    Now add a residual connection: \(x_{l+1} = x_l + c_l\,x_l = (1 + c_l)\,x_l\). Even if a sublayer saturates to \(c_l = 0\), the derivative is still \(1 + 0 = 1\) instead of zero. Notice a crucial catch, though: if every layer pushed in the same direction with \(c_l = +0.1\), then \(1.1^{100} \approx 13{,}781\) would <em>explode</em>. Real Transformers avoid both extremes by scaling each sublayer's output projection (\(W_O, W_{\text{down}}\)) by \(1/\sqrt{2L}\) around zero—for example, alternating \(+0.05\) and \(-0.05\) across 100 layers gives \((1.05 \times 0.95)^{50} = 0.9975^{50} \approx 0.88\), staying cleanly of order \(1\).
  </p>
</section>

<p>
  Writing one sublayer update compactly as \(x_{l+1} = x_l + F_l(\mathrm{RMSNorm}(x_l))\), differentiating gives an identity term \(\mathbf{I}\) at every step—unlike post-norm, where gradients must pass through a normalization Jacobian at every layer. Stability still relies on initialization, sublayer scaling, and learning rate; the matrix Jacobian proof sits in the optional box below.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild: why the industry converged on Pre-Norm + RMSNorm + SwiGLU + BF16</h4>
  <p>
    The shift away from the 2017 Transformer's Post-LayerNorm began with GPT-2, GPT-3, and Xiong et al. (2020), who showed that Post-Norm gradients spike near initialization unless carefully coddled with long warmups.
    Then in 2022, Meta published its candid engineering logbook for <strong>OPT-175B</strong>—a model that <em>already</em> used Pre-LayerNorm (paired with ReLU and FP16)—and revealed how fragile frontier training still was: engineers spent months fighting sudden loss spikes, FP16 overflows, manual learning-rate cuts, checkpoint rollbacks, and skipped batches.
    Those hard-won lessons pushed nearly every major 2024–2026 open-weight architecture—Llama 3/4, Mistral, Qwen 2.5/3, and DeepSeek-V3/R1—onto this chapter's baseline of <strong>Pre-Norm residual streams + RMSNorm + SwiGLU + BF16</strong> (notable variants: Gemma 2/3 pair GeGLU with pre/post RMSNorm, while DeepSeek-V3 and Llama 4 push pretraining to FP8, with DeepSeek-V3 also replacing GQA with Multi-Head Latent Attention).
  </p>
</section>

<div class="acc" data-t="Optional · Second pass: the Jacobian-product proof of the pre-norm residual stream" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Rigorous derivation: identity-term decomposition of residual gradients</h4>
  <p>
    <strong>Theorem:</strong> in a pre-norm stack, sublayer \(l\)'s forward map is
  </p>
  \[ x_{l+1} = x_l + F_l\!\big(\mathrm{RMSNorm}(x_l)\big) \]
  <p>
    Unrolling recursively across depth \(L\), the final representation \(x_L\) equals the initial input \(x_0\) plus the sum of every sublayer increment:
  </p>
  \[ x_L = x_0 + \sum_{l=0}^{L-1} F_l\!\big(\mathrm{RMSNorm}(x_l)\big) \]
  <p>
    Write \(N_l = \mathrm{RMSNorm}(x_l)\), \(J_l = \partial F_l / \partial N_l\) for the sublayer Jacobian with respect to its normalized input, and \(R_l = \partial N_l / \partial x_l\) for the normalization Jacobian. Differentiating layer \(l\) with the sum and chain rules gives:
  </p>
  \[ \frac{\partial x_{l+1}}{\partial x_l} = \mathbf{I} + J_l R_l \]
  <p>
    Chaining all \(L\) layers yields an ordered matrix product (rightmost acts first):
  </p>
  \[ \frac{\partial x_L}{\partial x_0} = \prod_{l=0}^{L-1}\!\big(\mathbf{I} + J_l R_l\big) = \mathbf{I} + \sum_{l} J_l R_l + \sum_{i \lt j} (J_j R_j)(J_i R_i) + \cdots \]
  <p>
    <strong>Key takeaway:</strong> the identity matrix \(\mathbf{I}\) guarantees a direct gradient channel bypassing every sublayer, but it does not by itself stop the cross-terms from blowing up; initialization, normalization scale, and learning rate still govern the product's largest stretching factor (its spectral norm). Treating the loss gradient as a row vector:
  </p>
  \[ \frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L}\prod_{l=0}^{L-1}\!\big(\mathbf{I} + J_l R_l\big) \]
  <p>
    By contrast, classic post-norm writes \(x_{l+1} = \mathrm{LN}(x_l + F_l(x_l))\) (using LayerNorm, detailed in Section 5), whose one-layer Jacobian is \(J_{\mathrm{LN},l}(\mathbf{I} + J_{F,l})\). Every path backward is forced through all \(L\) normalization Jacobians in sequence, leaving no clean \(\mathbf{I}\) highway.
  </p>
</section>
  </div>
</div>

<h3>2. The parameter-count formula: \(12 L d^2 + V d\)</h3>
<p class="bridge">
  Now that we know every matrix inside a single Transformer block, we can add up their shapes to get a scratch-paper formula for any model's parameter count.
</p>
<p>
  Let hidden width be \(d\), layer count \(L\), vocabulary size \(V\), and feed-forward intermediate width \(d_{ff}\). Throughout this chapter we treat each token vector \(x \in \mathbb{R}^{1 \times d}\) as a <strong>row vector</strong>, so linear layers multiply on the right (\(x W\)). Counting parameters matrix by matrix inside one block:
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Matrix-by-matrix parameter breakdown</h4>
  <ol>
    <li>
      <strong>Multi-head self-attention (MHA):</strong>
      four linear projection matrices \(W_Q, W_K, W_V \in \mathbb{R}^{d \times d}\) plus the output fusion matrix \(W_O \in \mathbb{R}^{d \times d}\):
      \[ \text{Param}_{\text{attn}} = 4 \times (d \times d) = 4 d^2 \]
      <em>Note: with grouped-query attention (GQA) using \(h_{kv}\) key/value heads, \(W_K\) and \(W_V\) shrink to shape \(d \times (h_{kv} d_{\text{head}})\), trimming attention parameters below \(4d^2\).</em>
    </li>
    <li>
      <strong>SwiGLU gated feed-forward network (MLP):</strong>
      SwiGLU uses three projection matrices—gate \(W_{\text{gate}}\), up \(W_{\text{up}}\), and down \(W_{\text{down}}\)—with shapes \(W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d \times d_{ff}}\) and \(W_{\text{down}} \in \mathbb{R}^{d_{ff} \times d}\):
      \[ \mathrm{SwiGLU}(x) = \Big(\mathrm{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\Big) W_{\text{down}} \]
      where \(\mathrm{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}\) is a smooth gating curve and \(\odot\) denotes element-wise (Hadamard) multiplication. (Gemma 2/3 use the closely related GeGLU with a GELU gate and the exact same \(3 d d_{ff}\) budget.) Total MLP parameters are:
      \[ \text{Param}_{\text{mlp}} = 3 \times (d \times d_{ff}) \]
      To match the parameter budget of a classic two-matrix FFN (\(2 \times d \times 4d = 8d^2\)), standard designs set \(d_{ff} \approx \frac{8}{3}d\) (rounded to a multiple of 128 or 256 for GPU Tensor Core alignment, such as \(11{,}008\) or \(14{,}336\) at \(d = 4096\)):
      \[ \text{Param}_{\text{mlp}} \approx 3 \times d \times \left(\tfrac{8}{3}d\right) = 8 d^2 \]
    </li>
    <li>
      <strong>Total parameters in one block:</strong>
      \[ \text{Param}_{\text{block}} = 4 d^2 + 8 d^2 = 12 d^2 \]
      <em>(Each block's two RMSNorms add only \(2d\) gain weights—\((2L+1)d\) across the full model, well under \(0.1\%\) of \(12Ld^2\)—so we safely drop them from the pen-and-paper estimate.)</em>
    </li>
  </ol>
  <p>
    Sum over \(L\) layers and add the \(V \times d\) vocabulary embedding table to get the classic estimation formula:
  </p>
  \[ N \approx 12 L d^2 + V d \]
  <p>
    <strong>Scaling insight:</strong> parameter count grows with the <em>square</em> of width \(d\) (\(d^2\)) but only linearly with depth \(L\). Doubling width quadruples the weight budget (and boosts matrix parallelism); doubling depth merely doubles it.
  </p>
  <p>
    <strong>Input embeddings, output head (<code>lm_head</code>), and weight tying:</strong>
    At the entrance, a \(V \times d\) table \(W_E\) looks up each token's embedding vector; at the exit, a \(d \times V\) projection \(W_{\text{out}}\) converts the final hidden vector back into vocabulary logits.
    Some models—especially smaller ones (GPT-2, Qwen 2.5 0.5B/1.5B, Qwen 3 0.6B–4B) as well as the Gemma 2/3 family—use <strong>weight tying</strong> (\(W_{\text{out}} = W_E^\top\)), counting that table once (\(Vd\)); larger models (Llama 3 8B/70B) untie them for extra expressiveness, doubling the vocabulary term to \(2Vd\).
  </p>
</section>

<h3>3. Counting compute: why training costs \(6N\) FLOPs per token</h3>
<p class="bridge">
  Once you know a model's parameter count \(N\), two lines of linear algebra turn it directly into training compute: \(2N\) FLOPs forward, \(4N\) backward, and \(6N\) per token overall.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Deriving the \(2N\) forward and \(4N\) backward FLOPs rule</h4>
  <p>
    <strong>Claim:</strong> multiplying a row vector of shape \((1 \times d_{\text{in}})\) by a weight matrix \(W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}\)—a General Matrix Multiply (<strong>GEMM</strong>)—costs approximately \(2\,d_{\text{in}} d_{\text{out}}\) floating-point operations.
  </p>
  <p><strong>Derivation:</strong></p>
  <p>
    Each entry of the output vector is a dot product of length \(d_{\text{in}}\):
    \[ y_j = \sum_{k=1}^{d_{\text{in}}} x_k W_{kj} \]
    That requires \(d_{\text{in}}\) multiplications and \(d_{\text{in}} - 1 \approx d_{\text{in}}\) additions—about \(2 d_{\text{in}}\) FLOPs per output component. Across \(d_{\text{out}}\) outputs, one matrix multiply costs roughly \(2\,d_{\text{in}} d_{\text{out}}\) FLOPs: <strong>2 FLOPs per weight parameter</strong>. Summing over all matrix-multiplied parameters \(N\) gives:
  </p>
  \[ C_{\text{forward}} \approx 2N \qquad (\text{FLOPs / token}) \]
  <p>
    <strong>Why backpropagation costs twice as much:</strong> for every linear layer \(Y = X W\), the backward pass must run <em>two</em> GEMMs of the exact same size:
  </p>
  <ol>
    <li>Gradient with respect to the inputs (to pass down to earlier layers): \(\dfrac{\partial \mathcal{L}}{\partial X} = \dfrac{\partial \mathcal{L}}{\partial Y} W^\top\) (\(\approx 2N\) FLOPs);</li>
    <li>Gradient with respect to the weights (to update parameters): \(\dfrac{\partial \mathcal{L}}{\partial W} = X^\top \dfrac{\partial \mathcal{L}}{\partial Y}\) (\(\approx 2N\) FLOPs).</li>
  </ol>
  <p>
    Adding forward (\(2N\)) and backward (\(4N\)) gives \(6N\) FLOPs per training token. Over a dataset of \(D\) total training tokens:
  </p>
  \[ C_{\text{train}} \approx 6 N D \qquad (\text{FLOPs}) \]
  <p>
    <strong>Two practical caveats:</strong> first, the input embedding matrix \(W_E\) is a table lookup (zero FLOPs), so strictly speaking \(N\) in \(6ND\) counts matrix-multiplied parameters (excluding \(W_E\), though including \(W_{\text{out}}\)). Second, parameter-free self-attention dot products (\(QK^\top\) and \(AV\)) add roughly \(2 L T d\) causal forward FLOPs per token—tiny whenever \(T \ll 12 d\) (for example, \(T \ll 49{,}000\) at \(d = 4096\)), which is why \(6ND\) dominates standard pretraining, though attention cost becomes substantial at 64k–128k contexts.
  </p>
</section>

<h3>4. The four pieces of training VRAM: solving the 16 GB vs. 80 GB mystery</h3>
<p>
  Now we can answer the opening mystery. Assume standard BF16 mixed precision and classic AdamW for full-parameter training of a 7B model (using decimal GB, \(1\text{ GB} = 10^9\) bytes, matching Figure 4.1 below). GPU memory breaks into four rigid buckets:
</p>
<table class="tbl small">
  <thead>
    <tr>
      <th>VRAM component</th>
      <th>Bytes per parameter</th>
      <th>7B model VRAM</th>
      <th>Why the GPU must store it</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Model weights</td>
      <td>2 bytes (bf16)</td>
      <td>14 GB</td>
      <td>Active weights used in forward and backward matrix multiplies</td>
    </tr>
    <tr>
      <td>Gradients</td>
      <td>2 bytes (bf16)</td>
      <td>14 GB</td>
      <td>Accumulated chain-rule derivatives during backpropagation</td>
    </tr>
    <tr>
      <td>AdamW optimizer states</td>
      <td>12 bytes (fp32)</td>
      <td><strong>84 GB</strong></td>
      <td>FP32 master copy (4 bytes), first moment \(m\) (4 bytes), second moment \(v\) (4 bytes)</td>
    </tr>
    <tr>
      <td><strong>Static VRAM subtotal</strong></td>
      <td><strong>16 bytes / param</strong></td>
      <td><strong>112 GB</strong></td>
      <td><strong>Required before a single training token enters the GPU</strong></td>
    </tr>
    <tr>
      <td>Forward activations</td>
      <td>Dynamic, \(\propto B \cdot T \cdot L \cdot d\)</td>
      <td>20–60 GB (uncheckpointed batch)</td>
      <td>Saved intermediates for backward (linear in \(T\) under FlashAttention; naive attention adds \(O(B h T^2 L)\)); full activation checkpointing trims a single-sequence (\(B=1\)) pass down to \(\sim 2\text{ GB}\) of saved block inputs</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>The punchline:</strong> during inference, you only need the 14 GB of BF16 weights plus a KV cache—fitting on a 16 GB GPU at short context (or under 6 GB in 4-bit quantization at 8K context, while 8K BF16 reaches ~16.2 GB and prefers a 24 GB card). During full fine-tuning, however, the optimizer states alone eat 84 GB—pushing static VRAM to <strong>112 GB</strong> before activations even arrive, crashing an 80 GB A100.
</p>
<p>
  That memory wall is why parameter-efficient adapters—<span class="t" data-tterm="LoRA" data-d="Low-Rank Adaptation: freeze base weights and train only tiny low-rank adapter matrices, cutting trainable parameters and optimizer VRAM by ~1000x.">LoRA</span> and <span class="t" data-tterm="QLoRA" data-d="Quantized LoRA: store frozen base weights in 4-bit precision while training 16-bit low-rank adapters, letting a single consumer GPU fine-tune 7B–70B models.">QLoRA</span>—transformed open-source fine-tuning:
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>LoRA (Low-Rank Adaptation)</strong> freezes the 7B pretrained weights and trains tiny low-rank update matrices instead, collapsing that 84 GB AdamW mountain down to a few megabytes.</p>
  <p><strong>QLoRA</strong> compresses those frozen base weights to 4-bit precision while training LoRA adapters in 16-bit, letting a single consumer GPU fine-tune 7B+ models.</p>
</section>

<div class="viz" data-viz="vram"></div>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Local inference check: shrinking a 1.5B model onto a laptop</h4>
  <p>
    For inference, weights dominate VRAM. At 16-bit BF16 precision, a 1.5B model needs \(1.5 \times 10^9 \times 2 \approx 3.0\text{ GB}\). Compress those weights to 4-bit quantization (AWQ, GPTQ, or GGUF <code>Q4_K_M</code>) and the weight memory footprint drops to <strong>roughly 1.0 GB</strong>—small enough that an ordinary laptop CPU can stream tens of tokens per second with no discrete GPU at all.
  </p>
</section>

<h3>5. Inside the modern block: RMSNorm vs. LayerNorm and SwiGLU</h3>
<p class="bridge">
  Before every attention and MLP sublayer, normalization keeps activations from drifting off scale, while SwiGLU controls which features get amplified—here is the exact algebra behind both operators.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>RMSNorm (Root Mean Square Normalization)</strong> rescales each token vector by its root mean square and a learned gain \(\gamma\), skipping LayerNorm's mean-subtraction step.</p>
  <p><strong>SwiGLU (Swish-Gated Linear Unit)</strong> pairs a SiLU-activated gate matrix with a linear up-projection so the MLP acts like a learned dimmer switch over every hidden feature.</p>
</section>

<p>
  Normalization acts independently on every token vector \(x \in \mathbb{R}^d\) along the hidden dimension, never mixing statistics across tokens. Classic <strong>LayerNorm</strong> subtracts the mean \(\mu\), divides by the standard deviation (stabilized by a tiny constant \(\epsilon \approx 10^{-5}\text{–}10^{-6}\) to prevent division by zero), and applies learned scale \(\gamma\) and shift \(\beta\):
</p>
\[ \mu(x) = \frac{1}{d}\sum_{i=1}^{d} x_i, \qquad \sigma^2(x) = \frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2, \qquad \mathrm{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta \]
<p>
  <strong>RMSNorm</strong> drops both mean-centering and the bias vector \(\beta\), rescaling only by the root mean square:
</p>
\[ \mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \gamma \]
<table class="tbl small">
  <thead><tr><th>Property</th><th>LayerNorm</th><th>RMSNorm</th><th>Engineering implication</th></tr></thead>
  <tbody>
    <tr><td>Centering</td><td>Subtracts mean \(\mu\)</td><td>No mean subtraction</td><td>One fewer reduction pass over the vector</td></tr>
    <tr><td>Learnable params</td><td>Gain \(\gamma\) and bias \(\beta\)</td><td>Gain \(\gamma\) only</td><td>Simpler fused GPU kernel</td></tr>
    <tr><td>Normalization axis</td><td>Last dimension \(d\)</td><td>Last dimension \(d\)</td><td>Token-independent; preserves causality</td></tr>
    <tr><td>Numerical guard</td><td>Requires \(\epsilon\)</td><td>Requires \(\epsilon\)</td><td>Omitting \(\epsilon\) risks division by zero (NaN)</td></tr>
  </tbody>
</table>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Worked example: LayerNorm vs. RMSNorm on \(x = (1, 2, 3, 4)\)</h4>
  <p>Take unit gain (\(\gamma = \mathbf{1}\)), zero bias (\(\beta = \mathbf{0}\)), and \(\epsilon \approx 0\):</p>
  <ol>
    <li><strong>LayerNorm:</strong> mean \(\mu = 2.5\), variance \(\sigma^2 = \frac{(-1.5)^2 + (-0.5)^2 + 0.5^2 + 1.5^2}{4} = 1.25\), standard deviation \(\sigma = \sqrt{1.25} \approx 1.118\). Dividing \(x - \mu\) by \(\sigma\) gives \(\approx (-1.342, -0.447, 0.447, 1.342)\).</li>
    <li><strong>RMSNorm:</strong> root mean square \(\sqrt{(1 + 4 + 9 + 16)/4} = \sqrt{7.5} \approx 2.739\). Dividing \(x\) directly by \(\sqrt{7.5}\) gives \(\approx (0.365, 0.730, 1.095, 1.461)\).</li>
  </ol>
  <p>
    <strong>Hardware payoff:</strong> decode normalizes <strong>twice</strong> per layer per generated token (once before attention, once before the MLP). Dropping mean-centering trims memory bandwidth and simplifies fused normalization kernels (Zhang &amp; Sennrich 2019 measured 7%–64% speedups on smaller unfused models; on modern fused 7B–70B LLMs, the end-to-end gain is a modest few percent, with equal stability). Note that RMSNorm does <em>not</em> meaningfully save VRAM—dropping \(\beta\) removes only \(2Ld\) parameters (\(\approx 0.5\text{ MB}\) in BF16) on a 7B model.
  </p>
  <p class="cm">Check your intuition: add \(+10\) to every entry of \(x\). LayerNorm's output does not budge; RMSNorm's output changes completely because it keeps the vector's offset rather than zero-centering it.</p>
</section>

<p>
  <strong>How SwiGLU works:</strong> From Section 2,
  \(\mathrm{SwiGLU}(x) = \big(\mathrm{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}\).
  Instead of passing \(x W_{\text{up}}\) through a fixed activation like ReLU, SwiGLU projects \(x\) in parallel through two matrices: \(x W_{\text{up}}\) proposes candidate features in \(\mathbb{R}^{d_{ff}}\), while \(\mathrm{SiLU}(x W_{\text{gate}})\) acts as a smooth, input-dependent valve that dials each feature up or suppresses it near zero before \(W_{\text{down}}\) writes the result back into the \(d\)-dimensional residual stream.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (2024): "Massive Activations" hiding inside the residual stream</h4>
  <p>
    In 2024, Sun et al. (<em>Massive Activations in Large Language Models</em>, COLM 2024) probed the residual streams of Llama 2, Llama 3, Mistral, and GPT-2 and uncovered a startling phenomenon: a tiny handful of fixed channels (fewer than 0.01% of entries, mostly on initial or delimiter tokens) carried magnitudes <strong>1,000× larger</strong> than their neighbors—values in the thousands sitting inside a stream of numbers near 1.
    These spikes were not bugs: zeroing them out immediately wrecked perplexity, because the network used them as implicit bias anchors for attention (closely related to Module 03's attention sinks).
    Their extreme dynamic range also explains why naive 4-bit or 8-bit quantization destroys model quality unless methods like AWQ or SmoothQuant explicitly protect those outlier channels.
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (2024–2025): QK-Norm, logit soft-capping, and peri-norm</h4>
  <p>
    Even Pre-Norm blocks are not invincible over trillions of tokens: raw attention logits inside \(QK^\top\) can still grow unchecked late in training until Softmax saturates and loss spikes.
    <strong>Gemma 2</strong> (2024) clamped attention logits with a smooth \(\tanh\) <strong>soft-cap</strong>, while <strong>OLMo 2</strong> (late 2024), <strong>Gemma 3</strong> (2025, which replaced attention soft-capping), and <strong>Qwen 3</strong> (2025, which also dropped QKV biases) converged on <strong>QK-Norm</strong>—applying per-head RMSNorm to Query and Key vectors right before RoPE and the dot product.
    Both <strong>Gemma 2/3</strong> (peri-norm) and <strong>OLMo 2</strong> (reordered post-sublayer RMSNorm) also normalize sublayer outputs inside the residual branch to bound stream variance without breaking the identity shortcut.
  </p>
</section>

<h3>6. Putting the ledger together: dissecting Llama 3 8B on scratch paper</h3>
<p class="bridge">
  Let us test every formula in this chapter against a real frontier model—Meta's <strong>Llama 3 8B</strong>—and see how closely our pen-and-paper ledger matches reality.
</p>
<p>
  Llama 3 8B has \(L = 32\) layers, hidden width \(d = 4096\), \(h = 32\) query heads (\(d_{\text{head}} = 128\)), \(h_{kv} = 8\) key/value heads (4:1 GQA), SwiGLU width \(d_{ff} = 14{,}336 = 3.5\,d\), vocabulary \(V = 128{,}256\), and <strong>untied</strong> input/output embeddings.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>End-to-end audit of Llama 3 8B</h4>
  <ol>
    <li>
      <strong>Exact parameter count vs. quick formula:</strong>
      With 4:1 GQA, \(W_Q\) and \(W_O\) each have \(d^2\) weights while \(W_K\) and \(W_V\) shrink to \(\frac{1}{4}d^2\) each, so attention uses \((1 + 0.25 + 0.25 + 1)d^2 = 2.5 d^2 \approx 41.94\text{M}\) per layer. Meta reinvested the saved budget into a wider SwiGLU MLP: \(3 \times d \times 3.5d = 10.5 d^2 \approx 176.16\text{M}\) per layer. Together each block holds \(13 d^2 + 2d \approx 218.11\text{M}\) parameters (adding back the two RMSNorm gain vectors), giving \(32 \times 218.11\text{M} \approx 6.98\text{B}\) in the backbone (plus a negligible \(d = 4{,}096\) final RMSNorm). Add untied embeddings \(2 V d = 2 \times 128{,}256 \times 4096 \approx 1.05\text{B}\) (a full <strong>13% of the entire model</strong> just in the vocabulary tables) for an exact total of <strong>\(8.03\text{B}\)</strong>. Our 10-second rule \(12Ld^2 + 2Vd = 6.44\text{B} + 1.05\text{B} = 7.49\text{B}\) lands within 6.7% without looking up a single GQA or MLP tweak.
    </li>
    <li>
      <strong>Pretraining FLOPs on 15 trillion tokens:</strong>
      Subtracting the zero-FLOP input lookup table \(W_E\) (\(0.525\text{B}\)) leaves \(N_{\text{matmul}} \approx 7.50\text{B}\) matrix-multiplied parameters. Training on \(D = 1.5 \times 10^{13}\) tokens burns
      \[ C_{\text{train}} \approx 6 \times (7.50 \times 10^9) \times (1.5 \times 10^{13}) \approx 6.8 \times 10^{23}\text{ FLOPs} \]
    </li>
    <li>
      <strong>Inference vs. full training VRAM:</strong>
      BF16 inference weights take \(2 \times 8.03 \approx 16.1\text{ GB}\) (fitting comfortably on a 24 GB GPU with room for the GQA KV cache, or \(\sim 4.5\text{ GB}\) in 4-bit quantization on a laptop). Full BF16 + AdamW training needs \(16 \times 8.03 \approx \mathbf{128.5\text{ GB}}\) of static VRAM <em>before</em> activations—immediately explaining why full training demands multi-GPU sharding (Module 06) while single-GPU customization relies on LoRA/QLoRA (Module 07).
    </li>
  </ol>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">A classic-architecture model with \(L = 24\) layers, hidden width \(d = 2048\), and vocabulary \(V = 32{,}000\) (with weight tying) has a total parameter count closest to:</p>
  <ul class="opts">
    <li>about 0.3 B</li>
    <li>about 0.7 B</li>
    <li data-ok>about 1.3 B</li>
    <li>about 3.5 B</li>
  </ul>
  <p class="why">
    Using \(N \approx 12 L d^2 + V d\): the backbone holds \(12 \times 24 \times 2048^2 = 288 \times 4.194 \times 10^6 \approx 1.208 \times 10^9\), and the tied embedding table adds \(32{,}000 \times 2048 \approx 0.066 \times 10^9\). Total: \(1.274 \times 10^9 \approx 1.3\text{ B}\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Why does SwiGLU have \(3 d d_{ff}\) parameters while a classic two-layer FFN has \(2 d d_{ff}\)?</p>
  <ul class="opts">
    <li data-ok>SwiGLU pairs a gate projection with an up-projection before the down-projection</li>
    <li>SwiGLU adds a learnable bias vector to every hidden channel inside the block</li>
    <li>The SiLU activation stores a separate trainable lookup table of size \(d \times d_{ff}\)</li>
    <li>The residual branch inserts an extra linear projection matrix back to width \(d\)</li>
  </ul>
  <p class="why">
    \(\mathrm{SwiGLU}(x) = \big(\mathrm{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}\) uses three matrices: \(W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}\). To keep parameter and compute budgets equal to a classic \(4d\) FFN (\(8d^2\)), designs shrink \(d_{ff}\) to roughly \(\frac{8}{3}d\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Why did deep modern LLMs switch from post-norm to pre-norm residual blocks?</p>
  <ul class="opts">
    <li>Pre-norm cuts forward matrix-multiply FLOPs in half across every Transformer block</li>
    <li>Pre-norm eliminates the need for learning-rate warmup or careful weight scaling</li>
    <li>Pre-norm removes half of the learnable normalization gain parameters in each layer</li>
    <li data-ok>Pre-norm keeps a direct shortcut bypassing each block's normalization Jacobian</li>
  </ul>
  <p class="why">
    Under pre-norm, the depth-\(L\) Jacobian is \(\prod_{l=0}^{L-1}(\mathbf{I} + J_l R_l)\), which always contains a direct identity term \(\mathbf{I}\) bypassing each block's normalization and sublayer (though initialization, scale, and step size still matter to prevent explosion). Post-norm places normalization outside the residual addition, forcing gradients through every layer's normalization Jacobian in sequence.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In full-parameter training, why does one token cost roughly \(2N\) FLOPs forward but \(4N\) FLOPs backward?</p>
  <ul class="opts">
    <li>AdamW's momentum update adds \(2N\) extra floating-point multiplies on each token</li>
    <li data-ok>Each linear layer runs two full-sized backward GEMMs for input and weight gradients</li>
    <li>Backpropagation runs the forward pass twice per layer to verify numerical accuracy</li>
    <li>Mixed-precision BF16 rounding doubles the arithmetic operations in each dot product</li>
  </ul>
  <p class="why">
    Forward \(Y = XW\) takes one GEMM (\(\approx 2N\) FLOPs). Backward requires two equal-sized GEMMs per layer—\(\partial \mathcal{L}/\partial X = (\partial \mathcal{L}/\partial Y) W^\top\) (\(\approx 2N\) FLOPs) to propagate gradients earlier and \(\partial \mathcal{L}/\partial W = X^\top (\partial \mathcal{L}/\partial Y)\) (\(\approx 2N\) FLOPs) to update weights—making backward roughly twice forward (\(4N\) FLOPs).
  </p>
</div>

<div class="quiz quiz-blank" data-ans="85" data-tol="1">
  <div class="qlabel">Fill in · Work it out</div>
  <p class="q">From the Transformer backbone estimate \(N \approx 12 L d^2\), a GPT-2-Small-sized backbone with \(L = 12\) layers and hidden width \(d = 768\) has roughly how many million non-embedding parameters? (Round to the nearest whole number, in millions)</p>
  <div class="blank-wrap">
    <input type="text" class="blank-input" placeholder="Enter an integer in millions..." />
    <button class="blank-btn">Submit</button>
    <span class="blank-feedback"></span>
  </div>
  <p class="why">
    \(12 \times L \times d^2 = 12 \times 12 \times 768^2 = 144 \times 589{,}824 = 84{,}934{,}656 \approx 85\text{M}\). (Adding GPT-2 Small's tied \(50{,}257 \times 768 \approx 38.6\text{M}\) token embeddings plus \(1{,}024 \times 768 \approx 0.8\text{M}\) positional embeddings brings the full model to \(\approx 124\text{M}\) parameters.)
  </p>
</div>
`

});
