/* content-en/26-workflow.js — Build Your Own LLM: A Complete Guide to Karpathy's Zero to Hero and nanoGPT from First Principles */

COURSE.registerEn({

  id: "m26",

  title: "Build Your Own LLM: A Complete Guide to Karpathy's Zero to Hero and nanoGPT from First Principles",

  tags: ["Karpathy's full series", "nanoGPT", "First principles", "Resource table", "Study index"],

  body: String.raw`
<p class="lead">
  Before you start fine-tuning and modifying open-source large models, it's worth going back through the <strong>first principles</strong>.
  Neural Networks: Zero to Hero is a series by <strong>Andrej Karpathy</strong>, a former OpenAI founding member and Tesla AI director.
  It takes you from scalar gradients all the way to GPT-2, taking the large model apart and writing every piece from scratch.
  This section puts the full course, key timestamps, and official repositories in a table you can come back to any time.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Two hands-on paths: Building from scratch and building a real project</h4>
  <p>
    Before you start, get clear on what each path is for:
  </p>
  <ul>
    <li><strong>Write nanoGPT from scratch (learn the principles)</strong>: Write the causal attention mask, forward and backward passes, weight decay, and optimizer step yourself. Large models will stop feeling mysterious.</li>
    <li><strong>Fine-tune open-source Qwen-2.5 (build a project)</strong>: In a real Crossfade, research modeling, or business project, nobody trains a toy model from scratch on 1MB of text. The usual approach is to pick an open-source foundation model, like Alibaba's Qwen-2.5, and fine-tune it for your domain.</li>
  </ul>
</section>

<h3>1. Complete resource table for Karpathy's Zero to Hero</h3>
<p>
  The videos start with tiny scalar gradients and build up to a complete large language model. Bookmark this list and revisit the relevant episode whenever you get stuck on a concept:
</p>
<table class="tbl">
  <thead><tr><th>No. / topic</th><th>Main learning goal</th><th>Official videos and source code</th><th>Key timestamps to watch</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>1. micrograd</strong><br>Scalar backpropagation engine</td>
      <td>Write Python automatic differentiation (autograd) from scratch to understand scalar gradient calculations and the chain rule.</td>
      <td>
        <a href="https://www.youtube.com/watch?v=VMj-3S1tku0" target="_blank" rel="noopener">YouTube (2h 25m)</a><br>
        <a href="https://github.com/karpathy/micrograd" target="_blank" rel="noopener"><code>karpathy/micrograd</code></a>
      </td>
      <td>
        <code>0:14:00</code> Geometric intuition for derivatives<br>
        <code>0:38:00</code> Build the Value expression graph<br>
        <code>1:15:00</code> Write recursive topological sorting for backward by hand
      </td>
    </tr>
    <tr>
      <td><strong>2. makemore (1~5)</strong><br>Autoregressive character language model</td>
      <td>Go from a bigram statistical model, the Bengio 2003 MLP, and BatchNorm to hierarchical generation with WaveNet.</td>
      <td>
        <a href="https://www.youtube.com/watch?v=PaCmpygFfXo" target="_blank" rel="noopener">YouTube (5 lectures in the series)</a><br>
        <a href="https://github.com/karpathy/makemore" target="_blank" rel="noopener"><code>karpathy/makemore</code></a>
      </td>
      <td>
        <code>Part 2 - 0:25:00</code> Embedding lookup<br>
        <code>Part 3 - 0:40:00</code> Weight initialization and saturated neurons<br>
        <code>Part 4 - 0:50:00</code> Work out tensor gradients entirely by hand
      </td>
    </tr>
    <tr>
      <td><strong>3. Let's build GPT</strong><br>Build nanoGPT from scratch</td>
      <td>Start with the matrix math behind attention and write a decoder-only Transformer line by line in pure PyTorch.</td>
      <td>
        <a href="https://www.youtube.com/watch?v=kCc8FmEb1nY" target="_blank" rel="noopener">YouTube (1h 56m)</a><br>
        <a href="https://github.com/karpathy/nanoGPT" target="_blank" rel="noopener"><code>karpathy/nanoGPT</code></a>
      </td>
      <td>
        <code>0:38:00</code> Intuition for self-attention's matrix multiplications<br>
        <code>1:04:00</code> Lower-triangular causal mask (tril)<br>
        <code>1:24:00</code> Residual connections and Pre-LayerNorm
      </td>
    </tr>
    <tr>
      <td><strong>4. GPT Tokenizer</strong><br>Byte-level BPE tokenizer</td>
      <td>Dig into Unicode and UTF-8 and write a Byte-Pair Encoding tokenizer entirely by hand that can handle any input without out-of-vocabulary tokens.</td>
      <td>
        <a href="https://www.youtube.com/watch?v=zduSFxRajkE" target="_blank" rel="noopener">YouTube (2h 13m)</a><br>
        <a href="https://github.com/karpathy/minbpe" target="_blank" rel="noopener"><code>karpathy/minbpe</code></a>
      </td>
      <td>
        <code>0:26:00</code> How BPE counts adjacent pairs<br>
        <code>0:48:00</code> Iterative training and the merge rules table<br>
        <code>1:12:00</code> Compare how GPT-2 and GPT-4 split text with regexes
      </td>
    </tr>
    <tr>
      <td><strong>5. build-nanogpt</strong><br>Reproduce GPT-2 (124M)</td>
      <td>Speed up training step by step, from a single-GPU PyTorch loop to FlashAttention, BF16 mixed precision, and distributed training with DDP.</td>
      <td>
        <a href="https://www.youtube.com/watch?v=l8pRSuU81PU" target="_blank" rel="noopener">YouTube (4h 01m)</a><br>
        <a href="https://github.com/karpathy/build-nanogpt" target="_blank" rel="noopener"><code>karpathy/build-nanogpt</code></a>
      </td>
      <td>
        <code>0:30:00</code> Efficient batch slicing with DataLoader<br>
        <code>1:32:00</code> Integrate the FlashAttention kernel<br>
        <code>1:58:00</code> Group AdamW parameters for weight decay
      </td>
    </tr>
  </tbody>
</table>

<h3>2. How the architecture evolved from nanoGPT to modern large models (Qwen-2.5)</h3>
<p>
  Once you understand Karpathy's hand-written nanoGPT, you already know 90% of the basic structure of today's mainstream large models. Modern open-source models, such as Alibaba's <strong>Qwen-2.5</strong>, make just four changes to the classic Transformer:
</p>
<table class="tbl small">
  <thead><tr><th>Component</th><th>Classic nanoGPT (GPT-2 standard)</th><th>Modern production models (Qwen-2.5 / LLaMA-3)</th><th>Why it changed and what you gain</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Positional encoding</strong></td>
      <td>Learned absolute positional embeddings (learned absolute PE)</td>
      <td><strong>Rotary positional encoding (RoPE, Rotary Position Embedding)</strong></td>
      <td>Lets the model sense relative distance. Interpolation alone can extend the context to 128k.</td>
    </tr>
    <tr>
      <td><strong>Normalization layer</strong></td>
      <td>Layer normalization (LayerNorm: subtracts the mean, divides by the variance)</td>
      <td><strong>Root mean square normalization (RMSNorm: skips mean subtraction)</strong></td>
      <td>Skipping mean subtraction cuts memory access costs and raises throughput by about 7%~10%.</td>
    </tr>
    <tr>
      <td><strong>Activation function</strong></td>
      <td>GELU activation</td>
      <td><strong>SwiGLU gating unit (Gated Linear Unit)</strong></td>
      <td>Adds a learnable multiplicative gating branch, giving the model more power to fit nonlinear functions.</td>
    </tr>
    <tr>
      <td><strong>Attention mechanism</strong></td>
      <td>Multi-head self-attention (MHA, Multi-Head Attention)</td>
      <td><strong>Grouped-query attention (GQA, Grouped-Query Attention)</strong></td>
      <td>Several groups of queries share a set of keys and values, so the KV cache uses much less VRAM during inference.</td>
    </tr>
  </tbody>
</table>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Moving on to a real project</h4>
  <p>
    After working through these resources, you'll be able to read and modify model code.
    Starting in <strong>lecture 27</strong>, you'll <strong>work through the entire process in the cloud</strong>:
    spin up a free GPU container on Kaggle, download the real open-source Qwen-2.5 model, and use LoRA to turn it into an assistant built for the Crossfade project.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">In Andrej Karpathy's minbpe tutorial, why do you need to build your tokenizer on a byte-level foundation?</p>
  <ul class="opts">
    <li>Because single-byte calculations are 10 times faster than multi-byte calculations</li>
    <li data-ok>UTF-8 on modern computers uses 256 basic byte values (0~255). With bytes as the base, you can represent any text without loss, including unseen words, rare languages, and emoji. There are no out-of-vocabulary (OOV) items.</li>
    <li>Because GPU CUDA cores can only read 8-bit integers</li>
    <li>Because this fixes the model's vocabulary size at 256 forever</li>
  </ul>
  <p class="why">
    Byte-level BPE eliminates unknown-token markers such as <code>&lt;unk&gt;</code>. This is what lets modern large models cover all kinds of languages.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">For interdisciplinary modeling, such as Crossfade, or other real projects, why is fine-tuning an open-source base model like Qwen usually a better choice than training a large model from scratch?</p>
  <ul class="opts">
    <li>Because the open-source community bans individuals from writing a Transformer from scratch</li>
    <li data-ok>Pretraining a capable large model from scratch that handles common sense, logic, and domain-specific grammar takes trillions of tokens and millions of dollars in compute. A tiny model trained on personal compute is only useful as a teaching toy. Fine-tuning a mature foundation model transfers its general skills to a specialized field at very low compute cost.</li>
    <li>Because the Python interpreter can't handle calculations with over 10 million parameters</li>
    <li>Because models trained from scratch can't save their weights to disk</li>
  </ul>
  <p class="why">
    Pretraining pours general knowledge into the model by feeding it huge amounts of public web data. That costs a lot. Fine-tuning shapes behavior and adds specialized skills with a few hundred high-quality domain examples. You can do it yourself on a free GPU.
  </p>
</div>
`

});
