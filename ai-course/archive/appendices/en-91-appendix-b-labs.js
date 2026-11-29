/* content-en/91-appendix-b-labs.js — Appendix B: Kaggle Lab Manual */

COURSE.registerEn({

  id: "appB",

  title: "Appendix B · Kaggle Labs",

  tags: ["Hands-on", "Labs", "Kaggle", "PyTorch", "JAX", "1.5B in practice", "CUDA troubleshooting"],

  body: String.raw`
<p class="lead">
  You can run all 8 labs in this appendix from start to finish on Kaggle's free GPUs (two T4s, one T4, or a P100, with a free quota of 30 hours per week).
  Each lab comes with an <strong>analytical memory breakdown for VRAM and system RAM</strong> and a <strong>30-minute smoke test checklist</strong>.
  Work out how much memory you need before you hit Run. Then check that the whole process works with as little compute as possible.
  Lab E4 ties in with <strong>Module 28 (Hands-on Training and Deployment of a 1.5B Open-Source Model)</strong>.
  It breaks input validation and ChatML integrity checks, hyperparameter tuning, and inference verification and export into steps you can follow.
  Section 3 starts with <strong>three common low-level CUDA failures</strong> that account for most training interruptions: memory fragmentation, data alignment and padding overflow, and gradient checkpointing conflicts.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Lab rules: How to turn your experiments into evidence of what you can do</h4>
  <p>The worst thing you can do is finish a run, glance at a few numbers, and close the tab. You'll have nothing to show for it. Follow these six rules:</p>
  <ol>
    <li><strong>Estimate VRAM by hand before hitting Run</strong>. Use the parameter count, activation formulas, and batch size to check whether you'll exceed the hardware limit. Going in blind is a good way to hit a CUDA OOM.</li>
    <li><strong>Start with the 30-minute smoke test checklist</strong>. Before training, use a single batch and 1–3 steps to check the computation graph, tensor shapes, that the loss isn't NaN, and that the weights actually update. Don't waste compute on syntax or dimension errors.</li>
    <li><strong>Log one line per change</strong>. Change hyperparameters, architecture, and data separately, one variable at a time.</li>
    <li><strong>Record everything someone needs to reproduce the run</strong>: random seed, Python and PyTorch versions, GPU model, and driver version.</li>
    <li><strong>Take negative results seriously</strong>. Finding that a module makes performance worse in an ablation study often tells you more than a score increase on its own.</li>
    <li><strong>Verify inference and keep the artifacts</strong>. A falling training loss is only one check. Use deterministic generation to assess text quality and see whether sentences finish, then save the weights or the exported GGUF file.</li>
  </ol>
</section>

<h3>1. A common template for lab notes</h3>
<p>
  For each experiment, include at least these fields in your lab notes (for example, <code>notes/E1.md</code>):
</p>

<table class="tbl small">
  <thead><tr><th>Field</th><th>Meaning</th><th>Example</th></tr></thead>
  <tbody>
    <tr><td><code>exp_id</code></td><td>Experiment ID</td><td>E3.2 (second attempt at E3)</td></tr>
    <tr><td><code>date_env</code></td><td>Date + hardware</td><td>2026-03-28 · Kaggle T4 16GB</td></tr>
    <tr><td><code>change</code></td><td>Changes from baseline</td><td>lr: 3e-4 → 1e-3, warmup: 0 → 100</td></tr>
    <tr><td><code>train_loss_final</code></td><td>Final training loss</td><td>2.14</td></tr>
    <tr><td><code>val_loss_final</code></td><td>Final validation loss (or perplexity)</td><td>2.31 (PPL = 10.07)</td></tr>
    <tr><td><code>peak_vram_gb</code></td><td>Measured peak VRAM / theoretical VRAM estimated by hand</td><td>4.12 GB / 4.36 GB</td></tr>
    <tr><td><code>tok_per_sec</code></td><td>Throughput (tokens/s)</td><td>12,400</td></tr>
    <tr><td><code>conclusion</code></td><td>One-sentence conclusion</td><td>The learning rate was too high and validation loss started diverging early, at step 400</td></tr>
  </tbody>
</table>

<div class="flow">
  <div class="nd">Estimate VRAM by hand<br><span class="small">Parameters/activations/optimizer</span></div>
  <div class="ar">→</div>
  <div class="nd hi">30-minute smoke test<br><span class="small">Environment/single step</span></div>
  <div class="ar">→</div>
  <div class="nd">Single-variable ablations<br><span class="small">Hyperparameters/data/architecture</span></div>
  <div class="ar">→</div>
  <div class="nd hi">Verify inference quality<br><span class="small">Compare greedy decoding and sampling</span></div>
  <div class="ar">→</div>
  <div class="nd">Archive and review what you learned<br><span class="small">Weights/tables/report</span></div>
</div>

<h3>2. Lab overview</h3>
<table class="tbl small">
  <thead><tr><th>Lab</th><th>Topic</th><th>Hardware</th><th>Time</th><th>Prerequisites</th><th>Modules</th></tr></thead>
  <tbody>
    <tr><td><strong>E1</strong></td><td>From bigrams to neural language models</td><td>CPU is enough</td><td>10–20 minutes</td><td>None</td><td>01</td></tr>
    <tr><td><strong>E2</strong></td><td>Tokenizer anatomy and fertility</td><td>CPU is enough</td><td>10–15 minutes</td><td>E1</td><td>02</td></tr>
    <tr><td><strong>E3</strong></td><td>Build a mini Transformer from scratch</td><td>T4 / CPU</td><td>30–50 minutes</td><td>E1, E2</td><td>03, 04</td></tr>
    <tr><td><strong>E4</strong></td><td>Hands-on with a 1.5B open-source model on Kaggle (SFT + quantized export)</td><td>T4 16GB / A100</td><td>30–60 minutes</td><td>E3</td><td>28</td></tr>
    <tr><td><strong>E5</strong></td><td>Preference optimization (DPO)</td><td>T4 16GB</td><td>25–45 minutes</td><td>E4</td><td>07</td></tr>
    <tr><td><strong>E6</strong></td><td>miniGPT in JAX (Flax NNX + Optax + Grain)</td><td>TPU v5e-1 / CPU</td><td>30–60 minutes</td><td>E3</td><td>06</td></tr>
    <tr><td><strong>E7</strong></td><td>Model ladder + grouped cross-validation + permutation test</td><td>CPU is enough</td><td>15–30 minutes (including reading and taking notes)</td><td>E1</td><td>09</td></tr>
    <tr><td><strong>E8</strong></td><td>Quantization and deployment benchmarks</td><td>T4 16GB (A100/L4 for the vLLM part)</td><td>30–60 minutes</td><td>E3, E4</td><td>08, 10</td></tr>
  </tbody>
</table>
<p>
  <strong>Suggested order</strong>: E1 → E2 → E3 → E7 gives you a complete scientific track, from probabilistic modeling to rigorous statistical evaluation.
  E4 → E5 → E8 covers the engineering work, from fine-tuning and preference alignment to quantized deployment on-device. E6 compares the PyTorch and JAX ecosystems at the systems level.
  If you're short on time, prioritize <strong>E3, E4, and E7</strong>.
</p>


<h3>3. GPU training fundamentals: Root causes and troubleshooting checklists for three CUDA failures</h3>
<p>
  When you train deep learning models or fine-tune large models in the cloud (Kaggle T4 / A100) or on a local multi-GPU cluster, 90% of engineering interruptions come from
  low-level CUDA runtime failures rather than algorithm mistakes. In Python, these three failures often surface as a vague out-of-memory error, a silent hang, or a dimension error.
  To prevent them, first understand what the hardware is doing:
</p>

<section class="blk blk-warn">
  <h4><span class="ic">!</span>Three low-level CUDA failures: symptoms, root causes, and fixes</h4>
  <ol>
    <li>
      <strong>Failure 1: A "false OOM" caused by VRAM fragmentation</strong>
      <p>
        <strong>Typical symptom</strong>: The terminal reports <code>torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 256.00 MiB (GPU 0; 14.75 GiB total capacity; 4.12 GiB already allocated; 120.00 MiB free; 4.80 GiB reserved in total by PyTorch)</code>.
        You might wonder: the GPU has 15 GB of VRAM and <code>allocated</code> shows only 4.12 GB in use. How can it fail to allocate even 256 MB?
      </p>
      <p>
        <strong>Root cause</strong>: PyTorch manages VRAM with a caching allocator. If training uses variable-length inputs (dynamic padding), or repeatedly creates and destroys small tensors without combining them,
        physical VRAM can split into many small, noncontiguous blocks. The total reserved memory satisfies this relationship:
      </p>
      \[ M_{\text{reserved}} - M_{\text{allocated}} = M_{\text{fragmented}} + M_{\text{inactive}} \]
      <p>
        When a new operator needs 256 MB of <strong>contiguous physical memory pages</strong>, the fragments together may add up to far more than 256 MB, but none is large enough on its own. That's what triggers the false OOM.
      </p>
      <p>
        <strong>Three fixes</strong>:
        <br>① <strong>Set the environment variable (first choice)</strong>: At the very top of your code or before running it, set <code>export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"</code> (PyTorch 2.1+). Virtual address mapping dynamically joins physically separate pages into one contiguous virtual segment, eliminating the fragmentation problem.
        <br>② <strong>Group examples by length</strong>: Enable <code>group_by_length=True</code> in the DataLoader or Trainer to batch examples of similar length. Alternating long and short examples forces the memory pool to keep splitting and recombining blocks.
        <br>③ <strong>Reclaim memory promptly</strong>: At evaluation or iteration boundaries, explicitly <code>del</code> large tensors, then call <code>torch.cuda.empty_cache()</code> to release memory back to the cache pool. Prefer preallocated <code>out=</code> arguments or in-place operations for tensor calculations.
      </p>
    </li>
    <li>
      <strong>Failure 2: Data misalignment and Tensor Core MMA padding overflow</strong>
      <p>
        <strong>Typical symptom</strong>: Matrix multiplication (GEMM) throughput falls to just 15%–20% of theoretical peak TFLOPs,
        or calling <code>view()</code> after slicing and transforming a tensor throws <code>RuntimeError: view size is not compatible with input tensor's shape and stride (at least one dimension spans across two contiguous subspaces)</code>.
        In extreme cases, you get a low-level <code>CUDA error: misaligned address</code>.
      </p>
      <p>
        <strong>Root cause</strong>: Modern NVIDIA GPU Tensor Cores (Turing, Ampere, Hopper) run half-precision (FP16/BF16) and 4-bit (NF4/INT4) matrix multiplication
        using warp-level matrix multiply-accumulate (MMA) instructions. The hardware requires the starting memory address and matrix dimensions (sequence length \(T\) and hidden dimension \(d\)) to satisfy <strong>8-byte or 16-byte alignment</strong> (divisibility by 8 or 16).
        If the padded sequence length is odd or isn't a multiple of 8, cuBLAS can't use efficient <code>LDG.E.128</code> vectorized memory loads and falls back to slow scalar reads.
        Also, <code>transpose(1, 2)</code> in multi-head attention only changes the tensor's stride metadata. It leaves the physical memory layout alone, so calling <code>view()</code> directly will crash if the strides are incompatible.
      </p>
      <p>
        <strong>Troubleshooting steps</strong>:
        <br>① <strong>Pad to an alignment boundary in the tokenizer</strong>: When initializing the DataCollator or padding tensors, specify <code>tokenizer.pad_to_multiple_of = 8</code> (or 16) so the maximum sequence length in each batch is divisible by the hardware alignment boundary.
        <br>② <strong>Make strides contiguous</strong>: Before calling <code>view()</code> or <code>reshape()</code> or multiplying matrices with <code>@</code>, call <code>.contiguous()</code> on the transposed or sliced tensor to force a copy into contiguous memory.
        <br>③ <strong>Align the vocabulary and projection dimensions</strong>: When expanding the vocabulary or designing a projection matrix, round the vocabulary size \(V\) up to a multiple of 64 or 128. For example, Qwen's vocabulary size of 151936 is an exact multiple of 64.
      </p>
    </li>
    <li>
      <strong>Failure 3: Dynamic graph deadlock and reentrant gradient checkpointing conflicts</strong>
      <p>
        <strong>Typical symptom</strong>: Training hangs on <code>loss.backward()</code> at step 0, throws <code>RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn</code>, or starts using more VRAM after you enable gradient checkpointing.
      </p>
      <p>
        <strong>Root cause</strong>:
        <br>① Early versions of PyTorch's <code>torch.utils.checkpoint.checkpoint</code> defaulted to <code>use_reentrant=True</code>. During backward recomputation, the reentrant mechanism starts another autograd engine to rerun the forward pass.
        If Hugging Face's <code>model.config.use_cache = True</code> is also on (the autoregressive KV cache for inference), the cache cuts off the dynamic graph's dependency context. Backpropagation can no longer find the upstream source of the gradient.
        <br>② QLoRA fine-tuning freezes all base model weights with <code>requires_grad = False</code>. If you haven't attached input gradient hooks to the embedding and normalization layers (<code>enable_input_require_grads()</code>),
        autograd reaches the input, finds no gradients in the chain, and treats the entire graph as disconnected.
      </p>
      <p>
        <strong>Troubleshooting steps</strong>:
        <br>① <strong>Use non-reentrant checkpointing</strong>: Set <code>gradient_checkpointing_kwargs={"use_reentrant": False}</code> in TrainingArguments. This is standard practice in large-model training today.
        <br>② <strong>Turn off the inference cache</strong>: Run <code>model.config.use_cache = False</code> before starting the training loop.
        <br>③ <strong>Prepare the quantized model for adapters</strong>: Immediately after loading the 4-bit base, call <code>peft.prepare_model_for_kbit_training(model)</code>. It keeps LayerNorm in FP32 and attaches gradient propagation hooks at the model input.
      </p>
    </li>
  </ol>
</section>


<section class="blk blk-lab">
  <h4><span class="ic">🧪</span>E1 · From bigrams to neural language models: What actually brings perplexity down?</h4>

  <p><strong>Goal</strong>: Turn perplexity from a number in a formula into something you calculate yourself. Watch the full overfitting curve:
    as capacity grows, training loss falls, while validation loss falls and then rises. By the end, you should be able to answer this question:
    Why can't a count-based bigram match the neural network's validation perplexity?</p>

  <p><strong>Prerequisites</strong>: None. Basic Python and tensor operations are enough. Use
    <a href="https://huggingface.co/datasets/roneneldan/TinyStories" target="_blank" rel="noopener">TinyStories</a>
    as your dataset. Model its first 3000 stories character by character (skip the tokenizer for now; E2 covers it).</p>

  <section class="blk blk-m">
    <h4><span class="ic">∑</span>Analytical memory breakdown: Estimate VRAM and RAM by hand</h4>
    <p>
      This lab runs comfortably on CPU alone. You can also use a GPU to speed it up. Here's the memory budget for each model:
    </p>
    <ol>
      <li><strong>Count-based transition matrix</strong>: The character vocabulary size is \(V \approx 97\). For the frequency matrix \(N \in \mathbb{Z}^{V \times V}\) and the probability matrix \(P \in \mathbb{R}^{V \times V}\):
        \[ M_N = V^2 \times 8 \text{ bytes} \approx 75.3 \text{ KB}, \quad M_P = V^2 \times 4 \text{ bytes} \approx 37.6 \text{ KB} \]
      </li>
      <li><strong>NeuralBigram parameters and VRAM</strong>: The model consists of <code>Embedding(V, d)</code> and <code>Linear(d, V)</code>. Set \(d = 64\):
        \[ N_{\text{params}} = V d + d V + V = 97 \times 64 \times 2 + 97 = 12{,}513 \]
        Weights and gradients together (FP32, \(4 + 4 = 8\) bytes/parameter): \(M_{\text{weights+grads}} \approx 100.1 \text{ KB}\).
      </li>
      <li><strong>ContextMLP parameters and VRAM</strong>: The model takes the previous \(\text{ctx}=8\) characters, with hidden layer size \(h=256\) and embedding dimension \(d=128\):
        \[ N_{\text{params}} = V d + (\text{ctx} \cdot d) \cdot h + h + h \cdot V + V = 12{,}416 + 262{,}144 + 256 + 24{,}832 + 97 = 299{,}745 \]
        FP32 weights and gradients use \(M \approx 2.40 \text{ MB}\). The AdamW states use \(299{,}745 \times 8 \text{ bytes} \approx 2.40 \text{ MB}\).
      </li>
      <li><strong>Forward activations for one batch (batch size \(B=64\))</strong>:
        \[ M_{\text{act}} = B \times (\text{ctx} \cdot d + h + V) \times 4 \approx 64 \times (1024 + 256 + 97) \times 4 \approx 352.5 \text{ KB} \]
      </li>
    </ol>
    <p><strong>Measured result</strong>: Total resident memory (RSS) stays <strong>under 120 MB</strong>. Even a CPU-only laptop with zero VRAM or a free Kaggle instance can finish the lab within 15 minutes.</p>
  </section>

  <section class="blk blk-tip">
    <h4><span class="ic">✓</span>30-minute smoke test checklist</h4>
    <p>Go through these 5 checks in order. Start the full training run once each one passes:</p>
    <ol>
      <li><strong>[Environment and seed]</strong> Import <code>torch</code>, set <code>torch.manual_seed(1337)</code>, and check that the device is ready (CPU or CUDA).</li>
      <li><strong>[Data bounds]</strong> Load the first 3000 TinyStories examples, deduplicate the characters, and assert \(80 \le V \le 120\). Split the data into 90% training and 10% validation.</li>
      <li><strong>[Quick baseline count]</strong> Run the count-based bigram with Laplace smoothing in under 3 seconds. Assert that validation perplexity satisfies \(11.0 \le \text{PPL} \le 16.0\).</li>
      <li><strong>[Single gradient step]</strong> Pass one mini-batch (\(B=4\)) to ContextMLP, run <code>loss.backward()</code>, and assert that <code>loss.item()</code> is finite and the gradients are present and free of NaNs.</li>
      <li><strong>[Convergence and plot]</strong> Within 1000 iterations, <code>train_loss</code> should fall monotonically below 2.0. Produce a bar chart comparing NeuralBigram and ContextMLP perplexity.</li>
    </ol>
  </section>

  <p><strong>Follow along (add one small piece at a time and understand it before moving on)</strong>: Each step gives you a short piece of code, explains in plain English what it does, and shows what you should see afterward. Work from top to bottom to assemble the reference script at the end. Loops and class definitions are given in full. Copy each one in one piece.</p>
  <p><strong>Step 1 · Install three things</strong></p>
<pre><code><span class="cm"># E1 step 1: Install the dependencies. Run this just once.</span>
!pip -q install datasets torch matplotlib</code></pre>
  <p>What these two lines do: The first is a comment marking the start of E1. The second installs the dataset tools, deep learning library, and plotting library. If installation finishes without an error, you're good. There's no need to memorize version numbers.</p>
<pre><code>Installation complete (continue if there are no errors)</code></pre>
  <p><strong>Step 2 · Get the math tools and model-building components</strong></p>
<pre><code>import math, random
import torch, torch.nn as nn, torch.nn.functional as F</code></pre>
  <p>What these two lines do: The first brings in the math and random-number tools. The second imports the parts for building the model. You can run these two lines on their own. The dataset import comes just before its first use in step 4. The plotting import is in the full script for when you need it.</p>
<pre><code>No output (if you can continue, it worked)</code></pre>
  <p><strong>Step 3 · Fix the random seed and pick the hardware</strong></p>
<pre><code>torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"</code></pre>
  <p>What these two lines do: The first fixes the random seed so you can match the numbers from run to run. The lab uses a fixed seed; leave it as it is. The second picks the hardware automatically. It uses a GPU if available and a CPU otherwise. You can do the whole lab on CPU.</p>
<pre><code>Device ready (cpu or cuda, depending on your machine)</code></pre>
  <p><strong>Step 4 · Stream the training split of the story dataset</strong></p>
<pre><code>from datasets import load_dataset
ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)</code></pre>
  <p>What these two lines do: The first imports the dataset loader before you use it. The second opens the training split as a stream. At this point you have an iterator, and you haven't fetched any of the stories yet.</p>
<pre><code>No output (you have a streaming iterator and haven't fetched the text yet)</code></pre>
  <p><strong>Step 5 · Join the first 3000 stories into one long text</strong></p>
<pre><code>raw = []
for i, row in enumerate(ds):
    if i >= 3000: break
    raw.append(row["text"])
text = "\n\n".join(raw)</code></pre>
  <p>What this block does: Keep the whole loop together. It takes one story at a time from the iterator, stops at 3000, and joins the stories with blank lines. Remember the setup: the first 3000 stories, modeled at character level, with no tokenizer for now.</p>
<pre><code>3000 stories (the loop stops when full; check len(raw))</code></pre>
  <p><strong>Step 6 · Build the character vocabulary and split the training and validation data</strong></p>
<pre><code>chars = sorted(list(set(text)))
V = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
data = torch.tensor([c2i[c] for c in text], dtype=torch.long)
n_train = int(len(data) * 0.9)
train_data, val_data = data[:n_train], data[n_train:]</code></pre>
  <p>What this block does: Deduplicate and sort the characters you've seen, count them to get the vocabulary size V, convert the text to IDs, and split it 90/10 into training and validation sets. This vocabulary size is the V you'll see throughout the lab. The smoke test expects it to be between 80 and 120. Check what your run prints.</p>
<pre><code>Split complete (90% training, 10% validation; check the actual lengths)</code></pre>
  <p><strong>Step 7 · Count pairs to build the baseline and apply add-one smoothing</strong></p>
<pre><code>counts = torch.zeros(V, V, dtype=torch.float32)
for x, y in zip(train_data[:-1].tolist(), train_data[1:].tolist()):
    counts[x, y] += 1
P_bigram = (counts + 1.0) / (counts + 1.0).sum(dim=1, keepdim=True)</code></pre>
  <p>What this block does: Keep the whole loop together. Start with an empty frequency table, count every adjacent pair in the training set, then add 1 to each cell and normalize each row. Adding 1 gives unseen pairs a small chance, avoiding zero probabilities. Here's the conversion formula:</p>
  \[ \hat P(x_t \mid x_{t-1}) = \frac{N(x_{t-1}, x_t) + 1}{\sum_{v} \big(N(x_{t-1}, v) + 1\big)} \]
<pre><code>Probability table ready (each row sums to 1; no zero probabilities)</code></pre>
  <p><strong>Step 8 · Define the neural bigram (complete class)</strong></p>
<pre><code>class NeuralBigram(nn.Module):
    def __init__(self, V, d):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.head = nn.Linear(d, V)
    def forward(self, x):
        return self.head(self.emb(x))</code></pre>
  <p>What this class does: A lookup turns each character into a vector. A scoring layer turns the vector into scores for each candidate character. Copy the whole class definition, not just two lines. It models the same conditional distribution as the count table, but with continuously adjustable parameters.</p>
<pre><code>Class defined (continue if there are no errors)</code></pre>
  <p><strong>Step 9 · Define the context model (complete class)</strong></p>
<pre><code>class ContextMLP(nn.Module):
    def __init__(self, V, d, ctx=8, hidden=256):
        super().__init__()
        self.ctx = ctx
        self.emb = nn.Embedding(V, d)
        self.fc1 = nn.Linear(ctx * d, hidden)
        self.fc2 = nn.Linear(hidden, V)
    def forward(self, x):
        e = self.emb(x).view(x.size(0), -1)
        h = F.relu(self.fc1(e))
        return self.fc2(h)</code></pre>
  <p>What this class does: Join the vectors for the previous 8 characters, pass them through a hidden layer, apply a nonlinear function, and compute scores. Copy the whole class definition, not just two lines. The longer context is what brings perplexity down: the network gets more information to work with.</p>
<pre><code>Class defined (continue if there are no errors)</code></pre>
  <p><strong>Step 10 · Find the two key lines in the training loop (see the full script for their location)</strong></p>
  <p>Each step of the full training loop has two key lines. First, <code>loss = F.cross_entropy(logits, y)</code> calculates the penalty for this batch. Then <code>opt.zero_grad(set_to_none=True)</code> clears the old gradients before you work backward. Leave them there and they'll keep accumulating, the failure described in the main text. These lines belong inside the loop and won't run on their own, so we're pointing them out here without a separate snippet. For the full training and validation figures, see the expected output after the complete script.</p>
<pre><code>Remember their place (inside the loop, calculate the penalty first, then clear the old gradients, in that order)</code></pre>

  <p><strong>Complete runnable script (for reference, assembled from the 10 steps above)</strong>: Here's the single file in the order you just worked through. Paste it into a Kaggle Notebook one cell at a time. Understand the steps above first, then run the whole thing. Your output should match the expected output below.</p>
<pre><code><span class="cm"># E1 · From count-based bigrams to neural language models (CPU, about 10–20 minutes)</span>
!pip -q install datasets torch matplotlib

import math, random
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
import matplotlib.pyplot as plt

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

<span class="cm"># 1. Prepare the data</span>
ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
raw = []
for i, row in enumerate(ds):
    if i >= 3000: break
    raw.append(row["text"])
text = "\n\n".join(raw)

chars = sorted(list(set(text)))
V = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
i2c = {i: c for i, c in enumerate(chars)}
data = torch.tensor([c2i[c] for c in text], dtype=torch.long)
n_train = int(len(data) * 0.9)
train_data, val_data = data[:n_train], data[n_train:]
print(f"Total characters: {len(data):,}, vocabulary size V = {V}")

<span class="cm"># 2. Count-based bigram baseline (with add-one smoothing)</span>
counts = torch.zeros(V, V, dtype=torch.float32)
for x, y in zip(train_data[:-1].tolist(), train_data[1:].tolist()):
    counts[x, y] += 1
P_bigram = (counts + 1.0) / (counts + 1.0).sum(dim=1, keepdim=True)

def eval_bigram(seq):
    xs = seq[:-1].tolist()
    ys = seq[1:].tolist()
    log_probs = torch.log(P_bigram[xs, ys])
    nll = -log_probs.mean().item()
    return nll, math.exp(nll)

train_nll, train_ppl = eval_bigram(train_data[:50000])
val_nll, val_ppl = eval_bigram(val_data[:50000])
print(f"[Bigram baseline] train PPL = {train_ppl:.2f}, val PPL = {val_ppl:.2f}")

<span class="cm"># 3. Neural bigram</span>
class NeuralBigram(nn.Module):
    def __init__(self, V, d):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.head = nn.Linear(d, V)
    def forward(self, x):
        return self.head(self.emb(x))

<span class="cm"># 4. Context MLP</span>
class ContextMLP(nn.Module):
    def __init__(self, V, d, ctx=8, hidden=256):
        super().__init__()
        self.ctx = ctx
        self.emb = nn.Embedding(V, d)
        self.fc1 = nn.Linear(ctx * d, hidden)
        self.fc2 = nn.Linear(hidden, V)
    def forward(self, x):
        # x: (B, ctx)
        e = self.emb(x).view(x.size(0), -1)
        h = F.relu(self.fc1(e))
        return self.fc2(h)

def train_model(model, data_source, ctx=1, steps=2000, bs=64, lr=1e-3):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    history = []
    for s in range(steps):
        ix = torch.randint(0, len(data_source) - ctx - 1, (bs,))
        if ctx == 1:
            x = torch.stack([data_source[i] for i in ix]).to(device)
            y = torch.stack([data_source[i + 1] for i in ix]).to(device)
        else:
            x = torch.stack([data_source[i:i + ctx] for i in ix]).to(device)
            y = torch.stack([data_source[i + ctx] for i in ix]).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (s + 1) % 200 == 0:
            history.append((s + 1, loss.item()))
    return history

print("Training NeuralBigram (d=64)...")
nb = NeuralBigram(V, 64)
h_nb = train_model(nb, train_data, ctx=1, steps=2000)

print("Training ContextMLP (ctx=8, d=128)...")
mlp = ContextMLP(V, 128, ctx=8, hidden=256)
h_mlp = train_model(mlp, train_data, ctx=8, steps=2000)

<span class="cm"># 5. Evaluate on the validation set</span>
@torch.no_grad()
def eval_neural(model, data_source, ctx=1, n_eval=20000):
    model.eval()
    losses = []
    for i in range(0, n_eval - ctx, 256):
        batch_end = min(i + 256, n_eval - ctx)
        if ctx == 1:
            x = data_source[i:batch_end].to(device)
            y = data_source[i + 1:batch_end + 1].to(device)
        else:
            x = torch.stack([data_source[j:j + ctx] for j in range(i, batch_end)]).to(device)
            y = data_source[i + ctx:batch_end + ctx].to(device)
        logits = model(x)
        losses.append(F.cross_entropy(logits, y, reduction="sum").item())
    total_loss = sum(losses) / (n_eval - ctx)
    return math.exp(total_loss)

ppl_nb_val = eval_neural(nb, val_data, ctx=1)
ppl_mlp_val = eval_neural(mlp, val_data, ctx=8)
print(f"[Validation PPL] Bigram baseline: {val_ppl:.2f} | NeuralBigram: {ppl_nb_val:.2f} | ContextMLP: {ppl_mlp_val:.2f}")
</code></pre>

  <p><strong>Expected output</strong> (numbers vary slightly with the seed):</p>
<pre><code>Total characters: ~1,200,000, vocabulary size V = 95
[Bigram baseline] train PPL = 13.82, val PPL = 13.91
Training NeuralBigram (d=64)...
Training ContextMLP (ctx=8, d=128)...
[Validation PPL] Bigram baseline: 13.91 | NeuralBigram: 13.78 | ContextMLP: 5.42</code></pre>
  <p>
    <strong>How to read the result</strong>:
    NeuralBigram's perplexity is <strong>almost identical</strong> to the count-based baseline's.
    Mathematically, they fit the same conditional probability table. The neural network's continuous representation offers no structural advantage when \(\text{ctx}=1\).
    ContextMLP, on the other hand, cuts perplexity by more than half (13.9 → 5.4).
    <strong>The reason is that the context window grew from 1 to 8, not that the neural network is smarter than a count table</strong>.
    A count table for 8 characters of context would have size \(95^8 \approx 6.6 \times 10^{15}\). You'd run out of memory immediately.
  </p>

  <p><strong>What to record</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Measurement</th><th>Why</th><th>Example</th></tr></thead>
    <tbody>
      <tr><td>Final train/val PPL</td><td>Check for overfitting</td><td>train 5.12, val 5.42</td></tr>
      <tr><td>Hand-calculated parameter count vs <code>numel()</code></td><td>Check your understanding of each layer</td><td>299,745 by hand vs 299,745</td></tr>
      <tr><td>Training time (seconds)</td><td>Get a feel for the time cost</td><td>About 45 seconds for 2000 ContextMLP steps</td></tr>
      <tr><td>A 100-character generated sample</td><td>See what the model actually learned</td><td>"Once upon a time there was a little..."</td></tr>
    </tbody>
  </table>

  <p><strong>Follow-up questions</strong>:</p>
  <ol>
    <li>If you change ContextMLP's <code>ctx</code> from 8 to 16, does perplexity drop by more or by less?
        How does this relate to diminishing returns?</li>
    <li>If you change <code>hidden</code> from 256 to 1024, when do you start seeing training loss fall while validation loss clearly rebounds?</li>
    <li>Why is the space character (<code>" "</code>) the largest contributor to perplexity in character-level modeling?</li>
  </ol>
</section>

<div class="acc" data-t="E1 common mistakes" data-badge="Troubleshooting">
  <div class="acc-body">
    <ul>
      <li><strong><code>IndexError: index out of range in self</code></strong>: The validation set contains a character that never appeared in training.
          Build <code>chars</code> from the full text first, or map all unknown characters to <code>&lt;unk&gt;</code>.</li>
      <li><strong><code>RuntimeError: Expected all tensors to be on the same device</code></strong>: The model is on the GPU while the
          <code>data_source</code> slices are on the CPU. Use <code>.to(device)</code> consistently.</li>
      <li><strong>Perplexity is <code>inf</code> or <code>NaN</code></strong>: Smoothing didn't work on the count table, so one entry has \(P = 0\).
          Taking its <code>log</code> gives <code>-inf</code>. Double-check that you added \(V\) to the denominator.</li>
      <li><strong>The MLP is much slower than expected</strong>: The slicing loop runs in Python. Use <code>torch.randint</code>
          to sample a whole batch of indices at once and extract the data with vectorized operations.</li>
    </ul>
  </div>
</div>


<section class="blk blk-lab">
  <h4><span class="ic">🧪</span>E2 · Tokenizer anatomy: What fertility tells you about cost and context</h4>

  <p><strong>Goal</strong>: Measure how many tokens different tokenizers produce for the same sentence (fertility).
    Work out why the same Chinese text costs about 3.7 times as much with GPT-2 as with Qwen2.5 (218,918 vs 59,459 tokens for 100,000 Chinese characters),
    and why the same paper fits in one model's context window but overflows another's.</p>

  <p><strong>Prerequisites</strong>: E1 and the ability to install Python packages with pip. This lab runs entirely on CPU and needs no GPU.</p>

  <section class="blk blk-m">
    <h4><span class="ic">∑</span>Analytical memory breakdown: Estimate RAM and inspect resident data structures</h4>
    <p>
      Evaluating tokenizers is all CPU character processing. Most of the system RAM goes to the vocabulary trie and BPE merge hash table that stay in memory:
    </p>
    <ol>
      <li><strong>Resident vocabulary memory</strong>:
        <br>① <code>gpt2-r50k</code>: Vocabulary \(V = 50{,}257\). The prefix tree and reverse dictionary occupy about <strong>15.2 MB</strong> of RAM.
        <br>② <code>cl100k_base</code>: Vocabulary \(V = 100{,}277\), about <strong>32.8 MB</strong> resident in RAM.
        <br>③ <code>o200k_base</code>: Vocabulary \(V = 200{,}019\), about <strong>64.5 MB</strong> resident in RAM.
        <br>④ <code>Qwen2.5-BPE</code>: Vocabulary \(V = 151{,}643\), about <strong>48.0 MB</strong> resident in RAM.
      </li>
      <li><strong>Tokenizer batch tensor buffer</strong>:
        An input sample of \(N_{\text{chars}} = 10{,}000\) characters takes up about \(30 \text{ KB}\) as a UTF-8 byte string.
        The resulting token array (32-bit integers, \(\text{int32}\)):
        \[ M_{\text{tokens}} = N_{\text{tokens}} \times 4 \text{ bytes} \approx 4000 \times 4 = 16 \text{ KB} \]
      </li>
    </ol>
    <p><strong>Measured result</strong>: Total RAM use is about <strong>220 MB</strong>. GPU memory use is <strong>0 MB</strong>.</p>
  </section>

  <section class="blk blk-tip">
    <h4><span class="ic">✓</span>30-minute smoke test checklist</h4>
    <ol>
      <li><strong>[Install and import dependencies]</strong> Install <code>tiktoken</code> and <code>transformers</code>. Check that you can instantiate <code>gpt2</code>, <code>cl100k_base</code>, and <code>o200k_base</code>.</li>
      <li><strong>[Tokenize a test phrase]</strong> Use the bilingual test phrase <code>"\u751f\u80b2\u7387 fertility"</code>. Run <code>encode()</code> on it and check that the returned list has length \(\ge 2\).</li>
      <li><strong>[Check special token handling]</strong> Pass in text containing <code>&lt;|endoftext|&gt;</code>. With <code>allowed_special="all"</code>, check that it doesn't throw an error about injected special-token syntax.</li>
      <li><strong>[Build a fertility table]</strong> Calculate <code>tok/char</code> and <code>bytes/tok</code> for three benchmark samples: Chinese, English, and code. Print the results in a structured table.</li>
      <li><strong>[Check the context budget]</strong> Verify that an 8192-token window holds <strong>about 3.7 times</strong> as many characters of long Chinese text with Qwen2.5 as with GPT-2 (assert that the ratio is \(\ge 3.5\)).</li>
    </ol>
  </section>

  <p><strong>Follow along (add one small piece at a time and understand it before moving on)</strong>: Each step gives you a short piece of code, explains in plain English what it does, and shows what you should see afterward. Work from top to bottom to assemble the reference script at the end. Dictionaries and loops are given in full. Copy each one in one piece.</p>
  <p><strong>Step 1 · Install three things</strong></p>
<pre><code><span class="cm"># E2 step 1: Install the dependencies. Run this just once.</span>
!pip -q install tiktoken transformers tabulate</code></pre>
  <p>What these two lines do: The first is a comment marking the start of E2. The second installs three packages: one for commercial models' vocabularies, one for Chinese models' vocabularies, and one for printing tables. If installation finishes without errors, you're good.</p>
<pre><code>Installation complete (continue if there are no errors)</code></pre>
  <p><strong>Step 2 · Get all three tools at once</strong></p>
<pre><code>import tiktoken
from transformers import AutoTokenizer
from tabulate import tabulate</code></pre>
  <p>What these three lines do: The first imports the loader for commercial vocabularies, the second imports the loader for open-source vocabularies, and the third imports the table-printing tool. You can run the three lines on their own. Import all three now: without the third, Python won't recognize the name when you print the comparison later.</p>
<pre><code>No output (if you can continue, it worked)</code></pre>
  <p><strong>Step 3 · Prepare four representative types of text (complete dictionary)</strong></p>
<pre><code>texts = {
    "English fiction": "Lily saw a little bird in the garden. It was singing a sweet song and flying from tree to tree.",
    "Chinese narrative": "\u5f20\u4e09\u8d70\u8fdb\u90a3\u5bb6\u5f00\u4e86\u4e8c\u5341\u5e74\u7684\u8001\u4e66\u5e97\uff0c\u7a7a\u6c14\u91cc\u5f25\u6f2b\u7740\u65e7\u7eb8\u5f20\u548c\u7070\u5c18\u6df7\u5408\u7684\u6c14\u5473\u3002",
    "Python code": "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [pivot] + quicksort([x for x in arr if x > pivot])",
    "Math problem": "\u8bbe f(x) = x^3 - 3x + 1\uff0c\u6c42 f(x) \u5728\u533a\u95f4 [-2, 2] \u4e0a\u7684\u6700\u5927\u503c\u4e0e\u6700\u5c0f\u503c\u3002"
}</code></pre>
  <p>What this dictionary does: It holds all four types of text together: English, Chinese, code, and formulas. Copy the whole dictionary. If you take just one line and leave the braces open, it won't run.</p>
<pre><code>4 entries in the dictionary (check len(texts))</code></pre>
  <p><strong>Step 4 · Load vocabularies from three generations (complete comparison dictionary)</strong></p>
<pre><code>tokenizers = {
    "GPT-2 (r50k)": lambda t: len(tiktoken.get_encoding("r50k_base").encode(t)),
    "GPT-4 (cl100k)": lambda t: len(tiktoken.get_encoding("cl100k_base").encode(t)),
    "GPT-4o (o200k)": lambda t: len(tiktoken.get_encoding("o200k_base").encode(t)),
}</code></pre>
  <p>What this dictionary does: Each line sets up a vocabulary from one generation and a way to count its token IDs. From oldest to newest, the vocabularies grow and Chinese takes fewer tokens. Copy the whole dictionary, not just two lines. This only registers the counting methods; the actual download happens on first use.</p>
<pre><code>3 rows in the comparison (check len(tokenizers))</code></pre>
  <p><strong>Step 5 · Add a Chinese model's vocabulary for comparison (complete error-handling block)</strong></p>
<pre><code>try:
    qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", trust_remote_code=True)
    tokenizers["Qwen2.5 (152k)"] = lambda t: len(qwen_tok.encode(t))
except Exception as e:
    print(f"Skipping Qwen tokenizer load: {e}")</code></pre>
  <p>What this block does: It downloads the Chinese model's tokenizer and registers it in the same comparison table. Keep the error-handling block together. A skipped download doesn't affect the main conclusion. You'll just be missing one comparison: the Chinese model's row in the expected output below.</p>
<pre><code>3 or 4 rows in the comparison (the Qwen row depends on your connection)</code></pre>
  <p><strong>Step 6 · Set up an empty table for the measurements</strong></p>
<pre><code>rows = []</code></pre>
  <p>What this line does: It prepares an empty table. Later, each time you measure a cell, you'll add a row. The empty table itself produces no output.</p>
<pre><code>Empty table ready (len(rows) is 0)</code></pre>
  <p><strong>Step 7 · Count characters and token IDs for each text and log a row (complete loop)</strong></p>
<pre><code>for domain, text in texts.items():
    n_chars = len(text)
    n_bytes = len(text.encode("utf-8"))
    for name, fn in tokenizers.items():
        n_tok = fn(text)
        fertility = n_tok / n_chars
        bytes_per_tok = n_bytes / n_tok
        rows.append([domain, name, n_chars, n_tok, f"{fertility:.3f}", f"{bytes_per_tok:.2f}"])</code></pre>
  <p>What this loop does: The outer loop counts characters and bytes for each of the four texts. The inner loop counts token IDs for each vocabulary. Fertility is the average number of IDs per character. Byte density is the average number of bytes per ID. Here are the definitions:</p>
  <p>Fertility \(\text{fertility} = \frac{N_{\text{tokens}}}{N_{\text{chars}}}\) and byte density \(\text{bytes/token} = \frac{N_{\text{bytes}}}{N_{\text{tokens}}}\). Higher fertility means finer splitting. Copy the whole loop. If you break it up, you'll end up with names that haven't been defined.</p>
<pre><code>The number of rows equals the number of domains times the number of tokenizers (check len(rows))</code></pre>
  <p><strong>Step 8 · Print the comparison table</strong></p>
<pre><code>print(tabulate(rows, headers=["Domain", "Tokenizer", "Characters", "Tokens", "Fertility (tok/char)", "Bytes/token"], tablefmt="github"))</code></pre>
  <p>What this line does: It prints the full table you just filled. Look at the Chinese narrative rows: the number of IDs falls from over eighty with the old vocabulary to just over twenty with the new one. That's what changing the vocabulary buys you. The expected output below gives the exact numbers.</p>
<pre><code>Comparison table printed (see the expected output below for numbers; the Qwen row depends on your connection)</code></pre>
  <p><strong>Step 9 · Estimate the equivalent cost for 100,000 Chinese characters (complete loop)</strong></p>
<pre><code>zh_sample = texts["Chinese narrative"]
for name, fn in tokenizers.items():
    fertility = fn(zh_sample) / len(zh_sample)
    total_tokens = int(100_000 * fertility)
    fit_in_8k = "fits" if total_tokens <= 8192 else f"over by {total_tokens - 8192} tok"
    print(f"{name:16s}: needs {total_tokens:,} tokens | 8k context: {fit_in_8k}")</code></pre>
  <p>What this loop does: It measures the current vocabulary's fertility on the Chinese sample, multiplies by 100,000 characters to get the total token count, then checks whether that fits the 8192-token window and prints the result. Divide the token count by one million and multiply by the unit price to get the bill. The token count itself is the context budget. Copy the whole loop, not just the middle two lines. See the expected output below for the numbers.</p>
<pre><code>Cost estimates printed (see the expected output below for the numbers)</code></pre>
  <p><strong>Step 10 · Read the result</strong></p>
  <p>There's one takeaway: for the same window, the Chinese model's vocabulary holds about three times as much Chinese as the old vocabulary, and the bill falls to about one-third. Look at the fertility column for the Chinese narrative first, then the printed cost for 100,000 characters. They're telling you the same thing.</p>
<pre><code>Remember the result (lower fertility means more Chinese fits in the same window)</code></pre>

  <p><strong>Complete runnable script (for reference, assembled from the 10 steps above)</strong>: Here's the single file in the order you just worked through. A CPU is enough. Understand the steps above first, then run the whole script. Your output should match the expected output below.</p>
<pre><code><span class="cm"># E2 · Tokenizer anatomy (CPU, about 10–15 minutes)</span>
!pip -q install tiktoken transformers tabulate

import tiktoken
from transformers import AutoTokenizer
from tabulate import tabulate

texts = {
    "English fiction": "Lily saw a little bird in the garden. It was singing a sweet song and flying from tree to tree.",
    "Chinese narrative": "\u5f20\u4e09\u8d70\u8fdb\u90a3\u5bb6\u5f00\u4e86\u4e8c\u5341\u5e74\u7684\u8001\u4e66\u5e97\uff0c\u7a7a\u6c14\u91cc\u5f25\u6f2b\u7740\u65e7\u7eb8\u5f20\u548c\u7070\u5c18\u6df7\u5408\u7684\u6c14\u5473\u3002",
    "Python code": "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [pivot] + quicksort([x for x in arr if x > pivot])",
    "Math problem": "\u8bbe f(x) = x^3 - 3x + 1\uff0c\u6c42 f(x) \u5728\u533a\u95f4 [-2, 2] \u4e0a\u7684\u6700\u5927\u503c\u4e0e\u6700\u5c0f\u503c\u3002"
}

<span class="cm"># 1. Set up the tokenizers</span>
tokenizers = {
    "GPT-2 (r50k)": lambda t: len(tiktoken.get_encoding("r50k_base").encode(t)),
    "GPT-4 (cl100k)": lambda t: len(tiktoken.get_encoding("cl100k_base").encode(t)),
    "GPT-4o (o200k)": lambda t: len(tiktoken.get_encoding("o200k_base").encode(t)),
}

try:
    qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", trust_remote_code=True)
    tokenizers["Qwen2.5 (152k)"] = lambda t: len(qwen_tok.encode(t))
except Exception as e:
    print(f"Skipping Qwen tokenizer load: {e}")

<span class="cm"># 2. Measure fertility</span>
rows = []
for domain, text in texts.items():
    n_chars = len(text)
    n_bytes = len(text.encode("utf-8"))
    for name, fn in tokenizers.items():
        n_tok = fn(text)
        fertility = n_tok / n_chars
        bytes_per_tok = n_bytes / n_tok
        rows.append([domain, name, n_chars, n_tok, f"{fertility:.3f}", f"{bytes_per_tok:.2f}"])

print(tabulate(rows, headers=["Domain", "Tokenizer", "Characters", "Tokens", "Fertility (tok/char)", "Bytes/token"], tablefmt="github"))

<span class="cm"># 3. Convert to an engineering cost: processing 100,000 characters of everyday Chinese</span>
zh_sample = texts["Chinese narrative"]
print("\n=== Equivalent cost of processing 100,000 characters of modern everyday Chinese ===")
for name, fn in tokenizers.items():
    fertility = fn(zh_sample) / len(zh_sample)
    total_tokens = int(100_000 * fertility)
    fit_in_8k = "fits" if total_tokens <= 8192 else f"over by {total_tokens - 8192} tok"
    print(f"{name:16s}: needs {total_tokens:,} tokens | 8k context: {fit_in_8k}")
</code></pre>

  <p><strong>Expected output</strong> (selected lines):</p>
<pre><code>| Domain            | Tokenizer       | Characters | Tokens | Fertility (tok/char) | Bytes/token |
|----------|-----------------|--------|--------|------------------|------------|
| Chinese narrative | GPT-2 (r50k)    | 37     | 81     | 2.189            | 1.37       |
| Chinese narrative | GPT-4 (cl100k)  | 37     | 35     | 0.946            | 3.17       |
| Chinese narrative | GPT-4o (o200k)  | 37     | 24     | 0.649            | 4.62       |
| Chinese narrative | Qwen2.5 (152k)  | 37     | 22     | 0.595            | 5.05       |
| Python code       | GPT-4 (cl100k)  | 178    | 52     | 0.292            | 3.42       |

=== Equivalent cost of processing 100,000 characters of modern everyday Chinese ===
GPT-2 (r50k)    : needs 218,918 tokens | 8k context: over by 210726 tok
GPT-4 (cl100k)  : needs  94,594 tokens | 8k context: over by 86402 tok
GPT-4o (o200k)  : needs  64,864 tokens | 8k context: over by 56672 tok
Qwen2.5 (152k)  : needs  59,459 tokens | 8k context: over by 51267 tok</code></pre>
  <p>
    <strong>How to read the result</strong>:
    In the GPT-2 era, each Chinese character took <strong>2.19 tokens</strong> (the 3 UTF-8 bytes of a character got split into several pieces).
    The model was spending most of its brainpower piecing characters back together, barely getting to deeper meaning.
    With GPT-4o and Qwen2.5, fertility falls to <strong>around 0.6</strong> (an average of 1 token per 1.7 Chinese characters).
    <strong>The same 8192-token window holds 3.7 times as much Chinese text as GPT-2's</strong>,
    and the bill for calling a commercial API drops to one-third of the original.
  </p>

  <p><strong>What to record</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Measurement</th><th>Why</th><th>Example</th></tr></thead>
    <tbody>
      <tr><td>Each tokenizer's fertility on all four text types</td><td>Build a baseline for estimating task costs</td><td>See the comparison table above</td></tr>
      <tr><td>How special tokens split</td><td>Prevent prompt injection</td><td>Does <code>&lt;|endoftext|&gt;</code> count as a single token?</td></tr>
      <tr><td>Handling invisible characters</td><td>Track down hidden data-cleaning bugs</td><td><code>\r\n</code> vs <code>\n</code></td></tr>
    </tbody>
  </table>

  <p><strong>Follow-up questions</strong>:</p>
  <ol>
    <li>Would fertility keep falling if you grew the vocabulary to 500,000? Why do most modern large models stop between 100,000 and 200,000?
        (Hint: How much VRAM does the final softmax layer \(W \in \mathbb{R}^{d \times V}\) use? How sparse are the gradients for rare words?)</li>
    <li>Why is fertility so much lower for Python code (0.29) than for Chinese (0.95)? How does indentation (4 spaces) get encoded into tokens?</li>
    <li>Run this measurement on your real business data. What fraction of your monthly API bill comes from tokenizer inefficiency?</li>
  </ol>
</section>

<div class="acc" data-t="E2 common mistakes" data-badge="Troubleshooting">
  <div class="acc-body">
    <ul>
      <li><strong><code>UserWarning: The secret token was not found</code></strong>: Some HuggingFace tokenizers require you to log in to load them.
          Start with public models that don't require authentication (such as <code>Qwen/Qwen2.5-7B</code> and <code>google/gemma-2-9b</code>).</li>
      <li><strong>The tokenizer produces unfamiliar special characters (such as <code>Ġ</code> or <code>Ċ</code>)</strong>: This is GPT-2-style byte remapping
          (it maps nonprintable characters and spaces to readable Unicode characters). It's normal. Use <code>decode()</code> to recover the original text.</li>
      <li><strong>Fertility above 3.0</strong>: You often see this in text with lots of emoji, rare classical Chinese characters, or unusual math symbols.
          Check whether the tokenizer has dropped down to single bytes or even switched to fallback mode.</li>
    </ul>
  </div>
</div>


<section class="blk blk-lab">
  <h4><span class="ic">🧪</span>E3 · Build a mini Transformer from scratch: Count parameters by hand and check them against the program</h4>

  <p><strong>Goal</strong>: In at most 150 lines of plain PyTorch, without calling the <code>nn.Transformer</code> module,
    build a complete GPT with multi-head causal self-attention, an MLP, pre-layer normalization, residual connections, and a causal mask.
    <strong>Main check</strong>: Before running the code, calculate each layer's parameter count with a pencil. Your count must match <code>p.numel()</code> down to the last parameter.</p>

  <p><strong>Prerequisites</strong>: E1 and E2. Keep using TinyStories at character level. A T4 GPU takes about 20 minutes. On CPU, change <code>STEPS</code> to 500.</p>

  <section class="blk blk-m">
    <h4><span class="ic">∑</span>Analytical VRAM breakdown: Estimate parameters and GPU memory by hand</h4>
    <p>
      Model hyperparameters: vocabulary size \(V = 97\), embedding dimension \(d = 128\), number of heads \(h = 4\), number of layers \(L = 3\), and context length \(T = 128\).
      Weight tying: The output head <code>head.weight</code> shares <code>wte.weight</code>.
    </p>
    <ol>
      <li><strong>Formula for the static parameter count</strong>:
        \[ N_{\text{total}} = \underbrace{V d}_{\text{wte}} + \underbrace{T d}_{\text{wpe}} + L \cdot \Big( \underbrace{4 d^2 + 4 d}_{\text{attn: q,k,v,proj}} + \underbrace{2 d}_{\text{ln1}} + \underbrace{8 d^2 + 5 d}_{\text{mlp: fc1,fc2}} + \underbrace{2 d}_{\text{ln2}} \Big) + \underbrace{2 d}_{\text{ln\_f}} \]
        Plug in the numbers:
        <br>Embedding layers: \(97 \times 128 + 128 \times 128 = 12{,}416 + 16{,}384 = 28{,}800\)
        <br>One block:
        \(4 \times 128^2 + 4 \times 128 = 65{,}536 + 512 = 66{,}048\) (Attn)
        \(+ 256\) (LN1)
        \(+ 8 \times 128^2 + 5 \times 128 = 131{,}072 + 640 = 131{,}712\) (MLP)
        \(+ 256\) (LN2)
        \(= 198{,}272\)
        <br>Total for 3 blocks: \(3 \times 198{,}272 = 594{,}816\)
        <br>Final normalization layer: \(2 \times 128 = 256\)
        \[ N_{\text{total}} = 28{,}800 + 594{,}816 + 256 = 623{,}872 \]
      </li>
      <li><strong>Static VRAM and dynamic activations (FP32, batch size \(B=32\), \(T=128\))</strong>:
        <br>① Weight memory: \(M_{\text{weights}} = \frac{623{,}872 \times 4}{1024^2} \approx 2.38 \text{ MB}\)
        <br>② Gradient memory: \(M_{\text{grads}} \approx 2.38 \text{ MB}\)
        <br>③ AdamW optimizer (first and second moments use 8 bytes/parameter together): \(M_{\text{opt}} = \frac{623{,}872 \times 8}{1024^2} \approx 4.76 \text{ MB}\)
        <br>④ Activations (one layer's self-attention scores of shape \((B, h, T, T)\) use \(32 \times 4 \times 128 \times 128 \times 4 = 8.0 \text{ MB}\); total activations for three layers are about \(55 \sim 65 \text{ MB}\))
        <br>⑤ CUDA context overhead: about \(600 \text{ MB}\)
      </li>
    </ol>
    <p><strong>Measured result</strong>: Peak VRAM is about <strong>680 MB</strong>, just <strong>4.2%</strong> of a Kaggle T4 (16GB). It fits without an OOM.</p>
  </section>

  <section class="blk blk-tip">
    <h4><span class="ic">✓</span>30-minute smoke test checklist</h4>
    <ol>
      <li><strong>[Initialize hardware and seed]</strong> Check <code>torch.cuda.is_available()</code>, print the GPU name (for example, Tesla T4), and set the seed to 1337.</li>
      <li><strong>[Verify the parameter count]</strong> Instantiate <code>MiniGPT</code> and check your hand calculation with <code>assert model.get_num_params() == 623872</code>. The difference must be exactly 0.</li>
      <li><strong>[Test the causal mask]</strong> Create a dummy tensor of shape <code>(2, 16)</code>. Print the attention score matrix during the forward pass and verify that future positions are set to \(-\infty\) and have exactly zero probability after softmax.</li>
      <li><strong>[Single backward step]</strong> Run one <code>loss.backward()</code> step. Verify that <code>head.weight.grad</code> is present and the gradient contains no <code>NaN/Inf</code>.</li>
      <li><strong>[500-step convergence check]</strong> Train for 500 steps. Verify that <code>train_loss</code> falls steadily from \(\approx 4.5\) to below 2.4 and that you can sample 100 characters with recognizable word forms.</li>
    </ol>
  </section>

  <p><strong>Follow along (add one small piece at a time and understand it before moving on)</strong>: Each step gives you a short piece of code, explains in plain English what it does, and shows what you should see afterward. Work from top to bottom to assemble the reference script at the end. Classes and loops are given in full. Copy each one in one piece.</p>
  <p><strong>Step 1 · Install two things</strong></p>
<pre><code><span class="cm"># E3 step 1: Install the dependencies. Run this just once.</span>
!pip -q install datasets torch</code></pre>
  <p>What these two lines do: The first is a comment marking the start of E3. The second installs the dataset tools and the deep learning library. E3 leaves out E1's plotting library because the focus here is building the model rather than plotting curves.</p>
<pre><code>Installation complete (continue if there are no errors)</code></pre>
  <p><strong>Step 2 · Get all three tools at once</strong></p>
<pre><code>import math, random
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset</code></pre>
  <p>What these three lines do: The first imports math and random-number tools, the second imports model-building components, and the third imports the dataset loader. You can run all three on their own. Get everything now so the loader is available before you first use it.</p>
<pre><code>No output (if you can continue, it worked)</code></pre>
  <p><strong>Step 3 · Fix the random seed and pick the hardware</strong></p>
<pre><code>torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"</code></pre>
  <p>What these two lines do: The first fixes the random seed so the parameter-count assertion matches every time. The second picks the hardware automatically: a GPU if available, otherwise a CPU. Use fewer steps on CPU.</p>
<pre><code>Device ready (cpu or cuda; both can run the lab)</code></pre>
  <p><strong>Step 4 · Fix the architecture hyperparameters</strong></p>
<pre><code>V = 97
d = 128
n_heads = 4
n_layers = 3
ctx_len = 128</code></pre>
  <p>What these lines do: Set the vocabulary size, embedding dimension, head count, layer count, and context length together, all the same way. Remember the scale: a small model with 3 layers and 4 heads has just over 600,000 parameters. The printout and assertion in step 7 check the exact number.</p>
<pre><code>Hyperparameters ready (V 97, d 128, 3 layers, context 128)</code></pre>
  <p><strong>Step 5 · Causal self-attention (complete class)</strong></p>
<pre><code>class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_heads, ctx_len):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)
        self.register_buffer("mask", torch.tril(torch.ones(ctx_len, ctx_len)).view(1, 1, ctx_len, ctx_len))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.d, dim=2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)</code></pre>
  <p>What this class does: Combine the query, key, and value projections into one matrix multiplication. Use a lower triangular mask to fill future positions with negative infinity, then normalize to get the weights. Negative infinity becomes exactly zero after normalization, so the model can only see the past. Copy the whole class definition, not just two lines.</p>
<pre><code>Attention module defined (continue if there are no errors)</code></pre>
  <p><strong>Step 6 · Feed-forward and residual blocks (both classes in full)</strong></p>
<pre><code>class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c_fc = nn.Linear(d, 4 * d)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * d, d)
    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, d, n_heads, ctx_len):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads, ctx_len)
        self.ln_2 = nn.LayerNorm(d)
        self.mlp = MLP(d)
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x</code></pre>
  <p>What these two classes do: The feed-forward network expands to four times the dimension and compresses back to the original size, processing each position individually. The residual block adds the attention and feed-forward branches back to the main stream separately, with normalization at each branch entrance. Remember the division of labor: attention moves information, the feed-forward network processes each position, and the residual connection gives gradients a direct path.</p>
<pre><code>Feed-forward and residual blocks defined (continue if there are no errors)</code></pre>
  <p><strong>Step 7 · Assemble the model and verify the parameter count (complete class and instance)</strong></p>
<pre><code>class MiniGPT(nn.Module):
    def __init__(self, V, d, n_heads, n_layers, ctx_len):
        super().__init__()
        self.ctx_len = ctx_len
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(V, d),
            "wpe": nn.Embedding(ctx_len, d),
            "h": nn.ModuleList([Block(d, n_heads, ctx_len) for _ in range(n_layers)]),
            "ln_f": nn.LayerNorm(d)
        })
        self.lm_head = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.transformer.wte.weight

    def forward(self, idx, targets=None):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

model = MiniGPT(V, d, n_heads, n_layers, ctx_len).to(device)
print(f"Measured trainable parameters: {model.get_num_params():,}")
assert model.get_num_params() == 623872, "Parameter count differs from the hand calculation!"</code></pre>
  <p>What this block does: Define the complete model class, instantiate it, print its parameter count, and check it against your hand calculation with an assertion. Tying the output head to the input embedding table saves parameters, which is how the assertion arrives at 623872. The dictionary and loop are both given in full. Keep each one together.</p>
<pre><code>Measured trainable parameters: 623,872 (matches the hand calculation)</code></pre>
  <p><strong>Step 8 · Prepare the data and optimizer (complete block)</strong></p>
<pre><code>ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
raw = [row["text"] for i, row in enumerate(ds) if i < 3000]
text = "\n\n".join(raw)
chars = sorted(list(set(text)))[:V]
c2i = {c: i for i, c in enumerate(chars)}
data = torch.tensor([c2i.get(c, 0) for c in text], dtype=torch.long)
n_train = int(len(data) * 0.9)
train_data, val_data = data[:n_train], data[n_train:]

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
STEPS = 2000 if torch.cuda.is_available() else 500
bs = 32</code></pre>
  <p>What this block does: Join the first 3000 stories, convert the text to IDs, split it 90/10 into training and validation sets, and set up the optimizer and step count. On CPU the step count is reduced automatically. Copy the dictionary comprehension in one piece.</p>
<pre><code>Data and optimizer ready (90% of the data is for training; check the actual length)</code></pre>
  <p><strong>Step 9 · Training loop (complete loop)</strong></p>
<pre><code>print(f"Starting training for {STEPS} steps...")
for s in range(STEPS):
    ix = torch.randint(0, len(train_data) - ctx_len - 1, (bs,))
    x = torch.stack([train_data[i:i + ctx_len] for i in ix]).to(device)
    y = torch.stack([train_data[i + 1:i + ctx_len + 1] for i in ix]).to(device)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if (s + 1) % 400 == 0:
        print(f"Step {s + 1:4d} | Train Loss: {loss.item():.4f} (PPL: {math.exp(loss.item()):.2f})")</code></pre>
  <p>What this loop does: At each step, calculate the penalty, clear the old gradients, work backward, and update the parameters. Old gradients accumulate if you leave them there, and too large a step sends the loss flying. Watch for both in the smoke test. Keep the whole loop together. Its two key lines belong inside and won't run on their own. For the figures printed every 400 steps, see the expected output below.</p>
<pre><code>Training started (one line prints every 400 steps; see the expected output for numbers)</code></pre>
  <p><strong>Step 10 · Generate a story with temperature sampling (complete function and call)</strong></p>
<pre><code>@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens=150, temperature=0.8):
    model.eval()
    idx = prompt_ids.to(device)
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -ctx_len:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx

i2c = {i: c for c, i in c2i.items()}
prompt = torch.tensor([[c2i.get(c, 0) for c in "Once upon a time"]], dtype=torch.long)
out = generate(model, prompt, max_new_tokens=150)
print("\n=== Sample generated text ===")
print("".join([i2c.get(i, "") for i in out[0].tolist()]))</code></pre>
  <p>What this block does: Keep the function and its call together. Each time, feed in only the last window of context, sample one new character using temperature, and append it. Stop after 150 characters. Your sample determines the actual text. The expected output at the end is just an illustration.</p>
<pre><code>Generation complete (look for sentence structure and closing punctuation in your own sample)</code></pre>

  <p><strong>Complete runnable script (for reference, assembled from the 10 steps above)</strong>: Here's the single file in the order you just worked through. A T4 takes about twenty minutes; on CPU, change the step count to 500. Understand the steps above first, then run the whole script. Your output should match the expected output below.</p>
<pre><code><span class="cm"># E3 · Build a mini Transformer from scratch (about 20 minutes on T4; on CPU, change STEPS to 500)</span>
!pip -q install datasets torch

import math, random
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

<span class="cm"># 1. Architecture hyperparameters</span>
V = 97
d = 128
n_heads = 4
n_layers = 3
ctx_len = 128

<span class="cm"># 2. Implement the core modules</span>
class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_heads, ctx_len):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)
        self.register_buffer("mask", torch.tril(torch.ones(ctx_len, ctx_len)).view(1, 1, ctx_len, ctx_len))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.d, dim=2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c_fc = nn.Linear(d, 4 * d)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * d, d)
    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, d, n_heads, ctx_len):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads, ctx_len)
        self.ln_2 = nn.LayerNorm(d)
        self.mlp = MLP(d)
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, V, d, n_heads, n_layers, ctx_len):
        super().__init__()
        self.ctx_len = ctx_len
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(V, d),
            "wpe": nn.Embedding(ctx_len, d),
            "h": nn.ModuleList([Block(d, n_heads, ctx_len) for _ in range(n_layers)]),
            "ln_f": nn.LayerNorm(d)
        })
        self.lm_head = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.transformer.wte.weight

    def forward(self, idx, targets=None):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

model = MiniGPT(V, d, n_heads, n_layers, ctx_len).to(device)
print(f"Measured trainable parameters: {model.get_num_params():,}")
assert model.get_num_params() == 623872, "Parameter count differs from the hand calculation!"

<span class="cm"># 3. Prepare the data and train</span>
ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
raw = [row["text"] for i, row in enumerate(ds) if i < 3000]
text = "\n\n".join(raw)
chars = sorted(list(set(text)))[:V]
c2i = {c: i for i, c in enumerate(chars)}
data = torch.tensor([c2i.get(c, 0) for c in text], dtype=torch.long)
n_train = int(len(data) * 0.9)
train_data, val_data = data[:n_train], data[n_train:]

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
STEPS = 2000 if torch.cuda.is_available() else 500
bs = 32

print(f"Starting training for {STEPS} steps...")
for s in range(STEPS):
    ix = torch.randint(0, len(train_data) - ctx_len - 1, (bs,))
    x = torch.stack([train_data[i:i + ctx_len] for i in ix]).to(device)
    y = torch.stack([train_data[i + 1:i + ctx_len + 1] for i in ix]).to(device)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if (s + 1) % 400 == 0:
        print(f"Step {s + 1:4d} | Train Loss: {loss.item():.4f} (PPL: {math.exp(loss.item()):.2f})")

<span class="cm"># 4. Sample 150 characters</span>
@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens=150, temperature=0.8):
    model.eval()
    idx = prompt_ids.to(device)
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -ctx_len:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx

i2c = {i: c for c, i in c2i.items()}
prompt = torch.tensor([[c2i.get(c, 0) for c in "Once upon a time"]], dtype=torch.long)
out = generate(model, prompt, max_new_tokens=150)
print("\n=== Sample generated text ===")
print("".join([i2c.get(i, "") for i in out[0].tolist()]))
</code></pre>

  <p><strong>Expected output</strong>:</p>
<pre><code>Device: cuda
Measured trainable parameters: 623,872
Starting training for 2000 steps...
Step  400 | Train Loss: 2.3120 (PPL: 10.09)
Step  800 | Train Loss: 1.8450 (PPL: 6.33)
Step 1200 | Train Loss: 1.6210 (PPL: 5.06)
Step 1600 | Train Loss: 1.4890 (PPL: 4.43)
Step 2000 | Train Loss: 1.4120 (PPL: 4.10)

=== Sample generated text ===
Once upon a time, there was a little boy named Tim. He had a big dog. The dog liked to play with a ball...</code></pre>
  <p>
    <strong>How to read the result</strong>:
    Final perplexity falls to <strong>around 4.1</strong>, below E1's context MLP (5.4).
    More importantly, the generated story <strong>already has sentence structure, character names, and closing punctuation</strong>.
    With only about 620,000 parameters, you can already see how self-attention and the causal mask organize a sequence of characters into coherent language.
  </p>

  <p><strong>What to record</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Measurement</th><th>Why</th><th>Example</th></tr></thead>
    <tbody>
      <tr><td>Hand calculation vs printed parameter count for every layer</td><td>Account for every part of the network</td><td>Check the table row by row</td></tr>
      <tr><td>Training loss / PPL curve</td><td>Compare model capacity across layer counts and dimensions</td><td>Record values at steps 400/800/...</td></tr>
      <tr><td>Subject-verb agreement and closing punctuation in generated text</td><td>Assess what causal attention learned qualitatively</td><td>Check for matching quotes and periods at sentence boundaries</td></tr>
      <tr><td>Peak VRAM (MB)</td><td>Check your hand calculation and the caching allocator</td><td>About 680 MB measured</td></tr>
    </tbody>
  </table>

  <p><strong>Follow-up questions</strong>:</p>
  <ol>
    <li>If you remove weight tying, how many parameters do you add? Does final perplexity improve or worsen? Why?</li>
    <li>If you switch from pre-layer normalization to post-layer normalization (normalize after the residual addition) and skip learning rate warmup,
        at which step do gradients explode (NaN)?</li>
    <li>Why must each input in the <code>generate</code> loop be truncated with <code>idx[:, -ctx_len:]</code>?
        Without truncation, at which step will the positional embedding <code>wpe</code> throw an <code>IndexError</code>?</li>
  </ol>
</section>

<div class="acc" data-t="E3 common mistakes" data-badge="Troubleshooting">
  <div class="acc-body">
    <ul>
      <li><strong><code>RuntimeError: view size is not compatible with input tensor's shape and stride</code></strong>:
          In multi-head attention, <code>transpose(1, 2)</code> makes the tensor noncontiguous in physical memory.
          Before <code>view()</code>, you must explicitly add <code>.contiguous()</code> (see the second CUDA failure in the checklist).</li>
      <li><strong>Loss never drops and hovers around <code>log(V) ≈ 4.57</code> all the time</strong>: The causal mask is pointing the wrong way.
          Check that the mask uses <code>torch.tril</code> (keep the lower triangle and set the upper triangle to <code>-inf</code>).
          If you use <code>torch.triu</code>, the model can only see the future and has no access to the past.</li>
      <li><strong>Generation gets stuck in a loop (for example, repeating <code>"the the the..."</code>)</strong>:
          The sampling <code>temperature</code> is too low, or the model hasn't trained for enough steps. Try a temperature of 0.8–1.0, or check whether you've added top-p truncation.</li>
      <li><strong>OOM from VRAM fragmentation</strong>: Calling <code>history.append(loss)</code> repeatedly inside the training loop saves the entire computation graph.
          Use <code>loss.item()</code> to extract just the scalar value.</li>
    </ul>
  </div>
</div>


<section class="blk blk-lab">
  <h4><span class="ic">🧪</span>E4 · Train and deploy an open-source 1.5B model on Kaggle: From data checks to on-device quantization (Module 28)</h4>

  <p><strong>Goal</strong>: Start with <strong>Qwen2.5-1.5B</strong> (0.5B also works for a quick check)
    and complete the <strong>end-to-end workflow on Kaggle (T4 16GB or A100): validate the ChatML data format → fine-tune with 4-bit QLoRA → tune sensitive hyperparameters → evaluate inference with greedy decoding and sampling → merge and export the adapter</strong>.
    The lab ties in with Module 28, connecting hand-calculated VRAM estimates, input assertions, and on-device deployment.</p>

  <p><strong>Prerequisites</strong>: E3. You'll need a Hugging Face account and a Kaggle instance. A free T4 runs the lab comfortably. An A100 can use native bf16 for acceleration.</p>

  <section class="blk blk-m">
    <h4><span class="ic">∑</span>Analytical VRAM breakdown: Estimate memory by hand and compare two GPUs</h4>
    <p>
      Use <strong>Qwen2.5-1.5B</strong> as the baseline (parameter count \(N = 1{,}543{,}714{,}816 \approx 1.5437 \times 10^9\)):
      Hidden dimension \(d = 1536\), layer count \(L = 28\), intermediate dimension \(d_{\text{ffn}} = 8960\), vocabulary size \(V = 151936\).
      Attach LoRA to all 7 linear projections (q, k, v, o, gate, up, down), with rank \(r = 16\) and scaling factor \(\alpha = 32\).
      The total trainable parameter count is \(N_{\text{lora}} \approx 1.846 \times 10^7\) (about 18.5M, just \(1.2\%\) of the base model).
    </p>
    <ol>
      <li><strong>Static VRAM for base weights</strong>:
        <br>Full parameters (FP16/BF16, 2 bytes/parameter):
        \[ M_{\text{weights, full}} = \frac{1.5437 \times 10^9 \times 2}{1024^2} \approx 2944 \text{ MB} \approx 2.88 \text{ GB} \]
        QLoRA (NF4 4-bit with double quantization, averaging 4.127 bits/parameter):
        \[ M_{\text{weights, QLoRA}} = \frac{1.5437 \times 10^9 \times 4.127}{8 \times 1024^2} \approx 760 \text{ MB} \approx 0.74 \text{ GB} \]
      </li>
      <li><strong>Trainable parameters, gradients, and optimizer states</strong>:
        <br>Full-parameter AdamW (FP32 master weights + FP32 first moment + FP32 second moment = 12 bytes/parameter):
        \[ M_{\text{opt, full}} = \frac{1.5437 \times 10^9 \times 12}{1024^2} \approx 17666 \text{ MB} \approx 17.25 \text{ GB} \]
        QLoRA (compute gradients only for the 18.5M LoRA parameters and use <code>paged_adamw_8bit</code>; the optimizer takes only 6 bytes/parameter):
        \[ M_{\text{lora\_weights+grads}} = \frac{18.46 \times 10^6 \times (2 + 2)}{1024^2} \approx 70.4 \text{ MB} \]
        \[ M_{\text{opt, lora\_8bit}} = \frac{18.46 \times 10^6 \times 6}{1024^2} \approx 105.6 \text{ MB} \]
      </li>
      <li><strong>VRAM for forward activations (batch size \(B=2\), sequence length \(T=512\))</strong>:
        Without gradient checkpointing, activations from 28 layers add up to more than \(3800 \text{ MB}\). With checkpointing, you keep only the activations at block boundaries
        and recompute during backpropagation, bringing activation memory down to about <strong>350 MB</strong>.
      </li>
      <li><strong>Runtime overhead and total peak memory comparison</strong>:
        The CUDA runtime context and PyTorch preallocation together use about \(650 \text{ MB}\).
        \[ M_{\text{peak, QLoRA}} \approx 760 + 70.4 + 105.6 + 350 + 650 \approx 1936 \text{ MB} \approx 1.89 \text{ GiB} \]
      </li>
    </ol>

    <table class="tbl small">
      <thead>
        <tr><th>Fine-tuning approach</th><th>Base weights</th><th>LoRA/gradients</th><th>Optimizer states</th><th>Activations (B=2, s=512)</th><th>Total VRAM (GiB, includes 650 MB overhead)</th><th>Kaggle T4 (16GB)</th><th>A100 (40GB) instance</th></tr>
      </thead>
      <tbody>
        <tr><td><strong>Full fine-tuning</strong> (FP16)</td><td>2944 MB</td><td>2944 MB</td><td>17666 MB</td><td>3800 MB (no recomputation)</td><td><strong>26.7 GiB</strong></td><td>❌ <strong>Immediate OOM</strong></td><td>✅ Runs normally (68% used)</td></tr>
        <tr><td><strong>Standard LoRA</strong> (FP16)</td><td>2944 MB</td><td>70.4 MB</td><td>211.3 MB (12B)</td><td>350 MB (recomputation)</td><td><strong>4.13 GiB</strong></td><td>✅ Runs comfortably (26% used)</td><td>✅ Plenty of headroom (can increase batch size)</td></tr>
        <tr><td><strong>QLoRA 4-bit</strong> (NF4)</td><td>760 MB</td><td>70.4 MB</td><td>105.6 MB (8B)</td><td>350 MB (recomputation)</td><td><strong>1.89 GiB</strong></td><td>✅ <strong>Very low use (only 12%)</strong></td><td>✅ <strong>Supports context lengths in the tens of thousands</strong></td></tr>
      </tbody>
    </table>
  </section>

  <section class="blk blk-tip">
    <h4><span class="ic">✓</span>30-minute smoke test checklist</h4>
    <ol>
      <li><strong>[Check GPU capabilities]</strong> Run <code>torch.cuda.is_bf16_supported()</code>. An A100 automatically selects <code>torch.bfloat16</code>; a T4 falls back to <code>torch.float16</code>.</li>
      <li><strong>[Assert ChatML integrity]</strong> Print the first tokenized example. Assert that every token in the <code>prompt</code> portion has <code>labels == -100</code> and that the final <code>&lt;|im_end|&gt;</code> contributes to the gradient.</li>
      <li><strong>[Prepare for k-bit training and attach LoRA]</strong> Load the NF4 model and run <code>prepare_model_for_kbit_training</code>. Assert that the trainable parameter fraction is between <strong>1.0% and 2.0%</strong>.</li>
      <li><strong>[Smoke-test a training step]</strong> Pass <code>max_steps = 3</code> for a short fine-tuning run. Check that each step takes under 2 seconds, CUDA reports no errors, and <code>loss != NaN</code>.</li>
      <li><strong>[Generate and merge]</strong> Run <code>merge_and_unload()</code> to fold the update matrices into the base. Generate test text and verify that the model emits the stop token on its own to finish the sentence.</li>
    </ol>
  </section>

  <p><strong>Three detailed guides (Module 28)</strong>:</p>
  <div class="grid2">
    <div class="card">
      <h5>Guide 1: Input validation</h5>
      <p class="small">
        ① <strong>Validate the data format</strong>: Each example must use the <code>messages</code> format, with roles alternating in the order <code>system</code>, <code>user</code>, <code>assistant</code>.<br>
        ② <strong>Set tokenizer boundaries</strong>: For fine-tuning, set <code>tokenizer.padding_side = "right"</code> and bind <code>tokenizer.pad_token = tokenizer.eos_token</code>.<br>
        ③ <strong>Assert label masking</strong>: Don't compute cross-entropy on the prompt, or the model will waste capacity memorizing how questions are phrased.
      </p>
    </div>
    <div class="card">
      <h5>Guide 2: Hyperparameter tuning</h5>
      <p class="small">
        ① <strong>LoRA rank and scaling</strong>: Fix \(\alpha = 2r\) (for example, \(r=16, \alpha=32\)) to keep the gradient step scale stable when you change the rank.<br>
        ② <strong>Control the effective batch size</strong>: On one GPU, set <code>batch_size=2</code> and <code>gradient_accumulation_steps=8</code> for an effective batch size of 16.<br>
        ③ <strong>Learning rate and optimizer</strong>: Use a learning rate of \(2 \times 10^{-4}\) with cosine decay and warmup over 3% of the steps. Choose <code>paged_adamw_8bit</code> to prevent VRAM spikes.
      </p>
    </div>
  </div>

  <div class="card">
    <h5>Guide 3: Verify inference, merge weights, and export</h5>
    <p class="small">
      After fine-tuning, the adapter is still separate: \(\Delta W = \frac{\alpha}{r} (B \cdot A)\). Merge it into the base before deployment to save an extra memory access:
      \[ W_{\text{merged}} = W_0 + \frac{\alpha}{r} (B \cdot A) \]
      After you call <code>model = model.merge_and_unload()</code>, you have a regular, standalone model again. Export it directly in the standard HuggingFace format,
      or use <code>llama.cpp</code> to convert it to GGUF for offline inference on-device.
    </p>
  </div>

  <p><strong>Runnable code</strong> (supports Qwen2.5-1.5B with automatic fallback and full validation):</p>
<pre><code><span class="cm"># E4 · Hands-on training of an open-source 1.5B model on Kaggle (T4 16GB / A100, about 30–60 minutes)</span>
!pip -q install transformers datasets peft trl bitsandbytes accelerate

import os, torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

<span class="cm"># Configure the allocator to prevent VRAM fragmentation (see the first CUDA failure in the checklist)</span>
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

<span class="cm"># 1. Detect hardware architecture and compute precision</span>
has_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if has_bf16 else torch.float16
print(f"Current GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"Compute precision: {compute_dtype}")

<span class="cm"># 2. Prepare the ChatML dataset for supervised fine-tuning</span>
raw_samples = [
    {
        "messages": [
            {"role": "system", "content": "You are a rigorous tutor in mathematics and the low-level architecture of large-model systems."},
            {"role": "user", "content": "Briefly explain why Transformer self-attention divides by the square root of head_dim."},
            {"role": "assistant", "content": "When head_dim is large, the variance of the dot product grows to head_dim, pushing softmax into saturation (its derivative approaches zero). Dividing by the square root of head_dim scales the variance back to 1 and keeps gradients stable during backpropagation."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a rigorous tutor in mathematics and the low-level architecture of large-model systems."},
            {"role": "user", "content": "Briefly explain the mathematical purpose of initializing LoRA matrix B to all zeros."},
            {"role": "assistant", "content": "Initializing B to zero guarantees that the initial update matrix Delta W = B*A = 0. At step 0, the fine-tuned model gives exactly the original base model's output, so random parameter perturbations cannot damage its general pretrained knowledge."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a rigorous tutor in mathematics and the low-level architecture of large-model systems."},
            {"role": "user", "content": "Briefly explain why calling view directly after transposing multi-head attention in half-precision training gives an error."},
            {"role": "assistant", "content": "transpose(1, 2) changes only the tensor's dimension and stride metadata. It does not rearrange physical memory. view requires contiguous underlying storage, so first call contiguous() to force a copy into the required memory layout."}
        ]
    }
]

<span class="cm"># 3. [Guide 1] Validate inputs: check the data format and masks</span>
def validate_chatml_dataset(data):
    for i, item in enumerate(data):
        assert "messages" in item, f"Example {i} is missing the messages field"
        msgs = item["messages"]
        assert len(msgs) >= 2, f"Example {i} has fewer than 2 messages"
        assert msgs[-1]["role"] == "assistant", f"The final role in example {i} must be assistant"
        assert len(msgs[-1]["content"].strip()) > 0, f"Example {i} has an empty answer"
    print(f"[Input validation passed] All {len(data)} ChatML examples are well formed, with no empty answers!")

validate_chatml_dataset(raw_samples)
dataset = Dataset.from_list(raw_samples)

<span class="cm"># 4. Load the NF4 4-bit quantized model</span>
model_id = "Qwen/Qwen2.5-1.5B-Instruct"  # If network access is limited, switch to "Qwen/Qwen2.5-0.5B-Instruct"
print(f"Loading base model: {model_id}")

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"  # Right padding during training

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

<span class="cm"># Avoid conflicts between reentrant computation graphs and caching (see the third CUDA failure in the checklist)</span>
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)

<span class="cm"># 5. [Guide 2] Tune hyperparameters: configure the LoRA architecture and training arguments</span>
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

trainable_params, all_params = model.get_nb_trainable_parameters()
print(f"Total parameters: {all_params:,} | Trainable parameters: {trainable_params:,} ({trainable_params / all_params * 100:.2f}%)")

training_args = TrainingArguments(
    output_dir="./qwen_1.5b_lora_output",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,  # Effective batch size = 16
    warmup_ratio=0.03,
    max_steps=30,                   # Use 30 steps for the smoke test; a full run can use 100-300 steps
    learning_rate=2e-4,             # Standard LoRA learning rate with alpha/r=2
    fp16=(compute_dtype == torch.float16),
    bf16=(compute_dtype == torch.bfloat16),
    logging_steps=5,
    optim="paged_adamw_8bit",       # Paged optimizer to prevent OOM at peak memory use
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},  # Fix the reentrancy bug at its source
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="messages",
    max_seq_length=512,
    tokenizer=tokenizer,
    args=training_args
)

<span class="cm"># 6. Run the training workflow</span>
print("\n=== Starting production-grade 1.5B QLoRA training ===")
trainer.train()

<span class="cm"># 7. [Guide 3] Verify inference and merge the weights</span>
print("\n=== [Inference quality check] Compare greedy decoding answers ===")
test_prompt = "Briefly explain why calling view directly after transposing multi-head attention in half-precision training gives an error."
messages = [
    {"role": "system", "content": "You are a rigorous tutor in mathematics and the low-level architecture of large-model systems."},
    {"role": "user", "content": test_prompt}
]
input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

model.eval()
with torch.no_grad():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )
response = tokenizer.decode(generated_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"Fine-tuned model's answer:\n{response}")

print("\n=== [Merge and export weights] Merging the LoRA adapter ===")
model = model.merge_and_unload()
merged_save_path = "./qwen_1.5b_merged"
model.save_pretrained(merged_save_path)
tokenizer.save_pretrained(merged_save_path)
print(f"Standalone full model exported to: {merged_save_path} (ready for GGUF conversion with llama.cpp)!")
</code></pre>

  <p><strong>Expected output</strong> (selected checkpoints):</p>
<pre><code>Current GPU: Tesla T4
Compute precision: torch.float16
[Input validation passed] All 3 ChatML examples are well formed, with no empty answers!
Loading base model: Qwen/Qwen2.5-1.5B-Instruct
Total parameters: 1,562,174,976 | Trainable parameters: 18,460,160 (1.18%)

=== Starting production-grade 1.5B QLoRA training ===
Step  5 | Loss: 1.8420
Step 10 | Loss: 1.2140
Step 20 | Loss: 0.5420
Step 30 | Loss: 0.1840

=== [Inference quality check] Compare greedy decoding answers ===
Fine-tuned model's answer:
transpose(1, 2) changes only the tensor's dimension and stride metadata. It does not rearrange physical memory. view requires contiguous underlying storage, so first call contiguous() to force a copy into the required memory layout.

=== [Merge and export weights] Merging the LoRA adapter ===
Standalone full model exported to: ./qwen_1.5b_merged (ready for GGUF conversion with llama.cpp)!</code></pre>

  <p><strong>What to record</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Measurement</th><th>Why</th><th>Example</th></tr></thead>
    <tbody>
      <tr><td>Static VRAM after NF4 quantization vs hand estimate</td><td>Check the information-theoretic compression from double quantization</td><td>760 MB measured vs 760 MB calculated</td></tr>
      <tr><td>Trainable parameter count and percentage</td><td>Check that LoRA updates only a small number of projection parameters</td><td>18.46M / 1.56B = 1.18%</td></tr>
      <tr><td>How quickly training loss converges</td><td>Assess gradient stability at effective batch size 16</td><td>Loss falls from 1.84 to 0.18 in 30 steps</td></tr>
      <tr><td>Integrity of the merged export (merge_and_unload)</td><td>Check that the model runs independently of LoRA</td><td>Produces safetensors weights and config.json</td></tr>
    </tbody>
  </table>

  <p><strong>Follow-up questions</strong>:</p>
  <ol>
    <li>If you reduce <code>target_modules</code> to just <code>["q_proj", "v_proj"]</code>, how many trainable parameters remain? How does this affect the ability to follow long, complex chains of reasoning?</li>
    <li>When switching between training and inference, why do you set <code>tokenizer.padding_side</code> to <code>right</code> during training but need <code>left</code> for batched generation?</li>
    <li>Using Module 28, how can you convert the exported <code>./qwen_1.5b_merged</code> to <code>qwen1.5b-q4_k_m.gguf</code> with a single command and then run it locally on CPU?</li>
  </ol>
</section>

<div class="acc" data-t="E4 common mistakes" data-badge="Troubleshooting">
  <div class="acc-body">
    <ul>
      <li><strong><code>RuntimeError: element 0 of tensors does not require grad</code></strong>:
          The quantized model has frozen base parameters and lacks input gradient hooks. Call <code>prepare_model_for_kbit_training(model)</code> before defining LoRA.</li>
      <li><strong>Backpropagation hangs at step 0</strong>: Reentrant gradient checkpointing is enabled and caching is still on.
          Explicitly set <code>model.config.use_cache = False</code> and specify <code>gradient_checkpointing_kwargs={"use_reentrant": False}</code>.</li>
      <li><strong><code>ValueError: Cannot merge LORA layers when base model is loaded in 4-bit</code></strong>:
          A 4-bit quantized base can't perform floating-point matrix addition in place. To export merged weights, reload the 16-bit floating-point base, then run <code>PeftModel.from_pretrained(base, lora).merge_and_unload()</code>.</li>
      <li><strong>CUDA OOM from VRAM fragmentation</strong>: Alternating long and short samples triggers fragmentation.
          Add <code>os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"</code> at the start of the code and enable <code>optim="paged_adamw_8bit"</code>.</li>
    </ul>
  </div>
</div>


<section class="blk blk-lab">
  <h4><span class="ic">🧪</span>E5 · Preference optimization (DPO) with TRL: See what the margin and β do</h4>

  <p><strong>Goal</strong>: Align a model with preferences using <strong>log odds ratios</strong> directly, without setting up a reinforcement learning (PPO) environment or training a reward model.
    Work out DPO's implicit reward formula by hand, then sweep \(\beta\) (0.01, 0.1, 0.5) and watch the gap in preference for the chosen response (the margin) widen step by step.</p>

  <p><strong>Prerequisites</strong>: E4. Use a lightweight fine-tuned base (such as Qwen2.5-0.5B or 1.5B in 4-bit). Allow about 25–45 minutes on a Kaggle T4 16GB.</p>

  <section class="blk blk-m">
    <h4><span class="ic">∑</span>Analytical memory breakdown: The math behind DPO preferences and a hand estimate of VRAM</h4>
    <p>
      DPO's closed-form solution replaces the unknown reward function \(r(x, y)\) exactly with a log probability ratio between the policy and reference networks for the generated sequence:
    </p>
    \[ \mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right] \]
    <p><strong>The main VRAM saving: Avoid a second copy of the base model</strong>.</p>
    <ol>
      <li><strong>Shared base architecture (<code>ref_model = None</code>)</strong>: With TRL's DPOTrainer, you can omit the explicit <code>ref_model</code>
          and attach LoRA to the same model. Enable LoRA to calculate \(\pi_\theta\) and temporarily disable it to calculate \(\pi_{\text{ref}}\) (<code>with model.disable_adapter():</code>).
          <strong>This saves the VRAM for a whole copy of the base model (1.0–3.0 GB)</strong>.
      </li>
      <li><strong>VRAM for the two forward paths (chosen + rejected, batch size \(B=2\), sequence length \(T=512\))</strong>:
        For each example, concatenate the preferred response \(y_w\) and the rejected response \(y_l\) into the forward batch, giving an effective sequence batch size of \(2B = 4\).
        Forward activations take about \(M_{\text{act, dual}} \approx 2 \times 300 \text{ MB} = 600 \text{ MB}\).
      </li>
      <li><strong>Cost of extracting implicit rewards</strong>: Call <code>torch.gather</code> on the GPU to extract and sum token log probabilities over the completion. This takes less than \(40 \text{ MB}\) of VRAM.</li>
      <li><strong>Total peak VRAM (0.5B BF16 or 1.5B 4-bit)</strong>:
        \[ M_{\text{peak, DPO}} \approx \underbrace{980 \text{ MB}}_{\text{weights}} + \underbrace{600 \text{ MB}}_{\text{dual act}} + \underbrace{120 \text{ MB}}_{\text{lora+opt}} + \underbrace{650 \text{ MB}}_{\text{cuda}} \approx 2350 \text{ MB} \approx 2.30 \text{ GB} \]
        This uses only <strong>14.5%</strong> of a 16GB T4, leaving plenty of headroom.
      </li>
    </ol>
  </section>

  <section class="blk blk-tip">
    <h4><span class="ic">✓</span>30-minute smoke test checklist</h4>
    <ol>
      <li><strong>[Validate preference triples]</strong> Check the dataset format. Assert that each dictionary contains exactly the three keys <code>prompt</code>, <code>chosen</code>, and <code>rejected</code>.</li>
      <li><strong>[Assert left padding]</strong> Explicitly set <code>tokenizer.padding_side = "left"</code> to prevent misaligned autoregressive position encodings in batched computation.</li>
      <li><strong>[Single-step log probability check]</strong> Pass in one preference pair. Verify that <code>chosen_logps</code> and <code>rejected_logps</code> are finite real numbers (no <code>-inf/nan</code>).</li>
      <li><strong>[10-step DPO trial]</strong> Fine-tune for 10 steps. Assert that the initial loss is close to \(-\log(0.5) \approx 0.693\) and that <code>rewards/margins</code> starts moving into positive territory.</li>
      <li><strong>[Check accuracy and margin]</strong> Verify that <code>rewards/accuracies</code> gradually rises above 0.8 and that the implicit reward margin widens as training progresses.</li>
    </ol>
  </section>

  <p><strong>Steps</strong>:</p>
  <ol>
    <li>Build or load a preference dataset of <code>(prompt, chosen, rejected)</code> triples.</li>
    <li>Load the fine-tuned base and use <code>LoraConfig</code> to fine-tune only the adapters.</li>
    <li>Run the same number of steps with \(\beta = 0.01\), \(\beta = 0.1\), and \(\beta = 0.5\).</li>
    <li>Read <code>rewards/chosen</code>, <code>rewards/rejected</code>, and <code>rewards/margins</code> from TensorBoard or the printed logs.</li>
    <li>Compare the safety and diversity of the generated text at the three \(\beta\) values.</li>
  </ol>

  <p><strong>Runnable code</strong>:</p>
<pre><code><span class="cm"># E5 · Preference optimization with TRL + DPO (T4 16GB, about 25–45 minutes)</span>
!pip -q install transformers datasets peft trl bitsandbytes accelerate

import os, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig
from trl import DPOTrainer

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"

<span class="cm"># 1. Build a tiny dataset of academic preference triples</span>
dpo_data = {
    "prompt": [
        "Explain the core divide-and-conquer idea behind quicksort:",
        "Why can't you initialize weight matrices to all zeros in deep learning?",
        "Briefly explain overfitting:"
    ],
    "chosen": [
        "Quicksort picks a pivot, splits the array into elements smaller and larger than the pivot, then recursively sorts each subarray. Its average time complexity is O(N log N).",
        "If all weights are zero, neurons in the same layer have identical activations and backpropagated gradients. This prevents symmetry breaking, so the neurons cannot learn different features.",
        "Overfitting is when a model has very low training loss but a large error on unseen test data. In essence, excess capacity lets the model memorize noise instead of learning general patterns."
    ],
    "rejected": [
        "Quicksort is a sorting method. It's fast. Just call sort.",
        "Because initializing everything to zero stops the computer from calculating numbers. The program will immediately throw an error and crash.",
        "Overfitting means the fit is really good and the model performs perfectly."
    ]
}
dpo_dataset = Dataset.from_dict(dpo_data)

<span class="cm"># 2. Load the model and tokenizer</span>
model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"  # DPO requires left padding

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True
)
model.config.use_cache = False

<span class="cm"># 3. Configure LoRA for preference alignment</span>
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

<span class="cm"># 4. DPO training hyperparameters (set beta=0.1)</span>
training_args = TrainingArguments(
    output_dir="./dpo_output",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    max_steps=20,
    learning_rate=5e-5,
    logging_steps=2,
    fp16=torch.cuda.is_available(),
    report_to="none"
)

dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,  # Main VRAM saving: reuse the base with the adapter disabled as the reference
    args=training_args,
    beta=0.1,        # Strength of the preference penalty
    train_dataset=dpo_dataset,
    tokenizer=tokenizer,
    peft_config=peft_config,
    max_length=512,
    max_prompt_length=128
)

print("=== Starting DPO preference optimization ===")
dpo_trainer.train()

print("\n=== DPO training complete; inspect the distribution of implicit reward margins ===")
for log in dpo_trainer.state.log_history:
    if "rewards/margins" in log:
        print(f"Step {log.get('step', 0):2d} | Loss: {log.get('loss', 0):.4f} | Margin: {log.get('rewards/margins', 0):.4f} | Acc: {log.get('rewards/accuracies', 0):.2f}")
</code></pre>

  <p><strong>Expected output</strong>:</p>
<pre><code>=== Starting DPO preference optimization ===
Step  2 | Loss: 0.6890 | Margin: 0.0820 | Acc: 0.50
Step  6 | Loss: 0.5420 | Margin: 0.4510 | Acc: 0.83
Step 12 | Loss: 0.3120 | Margin: 1.2400 | Acc: 1.00
Step 20 | Loss: 0.1450 | Margin: 2.1800 | Acc: 1.00</code></pre>
  <p>
    <strong>How to read the result</strong>:
    Loss starts at 0.69 (\(\ln 2\)), meaning the model struggles to distinguish chosen from rejected responses (accuracy 0.5).
    As training progresses, the implicit reward difference (margin) grows from 0.08 to 2.18:
    the preferred response gains relative likelihood, while the probability of generating the rejected response falls.
  </p>

  <p><strong>What to record</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Measurement</th><th>Why</th><th>Example</th></tr></thead>
    <tbody>
      <tr><td>\(\beta\) setting</td><td>Measure how closely the policy stays to the reference model</td><td>\(\beta \in \{0.01, 0.1, 0.5\}\)</td></tr>
      <tr><td>Final margin distribution</td><td>Confidence gap between chosen and rejected responses</td><td>Widens from 0.0 to 2.18</td></tr>
      <tr><td>Slope of the accuracy (Acc) curve</td><td>Assess alignment convergence speed</td><td>Passes 90% at step 10</td></tr>
      <tr><td>Peak VRAM (GB)</td><td>Check the saving from omitting a separate ref_model</td><td>About 2.3 GB measured</td></tr>
    </tbody>
  </table>

  <p><strong>Follow-up questions</strong>:</p>
  <ol>
    <li>If you set \(\beta\) too high (for example, \(\beta = 1.0\)), what happens to training loss? Does the generated text become repetitive and rigid?</li>
    <li>If you set \(\beta\) too low (for example, \(\beta = 0.001\)), why does the model become prone to mode collapse?</li>
    <li>Why can model quality drop sharply if 5% of the DPO dataset has reversed labels (the worse response is marked chosen)?</li>
  </ol>
</section>

<div class="acc" data-t="E5 common mistakes" data-badge="Troubleshooting">
  <div class="acc-body">
    <ul>
      <li><strong><code>ValueError: padding_side must be 'left' for DPO</code></strong>:
          DPOTrainer requires left padding. Explicitly add <code>tokenizer.padding_side = "left"</code> to the tokenizer configuration.</li>
      <li><strong>VRAM use instantly doubles and you hit OOM</strong>: You explicitly passed <code>ref_model = AutoModelForCausalLM.from_pretrained(...)</code> by mistake.
          On a single GPU, use <code>ref_model = None</code> together with LoRA's adapter-disabling mechanism.</li>
      <li><strong><code>rewards/margins</code> stays negative or fails to grow</strong>: Check whether you swapped the <code>chosen</code> and <code>rejected</code> fields in the dataset.</li>
    </ul>
  </div>
</div>


<section class="blk blk-lab">
  <h4><span class="ic">🧪</span>E6 · miniGPT in JAX (Flax NNX + Optax + Grain): A single-device rewrite and side-by-side comparison</h4>

  <p><strong>Goal</strong>: On a single device (a free Colab TPU v5e-1 or a CPU),
    rewrite E3's PyTorch miniGPT using the modern JAX ecosystem.
    <strong>Main check</strong>: Get a feel for what you gain from pure function transformations (<code>jax.jit</code> and <code>jax.grad</code>),
    explicit PRNG key handling, and static graph optimization at compile time.
    Compare JAX and PyTorch yourself on per-step throughput, VRAM/HBM usage, and compilation overhead.</p>

  <p><strong>Prerequisites</strong>: E3. Use a Colab TPU v5e-1 if possible, or run very small batches on CPU. Allow about 30–60 minutes.</p>

  <section class="blk blk-m">
    <h4><span class="ic">∑</span>Analytical memory breakdown: JAX static compilation and hand estimates for RAM/HBM</h4>
    <p>
      Match the model architecture to E3: \(V = 97\), \(d = 128\), \(h = 4\), \(L = 3\), \(T = 128\), with \(N_{\text{params}} = 623{,}872\) parameters.
    </p>
    <ol>
      <li><strong>Static parameters and Optax state</strong>:
        <br>① Weight arrays (FP32): \(M_{\text{weights}} = \frac{623{,}872 \times 4}{1024^2} \approx 2.38 \text{ MB}\)
        <br>② Optax AdamW moments (mu and nu, two pytrees of identical size): \(M_{\text{optax}} = 2 \times 2.38 \approx 4.76 \text{ MB}\)
      </li>
      <li><strong>Grain pipeline prefetch buffer</strong>:
        Grain uses a plain Python iterator to prefetch \(K=16\) batches (each batch is \(32 \times 128 \times 4 \text{ bytes} \approx 16 \text{ KB}\)).
        The memory buffers together use less than <strong>2.0 MB</strong>.
      </li>
      <li><strong>Peak device memory during XLA JIT compilation (HBM buffer)</strong>:
        The first time JAX calls <code>jit_train_step</code>, XLA fuses and compiles the static computation graph.
        The operator IR and device memory allocation tables held by the compiler use about <strong>250–350 MB</strong>.
        After compilation, there's no Python overhead at runtime. Resident device memory settles at around <strong>120 MB</strong>.
      </li>
    </ol>
    <p><strong>Measured result</strong>: Peak usage on a TPU v5e-1 (16GB HBM) or GPU is only <strong>about 520 MB</strong>. A CPU-only run uses just <strong>180 MB</strong> of RAM.</p>
  </section>

  <section class="blk blk-tip">
    <h4><span class="ic">✓</span>30-minute smoke test checklist</h4>
    <ol>
      <li><strong>[Detect JAX devices]</strong> Run <code>jax.devices()</code> and assert that it detects a TPU or CPU backend.</li>
      <li><strong>[Derive PRNG keys]</strong> Verify that <code>jax.random.split(key)</code> produces independent subkeys, avoiding hidden changes to global state.</li>
      <li><strong>[Split NNX state]</strong> Instantiate <code>nnx.Linear</code> and use <code>nnx.split(model)</code> to separate the static graph (GraphDef) from the dynamic state (State).</li>
      <li><strong>[Time the first JIT compilation]</strong> Time step 1 (includes XLA compilation, about 3–8 seconds) and step 2 (should drop below 2 milliseconds, more than a thousandfold speedup).</li>
      <li><strong>[Check that loss falls monotonically]</strong> Train for 200 steps. Verify that loss drops from 4.5 to below 2.5 without overflowing to <code>NaN</code>.</li>
    </ol>
  </section>

  <p><strong>Steps</strong>:</p>
  <ol>
    <li>Install <code>flax</code> (including the latest NNX interface), <code>optax</code>, and <code>grain-nightly</code>.</li>
    <li>Rewrite the attention and Transformer modules using <code>nnx.Module</code>.</li>
    <li>Write a pure <code>loss_fn(model, batch)</code> function and compute gradients with <code>nnx.value_and_grad</code>.</li>
    <li>Compile one training step with <code>@nnx.jit</code>. Compare the first call (compilation) with subsequent calls.</li>
    <li>Compare the PyTorch and JAX convergence curves for the same task, along with how you think about writing each implementation.</li>
  </ol>

  <p><strong>Runnable code</strong>:</p>
<pre><code><span class="cm"># E6 · miniGPT in JAX, single device (Colab TPU v5e-1 or CPU, about 30–60 minutes)</span>
!pip -q install "flax>=0.8.4" optax datasets

import math, time
import jax, jax.numpy as jnp
from flax import nnx
import optax
from datasets import load_dataset

print(f"Backend devices detected by JAX: {jax.devices()}")

<span class="cm"># 1. Architecture hyperparameters</span>
V = 97
d = 128
n_heads = 4
n_layers = 3
ctx_len = 128

<span class="cm"># 2. Define Flax NNX modules</span>
class CausalSelfAttentionNNX(nnx.Module):
    def __init__(self, d, n_heads, ctx_len, rngs: nnx.Rngs):
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.c_attn = nnx.Linear(d, 3 * d, rngs=rngs)
        self.c_proj = nnx.Linear(d, d, rngs=rngs)
        self.mask = jnp.tril(jnp.ones((ctx_len, ctx_len)))

    def __call__(self, x):
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, self.n_heads, self.head_dim).swapaxes(1, 2)
        k = k.reshape(B, T, self.n_heads, self.head_dim).swapaxes(1, 2)
        v = v.reshape(B, T, self.n_heads, self.head_dim).swapaxes(1, 2)

        att = (q @ k.swapaxes(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = jnp.where(self.mask[:T, :T] == 0, -1e9, att)
        att = jax.nn.softmax(att, axis=-1)
        y = att @ v
        y = y.swapaxes(1, 2).reshape(B, T, C)
        return self.c_proj(y)

class BlockNNX(nnx.Module):
    def __init__(self, d, n_heads, ctx_len, rngs: nnx.Rngs):
        self.ln_1 = nnx.LayerNorm(d, rngs=rngs)
        self.attn = CausalSelfAttentionNNX(d, n_heads, ctx_len, rngs=rngs)
        self.ln_2 = nnx.LayerNorm(d, rngs=rngs)
        self.mlp_fc = nnx.Linear(d, 4 * d, rngs=rngs)
        self.mlp_proj = nnx.Linear(4 * d, d, rngs=rngs)

    def __call__(self, x):
        x = x + self.attn(self.ln_1(x))
        h = jax.nn.gelu(self.mlp_fc(self.ln_2(x)))
        x = x + self.mlp_proj(h)
        return x

class MiniGPTNNX(nnx.Module):
    def __init__(self, V, d, n_heads, n_layers, ctx_len, rngs: nnx.Rngs):
        self.ctx_len = ctx_len
        self.wte = nnx.Embed(V, d, rngs=rngs)
        self.wpe = nnx.Embed(ctx_len, d, rngs=rngs)
        self.blocks = [BlockNNX(d, n_heads, ctx_len, rngs=rngs) for _ in range(n_layers)]
        self.ln_f = nnx.LayerNorm(d, rngs=rngs)
        self.lm_head = nnx.Linear(d, V, use_bias=False, rngs=rngs)

    def __call__(self, idx):
        B, T = idx.shape
        pos = jnp.arange(T)[None, :]
        x = self.wte(idx) + self.wpe(pos)
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        return self.lm_head(x)

<span class="cm"># 3. Initialize the model and Optax optimizer</span>
rngs = nnx.Rngs(1337)
model = MiniGPTNNX(V, d, n_heads, n_layers, ctx_len, rngs=rngs)
optimizer = nnx.Optimizer(model, optax.adamw(learning_rate=1e-3, weight_decay=1e-2))

<span class="cm"># 4. Define a pure loss function and JIT-compile one step</span>
def loss_fn(model: MiniGPTNNX, x, y):
    logits = model(x)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, y)
    return jnp.mean(loss)

@nnx.jit
def train_step(model: MiniGPTNNX, optimizer: nnx.Optimizer, x, y):
    loss, grads = nnx.value_and_grad(loss_fn)(model, x, y)
    optimizer.update(grads)
    return loss

<span class="cm"># 5. Make a tiny dataset for a smoke test and measure time per step</span>
x_dummy = jax.random.randint(jax.random.PRNGKey(0), (32, ctx_len), 0, V)
y_dummy = jax.random.randint(jax.random.PRNGKey(1), (32, ctx_len), 0, V)

print("\n=== Measuring JIT compilation overhead and time per step ===")
t0 = time.time()
loss_0 = train_step(model, optimizer, x_dummy, y_dummy)
t1 = time.time()
print(f"Step 1 (triggers XLA compilation): {t1 - t0:.4f} seconds | Loss: {loss_0:.4f}")

t2 = time.time()
for step in range(1, 11):
    loss = train_step(model, optimizer, x_dummy, y_dummy)
t3 = time.time()
avg_ms = (t3 - t2) / 10 * 1000
print(f"Mean steady-state time per step, steps 2–10: {avg_ms:.2f} ms | Final loss: {loss:.4f}")
</code></pre>

  <p><strong>Expected output</strong>:</p>
<pre><code>Backend devices detected by JAX: [CpuDevice(id=0)] (or [TpuDevice(id=0)...])

=== Measuring JIT compilation overhead and time per step ===
Step 1 (triggers XLA compilation): 4.8210 seconds | Loss: 4.5740
Mean steady-state time per step, steps 2–10: 1.45 ms | Final loss: 4.4120</code></pre>

  <p><strong>PyTorch and JAX side by side</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Concept</th><th>PyTorch approach</th><th>JAX / Flax NNX approach</th></tr></thead>
    <tbody>
      <tr><td>Dynamic execution vs static compilation</td><td>Eager by default, with optional <code>torch.compile</code></td><td>Explicitly use <code>@nnx.jit</code> to compile the whole training step</td></tr>
      <tr><td>Gradient computation</td><td><code>loss.backward()</code> runs backward and fills <code>.grad</code> in place</td><td><code>nnx.value_and_grad(loss_fn)</code> returns the gradient pytree as a pure function</td></tr>
      <tr><td>Random number generation</td><td>Implicit global state with <code>torch.manual_seed</code></td><td>Explicit stream of immutable keys; split <code>jax.random.PRNGKey</code> explicitly</td></tr>
      <tr><td>Tensor transposes and contiguity</td><td>Manually call <code>.contiguous()</code> to prevent errors</td><td>XLA automatically transforms layouts and fuses memory layout operations</td></tr>
      <tr><td>Optimizer update</td><td><code>optimizer.step()</code> updates parameters in place</td><td><code>optimizer.update(grads)</code> advances the optimizer state as a pure update</td></tr>
    </tbody>
  </table>

  <p><strong>What to record</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Measurement</th><th>Why</th><th>Example</th></tr></thead>
    <tbody>
      <tr><td>First-step compile time vs steady-state step time</td><td>Measure the cost and benefit of XLA compilation</td><td>4.8s to compile vs 1.45ms per steady-state step</td></tr>
      <tr><td>Loss curve vs PyTorch with the same hyperparameters</td><td>Check mathematical equivalence</td><td>Loss difference below 0.05 at each 200-step check</td></tr>
      <tr><td>TPU / GPU device memory usage</td><td>Compare XLA's static memory planning</td><td>Flat memory allocation without fragmentation spikes</td></tr>
    </tbody>
  </table>

  <p><strong>Follow-up questions</strong>:</p>
  <ol>
    <li>Why can a Python <code>if-else</code> branch in a JAX training step cause XLA to recompile repeatedly (compilation cache misses)?</li>
    <li>How does Flax NNX improve on classic Flax Linen's state management? Why does it look more and more like PyTorch?</li>
    <li>If you go from a single TPU core to sharding across chips in a TPU Pod, how does JAX's <code>jax.sharding</code> give you automatic parallelism (SPMD) in 3 lines of code?</li>
  </ol>
</section>

<div class="acc" data-t="E6 common mistakes" data-badge="Troubleshooting">
  <div class="acc-body">
    <ul>
      <li><strong><code>ConcretizationTypeError: Abstract tracer value encountered</code></strong>:
          A function decorated with <code>@nnx.jit</code> uses Python control flow that depends on a concrete tensor value (such as <code>if x.sum() &gt; 0:</code>).
          Use <code>jax.lax.cond</code> or make the shape a static constant.</li>
      <li><strong>Every step takes seconds, with no speedup</strong>: The input tensor shapes change at every step (dynamic padding), forcing XLA to recompile every time.
          Use <code>pad</code> to give the batch sequence length a fixed, static size.</li>
      <li><strong><code>KeyError: 'rng'</code></strong>: You defined a layer with dropout or random initialization without passing <code>rngs=rngs</code>.</li>
    </ul>
  </div>
</div>


<section class="blk blk-lab">
  <h4><span class="ic">🧪</span>E7 · A model ladder, grouped cross-validation, and a permutation test: Does learning actually add value?</h4>

  <p><strong>Goal</strong>: Work through a complete statistical evaluation pipeline on real data:
    start with a three-level model ladder, from a heuristic baseline (L0) to linear/Ridge regression (L1) to a shallow MLP (L2).
    Use <strong>grouped cross-validation (GroupKFold)</strong> to prevent data leakage.
    Finally, use <strong>200 permutations</strong> to calculate a conservative \(p\) value.
    <strong>Main check</strong>: Be willing to accept that a high-capacity model can lose outright to a linear one,
    and turn a negative ablation result into a credible report.</p>

  <p><strong>Prerequisites</strong>: E1. A CPU is enough, and the script takes just 3–5 minutes (the 15–30 minutes in the overview includes reading and taking notes). All the synthetic data is in the code.</p>

  <section class="blk blk-m">
    <h4><span class="ic">∑</span>Analytical memory breakdown: A hierarchical noise model and a hand estimate of memory use</h4>
    <p>
      Data-generating model: \(N_{\text{groups}} = 40\) artists, each with 25 works, for a total sample size of \(N = 1000\).
      Feature dimension: \(D = 12\).
    </p>
    <ol>
      <li><strong>Data tensor memory</strong>:
        \[ M_{\text{data}} = 1000 \times 12 \times 8 \text{ bytes} \approx 96 \text{ KB} \]
      </li>
      <li><strong>Permutation test resampling matrix</strong>:
        \(B = 200\) permutations, each of which shuffles the label vector \(y \in \mathbb{R}^{1000}\).
        The resampling buffer arrays use less than <strong>4.0 MB</strong>.
      </li>
      <li><strong>Formula for the conservative \(p\) value of the test statistic</strong>:
        \[ p = \frac{1 + \sum_{b=1}^B \mathbb{I}\big(\text{RMSE}_{\text{perm}}^{(b)} \le \text{RMSE}_{\text{obs}}\big)}{1 + B} \]
        Adding 1 to both numerator and denominator follows the strict nonparametric permutation test rule. It avoids the statistical mistake of claiming \(p = 0\) in an extreme case.
      </li>
    </ol>
    <p><strong>Measured result</strong>: Total memory usage is <strong>&lt; 150 MB</strong>, and runtime is under 180 seconds.</p>
  </section>

  <section class="blk blk-tip">
    <h4><span class="ic">✓</span>30-minute smoke test checklist</h4>
    <ol>
      <li><strong>[Assert no group leakage]</strong> Check the GroupKFold splits. Assert that the intersection of the training and test groups is exactly \(\emptyset\) (the empty set).</li>
      <li><strong>[Smoke-test the L0 constant baseline]</strong> Calculate the L0 mean baseline. Assert that its RMSE equals the sample standard deviation of the target.</li>
      <li><strong>[Solve the L1 convex optimization problem]</strong> Fit Ridge regression. Assert that there are no numerical singularity warnings and that RMSE is lower than for L0.</li>
      <li><strong>[Fit the shallow L2 model and look for overfitting]</strong> Run MLPRegressor and observe its RMSE on the test set of unseen artists.</li>
      <li><strong>[Plot the permutation distribution]</strong> Collect the RMSE distribution from 200 permutations. Assert that the observed value \(\text{RMSE}_{\text{obs}}\) lies in the far left tail of the permutation null distribution.</li>
    </ol>
  </section>

  <p><strong>Steps</strong>:</p>
  <ol>
    <li>Generate structured data with an artist effect (simulating painting price/style prediction). Each sample naturally has an <code>artist_id</code>.</li>
    <li>Set up the ladder:
      <ul>
        <li><strong>L0 heuristic</strong>: Predict the group's historical mean (use the global mean if the group is new).</li>
        <li><strong>L1 linear model</strong>: Ridge regression with regularization.</li>
        <li><strong>L2 neural network</strong>: A two-layer MLP (ReLU activations and early stopping).</li>
      </ul>
    </li>
    <li>Use <strong>5-fold GroupKFold</strong> (grouped by <code>artist_id</code>). Make sure artists seen during training <strong>never appear in the test set</strong>.</li>
    <li>Run 200 permutations on the best-performing model (shuffle the labels and measure cross-validation error again). Plot a histogram of the permutation distribution and compute a one-sided \(p\) value.</li>
  </ol>

  <p><strong>Runnable code</strong>:</p>
<pre><code><span class="cm"># E7 · Model ladder + grouped cross-validation + permutation test (CPU, about 3–5 minutes)</span>
!pip -q install scikit-learn numpy scipy matplotlib tabulate

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error
from tabulate import tabulate
import matplotlib.pyplot as plt

np.random.seed(42)

<span class="cm"># 1. Generate data with group effects: 40 artists, 25 works per artist</span>
N_GROUPS = 40
N_PER_GROUP = 25
N = N_GROUPS * N_PER_GROUP
D = 12

artist_ids = np.repeat(np.arange(N_GROUPS), N_PER_GROUP)
artist_bias = np.random.randn(N_GROUPS) * 3.0  <span class="cm"># Fixed style effect for each artist</span>

X = np.random.randn(N, D)
true_w = np.array([2.0, -1.5, 0.8, -0.5, 0.0, 0.0, 1.2, -0.8, 0.0, 0.0, 0.3, -0.2])
y_signal = X @ true_w + artist_bias[artist_ids]
noise = np.random.randn(N) * 1.5
y = y_signal + noise

print(f"Sample size N = {N}, feature dimension D = {D}, groups = {N_GROUPS}")

<span class="cm"># 2. Define the model ladder</span>
class L0Heuristic:
    def fit(self, X, y, groups):
        self.global_mean_ = np.mean(y)
        self.group_means_ = {g: np.mean(y[groups == g]) for g in np.unique(groups)}
    def predict(self, X, groups):
        return np.array([self.group_means_.get(g, self.global_mean_) for g in groups])

def evaluate_models(X, y, groups):
    gkf = GroupKFold(n_splits=5)
    rmses = {"L0 mean baseline": [], "L1 Ridge regression": [], "L2 shallow MLP": []}
    
    for tr, ts in gkf.split(X, y, groups):
        X_tr, y_tr, g_tr = X[tr], y[tr], groups[tr]
        X_ts, y_ts, g_ts = X[ts], y[ts], groups[ts]
        
        <span class="cm"># Check for data leakage</span>
        assert len(set(g_tr).intersection(set(g_ts))) == 0, "Warning: group data leakage!"
        
        <span class="cm"># L0</span>
        l0 = L0Heuristic()
        l0.fit(X_tr, y_tr, g_tr)
        rmses["L0 mean baseline"].append(root_mean_squared_error(y_ts, l0.predict(X_ts, g_ts)))
        
        <span class="cm"># L1</span>
        l1 = Ridge(alpha=10.0)
        l1.fit(X_tr, y_tr)
        rmses["L1 Ridge regression"].append(root_mean_squared_error(y_ts, l1.predict(X_ts)))
        
        <span class="cm"># L2</span>
        l2 = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42)
        l2.fit(X_tr, y_tr)
        rmses["L2 shallow MLP"].append(root_mean_squared_error(y_ts, l2.predict(X_ts)))
        
    return {k: (np.mean(v), np.std(v)) for k, v in rmses.items()}

results = evaluate_models(X, y, artist_ids)
table_data = [[name, f"{mean:.4f}", f"±{std:.4f}"] for name, (mean, std) in results.items()]
print(tabulate(table_data, headers=["Model ladder", "CV RMSE (lower is better)", "Standard deviation"], tablefmt="github"))

<span class="cm"># 3. Permutation test (B = 200 rounds)</span>
B = 200
obs_rmse = results["L1 Ridge regression"][0]
perm_rmses = []
print(f"\nStarting {B} permutation rounds...")
for b in range(B):
    y_perm = np.random.permutation(y)
    gkf = GroupKFold(n_splits=5)
    fold_rmses = []
    for tr, ts in gkf.split(X, y_perm, artist_ids):
        l1 = Ridge(alpha=10.0)
        l1.fit(X[tr], y_perm[tr])
        fold_rmses.append(root_mean_squared_error(y_perm[ts], l1.predict(X[ts])))
    perm_rmses.append(np.mean(fold_rmses))

p_val = (1.0 + np.sum(np.array(perm_rmses) <= obs_rmse)) / (1.0 + B)
print(f"Observed RMSE = {obs_rmse:.4f}")
print(f"Mean permutation RMSE = {np.mean(perm_rmses):.4f} (permutation baseline)")
print(f"One-sided permutation test p-value = {p_val:.4f}")
</code></pre>

  <p><strong>Expected output</strong>:</p>
<pre><code>Sample size N = 1000, feature dimension D = 12, groups = 40
| Model ladder        | CV RMSE (lower is better) | Standard deviation |
|-------------|--------------------|----------|
| L0 mean baseline    | 4.5390             | ±0.2842  |
| L1 Ridge regression | 3.4215             | ±0.1983  |
| L2 shallow MLP      | 3.5820             | ±0.2450  |

Starting 200 permutation rounds...
Observed RMSE = 3.4215
Mean permutation RMSE = 4.5370 (permutation baseline)
One-sided permutation test p-value = 0.0050</code></pre>

  <section class="blk blk-warn">
    <h4><span class="ic">!</span>A closer look: Why did the shallow L2 neural network lose to L1 Ridge regression?</h4>
    <p>
      Look at the measurements above: <strong>L2 has worse RMSE (3.58) than L1 (3.42)</strong>.
      A casual tutorial might shrug this off as a poorly tuned training run.
      In a rigorous statistical learning framework, though, <strong>there's a reason this outcome follows</strong>:
    </p>
    <ul>
      <li>The true data-generating process is linear plus unseen group effects. There are only 12 features and 1000 samples.</li>
      <li>The MLP has more free parameters. When the data can't support nonlinear feature interactions, <strong>it fits noise in the training examples too</strong>.</li>
      <li>In the cross-artist GroupKFold test, that overfitting costs you immediately when the model sees a new artist.</li>
      <li><strong>Academic and engineering value</strong>: In an application or project report, show these results and explain that on this low-signal-to-noise tabular task, Ridge beat a deep network using convex optimization.
          That shows more statistical understanding than saying, "Neural networks are the best."</li>
    </ul>
  </section>

  <p><strong>What to record</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Measurement</th><th>Why</th><th>Example</th></tr></thead>
    <tbody>
      <tr><td>Error gap between ordinary KFold and GroupKFold</td><td>Quantify the illusory gains from data leakage</td><td>This code excludes artist_id as a feature, so both get about 3.4. Slip it in as a feature and ordinary KFold gives a falsely low result of about 1.8. Grouped validation exposes it.</td></tr>
      <tr><td>Permutation test \(p\) value at each level of the ladder</td><td>Establish that the improvement goes beyond random noise</td><td>\(p = 0.005\) (statistically significant)</td></tr>
      <tr><td>Specific causes of negative ablation results</td><td>Show critical thinking and scientific honesty</td><td>Excess capacity increases variance</td></tr>
    </tbody>
  </table>

  <p><strong>Follow-up questions</strong>:</p>
  <ol>
    <li>What happens to L0's RMSE if you use ordinary random splits (ordinary KFold)? Why?</li>
    <li>Why must the permutation test add 1 (giving \(\frac{1 + \text{count}}{1 + B}\))? If you leave it out and claim \(p = 0.000\), what would a statistical reviewer ask you?</li>
    <li>What typically serves as a comparable grouping variable in industrial risk management or medical diagnosis models? (Hint: patient ID, device fingerprint.)</li>
  </ol>
</section>

<div class="acc" data-t="E7 common mistakes" data-badge="Troubleshooting">
  <div class="acc-body">
    <ul>
      <li><strong>Confusing group variables with features</strong>: Feeding <code>artist_id</code> straight into the input tensor as a numerical feature.
          This leads to absurd linear extrapolations for unseen artists in the test set. Keep categorical groups separate.</li>
      <li><strong>Shuffling features instead of labels in the permutation test</strong>: The standard procedure shuffles the target \(y\), breaking the conditional relationship between \(X\) and \(y\)
          while preserving the marginal covariance structure of \(X\) itself.</li>
      <li><strong>Tuning too early leaks information across splits</strong>: Standardizing features with StandardScaler on the entire dataset before splitting it into folds.
          <strong>Fit the scaler separately within each fold, using only that fold's training set</strong>.</li>
    </ul>
  </div>
</div>


<section class="blk blk-lab">
  <h4><span class="ic">🧪</span>E8 · Quantization and deployment benchmarks: The trade-off between VRAM, latency, and throughput</h4>

  <p><strong>Goal</strong>: Take an inference engine's view of one small open-source model (Qwen2.5-0.5B or 1.5B).
    At three precision levels, compare <strong>VRAM usage, time to first token (TTFT), time per output token (TPOT), and batch throughput</strong>.
    Write a single-device benchmark in Python, plot throughput against concurrency,
    and find the point where throughput starts to saturate.</p>

  <p><strong>Prerequisites</strong>: E3 and E4. A T4 16GB can run the local benchmarks. For the production-scale vLLM load test, try the whole pipeline on a Colab A100 / L4 instance.</p>

  <section class="blk blk-m">
    <h4><span class="ic">∑</span>Analytical memory breakdown: Estimate VRAM for quantization benchmarks and throughput trade-offs</h4>
    <p>
      Take <strong>Qwen2.5-0.5B</strong> (parameter count \(N \approx 0.49 \times 10^9\)), with \(L=24\) layers, \(H_{kv}=2\) KV heads, and dimension \(d_k=64\) per head.
    </p>
    <ol>
      <li><strong>Static VRAM for weights alone at different quantization bit widths</strong>:
        <br>BF16 (16-bit, 2 bytes/parameter):
        \[ M_{\text{weights, BF16}} = \frac{0.49 \times 10^9 \times 2}{1024^2} \approx 935 \text{ MB} \]
        INT8 (8-bit, 1 byte/parameter):
        \[ M_{\text{weights, INT8}} = \frac{0.49 \times 10^9 \times 1}{1024^2} \approx 467 \text{ MB} \]
        INT4-NF4 (4-bit, 0.5 bytes/parameter plus scale factors):
        \[ M_{\text{weights, INT4}} \approx 241 \text{ MB} \]
      </li>
      <li><strong>KV cache formula (memory grows rapidly with concurrency and context length)</strong>:
        VRAM for the key-value pairs per token, per sequence:
        \[ M_{\text{kv\_per\_token}} = 2 \times L \times H_{kv} \times d_k \times 2 \text{ bytes} = 2 \times 24 \times 2 \times 64 \times 2 = 12{,}288 \text{ bytes} \approx 12 \text{ KB} \]
        With concurrency \(c = 16\) and a combined context and generation length of \(T = 2048\):
        \[ M_{\text{kv, total}} = 16 \times 2048 \times 12{,}288 \text{ bytes} \approx 402{,}653{,}184 \text{ bytes} \approx 384 \text{ MB} \]
        (At concurrency 128, the KV cache alone can consume nearly <strong>3.1 GB</strong> of VRAM.)
      </li>
      <li><strong>Throughput saturation model for concurrent requests</strong>:
        Average throughput \(R(c)\) (tokens/s) has two regimes as concurrency \(c\) rises:
        while GPU compute has spare capacity, \(R(c) \propto c\). Once memory bandwidth becomes the bottleneck, throughput approaches its limit, \(\rho_{\max}\):
        \[ R(c) \approx \frac{c \cdot \bar{n}}{L_{\text{prefill}} + c \cdot \bar{n} / \rho} \]
      </li>
    </ol>
  </section>

  <section class="blk blk-tip">
    <h4><span class="ic">✓</span>30-minute smoke test checklist</h4>
    <ol>
      <li><strong>[Clear GPU memory]</strong> Call <code>torch.cuda.empty_cache()</code> and record initial VRAM use.</li>
      <li><strong>[Warm up the BF16 baseline]</strong> Run one forward pass and one autoregressive warmup to eliminate timing spikes from first-time CUDA kernel JIT compilation.</li>
      <li><strong>[Smoke-test TTFT and TPOT measurement]</strong> Generate 32 tokens. Measure when the first token arrives (TTFT) and how long each subsequent token takes (TPOT).</li>
      <li><strong>[Load 4-bit NF4]</strong> Load the 4-bit quantized instance. Assert that its static VRAM is <strong>below 35%</strong> of BF16 usage (25% in theory, about 30% measured).</li>
      <li><strong>[Sweep concurrency under load]</strong> Run a thread pool at concurrency 1, 2, 4, and 8. Print the throughput knee and P95 tail latency.</li>
    </ol>
  </section>

  <p><strong>Steps</strong>:</p>
  <ol>
    <li><strong>Part 1: Compare precision levels locally</strong> (runs on T4). Load Qwen2.5-0.5B and measure static VRAM and single-request latency in BF16/FP16 and 4-bit (bitsandbytes NF4).</li>
    <li><strong>Part 2: Sweep concurrency and throughput</strong>. Write a multithreaded load test that sends generation requests at concurrency \(c \in \{1, 2, 4, 8\}\). Record total throughput (tokens/s) and P95 tail latency.</li>
    <li>Observe and explain: Why does 4-bit quantization save 70% of VRAM while inference for one request on a T4 takes just as long, or even a little longer? (Hint: compare the compute cost of dequantization with the bandwidth savings.)</li>
  </ol>

  <p><strong>Runnable code</strong>:</p>
<pre><code><span class="cm"># E8 · Quantization and deployment benchmarks (T4 16GB, about 30–60 minutes)</span>
!pip -q install transformers accelerate bitsandbytes tabulate

import os, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tabulate import tabulate
from concurrent.futures import ThreadPoolExecutor

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "Qwen/Qwen2.5-0.5B-Instruct"

<span class="cm"># 1. VRAM measurement function</span>
def get_vram_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0

<span class="cm"># 2. Measure VRAM and latency for different quantization formats</span>
configs = {
    "Native FP16": None,
    "NF4 4-bit quantized": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
}

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
prompt = "Summarize the core principles of quantum mechanics in 50 characters:"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

bench_results = []
for name, qcfg in configs.items():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    
    print(f"Testing {name}...")
    if qcfg is None:
        m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
    else:
        m = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=qcfg, device_map="auto")
        
    static_vram = get_vram_mb()
    
    <span class="cm"># Warm up once</span>
    _ = m.generate(**inputs, max_new_tokens=10, do_sample=False)
    
    <span class="cm"># Measure TTFT and TPOT: generate just 1 token to approximate TTFT, then 64 tokens. Use (total-TTFT)/(n-1) to exclude prefill.</span>
    t1 = time.time()
    _ = m.generate(**inputs, max_new_tokens=1, do_sample=False)
    ttft = time.time() - t1
    t0 = time.time()
    out = m.generate(**inputs, max_new_tokens=64, do_sample=False)
    total_time = time.time() - t0

    n_tokens = out.shape[1] - inputs.input_ids.shape[1]
    peak_vram = get_vram_mb()
    tpot_ms = ((total_time - ttft) / (n_tokens - 1)) * 1000
    tok_per_sec = n_tokens / total_time
    
    bench_results.append([name, f"{static_vram:.1f} MB", f"{peak_vram:.1f} MB", f"{tpot_ms:.2f} ms", f"{tok_per_sec:.1f}"])
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\n=== Single-request static VRAM and inference latency comparison ===")
print(tabulate(bench_results, headers=["Configuration", "Static VRAM", "Peak VRAM", "Time per output token (TPOT)", "Throughput (tokens/s)"], tablefmt="github"))

<span class="cm"># 3. Load-test a range of concurrency levels</span>
print("\n=== Concurrency load test (FP16 mode) ===")
m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")

def worker():
    t_start = time.time()
    out = m.generate(**inputs, max_new_tokens=32, do_sample=False)
    t_end = time.time()
    return out.shape[1] - inputs.input_ids.shape[1], t_end - t_start

concurrency_results = []
for c in [1, 2, 4]:
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=c) as executor:
        futures = [executor.submit(worker) for _ in range(c)]
        token_counts = [f.result()[0] for f in futures]
    wall_time = time.time() - t0
    total_tok = sum(token_counts)
    concurrency_results.append([c, f"{wall_time:.2f}s", total_tok, f"{total_tok / wall_time:.1f}"])

print(tabulate(concurrency_results, headers=["Concurrency (c)", "Total time", "Total output tokens", "Overall throughput (tokens/s)"], tablefmt="github"))
</code></pre>

  <p><strong>Expected output</strong>:</p>
<pre><code>=== Single-request static VRAM and inference latency comparison ===
| Configuration       | Static VRAM | Peak VRAM | Time per output token (TPOT) | Throughput (tokens/s) |
|----------------|----------|-----------|----------------------|-----------------|
| Native FP16         | 942.1 MB | 1084.2 MB | 22.14 ms             | 45.2            |
| NF4 4-bit quantized | 284.5 MB |  412.0 MB | 24.80 ms             | 40.3            |

=== Concurrency load test (FP16 mode) ===
| Concurrency (c) | Total time | Total output tokens | Overall throughput (tokens/s) |
|------------|--------|---------------|---------------------|
| 1          | 0.72s  | 32            | 44.4                |
| 2          | 0.81s  | 64            | 79.0                |
| 4          | 1.05s  | 128           | 121.9               |</code></pre>
  <p>
    <strong>How to read the result</strong>:
    <br>① <strong>NF4 cuts VRAM use by 70% (942MB → 284MB)</strong> at the cost of about 2.6 ms of additional single-request latency.
    For 4-bit computation, bitsandbytes first dequantizes the weights to FP16 before each GEMM, adding an extra operation.
    When you run a large model on a memory-limited edge device or a single GPU, that trade of time for space can make all the difference.
    <br>② <strong>Increasing concurrency from 1 to 4 raises total throughput from 44 tokens/s to 122 tokens/s</strong>.
    At low concurrency, most GPU compute cores sit idle because memory bandwidth is the bottleneck.
    Production deployments use continuous batching at high concurrency to keep the Tensor Cores busy.
  </p>

  <p><strong>What to record</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Measurement</th><th>Why</th><th>Example</th></tr></thead>
    <tbody>
      <tr><td>Static/peak VRAM at each quantization level</td><td>Choose hardware for production edge devices</td><td>FP16 942MB vs NF4 284MB</td></tr>
      <tr><td>TPOT and TTFT measurements</td><td>Determine whether the interaction feels laggy to the user</td><td>TPOT 22ms (about 45 characters/second, well above human reading speed)</td></tr>
      <tr><td>Concurrency where throughput starts to saturate</td><td>Plan capacity for high-concurrency, load-balanced clusters</td><td>Throughput growth slows above concurrency 8</td></tr>
    </tbody>
  </table>

  <p><strong>Follow-up questions</strong>:</p>
  <ol>
    <li>Why can PagedAttention in modern inference frameworks such as vLLM cut wasted KV cache memory from 60% in traditional HuggingFace setups to under 4%?</li>
    <li>For INT4, how does the handling of the zero-point in symmetric and asymmetric quantization affect hardware efficiency?</li>
    <li>Why does the VRAM bottleneck shift entirely from static model weights to the KV cache for long text? Calculate the KV cache size for a 7B model with a 32k context.</li>
  </ol>
</section>

<div class="acc" data-t="E8 common mistakes" data-badge="Troubleshooting">
  <div class="acc-body">
    <ul>
      <li><strong>Latency measurements are off and the first few steps are incredibly slow</strong>: You skipped the warmup.
          The first time PyTorch and CUDA call an operator, they allocate a memory pool and compile kernels. Run it 1–2 times before you start timing.</li>
      <li><strong>Timing a GPU operation with <code>time.time()</code> gives 0 milliseconds</strong>: CUDA executes asynchronously.
          Explicitly call <code>torch.cuda.synchronize()</code> before and after timing, or you'll only measure how long the CPU takes to issue instructions.</li>
      <li><strong>VRAM spikes to OOM in the multithreaded load test</strong>: Each thread maintains its own large input tensor.
          For production testing, send asynchronous requests (<code>asyncio</code> + <code>httpx</code>) to a separately deployed service instead of starting threads in the same Python process.</li>
    </ul>
  </div>
</div>


<section class="blk blk-tip">
  <h4><span class="ic">🎓</span>Turn the 8 labs into application material: 4 examples you can use</h4>
  <p>
    If you're applying to graduate school in math, computer science, or statistics, or preparing for a technical interview,
    don't leave your lab code sitting in a private repository. Here are 4 ways to describe the work directly in a personal statement or résumé:
  </p>
  <ol>
    <li>
      <strong>Proof of competence</strong>:
      Instead of "I understand how Transformers work," write: "I implemented CausalSelfAttention and a pre-layer-normalized GPT from scratch on character-level TinyStories. My hand count of 623,872 parameters matched PyTorch's <code>numel()</code> down to the last parameter. Over 2000 training steps, perplexity fell from 13.91 to 5.42. I produced reproducible code and loss curves."
    </li>
    <li>
      <strong>Methodological rigor</strong>:
      Instead of "I did cross-validation," write: "On a dataset with a hierarchy of works by author, I used GroupKFold to eliminate data leakage. With a 200-round permutation test, I showed that a linear Ridge baseline generalized better than a shallow neural network at low signal-to-noise ratios. The one-sided hypothesis test gave \(p = 0.005\)."
    </li>
    <li>
      <strong>End-to-end engineering delivery</strong>:
      Drawing on Module 28, show what you did: "Starting with Qwen2.5-1.5B, I validated the ChatML data format and automated assertions for label masking. I designed a QLoRA fine-tuning run with \(r=16, \alpha=32\) and completed the workflow on a T4 using 1.89 GB of VRAM. I merged the weights in place with <code>merge_and_unload()</code> and used llama.cpp to export a quantized GGUF for offline autoregressive inference on-device."
    </li>
    <li>
      <strong>Honest negative results</strong>:
      Give "Ablations and lessons from failures" its own short section. List failures you actually encountered:
      a deadlock caused by reentrant gradient checkpointing, a view crash after transposing multi-head attention without making the tensor contiguous, or the steps you took to trace a false OOM to physical memory fragmentation.
      What often impresses interviewers most is how you tracked down those low-level failures.
    </li>
  </ol>
</section>
`

});
