/* content-en/27-hardware.js — Kaggle Step by Step: Activate Your Account, Get Free T4 Compute, and Run Your First Cloud Notebook */

COURSE.registerEn({

  id: "m27",

  title: "Kaggle Step by Step: Activate Your Account, Get Free T4 Compute, and Run Your First Cloud Notebook",

  tags: ["Getting started with Kaggle", "Free GPU", "Jupyter", "Step-by-step tutorial", "Cloud environment"],

  body: String.raw`
<p class="lead">
  You can fine-tune a modern large model without first spending tens of thousands of yuan on a professional GPU.
  <strong>Kaggle</strong>, Google's data science platform, gives registered developers <strong>30 free hours on an NVIDIA T4 GPU each week</strong> (16GB of VRAM, enough to fine-tune models with 1.5 billion to 7 billion parameters).
  This lecture <strong>walks you through every step</strong>, from creating an account, verifying your phone number, and getting a free GPU to opening a new notebook and typing your first line of code.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>What you need before you start</h4>
  <p>You only need two things:</p>
  <ul>
    <li>A modern web browser (Chrome / Edge / Firefox / Safari all work).</li>
    <li>A real phone number that can receive text messages (to verify your identity and activate Kaggle's free GPU access).</li>
  </ul>
</section>

<h3>1. Create a Kaggle account and unlock free GPU access</h3>
<p>
  If you sign up and find you can't turn on a GPU accelerator, it's usually because <strong>you haven't verified your phone number</strong>. Follow these steps:
</p>

<div class="flow">
  <div class="nd hi">1. Sign up on Kaggle's website</div>
  <div class="ar">→</div>
  <div class="nd">2. Verify your phone number to activate GPU access</div>
  <div class="ar">→</div>
  <div class="nd">3. Create a notebook</div>
  <div class="ar">→</div>
  <div class="nd hi">4. Turn on T4 and Internet</div>
</div>

<dl class="kv">
  <dt>Step 1. Create an account</dt>
  <dd>Open <a href="https://www.kaggle.com" target="_blank" rel="noopener">https://www.kaggle.com</a> in your browser and click <strong>"Register"</strong> in the top right. Pick "Register with Google" to sign in with one click, or register with your usual email address.</dd>
  <dt>Step 2. Verify your identity by text message (the critical step)</dt>
  <dd>After signing in, click your profile picture in the top right → choose <strong>"Settings"</strong> → scroll down to <strong>"Phone Verification"</strong> → click "Verify Account" → select your country code and enter your phone number → enter the 6-digit code you receive by text. <strong>Once you verify your account, it permanently unlocks the weekly quota of 30 free GPU hours</strong>.</dd>
</dl>

<h3>2. Create your first cloud notebook and configure it</h3>
<p>
  Go back to the Kaggle home page, click <strong>"+ Create"</strong> in the left sidebar, and select <strong>"New Notebook"</strong> from the dropdown. A cloud Jupyter interface will open in your browser.
</p>
<p>
  Before writing code, check <strong>three settings</strong> in the Settings panel on the right:
</p>
<table class="tbl">
  <thead><tr><th>Setting</th><th>Default</th><th>Required value</th><th>Why it matters</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Accelerator</strong></td>
      <td>None (CPU only)</td>
      <td><strong>GPU T4 x2 or GPU T4</strong></td>
      <td>Switches compute from a dual-core CPU to an NVIDIA T4 GPU (16GB of dedicated VRAM). You'll need that to run and fine-tune the model later.</td>
    </tr>
    <tr>
      <td><strong>Internet (external network access)</strong></td>
      <td>OFF</td>
      <td><strong>ON</strong></td>
      <td><strong>This is the easiest one to miss.</strong> With Internet off, the notebook can't download model weights or dependencies from Hugging Face, GitHub, or Pip.</td>
    </tr>
    <tr>
      <td><strong>Environment (runtime image)</strong></td>
      <td>Pin to original</td>
      <td><strong>Always use latest environment</strong></td>
      <td>The environment automatically includes the latest PyTorch, CUDA drivers, and common data science libraries.</td>
    </tr>
  </tbody>
</table>

<h3>3. How Kaggle's cloud file system is laid out</h3>
<p class="bridge">
  <strong>From the previous section</strong>: Your notebook is ready and its GPU is on.
  <strong>One new thing here</strong>: Find out which directories vanish on restart and which can stick around.
  <strong>How to read this</strong>: Remember three things. You can only read input, working persists, and tmp evaporates. That tells you where to write your outputs.
</p>
<p>
  Before you start coding, make sure you understand how these directories differ:
</p>
<table class="tbl small">
  <thead><tr><th>Directory</th><th>Access</th><th>Lifetime and purpose</th></tr></thead>
  <tbody>
    <tr>
      <td><code>/kaggle/input/</code></td>
      <td><strong>Read-only</strong></td>
      <td>Your mounted datasets and external model weights live here. Trying to write a file here raises a PermissionError.</td>
    </tr>
    <tr>
      <td><code>/kaggle/working/</code></td>
      <td><strong>Read-write</strong></td>
      <td>The notebook's main workspace. <strong>Save fine-tuned weights, logs, and charts here</strong>. Click "Save Version" in the right panel to package and persist them.</td>
    </tr>
    <tr>
      <td><code>/tmp/</code></td>
      <td>Temporary read-write</td>
      <td>Temporary system storage. Its contents disappear as soon as the container restarts or the session disconnects. Use it only for temporary caches.</td>
    </tr>
  </tbody>
</table>

<h3>4. Type your first interactive test, line by line</h3>
<p>
  Create a code cell in the notebook. We'll use <strong>1~2 lines of code and a short explanation</strong> at a time to check that the GPU works.
</p>

<h4>Step 1. Check the physical GPU with a shell command</h4>

<pre><code>!nvidia-smi
</code></pre>
<p><strong>How it works</strong>: A line that starts with <code>!</code> in Jupyter runs as a Linux shell command. <code>nvidia-smi</code> comes with the NVIDIA driver. It prints the GPU model, driver version, CUDA version, and how much of the 16GB of VRAM is currently in use.</p>

<h4>Step 2. Check the CUDA environment in PyTorch</h4>

<pre><code>import torch
print("CUDA available:", torch.cuda.is_available())
</code></pre>
<p><strong>How it works</strong>: Import <code>torch</code> and call <code>torch.cuda.is_available()</code> to check whether the current Python environment can connect to the CUDA runtime (it should print <code>True</code>).</p>

<pre><code>device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Default compute device:", device)
if device.type == "cuda":
    print("GPU 0 model:", torch.cuda.get_device_name(0))
else:
    print("No GPU available. Running the steps on CPU this time.")
</code></pre>
<p><strong>How it works</strong>: The first line creates the <code>device</code> object. Use <code>cuda</code> if available and fall back to <code>cpu</code> otherwise. The next few lines print a message based on the device type. If you have a GPU, they show the model of GPU 0 (on a T4, you'll see <code>Tesla T4</code>). Otherwise, they say you're running on CPU. This works in both environments. If you called <code>get_device_name(0)</code> outside the conditional, it would throw an exception on a machine without a GPU.</p>

<h4>Step 3. Benchmark a tensor matrix operation (GPU warmup)</h4>

<pre><code>x = torch.randn(4096, 4096, device=device)
y = torch.randn(4096, 4096, device=device)
</code></pre>
<p><strong>How it works</strong>: Generate two random \(4096 \times 4096\) single-precision (FP32) matrices directly in GPU memory. Each takes about 64MB of VRAM.</p>

<pre><code>start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)
</code></pre>
<p><strong>How it works</strong>: Create two CUDA event objects with timing enabled to measure the GPU kernel's actual runtime in milliseconds.</p>

<pre><code>start_event.record()
z = torch.matmul(x, y)
end_event.record()
</code></pre>
<p><strong>How it works</strong>: Record the start, call the cuBLAS matrix multiplication operator to do \(O(N^3)\) work, then record the end.</p>

<pre><code>torch.cuda.synchronize()
print(f"4096-order dense matrix multiplication time: {start_event.elapsed_time(end_event):.2f} ms")
</code></pre>
<p><strong>How it works</strong>: Use <code>synchronize()</code> to wait for all work in the asynchronous stream to finish. Then print the actual time between the two events. On a T4 it usually takes just a few milliseconds, over 50 times faster than the CPU.</p>

<h4>Step 4. Check VRAM usage and release</h4>

<pre><code>allocated_mb = torch.cuda.memory_allocated() / (1024 ** 2)
print(f"VRAM currently allocated: {allocated_mb:.1f} MB / 16384 MB")
</code></pre>
<p><strong>How it works</strong>: Use <code>memory_allocated()</code> to see how much VRAM this process is actually using and confirm that memory monitoring works.</p>

<h3>5. 🧪 Complete notebook cell for this module</h3>
<p>
  Copy the whole block below into the first cell of your Kaggle notebook and press <strong>Shift + Enter</strong> to run it:
</p>

<pre><code># =====================================================================
# Kaggle GPU Initialization & Environment Diagnostic Benchmark
# Step-by-Step Babysitting Starter for Large Language Model Practice
# =====================================================================

import sys
import os
import torch

print(f"Python interpreter version: {sys.version.split()[0]}")
print(f"PyTorch version: {torch.__version__}")

# 1. Check the CUDA acceleration driver
if not torch.cuda.is_available():
    print("❌ Warning: No GPU accelerator detected! Check that Settings -> Accelerator on the right is set to GPU T4.")
else:
    gpu_name = torch.cuda.get_device_name(0)
    total_mem_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"✅ GPU active! Model: {gpu_name} (dedicated VRAM: {total_mem_gib:.2f} GiB)")

    # 2. Benchmark actual matrix multiplication throughput
    device = torch.device("cuda")
    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)
    
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    
    start_evt.record()
    c = torch.matmul(a, b)
    end_evt.record()
    
    torch.cuda.synchronize()
    elapsed_ms = start_evt.elapsed_time(end_evt)
    print(f"🚀 4096×4096 dense matrix multiplication time: {elapsed_ms:.2f} ms")
    print(f"📊 VRAM currently allocated: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")

    # 3. Check the persistent output path
    work_dir = "/kaggle/working"
    assert os.path.exists(work_dir) and os.access(work_dir, os.W_OK), "Cannot write to the persistent directory!"
    print(f"💾 Main persistent output directory is ready: {work_dir}")
    print("🎉 Congrats! Your Kaggle large model environment is 100% ready. In the next lecture you'll modify an open-source model!")
</code></pre>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">You're fine-tuning Qwen2.5-1.5B on a T4 (16 GB) with LoRA (\(r=8\), applied only to q/v). Everything works at \(batch=4\) and \(seq=512\), but you run out of memory after increasing \(seq\) to 4096 (about 8 times longer). What's the most likely cause?</p>
  <ul class="opts">
    <li>The LoRA parameter count grows along with seq</li>
    <li data-ok>Activation memory grows about 8 times with batch×seq, and LoRA overhead is negligible</li>
    <li>The fp16 weights double from 3.1 GB to 6.2 GB</li>
    <li>batch=4 is too big for the original 3.1 GB of weights to fit</li>
  </ul>
  <p class="why">
    The base weights, \(1.54 \times 10^9 \times 2\text{ B} \approx 3.1\text{ GB}\), are independent of seq. LoRA on q/v adds about 1.09 million parameters (0.071%). Together with gradients and optimizer state, that's only about 20 to 30 MB.
    Forward activations grow linearly with seq (\(\propto batch \times seq\)), and multiplying them by 8 is enough to run out of memory. This assumes flash/SDPA attention. Eager attention uses an \(O(S^2)\) attention matrix, so an 8-fold increase in seq makes it 64 times bigger. That's even worse.
    Start by reducing the micro-batch and using gradient accumulation to keep the global batch size. Then turn on activation recomputation.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">When you fine-tune a large model on Kaggle, where must you save the LoRA adapter weights or fine-tuned model so you can download them to your computer after saving a version?</p>
  <ul class="opts">
    <li><code>/kaggle/input/</code></li>
    <li data-ok><code>/kaggle/working/</code></li>
    <li><code>/tmp/</code></li>
    <li><code>/root/</code></li>
  </ul>
  <p class="why">
    <code>/kaggle/input/</code> is a read-only input path. <code>/tmp/</code> gets wiped on container restart. <code>/kaggle/working/</code> is Kaggle's only official output directory for persistent artifacts.
  </p>
</div>
`

});
