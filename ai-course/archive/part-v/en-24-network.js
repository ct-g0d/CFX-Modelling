/* content-en/24-network.js — Personal Cloud Training and Experiment Scheduling: Network Proxies, Kaggle/Colab, and Resumable Training */

COURSE.registerEn({

  id: "m24",

  title: "Personal Cloud Training and Experiment Scheduling: Network Proxies, Kaggle/Colab, and Resumable Training",

  tags: ["Cloud training", "Kaggle", "Tailscale", "Resumable training", "Early stopping"],

  body: String.raw`
<p class="lead">
  The biggest hassle when you train deep learning models on your own is that <strong>free cloud compute, such as Kaggle's 30 hours a week of dual T4/P100 GPUs, can disconnect or get wiped at any time</strong>.
  Plan for interruptions on two fronts:
  <strong>Inside the training job</strong>, save atomic checkpoints, resume automatically, and set a firm early stopping rule.
  <strong>Outside the job</strong>, use a residential IP and a private overlay network (Tailscale) to isolate sensitive authentication from risk controls and keep your cloud and local machines connected.
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Two real-world headaches: Compute interruptions and credential risk controls</h4>
  <p>
    1. <strong>Network and credential risk controls</strong>: When several devices (a laptop, a cloud server, and CI nodes) connect directly to a large model API, simultaneous logins from different regions can easily trigger platform risk controls or even get an account banned. Data center IP ranges attract particular scrutiny.<br>
    2. <strong>Ephemeral sessions</strong>: Cloud containers like Kaggle and Colab have strict idle timeouts and per-session limits (such as 9 or 12 hours). Once a session resets, any weights in container memory or a temporary directory vanish, even if they took dozens of hours to train.
  </p>
</section>

<h3>1. Cloud training network topology and private egress (Tailscale + residential IP)</h3>
<p>
  When several devices (a laptop, local workstation, and remote Kaggle Notebook) need to work together, a common setup routes external authentication and model access through one trusted gateway:
</p>
<table class="tbl">
  <thead><tr><th>Network node</th><th>Physical setup</th><th>Key protocol / role</th></tr></thead>
  <tbody>
    <tr><td><strong>Home egress gateway</strong></td><td>One public residential IPv4/v6 address</td><td>Runs a lightweight proxy, centrally manages OAuth sessions across platforms, and provides a single outbound connection point</td></tr>
    <tr><td><strong>Private overlay network (Tailnet)</strong></td><td>Tailscale mesh based on WireGuard</td><td>Puts the roaming laptop, local host, and cloud nodes on one private subnet without exposing public ports</td></tr>
    <tr><td><strong>Client (Notebook/CI)</strong></td><td>Remote compute container or local development machine</td><td>Handles execution and compute, uses Tailscale to reach private checkpoint storage or the proxy, and keeps sensitive master private keys off the client</td></tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Session affinity and prompt cache economics</h4>
  <p>
    If your API supports prompt caching, like Anthropic's 5-minute prefix cache, <strong>avoid rotating between accounts or nodes mid-session</strong>.
    Switch a request to an endpoint with different credentials and the 800,000-token prefix cache stops working on the spot. Every API request after that has to write the prefix again:
  </p>
  \[ \text{Rewrite Cost} \approx c_{\text{in}} \times T_{\text{prefix}}, \qquad T_{\text{prefix}} \le 8\times 10^5 \text{ tokens} \]
  <p>
    <strong>Engineering rule</strong>: Keep each thread on one account and leave its prefix session in place. Reassign only when you create a new task or archive an old session.
  </p>
</section>

<h3>2. What goes into a complete training checkpoint?</h3>
<p>
  A common mistake is to save only model weights with <code>model.state_dict()</code> in the training loop.
  <strong>Restore only the weights and you may as well start over.</strong> You lose the optimizer's momentum history and learning rate state. The gradient direction can swing suddenly when you resume, sending a huge spike through the loss curve or, in severe cases, making it diverge to NaN.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Notation Bridge: Inside an atomic checkpoint's state tuple</h4>
  <p>In a rigorously built training system, the full state at step $t$ is:</p>
  \[ \mathcal{S}_t = \left( \Theta_t,\, \mathbf{m}_t,\, \mathbf{v}_t,\, \eta_t,\, t,\, \mathcal{R}_{\text{rng}} \right) \]
  <ul>
    <li>\(\Theta_t\): All learnable weight matrices and bias vectors at step $t$ (model parameters).</li>
    <li>\(\mathbf{m}_t\): AdamW's historical first-moment matrix for the gradients.</li>
    <li>\(\mathbf{v}_t\): AdamW's historical second-moment (gradient variance) matrix.</li>
    <li>\(\eta_t\): The learning rate scheduler's internal state at the current step.</li>
    <li>\(t\): The exact number of global training steps completed.</li>
    <li>\(\mathcal{R}_{\text{rng}}\): Random number generator states and seeds for PyTorch, CUDA, NumPy, and built-in Python. These make data shuffling and dropout fully reproducible when training resumes.</li>
  </ul>
</section>

<table class="tbl">
  <thead><tr><th>Component</th><th>What it contains</th><th>What breaks if you omit it</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Model weights</strong></td>
      <td>The weights and biases in each layer (\(\mathbf{W}, \mathbf{b}\))</td>
      <td>The model returns to its initial random state and loses everything it learned.</td>
    </tr>
    <tr>
      <td><strong>Optimizer state</strong></td>
      <td>AdamW's first moment \(\mathbf{m}_t\) and second moment \(\mathbf{v}_t\)</td>
      <td>Momentum resets to zero and the step size jumps when training resumes. A big loss spike can damage shallow features or, worse, explode the gradients.</td>
    </tr>
    <tr>
      <td><strong>Learning rate scheduler</strong></td>
      <td>Completed steps and the warmup and cosine annealing parameters</td>
      <td>The learning rate can reset to its peak. One oversized step can wipe out weights that were close to converging.</td>
    </tr>
    <tr>
      <td><strong>Mixed precision scaler (GradScaler)</strong></td>
      <td>Dynamic FP16 gradient scale factor</td>
      <td>Overflow or underflow on resuming can make all subsequent backpropagated gradients NaN.</td>
    </tr>
  </tbody>
</table>

<h3>3. A production-standard code pattern for resumable training</h3>
<p>
  In the Kaggle Notebooks runtime, temporary directories vanish on container restart. Only files in <code>/kaggle/working/</code> support persistent output and version packaging.
  Here's a pattern for saving atomically and picking up training again:
</p>

<pre><code>import os
import torch

def save_checkpoint(model, optimizer, scheduler, scaler, step, loss, filepath="/kaggle/working/ckpt_latest.pt"):
    """Save the full training checkpoint tuple atomically."""
    tmp_path = filepath + ".tmp"
    checkpoint = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler else None,
        'loss': loss,
        'rng_state': {
            'cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        }
    }
    # Write to a temporary file, then rename atomically so a power cut mid-write can't corrupt the checkpoint
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, filepath)
    print(f"✅ Checkpoint atomically saved at step {step} -> {filepath}")

def load_checkpoint(filepath, model, optimizer, scheduler, scaler=None, device="cuda"):
    """Restore the training state safely and resume at full strength without a jolt."""
    if not os.path.exists(filepath):
        print(f"ℹ️ No checkpoint found ({filepath}). Starting fresh from Step 0.")
        return 0
    
    print(f"🔄 Restoring training state from {filepath}...")
    ckpt = torch.load(filepath, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    if scaler and ckpt.get('scaler_state_dict'):
        scaler.load_state_dict(ckpt['scaler_state_dict'])
    
    # Restore RNG states so data shuffling picks up exactly where it left off
    if 'rng_state' in ckpt:
        torch.set_rng_state(ckpt['rng_state']['cpu'])
        if torch.cuda.is_available() and ckpt['rng_state']['cuda'] is not None:
            torch.cuda.set_rng_state_all(ckpt['rng_state']['cuda'])
            
    start_step = ckpt['step'] + 1
    print(f"🚀 Restored successfully! Resuming at Step {start_step}. Last recorded loss: {ckpt['loss']:.4f}")
    return start_step
</code></pre>

<h3>4. Early stopping rules that keep you out of the sunk cost trap</h3>
<p>
  When you've got limited compute, reconnecting after an interruption is small potatoes. The real waste is <strong>burning the full 9-hour quota when you already know the model has diverged, hit a shallow saddle point, or badly overfit</strong>.
  Hard-code a few early stopping rules into your training script:
</p>
<table class="tbl small">
  <thead><tr><th>Warning sign</th><th>Root cause</th><th>What to do</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Initial loss is NaN or Inf</strong></td>
      <td>A high learning rate explodes the gradients, or there's a division by zero or an invalid log input.</td>
      <td><strong>Stop immediately</strong>. Check whether softmax subtracts the maximum for numerical stability, or lower the learning rate by a factor of 3~5.</td>
    </tr>
    <tr>
      <td><strong>Validation loss rises for 3 rounds in a row after warmup</strong></td>
      <td>The model lacks the capacity to generalize to the data distribution, or it overfits to training noise.</td>
      <td><strong>Stop the run</strong>. Add weight decay, narrow the model layers, or clean the training corpus again.</td>
    </tr>
    <tr>
      <td><strong>The loss curve plateaus for hundreds of steps</strong></td>
      <td>The gradient norm is nearly zero (\(\|\mathbf{g}\| \approx 0\)), or training hits a very shallow saddle point too early.</td>
      <td><strong>Check the gradient norm</strong>. Reset the scheduler's minimum learning rate, or switch the residual connections to a more stable Pre-LN setup.</td>
    </tr>
  </tbody>
</table>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">When resuming training for a large autoregressive model, why is it risky to restore only <code>model.state_dict()</code>?</p>
  <ul class="opts">
    <li>Because PyTorch syntax requires you to pass the optimizer at the same time to compile</li>
    <li data-ok>AdamW uses first-moment momentum \(m_t\) and second-moment variance \(v_t\) to keep its update steps smooth. Zero out the momentum and the next update can suddenly change direction, causing loss to jump or gradients to explode.</li>
    <li>Because the optimizer state records the tokenizer's vocabulary size and embedding dimension</li>
    <li>Because the optimizer alone stores the context length parameter</li>
  </ul>
  <p class="why">
    The heart of the AdamW update is \(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}\). If you skip restoring momentum and variance, you're effectively applying cold-start gradients to fine-tuned parameters that were already close to converging. Both the step size and direction will be off.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">What gives you the best chance of keeping your results when you train in a cloud container with a time limit, such as a 9-hour limit on Kaggle Notebooks?</p>
  <ul class="opts">
    <li>Keep the browser tab open in the foreground and never lock the screen</li>
    <li data-ok>Use atomic writes to export the full checkpoint regularly to a persistent directory (like <code>/kaggle/working/</code>), then detect and restore the state tuple automatically when you reconnect</li>
    <li>Set an enormous batch size to race through training in 1 hour</li>
    <li>Save just once, when the training loop has finished</li>
  </ul>
  <p class="why">
    Temporary cloud instances can lose RAM and non-persistent disk at any time. Write atomically to disk at regular intervals in the training loop so you can stop and pick up again at any time.
  </p>
</div>
`

});
