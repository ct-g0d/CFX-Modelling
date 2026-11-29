/* content-en/25-resets.js — Engineering Workflows and Agent Coordination: The 85/15 Verification Rule, Multithreaded Fleets, and Local Hardware Pitfalls */

COURSE.registerEn({

  id: "m25",

  title: "Engineering Workflows and Agent Coordination: The 85/15 Verification Rule, Multithreaded Fleets, and Local Hardware Pitfalls",

  tags: ["Workflows", "Multi-agent systems", "Git Worktree", "Hardware pitfalls", "Verification rules"],

  body: String.raw`
<p class="lead">
  Once training goes from "running a script" to "running a pipeline," what usually holds you back goes beyond the compute of any one GPU. It comes down to <strong>whether the pipeline can survive interruptions and how you schedule resources</strong>.
  This section covers three things:
  how to allocate tokens using the <strong>85/15 verification rule</strong>, how to use <strong>Git Worktree to physically isolate agents running in parallel</strong>,
  and what hardware pitfalls you'll hit when scheduling models in parallel on Windows, macOS, and Linux.
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The main problem: Why does coordinating multiple agents often bog down your machine?</h4>
  <p>
    When you run several local agents (subagents) in parallel to write operators, clean data, or search for hyperparameters, you'll often see this:
    long garbage collection pauses in macOS unified memory freeze the whole system. On Windows, locked file handles make concurrent writes clash. In Git, several people or agents writing code on the same branch rack up conflicts.
  </p>
</section>

<h3>1. The 85/15 rule and the 15-second rollback</h3>
<p>
  When beginners use AI agents to write model code, they often spend 90% of their attention on "how many lines it generated" and ignore how the code actually runs.
  Experienced teams flip that around and follow the <strong>85/15 rule</strong>:
</p>
<table class="tbl">
  <thead><tr><th>Stage</th><th>Share of tokens / compute</th><th>Key tasks and success criteria</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Drafting</strong></td>
      <td><strong>15%</strong></td>
      <td>Spell out input and output shapes, tensor dimension conventions, and the core formulas. Generate one lean prototype at a time. Keep the design simple.</td>
    </tr>
    <tr>
      <td><strong>Verification</strong></td>
      <td><strong>85%</strong></td>
      <td>Run unit tests, shape assertions, NaN probes, backpropagation gradient checks, and single-step floating-point performance comparisons.</td>
    </tr>
  </tbody>
</table>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Notation Bridge: Quick 15-second rollbacks and gradient confidence</h4>
  <p>As the agent iterates, roll back in 15 seconds whenever a change makes validation loss worse or causes a compilation error:</p>
  \[ \Delta L_{\text{val}} = L_{\text{val}}(\Theta_{\text{new}}) - L_{\text{val}}(\Theta_{\text{old}}) > \epsilon_{\text{tol}} \]
  <p>
    <strong>Principle</strong>: Stop patching a branch once its state becomes unclear. Run <code>git reset --hard HEAD~1</code> to return to the last stable commit that passed the unit tests, then have the agent start over with a fresh proposal from that clean state.
  </p>
</section>

<h3>2. Managed prompts and the task state machine</h3>
<p>
  Give your conversation with the model the structure of <strong>a strict task state machine</strong> so it stays on track:
</p>
<dl class="kv">
  <dt>Use each thread as a to-do item</dt>
  <dd>Use one conversation to solve one specific, small problem, like "implement just the masked causal scaled dot-product attention operator." Once it passes the unit tests, archive and close the thread right away. Save multi-head concatenation and the feed-forward network for separate threads.</dd>
  <dt>Lead with the problem before proposing a solution</dt>
  <dd>When assigning the task, spell out the input tensor shape (such as <code>[Batch, SeqLen, Dim]</code>), hardware constraints (such as "never explicitly allocate a dense $S \times S$ matrix in VRAM"), and what counts as failure. Then the model can look for a solution within those bounds.</dd>
</dl>

<h3>3. Physical isolation for parallel work: Git Worktree and agent fleets</h3>
<p class="bridge">
  <strong>From the previous section</strong>: You've decided how to assign tasks and manage their state.
  <strong>One new thing here</strong>: How to keep agents out of each other's way when they work in parallel.
  <strong>How to read this</strong>: Remember three commands (add / list / remove). Keep the table of failure modes for all three systems as a troubleshooting guide.
</p>
<p>
  If you send 3 or more agents to try different optimizer implementations or tokenization strategies in one working directory, they'll overwrite each other's files and clash over build caches.
  The standard approach is to use <strong>Git Worktree</strong> to give each agent a separate physical workspace:
</p>
<pre><code># Create a separate worktree for Agent-1 to explore FlashAttention optimizations
git worktree add -b feat/flash-attn ../workspace-agent-flash main

# Create a separate worktree for Agent-2 to explore BPE vocabulary pruning
git worktree add -b feat/bpe-prune ../workspace-agent-bpe main

# Each agent builds and tests in its own directory without interfering with the others
# After testing and merging into the main branch, clean up safely in one step
git worktree remove ../workspace-agent-flash
</code></pre>

<h3>4. How the three major operating systems fail and how to avoid it</h3>
<p>
  The same multiprocessing Python training script can hit three different pitfalls on these systems:
</p>
<table class="tbl small">
  <thead><tr><th>Operating system</th><th>Common concurrency failure</th><th>Underlying mechanism</th><th>Production fix</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>macOS (Apple Silicon)</strong></td>
      <td>MPS runs out of VRAM, freezing WindowServer or forcing a hard reboot</td>
      <td>Under unified memory architecture (UMA), the PyTorch MPS backend takes too long to free temporary tensors. The XNU kernel can't reclaim the memory, so usage keeps climbing.</td>
      <td>Call <code>torch.mps.empty_cache()</code> explicitly and keep the number of parallel local agents at $\le 2$.</td>
    </tr>
    <tr>
      <td><strong>Windows 11</strong></td>
      <td><code>PermissionError</code> or an inability to read, write, or overwrite a file</td>
      <td>NTFS has strict handle locking. If a child process opens a file and hasn't closed it yet, other processes can't rename or delete it.</td>
      <td>Use atomic writes with retries and backoff, or move the whole thing to WSL2.</td>
    </tr>
    <tr>
      <td><strong>Linux (Ubuntu)</strong></td>
      <td>Zombie processes pile up and hidden processes hold on to VRAM</td>
      <td>When the main process crashes, workers forked by the multiprocessing DataLoader become orphaned and still hold CUDA contexts.</td>
      <td>Use <code>fuser -v /dev/nvidia*</code> to find leftover processes, then use <code>kill -9</code>. Catch <code>SIGINT</code> in the script and explicitly shut down the thread pool before exiting.</td>
    </tr>
  </tbody>
</table>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">When several agents try different algorithms in parallel, why is Git Worktree better than repeatedly switching branches in a single directory?</p>
  <ul class="opts">
    <li>Because Git officially caps local repositories at two branches</li>
    <li data-ok>Git Worktree keeps several physically separate directories checked out on disk at once. Each agent can build, test, and make edits in its own directory, eliminating file and build cache conflicts.</li>
    <li>Because Git Worktree directly increases GPU matrix multiplication throughput</li>
    <li>Because Worktree removes the need to write Git commit messages</li>
  </ul>
  <p class="why">
    When you switch branches in the same directory, unstaged files can get overwritten or mixed together. Git Worktree gives each branch its own physical directory, so agents can work in parallel without interference.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Why does the 85/15 rule put 85% of your compute and attention into verification?</p>
  <ul class="opts">
    <li>Because generating code takes more tokens than verifying it</li>
    <li data-ok>Code from a large model can look fine while hiding numerical problems such as NaNs, unintended dimension broadcasting, or broken gradients. Rigorous verification and unit tests are the only way to make sure the algorithm actually converges.</li>
    <li>Because verification is the only stage that can run the GPU fan at full speed</li>
    <li>Because Python is statically and strongly typed and needs complex checks at compile time</li>
  </ul>
  <p class="why">
    Draft code is almost free to generate, but subtle bugs in math and shapes are expensive. Spend tokens and compute on automated assertions, gradient checks, and shape validation to keep quality high.
  </p>
</div>
`

});
