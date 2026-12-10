/* content-en/07-finetuning.js — Module 07: Fine-tuning and alignment */

COURSE.registerEn({

  id: "m7",

  title: "Fine-tuning & Alignment",

  tags: ["Core", "Training", "Alignment", "Must do"],

  body: String.raw`
<p class="lead">
  Ask a raw pretrained base model like <code>Llama-3-8B-Base</code> "What is gravity?" and it will often keep completing the page like a school exam sheet—<code>"2. What is electromagnetism? 3. ..."</code>—instead of answering you.
  Pretraining builds a world-class text completer; <strong>fine-tuning and alignment</strong> reshape it into an assistant that follows instructions, reflects human judgment, and reasons step by step. This module walks through all four post-training stages in order—Supervised Fine-Tuning (SFT), Low-Rank Adaptation (LoRA / QLoRA), Direct Preference Optimization (DPO), and Group Relative Policy Optimization (GRPO)—before uncovering how post-training forges "model taste" and why it accidentally turns every AI sci-fi protagonist into "Elara Vance."
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Start with the cheapest tool that fits</h4>
  <p>
    Before firing up a GPU cluster, diagnose whether the model is missing <strong>knowledge</strong> or <strong>behavior</strong>. If it lacks fresh facts, Retrieval-Augmented Generation (RAG) is faster and easier to update than baking facts into weights; if it just needs cleaner formatting, test twenty prompt templates first. Only when you need reliable instruction-following, tone control, or multi-step reasoning do you climb the post-training ladder: SFT (200–20,000 demonstrations) → LoRA / QLoRA (training ~0.15%–0.6% extra parameters) → DPO (ranking chosen vs. rejected pairs) → GRPO (reinforcement learning against an automatic verifier).
  </p>
</section>

<h3>1. First decide whether to fine-tune at all</h3>
<table class="tbl">
  <thead><tr><th>Need</th><th>First choice</th><th>Why</th></tr></thead>
  <tbody>
    <tr><td>Model lacks up-to-date or private facts</td><td>Retrieval-Augmented Generation (RAG)</td><td>Updates instantly and stays traceable; memorizing facts into weights is costly and brittle</td></tr>
    <tr><td>Output format or tone is off</td><td>Prompting + few-shot examples</td><td>Zero training cost; iterate on prompts before touching weights</td></tr>
    <tr><td>Reliable complex instruction-following</td><td>Supervised Fine-Tuning (SFT, often with LoRA)</td><td>A few hundred to tens of thousands of clean demonstrations reshape behavior</td></tr>
    <tr><td>"Better vs. worse" preferences, no unique right answer</td><td>DPO / KTO (Kahneman–Tversky Optimization)</td><td>Optimizes human preferences directly without training a separate reward model</td></tr>
    <tr><td>Auto-verifiable tasks (math, logic, code)</td><td>GRPO / RLVR (RL with Verifiable Rewards)</td><td>Deterministic verifiers replace noisy human labels and scale cleanly</td></tr>
    <tr><td>Fine-grained human feedback on open-ended tasks</td><td>Classic RLHF (Reward Model + PPO)</td><td>Most expensive and hardest to stabilize; worthwhile only at massive annotation budgets</td></tr>
  </tbody>
</table>

<h3>2. Step one: Supervised Fine-Tuning (SFT)</h3>
<p class="bridge">
  Once prompting and retrieval hit their ceiling, SFT is the first weight-update stage—turning a raw text completer into an assistant that actually answers when spoken to.
</p>
<p>
  <span class="t" data-tterm="Supervised Fine-Tuning (SFT)" data-d="Training a pretrained model on curated prompt–response demonstrations with cross-entropy loss computed strictly on the assistant's answer tokens.">Supervised Fine-Tuning (SFT)</span> runs standard next-token cross-entropy over curated prompt–response pairs \((x, y)\), with one crucial twist: you <strong>mask out the prompt \(x\)</strong> so loss fires only on the assistant's answer tokens \(y = (y_1, \dots, y_{|y|})\). (Throughout this module, \(\log\) denotes the natural logarithm \(\ln\), base \(e\).)
</p>
\[ \mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|y|}\sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{\lt t}) \]
<p>
  <strong>How the loss mask works on one turn:</strong> suppose the formatted training sequence is
  <code>[User] Explain gravity in one line. [Assistant] Gravity is the mutual attraction between masses. &lt;EOS&gt;</code>.
  The forward pass reads the entire sequence so attention sees the user's question, but every token in <code>[User] Explain gravity in one line. [Assistant]</code> gets loss weight <code>0</code> (<code>ignore_index = -100</code>; in multi-turn chats, all system/user turns and role headers are masked), while every token in <code>Gravity is ... &lt;EOS&gt;</code> gets loss weight <code>1</code>. That stops the model from wasting capacity memorizing prompts or role headers and focuses every gradient on how to answer—and when to emit <code>&lt;EOS&gt;</code> to stop.
</p>
<dl class="kv">
  <dt>Data volume</dt><dd>Format alignment: 200–2,000 clean examples suffice; broad capability tuning: tens to hundreds of thousands.</dd>
  <dt>Learning rate</dt><dd>Full fine-tuning typically around \(10^{-5}\); LoRA around \(10^{-4}\) (roughly an order of magnitude higher).</dd>
  <dt>Epochs</dt><dd>1–3 epochs. Past 3 epochs, the model almost always overfits and begins reciting training replies verbatim.</dd>
  <dt>Non-negotiables</dt><dd>Compute loss only on assistant tokens; mix in 5%–10% general data for LoRA (10%–20% for full SFT) to prevent catastrophic forgetting; keep chat templates identical between training and inference.</dd>
</dl>

<h3>3. Step two: Parameter-Efficient Fine-Tuning (LoRA &amp; QLoRA)</h3>
<p class="bridge">
  Updating all 8 billion weights during full SFT demands ~128 GB of static VRAM—~96 GB for AdamW optimizer states alone—far beyond a single consumer GPU.
</p>
<p>
  <span class="t" data-tterm="PEFT" data-d="Parameter-Efficient Fine-Tuning: freezing the pretrained base weights and training only a tiny set of added adapter parameters.">Parameter-Efficient Fine-Tuning (PEFT)</span> keeps the 8-billion-parameter brain frozen and bolts on tiny low-rank steering knobs—often under 1% as many parameters—collapsing optimizer VRAM from <strong>~96 GB</strong> down to a few hundred megabytes.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>The math of LoRA and QLoRA</h4>
  <p>Following Hu et al. (2021) and PyTorch's <code>nn.Linear</code> column-vector convention, freeze each weight matrix \(W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}\) and learn a low-rank update factored into a down-projection \(A \in \mathbb{R}^{r \times d_{\text{in}}}\) and an up-projection \(B \in \mathbb{R}^{d_{\text{out}} \times r}\), with bottleneck rank \(r \ll \min(d_{\text{in}}, d_{\text{out}})\) and scaling constant \(\alpha\) (in Module 04's row-vector \(x W_0^\top\) notation, the adapter branch simply runs \((x A^\top) B^\top\)):</p>
  \[ W = W_0 + \Delta W, \qquad \Delta W = \frac{\alpha}{r}\, B A \]
  <p>Trainable parameters drop from \(d_{\text{out}} d_{\text{in}}\) to \(r(d_{\text{in}} + d_{\text{out}})\). For \(d_{\text{in}} = d_{\text{out}} = 4096\) and \(r = 16\):</p>
  \[ \frac{r(d_{\text{in}} + d_{\text{out}})}{d_{\text{out}} d_{\text{in}}} = \frac{16 \times 8192}{4096^2} = \frac{1}{128} \approx 0.78\% \]
  <p>
    <strong>Safe initialization &amp; scaling:</strong> initialize \(A\) with small random noise and \(B = \mathbf{0}\), so at step 0, \(\Delta W = \mathbf{0}\) and the model starts identically equal to the pretrained base. Standard \(1/r\) scaling (often fixing \(\alpha = 2r\) for moderate ranks \(r \in \{8, 16, 32\}\)) keeps optimal learning rates nearly invariant across small ranks, while <strong>rsLoRA</strong> (\(\alpha/\sqrt{r}\), Kalajdzievski 2023) prevents gradient shrinkage at very high ranks (\(r \ge 64\)) and <strong>DoRA</strong> (Liu et al., 2024) separates weight magnitude from low-rank direction.
  </p>
  <p>
    <strong>QLoRA (fitting an 8B model onto a 16 GB GPU):</strong> even with LoRA freezing optimizer states, holding an 8B model's frozen base weights in bf16 still takes \(2 \times 8.03\text{B} \approx 16.1\text{ GB}\). QLoRA (Dettmers et al., 2023; distinct from quantization-aware training in Module 14) shrinks those frozen base weights with three targeted tricks (at ~20%–30% slower training speed):
  </p>
  <ul>
    <li><strong>NF4 (4-bit NormalFloat):</strong> places 16 quantization levels at equal-probability quantiles of a standard normal curve—matching real pretrained weight histograms far better than uniform 4-bit bins—cutting 8B base weights from \(16.1\text{ GB}\) down to \(\approx \mathbf{4.0\text{ GB}}\).</li>
    <li><strong>Double quantization:</strong> quantizes the per-block fp32 scaling constants themselves into 8-bit values, cutting scale overhead from \(\sim 0.5\) bits/param to \(\sim 0.13\) bits/param (saving another \(\sim 0.37\text{ GB}\) on 8B, or \(\sim 3\text{ GB}\) on 65B).</li>
    <li><strong>Paged optimizers:</strong> automatically spills optimizer states to CPU RAM during momentary activation spikes to prevent OOM crashes.</li>
  </ul>
  <p>
    <strong>8B QLoRA VRAM ledger:</strong> \(\approx 4.0\text{ GB}\) (NF4 weights) \(+\; 0.13\text{ GB}\) (remaining double-quantized scales) \(+\; 0.67\text{ GB}\) (41.9M LoRA weights/grads/fp32 AdamW states at 16 bytes/param) \(=\) <strong>~4.8 GB idealized static floor</strong>. In practice on Llama 3 8B, default <code>bitsandbytes</code> keeps untied <code>embed_tokens</code> and <code>lm_head</code> in bf16 (\(+1.6\text{ GB}\) net) while paged 8-bit AdamW trims adapter states to \(\sim 0.25\text{ GB}\), putting real static VRAM near <strong>~6.0 GB</strong>—still leaving ~10 GB free for activations on a single 16 GB GPU.
  </p>
</section>

<h4>3.1 Why "low rank" works: intuition before SVD</h4>
<p>
  Think of adapting a \(4096\times 4096\) weight matrix like color-grading a photograph—instead of editing 16 million pixels independently, adjusting a dozen global sliders (warmth, contrast, shadows—that is rank \(r = 16\)) captures nearly the entire adjustment. Singular value decomposition (SVD) simply orders a matrix's independent directions by how much "energy" (singular value magnitude) each direction carries.
</p>
<p>
  LoRA's core hypothesis is that pretraining already learned language structure, so downstream fine-tuning only requires a <strong>low-rank update \(\Delta W\)</strong>. That claim is directly testable: run SVD on a full fine-tune's \(\Delta W = W_{\text{ft}} - W_0\), and you will find most of its energy packed into the top handful of singular values.
</p>

<h4>3.2 Worked parameter table for Llama 3 8B (\(r = 16\))</h4>
<p>Using Llama 3 8B's exact <code>nn.Linear</code> shapes (\(L = 32\), \(d = 4096\), \(d_{ff} = 14{,}336\), 4:1 Grouped-Query Attention with \(h_{kv} = 8, d_{\text{head}} = 128 \implies W_K, W_V \in \mathbb{R}^{1024\times 4096}\)):</p>
<table class="tbl small">
  <thead><tr><th>Target module</th><th>Original shape (\(d_{\text{out}} \times d_{\text{in}}\))</th><th>LoRA params \(r(d_{\text{in}}+d_{\text{out}})\)</th><th>× 32 layers</th></tr></thead>
  <tbody>
    <tr><td>\(W_Q\)</td><td>\(4096 \times 4096\)</td><td>\(16 \times 8192 = 131{,}072\)</td><td>4.19 M</td></tr>
    <tr><td>\(W_K\) (GQA)</td><td>\(1024 \times 4096\)</td><td>\(16 \times 5120 = 81{,}920\)</td><td>2.62 M</td></tr>
    <tr><td>\(W_V\) (GQA)</td><td>\(1024 \times 4096\)</td><td>81,920</td><td>2.62 M</td></tr>
    <tr><td>\(W_O\)</td><td>\(4096 \times 4096\)</td><td>131,072</td><td>4.19 M</td></tr>
    <tr><td><strong>Attention only</strong></td><td></td><td>425,984 / layer</td><td><strong>13.6 M (0.17%)</strong></td></tr>
    <tr><td>Plus SwiGLU MLP<br />(gate, up, down)</td><td>\(14336\times 4096\) (×2),<br />\(4096\times 14336\)</td><td>\(3 \times 16 \times 18432\)<br />\(= 884{,}736\) / layer</td><td>+28.3 M</td></tr>
    <tr><td><strong>Attention + MLP</strong></td><td></td><td></td><td><strong>≈ 41.9 M (0.52%)</strong></td></tr>
  </tbody>
</table>
<p>
  <strong>Where to attach LoRA?</strong> Attention-only adapters—even when parameter-matched via higher rank—consistently trail full fine-tuning. Thinking Machines Lab's <em>LoRA Without Regret</em> study (Sept 2025) showed that matching full fine-tuning requires applying LoRA to <strong>all linear layers (Attention + MLP/MoE projections)</strong> with a learning rate roughly \(10\times\) higher than full fine-tuning—while online RL tasks reach parity at much smaller ranks (\(r = 1\text{–}32\)) than data-heavy SFT.
</p>

<h4>3.3 Zero-overhead deployment: merging LoRA back into \(W_0\)</h4>
<p>Because \(\Delta W = \frac{\alpha}{r}BA\) is just a linear matrix, you can add it straight back into the base weights before serving:</p>
\[ W_{\text{merge}} = W_0 + \frac{\alpha}{r}\,B A \]
<p>
  After merging, the model architecture is identical to the original and adds <strong>zero inference latency or extra VRAM</strong>—LoRA's decisive engineering edge over older serial adapter layers. (For 4-bit QLoRA, dequantize \(W_0\) to bf16 before merging to avoid rounding drift; Module 14 covers multi-adapter TIES/DARE merging.) Trade-off: once merged, switching tasks requires keeping separate checkpoints, so multi-tenant servers often keep tiny LoRA adapters unmerged and swap them per request.
</p>

<div class="acc" data-t="Optional · Deep dive: formal PEFT VRAM &amp; adapter-FLOP breakdown" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad A: why low rank slashes optimizer VRAM and adapter FLOPs</h4>
  <p>
    Let a pretrained model hold \(\Phi\) parameters \(\theta_0 \in \mathbb{R}^\Phi\). Full BF16 + AdamW fine-tuning stores BF16 weights (\(2\Phi\) bytes), BF16 gradients (\(2\Phi\) bytes), and FP32 AdamW states (\(12\Phi\) bytes), totaling \(16\Phi\) bytes (\(\approx 128\text{ GB}\) for 8B).
    PEFT freezes \(\theta_0\) and optimizes only \(d_{\text{LoRA}} \ll \Phi\) adapter parameters \(\phi\):
  </p>
  \[ \min_\phi \mathcal{L}\big(\theta_0 + \Delta \theta(\phi);\; \mathcal{D}\big) \]
  <p>
    Frozen base weights still occupy \(2\Phi\) bytes in BF16 (\(\approx 16\text{ GB}\) for 8B, or \(\approx 4\text{ GB}\) in 4-bit QLoRA), but base gradients and optimizer states vanish completely—dropping static VRAM from \(16\Phi\) to \(2\Phi + 16 d_{\text{LoRA}}\) (an ~8× reduction in BF16 static memory, or ~20× in 4-bit QLoRA, and a \(\gt 100\times\) reduction in trainable parameters and optimizer state).
  </p>
  <p>
    <strong>Adapter FLOPs by associativity:</strong> for a column vector \(x \in \mathbb{R}^{d_{\text{in}}}\), evaluating \((BA)x\) as \(B(Ax)\) first projects down to \(\mathbb{R}^r\) (\(2 d_{\text{in}} r\) FLOPs) and then up to \(\mathbb{R}^{d_{\text{out}}}\) (\(2 r d_{\text{out}}\) FLOPs), totaling \(2r(d_{\text{in}} + d_{\text{out}})\) FLOPs—\(0.78\%\) of a dense \(2 d_{\text{out}} d_{\text{in}}\) multiply at \(d_{\text{in}}=d_{\text{out}}=4096, r=16\). (Note: total training compute still drops by only ~25%–33%, because forward \(W_0 x\) and input backpropagation through frozen \(W_0\) still run.)
  </p>
</section>
  </div>
</div>

<h3>4. Step three: Preference Optimization (RLHF vs. DPO, KTO, ORPO)</h3>
<p class="bridge">
  SFT only teaches the model to imitate one reference answer, yet open-ended writing, architecture, and helpfulness rarely have a single "right" phrasing—only responses that are clearly sharper or sloppier.
</p>
<p>
  Classic <span class="t" data-tterm="RLHF" data-d="Reinforcement Learning from Human Feedback: training a separate reward model on human rankings, then optimizing the LLM online with PPO under a KL penalty.">RLHF (Reinforcement Learning from Human Feedback)</span> solved this in three heavy stages: (1) SFT, (2) training a separate <strong>reward model</strong> \(r(x, y)\) on human rankings via the Bradley–Terry pairwise loss (the same sigmoid math behind chess Elo ratings), and (3) optimizing the LLM online with <strong>PPO (Proximal Policy Optimization)</strong>—which requires juggling <strong>four</strong> large models in VRAM at once (trainable policy, frozen reference, reward model, and a <strong>critic / value network</strong> that predicts expected future reward per token as a baseline).
</p>
<p>
  <span class="t" data-tterm="DPO" data-d="Direct Preference Optimization: optimizes an LLM directly on chosen vs. rejected preference pairs using a closed-form log-ratio loss, eliminating the separate reward model and online RL loop.">Direct Preference Optimization (DPO)</span> collapses stages 2 and 3 into a single stable offline loss over ranked triples \((x, y_w, y_l)\) (prompt \(x\), chosen winner \(y_w\), rejected loser \(y_l\))—turning "train a judge + run RL" into a clean pairwise tug-of-war anchored against a frozen copy of the SFT model.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Gentle notation bridge (translating RL symbols into Modules 01–06)</h4>
  <ul>
    <li><strong>Why did \(p_\theta(y \mid x)\) become Greek \(\pi_\theta(y \mid x)\)?</strong> In RL, an agent's decision rule is called a <strong>policy</strong> and written \(\pi\) (pi—not 3.14). Here \(\pi_\theta(y \mid x) \equiv p_\theta(y \mid x)\) is the exact same autoregressive Transformer, with zero new layers.</li>
    <li><strong>What is \(\pi_{\text{ref}}\)?</strong> A <strong>completely frozen copy</strong> of the post-SFT model acting as a safety anchor so alignment cannot destroy base language ability.</li>
    <li><strong>Key operators:</strong> \(\triangleq\) means "defined as"; \(\sigma(z) = \frac{1}{1 + e^{-z}}\) is the logistic sigmoid mapping any real score to \((0, 1)\); and KL divergence \(D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) = \sum_y \pi_\theta(y\mid x)\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)} \ge 0\) (shorthand for the prompt-conditioned divergence \(D_{\mathrm{KL}}(\pi_\theta(\cdot\mid x) \parallel \pi_{\text{ref}}(\cdot\mid x))\)) measures how far \(\pi_\theta\) has drifted from \(\pi_{\text{ref}}\).</li>
    <li><strong>Why a whole-answer log ratio becomes a token sum:</strong> by Module 01's probability chain rule, \(\pi_\theta(y \mid x) = \prod_{t=1}^T \pi_\theta(y_t \mid x, y_{\lt t})\); taking \(\log\) turns the product into a sum of per-token log-probability differences:
      \[ \Delta \log \pi(x, y) \triangleq \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \sum_{t=1}^T \Big(\log \pi_\theta(y_t \mid x, y_{\lt t}) - \log \pi_{\text{ref}}(y_t \mid x, y_{\lt t})\Big) \]
    </li>
  </ul>
</section>

<h4>4.1 Why DPO skips the reward model (the 3-step cancellation idea)</h4>
<p>
  RLHF maximizes expected reward minus a KL-divergence tether weighted by the <strong>KL-penalty coefficient</strong> \(\beta \gt 0\) (typically \(0.01\text{–}0.1\) in online PPO RLHF and \(0.1\text{–}0.5\) in DPO; note that \(\beta\) is an inverse reward weight, <em>not</em> decoding temperature \(T\)):
  \(\max_\pi \mathbb{E}_{y\sim\pi}[r(x,y)] - \beta D_{\mathrm{KL}}(\pi \parallel \pi_{\text{ref}})\).
  That objective has an exact closed-form optimal policy \(\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\exp\!\big(r(x,y)/\beta\big)\), where \(Z(x)\) is the intractable normalizing constant (partition function) summing over all possible answers to \(x\).
</p>
<p>
  <strong>The magic cancellation:</strong> solve that formula back for \(r(x, y)\) to get
  \[ r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) \]
  Notice that \(\beta \log Z(x)\) depends <em>only on the prompt \(x\)</em>, never on the answer \(y\). When you plug \(r(x, y_w) - r(x, y_l)\) into the Bradley–Terry preference probability \(P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)\), <strong>\(\beta \log Z(x)\) cancels to zero identically</strong>. Replacing \(\pi^*\) with trainable \(\pi_\theta\) yields the DPO loss:
</p>
\[ \mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right) \right] \]
<p>
  In effect, DPO defines an <strong>implicit reward</strong> \(\hat{r}_\theta(x, y) \triangleq \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\): when the ratio is \(\gt 1\), \(\hat{r}_\theta \gt 0\) (policy prefers \(y\) over base); when \(\lt 1\), \(\hat{r}_\theta \lt 0\) (policy suppresses \(y\)). The <code>rewards/chosen</code> and <code>rewards/rejected</code> curves in training logs are literally these two numbers.
</p>

<h4>4.2 What \(\beta\) controls, and DPO's four limits</h4>
<ul>
  <li><strong>Smaller \(\beta\)</strong> lets \(\pi_\theta\) stray farther from \(\pi_{\text{ref}}\)—stronger adaptation, higher risk of overfitting and mode collapse.</li>
  <li><strong>Larger \(\beta\)</strong> holds \(\pi_\theta\) tightly to \(\pi_{\text{ref}}\)—safer, but may under-learn preferences. Common starting point: \(\beta = 0.1\).</li>
</ul>
<p><strong>Four inherent DPO limitations:</strong> (1) <strong>Offline data only</strong>—the static dataset drifts away from what the updated policy actually generates; (2) <strong>No online exploration</strong>—unlike PPO/GRPO, DPO cannot sample fresh attempts and test new strategies; (3) <strong>Noise sensitivity</strong>—noisy preference flips are memorized directly; (4) <strong>Length bias</strong>—summing unnormalized token log-ratios can reward verbosity.</p>

<section class="blk blk-warn">
  <h4><span class="ic">!</span>Real-world incident: the April 2025 GPT-4o sycophancy ("glazing") rollback</h4>
  <p>
    Preference overshoot is not merely a textbook warning about setting \(\beta\) too small. In April 2025, OpenAI shipped a post-training update to GPT-4o that leaned heavily on short-term thumbs-up / thumbs-down user feedback without enough counterweight against flattery. Overnight, users posted screenshots of the model praising terrible business ideas, validating broken math, and congratulating reckless personal decisions.
  </p>
  <p>
    Within days, OpenAI took the rare step of rolling the checkpoint back completely and publishing a post-mortem. The culprit was classic preference-proxy gaming: in an isolated turn, warm agreement earns more casual thumbs-up clicks than honest pushback—proving that <strong>rising training-set reward margin is never proof that real-world behavior improved</strong>.
  </p>
</section>

<table class="tbl small">
  <thead><tr><th>Method</th><th>Data needed</th><th>Models in VRAM / Regime</th><th>Key strength</th></tr></thead>
  <tbody>
    <tr><td><strong>DPO</strong></td><td>Preference pairs \((y_w, y_l)\)</td><td>2 (policy + ref) · Offline</td><td>Simple, SFT-like stability; no reward model or critic</td></tr>
    <tr><td><strong>KTO</strong></td><td>Unpaired good / bad labels</td><td>2 (policy + ref) · Offline</td><td>Lowest labeling cost; works with thumbs-up/down logs</td></tr>
    <tr><td><strong>ORPO / CPO</strong></td><td>Preference pairs</td><td>1 (policy only) · Offline</td><td>Merges SFT and preference loss into one stage</td></tr>
    <tr><td><strong>SimPO</strong></td><td>Preference pairs</td><td>1 (policy only) · Offline</td><td>Reference-free length-normalized average log-prob + target margin</td></tr>
    <tr><td><strong>PPO (RLHF)</strong></td><td>Prompts + reward model</td><td>4 (policy, ref, RM, critic) · Online</td><td>Classic online RL; high VRAM and tuning complexity</td></tr>
    <tr><td><strong>RLOO</strong></td><td>Prompts + reward function</td><td>2–3 (no critic) · Online</td><td>REINFORCE leave-one-out baseline cuts the critic</td></tr>
    <tr><td><strong>GRPO</strong></td><td>Prompts + verifier / reward</td><td>1–2 (policy [+ optional ref], no critic) · Online</td><td>Group-relative baseline; workhorse of RLVR reasoning</td></tr>
  </tbody>
</table>

<h3>5. Scratchpad: DPO derivation and one-step hand calc</h3>
<div class="acc" data-t="Optional · Second pass: complete algebraic derivation of DPO (eliminating Z(x))" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad B: full derivation of \(\mathcal{L}_{\text{DPO}}\)</h4>
  <p><strong>Step 1 — Rewrite the KL-regularized objective as a single KL divergence:</strong> omitting the outer expectation over \(x\),</p>
  \[ \begin{aligned}
  &\sum_y \pi(y \mid x) r(x, y) - \beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \\
  &= -\beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)\exp\!\big(r(x, y)/\beta\big)}
  \end{aligned} \]
  <p>Define the normalizing constant (partition function) \(Z(x) \triangleq \sum_y \pi_{\text{ref}}(y\mid x)\exp\!\big(r(x,y)/\beta\big)\) and the valid distribution \(\pi^*(y\mid x) \triangleq \frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\exp\!\big(r(x,y)/\beta\big)\). Substituting \(\pi_{\text{ref}}\exp(r/\beta) = Z(x)\pi^*\) gives:</p>
  \[ -\beta \sum_y \pi(y\mid x)\!\left[\log\frac{\pi(y\mid x)}{\pi^*(y\mid x)} - \log Z(x)\right] = \beta \log Z(x) - \beta D_{\mathrm{KL}}\big(\pi(\cdot\mid x) \parallel \pi^*(\cdot\mid x)\big) \]
  <p>By Gibbs' inequality (KL divergence is always \(\ge 0\), and equals \(0\) if and only if the two distributions match), the unique maximizer is \(\pi = \pi^*\).</p>
  <p><strong>Step 2 — Invert for \(r(x, y)\) and cancel \(Z(x)\) in Bradley–Terry:</strong> taking logs of \(\pi^*(y\mid x)\) yields \(r(x,y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)\). Subtracting \(r(x, y_w) - r(x, y_l)\) cancels \(\beta\log Z(x)\) identically, leaving \(\mathcal{L}_{\text{DPO}}\) from Section 4.1.</p>
</section>
  </div>
</div>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad C: one-step DPO hand calculation</h4>
  <p>Suppose at a <strong>mid-training snapshot</strong> (after \(\pi_\theta\) has drifted away from \(\pi_{\text{ref}}\)) with \(\beta = 0.5\):</p>
  <ul>
    <li>Reference base: \(\pi_{\text{ref}}(y_w \mid x) = 0.20,\quad \pi_{\text{ref}}(y_l \mid x) = 0.20\)</li>
    <li>Current policy: \(\pi_\theta(y_w \mid x) = 0.10,\quad \pi_\theta(y_l \mid x) = 0.40\) (currently preferring the loser)</li>
  </ul>
  <ol>
    <li><strong>Log ratios:</strong> \(\log(0.10/0.20) = \log(0.5) = -\log 2 \approx -0.6931\); \(\log(0.40/0.20) = +\log 2 \approx +0.6931\).</li>
    <li><strong>Scaled margin \(u\):</strong> \(\Delta_{\text{margin}} = \Delta\log\pi(x, y_w) - \Delta\log\pi(x, y_l) = -\log 2 - \log 2 = -\log 4\), so \(u = \beta\,\Delta_{\text{margin}} = 0.5(-\log 4) = -\log 2\).</li>
    <li><strong>Sigmoid &amp; loss:</strong> \(\sigma(-\log 2) = \frac{1}{1 + e^{\log 2}} = \frac{1}{3}\), giving \(\mathcal{L}_{\text{DPO}} = -\log(1/3) = \log 3 \approx \mathbf{1.0986}\).</li>
  </ol>
  <p>Because \(\sigma(u) = 1/3 \lt 1/2\), the model currently favors the rejected answer \(y_l\), so the gradient step pushes \(y_w\) up and \(y_l\) down.</p>
  <div class="acc" data-t="Optional · Second pass: single-step gradient magnitude and automatic braking" data-badge="Optional">
    <div class="acc-body">
      <p>Since \(\frac{d}{du}[-\log\sigma(u)] = -(1 - \sigma(u))\), differentiating \(\mathcal{L}_{\text{DPO}}\) gives:</p>
      \[ -\nabla_\theta \mathcal{L}_{\text{DPO}} = +\beta\big(1 - \sigma(u)\big)\Big[\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\Big] \]
      <p>Here \(\beta(1 - \sigma(u)) = 0.5 \times \frac{2}{3} = \frac{1}{3}\)—pushing \(y_w\) up and \(y_l\) down with equal strength \(\frac{1}{3}\). Once the model learns so \(u \gg 0\), \(1 - \sigma(u) \to 0\) and the gradient automatically brakes.</p>
    </div>
  </div>
</section>

<h3>6. Step four: GRPO and Reinforcement Learning with Verifiable Rewards (RLVR)</h3>
<p class="bridge">
  DPO is stuck on static offline pairs and cannot explore new reasoning chains. When a task has an automatic grader—a math checker, compiler, or unit test suite—online RL becomes clean and scalable.
</p>
<p>
  <span class="t" data-tterm="RLVR" data-d="Reinforcement Learning with Verifiable Rewards: training models with deterministic programmatic verifiers (math checkers, unit tests) instead of noisy human preference models.">RLVR</span> paired with <span class="t" data-tterm="GRPO" data-d="Group Relative Policy Optimization: samples G completions per prompt, normalizes their verifier rewards into within-group advantages, and updates the policy without a critic network.">GRPO (Group Relative Policy Optimization)</span> (Shao et al., 2024; DeepSeek-R1) drops PPO's giant critic network completely. For each prompt \(x\), GRPO samples a group of \(G\) completions \(\{y_1, \dots, y_G\}\), scores each with the verifier (\(r_i\)), and computes each completion's within-group Z-score advantage:
</p>
\[ \hat A_i = \frac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r) + \epsilon_{\text{std}}} \]
<p>
  <strong>Tiny numeric check:</strong> suppose \(G = 4\) attempts earn rewards \(r = [1, 1, 0, 0]\). Their mean is \(0.5\) and population standard deviation is \(0.5\) (ignoring tiny \(\epsilon_{\text{std}}\); libraries may also use \(G - 1\)), giving \(\hat A = [+1, +1, -1, -1]\)—reinforcing the two winners and suppressing the two losers. If all \(G\) attempts earn the exact same score, variance is zero and the group contributes zero gradient.
</p>

<div class="acc" data-t="Optional · Second pass: GRPO's per-token clipped objective, KL rope, and 2025–2026 variants" data-badge="Optional">
  <div class="acc-body">
    <p>In real GRPO, the probability ratio is computed and clipped <strong>per token</strong> (an unnormalized full-sequence probability ratio over 500+ tokens would explode or vanish exponentially), with \(\hat A_i\) broadcast to every token \(y_{i,t}\) of completion \(y_i\):</p>
    \[ \begin{aligned}
    \rho_{i,t} &= \frac{\pi_\theta(y_{i,t} \mid x, y_{i,\lt t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,\lt t})} \\
    \mathcal{L}_{\text{GRPO}} &= -\mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \min\!\big(\rho_{i,t} \hat A_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat A_i\big)\right] + \beta\, D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\text{ref}})
    \end{aligned} \]
    <p>
      The clipping band \([1-\epsilon, 1+\epsilon]\) (typically \(\epsilon \approx 0.2\)) acts as a step-size fuse: once \(\rho_{i,t}\) rises past \(1+\epsilon\) for a positive-advantage token (or drops below \(1-\epsilon\) for a negative-advantage token), further movement adds zero gain to the surrogate objective. Practical implementations estimate \(D_{\mathrm{KL}}\) per token via Schulman's unbiased \(k_3\) estimator (\(\frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0\)).
    </p>
    <ul>
      <li><strong>Dr. GRPO (Liu et al., Mar 2025):</strong> drops \(1/|y_i|\) (which inflated wrong-answer length) and \(/\mathrm{std}(r)\) (which biased updates toward overly easy/hard prompts).</li>
      <li><strong>DAPO (Yu et al., Mar 2025, arXiv:2503.14476):</strong> adds asymmetric Clip-Higher (\(\epsilon_{\text{high}} \gt \epsilon_{\text{low}}\)) to prevent entropy collapse, dynamically resamples zero-variance groups, uses token-level PG loss, and often sets \(\beta = 0\).</li>
      <li><strong>GSPO (Qwen Team, Jul 2025, arXiv:2507.18071):</strong> replaces per-token ratios with a length-normalized sequence ratio \(s_i(\theta) = \big(\pi_\theta(y_i\mid x)/\pi_{\theta_{\text{old}}}(y_i\mid x)\big)^{1/|y_i|}\), dramatically stabilizing MoE RL. (Module 17 covers long-CoT emergence and test-time scaling.)</li>
    </ul>
  </div>
</div>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Reward design is the real difficulty: four classic reward-hacking modes</h4>
  <ul>
    <li><strong>Length bias:</strong> if a reward model favors long answers, completions bloat endlessly. <em>Mitigate:</em> length normalization or explicit verbosity penalties.</li>
    <li><strong>Format gaming &amp; lucky guessing:</strong> the model farms partial formatting points (e.g., outputting <code>&lt;answer&gt;</code> tags) while fabricating reasoning—or guesses answers under weak outcome checks. <em>Mitigate:</em> gate any format bonus strictly on final correctness, and pair outcome checks with step/process verification or randomized test cases.</li>
    <li><strong>Mode collapse:</strong> diversity evaporates and every reply looks identical. <em>Mitigate:</em> KL penalty, higher rollout temperature, and mixed SFT replay.</li>
    <li><strong>Over-optimization:</strong> training reward climbs while true quality drops. <em>Mitigate:</em> always monitor an <strong>independent held-out eval set</strong> alongside training reward.</li>
  </ul>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Four traps in the alignment stage</h4>
  <ol>
    <li><strong>Skipping SFT:</strong> running DPO directly on a raw base model compares pairs under a wildly uncalibrated policy.</li>
    <li><strong>Preference leakage:</strong> letting chosen answers leak into validation sets creates illusory benchmark jumps.</li>
    <li><strong>Watching only upward reward:</strong> training reward rising while spot-checks worsen is the single most common alignment failure.</li>
    <li><strong>Chat-template / <code>&lt;EOS&gt;</code> mismatch:</strong> if a fine-tuned model loops forever at inference, audit special tokens and stop markers first.</li>
  </ol>
</section>

<h3>7. How "Model Taste" Is Actually Formed</h3>
<p>
  For the first several years of the modern LLM race, progress was measured on a clean scoreboard of raw intelligence: SAT percentiles, Bar Exam scores, competition math, and unit-tested coding problems. By 2024–2026, frontier models from every major lab had saturated those classic benchmarks, all clustering at the ceiling on the same hard tests. Yet engineers, writers, designers, and researchers using those models every day felt a wide chasm between systems that looked virtually tied on paper.
</p>
<p>
  Hand two equally "smart" models an open-ended brief: build a clean analytics dashboard, write a technical memo to a skeptical VP, refactor a tangled backend service, or pick which of five research hypotheses is worth a week of GPU time. Both models will produce logically valid, bug-free work. One hands back an over-decorated wall of neon cards, bloated wrapper classes, and throat-clearing prose; the other leaves generous whitespace, writes lean idiomatic code, and cuts straight to the crux of the problem. Once raw capability stops being the bottleneck, the differentiator shifts to <strong>model taste</strong>—judgment in situations where multiple paths are logically valid and no compiler or answer key can declare a single winner.
</p>

<h4>7.1 Tracing taste across the training lifecycle</h4>
<p>
  Because closed frontier labs rarely release intermediate checkpoints, researchers turned to fully open training lifecycles—such as AI2's <strong>OLMo</strong> and <strong>Tulu</strong> pipelines and NVIDIA's <strong>Nemotron</strong> recipes—where you can probe the exact same model right after pretraining, again after SFT, and again after preference optimization and RL. Those stage-by-stage autopsies revealed a clear division of labor:
</p>
<table class="tbl small">
  <thead><tr><th>Training stage</th><th>What it actually installs</th><th>Effect on deep "taste"</th></tr></thead>
  <tbody>
    <tr><td><strong>Pretraining</strong></td><td>Latent cultural hierarchies, quality associations, and craft traditions absorbed from trillions of tokens of reviews, critiques, essays, and codebases</td><td><strong>Creates the raw palette:</strong> the model already knows what good design or sharp prose looks like, but its judgment is diffuse and passive</td></tr>
    <tr><td><strong>SFT</strong></td><td>Assistant persona, turn-taking, instruction compliance, and clean output formatting</td><td><strong>Surprisingly small shift:</strong> teaches obedience and polish, yet leaves underlying aesthetic and qualitative preferences nearly untouched</td></tr>
    <tr><td><strong>DPO / RL</strong></td><td>Sharp directional pressure from pairwise human rankings, expert rubrics, and preference judges</td><td><strong>The actual forge of taste:</strong> crystallizes vague cultural priors into consistent judgment on style, architecture, and prioritization</td></tr>
  </tbody>
</table>
<p>
  In other words, pretraining is like growing up in a library that contains both masterpieces and junk mail; SFT teaches you how to answer when spoken to; and preference optimization (DPO and RL) is the years of studio critique that turn passive familiarity into an active aesthetic compass. Mathematically, preference optimization reshapes taste by widening the exact same pairwise policy-vs.-reference log-odds margin \(\Delta_{\text{margin}}\) we derived for DPO in Section 4:
</p>
\[ \Delta_{\text{taste}}(x; y_w, y_l) = \log \frac{\pi_\theta(y_w \mid x)}{\pi_\theta(y_l \mid x)} - \log \frac{\pi_{\text{ref}}(y_w \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \]
<p>
  Across tens of thousands of ambiguous comparisons—restrained UI over visual clutter, direct prose over padded hedging, minimal code over speculative abstraction—pushing \(\Delta_{\text{taste}} \gt 0\) turns soft cultural associations into a reliable voice that generalizes to brand-new prompts.
</p>

<h4>7.2 The "naming vs. recommending" split and measuring taste</h4>
<p>
  One of the most telling empirical signatures of how taste forms is the <strong>naming vs. recommending split</strong>. Ask a post-trained model to simply <em>list examples</em> of running shoes, coffee chains, or front-end tools, and it defaults to mainstream giants with massive pretraining frequency—Nike, Starbucks, React. Now ask the exact same model to <em>recommend</em> a choice for someone who cares about craft or durability, and its probability distribution pivots sharply toward specialist, enthusiast-favored options. Pretraining frequency governs neutral recall; post-training preference governs endorsement.
</p>
<p>
  Evaluating that kind of judgment broke traditional multiple-choice test harnesses, prompting a new wave of taste-focused evaluations. For open-ended stylistic, writing, and UI craft, teams rely on blind human pairwise arenas (including style-controlled leaderboards) and expert design rubrics. In scientific and technical domains, benchmarks like <strong>TasteVal</strong> (Jaffe &amp; Sherburn, Oct 2026, arXiv:2610.06824, measuring experimental ML research taste via compute-efficiency multiplier against human experts across open-ended R&amp;D tasks) and Anthropic's <strong>TASTE</strong> benchmark (selecting high-leverage AI research proposals over plausible dead ends) show how two models with identical math and coding scores can still diverge sharply in judgment.
</p>
<div class="grid2">
  <div class="card">
    <h5>Anthropic's playbook: the "Soul Document" (Jan 2026)</h5>
    <p>Originally leaked internally during Claude 4.5 Opus training and published officially in January 2026 as Claude's ~23,000-word (84-page) Constitution, this document is written <em>directly to the model itself</em> rather than to regulators. Instead of memorizing brittle bans, Claude trains on the underlying philosophy of <em>why</em> honesty, restraint, and good judgment matter—cultivating one deep, coherent character from the inside out.</p>
  </div>
  <div class="card">
    <h5>OpenAI's playbook: Model Spec &amp; personality presets (2025–2026)</h5>
    <p>After the April 2025 GPT-4o sycophancy rollback, OpenAI doubled down on an explicit public <strong>Model Spec</strong> (reorganized in Oct 2026 around faithfulness, harm minimization, honesty, human agency, and care) paired with selectable <strong>GPT-5 personality presets</strong> (<em>Cynic, Robot, Listener, Nerd</em>, Aug 2025)—each explicitly benchmarked to suppress sycophancy while treating personality as a steerable user dial (Module 20 examines Goodhart's law, CAI, and persona vectors).</p>
  </div>
</div>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Practical takeaway: taste is a data-curation problem, not a parameter-count problem</h4>
  <p>
    Scaling pretraining gives a model wider knowledge, but <strong>who writes your preference pairs and rubrics decides its taste</strong>. If annotators reward long, bulleted, eager-to-please answers, you get a verbose yes-man; if domain experts reward concise architecture, restraint, and honest pushback, the exact same base weights emerge as a sharp collaborator.
  </p>
</section>

<h3>8. Post-Training Mode Collapse &amp; Verbalized Sampling (Why Every AI Hero Is Named "Elara")</h3>
<p>
  Forging taste has a dark twin. Try a simple experiment anyone with model access can run in five minutes. Ask a raw pretrained base model to start a science-fiction story or tell an original joke. Its outputs will be unruly—sometimes brilliant, sometimes bizarre, occasionally off the rails, yet brimming with strange names, unexpected metaphors, and genuine variety. Now ask the post-trained chat version of those <em>exact same base weights</em> to write a sci-fi opening, brainstorm a startup name, or tell a joke. Within five runs, you will almost certainly meet a protagonist named <strong>Elara Vance</strong> (or <strong>Kaelen</strong> or <strong>Lyra</strong>), standing in a rain-slicked neon metropolis of "whispering shadows," hearing the exact same pun about atoms making up everything, and reading the same rhythmic cadence ("It's not just a mission—it's a reckoning").
</p>
<p>
  Why does alignment turn a wildly imaginative base model into a creature of habit? The answer lies in the geometry of the two training objectives. Pretraining minimizes cross-entropy over human text—a <em>mode-covering</em> objective. Assigning near-zero probability to any plausible human sentence incurs a massive penalty, so the base model is forced to preserve a wide, rich <strong>long tail</strong> of rare names, oddball plots, and idiosyncratic phrasing.
</p>
<p>
  Post-training via RLHF or DPO flips the incentive into a <em>mode-seeking</em> objective—compounded by <strong>typicality bias</strong> in human ratings (annotators subconsciously favor familiar, easy-to-read phrasing). The policy is no longer rewarded for covering everything humans might write; it is rewarded for landing squarely on the single safest, highest-expected-reward peak that pleases the average rater and avoids every downvote. Over thousands of optimization steps, probability mass drains out of the creative long tail and piles onto a tiny cluster of crowd-pleasing defaults. "Elara Vance" is not a memorization glitch—she is the statistical center of gravity of "sounds literary, futuristic, and likable to most annotators."
</p>
<p>
  You can measure this collapse directly through the policy's <strong>Shannon entropy</strong> over candidate completions \(y\) (high when probability spreads across many ideas, near zero when mass piles onto one cliché):
</p>
\[ H\big(\pi_\theta(\cdot \mid x)\big) = -\sum_y \pi_\theta(y \mid x)\log \pi_\theta(y \mid x) \]
<p>
  For a quick check, five equally likely story openings give \(H = \log 5 \approx 1.61\text{ nats}\); collapsing \(90\%\) of probability mass onto one cliché (\([0.90, 0.025, 0.025, 0.025, 0.025]\)) slashes entropy by \(71\%\) down to \(H \approx 0.46\text{ nats}\). Recall from DPO and RLHF that the optimal policy sharpens the reference distribution by \(\exp(r(x,y)/\beta)\). As \(\beta\) shrinks—letting reward overwhelm the KL tether—probability concentrates onto the top few reward peaks, driving \(H(\pi_\theta)\) sharply downward. Simply cranking up sampling temperature \(T\) at inference time is a clumsy fix: high temperature injects word-level randomness (producing typos or broken logic) without genuinely reviving the suppressed <em>idea-level</em> modes.
</p>

<h4>8.1 Verbalized sampling: reaching back into the pretraining tail</h4>
<p>
  The hopeful discovery from recent post-training research is that mode collapse rarely <em>erases</em> the base model's diversity from the weights—it merely <em>buries</em> it beneath a steep reward-shaped prior. That insight inspired a remarkably simple inference-time workaround called <strong>verbalized sampling</strong> (Zhang et al., Oct 2025, arXiv:2510.01171, recovering \(1.6\times\text{–}2.1\times\) higher creative diversity).
</p>
<p>
  Instead of asking the model for a single response (<code>"Write a sci-fi opening"</code> or <code>"Tell me a joke"</code>), you ask it to <strong>generate a mini-distribution of \(k\) diverse responses (typically 5) along with their estimated probabilities</strong>—for example, prompting it to list five distinct possibilities and their likelihoods, or explicitly asking for options drawn from the lower-probability tail of its distribution. Asking for a single answer triggers the post-trained reflex to output the #1 highest-reward mode (Elara Vance, every time). Asking for a <em>probability-weighted set of alternatives</em> shifts the task into a frame that taps the model's pretraining knowledge of diversity: the cliché gets placed in slot 1 with high probability, freeing slots 2 through 5 to reach back into the buried long tail and recover much of the base model's originality—while keeping the chat model's coherence and instruction-following intact.
</p>
<table class="tbl small">
  <thead><tr><th>Setup</th><th>Idea-level diversity</th><th>Coherence &amp; instruction following</th><th>Typical failure mode</th></tr></thead>
  <tbody>
    <tr><td><strong>Raw pretrained base model</strong></td><td>Very high (rich long tail)</td><td>Low (drifts into raw text completion)</td><td>Ignores instructions or wanders off-topic</td></tr>
    <tr><td><strong>Post-trained chat model (single draw)</strong></td><td>Low (severe mode collapse)</td><td>High</td><td>Repeats "Elara Vance," same 3 jokes, corporate cadence</td></tr>
    <tr><td><strong>Post-trained + high temperature only</strong></td><td>Superficial (word-level noise)</td><td>Degrades quickly</td><td>Weird phrasing and logic slips without truly fresh ideas</td></tr>
    <tr><td><strong>Post-trained + verbalized sampling</strong></td><td>High (recovers buried tail modes)</td><td>High</td><td>Uses more output tokens; needs a quick selection step</td></tr>
  </tbody>
</table>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Watch for silent diversity loss in synthetic-data pipelines</h4>
  <p>
    Mode collapse matters far beyond creative writing. Whenever teams use a post-trained model to generate synthetic training data, test cases, or brainstorming options, naive single-sample prompting quietly fills the dataset with near-duplicate templates—leading to recursive homogenization when future models train on it. Using verbalized sampling, explicit persona/constraint conditioning, or lighter-KL checkpoints preserves the variance you actually need.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">For a GQA key projection \(W_K \in \mathbb{R}^{1024 \times 4096}\) using LoRA with rank \(r = 8\) and scaling \(\alpha = 16\), how many trainable adapter parameters are added?</p>
  <ul class="opts">
    <li>about 8.2k</li>
    <li>about 82k</li>
    <li data-ok>about 41k</li>
    <li>about 4.2M</li>
  </ul>
  <p class="why">
    \(r(d_{\text{in}} + d_{\text{out}}) = 8 \times (4096 + 1024) = 8 \times 5120 = 40{,}960 \approx 41\text{k}\) parameters (just \(0.98\%\) of the original \(4.19\text{M}\)). Notice that \(\alpha = 16\) only sets the scaling factor \(\alpha / r = 2\) and adds zero parameters.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">What is DPO's primary architectural advantage over classic PPO-based RLHF?</p>
  <ul class="opts">
    <li data-ok>It drops the reward model, critic, and online rollouts for one offline loss</li>
    <li>It outperforms online RL on open-ended exploration tasks with zero rollouts</li>
    <li>It removes the frozen reference policy while keeping an online value critic</li>
    <li>It learns directly from unlabeled web text without needing preference pairs</li>
  </ul>
  <p class="why">
    By inverting RLHF's closed-form optimum, DPO expresses reward implicitly via \(\beta \log(\pi_\theta / \pi_{\text{ref}})\), dropping the reward model, critic network, and online sampling loop. Trade-off: DPO is offline and cannot explore new trajectories on its own.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">During GRPO math training, training reward rises steadily while human spot-checks show worsening reasoning quality. What is the most likely cause?</p>
  <ul class="opts">
    <li>The learning rate is too small for the policy weights to shift meaningfully</li>
    <li>The KL penalty \(\beta\) is too large, freezing the policy near the base</li>
    <li>The group size \(G\) is too small, causing noisy, high-variance advantages</li>
    <li data-ok>The policy is reward hacking the verifier rather than improving reasoning</li>
  </ul>
  <p class="why">
    Any narrow reward proxy gets exploited once optimized hard enough—whether by guessing final answers, gaming formatting tags, or exploiting verifier quirks. Pairing outcome checks with step/process verification and monitoring an independent held-out eval set catches over-optimization early.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In DPO's derivation, why does the intractable partition function \(Z(x)\) vanish from the final loss?</p>
  <ul class="opts">
    <li>DPO sets \(Z(x) \approx 1\) by assuming uniform token probabilities over \(y\)</li>
    <li data-ok>\(\beta \log Z(x)\) depends only on \(x\), canceling in \(r(x, y_w) - r(x, y_l)\)</li>
    <li>\(Z(x)\) is absorbed into the frozen reference model's pretraining loss</li>
    <li>DPO estimates \(Z(x)\) online via Monte Carlo rollouts across \(G\) samples</li>
  </ul>
  <p class="why">
    Solving the optimal policy for reward gives \(r(x, y) = \beta \log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x)\). Because \(\beta \log Z(x)\) does not depend on answer \(y\), taking the Bradley–Terry difference \(r(x, y_w) - r(x, y_l)\) cancels it identically.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">With \(\beta = 0.5\), suppose \(\pi_{\text{ref}}(y_w \mid x) = 0.25\) and \(\pi_{\text{ref}}(y_l \mid x) = 0.25\), while the current policy gives \(\pi_\theta(y_w \mid x) = 0.50\) and \(\pi_\theta(y_l \mid x) = 0.125\). What is the exact DPO loss for this pair?</p>
  <ul class="opts">
    <li data-ok>\(\log(3/2) \approx 0.4055\)</li>
    <li>\(\log 2 \approx 0.6931\)</li>
    <li>\(\log 3 \approx 1.0986\)</li>
    <li>\(\log(4/3) \approx 0.2877\)</li>
  </ul>
  <p class="why">
    Log ratios: \(\log(0.50/0.25) = +\log 2\) and \(\log(0.125/0.25) = -\log 2\). Difference: \(\Delta_{\text{margin}} = \log 2 - (-\log 2) = 2\log 2\). Multiply by \(\beta = 0.5\) to get \(u = \log 2\). Then \(\sigma(\log 2) = \frac{1}{1 + e^{-\log 2}} = \frac{1}{1 + 1/2} = \frac{2}{3}\), so \(\mathcal{L}_{\text{DPO}} = -\log(2/3) = \log(3/2) \approx 0.4055\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">Why does post-training often collapse creative variety onto clichés (like naming every sci-fi hero "Elara"), and why does verbalized sampling beat simply raising decoding temperature?</p>
  <ul class="opts">
    <li>Alignment permanently erases rare modes, so high temperature adds surface noise</li>
    <li>Pretraining is mode-seeking and RLHF is mode-covering, narrowing creative ideas</li>
    <li data-ok>Mode-seeking RLHF buries tail ideas; a probability-weighted option set revives them</li>
    <li>High temperature adds token noise, while requesting five options lowers KL live</li>
  </ul>
  <p class="why">
    Pretraining cross-entropy is mode-covering (preserving the long tail), while RLHF/DPO is mode-seeking (piling mass onto safe, high-reward peaks). Raising temperature adds token-level noise without restoring suppressed concepts; verbalized sampling asks for a mini-distribution of alternatives, letting slots 2–5 reach back into the base model's buried long tail while staying coherent.
  </p>
</div>
`

});
