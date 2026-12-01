/* content-en/07-finetuning.js — Module 07: Fine-tuning and alignment */

COURSE.registerEn({

  id: "m7",

  title: "Fine-tuning & Alignment",

  tags: ["Core", "Training", "TRL", "Must do"],

  body: String.raw`
<p class="lead">
  Pretraining gives you a model that "continues text"; fine-tuning and alignment turn it into one that "obeys."
  The route has four steps in order: supervised fine-tuning, parameter-efficient fine-tuning, preference optimization, and reinforcement learning with verifiable rewards.
  This module explains each step's <strong>data shape, objective, and applicable conditions</strong>, then maps them to the concrete TRL trainers.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Beginner entry point</h4>
  <p>
    <strong>Core distinction</strong>: pretraining builds general representations and world knowledge; supervised fine-tuning (SFT) aligns instruction following and output formatting; preference alignment (DPO / PPO / GRPO) optimizes response quality and safety.
    LoRA (Low-Rank Adaptation) freezes pretrained weights \(W_0\) and trains only low-rank residual matrices \(\Delta W = BA\) (\(r \ll d\)), drastically reducing optimizer state memory.<br />
    <strong>Engineering rule</strong>: distinguish whether the gap is <em>domain knowledge</em> or <em>output behavior</em> — use retrieval (RAG) for knowledge gaps and fine-tuning for behavioral/format changes.<br />
    <strong>What you can answer afterwards</strong>: what data do SFT, DPO, and GRPO each need? Why can DPO skip the reward model?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    You want the model to output audio-analysis conclusions in a fixed format. What should you do: write a longer prompt? SFT? DPO? Or go straight to GRPO?
    Choosing wrong costs days of compute and a result that "looks better" but cannot be explained.
  </p>
</section>

<h3>1. First decide whether to fine-tune at all</h3>
<table class="tbl">
  <thead><tr><th>Need</th><th>First choice</th><th>Reason</th></tr></thead>
  <tbody>
    <tr><td>Model does not know certain facts</td><td>Retrieval (RAG)</td><td>Knowledge updates fast and is traceable; memorizing facts via fine-tuning is expensive and error-prone</td></tr>
    <tr><td>Output format / style wrong</td><td>Prompt + few-shot</td><td>Zero cost; try 20 prompt templates first</td></tr>
    <tr><td>Need to follow complex instructions reliably</td><td>SFT (optionally with LoRA)</td><td>A few hundred to tens of thousands of examples can fix it</td></tr>
    <tr><td>Have "better/worse" preferences but no standard answer</td><td>DPO / KTO</td><td>No reward model to train; use preference pairs directly</td></tr>
    <tr><td>Answers can be automatically verified (math, code)</td><td>GRPO / RLVR</td><td>Rule-based rewards replace human preference; clean and scalable signal</td></tr>
    <tr><td>Need to reproduce fine-grained human feedback</td><td>RLHF (reward model + PPO)</td><td>Most expensive and least stable; only worth it with lots of annotation</td></tr>
  </tbody>
</table>

<h3>2. Step one: supervised fine-tuning (SFT)</h3>
<p class="bridge">
  <strong>Connecting back:</strong> the decision table above already ruled out "should not fine-tune" cases.
  <strong>What this section adds:</strong> data changes from "any piece of text" to paired samples of "question + ideal answer."
  <strong>How to read it:</strong> the key is the half-sentence "loss only on the answer" — it decides whether the model learns to obey or learns to memorize questions.
</p>
<p>Data is demonstrations of "question → ideal answer." The objective is still cross-entropy, but computed only on the answer span:</p>
\[ \mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|y|}\sum_{t \in y} \log p_\theta(y_t \mid x, y_{&lt; t}) \]
<dl class="kv">
  <dt>Data volume</dt><dd>Format alignment: 200–2,000 examples suffice; capability injection: tens to hundreds of thousands</dd>
  <dt>Learning rate</dt><dd>Full fine-tuning order \(10^{-5}\); LoRA order \(10^{-4}\) (one order higher than full)</dd>
  <dt>Epochs</dt><dd>1–3 epochs. Past 3 it almost certainly starts overfitting and "reciting the training set"</dd>
  <dt>Must do</dt><dd>Compute loss only on assistant spans; mix in 5%–10% general data to prevent catastrophic forgetting; fix random seed</dd>
</dl>
<p>
  <strong>Real-world case</strong>: if you ask a raw pretrained base model like <code>Llama-3-8B-Base</code> "What is gravity?", it often refuses to answer and instead continues writing an exam sheet: "2. What is electromagnetism? 3. What is Newton's third law?" Pretraining only taught it to continue text; <strong>SFT turns a text completer into a Q&amp;A assistant</strong>, and computing loss only on the answer span ensures it learns how to reply rather than reciting prompts.
</p>
<p>TRL counterpart: <a href="https://huggingface.co/docs/trl/sft_trainer" target="_blank" rel="noopener">SFTTrainer</a>,
supports packing, loss masks, PEFT, and multi-GPU. CLI form in the <a href="https://huggingface.co/docs/trl/clis" target="_blank" rel="noopener">CLI docs</a>.</p>

<h3>3. Step two: parameter-efficient fine-tuning (LoRA / QLoRA)</h3>
<p class="bridge">
  <strong>Connecting back:</strong> SFT can change behavior, but one full update moves billions of parameters.
  <strong>What this section adds:</strong> leave the original untouched and hang two small matrices beside it — LoRA.
  <strong>How to read it:</strong> understanding the meaning of "rank" in \(\Delta \mathbf{W} = \mathbf{B}\mathbf{A}\) is enough; hyperparameters like \(\alpha/r\) can wait until you actually fine-tune a model.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>The math of LoRA</h4>
  <p>Freeze original weights \(W_0 \in \mathbb{R}^{d\times k}\) and learn only a low-rank increment:</p>
  \[ W = W_0 + \Delta W, \qquad \Delta W = \frac{\alpha}{r} A B, \qquad A \in \mathbb{R}^{d\times r},\ B \in \mathbb{R}^{r\times k},\ r \ll \min(d,k) \]
  <p>Trainable parameters drop from \(dk\) to \(r(d+k)\). With \(d=k=4096\), \(r=16\):</p>
  \[ \frac{r(d+k)}{dk} = \frac{16 \times 8192}{4096^2} \approx 0.78\% \]
  <p>
    <span class="t" data-tterm="rank r" data-d="LoRA's rank: larger means more capacity but also more overfitting, commonly 8–64.">Rank \(r\)</span> controls capacity,
    <span class="t" data-tterm="alpha" data-d="Scaling factor; actual update magnitude is alpha/r · AB; commonly 2r or 16.">\(\alpha\)</span> controls update magnitude.
    Initialize \(B=0\), so at training start \(\Delta W = 0\) — <strong>fine-tuning starts exactly from the original model</strong>, which makes LoRA especially safe.
  </p>
  <p>
    <strong>QLoRA</strong> adds 4-bit quantization of the base (NF4 + double quantization + paged optimizer),
    letting a 7B model fine-tune on a 16 GB card, at a cost of roughly 20%–30% slower training.
  </p>
  <p>
    <strong>Where to attach LoRA?</strong> Rule of thumb: cover all attention projections at minimum (Q, K, V, O);
    if results are not enough, add MLP gate/up/down. Q/V only is the cheapest configuration and often the weakest.
  </p>
</section>

<h4>3.1 Why "low rank" is enough: a testable claim</h4>
<p>
  LoRA's premise: <strong>adapting a pretrained model to a downstream task requires a low-rank weight change \(\Delta W\)</strong>.
  Intuition — pretraining already learned "how to understand language"; fine-tuning only needs small adjustments (style, format, domain vocabulary),
  which do not need \(4096\times4096\) degrees of freedom.
</p>
<p>
  This premise has a testable consequence: if you take SVD of \(\Delta W\), its energy should concentrate in a few singular values.
  The original paper supported the low-rank hypothesis with exactly this experiment. You can verify it on your own fine-tune: after training, extract \(\Delta W\), run SVD,
  and see how much energy the top 8 singular values carry. <em>That is a great "small cost, real conclusion" experiment.</em>
</p>

<h4>3.2 LoRA parameter count for an 8B model, worked out</h4>
<p>Take Llama-3-8B dimensions (\(d = 4096\), \(d_{ff} = 14336\), \(h_{kv} = 8\), \(d_{\text{head}} = 128\), 32 layers), with \(r = 16\):</p>
<table class="tbl small">
  <thead><tr><th>Target module</th><th>Original matrix shape</th><th>LoRA params \(r(d+k)\)</th><th>× 32 layers</th></tr></thead>
  <tbody>
    <tr><td>\(W_Q\)</td><td>4096 × 4096</td><td>\(16 \times 8192 = 131{,}072\)</td><td>4.19 M</td></tr>
    <tr><td>\(W_K\)</td><td>4096 × 1024 (GQA)</td><td>\(16 \times 5120 = 81{,}920\)</td><td>2.62 M</td></tr>
    <tr><td>\(W_V\)</td><td>4096 × 1024</td><td>81,920</td><td>2.62 M</td></tr>
    <tr><td>\(W_O\)</td><td>4096 × 4096</td><td>131,072</td><td>4.19 M</td></tr>
    <tr><td><strong>Attention only</strong></td><td></td><td>425,984 / layer</td><td><strong>13.6 M (0.17% of 8.03B)</strong></td></tr>
    <tr><td>Plus MLP gate / up / down</td><td>4096×14336 etc.</td><td>884,736 / layer</td><td>+28.3 M</td></tr>
    <tr><td><strong>Attention + MLP</strong></td><td></td><td></td><td><strong>≈ 41.9 M (0.52%)</strong></td></tr>
  </tbody>
</table>
<p>
  This table explains the community's rule of thumb: <strong>Q/V only is cheapest but often weakest; all attention projections is the default start;
  add MLP only if needed</strong>. Attaching MLP costs over twice the attention parameters — so add on demand, not all at once.
</p>

<h4>3.3 After training you can "merge" back into original weights</h4>
<p>Because \(\Delta W = \frac{\alpha}{r}AB\) is a deterministic matrix, it can be merged before inference:</p>
\[ W_{\text{merge}} = W_0 + \frac{\alpha}{r}\,A B \]
<p>
  After merging, model structure is identical to the original and <strong>adds no inference latency or VRAM</strong>.
  That is LoRA's biggest engineering advantage over adapters (extra layers that must travel with the model at inference).
  Price: after merging it is hard to switch back to the original base, so multi-task setups keep multiple adapters or merge on demand.
</p>
<p>
  Two often-overlooked details: <strong>(1) \(B\) initialized to 0</strong>, so \(\Delta W = 0\) at training start and the model exactly equals the original — LoRA starts safely;
  <strong>(2) \(\alpha/r\) is only scaling</strong> — it does not change parameter count but does change effective learning rate,
  so when tuning \(r\) usually scale \(\alpha\) proportionally (common practice: fix \(\alpha = 2r\)).
</p>

<p>
  <strong>Plain intuition (low rank before SVD)</strong>: think of a 4096×4096 weight update like color-grading a photo — instead of editing 16 million individual pixels independently, adjusting a dozen global sliders (warmth, contrast, shadows — that's rank \(r=16\)) captures almost the entire change. Singular value decomposition (SVD) simply sorts those dominant directions by how much energy each carries.
</p>

<div class="acc" data-t="Optional · Deep dive: formal PEFT & low-rank factorization setup and FLOPs" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad A: setup (PEFT and low-rank factorization)</h4>
  <p>
    Charles's scratchpad order: first write the degrees-of-freedom constraint of the fine-tuning parameter space, then hand-compute compression ratio and FLOPs via the low-rank factorization theorem.
    At each step write down matrix dimensions and the rank upper bound on paper.
  </p>
  <p>
    <strong>Setup 1 (parameter-efficient fine-tuning and incremental update):</strong>
    let a pretrained model have \(D\) parameters \(\theta_0 \in \mathbb{R}^D\). Full fine-tuning updates all: \(\theta = \theta_0 + \Delta \theta\),
    requiring bf16 weights (\(2D\) bytes), fp16 VRAM for \(D\) gradients (\(2D\) bytes), and AdamW optimizer state (fp32 master + first moment + second moment, \(12D\) bytes).
    PEFT freezes base parameters \(\theta_0\) and adds only tiny trainable parameters \(\phi \in \mathbb{R}^d\) with \(d \ll D\), restricting updates to a low-dimensional subspace:
  </p>
  \[ \min_\phi \mathcal{L}(\theta_0 + \Delta \theta(\phi); \mathcal{D}) \]
  <p>
    Base parameters need no gradient or optimizer-momentum VRAM, so VRAM drops from \(16D\) bytes to just the tiny amount covering \(\phi\).
  </p>
  <p>
    <strong>Setup 2 (low-rank factorization):</strong>
    let a linear layer's weight be \(W_0 \in \mathbb{R}^{d \times k}\) (usually \(d=k=4096\)). If its increment \(\Delta W \in \mathbb{R}^{d \times k}\) has rank constraint \(\mathrm{rank}(\Delta W) \le r \ll \min(d, k)\),
    the rank-factorization theorem of linear algebra says there exist narrow matrices \(A \in \mathbb{R}^{d \times r}\) (down-projection) and \(B \in \mathbb{R}^{r \times k}\) (up-projection) with:
  </p>
  \[ \Delta W = \frac{\alpha}{r} A B \]
  <p>
    <strong>Algebraic properties and FLOPs by hand:</strong>
  </p>
  <ul>
    <li>Parameter compression: original matrix has \(dk\) parameters, factorized has \(r(d+k)\). With \(d=k=4096, r=16\), parameters drop from \(16{,}777{,}216\) to \(16 \times 8192 = 131{,}072\), a fraction of:
      \[ \frac{r(d+k)}{dk} = \frac{131{,}072}{16{,}777{,}216} = \frac{1}{128} \approx 0.78\% \]
    </li>
    <li>Forward FLOPs: for input row vector \(x \in \mathbb{R}^{1 \times d}\), direct multiply \(x \Delta W\) costs \(2dk\) operations. Using associativity \(x (AB) = (xA) B\): first \(xA \in \mathbb{R}^{1 \times r}\) costs \(2dr\), then \((xA)B \in \mathbb{R}^{1 \times k}\) costs \(2rk\), total \(2r(d+k)\) — compute also drops to \(0.78\%\).</li>
    <li>Initialization conservation: set \(A \sim \mathcal{N}(0, \sigma^2)\) and \(B = 0\), so at training start \(\Delta W = \frac{\alpha}{r} (A \cdot 0) = 0\), guaranteeing initial output equals the pretrained model exactly and fine-tuning starts smoothly.</li>
  </ul>
  </section>
  </div>
</div>

<h3>4. Step three: preference optimization (DPO / KTO / ORPO)</h3>
<p class="bridge">
  <strong>Connecting back:</strong> SFT taught format, LoRA made it affordable.
  <strong>What this section adds:</strong> what to train when you want "which answer is better" rather than "the standard answer."
  <strong>How to read it:</strong> grasp DPO's core — why it skips the reward model; KTO / ORPO differences are table lookups.
</p>
<p>Data shape is the triple \((x, y_w, y_l)\): under the same question, the chosen answer (winner \(w\)) and the rejected answer (loser \(l\)).</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>First match four terms (a small intuition bridge to DPO)</h4>
  <p>
    Before the math, match DPO's four core concepts to one sentence each:
  </p>
  <ul>
    <li><strong>Supervised fine-tuning (SFT)</strong> is "learn from the standard answer": given question and ideal answer, the model imitates the probability distribution word by word;</li>
    <li><strong>Preference pair</strong> is "rank two answers": same question, one better \((y_w)\), one worse \((y_l)\), teaching what "better" means;</li>
    <li><strong>Reward</strong> is "how many points the answer gets": a scalar measuring output quality;</li>
    <li><strong>Policy update</strong> is "tweak probabilities": raise good answers' generation probability, lower bad answers'.</li>
  </ul>
  <p>
    <strong>A concrete example</strong>: ask "explain photosynthesis in one sentence." Answer A is accurate and concise (chosen \(y_w\)), answer B fabricates details (rejected \(y_l\)).
    Before training, the base gives A probability \(0.10\) and B \(0.40\) — it prefers spouting wrong nonsense.
    DPO's job is to push \(A\)'s probability up and \(B\)'s down.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Gentle notation bridge (you already learned all these symbols)</h4>
  <p>
    Opening the original DPO paper, a few unfamiliar math symbols can stop you cold. Translate them into what Chapters 1–6 taught and it is all elementary math:
  </p>
  <ul>
    <li>
      <strong>Why did the language model suddenly become Greek \(\pi_\theta\)?</strong><br>
      In Chapters 1–6 you used conditional probability \(p_\theta(y \mid x)\) for the LLM.
      In reinforcement learning (RL), scholars treat the LLM as an agent making decisions: input \(x\) is environment state, output words are actions.
      In control theory and RL literature, an agent's rule of action is called a <strong>policy</strong>, conventionally written with Greek \(\pi\) (pi — not 3.14):
      \[ \pi_\theta(y \mid x) \equiv p_\theta(y \mid x) \]
      <strong>It is exactly the same autoregressive Transformer you have in hand, with no new structure.</strong>
    </li>
    <li>
      <strong>What is the reference model \(\pi_{\text{ref}}\)?</strong><br>
      \(\text{ref}\) is short for Reference.
      It is the original base backup right after you finished SFT, <strong>completely frozen and never updated</strong>.
      It stands as a "safety anchor," reminding the training \(\pi_\theta\): you may tune output tendencies by human preference, but you must not train away the original language ability or collapse into a mode.
    </li>
    <li>
      <strong>What does \(\triangleq\) mean?</strong><br>
      \(\triangleq\) is just the universal shorthand for "defined as" in math and engineering — colloquially "let the left equal the right." Nothing deep.
    </li>
    <li>
      <strong>Why does a whole-sentence probability ratio become a per-token log sum \(\sum_{t=1}^T\)?</strong><br>
      Chapter 1 covered autoregression's <strong>chain rule of joint probability</strong>: a full sentence of \(T\) words \(y=(y_1, y_2, \dots, y_T)\) has joint probability as the product of conditional probabilities:
      \[ \pi_\theta(y \mid x) = \prod_{t=1}^T \pi_\theta(y_t \mid x, y_{&lt; t}) \]
      Elementary algebra says "log turns products into sums": \(\log(a \cdot b) = \log a + \log b\). Taking logs of both sides:
      \[ \log \pi_\theta(y \mid x) = \sum_{t=1}^T \log \pi_\theta(y_t \mid x, y_{&lt; t}) \]
      So the probability ratio \(\log \frac{\pi_\theta}{\pi_{\text{ref}}} = \log \pi_\theta - \log \pi_{\text{ref}}\) naturally becomes a sum of per-token log differences.
    </li>
  </ul>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>DPO's relative probability ratio and implicit reward (formal math)</h4>
  <p>
    Notation settled; now write the rigorous math.
    Let input question be \(x\), generated answer \(y = (y_1, y_2, \dots, y_T)\).
    The training policy is \(\pi_\theta(y \mid x)\), the frozen baseline \(\pi_{\text{ref}}(y \mid x)\).
    Their <strong>log probability ratio</strong> is defined as:
  </p>
  \[ \Delta \log \pi(x, y) \triangleq \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \sum_{t=1}^T \Big( \log \pi_\theta(y_t \mid x, y_{&lt; t}) - \log \pi_{\text{ref}}(y_t \mid x, y_{&lt; t}) \Big) \]
  <p>
    <strong>Why can this ratio act directly as a reward?</strong><br>
    Multiply by a strictly positive temperature hyperparameter \(\beta > 0\) (usually \(0.1 \sim 0.5\)) and define the model's <strong>scalar implicit reward</strong> on that answer:
  </p>
  \[ \hat{r}_\theta(x, y) \triangleq \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \]
  <p>
    <strong>How to read this reward intuitively</strong>:
  </p>
  <ul>
    <li>When \(\pi_\theta(y \mid x) > \pi_{\text{ref}}(y \mid x)\), ratio > 1, log > 0, so \(\hat{r}_\theta > 0\): the new model is <strong>more willing</strong> than the frozen base to say \(y\), automatically a <strong>positive reward</strong>;</li>
    <li>When \(\pi_\theta(y \mid x) < \pi_{\text{ref}}(y \mid x)\), ratio < 1, log < 0, so \(\hat{r}_\theta < 0\): the new model deliberately suppresses \(y\), automatically a <strong>negative penalty</strong>;</li>
    <li>KL penalty coefficient \(\beta\) controls the strength of the implicit constraint against deviating from the reference policy \(\pi_{\mathrm{ref}}\): larger \(\beta\) penalizes distribution shift more strongly.</li>
  </ul>
  <p>
    <strong>This is DPO's key insight</strong>:
    you no longer need to train and maintain a separate scoring model (reward model) — the current language model's log ratio relative to a frozen baseline is mathematically equivalent to a natural scorer.
  </p>
</section>

<div class="acc" data-t="Optional · Second pass: why DPO skips the reward model (variational closed form and partition cancellation)" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why DPO can skip the reward model</h4>
  <p>RLHF maximizes reward while constraining deviation from the reference:</p>
  \[ \max_\theta\ \mathbb{E}_{y\sim p_\theta}\big[r(x,y)\big] - \beta\, D_{\mathrm{KL}}\big(p_\theta \,\|\, p_{\text{ref}}\big) \]
  <p>This problem has a closed-form optimum:</p>
  \[ p^*(y|x) = \frac{1}{Z(x)}\, p_{\text{ref}}(y|x)\, \exp\!\Big(\frac{r(x,y)}{\beta}\Big) \]
  <p>Solve back for \(r\), substitute into Bradley–Terry preference likelihood, and the partition function \(Z(x)\) cancels exactly, giving a loss depending only on policy and reference log probabilities:</p>
  \[ \mathcal{L}_{\text{DPO}} = -\log \sigma\!\left( \beta \Big[ \log\frac{p_\theta(y_w|x)}{p_{\text{ref}}(y_w|x)} - \log\frac{p_\theta(y_l|x)}{p_{\text{ref}}(y_l|x)} \Big] \right) \]
  <p>
    In other words: <strong>DPO compresses "train a reward model + PPO" into one supervised classification</strong>.
    That is why it became mainstream — no online sampling, no reward model, training as stable as SFT.
  </p>
</section>

<h4>4.1 Three derivation steps: why the reward model "cancels out"</h4>
<p><strong>Step 1</strong>: write the KL-constrained objective (high reward but not too far from reference):</p>
\[ \max_\theta\ \mathbb{E}_{y\sim p_\theta}\big[r(x,y)\big] - \beta\, D_{\mathrm{KL}}\big(p_\theta \,\|\, p_{\text{ref}}\big) \]
<p>
  This objective has a <strong>closed-form optimum</strong> (a standard variational / Boltzmann-distribution result):
  \(p^*(y|x) \propto p_{\text{ref}}(y|x)\,e^{r(x,y)/\beta}\), written with partition function \(Z(x)\):
</p>
\[ p^*(y|x) = \frac{1}{Z(x)}\,p_{\text{ref}}(y|x)\,\exp\!\Big(\frac{r(x,y)}{\beta}\Big) \]
<p>
  <strong>Step 2</strong>: solve the above back for the reward. This gives a useful perspective —
  reward can be expressed as the log probability ratio of policy to reference:
</p>
\[ r(x,y) = \beta\,\log\frac{p^*(y|x)}{p_{\text{ref}}(y|x)} + \beta\,\log Z(x) \]
<p>
  The second term \(\beta\log Z(x)\) <strong>depends only on input \(x\), not answer \(y\)</strong>.
  <strong>Step 3</strong>: substitute into the Bradley–Terry preference model
  \(P(y_w \succ y_l) = \sigma\big(r(x,y_w) - r(x,y_l)\big)\) — when the two answers are subtracted,
  that \(x\)-only term <strong>cancels exactly</strong>, leaving a loss with only policy and reference log probabilities (the \(\mathcal{L}_{\text{DPO}}\) above).
</p>
<p>
  <strong>That is the precise answer to "what does DPO save"</strong>: it saves the <em>explicit</em> reward model and online sampling,
  at the price of defining reward <em>implicitly</em> as
  \(\hat r(x,y) = \beta\log\frac{p_\theta(y|x)}{p_{\text{ref}}(y|x)} + \text{const}\).
  The <code>rewards/chosen</code> and <code>rewards/rejected</code> you see in logs are exactly those two quantities.
</p>
  </div>
</div>

<h4>4.2 What \(\beta\) controls, and DPO's inherent limits</h4>
<ul>
  <li><strong>Smaller \(\beta\)</strong>: policy may stray further from reference, optimization is more aggressive, easy to overfit preference data and lose diversity.</li>
  <li><strong>Larger \(\beta\)</strong>: closer to reference, conservative changes, may fail to learn.</li>
  <li>Common start \(\beta = 0.1\). How to judge overshoot: see whether the chosen/rejected reward gap keeps widening,
      while checking whether an <strong>independent eval set</strong> worsens — training logs alone always look "better and better."</li>
</ul>
<p><strong>Three inherent DPO limitations</strong> (common interview question):</p>
<ol>
  <li><strong>Offline data only</strong>: it optimizes "the chosen answers in this dataset," but what you really want is "better ones among the model's own samples." Data distribution drifts from policy distribution.</li>
  <li><strong>No exploration</strong>: PPO/GRPO keep sampling new answers and learning from reward; DPO just fits fixed preference pairs.</li>
  <li><strong>Sensitive to data quality</strong>: annotation noise in preference pairs is learned directly as "this is good."</li>
</ol>
<p>So the practical order is usually: <strong>align behavior with SFT first → use DPO if you have preference pairs → switch to GRPO if answers are auto-verifiable (math, code).</strong></p>
<table class="tbl small">
  <thead><tr><th>Method</th><th>Data needed</th><th>Key point</th><th>TRL docs</th></tr></thead>
  <tbody>
    <tr><td><strong>DPO</strong></td><td>Preference pairs (chosen, rejected)</td><td>Simple and stable; \(\beta\) controls deviation from reference (often 0.1)</td><td><a href="https://huggingface.co/docs/trl/dpo_trainer" target="_blank" rel="noopener">dpo_trainer</a></td></tr>
    <tr><td><strong>KTO</strong></td><td>Only good/bad binary labels, no pairing needed</td><td>Lowest data-collection cost; suits industry</td><td><a href="https://huggingface.co/docs/trl/kto_trainer" target="_blank" rel="noopener">kto_trainer</a></td></tr>
    <tr><td><strong>ORPO / CPO</strong></td><td>Preference pairs</td><td>Merge SFT and preference optimization into one training, saving a stage</td><td>see <a href="https://huggingface.co/docs/trl/paper_index" target="_blank" rel="noopener">paper_index</a></td></tr>
    <tr><td><strong>RLOO</strong></td><td>Only prompt + reward function</td><td>REINFORCE leave-one-out baseline, one less model than PPO (no critic)</td><td><a href="https://huggingface.co/docs/trl/rloo_trainer" target="_blank" rel="noopener">rloo_trainer</a></td></tr>
    <tr><td><strong>PPO</strong></td><td>Reward model or rule reward</td><td>Most classic and hardest to tune; needs critic, value clipping, KL penalty</td><td><a href="https://huggingface.co/docs/trl/paper_index" target="_blank" rel="noopener">paper_index</a></td></tr>
    <tr><td><strong>GRPO</strong></td><td>Only prompt + reward function</td><td>Within-group relative advantage replaces critic, suited to verifiable tasks</td><td><a href="https://huggingface.co/docs/trl/grpo_trainer" target="_blank" rel="noopener">grpo_trainer</a></td></tr>
    <tr><td>Reward model</td><td>Preference pairs</td><td>Provides scorer for PPO/GRPO</td><td><a href="https://huggingface.co/docs/trl/reward_trainer" target="_blank" rel="noopener">reward_trainer</a></td></tr>
    <tr><td>Distillation</td><td>Teacher model's outputs</td><td>Move large-model capability into small model</td><td><a href="https://huggingface.co/docs/trl/distillation_trainer" target="_blank" rel="noopener">distillation_trainer</a></td></tr>
  </tbody>
</table>

<h3>5. Scratchpad: DPO loss derivation and one-step hand calc</h3>

<div class="acc" data-t="Optional · Second pass: rigorous algebraic derivation of DPO loss (eliminating Z(x))" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad B: rigorous derivation of the DPO loss (eliminating partition function Z(x))</h4>
  <p>
    Charles's derivation path: start from RLHF's KL-constrained reward-maximization objective, use variational calculus to get the closed-form optimal policy;
    solve back for the reward function and substitute into the Bradley–Terry preference model, witnessing the exact cancellation of \(Z(x)\).
  </p>
  <p><strong>Step 1: the RL objective with KL regularization</strong></p>
  <p>
    Suppose the environment provides a scalar reward model \(r(x, y)\). RLHF finds policy \(\pi\) maximizing expected reward while constraining it not to drift too far from reference policy \(\pi_{\text{ref}}\):
  </p>
  \[ \max_\pi \mathbb{E}_{x \sim \mathcal{D}} \left[ \mathbb{E}_{y \sim \pi(\cdot \mid x)} [r(x, y)] - \beta D_{\mathrm{KL}}(\pi(y \mid x) \parallel \pi_{\text{ref}}(y \mid x)) \right] \]
  <p>
    where KL divergence is \(D_{\mathrm{KL}}(\pi \parallel \pi_{\text{ref}}) = \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\).
  </p>
  <p><strong>Step 2: rewrite as negative KL and derive the closed-form optimum</strong></p>
  <p>
    Write the bracketed expectation as a unified sum (omitting the outer integral over \(x\)):
  </p>
  \[ \begin{aligned}
  &\sum_y \pi(y \mid x) r(x, y) - \beta \sum_y \pi(y \mid x) \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} \\
  &= - \beta \sum_y \pi(y \mid x) \left[ \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \frac{r(x, y)}{\beta} \right] \\
  &= - \beta \sum_y \pi(y \mid x) \log \left( \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x) \exp(r(x, y) / \beta)} \right)
  \end{aligned} \]
  <p>
    Define the normalization partition function:
  </p>
  \[ Z(x) \triangleq \sum_y \pi_{\text{ref}}(y \mid x) \exp\left( \frac{r(x, y)}{\beta} \right) \]
  <p>
    Construct the theoretically optimal distribution \(\pi^*(y \mid x) \triangleq \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp(r(x, y) / \beta)\).
    Substituting \(\pi_{\text{ref}}(y \mid x) \exp(r(x, y) / \beta) = Z(x) \pi^*(y \mid x)\) back:
  </p>
  \[ \begin{aligned}
  &- \beta \sum_y \pi(y \mid x) \log \left( \frac{\pi(y \mid x)}{Z(x) \pi^*(y \mid x)} \right) \\
  &= - \beta \sum_y \pi(y \mid x) \left[ \log \frac{\pi(y \mid x)}{\pi^*(y \mid x)} - \log Z(x) \right] \\
  &= \beta \log Z(x) - \beta D_{\mathrm{KL}}(\pi(y \mid x) \parallel \pi^*(y \mid x))
  \end{aligned} \]
  <p>
    <strong>Conclusion:</strong> since \(\beta \log Z(x)\) contains no policy variable \(\pi\), and by Gibbs' inequality \(D_{\mathrm{KL}}(\pi \parallel \pi^*) \ge 0\) always with minimum \(0\) iff \(\pi = \pi^*\),
    the optimal policy must have the following closed-form solution:
  </p>
  \[ \pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left( \frac{r(x, y)}{\beta} \right) \]
  <p><strong>Step 3: algebraically solve for the explicit reward function</strong></p>
  <p>
    Take logs of both sides of the optimal-policy equation:
  </p>
  \[ \log \pi^*(y \mid x) = \log \pi_{\text{ref}}(y \mid x) + \frac{r(x, y)}{\beta} - \log Z(x) \]
  <p>
    Rearrange for \(r(x, y)\):
  </p>
  \[ r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) \]
  <p>
    <strong>Key observation:</strong> the second term \(\beta \log Z(x)\) is just a scalar depending on input prompt \(x\), totally independent of candidate answer \(y\).
  </p>
  <p><strong>Step 4: substitute into Bradley–Terry preference model, partition term cancels exactly</strong></p>
  <p>
    Suppose the preference dataset has triples \((x, y_w, y_l) \sim \mathcal{D}\) with \(y_w \succ y_l\) (\(y_w\) chosen, \(y_l\) rejected).
    The classic Bradley–Terry ranking model defines win probability as a sigmoid of the reward difference:
  </p>
  \[ P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big) = \frac{1}{1 + \exp\big(-(r(x, y_w) - r(x, y_l))\big)} \]
  <p>
    Substitute the reward solved in Step 3 into the difference:
  </p>
  \[ \begin{aligned}
  r(x, y_w) - r(x, y_l)
  &= \left( \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} + \beta \log Z(x) \right) - \left( \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} + \beta \log Z(x) \right) \\
  &= \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
  \end{aligned} \]
  <p>
    <strong>Key step:</strong> the two hard-to-compute partition terms \(\beta \log Z(x)\) cancel to 0 on subtraction.
    Thus preference probability is purely expressed via policy-to-reference relative probability ratios:
  </p>
  \[ P(y_w \succ y_l \mid x) = \sigma\left( \beta \left[ \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right] \right) \]
  <p><strong>Step 5: build the negative log-likelihood loss (DPO loss)</strong></p>
  <p>
    Replace theoretical optimum \(\pi^*\) with a parameterized differentiable network \(\pi_\theta\), maximize observed preference log-likelihood over dataset \(\mathcal{D}\), and negate:
  </p>
  \[ \mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = - \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right] \]
  <p>
    At this point, pure algebra has <strong>eliminated the separate reward model \(r(x, y)\) and PPO's online environment-sampling loop</strong>.
  </p>
</section>
  </div>
</div>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad C: a minimal single-sample hand calc</h4>
  <p>
    Take minimal numbers and simulate the full single-step computation for one prompt and one answer pair \((x, y_w, y_l)\).
  </p>
  <p>
    <strong>Parameters and prior probabilities:</strong>
  </p>
  <ul>
    <li>Temperature: \(\beta = 0.5\)</li>
    <li>Reference base: \(\pi_{\text{ref}}(y_w \mid x) = 0.20, \quad \pi_{\text{ref}}(y_l \mid x) = 0.20\) (base is even)</li>
    <li>Policy being tuned (initial state): \(\pi_\theta(y_w \mid x) = 0.10, \quad \pi_\theta(y_l \mid x) = 0.40\) (currently biased toward the wrong answer)</li>
  </ul>
  <p><strong>Scratch step 1: hand-compute log ratios</strong></p>
  <p>
    For winning answer \(y_w\):
  </p>
  \[ \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} = \frac{0.10}{0.20} = 0.5 \implies \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} = \log(0.5) = -\log 2 \approx -0.6931 \]
  <p>
    For losing answer \(y_l\):
  </p>
  \[ \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} = \frac{0.40}{0.20} = 2.0 \implies \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} = \log(2.0) = +\log 2 \approx +0.6931 \]
  <p><strong>Scratch step 2: implicit reward difference and sigmoid input scalar \(u\)</strong></p>
  <p>
    Log ratio difference:
  </p>
  \[ \Delta \log \pi = (-\log 2) - (+\log 2) = -2\log 2 = -\log 4 \approx -1.3863 \]
  <p>
    Multiply by temperature \(\beta = 0.5\) to get sigmoid input \(u\):
  </p>
  \[ u = \beta \cdot \Delta \log \pi = 0.5 \times (-\log 4) = -\log 2 \approx -0.6931 \]
  <p><strong>Scratch step 3: sigmoid probability and sample loss</strong></p>
  <p>
    Substitute \(u = -\log 2\) into sigmoid:
  </p>
  \[ \sigma(u) = \sigma(-\log 2) = \frac{1}{1 + e^{-(-\log 2)}} = \frac{1}{1 + e^{\log 2}} = \frac{1}{1 + 2} = \frac{1}{3} \approx 0.3333 \]
  <p>
    So the sample's DPO scalar loss:
  </p>
  \[ \mathcal{L}_{\text{DPO}} = -\log \sigma(u) = -\log\left(\frac{1}{3}\right) = \log 3 \approx 1.0986 \]
  <p>
    <strong>One-step read of the update direction</strong>: here \(\sigma(u)=1/3 < 1/2\), the pairwise comparison favors rejected answer \(y_l\), and sample loss is \(\log 3 \approx 1.0986\). Note: in general a nonzero loss is not itself proof of "misclassification"; this reading works here only because the numbers put \(\sigma(u)\) below \(1/2\).
    Intuitively the next update pushes \(y_w\)'s probability up and \(y_l\)'s down; how hard and when it stops is in the optional derivation below.
  </p>
<div class="acc" data-t="Optional · Second pass: single-step gradient dynamics (push magnitude and stopping point)" data-badge="Optional">
  <div class="acc-body">
  <p><strong>Scratch step 4: gradient dynamics (how the model is pushed the right way)</strong></p>
  <p>
    Using \(\frac{d}{du}[-\log \sigma(u)] = -(1 - \sigma(u))\), the DPO loss gradient w.r.t. policy parameters \(\theta\) is:
  </p>
  \[ \nabla_\theta \mathcal{L}_{\text{DPO}} = - \beta \big(1 - \sigma(u)\big) \left[ \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \right] \]
  <p>
    Substitute this example's numbers into the dynamic scale factor:
  </p>
  \[ 1 - \sigma(u) = 1 - \frac{1}{3} = \frac{2}{3} \implies \beta \big(1 - \sigma(u)\big) = 0.5 \times \frac{2}{3} = \frac{1}{3} \]
  <p>
    In gradient descent step \(\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}_{\text{DPO}}\):
  </p>
  \[ -\nabla_\theta \mathcal{L}_{\text{DPO}} = +\frac{1}{3} \nabla_\theta \log \pi_\theta(y_w \mid x) - \frac{1}{3} \nabla_\theta \log \pi_\theta(y_l \mid x) \]
  <p>
    <strong>Dynamics intuition:</strong> the update uses \(+\frac{1}{3}\) gradient force to <strong>strongly push up</strong> winner \(y_w\)'s log probability, and \(-\frac{1}{3}\) reverse force to <strong>push down</strong> loser \(y_l\)'s.
    Once the model learns so \(u \gg 0\), \(\sigma(u) \to 1\), dynamic weight \(1 - \sigma(u) \to 0\), and gradient push smoothly vanishes, preventing overshoot.
  </p>
  </div>
</div>
</section>

<h3>6. Step four: GRPO and "verifiable rewards"</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you have walked SFT, LoRA, and preference optimization.
  <strong>What this section adds:</strong> when answers can be checked by a program, estimate advantage directly from a group of samples.
  <strong>How to read it:</strong> the key is within-group standardization; the reward-hacking and trap list afterwards is the most practically valuable part of this chapter.
</p>
<p>
  When answers can be checked programmatically (math, code, structured output), you do not need human preference — just a <strong>verifier</strong>.
  GRPO samples a group of answers \(\{y_1,\dots,y_G\}\) for the same question, standardizes rewards \(r_i\) within the group, giving an advantage estimate
</p>
\[ \hat A_i = \frac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r)} \]
<p>
  <strong>Operationally four steps</strong>: (1) sample a group of answers for the same question (say \(G = 4\));
  (2) score each with the verifier (say \(1\) for correct, \(0\) for wrong);
  (3) standardize within the group to get advantages \(\hat A_i\) — above average positive, below negative;
  (4) push up positive answers' probability and push down negative ones, while clipping and KL constraints keep the model from stepping too far (full form in optional derivation below).
</p>
<p>
  <strong>A small set of numbers</strong>: \(4\) answers with rewards \(r = [1, 1, 0, 0]\), mean \(0.5\); here the teaching convention takes population standard deviation (squared deviations divided by \(G=4\), then square root), \(0.5\),
  so \(\hat A = [+1, +1, -1, -1]\) — first two pushed up, last two pushed down (this is this lecture's teaching convention; different libraries may default to a different std denominator).
  Also: if all answers in a group score the same, variance is zero and there is no preference signal — implementations can simply set advantages to zero or add a tiny stability term to the denominator.
  <strong>Within-group standardization replaces the critic</strong> — that is why it saves an entire value-network's weights and optimizer state versus PPO, and why it is the workhorse algorithm for "reasoning models."
</p>
<div class="acc" data-t="Optional · Second pass: the full GRPO clipped objective and KL term" data-badge="Optional">
  <div class="acc-body">
\[ \mathcal{L}_{\text{GRPO}} = -\mathbb{E}\Big[\min\big(\rho_i \hat A_i,\ \mathrm{clip}(\rho_i, 1-\epsilon, 1+\epsilon)\hat A_i\big)\Big] + \beta D_{\mathrm{KL}} \]
<section class="blk blk-tip">
  <h4><span class="ic">💡</span>GRPO's core symbols, one by one</h4>
  <ul>
    <li><strong>\(\mathbb{E}\)</strong>: mathematical <strong>expectation</strong> in probability theory — the average over sampled results for all questions in a batch;</li>
    <li><strong>\(\rho_i\) (Greek rho)</strong>: new-to-old policy probability ratio \(\frac{p_\theta(y_i)}{p_{\theta_{\text{old}}}(y_i)}\), measuring how much current model up-weighted this answer relative to before last update;</li>
    <li><strong>\(\hat A_i\) (Advantage)</strong>: simply the high-school <strong>Z-score</strong> \(\frac{r_i - \mu}{\sigma}\), how many standard deviations this answer is above its group mean;</li>
    <li><strong>\(\mathrm{clip}(\rho_i, 1-\epsilon, 1+\epsilon)\)</strong>: <strong>step-size fuse</strong> — if the ratio tries to jump above \(1+\epsilon\) (say \(1.2\)) or crash below \(1-\epsilon\) (say \(0.8\)) in one step, force-clamp it, preventing oversized single-step policy updates;</li>
    <li><strong>\(D_{\mathrm{KL}}\)</strong>: <strong>KL safety rope</strong>, keeping new policy from drifting severely from the original base.</li>
  </ul>
</section>
<p>
  Clipping limits how this sample is scored in the surrogate objective: with positive advantage, once \(\rho_i\) exceeds \(1+\epsilon\), further increase adds nothing to the clipped objective; with negative advantage, once \(\rho_i\) falls below \(1-\epsilon\), further decrease adds nothing either. It does not impose a hard cap on probability itself, nor guarantee parameter updates stop at the threshold;
  \(\beta D_{\mathrm{KL}}\) tethers new policy near the reference model.
</p>
  </div>
</div>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Reward design is the real difficulty</h4>
  <p>As long as a reward can be optimized, the model will optimize it — including parts you did not mean to reward. Common reward hacking:</p>
  <ul>
    <li><strong>Length bias</strong>: if reward model prefers long answers, output gets longer and longer. Mitigate: length normalization or explicit verbosity penalty in reward.</li>
    <li><strong>Format gaming</strong>: model learns to output templates like "<code>the answer is</code>" while fabricating content. Mitigate: score only final-answer correctness.</li>
    <li><strong>Mode collapse</strong>: diversity vanishes, all answers look alike. Mitigate: KL penalty, higher sampling temperature, keep SFT data mixed in.</li>
    <li><strong>Over-optimization</strong>: reward rises while true quality falls. Mitigate: <strong>always keep an independent human/rule eval set</strong> and check it while reward rises.</li>
  </ul>
</section>



<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Four traps in the alignment stage</h4>
  <ol>
    <li><strong>No baseline</strong>: going straight to DPO without SFT means comparing good/bad with a "skewed" policy — uncontrollable results.</li>
    <li><strong>Data leakage</strong>: chosen answers in preference data appear in test set, inflating evaluation.</li>
    <li><strong>Watching only upward metrics</strong>: reward rises but human spot-checks worsen — the most common failure. You need an independent eval set.</li>
    <li><strong>Forgetting EOS / chat-template consistency</strong>: if the model does not listen or format breaks at inference, it is usually a template mismatch.</li>
  </ol>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Relationship to future projects of this kind (know how to transfer it after learning)</h4>
  <p>
    The "model ladder" for tasks like Checkpoint 7 is isomorphic to the alignment stages:
    <strong>Level 0 heuristics → Level 1 ridge regression → Level 2 kernels / random forest → Level 3 small MLP</strong>,
    and each level must answer "how much better than the previous, is it statistically significant, what does it cost."
    If later you only have a few hundred samples, the default answer is: <em>stay at Level 1–2 and write Level 3's failure as a formal conclusion in the report</em>.
    That is the stance of Hand (2006) and Sturm (2014) (see Module 09).
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">In LoRA with \(r=16\), \(\alpha=32\), for a weight \(W_0 \in \mathbb{R}^{4096\times4096}\), trainable parameters are about?</p>
  <ul class="opts">
    <li>about 1.6 M</li>
    <li data-ok>about 130k (\(16\times(4096+4096)\))</li>
    <li>about 16.8 M</li>
    <li>about 4096</li>
  </ul>
  <p class="why">
    \(r(d+k) = 16 \times 8192 = 131{,}072\), about <strong>0.78%</strong> of the original matrix's \(16.8\text{M}\) parameters.
    Note \(\alpha/r = 2\) is only a scaling of update magnitude and does not change parameter count.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">DPO's core advantage over PPO is?</p>
  <ul class="opts">
    <li>DPO always trains a better model</li>
    <li data-ok>It turns "train reward model + online RL" into one offline supervised optimization, needing no sampling loop or critic</li>
    <li>DPO needs no reference model</li>
    <li>DPO needs no preference data</li>
  </ul>
  <p class="why">
    DPO starts from the closed-form optimum of KL-regularized reward maximization and expresses reward implicitly as the policy-to-reference log probability ratio,
    eliminating the explicit reward model and online sampling. Price: it can only use <em>offline</em> data and explores worse than online RL.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Using GRPO to train math problems with reward "is final answer correct." After a few rounds reward rises but human spot-checks worsen. Most likely cause?</p>
  <ul class="opts">
    <li>Learning rate too small</li>
    <li data-ok>Reward covers only the answer; model learns to game format or guess for points, reward hacking and over-optimization</li>
    <li>Dataset too large</li>
    <li>Model has too few parameters</li>
  </ul>
  <p class="why">
    Reward is the model's only compass. Rewarding only final answers encourages "guessing answers" over reliable reasoning.
    Mitigations: add process rewards or format constraints, periodically check true accuracy on an independent eval set during training,
    and monitor changes in answer length and diversity.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In DPO's derivation, why does the hard-to-compute global partition function \(Z(x)\) not appear in the loss?</p>
  <ul class="opts">
    <li>Because the derivation assumes \(Z(x) = 1\)</li>
    <li data-ok>Solving for explicit reward gives \(r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)\); substituting into Bradley–Terry, the \(\beta \log Z(x)\) terms depend only on prompt \(x\) and not on \(y\), so they cancel exactly when taking \(r(x, y_w) - r(x, y_l)\)</li>
    <li>Because the partition function is folded into the reference model's cross-entropy</li>
    <li>Because Monte Carlo sampling approximated \(Z(x)\)</li>
  </ul>
  <p class="why">
    The derivation's essence is that \(Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp(r(x, y)/\beta)\) depends only on condition \(x\), totally independent of candidate answer \(y\). Computing the reward difference, \(\beta \log Z(x) - \beta \log Z(x) \equiv 0\), avoids the intractable partition sum over the whole vocabulary generation space.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">With \(\beta = 0.5\), for a sample \(x\), reference gives \(\pi_{\text{ref}}(y_w \mid x) = 0.2, \pi_{\text{ref}}(y_l \mid x) = 0.2\); current policy gives \(\pi_\theta(y_w \mid x) = 0.1, \pi_\theta(y_l \mid x) = 0.4\). The exact DPO loss for this single step is?</p>
  <ul class="opts">
    <li>\(\log 2 \approx 0.6931\)</li>
    <li data-ok>\(\log 3 \approx 1.0986\)</li>
    <li>\(\log 4 \approx 1.3863\)</li>
    <li>\(0.5000\)</li>
  </ul>
  <p class="why">
    Scratchpad: ratio \(\pi_\theta(y_w)/\pi_{\text{ref}}(y_w) = 0.1/0.2 = 0.5\), log \(-\log 2\); ratio \(\pi_\theta(y_l)/\pi_{\text{ref}}(y_l) = 0.4/0.2 = 2.0\), log \(+\log 2\). Difference \(-\log 2 - \log 2 = -\log 4\). Times \(\beta = 0.5\) gives sigmoid input \(u = -\log 2\). \(\sigma(-\log 2) = \frac{1}{1 + e^{\log 2}} = \frac{1}{1 + 2} = \frac{1}{3}\). So loss is \(-\log(1/3) = \log 3 \approx 1.0986\).
  </p>
</div>

<div class="acc" data-t="Deep dive: RLHF's full three steps and why it moved to the back seat" data-badge="History">
  <div class="acc-body">
    <ol>
      <li><strong>SFT</strong>: supervised fine-tuning with human demonstrations, producing a usable policy.</li>
      <li><strong>Reward model</strong>: humans rank several answers to the same prompt; fit a scorer with Bradley–Terry
          \(\mathcal{L}_{RM} = -\log\sigma\big(r(x,y_w) - r(x,y_l)\big)\).</li>
      <li><strong>PPO</strong>: online RL using reward-model scores, with KL penalty to stay near the SFT model.</li>
    </ol>
    <p>Why it moved back: you must maintain four models (policy, reference, reward, critic), with high VRAM and tuning cost,
    and the reward model itself gets over-optimized. DPO removes steps 2–3's online loop, GRPO removes the critic,
    lowering the barrier to alignment from "a team" to "a notebook."</p>
    <p><em>But for applications, understanding RLHF's three steps still matters — it is the starting point of every simplified method, and "what exactly does DPO save" is a common interview question.</em></p>
  </div>
</div>
`

});
