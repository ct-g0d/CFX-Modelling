/* content-en/12-moe.js — Module 12: Mixture-of-experts architecture */

COURSE.registerEn({

  id: "m12-moe",

  title: "Mixture of Experts",

  tags: ["Architecture", "MoE", "Advanced"],

  body: String.raw`
<p class="lead">
  In a dense 70B model, every single token passes through all 70 billion parameters — even when predicting a trivial word like <code>the</code>.
  Mixture of Experts (MoE) breaks that bottleneck by replacing each monolithic feed-forward layer with many parallel sub-networks called <strong>experts</strong>, plus a tiny <strong>router</strong> that scores every token and sends it to only a few experts (for example, top-2 out of 8 in Mixtral 8×7B, or top-8 out of 256 in DeepSeek-V3).
  The result is a split budget: <strong>total stored knowledge grows dramatically, while per-token compute stays flat</strong>.
  This chapter walks through top-\(k\) routing by hand, why naive routing collapses onto one expert, how load-balancing and dropless systems fix it, and how DeepSeekMoE reshapes modern frontier models.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>The core mental model</h4>
  <p>
    <strong>Specialist clinic vs. general practitioner</strong>: a dense model consults every weight for every word.
    An MoE layer works like a hospital triage desk: the router glances at each token, sends it to two specialists (say cardiology and endocrinology, top-2), and leaves the other departments idle for that token.
    The hospital still holds encyclopedic knowledge, yet each visit costs only two consultations.<br />
    <strong>The accounting rule that governs everything</strong>: <strong>compute scales with active parameters, while VRAM scales with total parameters</strong>.
    Mixtral 8×7B holds 46.7B parameters in memory yet spends only ~12.9B parameters' worth of FLOPs per token.<br />
    <strong>What this chapter unpacks</strong>: top-\(k\) routing and subset renormalization step by step, why auxiliary loss (or dynamic bias) prevents expert collapse, how capacity buffers and All-to-All shuffles behave across GPUs, and why fine-grained shared-expert MoEs dominate modern scaling.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core question</h4>
  <p>
    If you train an MoE model with only standard next-token cross-entropy loss, it rapidly falls into <strong>expert collapse</strong>: one or two experts grab over 95% of all tokens while the rest receive almost no gradients and die off.
    Why does that rich-get-richer loop happen, and how do you enforce balanced routing without breaking backpropagation through discrete top-\(k\) selection?
  </p>
</section>

<h3>1. From dense FFN to sparse gated networks (sparse MoE)</h3>
<p class="bridge">
  Why fire 70 billion parameters just to predict the word <code>the</code>?
  A <span class="t" data-tterm="sparse Mixture of Experts (MoE)" data-d="A Transformer architecture that replaces each dense feed-forward layer with E parallel expert sub-networks and a learned router activating only top-k experts per token.">sparse Mixture of Experts (MoE)</span> layer splits the feed-forward network (FFN) into \(E\) parallel specialists governed by a lightweight router, decoupling <span class="t" data-tterm="active vs. total parameters" data-d="In MoE models, per-token compute scales with the small active parameter slice routed per token, while GPU memory (VRAM) must still hold all total parameters.">active from total parameters</span>.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Sparse Mixture of Experts (MoE)</strong> replaces a dense FFN with \(E\) parallel expert sub-networks \(\{F_1, \dots, F_E\}\) and a router that activates only the top \(k \ll E\) experts per token.</p>
  <p><strong>Active vs. total parameters</strong> separates compute from memory: per-token FLOPs scale with active parameters, while GPU VRAM must still hold all total parameters.</p>
</section>

<p>
  Formally, an MoE layer replaces the single dense block \(y = \mathrm{FFN}(x)\) with a sparse weighted sum of \(E\) identically structured expert sub-networks \(\{F_1, F_2, \dots, F_E\}\):
</p>
\[ y = \sum_{i=1}^E g_i(x)\, F_i(x) \]
<p>
  Here the gating vector \(g(x) \in \mathbb{R}^E\) has exactly \(k\) nonzero entries (usually \(k \ll E\), such as \(E=8, k=2\) or \(E=256, k=8\)).
  Notice a common puzzle in the table below: why does <strong>Mixtral 8×7B</strong> have <strong>46.7B</strong> total parameters instead of \(8 \times 7 = 56\text{B}\)?
  Because attention projections, token embeddings, and normalization layers are <em>shared</em> across the whole model — only the FFN layers are replicated \(8\times\), so activating 2 of 8 FFNs plus the shared attention backbone uses only ~12.9B parameters per token.
</p>

<table class="tbl small">
  <thead><tr><th>Architecture</th><th>Total parameters \(N_{\text{total}}\)</th><th>Active parameters / token \(N_{\text{active}}\)</th><th>Forward FLOPs / token</th><th>Physical VRAM residency</th></tr></thead>
  <tbody>
    <tr><td><strong>Dense base</strong></td><td>\(N\)</td><td>\(N\)</td><td>\(\approx 2N\)</td><td>\(N \times \text{bytes}\)</td></tr>
    <tr><td><strong>Coarse MoE (Mixtral 8×7B)</strong></td><td>46.7B</td><td>12.9B</td><td>Comparable to a 13B dense model</td><td>Must hold all 46.7B weights in VRAM</td></tr>
    <tr><td><strong>Fine-grained MoE (DeepSeek-V3)</strong></td><td>671B</td><td>37B</td><td>Comparable to a 37B dense model</td><td>Sharded across a multi-GPU cluster</td></tr>
  </tbody>
</table>

<h3>2. Worked example: top-2 routing and subset renormalization by hand</h3>
<p class="bridge">
  Let us trace a single token through a 4-expert router by hand — starting from logits \({H = [1.2, 0.5, 2.8, -0.1]}\), picking the top 2 experts, and renormalizing their weights so signal scale stays intact.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Worked example 1: routing setup and notation</h4>
  <p>
    <strong>Step 1 (router logits):</strong>
    let a token's hidden state be a row vector \(x \in \mathbb{R}^{1 \times d}\), and let the learned router matrix be \(W_g \in \mathbb{R}^{d \times E}\) (bias omitted for clarity).
    The router produces raw logit scores \(H \in \mathbb{R}^{1 \times E}\):
  </p>
  \[ H = x W_g = [H_1, H_2, \dots, H_E] \]
  <p>
    <strong>Step 2 (full softmax probabilities):</strong>
    applying softmax across all \(E\) experts produces the token's full routing probability vector \(p \in \mathbb{R}^{1 \times E}\):
  </p>
  \[ p_i = \mathrm{softmax}(H)_i = \frac{\exp(H_i)}{\sum_{j=1}^E \exp(H_j)}, \qquad \sum_{i=1}^E p_i = 1 \]
  <p>
    <strong>Step 3 (top-\(k\) selection):</strong>
    pick the indices of the \(k\) largest scores (\(1 \le k \lt E\)):
  </p>
  \[ \mathcal{T} = \mathrm{TopK}(H, k) = \Big\{ i \in \{1, \dots, E\} \;\Big|\; \mathrm{rank}(H_i) \le k \Big\} \]
  <p>
    <strong>Step 4 (subset renormalization):</strong>
    if you weighted the \(k\) winners directly by their raw softmax probabilities \(p_i\), their weights would satisfy \(\sum_{i \in \mathcal{T}} p_i \lt 1\), needlessly shrinking the forward signal magnitude.
    For \(k \ge 2\), we renormalize over the chosen subset \(\mathcal{T}\) so the active weights sum cleanly to 1:
  </p>
  \[ g_i = \begin{cases} \dfrac{\exp(H_i)}{\sum_{j \in \mathcal{T}} \exp(H_j)}, & i \in \mathcal{T} \\ 0, & i \notin \mathcal{T} \end{cases} \qquad \left(\sum_{i \in \mathcal{T}} g_i = 1\right) \]
  <p>
    <em>Note on \(k = 1\) (Switch Transformer):</em> if you activate only one expert and renormalize, \(g_i = p_i / p_i = 1\) becomes a constant with zero gradient to the router. So top-1 routing skips renormalization and multiplies by the raw softmax probability \(g_i = p_i\), keeping gradients flowing back into \(W_g\).
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Worked example 2: one full top-2 pass with concrete numbers</h4>
  <p>
    Take \(E = 4\) experts and \(k = 2\) (top-2 routing). Suppose the router projection \(x W_g\) yields raw logits:
  </p>
  \[ H = [H_1, H_2, H_3, H_4] = [1.2, \; 0.5, \; 2.8, \; -0.1] \]
  <p><strong>1. Rank the scores and lock the top-2 set:</strong></p>
  \[ H_3 = 2.8 \gt H_1 = 1.2 \gt H_2 = 0.5 \gt H_4 = -0.1 \implies \mathcal{T} = \{1, 3\} \]
  <p>
    Experts 2 and 4 are masked to zero and skipped completely in the forward pass.
  </p>
  <p><strong>2. Compute the full softmax distribution (for reference and balancing):</strong></p>
  <ul>
    <li>\(\exp(H_1) = e^{1.2} \approx 3.3201\)</li>
    <li>\(\exp(H_2) = e^{0.5} \approx 1.6487\)</li>
    <li>\(\exp(H_3) = e^{2.8} \approx 16.4446\)</li>
    <li>\(\exp(H_4) = e^{-0.1} \approx 0.9048\)</li>
  </ul>
  <p>
    Normalizing sum across all 4 experts: \(S_{\text{all}} = 3.3201 + 1.6487 + 16.4446 + 0.9048 = 22.3182\).
  </p>
  \[ p_1 = \frac{3.3201}{22.3182} \approx 0.1488, \quad p_2 \approx 0.0739, \quad p_3 \approx 0.7368, \quad p_4 \approx 0.0405 \quad (\text{sum} = 1.0000) \]
  <p><strong>3. Renormalize over the chosen subset \(\mathcal{T} = \{1, 3\}\):</strong></p>
  \[ S_{\mathcal{T}} = \exp(H_1) + \exp(H_3) = 3.3201 + 16.4446 = 19.7647 \]
  \[ g_1 = \frac{3.3201}{19.7647} \approx 0.1680, \qquad g_3 = \frac{16.4446}{19.7647} \approx 0.8320, \qquad g_2 = g_4 = 0 \]
  <p>
    Check: \(g_1 + g_3 = 0.1680 + 0.8320 = 1.0000\).
  </p>
  <p><strong>4. Assemble the MoE layer output:</strong></p>
  \[ y = 0.1680 \cdot F_1(x) + 0.8320 \cdot F_3(x) \]
  <p>
    <strong>Payoff:</strong> Experts 2 and 4 never run forward matrix multiplications for this token, and the backward pass neither stores forward activations nor computes backward gradients for them — cutting FFN compute in half while keeping full 4-expert capacity in memory.
  </p>
</section>

<h3>3. Load-balancing auxiliary loss: why collapse happens and how the gradient fights back</h3>
<p class="bridge">
  Single-token routing looks spotless, yet across a full batch a vicious feedback loop kicks in.
  Under pure cross-entropy loss, whichever expert starts slightly luckier at initialization receives more tokens, improves faster, and steals even more traffic — triggering <span class="t" data-tterm="expert collapse" data-d="A rich-get-richer routing failure where 1–2 experts capture nearly all tokens while the remaining experts starve of gradients and die off.">expert collapse</span>.
  First-generation MoEs break that monopoly with a differentiable <span class="t" data-tterm="load-balancing auxiliary loss" data-d="A penalty proportional to the inner product of each expert's actual token fraction f_i and batch-mean router probability P_i, pushing down the probability of overloaded experts.">load-balancing auxiliary loss</span>.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Expert collapse</strong> is a rich-get-richer failure where 1–2 experts monopolize almost every token, leaving a multi-expert model acting like a tiny dense model wearing a huge VRAM bill.</p>
  <p><strong>Load-balancing auxiliary loss</strong> adds \(\alpha \mathcal{L}_{\mathrm{aux}} = \alpha E \sum_{i=1}^E f_i P_i\) to the cross-entropy loss so overloaded experts receive a direct downward push on their routing probabilities.</p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Worked example 3: deriving the Switch / GShard auxiliary loss</h4>
  <p>
    Consider a training batch of \(T\) tokens routed across \(E\) experts with top-\(k\) selection. Define two batch-level vectors:
  </p>
  <ul>
    <li>
      <strong>Hard token fraction \(f \in \mathbb{R}^E\) (non-differentiable):</strong>
      the fraction of tokens in the batch dispatched to expert \(i\), where \(\mathbb{I}(\cdot)\) equals \(1\) if true and \(0\) otherwise:
      \[ f_i = \frac{1}{T} \sum_{t=1}^T \mathbb{I}(i \in \mathcal{T}_t), \qquad \sum_{i=1}^E f_i = k \]
      <em>(Some papers divide by \(kT\) so \(\sum f_i = 1\), which simply rescales \(\mathcal{L}_{\mathrm{aux}}\) by a constant factor \(1/k\).)</em>
    </li>
    <li>
      <strong>Batch-mean softmax probability \(P \in \mathbb{R}^E\) (smooth and differentiable):</strong>
      the average of each token's full softmax probability \(p_{t, i}\) for expert \(i\):
      \[ P_i = \frac{1}{T} \sum_{t=1}^T p_{t, i}, \qquad \sum_{i=1}^E P_i = 1 \]
    </li>
  </ul>
  <p><strong>1. Construct the auxiliary loss:</strong></p>
  \[ \mathcal{L}_{\mathrm{aux}} = E \sum_{i=1}^E f_i P_i, \qquad \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CE}} + \alpha \, \mathcal{L}_{\mathrm{aux}} \]
  <p>
    Here \(\alpha \gt 0\) is the balancing weight (typically \(\alpha \in [0.01, 0.05]\)).
    <strong>The differentiability trick:</strong> hard counts \(f_i\) come from discrete top-\(k\) decisions and have zero useful derivative, so we treat \(f_i\) as a detached constant (stop-gradient) and send gradients back to \(W_g\) purely through the smooth probabilities \(P_i\).
  </p>
  <p><strong>2. Why uniform routing minimizes the loss (sum-of-squares proof):</strong></p>
  <p>
    Because the means \(\bar{f} = k/E\) and \(\bar{P} = 1/E\) are fixed constants, expanding the inner product gives the exact algebraic identity:
  </p>
  \[ \sum_{i=1}^E f_i P_i = \frac{k}{E} + E \cdot \mathrm{Cov}(f, P) \]
  <p>
    When hard assignments track the router's average probabilities (\(f_i \approx k P_i\), as happens in typical batches), the inner product becomes \(k \sum_{i=1}^E P_i^2\). Now expand the nonnegative sum of squared deviations from the uniform share \(1/E\):
  </p>
  \[ 0 \le \sum_{i=1}^E \left(P_i - \frac{1}{E}\right)^2 = \sum_{i=1}^E P_i^2 - \frac{2}{E}\underbrace{\sum_{i=1}^E P_i}_{1} + \frac{E}{E^2} = \sum_{i=1}^E P_i^2 - \frac{1}{E} \]
  \[ \implies \sum_{i=1}^E P_i^2 \ge \frac{1}{E} \implies \mathcal{L}_{\mathrm{aux}} = E \sum_{i=1}^E f_i P_i \approx k E \sum_{i=1}^E P_i^2 \ge k \]
  <p>
    Equality holds <strong>if and only if</strong> every expert carries an equal share \(P_i = 1/E\) (and \(f_i = k/E\)), giving \(\mathcal{L}_{\mathrm{aux}}^{\mathrm{ideal}} = k\) (weighted penalty \(\alpha k\)).
  </p>
  <p>
    <em>Mathematical precision note:</em> for discrete top-\(k\) on an arbitrary finite batch, \(\mathrm{Cov}(f, P)\) is not <em>universally</em> nonnegative — an "eternal runner-up" expert that scores 0.48 on every token without ever finishing first can have \(f_i = 0\) yet high \(P_i\), dipping \(\sum f_i P_i\) slightly below \(k/E\).
    In practice, what actually restores balance is the <strong>gradient direction</strong>:
    \[ -\frac{\partial (\alpha \mathcal{L}_{\mathrm{aux}})}{\partial P_i} = -\alpha E f_i \]
    Overloaded experts (large \(f_i\)) receive a strong downward shove on their router probabilities, while idle experts (\(f_i = 0\)) receive zero penalty, steering token traffic smoothly back toward an even split.
  </p>
  <p><strong>3. Collapse check (\(E = 8, k = 2\)):</strong></p>
  <p>
    Under perfect balance (\(f_i = 2/8, P_i = 1/8\)), \(\mathcal{L}_{\mathrm{aux}}^{\mathrm{ideal}} = 8 \times \bigl[8 \times \tfrac{2}{8} \times \tfrac{1}{8}\bigr] = 2\) (weighted: \(2\alpha\)).
    Under total collapse, every token picks both experts 1 and 2 (\(f = [1, 1, 0, 0, 0, 0, 0, 0]\)), splitting probability evenly between them, \(P = [0.5, 0.5, 0, 0, 0, 0, 0, 0]\):
  </p>
  \[ \mathcal{L}_{\mathrm{aux}}^{\mathrm{collapse}} = 8 \cdot (1 \times 0.5 + 1 \times 0.5 + 0) = 8 \quad (\text{weighted: } 8\alpha) \]
  <p>
    Collapse inflates the balancing penalty by a factor of \(8 / 2 = 4\) (exactly \(E / k\)), giving the optimizer a clear signal to spread the load.
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild: fine-tuning routing collapse on narrow domains</h4>
  <p>
    Expert collapse is not only a pretraining hazard — it routinely ambushes teams fine-tuning open MoE models (such as Mixtral or Qwen MoE) on narrow enterprise datasets like SQL generation or medical Q&amp;A.
    Because a narrow supervised fine-tuning (SFT) dataset lacks pretraining's broad topic mix, running SFT with the auxiliary loss disabled often pushes the router to funnel <strong>80%–90% of domain tokens into just 1–2 experts</strong>, overfitting those slots while starving the rest.
    Production fine-tuning recipes prevent this by <strong>freezing the router weights</strong> during narrow SFT, keeping a mild load-balancing regularizer active, or placing LoRA adapters on attention and expert projections while leaving routing gates untouched.
  </p>
</section>

<h3>4. Systems reality: capacity buffers, dropless MoE, router z-loss, and All-to-All</h3>
<p class="bridge">
  Even a balanced router collides with physical hardware: early MoE stacks had to allocate fixed-size GPU tensors before a batch ran, and large models split experts across separate GPUs via expert parallelism (EP).
  That layout turns a tidy local matrix multiply into a postal sorting center governed by the <span class="t" data-tterm="expert capacity factor" data-d="A multiplier on the average per-expert token share that sets each expert's hard buffer ceiling; tokens exceeding it skip the FFN (token dropping).">expert capacity factor</span> and <span class="t" data-tterm="All-to-All communication" data-d="A collective network shuffle in which every GPU dispatches routed tokens to the GPUs hosting their target experts and gathers outputs back.">All-to-All communication</span>.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Expert capacity factor</strong> multiplies the ideal uniform token share by a safety margin (\(\text{cf} \ge 1\)) to set each expert's fixed buffer ceiling; overflow tokens skip the FFN (<strong>token dropping</strong>).</p>
  <p><strong>All-to-All communication</strong> is the cross-GPU shuffle that mails each token to the GPU hosting its routed expert and gathers results back before the next layer starts.</p>
</section>

<ul>
  <li><strong>Fixed-capacity buffering and token dropping:</strong>
    classic MoE kernels pre-allocate a static buffer of \(C\) token slots per expert:
    \[ C = \mathrm{cf} \times \left(\frac{k \cdot T}{E}\right) \]
    If an expert receives more than \(C\) tokens, the overflow skips the FFN completely and passes straight through the residual stream (losing compute on those tokens); if it receives fewer than \(C\), empty slots are zero-padded (wasting FLOPs).
  </li>
  <li><strong>Dropless MoE (MegaBlocks):</strong>
    modern training engines eliminate that drop-vs-padding dilemma by replacing rigid padded buffers with <strong>block-sparse / grouped matrix multiplications</strong>. Each expert runs on a dynamic tile count matching its exact assigned tokens — delivering <strong>zero token dropping</strong> and zero wasted padding compute.
  </li>
  <li><strong>Router \(z\)-loss (ST-MoE):</strong>
    in low-precision BF16/FP16 training, raw router logits \(H_{t,i}\) can drift to large magnitudes, causing \(\exp(H_{t,i})\) to overflow and trigger sudden loss spikes. Adding a tiny stability penalty on the log-sum-exp,
    \[ \mathcal{L}_z = \frac{1}{T}\sum_{t=1}^T \left(\log \sum_{i=1}^E e^{H_{t,i}}\right)^2 \]
    anchors router logits near zero without harming routing decisions.
  </li>
  <li><strong>All-to-All collective communication:</strong>
    under expert parallelism, every MoE layer requires two All-to-All network shuffles — one to dispatch tokens to remote expert GPUs, and a second to return expert outputs to each token's home GPU — moving \(O(k \cdot T \cdot d)\) activation values per layer. To prevent inter-node stalls, frontier stacks cap each token to at most \(M\) expert-parallel nodes (<strong>node-limited routing</strong>, e.g., \(M = 4\) of 8 nodes in DeepSeek-V3) and overlap transfers with compute via <strong>DualPipe</strong> and <strong>DeepEP</strong> kernels (Chapters 06 and 10).
  </li>
</ul>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild: Mixtral 8×7B, Llama 4 Maverick, and Qwen3 MoE serving surprises</h4>
  <p>
    Teams deploying <strong>Mixtral 8×7B</strong> (46.7B total / 12.9B active, Dec 2023) — and later 2025 flagships like <strong>Llama 4 Maverick</strong> (400B total / 17B active) and <strong>Qwen3-235B-A22B</strong> (235B total / 22B active) — quickly met a sharp serving paradox.
    At batch size 1, an MoE model feels lightning-fast because each token executes only a thin active slice of weights.
    Under heavy concurrency on a tight GPU budget, however, two walls hit simultaneously: first, <strong>all total weights must remain resident in VRAM</strong> even when most experts sit idle on a given token; second, bursty real-world prompts (such as a wave of Python code or structured JSON) create <strong>hot-expert stragglers</strong> across All-to-All, stalling quieter GPUs at the synchronization barrier while one overloaded GPU drains its queue — which is why production serving pairs compact expert parallelism for prefill with wide disaggregated expert-parallel pools for decode (Chapter 15).
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Three common MoE engineering traps</h4>
  <ol>
    <li><strong>Setting the capacity factor too tight</strong>: early in training, traffic swings sharply; a narrow cap can easily drop 15%+ of tokens and make the loss curve oscillate. Use \(\mathrm{cf} = 1.25\text{–}1.5\) in buffered setups, or switch to dropless grouped GEMMs (MegaBlocks).</li>
    <li><strong>Mis-tuning the auxiliary weight \(\alpha\)</strong>: \(\alpha \lt 0.001\) fails to stop rich-get-richer collapse; \(\alpha \gt 0.1\) lets load balancing overpower cross-entropy, forcing the router to shove math tokens into poetry experts just to flatten counts.</li>
    <li><strong>Under-provisioning cross-node bandwidth</strong>: expert parallelism runs All-to-All at every MoE layer; slow Ethernet or PCIe bottlenecks can eat every millisecond that sparse FLOPs saved.</li>
  </ol>
</section>

<h3>5. Frontier evolution: DeepSeekMoE shared experts and auxiliary-loss-free balancing</h3>
<p class="bridge">
  First-generation MoEs decoupled FLOPs from total parameters, yet two structural flaws lingered: coarse experts wasted capacity re-learning basic grammar in every slot, and heavy auxiliary losses fought the language-modeling gradient.
  Modern architectures such as DeepSeek-V3 solve both with <span class="t" data-tterm="shared experts" data-d="Always-on expert sub-networks that process every token to hold universal grammar and common sense, freeing routed experts to specialize deeply.">shared experts</span> and <span class="t" data-tterm="auxiliary-loss-free balancing" data-d="Batch-level load balancing via a gradient-free per-expert routing bias updated from batch load, steering top-k selection without distorting language-modeling gradients.">auxiliary-loss-free balancing</span>.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Shared experts</strong> are always-on sub-networks that process every token, capturing universal grammar so routed experts can specialize in narrow domains.</p>
  <p><strong>Auxiliary-loss-free balancing</strong> adds a dynamic, gradient-free bias \(b_i\) strictly during top-\(k\) selection, balancing batch load without polluting main-task gradients.</p>
</section>

<p>
  Concretely, <strong>DeepSeek-V3 (671B total / 37B active, Dec 2024)</strong> pairs <strong>256 fine-grained routed experts (top-8 per token) with 1 always-on shared expert per MoE layer</strong> (its first 3 layers are dense), pretraining on 14.8T tokens in 2.664M H800 GPU-hours (2.788M total including context extension and post-training). Two design leaps power that jump in efficiency:
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Leap 1: shared experts + fine-grained combinatorial explosion</h4>
  <p>
    In a coarse 8-choose-2 model like Mixtral 8×7B, every expert must handle English syntax, punctuation, and basic logic on its own — duplicating common-sense knowledge across all 8 FFNs.
    DeepSeekMoE pulls universal infrastructure out into an <strong>always-on shared expert</strong> that runs on every token, then slices the FFN pool finely: shrink each expert's hidden width by \(m\times\) while scaling the active expert count (shared plus routed) by \(m\times\) — for example, in DeepSeek-V3, \(1\text{ shared} + 8\text{ routed} = 9\) narrow experts match a single dense FFN's width at \(m = 9\), while expanding the routed pool to 256 experts.
  </p>
  <p>
    Active FLOPs stay tightly budgeted, yet the number of distinct specialist combinations explodes combinatorially (even a pure \(4\times\) split turns \(\binom{8}{2}=28\) into \(\binom{32}{8}\approx 1.05\times 10^7\), and DeepSeek-V3's 256-expert pool goes orders of magnitude further):
    \[ \binom{8}{2} = 28 \quad \text{combinations} \qquad \text{vs.} \qquad \binom{256}{8} \approx 4.1 \times 10^{14} \quad \text{combinations} \]
    With basic grammar offloaded to the shared expert, those 256 narrow routed experts can specialize cleanly in focused skills (LaTeX syntax, organic chemistry, C++ templates, classical rhetoric) and mix on the fly.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Leap 2: auxiliary-loss-free balancing — "dynamic highway tolling"</h4>
  <p>
    Classic Switch / GShard training adds a hefty \(\alpha \mathcal{L}_{\mathrm{aux}}\) (\(\alpha \approx 0.01\text{–}0.05\)) to total loss, forcing balancing gradients to fight next-token prediction directly.
    <strong>DeepSeek-V3 decouples "who gets picked" from "how much weight they receive"</strong> using a per-expert scalar bias \(b_i\) that <strong>never enters backpropagation</strong> (initialized at \(0\)):
  </p>
  <ul>
    <li><strong>Selection uses biased affinity scores</strong>: \(\mathcal{T} = \mathrm{TopK}(s_i + b_i,\; k)\), where \(s_i = \mathrm{sigmoid}(x W_{g,i})\);</li>
    <li><strong>Output weights use only pure scores \(s_i\)</strong>: \(g_i = \frac{s_i}{\sum_{j \in \mathcal{T}} s_j}\) — \(b_i\) never mixes into output magnitudes and injects zero interfering gradient;</li>
    <li><strong>After each batch, nudge \(b_i\) by observed load</strong>: if expert \(i\) was overloaded, lower its bias (\(b_i \leftarrow b_i - \gamma\)); if underloaded, raise it (\(b_i \leftarrow b_i + \gamma\), with typical step \(\gamma = 0.001\)).</li>
  </ul>
  <p>
    <strong>Everyday analogy</strong>: it works like <strong>dynamic highway tolling</strong>. When Lane 1 backs up, raising its toll slightly (lowering \(b_1\)) smoothly diverts borderline drivers into open Lane 2 — without repainting the road (language-model gradients) or throttling car speeds (pure weights \(s_i\)).
    On DeepSeek-V3's 14.8T-token run, dynamic bias handled batch-level balance cleanly with zero token dropping and zero irrecoverable loss spikes, needing only a tiny complementary sequence-wise guardrail (\(\alpha = 0.0001\)) so no single sequence collapsed internally.
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Worked example 4: how dynamic bias \(b_i\) diverts borderline tokens without touching specialists</h4>
  <p>
    Take \(E = 4,\; k = 2\) (top-2 so renormalization is non-trivial). Expert 1 is overloaded and Expert 3 is underloaded, so the controller holds bias \(b = [-0.12,\; 0.00,\; +0.08,\; +0.04]\):
  </p>
  <ol>
    <li><strong>A borderline token</strong> has pure sigmoid affinities \(s = [0.60,\; 0.80,\; 0.52,\; 0.20]\). Without bias, top-2 would pick Experts 2 and 1. Adding \(b\) gives routing scores \(s + b = [0.48,\; \mathbf{0.80},\; \mathbf{0.60},\; 0.24]\), smoothly shifting selection to <strong>Experts 2 and 3</strong>. Output weights use <em>only</em> pure \(s\): \(g_2 = \frac{0.80}{0.80 + 0.52} \approx 0.6061\) and \(g_3 = \frac{0.52}{1.32} \approx 0.3939\).</li>
    <li><strong>A "die-hard" specialist token</strong> has pure affinities \(s' = [0.95,\; 0.80,\; 0.20,\; 0.10]\). Adding the exact same bias gives \(s' + b = [\mathbf{0.83},\; \mathbf{0.80},\; 0.28,\; 0.14]\) — still firmly routed to <strong>Experts 1 and 2</strong>, with pure weights \(g'_1 = \frac{0.95}{1.75} \approx 0.5429\) and \(g'_2 = \frac{0.80}{1.75} \approx 0.4571\).</li>
  </ol>
  <p>
    <strong>Result:</strong> tokens that genuinely need Expert 1 stay put, ambiguous tokens smoothly fill idle capacity, and zero batch-level auxiliary gradient pollutes \(W_g\).
  </p>
</section>

<table class="tbl small">
  <thead><tr><th>MoE generation</th><th>Expert granularity &amp; shared block</th><th>Batch load balancing</th><th>Gradient interference</th><th>Representative models</th></tr></thead>
  <tbody>
    <tr><td><strong>Gen 1 (coarse + aux loss)</strong></td><td>No shared expert (coarse 8–16 experts, or large top-1 pools)</td><td>Heavy \(\alpha \mathcal{L}_{\mathrm{aux}}\) added to loss (\(\alpha \approx 0.01\text{–}0.05\))</td><td>High (balancing gradient fights next-token loss)</td><td>Switch Transformer, Mixtral 8×7B</td></tr>
    <tr><td><strong>Gen 2 (fine-grained + shared + dynamic bias)</strong></td><td>64–384 narrow experts + always-on shared expert</td><td>Gradient-free bias \(b_i\) in top-\(k\) (plus tiny \(\alpha = 10^{-4}\) sequence guardrail)</td><td>Nearly zero (nudges routing boundaries only)</td><td>DeepSeek-V3 (671B / 37B), Kimi K2 (1T / 32B)</td></tr>
  </tbody>
</table>
<p>
  Not every 2025–2026 frontier MoE adopts all three Gen 2 pieces together: <strong>Qwen3-235B-A22B</strong> routes top-8 of 128 narrow experts with a global-batch auxiliary loss and no shared expert, while <strong>Llama 4 Maverick</strong> (400B / 17B) alternates dense layers with 128-expert MoE layers using top-1 routed plus 1 shared expert, and <strong>Kimi K2</strong> (1T / 32B) scales the DeepSeekMoE template to 384 routed experts (top-8) plus 1 shared expert.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>When not to use MoE: on-device and memory-constrained deployment</h4>
  <p>
    Sparse MoE is a supercomputer superpower, not a universal upgrade. While compact MoEs like Qwen3-30B-A3B (~18 GB at 4-bit) fit 24–32 GB workstations, a 1B–8B dense model still beats a larger MoE on phones and 8–16 GB laptops for three reasons:
  </p>
  <table class="tbl small">
    <thead><tr><th>Constraint</th><th>Sparse MoE (e.g., 47B total / 13B active)</th><th>Compact dense model (e.g., 3B–8B)</th><th>Deployment verdict</th></tr></thead>
    <tbody>
      <tr><td><strong>VRAM residency</strong></td><td>Must keep all 47B total weights in RAM/VRAM (24+ GB even at 4-bit)</td><td>Fits comfortably in 2–6 GB at 4-bit quantization</td><td>Dense wins whenever RAM/VRAM ceiling is tight</td></tr>
      <tr><td><strong>Batch-1 bandwidth &amp; kernels</strong></td><td>Irregular gather/scatter and frequent weight reloads if offloaded to SSD/CPU</td><td>Contiguous dense GEMMs saturate memory bandwidth cleanly</td><td>Dense delivers steadier low-latency tokens on edge hardware</td></tr>
      <tr><td><strong>Narrow single-domain fine-tuning</strong></td><td>Routers easily collapse onto 1–2 experts on small domain datasets</td><td>All parameters adapt smoothly with standard LoRA or SFT</td><td>Dense is simpler and safer for small, specialized tasks</td></tr>
    </tbody>
  </table>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">An 8-expert MoE router selects Experts 2 and 5 for a token, with raw logits \(H_2 = 1.0\) and \(H_5 = 2.0\). After subset renormalization, what is Expert 5's gating weight \(g_5\)?</p>
  <ul class="opts">
    <li>0.5000</li>
    <li>0.6667</li>
    <li data-ok>0.7311</li>
    <li>0.8808</li>
  </ul>
  <p class="why">
    Subset renormalization divides \(e^{2.0}\) by \(e^{1.0} + e^{2.0}\): simplifying gives \(\frac{1}{1 + e^{-1}} \approx \frac{1}{1 + 0.3679} \approx 0.7311\). (0.6667 omits the exponential and just takes \(2/(1+2)\).)
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">In Switch / GShard load balancing (\(\mathcal{L}_{\mathrm{aux}} = E \sum_{i=1}^E f_i P_i\)), why does the auxiliary term steer traffic back toward uniform expert usage?</p>
  <ul class="opts">
    <li data-ok>Treating \(f_i\) as a detached constant lets smooth \(P_i\) gradients push busy experts down</li>
    <li>Constraining every expert weight matrix to equal L2 norm forces identical batch loads</li>
    <li>Backpropagating directly through discrete top-\(k\) indices moves tokens off busy experts</li>
    <li>Cross-entropy loss vanishes automatically whenever each expert receives \(kT/E\) tokens</li>
  </ul>
  <p class="why">
    When hard counts track probabilities (\(f_i \approx kP_i\)), \(\sum (P_i - 1/E)^2 \ge 0\) shows \(\sum P_i^2\) hits its minimum \(1/E\) only under uniformity. Crucially, \(f_i\) is detached (stop-gradient), so the router gradient \(-\partial(\alpha \mathcal{L}_{\mathrm{aux}})/\partial P_i = -\alpha E f_i\) penalizes overloaded experts most heavily while sparing idle ones.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">A batch of \(T = 1{,}024\) tokens enters an \(E = 8\) MoE layer using top-2 routing (\(k = 2\)) with a capacity factor \(\mathrm{cf} = 1.25\). What is each expert's maximum token buffer \(C\)?</p>
  <ul class="opts">
    <li>128</li>
    <li>160</li>
    <li>256</li>
    <li data-ok>320</li>
  </ul>
  <p class="why">
    Plug directly into \(C = \mathrm{cf} \times \frac{k \cdot T}{E} = 1.25 \times \frac{2 \times 1{,}024}{8} = 1.25 \times 256 = 320\) tokens per expert.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In DeepSeek-V3's auxiliary-loss-free balancing, how is the dynamic per-expert bias \(b_i\) used and updated?</p>
  <ul class="opts">
    <li>Added to both top-\(k\) scores and weights \(g_i\), then updated by backpropagation</li>
    <li data-ok>Added only to top-\(k\) selection \(s_i + b_i\), omitted from \(g_i\), nudged by \(\pm\gamma\)</li>
    <li>Applied as a softmax temperature divisor in \(\mathcal{L}_{\mathrm{CE}}\) and decayed each epoch</li>
    <li>Added only to the shared expert's gate while leaving all 256 routed experts unbiased</li>
  </ul>
  <p class="why">
    Decoupling routing selection (\(s_i + b_i\)) from output weighting (pure \(s_i\)) lets the \(\pm \gamma\) load controller divert borderline tokens away from overloaded experts without injecting heavy batch-level balancing gradients into the language model.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Why does DeepSeekMoE pair an always-on shared expert with many narrow routed experts (e.g., top-8 of 256) rather than a few large experts (top-2 of 8)?</p>
  <ul class="opts">
    <li>It removes the router at inference time so layers run as dense matrix multiplies</li>
    <li>It reduces total GPU VRAM residency down to the 37B active parameter footprint</li>
    <li data-ok>Shared experts hold common knowledge once, freeing narrow experts for richer mixes</li>
    <li>It eliminates cross-GPU All-to-All traffic by keeping every token on its home GPU</li>
  </ul>
  <p class="why">
    Coarse MoEs duplicate basic grammar across every expert. Extracting shared experts removes that redundancy, while slicing routed experts finely raises available combinations from \(\binom{8}{2} = 28\) to \(\binom{256}{8} \approx 4.1 \times 10^{14}\) without blowing up active FLOPs per token.
  </p>
</div>
`

});
