/* content-en/12-moe.js — Module 12: Mixture-of-experts architecture */

COURSE.registerEn({

  id: "m12-moe",

  title: "Mixture of Experts",

  tags: ["Architecture", "MoE", "Advanced"],

  body: String.raw`
<p class="lead">
  Once a model reaches a hundred billion parameters, the compute cost of a dense FFN is unbearable both in pretraining and inference.
  Mixture of Experts (MoE) splits the feed-forward layer into several parallel sub-networks called experts,
  then gives every token a lightweight routing/gating network that dynamically activates only a tiny few experts each time (say Top-1 or Top-2).
  The result: <strong>"parameter count grows dozens of times, while per-token compute and latency stay constant"</strong>.
  This module takes apart MoE's gating math core and the load-balancing auxiliary loss, and writes out the full scratchpad calculation.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Beginner entry point and intuition</h4>
  <p>
    <strong>One-sentence analogy</strong>: a dense model is like a "general practitioner" who uses all their brain cells for every problem;
    MoE is like a "triage desk at a specialist clinic" — the triage desk (router) spends tiny effort glancing at the chart,
    sends the patient to two specialists, say cardiology and endocrinology (top-2), and the other dozens of departments do not participate at all this visit.
    The hospital's knowledge base is still encyclopedic, yet each patient's appointment lasts only as long as one department.<br />
    <strong>The key accounting difference</strong>: <strong>compute is counted by active parameters, VRAM by total parameters</strong>.
    MoE solves compute efficiency, at the price of harsh demands on VRAM capacity and cross-node communication (All-to-All).<br />
    <strong>What you can answer afterwards</strong>: why does the non-differentiable discrete sampling of top-k routing need an auxiliary loss?
    Why, after gating Softmax normalization, do you have to renormalize over the selected subset?
    How does a perfectly balanced distribution mathematically reach the auxiliary loss's global minimum?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core question</h4>
  <p>
    Why does naively trained MoE quickly fall into "expert collapse" — one or two experts swallow over 95% of a batch's tokens
    while the rest starve of gradients and become dead weight?
    And why can't you just use Argmax on the gating scores to pick experts and backpropagate end to end?
    Let us drill into the gating network's mathematics and work out every derivative and assignment probability on scratch paper.
  </p>
</section>

<h3>1. From dense FFN to sparse gated networks (sparse MoE)</h3>
<p class="bridge">
  <strong>Connecting back:</strong> everything so far covered dense models — every token passes through all parameters.
  <strong>What this section adds:</strong> a different idea — lots of parameters, but only a small fraction activated each time (MoE).
  <strong>How to read it:</strong> first separate "total parameters ≠ active parameters"; every account later in this section sits on that distinction.
</p>
<p>
  In a standard Transformer block, multi-head attention is followed by a feed-forward network: \(y = \mathrm{FFN}(x)\).
  In MoE that layer is replaced by \(E\) identically structured experts with independent weights \(\{E_1, E_2, \dots, E_E\}\)
  plus a parameterized router (gating network) \(G(x)\):
</p>
\[ y = \sum_{i=1}^E G(x)_i E_i(x) \]
<p>
  Here \(G(x) \in \mathbb{R}^E\) is a sparse weight vector with exactly \(k\) nonzero entries (usually \(k \ll E\), say \(E=8, k=2\) or \(E=64, k=8\)).
</p>

<table class="tbl small">
  <thead><tr><th>Architecture</th><th>Total parameters \(N_{\text{total}}\)</th><th>Active parameters per token \(N_{\text{active}}\)</th><th>Forward FLOPs / token</th><th>Physical VRAM residency</th></tr></thead>
  <tbody>
    <tr><td><strong>Dense base</strong></td><td>\(N\)</td><td>\(N\)</td><td>\(2N\)</td><td>\(N \times \text{bytes}\)</td></tr>
    <tr><td><strong>Classic MoE (e.g. Mixtral 8x7B)</strong></td><td>\(46.7\text{ B}\)</td><td>\(12.9\text{ B}\)</td><td>About the same as a 13B dense model</td><td>Must load all 46.7B weights</td></tr>
    <tr><td><strong>Fine-grained MoE (DeepSeekMoE)</strong></td><td>\(671\text{ B}\)</td><td>\(37\text{ B}\)</td><td>About the same as a 37B dense model</td><td>Distributed VRAM sharding across a multi-machine cluster</td></tr>
  </tbody>
</table>

<h3>2. Charles's scratchpad: top-2 routing and gating renormalization by hand</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know MoE means "many parameters, only a small part activated each time."
  <strong>What this section adds:</strong> actually compute the gate — softmax, top-k, then renormalize over the selected experts.
  <strong>How to read it:</strong> follow the \(H=[1.2,0.5,2.8,-0.1]\) numbers on scratch paper; renormalization is the crux, do not skip it.
</p>
<p>
  Here is the scratchpad order for Charles: fix the input dimension and expert count first,
  then trace the gating linear map, softmax activation, top-k discrete mask truncation, and the crucial <strong>subset renormalization</strong>.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad A: setup and notation</h4>
  <p>
    <strong>Setup 1 (gating score network):</strong>
    let a token's hidden representation input be a row vector \(x \in \mathbb{R}^{1 \times d_{\text{in}}}\).
    The gating routing weight matrix is \(W_g \in \mathbb{R}^{d_{\text{in}} \times E}\) (no bias in this example).
    The router's forward map produces the unnormalized raw logit score vector \(H \in \mathbb{R}^{1 \times E}\):
  </p>
  \[ H = x W_g = [H_1, H_2, \dots, H_E] \]
  <p>
    <strong>Setup 2 (full-set softmax probability distribution):</strong>
    apply standard softmax over all expert dimensions, giving the prior routing probability distribution over all experts \(P \in \mathbb{R}^{1 \times E}\):
  </p>
  \[ P_i = \mathrm{softmax}(H)_i = \frac{\exp(H_i)}{\sum_{j=1}^E \exp(H_j)}, \qquad \sum_{i=1}^E P_i = 1 \]
  <p>
    <strong>Setup 3 (top-k discrete mask and selected expert set):</strong>
    let the number of activated experts be \(k\) (\(1 \le k < E\)). Define the expert-selection operator:
  </p>
  \[ \mathcal{T} = \mathrm{TopK}(H, k) = \Big\{ i \in \{1, \dots, E\} \;\Big|\; \mathrm{rank}(H_i) \le k \Big\} \]
  <p>
    <strong>Setup 4 (re-normalized gating weights):</strong>
    if you used the raw softmax probabilities \(P_i\) directly, having selected only \(k\) components leaves \(\sum_{i \in \mathcal{T}} P_i < 1\),
    which needlessly weakens the forward signal variance. So normalize once more over the selected subset \(\mathcal{T}\):
  </p>
  \[ g_i = \begin{cases} \dfrac{\exp(H_i)}{\sum_{j \in \mathcal{T}} \exp(H_j)}, & i \in \mathcal{T} \\ 0, & i \notin \mathcal{T} \end{cases} \]
  <p>
    After this normalization, the activated experts' weights satisfy the convex-combination condition: \(\sum_{i \in \mathcal{T}} g_i = 1\).
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad B: one full routing pass with the tiniest numbers</h4>
  <p>
    Take the leanest possible set on scratch paper:
    input dimension \(d=4\), total experts \(E=4\), activated experts \(k=2\) (top-2 routing).
  </p>
  <p>
    <strong>Plug in concrete values:</strong>
    after one token passes through the gating matrix multiply, the raw logit score vector is:
  </p>
  \[ H = [H_1, H_2, H_3, H_4] = [1.2, \; 0.5, \; 2.8, \; -0.1] \]
  <p><strong>Scratch step 1: sort values and lock the top-2 discrete set</strong></p>
  <p>
    Sort by component size:
  </p>
  \[ H_3 = 2.8 > H_1 = 1.2 > H_2 = 0.5 > H_4 = -0.1 \]
  <p>
    The two highest-scoring components are item 3 and item 1.
    So the top-2 selected expert index set is:
  </p>
  \[ \mathcal{T} = \{1, 3\} \]
  <p>
    Unselected experts 2 and 4 (index set \(\{2, 4\}\)) are masked to 0 and skipped entirely in the forward pass.
  </p>
  <p><strong>Scratch step 2: hand-compute the full softmax distribution (as a global reference)</strong></p>
  <p>
    First compute each component's natural exponential (4 decimals):
  </p>
  <ul>
    <li>\(\exp(H_1) = e^{1.2} \approx 3.3201\)</li>
    <li>\(\exp(H_2) = e^{0.5} \approx 1.6487\)</li>
    <li>\(\exp(H_3) = e^{2.8} \approx 16.4446\)</li>
    <li>\(\exp(H_4) = e^{-0.1} \approx 0.9048\)</li>
  </ul>
  <p>
    Sum all exponentials to get the partition function:
  </p>
  \[ S_{\text{all}} = \sum_{j=1}^4 \exp(H_j) = 3.3201 + 1.6487 + 16.4446 + 0.9048 = 22.3182 \]
  <p>
    So the full softmax probability vector \(P = [P_1, P_2, P_3, P_4]\) is:
  </p>
  \[ P_1 = \frac{3.3201}{22.3182} \approx 0.1488, \qquad P_2 = \frac{1.6487}{22.3182} \approx 0.0739 \]
  \[ P_3 = \frac{16.4446}{22.3182} \approx 0.7368, \qquad P_4 = \frac{0.9048}{22.3182} \approx 0.0405 \]
  <p>
    Check normalization: \(0.1488 + 0.0739 + 0.7368 + 0.0405 = 1.0000\).
  </p>
  <p><strong>Scratch step 3: subset exponential partition and renormalized weights \(g\)</strong></p>
  <p>
    Add up exponentials only for the selected set \(\mathcal{T} = \{1, 3\}\):
  </p>
  \[ S_{\mathcal{T}} = \exp(H_1) + \exp(H_3) = 3.3201 + 16.4446 = 19.7647 \]
  <p>
    Renormalized gating weights \(g_1\) and \(g_3\):
  </p>
  \[ g_1 = \frac{\exp(H_1)}{S_{\mathcal{T}}} = \frac{3.3201}{19.7647} \approx 0.1680 \]
  \[ g_3 = \frac{\exp(H_3)}{S_{\mathcal{T}}} = \frac{16.4446}{19.7647} \approx 0.8320 \]
  <p>
    Unselected experts: \(g_2 = 0, \; g_4 = 0\).
    Check the weight sum: \(g_1 + g_3 = 0.1680 + 0.8320 = 1.0000\).
  </p>
  <p><strong>Scratch step 4: assemble the final output</strong></p>
  <p>
    Let the four experts' forward results for input \(x\) be vectors \(E_1(x), E_2(x), E_3(x), E_4(x) \in \mathbb{R}^{1 \times d}\).
    The MoE layer's output is the weighted linear combination:
  </p>
  \[ y = 0.1680 \cdot E_1(x) + 0.8320 \cdot E_3(x) \]
  <p>
    <strong>Look back:</strong> throughout this flow, experts 2 and 4's FFN parameter matrices never took part in the forward matrix multiply,
    and backward does not need to allocate activation-gradient VRAM for them either. Input is dynamically split by routing, and compute cost is halved.
  </p>
</section>

<h3>3. Load-balancing auxiliary loss: algebraic derivation and minimum analysis</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know what the gate looks like and what renormalization does.
  <strong>What this section adds:</strong> add a constraint to the gate, forcing it to spread tokens evenly across experts.
  <strong>How to read it:</strong> the key is the extremum result \(L_{\text{aux}} \ge \alpha k\) — it explains why "expert collapse" gets punished; the derivation can wait for the second pass.
</p>
<p>
  In real training, if you only give the main task loss (say cross-entropy), the router easily slides into a <strong>self-reinforcing Matthew effect (winner-take-all collapse)</strong>:
  an expert that happens to score slightly higher at init gets selected and updated more often, fits faster than the others,
  the router grows ever fonder of it, and eventually 99% of tokens flood into one expert — MoE degrades into a small dense model.
  To flatten the load across experts you need a differentiable auxiliary loss (load balancing auxiliary loss).
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratchpad C: auxiliary loss definition and the covariance-expansion minimum proof</h4>
  <p>
    Let the current training batch contain \(T\) tokens, the model have \(E\) experts, and the routing strategy be top-k.
  </p>
  <p><strong>Step 1: define two statistical vectors within the batch</strong></p>
  <ul>
    <li>
      <strong>Statistic 1: assignment frequency density vector \(f \in \mathbb{R}^E\) (the non-differentiable hard assignment ratio):</strong>
      <br />
      Count the fraction of all routing decisions that expert \(i\) was actually selected in this batch of \(T\) tokens:
      \[ f_i \triangleq \frac{1}{T} \sum_{t=1}^T \mathbb{I}(i \in \mathcal{T}_t) \]
      Each token selects exactly \(k\) experts, so total assignments are \(k T\), and the component sum is always:
      \[ \sum_{i=1}^E f_i = \frac{1}{T} \sum_{t=1}^T \sum_{i=1}^E \mathbb{I}(i \in \mathcal{T}_t) = \frac{1}{T} \sum_{t=1}^T k = k \]
    </li>
    <li>
      <strong>Statistic 2: average gating probability vector \(P \in \mathbb{R}^E\) (the smooth differentiable soft-probability average):</strong>
      <br />
      Take the arithmetic mean over the batch of the probability \(p_{t, i}\) that each token assigns to expert \(i\) under full softmax:
      \[ P_i \triangleq \frac{1}{T} \sum_{t=1}^T p_{t, i} = \frac{1}{T} \sum_{t=1}^T \frac{\exp(H_{t, i})}{\sum_{j=1}^E \exp(H_{t, j})} \]
      Each token's softmax probabilities sum to 1, so this vector's component sum is always:
      \[ \sum_{i=1}^E P_i = \frac{1}{T} \sum_{t=1}^T \sum_{i=1}^E p_{t, i} = \frac{1}{T} \sum_{t=1}^T 1 = 1 \]
    </li>
  </ul>
  <p><strong>Step 2: construct the auxiliary loss (Switch / GShard auxiliary loss)</strong></p>
  <p>
    The standard load-balancing auxiliary loss is the inner product of assignment density \(f\) and gating probability \(P\), scaled by \(E\):
  </p>
  \[ \mathcal{L}_{\mathrm{aux}} \triangleq \alpha \cdot E \sum_{i=1}^E f_i P_i = \alpha \cdot E \, \langle f, P \rangle \]
  <p>
    where \(\alpha > 0\) is the auxiliary loss weight hyperparameter (engineering common range \(\alpha \in [0.01, 0.05]\)).
    <strong>The differentiability trick is right here:</strong> when building the graph, treat \(f_i\) as a constant with no gradient (detached / stop gradient),
    and let all gradient flow back to router weights \(W_g\) through the smooth soft probability \(P_i\).
  </p>
  <p><strong>Step 3: why is perfect balance the theoretical minimum?</strong></p>
  <p>
    <strong>Theorem:</strong> under constraints \(\sum_{i=1}^E f_i = k\) and \(\sum_{i=1}^E P_i = 1\),
    if and only if every expert is selected with equal probability and actual assignment is completely equal, that is:
  </p>
  \[ f_1 = f_2 = \dots = f_E = \frac{k}{E}, \qquad P_1 = P_2 = \dots = P_E = \frac{1}{E} \]
  <p>
    the inner product \(\sum_{i=1}^E f_i P_i\) reaches its global minimum \(\frac{k}{E}\), giving auxiliary loss:
  </p>
  \[ \mathcal{L}_{\mathrm{aux}}^{\mathrm{ideal}} = \alpha \cdot E \cdot \left( \sum_{i=1}^E \frac{k}{E} \cdot \frac{1}{E} \right) = \alpha \cdot E \cdot \left( E \cdot \frac{k}{E^2} \right) = \alpha \cdot k \]
  <p>
    <strong>Proof (covariance expansion):</strong>
    write the covariance of the two discrete variables \(f\) and \(P\):
  </p>
  \[ \mathrm{Cov}(f, P) = \frac{1}{E} \sum_{i=1}^E (f_i - \bar{f})(P_i - \bar{P}) = \frac{1}{E} \sum_{i=1}^E f_i P_i - \bar{f}\bar{P} \]
  <p>
    Both means are fixed algebraic constants:
  </p>
  \[ \bar{f} = \frac{1}{E} \sum_{i=1}^E f_i = \frac{k}{E}, \qquad \bar{P} = \frac{1}{E} \sum_{i=1}^E P_i = \frac{1}{E} \]
  <p>
    Rewrite the inner product in covariance form:
  </p>
  \[ \sum_{i=1}^E f_i P_i = E \cdot \bar{f}\bar{P} + E \cdot \mathrm{Cov}(f, P) = \frac{k}{E} + E \cdot \mathrm{Cov}(f, P) \]
  <p>
    <strong>Positive correlation and the minimum:</strong>
    \(f_i\) is the top-k discrete indicator picked from softmax probabilities; the larger \(P_i\), the higher the selection frequency \(f_i\).
    So \(f\) and \(P\) are naturally positively correlated, and covariance is always nonnegative:
  </p>
  \[ \mathrm{Cov}(f, P) \ge 0 \]
  <p>
    Only when \(f_i\) and \(P_i\) both degenerate into constants (\(f_i = \bar{f} = k/E\) and \(P_i = \bar{P} = 1/E\)) does covariance become zero \(\mathrm{Cov}(f, P) = 0\), and the inner product reach its absolute infimum:
  </p>
  \[ \sum_{i=1}^E f_i P_i \ge \frac{k}{E} \implies \mathcal{L}_{\mathrm{aux}} \ge \alpha k \]
  <p><strong>Scratch step 4: an extreme counter-example (how much the loss grows under collapse)</strong></p>
  <p>
    Let \(E=8, k=2\). Perfect balance gives:
    \(\mathcal{L}_{\mathrm{aux}} = \alpha \cdot 8 \cdot [8 \times (2/8 \times 1/8)] = 2\alpha\).
    Total collapse: all tokens flood into experts 1 and 2 (half each), the other 6 starve:
    \(f = [1, 1, 0, 0, 0, 0, 0, 0]\), and gating probabilities collapse too, \(P = [0.5, 0.5, 0, 0, 0, 0, 0, 0]\).
    Plug into the auxiliary loss:
  </p>
  \[ \mathcal{L}_{\mathrm{aux}}^{\mathrm{collapse}} = \alpha \cdot 8 \cdot \left( 1 \times 0.5 + 1 \times 0.5 + 0 \right) = \alpha \cdot 8 \cdot (1.0) = 8\alpha \]
  <p>
    <strong>Conclusion:</strong> the auxiliary loss under collapse is \(8\alpha / 2\alpha = 4\) times the ideal uniform state (exactly \(E/k\)).
    The optimizer, along \(-\nabla_{P_i} \mathcal{L}_{\mathrm{aux}} = -\alpha E f_i\), applies a big downward push to overloaded experts
    and no penalty at all to idle ones (\(f_i = 0\)), pushing flow back toward an even split.
  </p>
</section>

<h3>4. Expert capacity, token dropping, and cross-node communication (All-to-All)</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you can now compute the gate and know what expert collapse is.
  <strong>What this section adds:</strong> land dynamic routing on real hardware — VRAM must be pre-allocated, hence a capacity ceiling.
  <strong>How to read it:</strong> capacity factor and token dropping are a cause-and-effect pair; understand that much, and leave All-to-All details for the second pass.
</p>
<p>
  In distributed training and inference clusters, different experts usually sit on different GPUs (expert parallelism, EP),
  which brings a few unavoidable issues:
</p>
<ul>
  <li><strong>Expert capacity factor:</strong>
    to prevent a single card from running out of VRAM, the system sets a capacity ceiling per expert:
    \[ C = \mathrm{capacity\_factor} \times \left( \frac{k \cdot T}{E} \right) \]
    when tokens assigned to an expert exceed \(C\), the excess triggers <strong>token dropping (skip the FFN compute, pass through the residual)</strong>, and that information is lost.
  </li>
  <li><strong>All-to-All collective communication:</strong>
    MoE's communication bottleneck is <code>All-to-All</code>: each card shuffles its local tokens by routing destination and sends them to the cards holding the matching experts,
    then runs <code>All-to-All</code> again to pull results back.
  </li>
</ul>

<h3>5. Core algebra micro-operator: a lightweight top-2 sparse gating network</h3>
<p>
  The expression below strings together gating computation, top-2 index extraction, renormalization, and auxiliary loss definition (a runnable PyTorch version is in the matching experiment in Appendix F):
</p>

<p><strong>MoE sparse gating routing micro-operator:</strong></p>
<p>\[ H(x) = \sum_{i \in \text{Top-}k(G(x))} G(x)_i \cdot E_i(x), \quad G(x) = \text{ReNormalize}\big(\text{Top-}k(\text{Softmax}(x W_g), k)\big) \]</p>
<p>
  <strong>Line-by-line algebra</strong>: each token's input representation \(x\) is first multiplied by the gating projection matrix \(W_{\text{gate}}\), and after softmax gives assignment probabilities over all candidate experts (say 8); <code>torch.topk</code> picks the 2 highest-probability expert indices <code>indices</code> and weight coefficients <code>gates</code>, and unselected experts take no part in floating-point forward compute — capacity grows while compute does not.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Three common traps when implementing MoE</h4>
  <ol>
    <li><strong>Capacity factor set too small</strong>: load swings wildly early in training, and too tight a cap drops over 15% of tokens outright, making the loss curve oscillate violently. Mitigation: set <code>capacity_factor=1.25~1.5</code> during training, or use dropless routing.</li>
    <li><strong>Auxiliary loss weight \(\alpha\) too large or too small</strong>: \(\alpha < 0.001\) cannot stop Matthew collapse; \(\alpha > 0.1\) lets the auxiliary loss overpower the main cross-entropy, and the router, desperate for perfect uniformity, shoves math tokens into the poetry expert.</li>
    <li><strong>Cross-node bandwidth is the most overlooked link</strong>: expert parallelism across machines runs All-to-All constantly; if the interconnect is only ordinary gigabit Ethernet or PCIe 4.0, communication latency eats every FLOP MoE saved.</li>
  </ol>
</section>

<h3>6. Frontier evolution: DeepSeekMoE shared experts and auxiliary-loss-free balancing</h3>
<p class="bridge">
  <strong>Connecting back:</strong> Section 3's auxiliary loss \(\mathcal{L}_{\text{aux}}\) stopped expert collapse, but left a stubborn conflict — the stronger the balance term, the more the main task drops.
  <strong>What this section adds:</strong> two designs that genuinely changed the industry — <strong>fine-grained + shared experts</strong>, and DeepSeek-V3's <strong>auxiliary-loss-free dynamic bias routing</strong>.
  <strong>How to read it:</strong> focus on the step "moving load balancing out of the gradient" — you will want to slap the table when you get it.
</p>
<p>
  <strong>Real-world anchor</strong>: <strong>DeepSeek-V3 (671B total / 37B active)</strong> configures each layer with <strong>256 fine-grained routing experts (Top-8 each time) + 1 always-on shared expert</strong>, and trained a base model matching closed-source flagships with only about 2.788M H800 GPU-hours. It relies on the two scalpels below:
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Aha 1: why does Mixtral 8x7B have "knowledge redundancy," and what knot do shared experts untie?</h4>
  <p>
    Picture a hospital with only 8 big departments (like Mixtral's coarse-grained 8-choose-2). Every department must take blood pressure, write the chart, and prescribe basic fever medicine itself — so <strong>all 8 experts' weights are stuffed with the same general knowledge: English grammar, common punctuation, basic logic</strong>, wasting parameter capacity!
  </p>
  <p>
    <strong>DeepSeekMoE's fix</strong>: extract the "public infrastructure" into <strong>always-on shared experts</strong> — whatever token arrives, it <em>always</em> goes through the shared expert; meanwhile the remaining experts are sliced fine (say pick 8 out of 256 small experts).
    The shared expert takes on all general grammar and common sense, leaving the 256 fine-grained routing experts free to specialize 100% in narrow knowledge (LaTeX formulas, Python async syntax, reaction mechanisms). Parameter efficiency leaps.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Aha 2: auxiliary-loss-free balancing — why "charging a toll" beats "redrawing the map"</h4>
  <p>
    Traditional Switch / GShard MoE adds \(\alpha \mathcal{L}_{\text{aux}}\) into total loss, which essentially <strong>distorts the language model's gradient</strong>: to satisfy balance, backprop forcibly pushes math tokens to the poetry expert. Large \(\alpha\) hurts performance, small \(\alpha\) collapses — a permanent tightrope walk.
  </p>
  <p>
    <strong>DeepSeek-V3's core insight (completely decouple "who to pick" from "how much weight to give"!)</strong>:
    maintain a dynamic scalar bias \(b_i\) for each expert \(i\) that <strong>does not participate in backpropagation</strong> (starts at 0):
  </p>
  <ul>
    <li><strong>When picking top-\(k\) experts, look at the biased score</strong>: \(\mathcal{T} = \mathrm{TopK}(s_i + b_i,\; k)\), where \(s_i = \mathrm{sigmoid}(x W_{g,i})\);</li>
    <li><strong>When computing the output weighted sum, use only the pure original score \(s_i\)</strong>: \(g_i = \dfrac{s_i}{\sum_{j \in \mathcal{T}} s_j}\) (<strong>\(b_i\) never mixes into output weights and sends no interfering gradient into the model!</strong>);</li>
    <li><strong>After each batch, nudge \(b_i\) by load</strong>: if expert \(i\) was overloaded this batch (got more tokens than average), lower its threshold a bit \(b_i \leftarrow b_i - \gamma\); if expert \(i\) was idle, raise it \(b_i \leftarrow b_i + \gamma\) (typical step \(\gamma = 0.001\)).</li>
  </ul>
  <p>
    <strong>Everyday analogy</strong>: it is like <strong>dynamic tidal tolling</strong> on a highway — if Lane 1 backs up, the system only nudges Lane 1's toll slightly higher (\(b_1\) gets smaller), naturally diverting borderline hesitant cars onto open Lane 2; meanwhile the road design itself (language-model gradients) and vehicle speeds (pure gating weights \(s_i\)) stay completely unpolluted!
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Hand calc: how dynamic bias \(b_i\) painlessly rescues an overloaded expert</h4>
  <p>
    Let \(E = 4,\; k = 1\) (top-1 for easy arithmetic). A token's pure affinity scores for 4 experts (after sigmoid) are:
    \(s = [0.62,\; 0.58,\; 0.20,\; 0.15]\).
    Expert 1 is badly overloaded, and the controller has set bias \(b = [-0.10,\; +0.05,\; +0.03,\; +0.02]\):
  </p>
  <ol>
    <li><strong>Compute routing decision scores \(s_i + b_i\)</strong>: \([0.52,\; \mathbf{0.63},\; 0.23,\; 0.17]\) → <strong>expert 2 is selected</strong> (a borderline token that nearly squeezed into overloaded expert 1 is smoothly diverted to the equally capable expert 2, since their pure scores differ by only 0.04).</li>
    <li><strong>Now a "die-hard" token</strong>: \(s' = [0.95,\; 0.20,\; 0.15,\; 0.10]\). With the same bias this gives \([\mathbf{0.85},\; 0.25,\; 0.18,\; 0.12]\) → still firmly routed to expert 1!</li>
    <li><strong>Compute output weights</strong>: no matter who is selected, forward output weights use only pure \(s_i\), never \(b_i\), and total loss has \(\mathcal{L}_{\text{aux}} = 0\) — <strong>die-hard tokens that truly need expert 1 are unaffected, while ambiguous edge tokens automatically fill the load gaps</strong>.</li>
  </ol>
</section>

<table class="tbl small">
  <thead><tr><th>MoE generation</th><th>Expert granularity and shared structure</th><th>Load-balancing mechanism</th><th>Gradient interference</th><th>Representative models</th></tr></thead>
  <tbody>
    <tr><td><strong>Gen 1 (coarse + auxiliary loss)</strong></td><td>8–16 big experts, no shared expert</td><td>\(\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{aux}}\)</td><td>High (balancing gradient fights language-modeling gradient directly)</td><td>Switch Transformer, Mixtral 8x7B</td></tr>
    <tr><td><strong>Gen 2 (fine-grained + shared + no auxiliary loss)</strong></td><td>64–256 fine experts + always-on shared expert</td><td>Dynamic bias \(b_i\) added only during top-\(k\) selection, not to the loss function</td><td>Nearly zero (only nudges routing boundaries, does not pollute main-task gradient)</td><td>DeepSeek-V3 (671B/37B)</td></tr>
  </tbody>
</table>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">An MoE model has 8 experts; after logit selection only experts 1 and 3 remain, with raw scores \(H_1 = 1.2, H_3 = 2.8\). After renormalization, the gating weight \(g_3\) for expert 3 is closest to?</p>
  <ul class="opts">
    <li>0.7368</li>
    <li data-ok>0.8320</li>
    <li>0.5000</li>
    <li>0.9048</li>
  </ul>
  <p class="why">
    Scratchpad: subset exponential sum is \(e^{1.2} + e^{2.8} \approx 3.3201 + 16.4446 = 19.7647\), so after renormalization \(g_3 = 16.4446 / 19.7647 \approx 0.8320\). The 0.7368 is the original global softmax probability over all 4 experts; without subset renormalization the selected experts' weights do not sum to 1, which decays signal variance.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">In deriving the MoE auxiliary load-balancing loss \(\mathcal{L}_{\mathrm{aux}} = \alpha E \sum_{i=1}^E f_i P_i\), why does the loss hit its theoretical minimum when all experts are perfectly balanced?</p>
  <ul class="opts">
    <li>Because in balance all experts' weight matrices have equal parameters</li>
    <li data-ok>Because expanding the inner product into mean and covariance terms gives \(\sum f_i P_i = k/E + E \cdot \mathrm{Cov}(f, P)\), and hard assignment is positively correlated with gating probability so \(\mathrm{Cov}(f, P) \ge 0\); covariance is zero only under perfect uniformity, giving the minimum</li>
    <li>Because cross-entropy loss is always zero in balance</li>
    <li>Because softmax's derivative is everywhere zero in balance</li>
  </ul>
  <p class="why">
    The key: means \(\bar{f} = k/E\) and \(\bar{P} = 1/E\) are fixed algebraic constants, so the inner product's variation depends entirely on covariance \(\mathrm{Cov}(f, P)\). High-probability experts are more likely to be assigned, so the correlation is nonnegative and covariance is nonnegative; at uniform distribution covariance is 0, reaching the global infimum.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">In DeepSeek-V3's auxiliary-loss-free balancing, at which step is the dynamic bias \(b_i\) used?</p>
  <ul class="opts">
    <li>Added both to top-\(k\) selection scores and final expert output weights \(g_i\), with backpropagation on \(b_i\)</li>
    <li data-ok>Only added to top-\(k\) selection scores \(s_i + b_i\) to decide which experts to pick; output weights still use pure scores \(s_i\), and \(b_i\) is updated by directly adding/subtracting \(\gamma\) from each batch's load, producing no auxiliary-loss gradient</li>
    <li>Added to the cross-entropy loss in place of the temperature coefficient</li>
    <li>Used only for shared experts, not routing experts</li>
  </ul>
  <p class="why">
    Decoupling "routing selection" (using \(s_i + b_i\)) from "output weighting" (using pure \(s_i\)) is the heart of auxiliary-loss-free balancing: it monitors overload/underload to tune \(b_i\), flattening load steadily while completely removing the traditional \(\alpha \mathcal{L}_{\text{aux}}\) interference with main-task gradients.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">What problem does DeepSeekMoE's "always-on shared experts" plus "fine-grained routing experts" mainly solve?</p>
  <ul class="opts">
    <li>Letting inference turn off the router entirely</li>
    <li data-ok>Centralizing cross-domain general grammar and common sense in shared experts, so each routing expert doesn't have to store the same general knowledge, letting routing experts focus on narrow domains</li>
    <li>Reducing total MoE VRAM to the size of active parameters</li>
    <li>Making All-to-All communication volume zero</li>
  </ul>
  <p class="why">
    In coarse-grained MoE, every token needs basic grammar and general reasoning, so different experts are forced to learn the same common sense separately — severe knowledge redundancy. Extracting shared experts leaves routing experts responsible only for specialized differentiating knowledge, greatly improving parameter efficiency.
  </p>
</div>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Using Charles's Glass Player and crossfade as an example (a model for later judgement)</h4>
  <p>
    <strong>Conclusion: for a local music player (Glass Player) fitting audio fade curves, do not introduce MoE.</strong>
  </p>
  <table class="tbl small">
    <thead><tr><th>Dimension</th><th>MoE mixture of experts</th><th>Dense small model (e.g. 0.5B–1.5B dense)</th><th>Crossfade audio engineering verdict</th></tr></thead>
    <tbody>
      <tr><td><strong>VRAM</strong></td><td>Huge total parameters (all expert matrices must reside)</td><td>Compact (0.5B needs only 1 GB VRAM)</td><td>A local player must be memory-friendly; MoE's VRAM cost is unacceptable</td></tr>
      <tr><td><strong>Compute latency</strong></td><td>Branch prediction, dynamic gather/scatter, irregular memory access</td><td>Contiguous tensor multiplies, matrix accelerators stay full</td><td>Audio playback needs millisecond real-time scheduling; dense model throughput is steadier</td></tr>
      <tr><td><strong>Use case</strong></td><td>Very-large-scale general encyclopedic knowledge (code, law, medicine)</td><td>Dense numeric regression and smooth curve prediction in a specific vertical</td><td>Crossfade is fitting continuous power spectra and acoustic features — no need for multi-domain sparse triage</td></tr>
    </tbody>
  </table>
</section>
`

});
