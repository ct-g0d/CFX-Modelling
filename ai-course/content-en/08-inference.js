/* content-en/08-inference.js — Module 08: Inference, Serving & Cost */

COURSE.registerEn({

  id: "m8",

  title: "Inference & Serving",

  tags: ["Engineering", "Serving", "Essential"],

  body: String.raw`
<p class="lead">
  You train once, then run inference millions of times. Inference decides your product feel, your cloud bill, and whether the model can run locally at all.
  This module covers sampling, quantization, batching, plus one mechanism that will be crucial in Module 24: <strong>prefix caching</strong>.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>0.5 Prefill and Decode: Two Bottlenecks in the Same Model</h4>
<p>
  Inference does not run at a single speed. <strong>Prefill</strong> reads the entire prompt in one go — it is packed with large matrix multiplications and is usually compute-bound. <strong>Decode</strong> generates just one token per step, yet has to re-read the model weights and the existing KV cache every single time — so it is usually memory-bandwidth-bound.
  That explains why "time to first token" and "tokens generated per second" must be measured separately.
</p>
<table class="tbl small">
  <thead><tr><th>Stage</th><th>Input</th><th>Main cost</th><th>Practical optimizations</th></tr></thead>
  <tbody>
    <tr><td>Prefill</td><td>Full prompt</td><td>Large matrix multiplies, building KV cache</td><td>Batching, prompt reuse, prefix caching</td></tr>
    <tr><td>Decode</td><td>Previous token</td><td>Moving weights, reading KV cache</td><td>Quantization, continuous batching, shorter context</td></tr>
  </tbody>
</table>
  <h4><span class="ic">✓</span>Entry point for beginners</h4>
  <p>
    <strong>Core bottleneck</strong>: autoregressive inference splits into compute-bound <strong>Prefill</strong> (processing the prompt in parallel) and memory-bandwidth-bound <strong>Decode</strong> (generating one token per step).
    Serving throughput and latency depend on continuous batching, KV Cache memory management, and weight/activation quantization.<br />
    <strong>Key takeaway</strong>: during Decode, <strong>arithmetic intensity</strong> (compute operations performed per byte read from memory) is very low; almost all latency is spent <em>streaming model weights and the KV Cache from GPU High-Bandwidth Memory (HBM) into the compute cores</em>.<br />
    <strong>By the end, you can answer</strong>: why do temperature and top-p change output style? Why isn't serving 32 concurrent requests much slower than serving 1? Why does switching accounts invalidate the cache?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    With the exact same prompt, why is the second call noticeably faster and cheaper? Why does raising concurrency from 1 to 32 boost throughput dozens of times while latency barely moves?
    Why does 4-bit quantization cut VRAM to 1/4 while quality drops only a sliver? Behind all three questions sits the exact same set of inference engineering tricks.
  </p>
</section>

<h3>1. Sampling: From logits to text</h3>
<p class="bridge">
  <strong>From the previous section</strong>: the training chapters end here; from this point on we cover "how to actually use a model once it is trained."
  <strong>What this section adds</strong>: given the exact same probability distribution, using different rules to pick the next word.
  <strong>How to read it</strong>: three parameters each control one job — temperature controls sharpness, top-k controls candidate count, and top-p controls cumulative probability; learn what each one governs first.
</p>
<p>The model outputs logits \(z \in \mathbb{R}^{|\mathcal{V}|}\), and the decoding strategy decides how to pick the next token.</p>
<table class="tbl small">
  <thead><tr><th>Parameter</th><th>What it does</th><th>Typical value</th><th>Failure mode</th></tr></thead>
  <tbody>
    <tr><td>temperature \(T\)</td><td>\(p_i \propto \exp(z_i/T)\): \(T<1\) is sharper, \(T>1\) is more random</td><td>0.0–1.0</td><td>\(T\) too small → repetition; too large → gibberish</td></tr>
    <tr><td>top-k</td><td>Keep only the \(k\) highest-probability candidates</td><td>20–100</td><td>Cuts off sensible options when the distribution is flat</td></tr>
    <tr><td>top-p (nucleus sampling)</td><td>Keep the smallest set whose cumulative probability reaches \(p\)</td><td>0.9–0.95</td><td>Tuning alongside \(T\) easily cancels each other out</td></tr>
    <tr><td>min-p</td><td>Keep candidates with probability ≥ \(p_{\max}\cdot\)min-p</td><td>0.02–0.1</td><td>More adaptive than top-p, but less ecosystem support</td></tr>
    <tr><td>Repetition penalty</td><td>Discount the logits of tokens that have already appeared</td><td>1.0–1.15</td><td>Too high → broken grammar</td></tr>
  </tbody>
</table>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Roll the dice once first: what temperature actually squashes</h4>
  <p>Take three candidate logits \([2,\,1,\,0]\). At \(T = 0.5\), dividing first and then exponentiating gives \([4,\,2,\,0] \to [0.867,\,0.117,\,0.016]\), so face 1 comes up almost every time — that is why "too small a \(T\) causes repetition."</p>
  <p>At \(T = 2\), you get \([1,\,0.5,\,0] \to [0.506,\,0.307,\,0.186]\), where all three faces are nearly even and sampling turns into blind guessing — that is why "too large a \(T\) produces gibberish." At \(T = 1\), the original distribution \([0.665,\,0.245,\,0.090]\) stays intact.</p>
  <p>LLM payoff: use \(T = 0\) for extraction tasks (equivalent to greedy decoding, lowest latency and reproducible); start creative tasks at \(T = 0.7\), and tune only temperature or top-p at a time. Next, let's see how these three steps land in code.</p>
</section>
<p><strong>Sampling operator micro-kernel demo: temperature scaling and multinomial random sampling</strong></p>
<p>\[ P(w_{t} = i \mid w_{< t}) = \frac{\exp(z_i / T)}{\sum_{j \in \mathcal{V}_{\text{top-p}}} \exp(z_j / T)} \]</p>
<p>
  <strong>Line-by-line algebraic breakdown</strong>: the raw unnormalized scores <code>logits</code> are divided by temperature \(T\) (\(T < 1\) amplifies gaps to make outputs more deterministic, while \(T > 1\) flattens the distribution for richer variety); after Softmax maps them into probabilities, <code>torch.multinomial</code> samples randomly according to those weights so greedy decoding doesn't get stuck repeating the same sentence.
</p>
<p><strong>A common misconception</strong>: greedy decoding (\(T=0\)) does not mean "the most correct answer" — it only picks "the highest-probability step at each point."
On tasks that need variety (writing poetry, generating candidate solutions) greedy decoding degenerates; on tasks that need determinism (extraction, classification) it is the best choice.</p>

<h4>1.1 The geometric difference between top-p and top-k (work it out once by hand and it clicks)</h4>
<p>Suppose at one step the model outputs \(p = [0.50,\ 0.25,\ 0.15,\ 0.06,\ 0.04]\), giving cumulative probabilities \(0.50,\ 0.75,\ 0.90,\ 0.96,\ 1.00\).</p>
<table class="tbl small">
  <thead><tr><th>Strategy</th><th>Candidates kept</th><th>Renormalized distribution</th><th>Key trait</th></tr></thead>
  <tbody>
    <tr><td>top-k = 2</td><td>Top 2</td><td>[0.667, 0.333]</td><td>Fixed count; cuts off sensible options when the distribution is flat</td></tr>
    <tr><td>top-p = 0.90</td><td>Top 3 (cumulative hits 0.90 exactly)</td><td>[0.556, 0.278, 0.167]</td><td><strong>Adaptive</strong>: keeps fewer when sharp, keeps more when flat</td></tr>
    <tr><td>top-p = 0.95</td><td>Top 4 (cumulative 0.96 ≥ 0.95)</td><td>[0.521, 0.260, 0.156, 0.063]</td><td>More conservative, higher diversity</td></tr>
  </tbody>
</table>
<p>
  That is why top-p is called "nucleus sampling": it keeps only the small cluster of candidates forming the "nucleus" of probability mass, and the size of that nucleus adapts to the distribution.
  <strong>Practical advice</strong>: tuning temperature and top-p at the same time makes it very easy for them to fight each other — the standard move is to <em>tune only one</em>,
  or start from a battle-tested pair like "temperature 0.7 + top-p 0.9."
</p>

<h4>1.2 The math of quantization: an error bound you can put in a report</h4>
<p>Mainstream post-training quantization is <strong>group-wise affine quantization</strong>: group weights into blocks of \(g\) elements and map each group onto an integer grid.</p>
\[ w \approx s\,(q - z), \qquad s = \frac{w_{\max} - w_{\min}}{2^{b}-1} \]
<p>
  Here \(b\) is the bit-width, \(q\) is the quantized integer, and \(z\) is the zero-point. The maximum error is half a step size:
  \(\frac{s}{2} = \frac{w_{\max}-w_{\min}}{2(2^{b}-1)}\).
</p>
<p><strong>Plug in real numbers to feel it</strong>: if a group of weights lies in \([-1, 1]\) and we pick \(b = 4\) (16 grid points),
  the step size is \(s = 2/15 \approx 0.133\), and the max error is about 0.067 — roughly 3% relative scale.
  That is why 4-bit weights lose very little quality: the error is <em>bounded and uniform</em>, and quantization errors partially cancel out inside matrix multiplications.
</p>
<p>
  Then why is it so hard to push activations below 8-bit? Because activation distributions are <strong>not</strong> uniformly bounded:
  a handful of channels produce outlier values dozens of times larger than the median (the core finding of the LLM.int8 paper).
  If you squash the whole group into low bit-width, those outliers dominate the scale factor and crush every other element onto the exact same grid point.
  So the standard recipe is "quantize weights to 4-bit + keep activations at higher precision."
</p>

<h4>1.3 Continuous batching and PagedAttention: why throughput can multiply several times</h4>
<p>
  The waste in <strong>static batching</strong> comes from synchronous waiting: an entire batch has to wait for its longest sequence to finish generating before freeing VRAM,
  while shorter sequences finished long ago and leave their slots sitting idle. Continuous batching turns "a fixed batch" into "a continuously refilled queue" —
  the instant one sequence finishes, a new request takes its slot, so the GPU almost never idles.
</p>
<p>
  However, continuous batching requires the KV Cache to be <strong>dynamically allocated</strong>, whereas a naive implementation reserves a contiguous chunk of VRAM per sequence,
  creating severe fragmentation. The vLLM paper reports typical KV Cache waste of <strong>60%–80%</strong>;
  PagedAttention borrows virtual memory paging from operating systems, slicing the cache into fixed-size blocks mapped via a page table,
  cutting fragmentation to <strong>under 4%</strong> and directly unlocking several-fold higher concurrency.
</p>
<p><em>This lesson transfers well: whenever you hit "allocation failed even though plenty of VRAM is free" in your own projects, suspect fragmentation first, not capacity.</em></p>

<h4>1.4 Speculative decoding: why it gives a free speedup</h4>
<p>During decode, each step produces just one token, leaving GPU utilization tiny; yet <em>verifying</em> multiple candidate tokens can run in parallel (just like prefill). So:</p>
<ol>
  <li>Use a small, fast <strong>draft model</strong> to guess \(k\) tokens in a row.</li>
  <li>Use the large model in <strong>one single forward pass</strong> to verify all \(k\) positions in parallel.</li>
  <li>Accept correct guesses from left to right; at the first rejected position, replace it with the large model's sampled token, then repeat.</li>
</ol>
<p>
  Using rejection sampling, you can prove that <strong>the output distribution is identical to sampling directly from the large model</strong> — it doesn't change the answers, it just gets them faster.
  The speedup depends on the draft model's hit rate: the higher the hit rate and the larger \(k\), the bigger the win;
  if the hit rate is low, the verification compute goes to waste. That is also why the draft model must share a similar style with the target model.
</p>

<h4>1.5 Structured outputs &amp; constrained decoding (grammar logit masking)</h4>
<p>
  Production apps often need <strong>100% valid JSON or exact tool-call schemas</strong>; asking nicely in the prompt ("output JSON only") still fails 1%–5% of the time with stray commas or commentary that crashes downstream parsers.
  <strong>Constrained decoding</strong> solves this with the exact same \(-\infty\) trick as causal masking:
</p>
<ol>
  <li>Compile the target <strong>JSON Schema</strong> or grammar into a finite-state machine (FSM);</li>
  <li>Track the current state after each emitted token and look up the mask of syntactically legal next tokens;</li>
  <li>Set every illegal token's logit to \(-\infty\) before softmax (forcing its probability to exactly 0) and sample only from valid continuations.</li>
</ol>
<p>
  <strong>Real-world usage</strong>: OpenAI's <strong>Structured Outputs</strong>, <strong>vLLM Guided Decoding</strong>, and <strong>Outlines / xgrammar</strong> all use grammar masking to push JSON syntax errors to 0%. One practical caveat: tight formatting constraints can hurt reasoning quality if applied too early — which is why production schemas often put a free-text <code>reasoning</code> field first and the constrained answer field last.
</p>

<h3>2. Quantization: Trading precision for VRAM and speed</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you already saw that every decode step has to stream the entire model through memory.
  <strong>What this section adds</strong>: storing weights in fewer bits — trading numerical precision for VRAM capacity and bandwidth.
  <strong>How to read it</strong>: hold onto the single formula "quantization error never exceeds half a step size"; look up the practical differences among int8 / int4 / NF4 in the table.
</p>
<table class="tbl small">
  <thead><tr><th>Scheme</th><th>Bit-width</th><th>VRAM (7B)</th><th>Quality impact</th><th>Use case</th></tr></thead>
  <tbody>
    <tr><td>fp16 / bf16</td><td>16</td><td>≈ 14 GB</td><td>Baseline</td><td>Training and high-quality inference</td></tr>
    <tr><td>int8 (LLM.int8 / bnb)</td><td>8</td><td>≈ 7 GB</td><td>Minimal</td><td>First choice when VRAM is tight</td></tr>
    <tr><td>int4 (NF4)</td><td>4</td><td>≈ 4 GB</td><td>Small to moderate</td><td>QLoRA fine-tuning, consumer GPUs</td></tr>
    <tr><td>GPTQ / AWQ</td><td>4</td><td>≈ 4 GB</td><td>Small (better calibration)</td><td>Production serving</td></tr>
    <tr><td>GGUF (llama.cpp)</td><td>2–8</td><td>2–6 GB</td><td>Depends on tier</td><td>Local runs on CPU / Apple Silicon</td></tr>
  </tbody>
</table>
<p>
  The core operation of quantization is a group-wise <strong>affine mapping</strong> \(w \approx s\cdot(q - z)\) (\(s\) is scale, \(z\) is zero-point),
  where post-training quantization (PTQ) estimates \(s,z\) on a small calibration set. Rule of thumb:
  <em>weights can be squashed down to 4-bit with very little quality loss, whereas activations are hard to push below 8-bit</em> — so the mainstream setup is "quantized weights + higher-precision activations."
  The KV Cache can also be quantized (typically to int8), yielding huge VRAM savings for long-context inference.
</p>

<h3>3. Serving: Throughput and latency are two different things</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you now know how to shrink the weights.
  <strong>What this section adds</strong>: the two metrics you have to watch simultaneously in production — throughput and latency — and why they pull against each other.
  <strong>How to read it</strong>: remember the core trade-off "raise batch size, throughput goes up, latency also creeps up"; every scheduling trick below exists to bend that curve.
</p>
<dl class="kv">
  <dt>TTFT</dt><dd>Time To First Token: governed by the prefill stage, driven by prompt length and compute</dd>
  <dt>ITL / TPOT</dt><dd>Inter-Token Latency: governed by the decode stage, driven by memory bandwidth and batch size</dd>
  <dt>Throughput</dt><dd>tokens/s (system-wide): a function of batch size</dd>
</dl>
<p>
  The waste in <strong>static batching</strong> is that a batch must wait for its longest sequence to finish before freeing resources.
  <span class="t" data-tterm="Continuous batching" data-d="Continuous batching: the moment a sequence finishes, a new request is slotted right in, dramatically boosting GPU utilization.">Continuous batching</span>
  fixes that, while <span class="t" data-tterm="PagedAttention" data-d="Manages the KV Cache in fixed-size pages (like OS virtual memory), eliminating VRAM fragmentation and enabling high concurrency.">PagedAttention</span>
  frees the KV Cache from needing contiguous VRAM, raising max concurrency several times over. Those two together are where vLLM's throughput edge comes from.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why batching boosts throughput without hurting latency</h4>
  <p>During decode, generating each token requires reading <strong>all model weights</strong> from VRAM once, taking roughly</p>
  \[ t_{\text{step}} \approx \frac{\text{model bytes}}{\text{memory bandwidth}} \]
  <p>That step time is <strong>almost independent</strong> of batch size (as long as the KV Cache fits in VRAM). Therefore:</p>
  \[ \text{throughput} \approx \frac{B}{t_{\text{step}}} \]
  <p>
    Raising batch size from 1 to 32 scales throughput almost linearly while single-request ITL stays nearly flat —
    that is why people say "batching is practically free compute." The price you pay is VRAM: KV Cache grows linearly with batch size (the formula from Module 03).
  </p>
</section>

<h3>4. Prefix caching: Compute the same prompt only once</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you know throughput and latency are distinct, and you saw how batching schedules requests.
  <strong>What this section adds</strong>: never recompute an identical prefix — keep the KV states you already computed.
  <strong>How to read it</strong>: focus on its invalidation rules — change a single character in the prefix, or route the request to another instance, and the entire cache misses.
</p>
<p>
  If two requests share an identical prefix (say, a system prompt + a fixed reference document), the KV Cache for that prefix can be reused,
  so the second call only processes the newly appended tail. This is called
  <span class="t" data-tterm="Prefix caching / prompt caching" data-d="Caches the KV states of shared prefixes so repeated prefixes cost far less compute and money; usually lives for a few minutes and is bound to a specific account/instance.">prefix caching / prompt caching</span>.
</p>
<ul>
  <li><strong>Payoff</strong>: with long system prompts and multi-turn chats, latency can drop several-fold and API bills drop right along with it.</li>
  <li><strong>Invalidation rules</strong>: changing anything anywhere inside the prefix (even a single character) invalidates the cache from that point on; routing the request to <strong>another server instance or another account</strong> also misses the cache.</li>
  <li><strong>Why this matters to you</strong>: this is the exact quantitative reason behind "account affinity" in Module 24 — if a proxy switches accounts mid-session,
      the entire cache goes cold and you may pay to re-prefill an 800k-token prefix from scratch.</li>
</ul>

<h3>5. Cost estimation</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you saw how prefix caching eliminates duplicate prefill work.
  <strong>What this section adds</strong>: turning all the mechanisms above into dollars — how much you spend per million tokens.
  <strong>How to read it</strong>: walk through the input/output unit-price multiplication once; that exact math settles "self-host vs. call an API."
</p>
\[
\text{cost per request} \approx \frac{c_{\text{in}}\cdot T_{\text{in}} + c_{\text{out}}\cdot T_{\text{out}}}{10^{6}}
\quad(\text{with prices per million tokens})
\]
<p>Four money-saving levers you can apply immediately, ranked by payoff:</p>
<ol>
  <li><strong>Trim the prompt</strong>: strip irrelevant context. Input tokens usually dominate total cost (especially in multi-turn conversations).</li>
  <li><strong>Exploit caching</strong>: put static prefixes up front, and never inject per-request timestamps or changing text near the top.</li>
  <li><strong>Tier your models</strong>: use cheap small models for classification/extraction, and call flagship models only when real reasoning is needed.</li>
  <li><strong>Batch offline jobs</strong>: queue homogeneous tasks and run them in bulk instead of firing one interactive call at a time.</li>
</ol>

<h3>6. Scratch-paper workbench: Calculate this lecture's numbers down to the byte</h3>
<p class="lead">
  Sections 1–5 covered the "what" and the "why." This section is your <strong>hands-on calculation zone</strong>: first we pin down every symbol,
  then we work out on scratch paper with concrete numbers exactly how much VRAM the KV Cache eats and how many times faster speculative decoding actually runs.
  All three scratch-paper problems can be checked independently on a pocket calculator — no code needed.
</p>

<h4>6.1 Notation rules (nail down the letters first so the formulas don't get tangled)</h4>
<table class="tbl small">
  <thead><tr><th>Symbol</th><th>Meaning</th><th>Value here</th><th>Quick note</th></tr></thead>
  <tbody>
    <tr><td>\(b\)</td><td>Number of sequences running concurrently (batch size)</td><td>\(b = 1\)</td><td>Each sequence holds its own copy, unshared</td></tr>
    <tr><td>\(s\)</td><td>Populated context length (in tokens)</td><td>\(s = 4096\)</td><td>Grows by +1 with every generated token</td></tr>
    <tr><td>\(l\)</td><td>Number of Transformer layers</td><td>\(l = 28\)</td><td>Each layer stores one K tensor and one V tensor</td></tr>
    <tr><td>\(h\)</td><td>Number of attention heads (equals KV heads under standard MHA)</td><td>\(h = 16\)</td><td>With GQA, you must plug in the KV head count instead</td></tr>
    <tr><td>\(d\)</td><td>Dimension per head</td><td>\(d = 128\)</td><td>\(h\cdot d = 2048\) equals the hidden dimension</td></tr>
    <tr><td>\(c\)</td><td>Bytes per element</td><td>\(c = 2\)</td><td>2 for bf16/fp16; 4 for fp32; 1 for int8</td></tr>
    <tr><td>\(q\)</td><td>Probability assigned to the candidate token by the draft model</td><td>Given per problem</td><td>\(q\) measures "how confident the small model is"</td></tr>
    <tr><td>\(p\)</td><td>Probability assigned to that same token by the target model</td><td>Given per problem</td><td>\(p\) measures "how confident the large model is"</td></tr>
    <tr><td>\(\alpha\)</td><td>Single-step acceptance probability</td><td>\(\alpha = \min(1,\,p/q)\)</td><td>Depends only on the ratio, not raw values</td></tr>
    <tr><td>\(k\)</td><td>Number of draft tokens guessed per round</td><td>\(k = 3\)</td><td>More guesses = more parallel check, higher risk of wasted work</td></tr>
    <tr><td>\(\gamma\)</td><td>Single-step cost ratio of draft model to target model</td><td>\(\gamma = 0.1\)</td><td>0.1 when the small model is 10x cheaper per step</td></tr>
  </tbody>
</table>
<p>
  <strong>The easiest symbol to get wrong in this table is \(h\)</strong>: should it be the number of Query heads or KV heads?
  In standard multi-head attention the two are equal; once a model uses
  <span class="t" data-tterm="Grouped-Query Attention" data-d="Shares a single group of Key/Value heads across multiple Query heads so KV heads are fewer than Query heads; shrinks KV Cache proportionally and is standard for long-context serving.">GQA</span>,
  \(h\) must be the <em>number of KV heads</em>, or your VRAM estimate will be systematically off by several-fold.
  All formulas below are written using standard MHA.
</p>

<h4>6.2 Prerequisite definition A: The autoregressive generation loop</h4>
<p>
  <strong>Definition</strong>: autoregressive generation treats an entire passage as a probability chain, spitting out just one token at a time;
  each new token must wait for the previous one to land on hardware and finish its forward pass before continuing. Formally,
</p>
\[ p(x_{1:n}) = \prod_{t=1}^{n} p(x_t \mid x_{< t}), \qquad x_t \sim \mathrm{Cat}\!\left(\operatorname{softmax}\left(\frac{W_E h_t^{(L)}}{T}\right)\right) \]
<p>
  <strong>Notation intuition bridge</strong>: \(\sim\) reads "sampled from," and \(\mathrm{Cat}\) stands for <strong>Categorical Distribution</strong>.
  The physical action of this equation is super direct: divide the model's final-layer output by temperature \(T\), run Softmax to turn it into vocabulary probabilities summing to \(100\%\),
  and then <strong>roll a weighted \(V\)-sided die</strong> using those probabilities — whichever face lands up is the next token \(x_t\).
</p>
<p>
  Here \(x_{< t}\) is the preceding \(t-1\) tokens, \(W_E\) is the output embedding matrix, \(T\) is temperature,
  and \(h_t^{(L)}\) is the final-layer hidden state at position \(t\). This chain splits cleanly into two stages with completely different bottlenecks:
</p>
<table class="tbl small">
  <thead><tr><th>Stage</th><th>What it does</th><th>Bottleneck</th><th>Parallel vs. serial shape</th></tr></thead>
  <tbody>
    <tr><td>prefill</td><td>Computes KV states for all \(s\) prompt tokens in a single forward pass</td><td>Compute (FLOPs)</td><td>All \(s\) tokens in one shot</td></tr>
    <tr><td>decode</td><td>Computes just 1 new token per step, while reading all model weights once</td><td>VRAM bandwidth</td><td>\(s\) strictly serial steps</td></tr>
  </tbody>
</table>
<p><strong>KV Cache append operator micro-kernel demo:</strong></p>
<p>\[ K_{1:t} = [K_{1:t-1} \parallel k_t], \quad V_{1:t} = [V_{1:t-1} \parallel v_t] \]</p>
<p>
  <strong>Line-by-line algebraic breakdown</strong>: during each autoregressive decode step, instead of redoing full matrix multiplications across the entire preceding sequence, we compute the Key and Value vectors only for the single newly generated token and concatenate them onto the cached history along the time axis (<code>dim=-2</code>), dropping per-step compute complexity from \(O(T^2)\) down to \(O(T)\).
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratch paper ①: When a 7B model processes 4096 tokens, how little time does prefill take?</h4>
  <p>
    This scratch problem does just one thing: calculate prefill time and decode time separately to see which one dominates.
    Pick three standard hardware numbers — \(7\times 10^{9}\) parameters times 2 bytes gives 14 GB of weights, 150 TFLOP/s of compute, and 2000 GB/s of VRAM bandwidth.
  </p>
  \[ \mathrm{FLOPs}_{\text{prefill}} = 2 \cdot N_{\text{param}} \cdot s = 2 \times 7\times 10^{9} \times 4096 = 5.73\times 10^{13} \]
  \[ t_{\text{prefill}} = \frac{5.73\times 10^{13}}{1.5\times 10^{14}} = 0.382\ \mathrm{s} \]
  <p>Each decode step streams the weights once while adding negligible arithmetic:</p>
  \[ t_{\text{step}} = \frac{14\ \mathrm{GB}}{2000\ \mathrm{GB/s}} = 7\times 10^{-3}\ \mathrm{s} = 7\ \mathrm{ms} \]
  \[ t_{\text{decode}} = 4096 \times 7\ \mathrm{ms} = 28.67\ \mathrm{s} \]
  <p>
    Compare the two: prefill accounts for just \(\dfrac{0.382}{0.382+28.67} = 1.32\%\) of total time.
    <strong>That single ratio is the entire mathematical meaning of "decode is the bottleneck"</strong> — across 4096 tokens,
    only the opening prefill actually exercises your compute units; the remaining 98.7% of wall-clock time goes entirely into hauling 14 GB of weights into the cores over and over.
  </p>
  <p>
    Let's grab one bonus engineering takeaway right away: raise the batch size to \(B = 32\), and <strong>each step still takes about 7 ms</strong>
    (weights are read once to serve all 32 sequences at the same time), pushing throughput to \(32/0.007 = 4571\) tok/s
    while per-request ITL stays at 7 ms. That is the exact arithmetic behind Section 3's "batching is practically free compute."
  </p>
</section>

<h4>6.3 Prerequisite definition B: Memory layout of the KV Cache</h4>
<p>
  <strong>Definition</strong>: under causal attention, the output at position \(t\) depends only on \(x_{1:t}\);
  so the Key and Value vectors for tokens 1 through \(t\) <em>never change again</em> once position \(t\) is computed.
  Saving them in VRAM for later steps to reuse is the KV Cache. Each layer stores one pair with shape
</p>
\[ \mathcal{K}^{(\ell)},\, \mathcal{V}^{(\ell)} \in \mathbb{R}^{\,b \times h \times s \times d} \]
<p>So total byte size is a pure product with zero hidden constants:</p>
\[ M_{\mathrm{KV}} = \underbrace{2}_{K,V}\cdot\underbrace{l}_{\text{layers}}\cdot\underbrace{b}_{\text{batch}}\cdot\underbrace{h}_{\text{kv-heads}}\cdot\underbrace{s}_{\text{seq}}\cdot\underbrace{d}_{\text{head-dim}}\cdot\underbrace{c}_{\text{bytes per elt}} \]
<p>Three properties you must keep in mind:</p>
<ol>
  <li>It is <strong>strictly linear</strong> in both \(s\) and \(b\), with no built-in compression or ceiling — making it the #1 VRAM consumer in long-context serving.</li>
  <li>Appending one token is an \(O(1)\) slice write, so implementations <em>pre-allocate</em> up to max length (or page blocks) and fill slots on demand rather than reallocating every step.</li>
  <li>It <strong>does not include</strong> the \(O(s^2)\) attention score matrix — algorithms like FlashAttention compute and discard that on-chip in SRAM. Only \(h\cdot d\) numbers per token per layer stay in VRAM.</li>
</ol>
<h4>6.4 Scratch paper ②: Byte-by-byte hand calculation of KV Cache VRAM</h4>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Problem: b = 1, s = 4096, l = 28, h = 16, d = 128, bf16 — find KV Cache size in bytes and in GB</h4>
  <p>Plug into the formula strictly from left to right, writing down every intermediate number:</p>
  <table class="tbl small">
    <thead><tr><th>Step</th><th>What we are computing</th><th>Formula (all numbers plugged in)</th><th>Result</th></tr></thead>
    <tbody>
      <tr><td>1</td><td>Elements per layer in Key</td><td>\(1\times16\times4096\times128\)</td><td>8,388,608</td></tr>
      <tr><td>2</td><td>Bytes per layer in Key</td><td>8,388,608 \(\times 2\)</td><td>16,777,216 B = 16 MiB</td></tr>
      <tr><td>3</td><td>Bytes per layer in Value</td><td>Identical shape to Key, same as above</td><td>16,777,216 B = 16 MiB</td></tr>
      <tr><td>4</td><td>K plus V per layer</td><td>16,777,216 + 16,777,216</td><td>33,554,432 B = 32 MiB</td></tr>
      <tr><td>5</td><td>Across all 28 layers</td><td>33,554,432 \(\times 28\)</td><td>939,524,096 B = 896 MiB</td></tr>
      <tr><td>6</td><td>Convert to decimal GB</td><td>939,524,096 \(\div\) 1,000,000,000</td><td>0.9395 GB</td></tr>
      <tr><td>7</td><td>Convert to binary GiB</td><td>939,524,096 \(\div\) 1,073,741,824</td><td>0.875 GiB</td></tr>
    </tbody>
  </table>
  <p>
    <strong>Self-check method: redo it in powers of 2.</strong> Four of the numbers are exact powers of 2, so the answer should reduce to a clean fraction:
  </p>
  \[ 16 \times 4096 \times 128 = 2^{4}\times 2^{12}\times 2^{7} = 2^{23} = 8{,}388{,}608 \]
  \[ 2^{23}\times 2\times 2\times 28 = 7\times 2^{27} = 939{,}524{,}096\ \mathrm{B} = \tfrac{7}{8}\times 2^{30}\ \mathrm{B} \]
  <p>
    Dividing the right-hand side by \(2^{30}\) gives \(7/8 = 0.875\) on the nose, matching Step 7.
    <strong>Almost everyone who writes the formula wrong gets caught right here</strong>: if dividing your result by \(2^{30}\) isn't a neat fraction, you probably forgot the factor of 2 or forgot to multiply by the layer count.
  </p>
  <p>Now let's compute an even handier intermediate number — <strong>how much the KV Cache grows per generated token</strong>:</p>
  \[ \Delta M = 2 \times 28 \times 1 \times 16 \times 1 \times 128 \times 2 = 229{,}376\ \mathrm{B} = 224\ \mathrm{KiB} \]
  <p>
    Cross-check in reverse: \(224\ \mathrm{KiB}\times 4096 = 917{,}504\ \mathrm{KiB} = 896\ \mathrm{MiB}\), exact match.
    With that number, you now have a pocket ruler: <em>every 4.57 generated tokens adds 1 MiB to the KV Cache</em>.
    To estimate VRAM for a long reply, just multiply \(224\ \mathrm{KiB}\) by "prompt length + expected generation length."
  </p>
</section>

<p>Next is the <strong>context-length scaling table</strong> (all other parameters held fixed):</p>
<table class="tbl small">
  <thead><tr><th>s (context tokens)</th><th>Total bytes</th><th>MiB</th><th>Decimal GB</th></tr></thead>
  <tbody>
    <tr><td>1,024</td><td>234,881,024</td><td>224</td><td>0.235</td></tr>
    <tr><td>4,096</td><td>939,524,096</td><td>896</td><td>0.940</td></tr>
    <tr><td>16,384</td><td>3,758,096,384</td><td>3,584</td><td>3.758</td></tr>
    <tr><td>32,768</td><td>7,516,192,768</td><td>7,168</td><td>7.516</td></tr>
  </tbody>
</table>
<p>And <strong>four levers you can pull</strong> — each one directly modifies one factor in the formula:</p>
<table class="tbl small">
  <thead><tr><th>Lever</th><th>Which factor changes</th><th>Result here</th><th>Change</th></tr></thead>
  <tbody>
    <tr><td>GQA: drop KV heads from 16 to 4</td><td>Divide \(h\) by 4</td><td>234,881,024 B = 0.235 GB</td><td>4x smaller</td></tr>
    <tr><td>Quantize KV from bf16 to int8</td><td>Change \(c\) from 2 to 1</td><td>469,762,048 B = 0.470 GB</td><td>2x smaller</td></tr>
    <tr><td>Cut context from 4096 to 1024</td><td>Divide \(s\) by 4</td><td>234,881,024 B = 0.235 GB</td><td>4x smaller</td></tr>
    <tr><td>Raise concurrency b from 1 to 32</td><td>Multiply \(b\) by 32</td><td>30,064,771,072 B = 28.0 GiB</td><td>32x larger</td></tr>
  </tbody>
</table>
<p>
  That last row is where the vast majority of OOM crashes come from. Take \(b = 32\) and \(s = 32768\):
  \(7{,}168\ \mathrm{MiB}\times 32 = 229{,}376\ \mathrm{MiB} = 224\ \mathrm{GiB}\) — an 80 GB A100 cannot fit that,
  and the weights themselves take another 14 GB on top. The <strong>symptom</strong> is the first token hanging for ages before the process gets killed;
  the <strong>cause</strong> is raw KV capacity running out, which fragmentation fixes cannot save;
  the <strong>remedy</strong> is to cut \(b\) first and \(s\) second, because cutting \(b\) leaves answer quality untouched whereas cutting \(s\) hurts it.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Five classic traps when hand-calculating KV Cache</h4>
  <ol>
    <li><strong>Forgetting to multiply by 2</strong> (counting only Key): your number comes out to exact half. Sanity check — a single layer in this example must be an integer multiple of \(2^{25}\) bytes.</li>
    <li><strong>Plugging Query head count into \(h\)</strong>: for models using GQA, you must plug in the KV head count. This is the #1 systematic error, and its symptom is "measured VRAM is 4x smaller than my formula."</li>
    <li><strong>Mixing up GB and GiB</strong>: GPU monitors report GiB while papers and cloud bills report GB — a 7.4% gap. Here 0.9395 GB = 0.875 GiB.</li>
    <li><strong>Forgetting that \(s\) means "prompt + generated so far"</strong>: sizing only for prompt length makes generation OOM halfway through. Always budget for prompt length plus max_new_tokens.</li>
    <li><strong>Forgetting to multiply by layer count</strong>: sizing hardware off a single layer's 32 MiB leaves concurrency dead on arrival. Sanity check — dividing your total by \(l\) should give back the exact single-layer figure.</li>
  </ol>
</section>

<h4>6.5 Prerequisite definition C: The accept-reject rule of speculative decoding</h4>
<p>
  <strong>Definition</strong>: the draft model \(q\) first guesses \(k\) tokens, and the target model \(p\) verifies all of them in a single forward pass.
  For the \(j\)-th candidate (assuming \(q(x_j) > 0\)), accept it with probability
</p>
\[ \alpha_j = \min\left(1,\ \frac{p(x_j)}{q(x_j)}\right) \]
<p>Once a candidate is rejected, resample a replacement token from the <em>residual distribution</em>, and the current round ends immediately:</p>
\[ r(x) = \max\bigl(0,\ p(x) - q(x)\bigr), \qquad Z = \sum_{x'} r(x'), \qquad x_{\text{new}} \sim \frac{r(x)}{Z} \]
<p>
  Notice \(\alpha_j\) looks only at the <strong>ratio</strong>: when the draft model is just as confident as the large model (\(p = q\)), acceptance is guaranteed;
  rejection only happens when the draft model is <em>more confident than the target model</em> (\(q > p\)).
  So the draft model's real job is <strong>not "guessing right," but "matching the large model's confidence"</strong> —
  a small model that picks the right word yet is overconfident will get rejected constantly.
</p>
<div class="flow">
  <div class="nd hi">Draft model guesses k tokens</div>
  <div class="ar">→</div>
  <div class="nd">Target model verifies in 1 forward pass</div>
  <div class="ar">→</div>
  <div class="nd">Accept left-to-right via p/q</div>
  <div class="ar">→</div>
  <div class="nd">First rejection resamples from residual</div>
  <div class="ar">→</div>
  <div class="nd hi">Round ends, start next round</div>
</div>

<h4>6.6 Scratch paper ③: Acceptance probability chain across 3 candidate tokens</h4>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Problem: k = 3 — compute acceptance probabilities step by step, then find expected tokens per round and speedup</h4>
  <p>Suppose the draft model guesses 3 tokens in a row, and after one target-model forward pass the probabilities at those positions are (only the ratios matter):</p>
  <table class="tbl small">
    <thead><tr><th>j</th><th>Candidate token</th><th>Draft model q</th><th>Target model p</th><th>Ratio p/q</th><th>Acceptance prob α</th></tr></thead>
    <tbody>
      <tr><td>1</td><td>"there"</td><td>0.60</td><td>0.75</td><td>1.2500</td><td>1.0000</td></tr>
      <tr><td>2</td><td>"is"</td><td>0.30</td><td>0.15</td><td>0.5000</td><td>0.5000</td></tr>
      <tr><td>3</td><td>"a"</td><td>0.50</td><td>0.20</td><td>0.4000</td><td>0.4000</td></tr>
    </tbody>
  </table>
  <p>
    Candidate 1 has a ratio above 1 — the draft model was slightly conservative — so it is accepted for sure. The catch is candidates 2 and 3:
    they only get tested if every earlier candidate was accepted, so the events <strong>multiply in a chain</strong>.
  </p>
  \[ P(\text{accepted} \ge 1) = \alpha_1 = 1.0000 \]
  \[ P(\text{accepted} \ge 2) = \alpha_1\alpha_2 = 1.0000 \times 0.5000 = 0.5000 \]
  \[ P(\text{accepted} \ge 3) = \alpha_1\alpha_2\alpha_3 = 0.5000 \times 0.4000 = 0.2000 \]
  <p>Lay out all four possible outcomes, and pay attention to why the last column is always "accepted count + 1":</p>
  <table class="tbl small">
    <thead><tr><th>Round outcome</th><th>Probability</th><th>Accepted count</th><th>Actual tokens produced this round</th></tr></thead>
    <tbody>
      <tr><td>All 3 accepted</td><td>\(\alpha_1\alpha_2\alpha_3 = 0.2000\)</td><td>3</td><td>4</td></tr>
      <tr><td>Exactly first 2 accepted</td><td>\(\alpha_1\alpha_2(1-\alpha_3) = 0.3000\)</td><td>2</td><td>3</td></tr>
      <tr><td>Only 1st accepted</td><td>\(\alpha_1(1-\alpha_2) = 0.5000\)</td><td>1</td><td>2</td></tr>
      <tr><td>1st rejected right away</td><td>\(1-\alpha_1 = 0.0000\)</td><td>0</td><td>1</td></tr>
      <tr><td>Total</td><td>1.0000</td><td>—</td><td>Expected 2.7000</td></tr>
    </tbody>
  </table>
  <p>
    Why "+1"? Because that single verification forward pass already computed <em>the next-token distribution at every verified position</em>,
    including the slot right after the last accepted token. So the replacement token on rejection (or bonus token when all 3 pass) comes straight out of that same forward pass —
    <strong>no extra target forward pass is needed</strong>. Lots of people miscalculate this because they assume a rejection costs an extra large-model pass.
  </p>
  \[ \mathbb{E}\bigl[n_{\text{tok}}\bigr] = 0\times 0.0000 + 2\times 0.5000 + 3\times 0.3000 + 4\times 0.2000 = 2.7000 \]
  <p>Meanwhile, the round's cost is constant: 3 serial forward passes on the draft side weighted by \(\gamma = 0.1\), plus 1 forward pass on the target side.</p>
  \[ \mathrm{cost} = \gamma k + 1 = 0.1\times 3 + 1 = 1.30 \]
  <p>
    Without speculative decoding, getting those same 2.7 tokens would take 2.7 target-model forward passes. Therefore
  </p>
  \[ S = \frac{\mathbb{E}[n_{\text{tok}}]}{\gamma k + 1} = \frac{2.7000}{1.30} = 2.08 \]
  <p>
    <strong>The break-even rule fits in one line</strong>: you come out ahead whenever \(\mathbb{E}[n_{\text{tok}}] > \gamma k + 1\).
    Here 2.7000 &gt; 1.30, giving a 2.08x speedup.
    <strong>Flip it around to see how much margin for error you have</strong>: as long as \(\alpha_1 = 1\) (the first draft token is accepted),
    even if \(\alpha_2 = \alpha_3 = 0\), expected output is still \(1 + 1 = 2.0000\), comfortably above 1.30 —
    meaning this setup <em>cannot lose</em>. Even if you push \(\alpha_1\) down to 0.50 as well, expected output is still
    \(1 + 0.50 + 0.25 + 0.10 = 1.8500\), still profitable. To actually lose speed, the acceptance rate has to collapse <em>across the board</em> below 0.23 (see the break-even column in the closed-form table below).
    Bottom line: <strong>acceptance rate is the sole variable deciding profit vs. loss, and it is usually much more forgiving than you worry.</strong>
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Check the ceiling first: how fast can you go at 100% acceptance?</h4>
  <p>If the draft and target models match identically so \(\alpha = 1\) at every step, then at \(k = 3\) expected output is \(E = k + 1 = 4\) tokens while cost stays \(1.30\), giving a speedup of \(S = 4/1.30 \approx 3.08\) — the hard ceiling for this configuration.</p>
  <p>With measured \(\alpha_1 = 1\), \(\alpha_2 = 0.5\), \(\alpha_3 = 0.4\), we got \(E = 2.70\) and \(S = 2.08\) — roughly 70% of the ceiling. LLM payoff: calculate the ceiling before tuning \(k\) and your draft model; once \(S\) is already close to that ceiling, stop tuning — any remaining latency bottleneck lives somewhere else.</p>
</section>

<p>Finally, let's generalize this rule into closed form. If every step has roughly the same acceptance rate \(\alpha\) (the geometric-chain assumption),</p>
\[ S = \frac{\bigl(1-\alpha^{k+1}\bigr)/(1-\alpha)}{\gamma k + 1} \]
<p>Evaluate four (\(\gamma\), \(k\)) pairs cell by cell (you can use this table directly when choosing a setup):</p>
<table class="tbl small">
  <thead><tr><th>γ</th><th>k</th><th>Cost / round</th><th>Break-even α</th><th>α = 0.5</th><th>α = 0.7</th><th>α = 0.9</th></tr></thead>
  <tbody>
    <tr><td>0.10</td><td>3</td><td>1.30</td><td>~0.23</td><td>1.44</td><td>1.95</td><td>2.65</td></tr>
    <tr><td>0.10</td><td>5</td><td>1.50</td><td>~0.34</td><td>1.31</td><td>1.96</td><td>3.12</td></tr>
    <tr><td>0.10</td><td>8</td><td>1.80</td><td>~0.44</td><td>1.11</td><td>1.78</td><td>3.40</td></tr>
    <tr><td>0.05</td><td>5</td><td>1.25</td><td>~0.20</td><td>1.57</td><td>2.35</td><td>3.75</td></tr>
  </tbody>
</table>
<p>
  The <strong>Break-even α</strong> column solves \(\mathbb{E}[n_{\text{tok}}] = \gamma k + 1\) and acts as a hard floor:
  at \(\gamma = 0.1\) and \(k = 3\), an acceptance rate below ~0.23 is guaranteed to slow you down.
  Also look at how the \(\alpha = 0.5\) column shrinks as \(k\) grows — <strong>when acceptance is low, guessing further ahead is pure waste</strong>,
  because those extra draft steps get thrown away almost every time.
</p>
<p>There is one more ceiling worth memorizing:</p>
\[ \lim_{\alpha\to 1}\frac{1-\alpha^{k+1}}{1-\alpha} = k+1, \qquad \lim_{k\to\infty}\frac{k+1}{\gamma k+1} = \frac{1}{\gamma} \]
<table class="tbl small">
  <thead><tr><th>γ</th><th>Draft model per-step cost</th><th>Speedup ceiling as k → ∞</th></tr></thead>
  <tbody>
    <tr><td>0.05</td><td>1/20 of target</td><td>20x</td></tr>
    <tr><td>0.10</td><td>1/10 of target</td><td>10x</td></tr>
    <tr><td>0.20</td><td>1/5 of target</td><td>5x</td></tr>
    <tr><td>0.30</td><td>1/3 of target</td><td>3.33x</td></tr>
  </tbody>
</table>
<p>
  In plain words: <strong>the ultimate speedup ceiling is \(1/\gamma\)</strong> — however many times cheaper the draft model is per step, that is the maximum speedup you can ever get.
  That explains why industry teams pour so much effort into building tinier draft models: <strong>cutting \(\gamma\) from 0.1 to 0.05
  pays off far more than raising \(k\) from 3 to 8</strong> (check the tables above: the former lifts the theoretical ceiling from 10x to 20x,
  while the latter only nudges speedup from 2.65 to 3.40 even at \(\alpha = 0.9\)).
</p>
<table class="tbl small">
  <thead><tr><th>Scenario</th><th>Typical γ</th><th>Suggested k</th><th>Notes</th></tr></thead>
  <tbody>
    <tr><td>Code completion, summary rewriting (highly templated)</td><td>0.03–0.08</td><td>6–10</td><td>Acceptance often exceeds 0.85; biggest wins</td></tr>
    <tr><td>General chat and Q&amp;A</td><td>0.05–0.12</td><td>4–6</td><td>Measure α first, then tune k</td></tr>
    <tr><td>Math derivations, strict structured output</td><td>0.10–0.20</td><td>2–4</td><td>Lower acceptance; large k wastes compute</td></tr>
    <tr><td>Target model already heavily quantized (e.g., int4)</td><td>0.25–0.40</td><td>Not recommended</td><td>γ is too high, so the 1/γ ceiling is already tiny</td></tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Four things to rule out before shipping speculative decoding</h4>
  <ol>
    <li><strong>First check that batching hasn't already saturated your target model.</strong> In production, 32 concurrent sequences already amortize a single weight read, and speculative decoding works by turning idle GPU compute into lower single-stream latency. On heavily loaded servers its real gain is far smaller than paper benchmarks; measure ITL first before deciding.</li>
    <li><strong>The tokenizer must match the target model 100%.</strong> Otherwise \(p\) and \(q\) aren't even defined over the same vocabulary, acceptance rates collapse <em>artificially</em>, and aggregate metrics won't tell you why. This is the most common and hardest-to-debug pitfall in practice.</li>
    <li><strong>Measure \(\alpha\) before picking \(k\) — never copy someone else's \(k\).</strong> Measuring it is cheap: generate 200 tokens with both models, check how often top-1 agrees position by position to get a rough \(\alpha\). Measuring \(\alpha\) up front costs way less than blind \(k\) tuning later.</li>
    <li><strong>Those \(k\) draft steps are strictly serial.</strong> Verification is parallel, but drafting candidates is not. At \(k = 8\), the draft model runs 8 serial forward passes, and parallel verification never cancels out that serial latency — a tiny \(\gamma\) is its only edge.</li>
  </ol>
</section>



<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">When you raise batch size from 1 to 32, what typically happens to single-request decode latency (ITL)?</p>
  <ul class="opts">
    <li>Increases by roughly 32x</li>
    <li data-ok>Stays roughly flat: decode is memory-bandwidth-bound, and reading the weights once serves the entire batch</li>
    <li>Drops to 1/32</li>
    <li>Completely unpredictable</li>
  </ul>
  <p class="why">
    The dominant cost of each decode step is streaming model weights from VRAM into compute units, which is independent of batch size.
    So throughput scales nearly linearly with batch size while per-request latency stays roughly flat (until VRAM capacity or compute finally saturates).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Which of the following will <strong>completely invalidate</strong> prefix caching?</p>
  <ul class="opts">
    <li>Changing generation temperature from 0.7 to 0.9</li>
    <li data-ok>Inserting the current timestamp at the very top of the prompt, or routing the request to another account/instance</li>
    <li>Shortening the output length</li>
    <li>Changing top_p from 0.95 to 0.9</li>
  </ul>
  <p class="why">
    Prefix caching keys on an exact token-for-token prefix match. Any change near the start invalidates everything after it;
    caches are also typically bound to a server instance (and account), so round-robin load balancing or account switching busts the cache right away — a central engineering constraint in Module 24.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Why does standard practice quantize weights down to 4-bit while keeping activations at 8-bit (or higher)?</p>
  <ul class="opts">
    <li>Because there are fewer activation values</li>
    <li data-ok>Activations contain extreme outliers that low bit-widths crush, causing a sharp drop in quality</li>
    <li>Because hardware cannot represent low-bit activations</li>
    <li>Because weight quantization is easier to code</li>
  </ul>
  <p class="why">
    Weight distributions are relatively compact so group-wise affine quantization keeps error small; activations have huge dynamic range with extreme outlier channels
    (the core finding of the LLM.int8 paper), so implementations keep 8-bit+ or handle outlier channels separately in higher precision.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">
    In the model from Scratch paper ② (\(b=1\), \(l=28\), \(h=16\), \(d=128\), bf16), if you double context length from 4096 to 8192, how many decimal GB does the KV Cache take?
  </p>
  <ul class="opts">
    <li>0.940 GB: the weights didn't change, so the cache shouldn't change either</li>
    <li data-ok>1.879 GB: \(M_{\mathrm{KV}}\) is strictly linear in \(s\), and 939,524,096 times 2 is 1,879,048,192</li>
    <li>3.758 GB: mistaking bf16's 2 bytes for fp32's 4 bytes</li>
    <li>15.036 GB: double-counting both K/V and bytes-per-element by an extra factor of 2 each</li>
  </ul>
  <p class="why">
    \(M_{\mathrm{KV}} = 2\cdot l\cdot b\cdot h\cdot s\cdot d\cdot c\) is a product of 7 factors where only \(s\) doubled,
    so the answer is 0.9395 × 2 = 1.879 GB on the nose. 0.940 forgets it grows; 3.758 swaps \(c\) from 2 to 4 (fp32);
    and 15.036 swaps \(c\) from 2 to 8 while multiplying K/V again.
    <strong>Self-check habit</strong>: divide your byte count by \(2^{30}\) and verify you get a clean fraction — 0.9395 GB corresponds to 0.875 GiB;
    never size a GPU cluster until that check passes.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">
    Suppose the draft-to-target per-step cost ratio is \(\gamma = 0.1\), per-step acceptance is roughly constant at \(\alpha = 0.5\), and each round drafts \(k = 4\) tokens. Expected speedup from speculative decoding is closest to:
  </p>
  <ul class="opts">
    <li>1.00: with 50% acceptance, the verification compute just breaks even</li>
    <li data-ok>1.38: expected output is \((1-0.5^5)/(1-0.5) = 1.9375\) tokens, and round cost is \(\gamma k+1 = 1.4\)</li>
    <li>2.00: guessing half right equals a 2x speedup</li>
    <li>10.00: mistaking the theoretical ceiling \(1/\gamma\) for actual speedup</li>
  </ul>
  <p class="why">
    Speedup is "expected tokens per round" divided by "cost per round": \(\mathbb{E}[n_{\text{tok}}] = (1-\alpha^{k+1})/(1-\alpha) = 1.9375\),
    cost \(= \gamma k + 1 = 1.4\), ratio \(1.9375/1.4 = 1.384\). 10.00 confuses the ceiling with reality;
    2.00 ignores the draft overhead \(\gamma k = 0.4\); and 1.00 underestimates it — break-even acceptance here is only ~0.29,
    so \(\alpha = 0.5\) still clears break-even comfortably. <strong>Takeaway</strong>: calculate speculative speedup before deploying rather than tuning off "10x faster" hype.
  </p>
</div>

<div class="acc" data-t="Deep dive: Intuition behind speculative decoding" data-badge="Performance">
  <div class="acc-body">
    <p>The problem: autoregressive decoding is serial, producing just one token per step and leaving the GPU mostly idle.</p>
    <p>The idea: have a small, fast <strong>draft model</strong> guess \(k\) tokens in a row, then run the large model in <strong>one single forward pass</strong> to verify all \(k\) positions in parallel.
    Verification runs in parallel (fast like prefill); accepted guesses stay, and at the first rejected slot the large model supplies the corrected token.</p>
    <p>Key property: <strong>mathematically identical to sampling directly from the large model</strong> (via rejection sampling), so the output distribution never changes — it simply finishes faster.
    Speedup hinges on the draft model's hit rate: the higher the hit rate and the larger \(k\), the bigger the payoff.</p>
    <p>A cousin technique is "prompt lookup decoding": when the output copies long spans from the input (summarization, rewriting),
    you match candidate spans directly out of the prompt at near-zero draft cost.</p>
  </div>
</div>
`

});
