/* content-en/08-inference.js — Module 08: Inference, Serving & Cost */

COURSE.registerEn({

  id: "m8",

  title: "Inference & Serving",

  tags: ["Engineering", "Serving", "Essential"],

  body: String.raw`
<p class="lead">
  Imagine serving a 7B bf16 model (14 GB of weights) on a GPU with 2,000 GB/s memory bandwidth and 150 TFLOP/s effective compute. Reading a 4,096-token prompt in parallel (<strong>Prefill</strong>) takes just <strong>0.38 seconds</strong>; generating 4,096 reply tokens one by one (<strong>Decode</strong>) must stream all 14 GB of weights from memory on every single token—7 ms per token, or <strong>28.7 seconds total</strong> (98.7% of wall-clock time, even before counting KV-cache reads).
  You train a model once, then run inference millions of times. This module unpacks the engineering levers behind latency, throughput, and cost: sampling, quantization, continuous batching, PagedAttention, prefix caching, speculative decoding, and logprob fingerprinting.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Prefill vs. Decode: two completely different bottlenecks in one model</h4>
  <p>
    <strong>Prefill</strong> processes the entire prompt at once using large matrix multiplications, so it is <strong>compute-bound</strong> and governs Time To First Token (TTFT).
    <strong>Decode</strong> generates one token per step, performing very little math per byte loaded (low <strong>arithmetic intensity</strong>), so almost all latency is spent streaming weights and the KV cache from GPU High-Bandwidth Memory (HBM) into compute cores—making it <strong>memory-bandwidth-bound</strong>.
  </p>
  <table class="tbl small">
    <thead><tr><th>Stage</th><th>Input</th><th>Main cost</th><th>Key optimizations</th></tr></thead>
    <tbody>
      <tr><td>Prefill</td><td>Full prompt</td><td>Large matrix multiplies, building KV cache</td><td>Batching, prompt reuse, prefix caching</td></tr>
      <tr><td>Decode</td><td>Previous token</td><td>Streaming weights and reading KV cache</td><td>Quantization, continuous batching, GQA, speculative decoding</td></tr>
    </tbody>
  </table>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Three questions this module answers</h4>
  <p>
    Why is a second API call sharing the same system prompt dramatically faster and 75%–90% cheaper? Why does raising concurrency from 1 to 32 multiply throughput while per-token latency barely moves (until the KV cache takes over)? And why can speculative decoding speed up generation 2×–3× with <em>mathematically zero</em> change to the output distribution? All three flow from memory bandwidth versus compute.
  </p>
</section>

<h3>1. Sampling: From logits to text</h3>
<p class="bridge">
  At the end of each forward pass, the model hands back raw unnormalized scores (logits \(z \in \mathbb{R}^{|\mathcal{V}|}\)) for every token in the vocabulary. Decoding rules—temperature, top-k, top-p, and grammar masks—turn those scores into the next token.
</p>
<table class="tbl small">
  <thead><tr><th>Parameter</th><th>What it does</th><th>Typical value</th><th>Failure mode</th></tr></thead>
  <tbody>
    <tr><td>Temperature \(T\)</td><td>\(p_i \propto \exp(z_i/T)\): \(T &lt; 1\) sharpens, \(T &gt; 1\) flattens</td><td>0.0–1.0</td><td>Too small → repetition; too large → gibberish</td></tr>
    <tr><td>top-k</td><td>Keep only the \(k\) highest-probability candidates</td><td>20–100</td><td>Cuts sensible options when distribution is flat</td></tr>
    <tr><td>top-p (nucleus)</td><td>Keep the smallest set whose cumulative probability reaches \(p\)</td><td>0.9–0.95</td><td>Tuning alongside \(T\) causes parameters to fight</td></tr>
    <tr><td>min-p</td><td>Keep candidates with probability \(\ge p_{\max}\cdot \text{min-p}\)</td><td>0.02–0.1</td><td>Too high → clips valid diversity on flat tails; uneven API support</td></tr>
    <tr><td>Repetition penalty</td><td>Penalize logits of tokens that already appeared</td><td>1.0–1.15</td><td>Too high → broken grammar or avoided keywords</td></tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Roll the dice once first: what temperature \(T\) actually squashes</h4>
  <p>Take three candidate logits \([2,\,1,\,0]\). At \(T = 1\), Softmax yields \([0.665,\,0.245,\,0.090]\). Divide by \(T = 0.5\) first and you get \([4,\,2,\,0] \to [0.867,\,0.117,\,0.016]\)—face 1 wins almost every time, explaining why very low \(T\) drifts into repetition.</p>
  <p>At \(T = 2\), dividing gives \([1,\,0.5,\,0] \to [0.506,\,0.307,\,0.186]\)—the gap flattens toward blind guessing, explaining why high \(T\) produces gibberish. Combined with top-p truncation, the final sampling distribution is:</p>
  \[ P(w_t = i \mid w_{\lt t}) = \frac{\exp(z_i / T)}{\sum_{j \in \mathcal{V}_{\text{top-p}}} \exp(z_j / T)} \qquad (i \in \mathcal{V}_{\text{top-p}}) \]
  <p><strong>Practical habit:</strong> use \(T = 0\) (greedy decoding: pick \(\arg\max_i z_i\)) for extraction and classification where you want maximum consistency (modulo GPU batching noise, explained below); start creative tasks around \(T = 0.7\), and tune either \(T\) or top-p—not both at once.</p>
</section>
<p>
  <strong>A common misconception:</strong> greedy decoding (\(T = 0\)) does <em>not</em> guarantee the "most accurate" reply—it merely picks the single highest-probability token at each individual step, which can miss a better multi-word phrase or trap open-ended writing in loops.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Real-world incident: why <code>temperature = 0</code> still isn't deterministic (Thinking Machines Lab, Sep 2025)</h4>
  <p>
    For years, production engineers were baffled when sending the exact same prompt to an API at <code>temperature = 0</code> returned two different answers ten minutes apart—often blaming secret model swaps. In September 2025, Thinking Machines Lab published <em>"Defeating Nondeterminism in LLM Inference"</em> and nailed down the true culprit: <strong>batch-invariance failure inside GPU kernels</strong>. Because floating-point addition is not associative (\((a+b)+c \neq a+(b+c)\)), changing how many other users share your server's active batch shifts the parallel reduction order inside RMSNorm, matrix multiplications, and attention. That tiny rounding nudge flips razor-close logits on one token—and once one token diverges, autoregressive decoding snowballs into a completely different reply.
  </p>
</section>

<h4>1.1 Top-p vs. top-k worked by hand</h4>
<p>Suppose one step produces sorted probabilities \(p = [0.50,\, 0.25,\, 0.15,\, 0.06,\, 0.04]\), with cumulative sums \(0.50,\, 0.75,\, 0.90,\, 0.96,\, 1.00\):</p>
<table class="tbl small">
  <thead><tr><th>Strategy</th><th>Candidates kept</th><th>Renormalized distribution</th><th>Key trait</th></tr></thead>
  <tbody>
    <tr><td>top-k = 2</td><td>Top 2</td><td>[0.667, 0.333]</td><td>Fixed count; clips good options when distribution is flat</td></tr>
    <tr><td>top-p = 0.90</td><td>Top 3 (cumulative hits 0.90)</td><td>[0.556, 0.278, 0.167]</td><td><strong>Adaptive</strong>: keeps fewer when sharp, more when flat</td></tr>
    <tr><td>top-p = 0.95</td><td>Top 4 (cumulative 0.96 \(\ge\) 0.95)</td><td>[0.521, 0.260, 0.156, 0.063]</td><td>More conservative, preserves broader tail</td></tr>
  </tbody>
</table>

<h4>1.2 Structured outputs &amp; constrained decoding (grammar logit masking)</h4>
<p>
  Production apps often need <strong>100% valid JSON or exact tool-call schemas</strong>; asking politely in the prompt ("output JSON only") still fails 1%–5% of the time with stray commas or commentary.
  <span class="t" data-tterm="Constrained decoding" data-d="Compiling a JSON Schema or grammar into a state machine and masking illegal next-token logits to −∞ before Softmax to guarantee valid syntax."><strong>Constrained decoding</strong></span> solves this with the exact same \(-\infty\) trick as causal masking:
</p>
<ol>
  <li>Compile the target JSON Schema or grammar into a finite-state machine (FSM);</li>
  <li>After each emitted token, look up the mask of syntactically legal next tokens for the current state;</li>
  <li>Set every illegal token's logit to \(-\infty\) before Softmax (forcing its probability to exactly 0) and sample only from valid continuations.</li>
</ol>
<p>
  OpenAI Structured Outputs, vLLM Guided Decoding, SGLang, and Outlines / XGrammar / llguidance all use grammar masking (often paired with jump-forward decoding that skips deterministic syntax tokens) to drive JSON syntax errors to 0%. One caveat: forcing tight schemas too early can hurt reasoning quality—so production schemas often put a free-text <code>reasoning</code> field first and the constrained answer field last.
</p>

<h3>2. Quantization: Trading precision for VRAM and speed</h3>
<p class="bridge">
  Because every decode step hauls all model weights out of HBM, shrinking weights from 16 bits down to 8 or 4 bits cuts both VRAM footprint and memory-transfer latency nearly in lockstep.
</p>
<p>
  Instead of retraining from scratch at low precision, engineers apply <span class="t" data-tterm="Post-training quantization (PTQ)" data-d="Compressing an already-trained model's floating-point weights to lower bit-widths (e.g., 8-bit or 4-bit integers) using a small calibration set.">post-training quantization (PTQ)</span>—grouping weights into blocks of \(g\) elements and mapping each group onto a \(b\)-bit asymmetric integer grid \(q \in \{0, 1, \dots, 2^b - 1\}\) with scale \(s\) and integer zero-point \(z_0 = \operatorname{round}(-w_{\min}/s)\) (for \(w_{\min} \le 0 \le w_{\max}\), mapping real \(0\) cleanly onto the grid; symmetric grids instead fix \(z_0 = 0\)):
</p>
\[ w \approx s\,(q - z_0), \qquad s = \frac{w_{\max} - w_{\min}}{2^{b}-1}, \qquad \text{max rounding error} = \frac{s}{2} = \frac{w_{\max}-w_{\min}}{2(2^{b}-1)} \]
<p>
  <strong>Plug in real numbers:</strong> if a block of weights lies in \([-1, 1]\) (width 2) and \(b = 4\) (16 grid points), then \(s = 2/15 \approx 0.133\) and the worst-case rounding error is \(0.067\)—roughly <strong>3.3% of the full weight range</strong>. Because weight errors are bounded and partially cancel inside dot products, 4-bit weights lose surprisingly little quality.
</p>
<p>
  <strong>Why activations resist going below 8-bit:</strong> unlike compact weights, activation tensors contain extreme outlier channels dozens to thousands of times larger than the median (the core finding of LLM.int8 and Module 04's Massive Activations). Stretching a 4-bit integer grid to cover one huge outlier crushes every normal feature onto the same bin—so serving defaults to <em>4-bit weights + 8-bit or 16-bit activations</em>. (<strong>FP8</strong> handles outliers far better than INT8 because its 4–5 exponent bits give logarithmic dynamic range instead of uniform spacing.)
</p>
<table class="tbl small">
  <thead><tr><th>Scheme</th><th>Bit-width</th><th>7B weight VRAM</th><th>Quality impact</th><th>Best fit</th></tr></thead>
  <tbody>
    <tr><td>fp16 / bf16</td><td>16</td><td>\(\approx 14\text{ GB}\)</td><td>Baseline</td><td>Training and reference inference</td></tr>
    <tr><td>fp8 (E4M3)</td><td>8</td><td>\(\approx 7\text{ GB}\)</td><td>Negligible</td><td>Native Hopper / Blackwell Tensor Core serving</td></tr>
    <tr><td>fp4 (NVFP4 / MXFP4)</td><td>4</td><td>\(\approx 3.5\text{–}4\text{ GB}\)</td><td>Minimal (block microscaled)</td><td>Native Blackwell (B200/GB200) Tensor Core serving</td></tr>
    <tr><td>int8 (LLM.int8 / SmoothQuant)</td><td>8</td><td>\(\approx 7\text{ GB}\)</td><td>Minimal</td><td>VRAM-tight GPU serving</td></tr>
    <tr><td>int4 (NF4 / GPTQ / AWQ)</td><td>4</td><td>\(\approx 4\text{ GB}\)</td><td>Small (AWQ/GPTQ calibrated)</td><td>Consumer GPUs, QLoRA, cost-optimized serving</td></tr>
    <tr><td>GGUF (llama.cpp tiers)</td><td>2–8</td><td>\(\approx 2.5\text{–}7.5\text{ GB}\)</td><td>Depends on tier</td><td>Local CPU / Apple Silicon runs</td></tr>
  </tbody>
</table>
<p>The KV cache itself can also be quantized (typically to FP8 or INT8), halving long-context cache VRAM with minimal accuracy loss. Module 14 covers Hessian-calibrated PTQ (GPTQ/AWQ), quantization-aware training (QAT), and pruning in full.</p>

<h3>3. Serving: Batching, PagedAttention, and the bandwidth wall</h3>
<p class="bridge">
  Quantization shrinks each weight load; serving engines like vLLM and SGLang push utilization even higher by sharing one weight load across dozens of concurrent users—trading off per-user speed against cluster throughput.
</p>
<dl class="kv">
  <dt>TTFT</dt><dd>Time To First Token: governed by prefill compute and prompt length.</dd>
  <dt>TPOT &amp; ITL</dt><dd>Time Per Output Token (mean decode step) and Inter-Token Latency (individual token-to-token gap whose p99 tail exposes stalls): governed by decode memory bandwidth and active batch size.</dd>
  <dt>Throughput</dt><dd>System-wide tokens/s across all concurrent requests.</dd>
</dl>
<p>
  In naive <strong>static batching</strong>, every request in a batch sits frozen waiting for the single longest sequence to finish before freeing GPU slots. Modern engines pair <span class="t" data-tterm="Continuous batching" data-d="Iteration-level scheduling that inserts a waiting request into the active batch the exact step another sequence finishes.">continuous batching</span> (refilling freed slots at every single token step, like keeping every bus seat filled at every stop) with <span class="t" data-tterm="PagedAttention" data-d="Managing the KV cache in fixed-size non-contiguous memory blocks via a page table, slashing VRAM fragmentation from 60%–80% to under 4%.">PagedAttention</span>: instead of pre-reserving one giant contiguous VRAM slab per request—which wastes <strong>60%–80%</strong> of KV memory to fragmentation in vLLM benchmarks—PagedAttention borrows OS virtual-memory paging, slicing the KV cache into fixed-size blocks mapped via a page table and slashing waste to <strong>under 4%</strong>. (Module 15 unpacks PagedAttention block tables, chunked prefill, RadixAttention, and cluster-scale prefill–decode disaggregation.)
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why batching multiplies throughput—and when it stops being "free"</h4>
  <p>Every decode step must stream <strong>both</strong> model weights \(M_{\text{weights}}\) and the active batch's KV cache \(M_{\text{KV}}(B, s)\) out of HBM:</p>
  \[ t_{\text{step}} \approx \frac{M_{\text{weights}} + M_{\text{KV}}(B, s)}{\text{memory bandwidth}}, \qquad \text{throughput} \approx \frac{B}{t_{\text{step}}} \]
  <p>
    When contexts are short (or GQA/KV quantization keeps \(M_{\text{KV}} \ll M_{\text{weights}}\)) and \(B\) stays below the GPU's compute ridge point (derived in Section 5), reading the weights once serves all \(B\) sequences together—so throughput scales nearly linearly with \(B\) while per-request TPOT stays almost flat. Once long contexts make \(M_{\text{KV}}\) rival or exceed \(M_{\text{weights}}\), however, step time climbs right alongside batch size.
  </p>
</section>

<h3>4. Prefix caching and API cost estimation</h3>
<p class="bridge">
  When dozens of calls open with the exact same 20,000-token system prompt or codebase, recomputing prefill from scratch burns both latency and budget.
</p>
<p>
  Because causal attention guarantees that early tokens never depend on later ones, identical leading prompts produce identical Key and Value tensors. <span class="t" data-tterm="Prefix caching / prompt caching" data-d="Reusing cached KV states for identical leading prompt tokens across requests, cutting prefill latency and API cost by 75%–90%.">Prefix caching (prompt caching)</span>—implemented via block hashing in vLLM or tree-structured RadixAttention in SGLang (Module 15)—keeps those leading KV blocks in memory so follow-up calls skip redundant prefill and process only the new suffix, slashing TTFT several-fold and cutting input bills by <strong>75%–90%</strong>.
</p>
<ul>
  <li><strong>Strict prefix matching:</strong> changing a single token near the top invalidates everything below it—in production, teams routinely watch hit rates stay glued to 0% because line 1 of the system prompt injects a live UTC timestamp or per-request UUID (move all dynamic metadata to the tail; see Module 15).</li>
  <li><strong>Sticky routing:</strong> caches live on specific server replicas (and are scoped per account), so load balancers must preserve session affinity instead of round-robin rotating replicas mid-conversation.</li>
</ul>

<p><strong>Cost per request</strong> (splitting input into uncached \(T_{\text{uncached}}\) and cached \(T_{\text{cached}}\) tokens at per-million rates \(c_{\text{in}}, c_{\text{cache}}, c_{\text{out}}\)):</p>
\[ \text{cost per request} \approx \frac{c_{\text{in}}\cdot T_{\text{uncached}} + c_{\text{cache}}\cdot T_{\text{cached}} + c_{\text{out}}\cdot T_{\text{out}}}{10^{6}} \]
<p>
  <em>Worked check (illustrative 2026 mid-tier API rates: $3/M uncached input, $0.30/M cached input at 90% off, $15/M output; small/flash tiers run ~$0.10–$0.50/M input while flagship tiers span ~$1.25–$15/M):</em> a call with 20,000 cached prefix tokens, 500 fresh input tokens, and 1,000 output tokens drops from <strong>$0.0765</strong> uncached to <strong>$0.0225</strong> cached—a <strong>71%</strong> total reduction (cold prefix writes may add a small cache-write surcharge, and hidden reasoning tokens bill at \(c_{\text{out}}\)).
</p>
<p>Four immediate cost levers in order of leverage: (1) trim bloated prompts; (2) put static context up front for prefix caching; (3) route simple classification/extraction to small models and save flagships for hard reasoning; (4) use asynchronous batch APIs (~50% off) for offline workloads.</p>

<h3>5. Scratch-paper workbench: prefill, KV cache, and speculative decoding</h3>
<p class="bridge">
  Now let us verify this module's three core serving numbers down to the byte and millisecond—every calculation below can be checked on a pocket calculator.
</p>

<h4>5.1 Notation rules</h4>
<table class="tbl small">
  <thead><tr><th>Symbol</th><th>Meaning</th><th>Example value</th><th>Note</th></tr></thead>
  <tbody>
    <tr><td>\(B\)</td><td>Active batch size (concurrent sequences)</td><td>\(B = 1\)</td><td>Each sequence owns its own KV cache</td></tr>
    <tr><td>\(s\)</td><td>Context length (prompt + generated so far)</td><td>\(s = 4096\)</td><td>Grows by \(+1\) every decode step</td></tr>
    <tr><td>\(l\)</td><td>Number of Transformer layers</td><td>\(l = 28\)</td><td>Each layer stores one \(K\) and one \(V\) tensor</td></tr>
    <tr><td>\(h\)</td><td>Number of <strong>KV heads</strong></td><td>\(h = 16\)</td><td>Under GQA, plug in KV heads—never Query heads</td></tr>
    <tr><td>\(d\)</td><td>Dimension per head</td><td>\(d = 128\)</td><td>\(h \cdot d = 2048\) (2B-class MHA)</td></tr>
    <tr><td>\(c\)</td><td>Bytes per element</td><td>\(c = 2\)</td><td>2 for bf16/fp16, 4 for fp32, 1 for fp8/int8</td></tr>
    <tr><td>\(q,\; p\)</td><td>Draft vs. target probability for candidate token</td><td>Per step</td><td>Acceptance depends only on the ratio \(p/q\)</td></tr>
    <tr><td>\(\alpha,\; k,\; \gamma\)</td><td>Acceptance prob, draft count, draft/target cost ratio</td><td>\(k = 3,\; \gamma = 0.1\)</td><td>\(\gamma = 0.1\) means draft is 10× cheaper per step</td></tr>
  </tbody>
</table>

<h4>5.2 Autoregressive loop &amp; KV cache append</h4>
<p>
  Each generated token samples from the vocabulary categorical distribution (\(\mathrm{Cat}\), like rolling a weighted \(|\mathcal{V}|\)-sided die) formed by projecting the final hidden state \(h_t^{(l)}\) through the output head \(W_{\text{out}}\) (or \(W_E^\top\) when tied):
</p>
\[ p(x_{1:n}) = \prod_{t=1}^{n} p(x_t \mid x_{\lt t}), \qquad x_t \sim \mathrm{Cat}\!\left(\operatorname{softmax}\!\left(\frac{W_{\text{out}} h_t^{(l)}}{T}\right)\right) \]
<p>
  During prefill, all \(s\) prompt tokens run in one parallel pass (compute-bound). During decode, the model runs \(n_{\text{out}}\) strictly serial steps—appending only the single new token's Key and Value vectors onto the cached history along the sequence axis,
  \(K_{1:t} = [K_{1:t-1} \parallel k_t],\; V_{1:t} = [V_{1:t-1} \parallel v_t]\),
  cutting per-step attention cost from \(O(s^2)\) per-step recomputation down to \(O(s)\) lookup.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratch paper ①: Prefill vs. Decode timing and the GPU ridge point</h4>
  <p>
    Take a 7B bf16 model (\(N_{\text{param}} = 7\times 10^9 \implies 14\text{ GB}\) weights) on a GPU with \(150\text{ TFLOP/s}\) effective compute and \(2{,}000\text{ GB/s}\) HBM bandwidth (for real A100/H100/B200 specs, see Module 10 and Appendix C). First compute the GPU's <strong>ridge point</strong> (how many FLOPs it can perform per byte loaded before compute saturates):
  </p>
  \[ \text{ridge point} = \frac{150\times 10^{12}\text{ FLOP/s}}{2{,}000\times 10^{9}\text{ B/s}} = \mathbf{75\text{ FLOPs/byte}} \]
  <p>
    In bf16 (2 bytes/param) at 2 FLOPs/param/token, loading the weights once for \(m\) tokens gives a weight-only <strong>arithmetic intensity</strong> of \(\frac{2 N m}{2 N} = m\text{ FLOPs/byte}\) (ignoring quadratic attention FLOPs in prefill and KV reads in decode):
  </p>
  <ul>
    <li><strong>Prefill (\(s = 4096\)):</strong> intensity \(= 4096 \gg 75\) (deeply <strong>compute-bound</strong>).
      \[ \mathrm{FLOPs}_{\text{prefill}} = 2 \times 7\times 10^9 \times 4096 = 5.73\times 10^{13} \implies t_{\text{prefill}} = \frac{5.73\times 10^{13}}{1.5\times 10^{14}} = \mathbf{0.382\text{ s}} \]
    </li>
    <li><strong>Decode (\(B = 1\), 4096 output tokens, weight-dominated limit):</strong> intensity \(= 1 \ll 75\) (severely <strong>bandwidth-bound</strong>).
      \[ t_{\text{step}} \approx \frac{14\text{ GB}}{2{,}000\text{ GB/s}} = 7\text{ ms} \implies t_{\text{decode}} = 4096 \times 7\text{ ms} = \mathbf{28.67\text{ s}} \]
    </li>
  </ul>
  <p>
    Prefill takes just \(\frac{0.382}{0.382 + 28.67} \approx \mathbf{1.32\%}\) of wall-clock time—the remaining <strong>98.7%</strong> goes into streaming 14 GB of weights over and over.
  </p>
</section>
<p>
  Now raise batch size to \(B = 32\): at <em>short contexts</em> (where \(M_{\text{KV}} \ll 14\text{ GB}\)), weight arithmetic intensity rises to \(32 \lt 75\), so each step stays near \(7\text{ ms}\) and throughput leaps to \(32/0.007 \approx 4{,}571\text{ tok/s}\).
  At <em>long contexts</em>, however, KV reads take over: on a 7B model (\(l = 32,\; d = 128\)) at \(s = 4096,\; B = 32\), full MHA (\(h = 32\)) needs <strong>68.7 GB (64 GiB)</strong> of KV cache alone—bringing weights plus cache to \(14 + 68.7 = 82.7\text{ GB}\) (exceeding an 80 GB GPU) and stretching step time to \(41.4\text{ ms}\) (\(\sim 774\text{ tok/s}\)). Switching to 4:1 GQA (\(h = 8\)) slashes that cache to <strong>17.2 GB (16 GiB)</strong>, cutting total reads to \(31.2\text{ GB}\) and restoring step time to \(15.6\text{ ms}\) (\(\sim 2{,}050\text{ tok/s}\)). Modern datacenter GPUs push this ridge even higher: an H100 SXM5 delivers \(3.35\text{ TB/s}\) and \(989\text{ TFLOP/s}\) dense bf16 (ridge \(\approx 295\)), while a Blackwell B200 SXM reaches \(8.0\text{ TB/s}\) and \(2{,}250\text{ TFLOP/s}\) dense bf16 (ridge \(\approx 281\), scaling to \(4{,}500\) FP8 and \(9{,}000\) FP4 TFLOP/s).
</p>

<h4>5.3 Scratch paper ②: Byte-by-byte KV Cache accounting</h4>
<p>Each layer stores \(\mathcal{K}^{(\ell)}, \mathcal{V}^{(\ell)} \in \mathbb{R}^{B \times h \times s \times d}\) (never the \(O(s^2)\) attention matrix, which FlashAttention discards on-chip in SRAM):</p>
\[ M_{\mathrm{KV}} = \underbrace{2}_{K,V}\cdot\underbrace{l}_{\text{layers}}\cdot\underbrace{B}_{\text{batch}}\cdot\underbrace{h}_{\text{kv-heads}}\cdot\underbrace{s}_{\text{seq}}\cdot\underbrace{d}_{\text{head-dim}}\cdot\underbrace{c}_{\text{bytes/elt}} \]

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Worked example (2B-class MHA): \(B = 1,\; s = 4096,\; l = 28,\; h = 16,\; d = 128,\; c = 2\) (bf16)</h4>
  <table class="tbl small">
    <thead><tr><th>Step</th><th>Quantity</th><th>Plugged-in product</th><th>Result</th></tr></thead>
    <tbody>
      <tr><td>1</td><td>Key elements / layer</td><td>\(1 \times 16 \times 4096 \times 128\)</td><td>8,388,608</td></tr>
      <tr><td>2</td><td>Key + Value bytes / layer</td><td>\(8{,}388{,}608 \times 2\text{ bytes} \times 2\)</td><td>33,554,432 B = 32 MiB</td></tr>
      <tr><td>3</td><td>Across all 28 layers</td><td>\(33{,}554{,}432 \times 28\)</td><td>939,524,096 B = 896 MiB</td></tr>
      <tr><td>4</td><td>Decimal GB / Binary GiB</td><td>\(\div 10^9\) vs. \(\div 2^{30}\)</td><td><strong>0.9395 GB = 0.875 GiB</strong></td></tr>
    </tbody>
  </table>
  <p>
    <strong>Powers-of-2 sanity check:</strong> \(2 \times 28 \times 1 \times 2^4 \times 2^{12} \times 2^7 \times 2 = 7 \times 2^{27} = \frac{7}{8}\times 2^{30}\text{ B} = 0.875\text{ GiB}\) exactly. Per generated token, this cache grows by \(\Delta M = 2 \times 28 \times 16 \times 128 \times 2 = 229{,}376\text{ B} = \mathbf{224\text{ KiB/token}}\) (roughly 1 MiB every 4.57 tokens).
  </p>
</section>

<table class="tbl small">
  <thead><tr><th>Lever (starting from 0.940 GB / 0.875 GiB baseline)</th><th>Factor changed</th><th>New KV Cache size</th><th>Multiplier</th></tr></thead>
  <tbody>
    <tr><td>4:1 GQA (drop KV heads 16 → 4)</td><td>\(h \div 4\)</td><td>0.235 GB (0.219 GiB)</td><td>4× smaller</td></tr>
    <tr><td>KV quantization (bf16 → fp8 / int8)</td><td>\(c: 2 \to 1\)</td><td>0.470 GB (0.438 GiB)</td><td>2× smaller</td></tr>
    <tr><td>Shorten context (4,096 → 1,024)</td><td>\(s \div 4\)</td><td>0.235 GB (0.219 GiB)</td><td>4× smaller</td></tr>
    <tr><td>Raise concurrency (\(B: 1 \to 32\))</td><td>\(B \times 32\)</td><td>30.1 GB (28.0 GiB)</td><td>32× larger</td></tr>
  </tbody>
</table>
<p>
  At \(B = 32\) and \(s = 32{,}768\), this KV cache alone explodes to \(28.0 \times 8 = \mathbf{224\text{ GiB}}\)—blowing past an 80 GB A100 before even adding the model weights (~3–4 GB for a 2B model of these dimensions, or 14 GB for a 7B model). When KV capacity overflows, cut concurrency \(B\) first (leaves quality untouched) before cutting context \(s\).
</p>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Five classic KV-cache calculation traps</h4>
  <ol>
    <li><strong>Forgetting the factor of 2</strong> (counting only Key instead of Key + Value).</li>
    <li><strong>Plugging Query heads into \(h\)</strong> instead of KV heads under GQA (the #1 systematic error, overestimating VRAM 4×–8×).</li>
    <li><strong>Mixing GB and GiB</strong> (a 7.4% gap: 0.9395 GB = 0.875 GiB).</li>
    <li><strong>Sizing only for prompt length</strong> instead of prompt length plus maximum output length.</li>
    <li><strong>Forgetting to multiply by layer count \(l\)</strong>.</li>
  </ol>
</section>

<h4>5.4 Speculative decoding: exact math, exactness proof, and Scratch paper ③</h4>
<p>
  Because decode leaves GPU math cores mostly idle, verifying \(k\) candidate tokens in parallel costs almost the same wall-clock time as generating 1 token. <span class="t" data-tterm="Speculative decoding" data-d="Using a tiny fast draft model to propose k tokens and verifying all k in one parallel pass of the target model via exact rejection sampling.">Speculative decoding</span> pairs a fast "apprentice" <strong>draft model</strong> \(q\) with the large "master" <strong>target model</strong> \(p\):
</p>
<div class="flow">
  <div class="nd hi">Draft \(q\) proposes \(k\) tokens</div><div class="ar">→</div>
  <div class="nd">Target \(p\) verifies \(k\) in 1 pass</div><div class="ar">→</div>
  <div class="nd">Accept via \(\min(1, p/q)\)</div><div class="ar">→</div>
  <div class="nd hi">Resample rejection</div>
</div>
<p>
  For each drafted token \(x_j\) (with \(q(x_j) \gt 0\)), accept it with probability \(\alpha_j = \min\!\big(1,\, p(x_j)/q(x_j)\big)\). At the first rejected token, stop accepting and draw one replacement token from the <em>residual distribution</em> \(r(x)/Z\), where \(r(x) = \max(0,\, p(x) - q(x))\) and \(Z = \sum_{x'} r(x')\). Notice rejection happens <em>only</em> when the draft model is overconfident (\(q \gt p\))—a good draft model matches the target's confidence calibration, not just its top word. (A cousin trick, <strong>prompt lookup decoding</strong>, drafts candidate spans directly from the input prompt at near-zero draft cost for summarization and editing.)
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>3-step proof: why speculative decoding is mathematically lossless</h4>
  <p>For any single token position and any vocabulary item \(x\), there are two ways \(x\) can be emitted: accepted directly from \(q\), or drawn from the residual after a rejection.</p>
  <ol>
    <li>Probability of drafting and accepting \(x\): \(P(\text{accept } x) = q(x)\min\!\big(1, \frac{p(x)}{q(x)}\big) = \min\!\big(q(x),\, p(x)\big)\).</li>
    <li>Total probability of rejecting the draft:
      \[ P(\text{reject}) = 1 - \sum_{x'} \min\!\big(q(x'), p(x')\big) = \sum_{x'}\!\Big(p(x') - \min\!\big(q(x'), p(x')\big)\Big) = \sum_{x'} \max\!\big(0,\, p(x') - q(x')\big) = Z \]
    </li>
    <li>Adding both paths together, \(Z\) cancels cleanly (for \(Z \gt 0\); if \(Z = 0\), then \(q = p\) identically and rejection never occurs):
      \[ P(\text{emit } x) = \min\!\big(q(x), p(x)\big) + Z \cdot \frac{\max\!\big(0,\, p(x) - q(x)\big)}{Z} = \min(q, p) + \max(0, p - q) = p(x) \]
    </li>
  </ol>
  <p>Every token's distribution is <strong>identically \(p(x)\)</strong>—zero quality degradation, pure speed.</p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratch paper ③: Expected tokens and speedup across \(k = 3\) draft guesses</h4>
  <p>Suppose \(\gamma = 0.1\) (draft is 10× cheaper per step than target) and one verification pass yields:</p>
  <table class="tbl small">
    <thead><tr><th>\(j\)</th><th>Candidate</th><th>Draft \(q\)</th><th>Target \(p\)</th><th>Ratio \(p/q\)</th><th>Acceptance \(\alpha_j\)</th></tr></thead>
    <tbody>
      <tr><td>1</td><td>"there"</td><td>0.60</td><td>0.75</td><td>1.25</td><td>1.00</td></tr>
      <tr><td>2</td><td>"is"</td><td>0.30</td><td>0.15</td><td>0.50</td><td>0.50</td></tr>
      <tr><td>3</td><td>"a"</td><td>0.50</td><td>0.20</td><td>0.40</td><td>0.40</td></tr>
    </tbody>
  </table>
  <p>
    Because later guesses are only tested if every earlier guess passed, cumulative survival multiplies: \(P(\ge 1) = 1.00\), \(P(\ge 2) = 1.00 \times 0.50 = 0.50\), and \(P(\ge 3) = 0.50 \times 0.40 = 0.20\).
    Crucially, one verification forward pass already outputs the target distribution right after the last accepted token—giving <strong>+1 bonus/replacement token for free</strong> (so 0 accepted still yields 1 token, and 3 accepted yields 4 tokens):
  </p>
  \[ \mathbb{E}[n_{\text{tok}}] = 1\times 0.00 + 2\times 0.50 + 3\times 0.30 + 4\times 0.20 = \mathbf{2.70\text{ tokens}} \]
  <p>(Equivalently, by the tail-sum identity: \(\mathbb{E}[n_{\text{tok}}] = 1 + P(\ge 1) + P(\ge 2) + P(\ge 3) = 1 + 1.00 + 0.50 + 0.20 = 2.70\).)</p>
  <p>Each round costs 3 serial draft passes plus 1 target pass: \(\mathrm{cost} = \gamma k + 1 = 0.1\times 3 + 1 = 1.30\) target-pass equivalents, giving speedup:</p>
  \[ S = \frac{\mathbb{E}[n_{\text{tok}}]}{\gamma k + 1} = \frac{2.70}{1.30} = \mathbf{2.08\times} \]
  <p>
    With 100% acceptance (\(\alpha = 1\)), this setup's ceiling is \(4 / 1.30 \approx 3.08\times\). Even if \(\alpha_1\) drops to \(0.50\) (making \(P(\ge 1)=0.50, P(\ge 2)=0.25, P(\ge 3)=0.10\)), the tail sum still gives \(1 + 0.50 + 0.25 + 0.10 = 1.85 \gt 1.30\)—still a clear win.
  </p>
</section>

<p>Under constant per-step acceptance \(\alpha\), the geometric series gives closed-form speedup and the ultimate ceiling \(1/\gamma\):</p>
\[ S = \frac{(1 - \alpha^{k+1}) / (1 - \alpha)}{\gamma k + 1}, \qquad \lim_{k\to\infty}\lim_{\alpha\to 1} S = \frac{1}{\gamma} \]
<table class="tbl small">
  <thead><tr><th>\(\gamma\)</th><th>\(k\)</th><th>Cost / round</th><th>Break-even \(\alpha\)</th><th>\(\alpha = 0.5\)</th><th>\(\alpha = 0.7\)</th><th>\(\alpha = 0.9\)</th></tr></thead>
  <tbody>
    <tr><td>0.10</td><td>3</td><td>1.30</td><td>~0.23</td><td>1.44×</td><td>1.95×</td><td>2.65×</td></tr>
    <tr><td>0.10</td><td>5</td><td>1.50</td><td>~0.33</td><td>1.31×</td><td>1.96×</td><td>3.12×</td></tr>
    <tr><td>0.10</td><td>8</td><td>1.80</td><td>~0.44</td><td>1.11×</td><td>1.78×</td><td>3.40×</td></tr>
    <tr><td>0.05</td><td>5</td><td>1.25</td><td>~0.20</td><td>1.58×</td><td>2.35×</td><td>3.75×</td></tr>
  </tbody>
</table>
<p>
  Notice two strategic laws in that table: (1) when \(\alpha\) is modest (0.5), raising \(k\) from 3 to 8 actually <em>slows you down</em> (1.44× → 1.11×) because wasted draft passes pile up; (2) halving draft cost \(\gamma\) from \(0.10\) to \(0.05\) doubles the theoretical ceiling from 10× to 20×—paying off far more than chasing larger \(k\).
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Four things to verify before shipping speculative decoding</h4>
  <ol>
    <li><strong>Check whether batching already saturated your GPU:</strong> speculative decoding turns idle decode compute into lower single-stream latency; on heavily batched servers its net throughput win shrinks sharply.</li>
    <li><strong>Tokenizers must match 100%:</strong> otherwise \(p\) and \(q\) live on different vocabularies and acceptance collapses.</li>
    <li><strong>Measure \(\alpha\) before tuning \(k\):</strong> test 200 tokens of draft-vs.-target agreement first rather than copying someone else's \(k\).</li>
    <li><strong>Draft steps are strictly serial:</strong> verification is parallel, but \(k = 8\) still runs 8 serial draft passes—making tiny \(\gamma\) essential.</li>
  </ol>
</section>
<p>
  In 2025–2026 serving stacks (vLLM, SGLang, TensorRT-LLM), standalone draft models are increasingly replaced by lightweight hidden-state drafters such as <strong>EAGLE-2 / EAGLE-3</strong> (which feed fused hidden states from the target model into a single draft layer) and native <strong>Multi-Token Prediction (MTP)</strong> heads trained into the backbone (e.g., DeepSeek-V3/R1; see Module 21). Both share the target's tokenizer and keep \(\gamma\) tiny without hosting a separate model.
</p>

<h3>6. Logprob fingerprinting &amp; catching "silent API downgrades"</h3>
<p class="bridge">
  When a hosted model suddenly feels worse behind an unchanged model name, lightweight logprob probes separate collective placebo panic from silent quantization, kernel swaps, or routing drift.
</p>
<p>
  Every few months, the same drama erupts across developer forums and engineering Slack channels. Someone posts a screenshot of a flagship API model botching a routine refactor or dropping a closing JSON brace; within hours, hundreds of developers are convinced the provider "silently lobotomized the model overnight." Meanwhile, the status page is green, the pinned model identifier has not changed, and the official changelog is blank. Half the time, it really is collective placebo panic—confirmation bias fueled by a few unlucky high-temperature draws. The other half of the time, something genuinely shifted behind the endpoint. Separating superstition from real infrastructure drift is a core inference-engineering skill.
</p>

<h4>6.1 What can actually change behind a frozen model name</h4>
<p>
  Calling a pinned API string like <code>flagship-2026-05</code> does not mean you are executing a frozen binary on your own GPU. You are calling a live serving fleet that operators continuously tune for cost, capacity, and uptime. Four concrete changes can happen without touching the model name:
</p>
<ol>
  <li><strong>Aggressive low-bit quantization:</strong> During a traffic surge or margin squeeze, a host can drop weights from BF16 or FP8 down to 4-bit (INT4/FP4) or compress the KV cache more aggressively to fit larger batches in VRAM.</li>
  <li><strong>Inference-engine and GPU kernel swaps:</strong> Upgrading fused attention kernels, changing tensor-parallelism sharding, switching serving engines, or migrating across GPU generations alters floating-point accumulation order and numerical accuracy.</li>
  <li><strong>Dynamic traffic routing:</strong> Under peak load, a provider can tweak mixture-of-experts capacity factors, swap speculative-decoding settings, or quietly route "simple" prompts to a smaller sibling model.</li>
  <li><strong>Outright model substitution:</strong> Third-party aggregators, resellers, or misconfigured load balancers occasionally serve a cheaper checkpoint behind a premium endpoint label.</li>
</ol>

<h4>6.2 Margin shrinkage: why headline benchmarks barely flinch while production breaks</h4>
<p>
  When developers complain that an API "got dumber," providers frequently reply that their internal benchmarks show zero drop—and often both sides are telling the truth. The hidden mechanism is <strong>margin shrinkage</strong>.
</p>
<p>
  Consider a multiple-choice exam like MMLU. To score 100% on a question, the correct letter token (<code>A</code>, <code>B</code>, <code>C</code>, or <code>D</code>) only needs to beat the runner-up by the thinnest sliver. If aggressive quantization shrinks the logit margin between the right answer and the runner-up from 4.0 down to 0.4, the single-step argmax still picks the right letter, and headline MMLU barely budges by half a percent.
</p>
<p>
  Real engineering workloads look nothing like a one-token multiple-choice quiz. A multi-step reasoning chain, a strict JSON schema, or a ten-turn tool-calling agent has to stay on the rails across dozens of consecutive decisions. When quantization or kernel noise narrows the logit margin at <em>every</em> token, tiny perturbations occasionally flip an argument name, a minus sign, or a schema delimiter. Each individual slip is rare, yet across a 500-token trajectory those small errors compound—so headline accuracy looks flat while formatting reliability and tool calling quietly crumble.
</p>

<h4>6.3 Canary watchdogs and logprob fingerprinting</h4>
<p>
  You do not need an expensive full-scale benchmark run to catch backend shifts. You need a lightweight <strong>canary watchdog</strong> built on <span class="t" data-tterm="Logprob fingerprinting" data-d="Tracking token log-probabilities on a fixed set of greedy probe prompts over time to detect silent backend quantization, kernel swaps, or model substitution."><strong>logprob fingerprinting</strong></span>. Pick a small, fixed set of \(N\) canonical probe pairs \((x_i, y_i)\) (20 to 50 short prompts \(x_i\) and their day-one baseline top tokens \(y_i\) spanning sharp factual continuations, syntax, and delicate near-ties), pin temperature to \(T = 0\), and log top-\(k\) token log-probabilities on a regular schedule. Because each probe generates only a handful of tokens, running this watchdog every hour costs pennies per year.
</p>
<p>
  Compare each fresh run \(p_t\) against your day-one baseline \(p_0\) using the mean absolute logprob drift across the probe set:
</p>
\[ \Delta_{\text{probe}}(t) = \frac{1}{N}\sum_{i=1}^{N}\big|\log p_t(y_i \mid x_i) - \log p_0(y_i \mid x_i)\big| \]
<p>
  When top-\(k\) candidate distributions are returned, you can also track the probe-set KL divergence \(D_{\mathrm{KL}}(p_0 \,\|\, p_t)\) over the renormalized shared top-\(k\) support with a small tail floor \(\varepsilon\) (or track the top-1 vs. top-2 logit margin directly) to see whether mass is flattening across runner-up tokens—a direct thermometer for margin shrinkage.
</p>
<p>
  Why does this cleanly separate placebo panic from real downgrades? Even on an untouched BF16 server, dynamic batching shifts floating-point addition order, producing tiny zero-mean logprob jitter (leaving \(\Delta_{\text{probe}}\) hovering around \(10^{-3}\) to \(10^{-2}\) nats—natural-log units—and flipping top-1 tokens only on genuine near-ties). A quantization drop, by contrast, causes an immediate, persistent jump across <em>all</em> probes at once, visibly compressing top-1 vs. top-2 margins; an engine upgrade shifts the baseline to a new flat plateau; and silent model substitution blows up both \(\Delta_{\text{probe}}\) and top-\(k\) ordering overnight.
</p>
<table class="tbl small">
  <thead><tr><th>Backend event</th><th>\(\Delta_{\text{probe}}\) signature</th><th>Top-\(k\) margin &amp; token order</th><th>Verdict</th></tr></thead>
  <tbody>
    <tr><td><strong>Normal GPU batching jitter</strong></td><td>Tiny jitter (\(\sim 10^{-3}\text{–}10^{-2}\) nats)</td><td>Stable; flips only on near-ties</td><td>Benign floating-point nondeterminism</td></tr>
    <tr><td><strong>Kernel / engine upgrade</strong></td><td>Small, clean step to a new steady plateau</td><td>Margins mostly intact; rare rank swaps</td><td>Infrastructure change—verify downstream tests</td></tr>
    <tr><td><strong>Low-bit quantization downgrade</strong></td><td>Persistent jump across all probes simultaneously</td><td>Visible margin shrinkage between #1 and #2</td><td>Silent precision loss—watch tool calls &amp; JSON</td></tr>
    <tr><td><strong>Silent model substitution / routing</strong></td><td>Massive spike or bimodal oscillation by request</td><td>Completely different top-\(k\) candidates</td><td>Different checkpoint serving the endpoint</td></tr>
  </tbody>
</table>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Operational habit: log your day-one fingerprint before trusting an endpoint</h4>
  <p>
    The moment you adopt a new hosted model—especially through a third-party inference provider or router—capture its baseline logprob fingerprint on 30 short probes. If the API hides logprobs, fall back to greedy (\(T = 0\)) exact-match probes (or fixed-seed low-temperature probes) plus token-timing profiles, though exposed top-\(k\) logprobs remain the gold standard for catching silent drift before your users do.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">In short-context serving, when you raise active batch size from 1 to 32, what typically happens to single-request decode latency (TPOT)?</p>
  <ul class="opts">
    <li>It climbs roughly 32× as each sequence multiplies through weights separately</li>
    <li>It drops to 1/32 because larger batches decode tokens in parallel across steps</li>
    <li data-ok>It stays nearly flat because one HBM weight load serves all 32 sequences</li>
    <li>It swings unpredictably depending on the size of the output vocabulary</li>
  </ul>
  <p class="why">
    When \(M_{\text{KV}} \ll M_{\text{weights}}\) and \(B\) stays below the GPU's compute ridge point, each decode step is dominated by reading model weights once from HBM—so throughput scales nearly linearly with \(B\) while single-request TPOT stays roughly flat. (At very long contexts, KV-cache reads eventually push TPOT upward.)
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">A team puts a static 20,000-token system prompt at the top and moves all dynamic timestamps and user metadata to the tail, yet prefix-cache hits stay near 0% across multi-turn chats. What is the most likely serving-layer cause?</p>
  <ul class="opts">
    <li data-ok>Round-robin load balancing rotates turns across replicas without sticky routing</li>
    <li>Raising sampling temperature from 0.7 to 0.9 invalidates cached attention keys</li>
    <li>Reducing the maximum output token cap from 2,048 to 512 clears prefix KV blocks</li>
    <li>Lowering nucleus sampling top-p from 0.95 to 0.90 forces full prompt recompute</li>
  </ul>
  <p class="why">
    Prefix caches live in the HBM of specific serving replicas (and are scoped per account). Even with an identical leading prefix, round-robin routing sends follow-up turns to cold replicas and misses the cache; sampling settings like temperature, top-p, and max output length only affect decode after prefill.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Why do production serving stacks commonly quantize weights down to 4-bit while keeping activations at 8-bit or higher?</p>
  <ul class="opts">
    <li>Activation tensors store far fewer elements than the linear weight matrices</li>
    <li>Modern GPU hardware physically forbids multiplying 4-bit activation tensors</li>
    <li>Quantizing activations to 4-bit increases total model parameter count</li>
    <li data-ok>Activations hold extreme outlier channels that 4-bit integer grids crush</li>
  </ul>
  <p class="why">
    Weight distributions are compact so group-wise 4-bit quantization stays accurate; activations exhibit extreme outlier channels (LLM.int8 / Massive Activations) that blow up the quantization scale and crush normal values if forced into 4-bit integers.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In the 2B-class MHA model from Scratch paper ② (\(B = 1,\; l = 28,\; h = 16,\; d = 128\), bf16), doubling context length from 4,096 to 8,192 brings total KV Cache size to:</p>
  <ul class="opts">
    <li>0.940 GB</li>
    <li data-ok>1.879 GB</li>
    <li>3.758 GB</li>
    <li>7.516 GB</li>
  </ul>
  <p class="why">
    \(M_{\mathrm{KV}} = 2 \cdot l \cdot B \cdot h \cdot s \cdot d \cdot c\) is strictly linear in \(s\), so doubling \(s\) doubles \(939{,}524{,}096\text{ B}\) to \(1{,}879{,}048{,}192\text{ B} \approx \mathbf{1.879\text{ GB}}\) (\(1.75\text{ GiB}\)). Common traps: 0.940 GB ignores context growth; 3.758 GB plugs fp32's 4 bytes instead of bf16's 2; 7.516 GB double-counts both K/V and bytes-per-element (4× too large).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">With draft-to-target cost ratio \(\gamma = 0.1\), constant per-step acceptance \(\alpha = 0.5\), and \(k = 4\) drafted tokens per round, speculative decoding's expected speedup is closest to:</p>
  <ul class="opts">
    <li>1.00×</li>
    <li>1.25×</li>
    <li data-ok>1.38×</li>
    <li>2.00×</li>
  </ul>
  <p class="why">
    Expected tokens per round: \(\mathbb{E}[n_{\text{tok}}] = \frac{1 - 0.5^5}{1 - 0.5} = \frac{0.96875}{0.5} = 1.9375\). Round cost: \(\gamma k + 1 = 0.1 \times 4 + 1 = 1.40\). Speedup: \(1.9375 / 1.40 \approx \mathbf{1.38\times}\) (well below the theoretical \(1/\gamma = 10\times\) ceiling, yet comfortably above break-even).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">Why can a silent low-bit quantization downgrade leave headline multiple-choice accuracy (like MMLU) nearly flat while noticeably breaking multi-step tool-calling and JSON reliability?</p>
  <ul class="opts">
    <li data-ok>Narrowed margins rarely flip one argmax letter, yet errors compound over steps</li>
    <li>Multiple-choice evals run in FP32 while JSON endpoints typically use INT4</li>
    <li>Low-bit quantization alters punctuation while leaving capital letters untouched</li>
    <li>Logprob fingerprinting turns off KV prefix caching on tool-calling endpoints</li>
  </ul>
  <p class="why">
    Single-token multiple choice only needs the right letter to stay slightly ahead of #2, so shrinking a logit margin from 4.0 to 0.4 barely dents headline accuracy. Over a 500-token reasoning or tool-call sequence, narrowed margins at every step compound into dropped delimiters, wrong argument names, and broken schemas.
  </p>
</div>
`

});
