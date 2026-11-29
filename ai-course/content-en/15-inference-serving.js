/* content-en/15-inference-serving.js — Module 15: Modern high-throughput inference serving engines */

COURSE.registerEn({

  id: "m15",

  title: "Inference Serving Engines",

  tags: ["Core", "Systems", "Inference serving", "vLLM"],

  body: String.raw`
<p class="lead">
  Lecture 08 answered "how one request computes autoregressively." This lecture answers another question: when 500 requests of different lengths flood in at once, how do you divide up VRAM and latency?
  From the memory fragmentation left by static batching, to PagedAttention borrowed from the OS's paging idea,
  to token-level queue-jumping with continuous batching, and chunked prefill that decouples compute from memory access,
  we take apart the architecture of a high-throughput inference system following what engines like vLLM and TensorRT-LLM actually do.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Knowledge map and how this connects</h4>
  <p>
    <strong>What gap does this lecture fill?</strong> Lecture 08 derived the KV cache VRAM formula:
    \(M = 2 \times b \times n_{\text{layers}} \times n_{kv\_heads} \times d_{\text{head}} \times L \times B\)
    (the leading 2 is for one copy each of K and V, \(b\) is bytes per element, \(n_{kv\_heads}\) is the number of KV heads — smaller than attention heads under GQA, and \(B\) is concurrency, \(B = 1\) for a single request).<br />
    But in an online service, user prompts range from 10 to 32,000 tokens, and generation length is completely unknowable in advance.
    If you pre-allocate one contiguous block of VRAM for the worst case, <strong>VRAM utilization is often under 25%, with the rest sitting in reserved empty bubbles</strong>.<br />
    This lecture starts from the physical mechanism of OS paging to see how modern high-concurrency LLM serving actually pulls it off.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core engineering pain</h4>
  <p>
    An 8-card H100 node is serving live traffic: user A sends a 10,000-character long document with a question and wants 100 characters out;
    at the same moment, 50 users send 20-character everyday chats and want 500 characters out.
    <strong>With traditional static batching, short requests just sit and wait for the long one to finish generating; meanwhile the VRAM held by the long request makes other requests throw OOM.
    How do you let long and short requests interleave on the same GPU core?</strong>
  </p>
</section>

<h3>1. The VRAM fragmentation trap and PagedAttention virtual paging</h3>
<p class="bridge">
  <strong>Connecting back:</strong> Chapter 08 gave the KV cache VRAM formula and covered batching.
  <strong>What this section adds:</strong> in real serving, VRAM being "not enough" is often not truly not enough — it is wasted on fragmentation.
  <strong>How to read it:</strong> understand the one sentence "logically contiguous, physically scattered"; the block table and copy-on-write are both consequences of it.
</p>
<p>
  To use efficient tensor-multiplication kernels, traditional frameworks require each request's KV cache to be <strong>strictly contiguous in physical GPU memory</strong>. That causes two kinds of waste:
</p>

<table class="tbl small">
  <thead><tr><th>Fragmentation type</th><th>When it happens</th><th>Waste ratio</th><th>Physical consequence</th></tr></thead>
  <tbody>
    <tr><td><strong>Internal fragmentation</strong></td><td>Pre-allocate the maximum length for a request (say 4096), but the model hits <code>&lt;eos&gt;</code> after only 150 tokens</td><td>60% – 80%</td><td>Reserved VRAM sits idle; nobody else can use it</td></tr>
    <tr><td><strong>External fragmentation</strong></td><td>Request lifetimes interleave, with frequent allocation and release of different-sized VRAM blocks</td><td>10% – 20%</td><td>Total free VRAM is enough, but there is no large enough "contiguous" address block — a false OOM</td></tr>
  </tbody>
</table>

<h4>PagedAttention: moving the OS paging algorithm into VRAM management</h4>
<p>
  PagedAttention, proposed by a UC Berkeley team in 2023, drops the "contiguous storage" requirement:
  it cuts the KV cache into fixed-size <strong>physical blocks</strong>, each holding \(B_{\text{size}} = 16\) tokens' keys and values by default.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Core mechanism: the logical block table mapping</h4>
  <ul>
    <li><strong>Logically contiguous, physically scattered</strong>: each request still sees a logically contiguous token sequence (logical blocks 0, 1, 2…), but those blocks can be scattered anywhere in physical VRAM;</li>
    <li><strong>Allocation on demand, no internal fragmentation</strong>: only when a physical block is full with 16 tokens do you request the next free block from the physical pool. Unused blocks stay in the shared pool for other concurrent requests;</li>
    <li><strong>VRAM utilization goes up</strong>: from under 25% with traditional static reservation to <strong>over 96%</strong>. On the same hardware, concurrency can double to quadruple.</li>
  </ul>
</section>

<h4>Copy-on-write and zero-copy VRAM for parallel sampling</h4>
<p>
  In parallel sampling or beam search, several branches share the same prompt segment.
  Under PagedAttention, every child branch's logical block table points directly at the <strong>same physical blocks</strong>, with the reference count incremented by 1,
  so that prompt's physical VRAM costs <strong>zero extra overhead</strong>.
  Only when a branch emits a different token does the system copy the current physical block — that is <strong>copy-on-write (CoW)</strong>.
</p>

<h3>2. Continuous / in-flight batching</h3>
<p>
  Once fragmentation is solved, another problem drags throughput down: <strong>execution bubbles in the time dimension</strong>.
</p>

<table class="tbl">
  <thead><tr><th>Scheduling paradigm</th><th>Scheduling granularity</th><th>Execution logic</th><th>Resource waste</th></tr></thead>
  <tbody>
    <tr><td><strong>Static batching</strong></td><td>Request level</td><td>A group of requests waits for the longest one in the group to finish before releasing resources and starting the next batch</td><td>Short requests ended long ago, but for dozens of iterations afterward GPU compute sits idle and throughput cannot climb</td></tr>
    <tr><td><strong>Continuous batching</strong></td><td>Iteration level / token level</td><td>Reschedule after every token-generation step; the moment a request finishes it leaves the batch, and a newly arrived request can join the current batch <strong>in the same microsecond</strong></td><td>Compute cores stay essentially 100% loaded; waiting bubbles are eliminated</td></tr>
  </tbody>
</table>

<p>
  Under continuous batching, the prefill phase (processing a long input prompt) and the decode phase (generating one token per step) start to interleave in time.
</p>

<h3>3. Chunked prefill: decoupling long and short requests, killing TTFT spikes</h3>
<p class="bridge">
  <strong>Connecting back:</strong> Section 2 raised throughput, but under the assumption that "all requests have similar lengths."
  <strong>What this section adds:</strong> fair scheduling when lengths differ wildly — admit only a small chunk of prefill per round.
  <strong>How to read it:</strong> hold on to the \(T_{\text{budget}} = 512\) budget and see how it slices 8,000 characters into 16 pieces; the rest is a list of benefits from this scheduling.
</p>
<p>
  Continuous batching raised throughput, but brought a new problem: <strong>prefill hogs the card, so decode stalls</strong>.
</p>
<p>
  When an 8,000-character prompt arrives, prefill is compute-bound and
  it occupies GPU compute cores for several seconds. During those seconds, the decode steps of 50 ordinary users who are watching text stream in get suspended,
  and what the users see is the text suddenly stopping.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Chunked prefill scheduling mechanics</h4>
  <p>
    <strong>Core idea</strong>: set a compute budget per iteration, for example at most \(T_{\text{budget}} = 512\) prefill tokens per step.
  </p>
  <p>
    An 8,000-token long prompt is no longer computed all at once but cut into 16 small chunks (each 512 tokens).
    In each execution loop, what the system schedules is:
  </p>
  \[ B_{\text{iter}} = N_{\text{decode}} + \text{Chunk}_{\text{prefill}} \]
  <p>
    <strong>Two benefits in return</strong>:
    1. Users already outputting do not stutter; time to first token (TTFT) and time per output token (TPOT) stay smooth;
    2. Compute-heavy prefill chunks and memory-heavy decode vector multiplies complement each other on the same CUDA core, raising hardware MFU.
  </p>
</section>

<h3>4. Industrial serving metrics (the SLA trade-off triangle)</h3>
<p>
  In enterprise LLM serving monitoring, three mutually tugging metrics must be watched together:
</p>

<table class="tbl small">
  <thead><tr><th>Metric</th><th>Abbreviation</th><th>What it measures</th><th>Main bottleneck</th><th>User perception</th></tr></thead>
  <tbody>
    <tr><td><strong>Time to first token</strong></td><td>TTFT (Time To First Token)</td><td>From the user hitting send to the first character appearing on screen</td><td>Prefill throughput, network handshake</td><td>"Does it feel responsive?"</td></tr>
    <tr><td><strong>Inter-token latency</strong></td><td>TPOT (Time Per Output Token)</td><td>Average time between adjacent characters in streaming output</td><td>Decode-stage memory bandwidth (memory-bound)</td><td>"Is the stream smooth?"</td></tr>
    <tr><td><strong>Total system throughput</strong></td><td>Throughput (tokens / s)</td><td>Total tokens the cluster generates per second for all concurrent users</td><td>Batch concurrency, VRAM utilization</td><td>"Cost per million tokens"</td></tr>
  </tbody>
</table>

<p>
  <strong>The trade-off is hard</strong>: want high throughput (big batch) and TPOT and TTFT must give; want low latency and the batch cannot be big, so GPU compute sits idle.
  <strong>Real-world numbers</strong>: human reading speed is roughly 5–8 tokens/s (TPOT \(\approx 125\text{–}200\text{ ms}\)), so chat feels snappy under \(50\text{ ms}\) (20 tok/s), whereas IDE autocomplete (like Cursor Tab) demands TTFT \(< 200\text{ ms}\) or typing feels laggy.
  What modern serving architecture does is, under those hard SLA boundaries, use PagedAttention and chunked prefill to push total throughput close to the hardware ceiling.
</p>

<h3>5. Frontier serving architecture: prefill–decode disaggregated inference (PD disaggregation)</h3>
<p class="bridge">
  <strong>Connecting back:</strong> Section 3's chunked prefill eased the fight over the card between long and short requests, but it still packs prefill and decode onto <strong>the same group of GPUs</strong>.
  <strong>What this section adds:</strong> start from the physical nature of the Roofline model and see why frontier inference clusters (DistServe, Kimi Mooncake, DeepSeek-V3's online cluster) split prefill and decode completely onto two independent machine groups.
  <strong>How to read it:</strong> first work out that prefill and decode differ in arithmetic intensity by two orders of magnitude, then compute that shipping KV across machines takes only tens of milliseconds — and the "oh, of course" moment arrives.
</p>
<p>
  <strong>Real-world anchors</strong>: <strong>DistServe (OSDI 2024)</strong> first systematically proposed disaggregated prefill–decode scheduling; Moonshot AI's <strong>Mooncake (best paper at FAST 2025)</strong> upgraded it into a Kimi production architecture centered on a distributed KV cache pool; <strong>DeepSeek-V3's online inference system</strong> goes further and physically separates prefill nodes (EP32, chasing extreme TTFT) from decode nodes (EP320 massive expert parallelism, chasing peak throughput and HBM bandwidth).
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Aha moment: why prefill and decode are naturally "different species" of computation</h4>
  <p>
    Imagine two kinds of train running on the same single track: <strong>prefill is a fully loaded heavy freight train</strong> (eating all the compute, multiplying all 4,000 prompt tokens in one pass), while <strong>decode is a commuter express departing every 20 milliseconds</strong> (emitting just 1 token per step, cores nearly idle, all stuck on the bandwidth of moving hundreds of GB of weights out of HBM into the compute units).
  </p>
  <ul>
    <li><strong>Arithmetic intensity (FLOPs / bytes moved) is worlds apart</strong>: for the same bf16 weight matrix \(W\) (2 bytes per parameter), one forward multiply does \(2\) FLOPs per parameter per token.
      <ul>
        <li><strong>Prefill (processing \(L=4096\) tokens)</strong>: weights are read from HBM just once but serve 4,096 tokens → arithmetic intensity \(\approx \frac{2 \times 4096}{2} = \mathbf{4096\text{ FLOPs/byte}}\) (far above H100's ridge point of ~295 FLOPs/byte, <strong>extremely compute-bound</strong>).</li>
        <li><strong>Decode (concurrency \(B=16\) users, 1 token each per step)</strong>: the full weights are read once again but serve only 16 tokens → arithmetic intensity \(\approx \frac{2 \times 16}{2} = \mathbf{16\text{ FLOPs/byte}}\) (far below 295, <strong>extremely memory-bandwidth-bound</strong>).</li>
      </ul>
    </li>
    <li><strong>The hard cost of mixing</strong>: not only do they slow each other's latency (TTFT fights TPOT), but <strong>their optimal parallelism strategies conflict too</strong> — prefill wants small TP to reduce communication and focus on compute; decode wants large batch / large EP to gather enough memory bandwidth and KV capacity!</li>
  </ul>
</section>

<div class="flow">
  <div class="nd hi">User's long prompt arrives</div>
  <div class="ar">→</div>
  <div class="nd"><strong>Prefill cluster</strong> (compute type)<br/>low TP · finish KV at full compute</div>
  <div class="ar">RDMA KV transfer →</div>
  <div class="nd"><strong>Decode cluster</strong> (bandwidth type)<br/>large batch / large EP · steady token stream</div>
  <div class="ar">→</div>
  <div class="nd hi">TTFT and TPOT each hit their targets</div>
</div>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Hand-computing real cross-machine KV transfer time: why the network is not the bottleneck</h4>
  <p>
    You will ask: ship the KV cache computed by prefill to decode nodes across machines — won't the network clog? Take a real <strong>Llama-3-70B (GQA)</strong> and compute it (\(n_{\text{layers}} = 80,\; n_{kv\_heads} = 8,\; d_{\text{head}} = 128,\; b = 2\text{ B}\), input length \(L = 4096\)):
  </p>
  <ol>
    <li><strong>Total KV cache bytes for one 4K prompt</strong>:
      \[ M_{\text{KV}} = 2 \times 2 \times 80 \times 8 \times 128 \times 4096 \approx 1.34 \times 10^9\text{ B} \approx \mathbf{1.25\text{ GiB}} \]
    </li>
    <li><strong>Over 400 Gbps InfiniBand RDMA between machines (effective bandwidth about 45 GB/s)</strong>:
      \[ t_{\text{transfer}} = \frac{1.34\text{ GB}}{45\text{ GB/s}} \approx \mathbf{30\text{ ms}} \]
    </li>
    <li><strong>If the model uses DeepSeek-V3's MLA-compressed KV</strong> (per-token KV is only about 1/5–1/10 of traditional GQA), the same 4K prompt's cross-machine transfer drops to <strong>3–6 ms</strong> — less than one fiftieth of a human blink (300 ms), yet it buys you prefill and decode that do not interfere and can scale independently. Huge freedom.</li>
  </ol>
</section>

<table class="tbl small">
  <thead><tr><th>Serving architecture</th><th>Prefill / decode relationship</th><th>Parallelism freedom</th><th>Applicable scale and representative systems</th></tr></thead>
  <tbody>
    <tr><td><strong>Colocated + chunked prefill</strong></td><td>Interleaved on the same cards</td><td>Forced to share one TP/PP configuration</td><td>Small and medium clusters (1–8 cards), vLLM / SGLang single-machine default</td></tr>
    <tr><td><strong>Disaggregated PD</strong></td><td>Independent prefill pool + independent decode pool, async RDMA KV migration</td><td>Each sized and scaled independently by its compute / bandwidth bottleneck</td><td>Large production clusters: DistServe, Kimi Mooncake, DeepSeek-V3 online serving</td></tr>
  </tbody>
</table>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Why does PagedAttention let parallel sampling (say generating 4 different answers from one prompt concurrently) barely increase VRAM during the prompt stage?</p>
  <ul class="opts">
    <li>Because the model deletes the prompt</li>
    <li>Because the 4 branches share the same output linear layer</li>
    <li data-ok>Because all branches' logical block tables point to exactly the same read-only physical blocks (ref count goes to 4), and copy-on-write fires only when a branch emits a different token during generation</li>
    <li>Because INT4 quantization is used</li>
  </ul>
  <p class="why">
    PagedAttention borrows virtual memory management from operating systems: the KV cache computed from the prompt is kept as a single physical copy, and all child branches share that physical memory through their own page tables until they need to write a new token, at which point a new physical page block is allocated.
  </p>
</div><div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">From the Roofline model, why do frontier LLM inference clusters physically separate prefill nodes from decode nodes (PD disaggregation)?</p>
  <ul class="opts">
    <li>Because prefill can only run on CPU and decode only on GPU</li>
    <li data-ok>Because prefill has very high arithmetic intensity (compute-bound) while decode has very low arithmetic intensity (memory-bandwidth-bound); mixing them on one card not only slows TTFT/TPOT together but also conflicts on the optimal parallelism strategy</li>
    <li>Because disaggregation halves the total model weight size</li>
    <li>Because decode does not need to read the KV cache</li>
  </ul>
  <p class="why">
    Prefill reads the weights once to serve thousands of prompt tokens (compute-bound); decode reads all the weights each time to emit only a few tokens (memory-bandwidth-bound). Splitting them into independent node pools and migrating KV cache over fast RDMA (with GQA/MLA compression, only a few to tens of milliseconds) lets each pool scale independently at its own optimal parallelism.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">In disaggregated PD inference, which architectural innovation helps most with reducing cross-machine KV transfer overhead from prefill to decode?</p>
  <ul class="opts">
    <li>Increasing the vocabulary size \(V\)</li>
    <li>Swapping the activation from SwiGLU to ReLU</li>
    <li data-ok>Using GQA or MLA (multi-head latent attention) to compress each token's KV cache by an order of magnitude, combined with layer-by-layer async RDMA pipeline transfer</li>
    <li>Turning off all concurrent batching</li>
  </ul>
  <p class="why">
    The cross-machine migration bottleneck is KV cache bytes divided by network bandwidth. GQA reduces \(n_{kv\_heads}\), and DeepSeek-V2/V3's MLA compresses KV into a very low-dimensional latent vector \(c_t^{KV}\), bringing 4K-context cross-machine transfer down to milliseconds and making PD disaggregation extremely cost-effective in engineering terms.
  </p>
</div>


<h3>6. Three hard constraints on batch serving</h3>

<p>Serving throughput is not set by how fast the GPU is, but by whichever of memory, compute or scheduling runs out first. Write the three down and any capacity plan starts with an upper bound.</p>

<table class="tbl">
  <thead><tr><th>Constraint</th><th>Limited by</th><th>First symptom</th></tr></thead>
  <tbody>
    <tr><td>Memory</td><td>weights plus KV cache times concurrency</td><td>concurrency stops rising; requests queue</td></tr>
    <tr><td>Compute</td><td>multiply-accumulate per token</td><td>GPU utilisation is high but latency will not fall</td></tr>
    <tr><td>Scheduling</td><td>idle slots when long and short requests mix</td><td>average latency dragged down by a few long requests</td></tr>
  </tbody>
</table>

<p>Put one number on the memory constraint: a 7B model in bf16 is about 14 GB of weights. If the KV cache is 0.5 MB per token, then 32 concurrent requests at 4k context need \(32 \times 4000 \times 0.5\,\mathrm{MB} \approx 64\,\mathrm{GB}\). On an 80 GB card the weights plus cache already fill it, before any workspace. That is the problem PagedAttention solves: split the KV cache into fixed-size pages and allocate on demand, so waste drops from reserving the maximum length to allocating the actual length.</p>

<h3>7. Prefix caching: hit rate is margin</h3>

<p>When the same system prompt is reused, the prefix KV is identical and recomputing it is pure waste. With a prefix hit, time to first token is governed by prefilling only the unmatched remainder. Let the shared prefix be \(P\) tokens and the user input \(U\); on a hit the prefill drops from \(P+U\) to \(U\), and first-token latency falls roughly linearly with prefill tokens.</p>

<p>The arithmetic for whether it is worth building is direct: at hit rate \(r\), the saved prefill fraction is \(rP/(P+U)\). When \(P\) dwarfs \(U\) — a long fixed system prompt plus a short question — that fraction can exceed 90%, worth an order of magnitude off the prefill bill. <strong>Real-world case</strong>: coding agents like <strong>Claude Code</strong> and <strong>Cursor</strong> resend a 15K+ token system prompt, tool schemas, and repo summary on every turn while the user adds only a few dozen tokens — prefix caching hits 80%–95% and slashes both TTFT and API cost by nearly an order of magnitude.</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Historical marker, 2023</h4>
  <p>PagedAttention and continuous batching became standard in open-source inference stacks in 2023. The original paper (Kwon et al., SOSP 2023) reports a throughput gain of 2-4x at equal latency against FasterTransformer and Orca, with the gain growing for longer sequences and larger models. The general lesson: serving wins usually come from memory management, not from a faster matrix multiply.</p>
</section>

`

});
