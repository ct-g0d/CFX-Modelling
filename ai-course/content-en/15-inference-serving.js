/* content-en/15-inference-serving.js — Module 15: Modern high-throughput inference serving engines */

COURSE.registerEn({

  id: "m15",

  title: "Inference Serving Engines",

  tags: ["Core", "Systems", "Inference serving", "vLLM"],

  body: String.raw`
<p class="lead">
  Imagine an 8-GPU H100 node serving live traffic: User A submits a 10,000-token document asking for a 100-token summary, while 50 other users send 20-token chat messages expecting 500-token replies.
  Under naive static batching, the short chats sit idle waiting for the long request to finish, while reserving contiguous worst-case KV-cache buffers wastes 60%–80% of VRAM and triggers premature out-of-memory errors.
  This chapter unpacks how modern serving engines like vLLM, SGLang, and TensorRT-LLM solve these bottlenecks — using PagedAttention for memory, continuous batching and chunked prefill for scheduling, prefix caching for repeated prompts, and prefill–decode disaggregation at cluster scale.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Why single-request math is not enough</h4>
  <p>
    Earlier (Chapter 08) we derived the KV-cache footprint for a batch of requests:
    \(M = 2 \times b \times n_{\text{layers}} \times n_{\text{kv}} \times d_{\text{head}} \times L \times B\)
    (a factor of 2 for keys and values, \(b\) bytes per value, \(n_{\text{layers}}\) Transformer layers, \(n_{\text{kv}}\) KV heads, head dimension \(d_{\text{head}}\), sequence length \(L\), and batch size \(B\)).
    In production, prompt lengths span 10 to 32,000+ tokens and you never know how long a reply will run until it emits <code>&lt;eos&gt;</code>.
    Pre-allocating one contiguous worst-case buffer per request leaves <strong>60%–80% of KV VRAM sitting as unused bubbles</strong> — which is why serving engines borrow virtual-memory paging directly from operating systems.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core engineering challenge</h4>
  <p>
    How do you pack 50 short chat streams and a 10,000-token document onto the same GPUs without wasting VRAM on empty reservations, without making live replies freeze behind long prompts, and without breaking latency Service-Level Agreements (SLAs)?
  </p>
</section>

<h3>1. The VRAM fragmentation trap, PagedAttention, and preemption</h3>
<p class="bridge">
  A GPU can sit half-empty and still crash with an Out-of-Memory (OOM) error if every request demands one giant contiguous slice of VRAM for its worst-case KV cache.
  To break that wall, vLLM (Kwon et al., SOSP 2023) introduced <span class="t" data-tterm="PagedAttention" data-d="An attention memory manager that splits each request's KV cache into fixed-size non-contiguous physical VRAM blocks via a logical block table, eliminating fragmentation.">PagedAttention</span> alongside <span class="t" data-tterm="copy-on-write (CoW)" data-d="A zero-copy sharing mechanism where parallel generation branches point to the same physical prompt KV blocks and only copy a block when a branch diverges.">copy-on-write (CoW)</span> sharing.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>PagedAttention</strong> slices each request's KV cache into fixed-size non-contiguous physical VRAM blocks mapped by a page table, raising memory utilization past 96%.</p>
  <p><strong>Copy-on-write (CoW)</strong> lets parallel sampling branches share one physical copy of the prompt's KV blocks, duplicating a block only when a branch emits a different token.</p>
</section>

<p>
  In plain English, PagedAttention borrows the exact virtual-memory trick your laptop's operating system uses for RAM: instead of booking an entire empty theater row for every customer "just in case," the engine hands out seats 16 tokens at a time from a shared pool. First, look at the two kinds of waste contiguous allocation creates:
</p>

<table class="tbl small">
  <thead><tr><th>Fragmentation type</th><th>When it happens</th><th>Typical fleet waste</th><th>Physical consequence</th></tr></thead>
  <tbody>
    <tr><td><strong>Internal fragmentation &amp; reservation waste</strong></td><td>Pre-allocate max length (e.g., 4,096 tokens), yet the reply hits <code>&lt;eos&gt;</code> at 150 tokens (96.3% wasted on that request)</td><td>Majority of 60%–80% total waste</td><td>Reserved VRAM sits idle; concurrent requests are blocked</td></tr>
    <tr><td><strong>External fragmentation</strong></td><td>Requests of varying lengths allocate and free contiguous buffers out of order</td><td>~4%–10% of total waste</td><td>Total free VRAM is ample, yet no single contiguous gap fits — causing a false OOM</td></tr>
  </tbody>
</table>

<h4>PagedAttention: OS virtual paging inside GPU VRAM</h4>
<p>
  PagedAttention (Kwon et al., SOSP 2023 — delivering 2×–4× higher throughput than FasterTransformer and Orca at equal latency) drops the contiguous-storage requirement completely, partitioning KV memory into fixed-size <strong>physical blocks</strong> (typically \(B_{\text{size}} = 16\) tokens per block).
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Core mechanism: logical-to-physical block tables</h4>
  <ul>
    <li><strong>Logically contiguous, physically scattered</strong>: each request still sees logical blocks 0, 1, 2…, while the attention kernel reads their scattered physical locations through a lightweight block table;</li>
    <li><strong>Allocation on demand, near-zero internal waste</strong>: a request claims a new physical block only when its current 16-token block fills up, leaving at most one partially filled tail block (at most 15 unused token slots) per sequence;</li>
    <li><strong>Dramatic concurrency win</strong>: KV-memory utilization jumps from 20%–40% under static contiguous reservation to <strong>over 96%</strong>, letting the exact same GPUs serve 2×–4× more concurrent streams.</li>
  </ul>
</section>

<h4>Copy-on-write sharing and preemption under pressure</h4>
<p>
  During parallel sampling or beam search, multiple candidate replies share an identical prompt. Under PagedAttention, every branch's logical block table points to the <strong>same physical prompt blocks</strong> (incrementing a reference count), adding <strong>zero extra prompt VRAM</strong>. Only when a branch appends a diverging token into a shared partially filled tail block does the engine duplicate that single block — classic <strong>copy-on-write (CoW)</strong> (once past full block boundaries, diverging branches simply allocate fresh blocks with zero copying).
</p>
<p>
  What if a sudden traffic surge fills <em>every</em> physical KV block mid-generation? Because memory is paged cleanly in 16-token chunks, the scheduler can <strong>preempt</strong> a lower-priority request safely using one of two policies: <strong>swapping</strong> its KV blocks over PCIe into host CPU RAM until space clears, or <strong>evicting and recomputing</strong> those KV blocks later (now the default in modern engines like vLLM V1 on H100/B200 GPUs, since recomputing short-to-medium prefixes beats PCIe transfer latency).
</p>

<h3>2. Continuous batching and chunked prefill</h3>
<p class="bridge">
  Eliminating VRAM fragmentation packs far more requests onto each GPU, yet a second bottleneck immediately steals throughput: <strong>scheduling bubbles</strong>.
  Modern engines replace rigid static batches with <span class="t" data-tterm="continuous batching" data-d="Iteration-level scheduling that evicts finished requests and admits new ones after every single decode step, eliminating idle GPU bubbles.">continuous batching</span> (Orca; Yu et al., OSDI 2022) and pair it with <span class="t" data-tterm="chunked prefill" data-d="Slicing long prompt prefills into fixed-size token chunks interleaved with active decode steps so huge prompts never freeze streaming users.">chunked prefill</span> (Sarathi-Serve; Agrawal et al., OSDI 2024).
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Continuous batching</strong> reschedules at every decode step, immediately evicting finished requests and admitting queued arrivals to eliminate idle GPU gaps.</p>
  <p><strong>Chunked prefill</strong> slices long prompt prefills into fixed-size token chunks (e.g., 512 tokens) interleaved with active decode steps, preventing multi-second streaming freezes.</p>
</section>

<p>
  Think of static batching like a tour bus that refuses to let anyone step off until the slowest shopper returns; continuous batching is a subway train whose doors open at every single token step.
</p>

<table class="tbl">
  <thead><tr><th>Scheduling paradigm</th><th>Granularity</th><th>Execution logic</th><th>Hardware utilization</th></tr></thead>
  <tbody>
    <tr><td><strong>Static batching</strong></td><td>Request level</td><td>Every request in a batch waits for the single longest reply to finish before slots are freed</td><td>Finished slots sit idle for dozens or hundreds of steps, starving throughput</td></tr>
    <tr><td><strong>Continuous batching</strong></td><td>Iteration / token level</td><td>Reschedule after every single decode step; finished requests exit immediately and waiting requests join on the very next step (within tens of milliseconds)</td><td>Active batch stays full; waiting bubbles disappear</td></tr>
  </tbody>
</table>

<h4>Chunked prefill: stopping giant prompts from freezing active chats</h4>
<p>
  Continuous batching eliminates idle gaps, yet introduces a nasty twist: <strong>prefill hogs the GPU while active decodes stall</strong>.
  When a user submits an <strong>8,192-token</strong> document, its compute-heavy prefill pass can occupy the GPU for seconds — freezing every concurrent chat user mid-sentence.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Chunked prefill scheduling mechanics</h4>
  <p>
    Fix a shared per-iteration token budget — for example, \(T_{\text{budget}} = 512\) total tokens per forward pass.
    Instead of running all 8,192 prompt tokens in one monolithic block, the scheduler caps total tokens per step at:
  </p>
  \[ B_{\text{iter}} = N_{\text{decode}} + N_{\text{prefill\_chunk}} \le T_{\text{budget}} \]
  <p>
    Here \(N_{\text{decode}}\) active streaming requests contribute 1 decode token each, and \(N_{\text{prefill\_chunk}}\) tokens from a queued prompt fill the remaining budget. On an idle GPU (\(N_{\text{decode}} = 0\)), the 8,192-token prompt finishes in <strong>16 chunks</strong> of 512 tokens; alongside \(N_{\text{decode}} = 64\) active chats, each step runs \(N_{\text{prefill\_chunk}} = 448\) prompt tokens, finishing in \(\lceil 8{,}192 / 448 \rceil = \mathbf{19\text{ iterations}}\) (\(18 \times 448 + 128\)).
  </p>
  <p><strong>The real engineering trade-off:</strong></p>
  <ol>
    <li>Spreading the 8,192-token prompt across 16–19 iterations slightly raises that single giant prompt's own time to first token (TTFT), yet completely eliminates multi-second streaming freezes for all concurrent decode users;</li>
    <li>Mixing compute-heavy prefill tokens with memory-bandwidth-bound decode tokens in the same matrix multiplication keeps Streaming Multiprocessors (SMs) and Tensor Cores busy, raising Model FLOPs Utilization (MFU).</li>
  </ol>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild · Head-of-line freezes before chunked prefill (2024)</h4>
  <p>
    Before chunked prefill became standard in vLLM and SGLang in 2024 (building on Sarathi-Serve's stall-free scheduling), teams running early continuous-batching clusters kept seeing a puzzling failure mode: average throughput looked great, yet live chat users complained of random multi-second freezes mid-sentence.
    The culprit was <strong>head-of-line blocking</strong>. Whenever a single user pasted a 100K-token codebase or legal filing onto a shared replica, the scheduler handed the entire GPU to that one monolithic prefill pass, spiking inter-token pauses for every concurrent chat from ~30 ms into multi-second stalls.
    Slicing long prompts into fixed micro-batches interleaved with active decode steps eliminated those freezes — and modern 2025–2026 engines such as <strong>vLLM V1</strong> unify new prompt chunks, active decodes, and preempted recomputes inside one chunked-prefill scheduler loop.
  </p>
</section>

<h3>3. Serving metrics, SLA math, and the three capacity bounds</h3>
<p class="bridge">
  In production serving, speed is never one number — it is a three-way tug-of-war between <span class="t" data-tterm="TTFT (Time To First Token)" data-d="Latency from sending a request until the first output token appears, dominated by prompt prefill and queueing.">TTFT</span>, <span class="t" data-tterm="TPOT (Time Per Output Token)" data-d="Mean time between consecutive streamed output tokens across a response, dominated by HBM memory bandwidth.">TPOT</span>, and total cluster throughput, bounded by whichever of memory, compute, or scheduling runs out first.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>TTFT (Time To First Token)</strong> measures wait time until the first output token appears (prefill- and queue-bound).</p>
  <p><strong>TPOT vs. ITL</strong>: <strong>TPOT (Time Per Output Token)</strong> is the <em>average</em> spacing between streamed tokens across a reply, while <strong>ITL (Inter-Token Latency)</strong> measures each individual token-to-token gap (whose p99 tail exposes head-of-line freezes).</p>
</section>

<p>
  Think of a restaurant: TTFT is how long until the first course hits your table, TPOT is how evenly the remaining courses arrive, and cluster throughput is how many tables the kitchen turns per hour. For a reply of \(N_{\text{out}}\) output tokens, total response time obeys:
</p>
\[ \text{E2E Latency} = \text{TTFT} + (N_{\text{out}} - 1) \times \text{TPOT} \]

<table class="tbl small">
  <thead><tr><th>Metric</th><th>What it measures</th><th>Main bottleneck</th><th>User / business impact</th></tr></thead>
  <tbody>
    <tr><td><strong>TTFT</strong></td><td>Time from request arrival until the first output token appears</td><td>Prefill compute, queueing, network handshake</td><td>"Does it feel responsive?" (autocomplete needs TTFT \(\lt 200\text{ ms}\))</td></tr>
    <tr><td><strong>TPOT / p99 ITL</strong></td><td>Average (and tail) spacing between consecutive output tokens</td><td>Decode HBM bandwidth (memory-bound)</td><td>"Is streaming smooth?" (human reading is ~5–8 tok/s; \(\lt 50\text{ ms}\), or \(\gt 20\text{ tok/s}\), feels snappy)</td></tr>
    <tr><td><strong>Throughput (tok/s)</strong></td><td>Total tokens generated per second across all concurrent users</td><td>Batch concurrency, VRAM capacity</td><td>"Cost per million tokens"</td></tr>
  </tbody>
</table>

<h4>The three hard capacity bounds on batch serving</h4>
<table class="tbl small">
  <thead><tr><th>Constraint</th><th>Limited by</th><th>First symptom in production</th></tr></thead>
  <tbody>
    <tr><td><strong>Memory capacity</strong></td><td>Model weights + KV cache \(\times\) concurrency</td><td>Active batch stops growing; requests pile up in the queue</td></tr>
    <tr><td><strong>Compute</strong></td><td>Matrix multiply-accumulates per token</td><td>Tensor Core / SM compute utilization (MFU) saturates; adding batch size raises step latency linearly</td></tr>
    <tr><td><strong>Scheduling</strong></td><td>Mixing giant prompts with short replies</td><td>p99 ITL and average latency dragged down by a few huge requests</td></tr>
  </tbody>
</table>

<p>
  Put concrete numbers on the memory wall: a <strong>7B MHA model</strong> (such as Llama-2-7B) in bf16 holds ~14 GB of weights and roughly <strong>0.5 MiB/token</strong> of KV cache (\(2 \times 2 \times 32 \times 32 \times 128 = 524{,}288\text{ B}\)). Just 32 concurrent 4,096-token requests consume \(32 \times 4{,}096 \times 0.5\text{ MiB} = \mathbf{64\text{ GiB}}\) (\(\approx 68.7\text{ GB}\)), saturating an 80 GB GPU alongside the weights before workspace buffers even start. Switching to <strong>GQA-8</strong> (like Llama-3-8B, which shrinks KV cache \(4\times\) to 128 KiB/token) cuts those exact 32 requests down to <strong>16 GiB (~17.2 GB)</strong> — quadrupling memory headroom before you even turn on FP8 KV compression.
</p>
<p>
  Because raw tokens/s means little if latency SLOs break, production teams optimize <span class="t" data-tterm="goodput" data-d="Maximum request rate (requests/sec) a serving system sustains while simultaneously meeting both TTFT and TPOT/p99 ITL latency objectives."><strong>goodput</strong></span> — the maximum request rate meeting <em>both</em> TTFT and TPOT/p99 ITL Service-Level Objectives simultaneously. At low batch concurrency, engines also pair continuous batching with speculative decoding or native MTP verification tokens (Chapter 08) inside the same iteration budget to raise decode arithmetic intensity.
</p>

<h3>4. Prefix caching and RadixAttention: hit rate is margin</h3>
<p class="bridge">
  In real applications — system prompts, agent tool definitions, multi-turn chats, and long-document Q&amp;A — thousands of requests start with the exact same multi-thousand-token prefix.
  Recomputing those identical KV blocks on every turn is pure waste; <span class="t" data-tterm="prefix caching" data-d="Reusing previously computed KV-cache blocks for prompts that share an identical leading token sequence, skipping redundant prefill compute.">prefix caching</span> turns repeated prompts into instant KV lookups.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Prefix caching</strong> reuses cached KV blocks whenever a new request starts with the exact same leading token sequence as an earlier request.</p>
  <p><strong>RadixAttention</strong> (SGLang; Zheng et al., NeurIPS 2024) organizes cached KV blocks inside a Least-Recently-Used (LRU) radix tree so arbitrary overlapping prefixes across chats and agents are matched and evicted automatically.</p>
</section>

<p>
  Both vLLM (via block-hash Automatic Prefix Caching) and SGLang (via <strong>RadixAttention</strong>'s LRU prefix tree) keep recently computed KV blocks alive across tiered storage — GPU VRAM, host DRAM, NVMe SSD, or distributed KV pools (via transfer layers such as <strong>LMCache</strong>, <strong>Mooncake</strong>, and <strong>NIXL</strong>) — instead of discarding them when a request ends.
  Suppose every query carries a shared prefix of \(P\) tokens followed by \(U\) unique user tokens. On a cache hit, the engine skips prefilling the \(P\) prefix tokens and processes only the \(U\) new tokens. At cache hit rate \(r\), the fraction of prefill tokens (and linear-layer prefill FLOPs) skipped is:
</p>
\[ \text{Saved prefill fraction} = \frac{r \, P}{P + U} \]
<p>
  <em>Quadratic-attention note:</em> for causal self-attention (whose full cost scales as \(\tfrac{1}{2}(P+U)^2\)), caching \(P\) tokens skips \(\tfrac{1}{2}P^2\) while the \(U\) new tokens still attend over (and read from HBM) all \(P\) cached KVs plus themselves — so the skipped <em>fraction</em> of attention FLOPs is \(r\bigl(\tfrac{P}{P+U}\bigr)^2\), strictly smaller than \(\tfrac{rP}{P+U}\) whenever \(U \gt 0\), even though eliminating the quadratic \(O(P^2)\) prefix pass dominates absolute FLOP savings on very long prompts (\(P \gg d_{\text{model}}\)).
  When \(P\) dwarfs \(U\) — for instance, a legal or financial assistant resending a 15K-token handbook with a 50-token user question — prefix caching achieves an 80%–95% hit rate and slashes both TTFT and prefill compute by nearly an order of magnitude.
</p>
<p>
  <strong>When prefix caching does not pay off — and why routing matters:</strong> on unique one-off prompts with no shared headers, caching adds lookup overhead while crowding active KV concurrency; similarly, blind round-robin load balancers scatter repeated turns across cold replicas, so multi-node fleets pair caching with <strong>prefix-aware routing</strong> (consistent-hash or radix-tree routing, e.g., SGLang Router) to keep warm prefixes sticky.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild · Timestamp cache-busters and timing side-channels (2024–2025)</h4>
  <p>
    Once OpenAI and Anthropic rolled out prompt caching in 2024, production teams repeatedly discovered how unforgiving byte-for-byte prefix matching is: putting a live timestamp (<code>Current time: 14:32:09</code>) or a per-request trace ID on <strong>line 1</strong> of a system prompt broke the prefix match at token 1 on every single request.
    Cache hit rates silently collapsed to 0%, multiplying both TTFT and monthly API bills until engineers moved all dynamic metadata to the <em>end</em> of the prompt.
  </p>
  <p>
    Prefix caching also created an unexpected security wrinkle: researchers demonstrated <strong>cache-timing side-channel probes</strong> against shared serving pools. Because a cached prefix returns its first token noticeably faster than a cold prefill, timing TTFT could reveal whether another user had recently sent a specific prompt — pushing hosted providers to isolate KV prefix caches strictly per organization or API tenant.
  </p>
</section>

<h3>5. Frontier serving: prefill–decode (PD) disaggregation</h3>
<p class="bridge">
  Chunked prefill eases interference on a single server, yet prefill and decode remain fundamentally opposite physical workloads fighting over the same GPUs.
  At large cluster scale, frontier systems split them onto dedicated pools via <span class="t" data-tterm="prefill–decode (PD) disaggregation" data-d="Running compute-bound prefill and bandwidth-bound decode on separate GPU pools connected by fast RDMA KV-cache transfer so each scales independently.">prefill–decode (PD) disaggregation</span> — and the Roofline numbers below prove why shipping KV caches across Remote Direct Memory Access (RDMA) takes only milliseconds.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Prefill–decode (PD) disaggregation</strong> physically separates compute-bound prefill GPUs from memory-bandwidth-bound decode GPUs, streaming finished KV caches between them asynchronously over RDMA.</p>
</section>

<p>
  <strong>Production milestones</strong>: <strong>DistServe (OSDI 2024)</strong> formalized disaggregated prefill–decode scheduling; Moonshot AI's <strong>Mooncake (Best Paper, FAST 2025)</strong> scaled it into a distributed KV-cache pool powering Kimi; and <strong>DeepSeek-V3's online serving fleet</strong> physically separates prefill nodes (32-way expert parallelism, EP32, chasing low TTFT) from decode nodes (EP320 massive expert parallelism, chasing aggregate HBM bandwidth and high batch concurrency).
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Why prefill and decode are completely different species on the Roofline</h4>
  <p>
    Think of two trains forced onto one track: <strong>prefill is a heavy freight train</strong> (multiplying thousands of prompt tokens at once, maxing out Tensor Cores), while <strong>decode is a commuter express departing every 20 ms</strong> (emitting 1 token per user per step, stuck hauling hundreds of GB of weights out of high-bandwidth GPU memory, HBM).
  </p>
  <ul>
    <li><strong>Arithmetic intensity (weight-only approximation)</strong>: for bf16 weights (2 bytes/param) at 2 FLOPs per param per token, compare against an <strong>H100 SXM5 (dense bf16)</strong> ridge point of \(\approx 295\text{ FLOPs/byte}\):
      <ul>
        <li><strong>Prefill (\(L = 4{,}096\) prompt tokens)</strong>: weights load once for 4,096 tokens \(\implies \text{AI}_{\text{weight}} \approx \frac{2 \times 4{,}096}{2} = \mathbf{4{,}096\text{ FLOPs/byte}}\) (even counting activation I/O, true GEMM AI is ~1,365–2,048 for \(d_{\text{model}} = 4{,}096\text{–}8{,}192\) — still far above 295: <strong>heavily compute-bound</strong>).</li>
        <li><strong>Decode (\(B = 16\) users, 1 token each)</strong>: full weights load once for just 16 tokens \(\implies \text{AI}_{\text{weight}} \approx \frac{2 \times 16}{2} = \mathbf{16\text{ FLOPs/byte}}\) (and reading the KV cache pulls AI even lower — far below 295: <strong>heavily memory-bandwidth-bound</strong>).</li>
      </ul>
    </li>
    <li><strong>Conflicting parallelism</strong>: prefill prefers compact tensor parallelism (TP) or expert parallelism (EP) to minimize network sync and finish compute fast; decode prefers wide batching and wide EP/pipeline parallelism (PP) to pool HBM bandwidth and KV capacity.</li>
  </ul>
</section>

<div class="flow">
  <div class="nd hi">Long prompt<br/>arrives</div>
  <div class="ar">→</div>
  <div class="nd"><strong>Prefill pool</strong><br/>compact TP/EP · compute</div>
  <div class="ar">RDMA KV →</div>
  <div class="nd"><strong>Decode pool</strong><br/>wide batch/EP · HBM</div>
  <div class="ar">→</div>
  <div class="nd hi">TTFT &amp; TPOT<br/>hit SLO</div>
</div>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Hand-computing cross-node KV transfer time: why the network does not clog</h4>
  <p>
    Won't shipping KV caches from prefill nodes to decode nodes saturate the cluster network? Check a real <strong>Llama-3-70B (GQA-8)</strong> prompt (\(n_{\text{layers}} = 80,\; n_{\text{kv}} = 8,\; d_{\text{head}} = 128,\; b = 2\text{ B},\; L = 4{,}096\)):
  </p>
  <ol>
    <li><strong>Total KV bytes for one 4K prompt</strong>:
      \[ M_{\text{KV}} = 2 \times 2 \times 80 \times 8 \times 128 \times 4{,}096 \approx \mathbf{1.34\text{ GB}}\; (1.25\text{ GiB}) \]
    </li>
    <li><strong>Over 400 Gbps InfiniBand RDMA (~45 GB/s effective throughput)</strong>:
      \[ t_{\text{transfer}} = \frac{1.34\text{ GB}}{45\text{ GB/s}} \approx \mathbf{30\text{ ms}} \]
    </li>
    <li><strong>With DeepSeek-V3's Multi-Head Latent Attention (MLA)</strong> (61 layers storing \(512 + 64 = 576\) compressed latent + decoupled RoPE values per token = 70.3 KB/tok in bf16, roughly \(1/4\text{–}1/5\) of Llama-3-70B's GQA-8), that 4K prompt shrinks to <strong>288 MB (274.5 MiB)</strong> and transfers in <strong>~6.4 ms</strong> in bf16 — or <strong>~3.2–3.6 ms</strong> with FP8 KV compression (~1/10th of bf16 GQA-8). Better still, engines stream each layer's KV cache asynchronously as soon as it finishes prefill, and rack-scale NVLink domains (e.g., Blackwell GB200 NVL72) shrink migration even further.</li>
  </ol>
</section>

<table class="tbl small">
  <thead><tr><th>Serving architecture</th><th>Prefill / decode layout</th><th>Parallelism freedom</th><th>Typical scale &amp; systems</th></tr></thead>
  <tbody>
    <tr><td><strong>Colocated + chunked prefill</strong></td><td>Interleaved on the same GPUs</td><td>Must share one TP/PP/EP layout</td><td>Small to medium clusters (1–8 GPUs): vLLM / SGLang default</td></tr>
    <tr><td><strong>Disaggregated PD</strong></td><td>Dedicated prefill pool + dedicated decode pool linked by async RDMA or NVLink</td><td>Each pool scales independently for compute vs. HBM bandwidth</td><td>Large production fleets: DistServe, Kimi Mooncake, DeepSeek-V3</td></tr>
  </tbody>
</table>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild · DeepSeek's Open Source Week serving disclosure (Feb 2025)</h4>
  <p>
    In late February 2025, DeepSeek published a rare 24-hour production telemetry snapshot from its V3/R1 serving fleet (averaging 226.75 H800 nodes and 608B input tokens in one day).
    The fleet physically disaggregated prefill onto compact EP32 units (low TTFT) and decode onto massive EP320 units (HBM bandwidth and concurrency), backed by a VRAM-and-disk KV prefix cache.
    Across real traffic, the on-disk KV tier alone hit <strong>56.3%</strong> (342B of 608B input tokens), proving PD disaggregation and prefix caching drive frontier-scale serving economics.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Why does PagedAttention let parallel sampling (generating 4 candidate replies from one shared prompt) add virtually zero extra prompt VRAM?</p>
  <ul class="opts">
    <li>The engine offloads shared prompt KV tensors to host CPU RAM during parallel runs</li>
    <li>The four branches evict the shared prompt KV cache right after emitting token 1</li>
    <li data-ok>All branches map to one physical prompt copy and duplicate blocks only on write</li>
    <li>All branches reuse identical generated tokens until the shared prefix terminates</li>
  </ul>
  <p class="why">
    Under copy-on-write (CoW), every branch's logical block table points to the exact same physical prompt blocks (with reference count 4). A block is duplicated only when a branch writes a diverging token into a shared partially filled tail block.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">What is the primary engineering trade-off of slicing an 8,192-token prompt into bounded chunks (up to 512 tokens per step) under chunked prefill?</p>
  <ul class="opts">
    <li data-ok>Prevents multi-second decode stalls for active users at a slight TTFT cost on big prompts</li>
    <li>Halves total KV-cache VRAM while forcing every concurrent request to finish at the same step</li>
    <li>Cuts the huge prompt's TTFT by 16× while pausing all active streaming users between chunks</li>
    <li>Removes the need for PagedAttention by keeping every active KV cache strictly contiguous</li>
  </ul>
  <p class="why">
    Spreading a massive prompt across 16–19 iterations (depending on active decode concurrency) slightly lengthens its own TTFT, but interleaving prefill chunks with active decode tokens eliminates head-of-line blocking (p99 ITL freezes) and improves Tensor Core utilization.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">A streaming request experiences \(\text{TTFT} = 250\text{ ms}\), average \(\text{TPOT} = 25\text{ ms}\), and generates \(N_{\text{out}} = 41\) tokens. What is its total end-to-end latency?</p>
  <ul class="opts">
    <li>1,000 ms</li>
    <li>1,025 ms</li>
    <li data-ok>1,250 ms</li>
    <li>1,275 ms</li>
  </ul>
  <p class="why">
    The first token arrives at TTFT (250 ms), and the remaining \(N_{\text{out}} - 1 = 40\) tokens take \(40 \times 25 = 1{,}000\text{ ms}\), totaling \(250 + 1{,}000 = 1{,}250\text{ ms}\) (1.25 s). (1,275 ms is the classic off-by-one trap multiplying by all 41 tokens.)
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Every query in a legal Q&amp;A app shares a \(P = 9{,}000\)-token reference prefix plus \(U = 1{,}000\) new user tokens. At a prefix-cache hit rate of \(r = 0.80\), what percentage of total prefill tokens is skipped?</p>
  <ul class="opts">
    <li>64%</li>
    <li data-ok>72%</li>
    <li>80%</li>
    <li>90%</li>
  </ul>
  <p class="why">
    Using \(\frac{r P}{P + U} = \frac{0.80 \times 9{,}000}{9{,}000 + 1{,}000} = \frac{7{,}200}{10{,}000} = 0.72 = 72\%\) of prefill tokens skipped.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Why can placing a live timestamp (<code>Current time: 14:32:09</code>) on line 1 of a 15,000-token system prompt drop prefix-cache hit rates to 0%?</p>
  <ul class="opts">
    <li data-ok>Prefix trees match sequentially from token 1, so any early change breaks all later blocks</li>
    <li>Prefix trees hash only the last 512 tokens, so short system headers overwrite older entries</li>
    <li>Prefix caching indexes only user turns and skips system-role prompts during block lookup</li>
    <li>Dynamic timestamps force the scheduler to evict active blocks before prefill can finish</li>
  </ul>
  <p class="why">
    Causal attention makes every token's KV vector depend on all preceding tokens. Changing token 1 changes every subsequent block hash, breaking prefix reuse completely — which is why dynamic metadata must sit at the tail of the prompt.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">From the Roofline model, why do frontier clusters physically separate prefill and decode pools (PD disaggregation) and benefit hugely from GQA or MLA?</p>
  <ul class="opts">
    <li>Prefill is HBM-bandwidth-bound while decode is compute-bound; GQA eliminates RDMA syncs</li>
    <li>Disaggregation halves total model weights in VRAM, while MLA removes KV-cache transfers</li>
    <li>Colocated GPUs cannot share prefix blocks, while GQA halves attention head projections</li>
    <li data-ok>Prefill is compute-bound while decode is bandwidth-bound; GQA/MLA shrink RDMA transfers</li>
  </ul>
  <p class="why">
    Prefill achieves high arithmetic intensity (compute-bound) whereas decode sits far below the GPU ridge point (memory-bandwidth-bound). Separating them lets each pool pick its optimal parallelism while GQA/MLA shrink cross-node KV migration to a few milliseconds.
  </p>
</div>
`

});
