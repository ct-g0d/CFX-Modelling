/* content/15-inference-serving.js · 模块 15：现代高性能推理 Serving 引擎 */
COURSE.register({
  id: "m15",
  part: 3,
  num: "15",
  title: "推理 Serving 引擎",
  en: "Inference Serving Engines",
  minutes: 45,
  tags: ["核心", "系统", "推理 Serving", "vLLM"],
  body: String.raw`
<p class="lead">
  第 08 讲回答了「单次请求怎么算自回归」；这一讲回答另一个问题：同时涌进 500 个长度不同的请求，显存和延迟该怎么分。
  从静态 Batching 留下的显存碎片，到借操作系统分页思想做出来的 PagedAttention，
  再到 Token 级插队的 Continuous Batching，以及把计算与访存解耦的 Chunked Prefill，
  下面按 vLLM、TensorRT-LLM 这类引擎的实际做法，把高吞吐推理系统的架构拆开看。
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>知识地图与承接关系</h4>
  <p>
    <strong>这一讲补的是哪一段？</strong>第 08 讲推导过 KV Cache 显存公式：
    \(M = 2 \times b \times n_{\text{layers}} \times n_{kv\_heads} \times d_{\text{head}} \times L \times B\)
   （首个 2 表示 K 与 V 各一份，\(b\) 为每元素字节数，\(n_{kv\_heads}\) 为 KV 头数——GQA 下小于注意力头数，\(B\) 为并发数，单请求时 \(B = 1\)）。<br />
    但线上服务里，用户的 Prompt 长度从 10 到 32,000 不等，生成长度事先也完全没法预知。
    如果按最坏情况预先分配一块连续显存，<strong>显存利用率往往不到 25%，剩下的全被预留出来的空白泡泡占着</strong>。<br />
    这一讲从操作系统分页的物理机制讲起，看现代大模型高并发服务到底是怎么做到的。
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>工程核心痛点</h4>
  <p>
    一个 8 卡 H100 节点正在承载线上流量：用户 A 发来 10,000 字的长文档提问，要求输出 100 字；
    与此同时，50 个用户发来 20 字的日常对话，要求输出 500 字。
    <strong>用传统的静态批处理，短请求只能原地等长请求全部生成完；而长请求占住的显存又会让别的请求直接报 OOM。
    怎么才能让长短请求在同一个 GPU 核心上穿插着走？</strong>
  </p>
</section>

<h3>1. 显存碎片困境与 PagedAttention 虚拟分页</h3>
<p class="bridge">
  <strong>接上一节</strong>：第 08 章给过 KV Cache 的显存公式，也讲过批处理。
  <strong>本节只加一件事</strong>：真实服务里显存"不够用"，很多时候不是真不够，而是被碎片浪费了。
  <strong>怎么读</strong>：理解"逻辑连续、物理离散"这一句话，后面的块表与写时复制都是它的推论。
</p>
<p>
  传统框架为了用上高效的张量乘法内核，要求每个请求的 KV Cache 在 GPU 显存物理地址上<strong>严格连续</strong>。这带来两种浪费：
</p>

<table class="tbl small">
  <thead><tr><th>碎片类型</th><th>发生场景</th><th>浪费比例</th><th>物理后果</th></tr></thead>
  <tbody>
    <tr><td><strong>内部碎片 (Internal Fragmentation)</strong></td><td>为请求预先分配最大长度（如 4096），但模型只输出 150 个 Token 就遇到了 <code>&lt;eos&gt;</code></td><td>60% ~ 80%</td><td>预留显存空置，其他人无法使用</td></tr>
    <tr><td><strong>外部碎片 (External Fragmentation)</strong></td><td>不同请求的生命周期交错，频繁申请和释放不同尺寸的显存块</td><td>10% ~ 20%</td><td>总空闲显存足够，但没有足够大的「连续」地址块，直接引发伪 OOM</td></tr>
  </tbody>
</table>

<h4>PagedAttention：把操作系统的分页算法搬进显存管理</h4>
<p>
  UC Berkeley 团队 2023 年提出的 PagedAttention 不再要求「连续存储」：
  它把 KV Cache 切成固定大小的<strong>物理块（Physical Blocks）</strong>，每块默认容纳 \(B_{\text{size}} = 16\) 个 Token 的 Key 和 Value。
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>核心机制：逻辑块表（Block Table）映射</h4>
  <ul>
    <li><strong>逻辑连续，物理离散</strong>：每个请求看到的仍是逻辑上连续的 Token 序列（逻辑块 0, 1, 2...），但这些块在物理显存里可以散落在任意角落；</li>
    <li><strong>按需分配，没有内部碎片</strong>：上一个物理块装满 16 个 Token，才去物理池里申请下一个空闲块。没用到的块一直留在公共池中，给其他并发请求共享；</li>
    <li><strong>显存利用率上去了</strong>：从传统静态预留的不到 25%，提到 <strong>96% 以上</strong>。同样的硬件，承载的并发量能翻 2~4 倍。</li>
  </ul>
</section>

<h4>写时复制（Copy-on-Write）与并行采样零显存复制</h4>
<p>
  多候选项生成（Parallel Sampling）或束搜索（Beam Search）里，多个分支共享同一段 Prompt。
  在 PagedAttention 下，所有子分支的逻辑块表直接指向<strong>相同的物理块</strong>，引用计数（Ref Count）加 1，
  这部分 Prompt 的物理显存占用是 <strong>0 额外开销</strong>。
  只有某个分支吐出不同的 Token 时，系统才把当前物理块复制一份，也就是<strong>写时复制（CoW）</strong>。
</p>

<h3>2. 动态连续批处理 (Continuous / In-Flight Batching)</h3>
<p>
  显存碎片解决之后，还有一个拖吞吐的问题：<strong>时间维度上的执行气泡</strong>。
</p>

<table class="tbl">
  <thead><tr><th>调度范式</th><th>调度颗粒度</th><th>执行逻辑</th><th>资源浪费情况</th></tr></thead>
  <tbody>
    <tr><td><strong>静态批处理 (Static Batching)</strong></td><td>请求级（Request-level）</td><td>一组请求要等全组最长的那一个生成完，才能释放资源、开始下一批</td><td>短请求早就结束了，后面几十步迭代里 GPU 算力一直空着，吞吐上不去</td></tr>
    <tr><td><strong>连续批处理 (Continuous Batching)</strong></td><td>迭代级（Iteration-level / Token-level）</td><td>每做一步 Token 生成就重新调度一次；某个请求一生成完就移出批次，新到的请求可以在<strong>同一微秒插进当前批次</strong></td><td>计算核心基本保持 100% 满负荷，气泡等待被消掉</td></tr>
  </tbody>
</table>

<p>
  连续批处理下，Prefill 阶段（处理长输入 Prompt）与 Decode 阶段（每步只生成一个 Token）在时间上开始交织在一起。
</p>

<h3>3. Chunked Prefill：长短请求解耦，消掉首字时延尖刺</h3>
<p class="bridge">
  <strong>接上一节</strong>：第 2 节把吞吐提上去了，但那是在"各请求长度差不多"的前提下。
  <strong>本节只加一件事</strong>：长度悬殊时的公平调度——每轮只放一小块 prefill 进来。
  <strong>怎么读</strong>：抓住 \(T_{\text{budget}} = 512\) 这个预算，看它怎么把 8000 字切成 16 片；剩下的都是这套调度的收益清单。
</p>
<p>
  连续批处理把吞吐提上去了，但带出一个新问题：<strong>Prefill 霸占显卡，Decode 就卡</strong>。
</p>
<p>
  一个 8,000 字的 Prompt 进来时，Prefill 是 Compute-bound（算力密集型），
  它会把 GPU 计算核心占住好几秒。这几秒里，正在流式打字的 50 个普通用户的 Decode 步骤被挂起，
  用户看到的就是字突然不往外蹦。
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Chunked Prefill（分块预填充）数学调度机制</h4>
  <p>
    <strong>核心思想</strong>：给单次迭代设一个计算预算，比如一次最多只处理 \(T_{\text{budget}} = 512\) 个 Prefill Token。
  </p>
  <p>
    一个 8,000 Token 的长 Prompt 就不再一次算完，而是切成 16 个小切片（Chunk，每个 512 Token）。
    每一次执行循环里，系统调度的是：
  </p>
  \[ B_{\text{iter}} = N_{\text{decode}} + \text{Chunk}_{\text{prefill}} \]
  <p>
    <strong>换来的收益有两块</strong>：
    1. 已经在输出的用户不会卡顿，首字延迟（TTFT）与字间延迟（TPOT）都平稳；
    2. 计算密集的 Prefill 切片和访存密集的 Decode 向量乘法在同一个 CUDA 核心上互补，硬件 MFU 更高。
  </p>
</section>

<h3>4. 工业级服务指标评估模型 (SLA 权衡三角形)</h3>
<p>
  企业级大模型服务监控里，有三个互相牵制的指标要一起看：
</p>

<table class="tbl small">
  <thead><tr><th>指标名称</th><th>英文缩写</th><th>衡量对象</th><th>主要瓶颈</th><th>用户感知</th></tr></thead>
  <tbody>
    <tr><td><strong>首字输出延迟</strong></td><td>TTFT (Time To First Token)</td><td>从用户点击发送到屏幕显示第一个字的时间</td><td>Prefill 吞吐、网络握手</td><td>「反应快不快」</td></tr>
    <tr><td><strong>字间生成时延</strong></td><td>TPOT (Time Per Output Token)</td><td>流式输出里相邻两个字之间的平均耗时</td><td>Decode 阶段的显存带宽 (Memory Bound)</td><td>「吐字卡不卡」</td></tr>
    <tr><td><strong>总系统吞吐量</strong></td><td>Throughput (Tokens / s)</td><td>集群每秒能为所有并发用户生成的总 Token 数量</td><td>批处理并发度、显存利用率</td><td>「每百万 Token 运营成本」</td></tr>
  </tbody>
</table>

<p>
  <strong>取舍是硬的</strong>：想要高吞吐（大 Batch），TPOT 和 TTFT 就得让步；想要低延迟，Batch 就大不了，GPU 算力跟着闲下来。
  <strong>现实手感</strong>：人眼正常阅读速度约每秒 5–8 个 Token（对应 TPOT \(\approx 125\text{–}200\text{ ms}\)），聊天场景只要稳在 \(50\text{ ms}\) 以内（20 tok/s）就显得丝滑；而 IDE 代码补全（如 Cursor Tab）往往要求 TTFT \(< 200\text{ ms}\)，否则打字节奏立刻被打断。
  现代 Serving 架构做的事，就是在这些硬 SLA 边界下，靠 PagedAttention 和 Chunked Prefill 把总吞吐顶到接近硬件上限。
</p>

<h3>5. 前沿 Serving 架构：Prefill–Decode 分离式推理（PD Disaggregation）</h3>
<p class="bridge">
  <strong>接上一节</strong>：第 3 节的 Chunked Prefill 缓解了长短请求抢卡问题，但它依然把 Prefill 和 Decode 塞在<strong>同一组 GPU</strong> 上跑。
  <strong>本节只加一件事</strong>：从硬件 Roofline 的物理本质出发，看为什么前沿推理集群（DistServe、Kimi Mooncake、DeepSeek-V3 线上集群）要把 Prefill 和 Decode 彻底拆到两群独立的机器上。
  <strong>怎么读</strong>：先算清楚 Prefill 和 Decode 的算术强度差了两个数量级，再算一遍跨机传 KV 只要几十毫秒——那个「原来如此」的瞬间就会出来。
</p>
<p>
  <strong>真实世界锚点</strong>：<strong>DistServe（OSDI 2024）</strong>首次系统提出 Prefill–Decode 分离调度；月之暗面 <strong>Mooncake（FAST 2025 最佳论文）</strong>将其升级为以分布式 KV Cache 池为中心的 Kimi 生产架构；<strong>DeepSeek-V3 线上推理系统</strong>更直接把 Prefill 节点（EP32，追求极速首字延迟）与 Decode 节点（EP320 超大专家并行，追求极致吞吐与 HBM 带宽）物理分离。
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Aha 时刻：为什么 Prefill 和 Decode 天生是「物种不同」的两种计算？</h4>
  <p>
    想象同一条单轨铁路上同时跑两种车：<strong>Prefill 是一列满载货物的重载货运列车</strong>（吃满所有算力，算一次把 4,000 个 Prompt Token 全乘完），而 <strong>Decode 是一班每 20 毫秒发一次的通勤快车</strong>（每步只吐 1 个 Token，核心计算几乎闲着，全卡在从 HBM 显存把几百 GB 权重搬进计算单元的带宽上）。
  </p>
  <ul>
    <li><strong>算术强度（Arithmetic Intensity = FLOPs / 搬运字节数）天壤之别</strong>：对同一套 bf16 权重矩阵 \(W\)（每参数 2 字节），前向一次乘法做 \(2\) FLOPs/参数/Token。
      <ul>
        <li><strong>Prefill（处理 \(L=4096\) 个 Token）</strong>：权重只从 HBM 读 1 次，却服务 4,096 个 Token → 算术强度 \(\approx \frac{2 \times 4096}{2} = \mathbf{4096\text{ FLOPs/byte}}\)（远高于 H100 的脊点 ~295 FLOPs/byte，<strong>极度算力受限 Compute-Bound</strong>）。</li>
        <li><strong>Decode（并发 \(B=16\) 个用户，每步每人 1 Token）</strong>：权重照样全读 1 次，只服务 16 个 Token → 算术强度 \(\approx \frac{2 \times 16}{2} = \mathbf{16\text{ FLOPs/byte}}\)（远低于 295，<strong>极度显存带宽受限 Memory-Bound</strong>）。</li>
      </ul>
    </li>
    <li><strong>混跑的硬伤</strong>：不仅互相拖累延迟（TTFT 与 TPOT 打架），连<strong>最优并行切分策略都互相冲突</strong>——Prefill 想要小 TP 减少通信、专攻算力；Decode 想要大 Batch / 大 EP 凑足显存带宽与 KV 容量！</li>
  </ul>
</section>

<div class="flow">
  <div class="nd hi">用户长 Prompt 到达</div>
  <div class="ar">→</div>
  <div class="nd"><strong>Prefill 集群</strong>（算力型）<br/>低 TP · 满算力算完 KV</div>
  <div class="ar">RDMA 传 KV →</div>
  <div class="nd"><strong>Decode 集群</strong>（带宽型）<br/>大 Batch / 大 EP · 稳速吐字</div>
  <div class="ar">→</div>
  <div class="nd hi">TTFT 与 TPOT 独立达标</div>
</div>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>手算跨机传 KV 的真实耗时：为什么网络不会成为瓶颈？</h4>
  <p>
    你肯定会问：把 Prefill 算好的 KV Cache 跨机器发给 Decode 节点，网络不会堵死吗？拿一个 <strong>Llama-3-70B（GQA）</strong> 真实参数算一遍（\(n_{\text{layers}} = 80,\; n_{kv\_heads} = 8,\; d_{\text{head}} = 128,\; b = 2\text{ B}\)，输入长度 \(L = 4096\)）：
  </p>
  <ol>
    <li><strong>单条 4K Prompt 的 KV Cache 总字节数</strong>：
      \[ M_{\text{KV}} = 2 \times 2 \times 80 \times 8 \times 128 \times 4096 \approx 1.34 \times 10^9\text{ B} \approx \mathbf{1.25\text{ GiB}} \]
    </li>
    <li><strong>走机间 400 Gbps InfiniBand RDMA 传输（有效带宽约 45 GB/s）</strong>：
      \[ t_{\text{transfer}} = \frac{1.34\text{ GB}}{45\text{ GB/s}} \approx \mathbf{30\text{ ms}} \]
    </li>
    <li><strong>如果模型用 DeepSeek-V3 的 MLA 压缩 KV</strong>（每 Token KV 只有传统 GQA 的约 1/5–1/10），同一段 4K Prompt 的跨机传输时间更是掉到 <strong>3–6 ms</strong>——还不到人眼眨一次眼（300 ms）的五十分之一，却换来了 Prefill 与 Decode 互不干扰、各自独立扩缩容的巨大自由！</li>
  </ol>
</section>

<table class="tbl small">
  <thead><tr><th>Serving 架构</th><th>Prefill 与 Decode 关系</th><th>并行策略自由度</th><th>适用规模与代表系统</th></tr></thead>
  <tbody>
    <tr><td><strong>Colocated + Chunked Prefill</strong></td><td>同卡交织运行</td><td>被迫共用同一套 TP/PP 配置</td><td>中小集群（1–8 卡），vLLM / SGLang 单机默认</td></tr>
    <tr><td><strong>PD 分离式（Disaggregated）</strong></td><td>独立 Prefill 池 + 独立 Decode 池，RDMA 异步迁移 KV</td><td>各自按算力/带宽瓶颈独立配比与扩缩容</td><td>大规模生产集群：DistServe、Kimi Mooncake、DeepSeek-V3 线上服务</td></tr>
  </tbody>
</table>

<div class="quiz">
  <div class="qlabel">自测 · 1</div>
  <p class="q">为什么 PagedAttention 能够让并发请求时的多候选项采样（如同一提示词并发生成 4 种不同回答）几乎不增加 Prompt 阶段的显存占用？</p>
  <ul class="opts">
    <li>因为模型把 Prompt 删除了</li>
    <li>因为 4 个分支共用同一个输出线性层</li>
    <li data-ok>因为所有分支的逻辑块表都指向完全相同的只读物理块（引用计数加 4），直到某个分支在生成时产生不同 Token 时才触发写时复制（Copy-on-Write）</li>
    <li>因为使用了 INT4 量化</li>
  </ul>
  <p class="why">
    PagedAttention 借鉴了操作系统的虚拟内存管理：Prompt 计算出的 KV Cache 在物理显存中只保留一份，所有子分支通过各自的页表共享这一份物理内存，直到需要写入新 Token 时才分配新的物理页块。
  </p>
</div><div class="quiz">
  <div class="qlabel">自测 · 2</div>
  <p class="q">从 Roofline 模型看，为什么前沿大模型推理集群要把 Prefill 节点和 Decode 节点物理拆开（PD Disaggregation）？</p>
  <ul class="opts">
    <li>因为 Prefill 只能跑在 CPU 上，Decode 只能跑在 GPU 上</li>
    <li data-ok>因为 Prefill 算术强度极高（算力受限），而 Decode 算术强度极低（显存带宽受限）；混在同一张卡上不仅互相拖慢 TTFT/TPOT，还导致最优并行策略冲突</li>
    <li>因为分离部署可以把模型权重总量减少一半</li>
    <li>因为 Decode 阶段不需要读取 KV Cache</li>
  </ul>
  <p class="why">
    Prefill 一次读取权重服务数千 Prompt Token（Compute-bound），Decode 每次读取全部权重只吐少量 Token（Memory-bandwidth-bound）。拆成独立节点池并用高速 RDMA 迁移 KV Cache（配合 GQA/MLA 压缩后仅需几到几十毫秒），能让两类节点各自按最优并行度独立扩缩容。
  </p>
</div>

<div class="quiz">
  <div class="qlabel">自测 · 3</div>
  <p class="q">在 PD 分离式推理中，下面哪项架构创新对降低 Prefill 到 Decode 的跨机 KV 传输开销帮助最大？</p>
  <ul class="opts">
    <li>增大词表大小 \(V\)</li>
    <li>把激活函数从 SwiGLU 换成 ReLU</li>
    <li data-ok>用 GQA 或 MLA（多头潜在注意力）把每个 Token 的 KV Cache 体积压缩一个数量级，配合逐层异步 RDMA 流水传输</li>
    <li>关闭所有并发批处理</li>
  </ul>
  <p class="why">
    跨机迁移的瓶颈是 KV Cache 字节数除以网络带宽。GQA 减少了 \(n_{kv\_heads}\)，DeepSeek-V2/V3 的 MLA 更是把 KV 压成极低维潜向量 \(c_t^{KV}\)，使 4K 上下文的跨机传输降到毫秒级，让 PD 分离在工程上极其划算。
  </p>
</div>


<h3>6. 批处理的三条硬约束</h3>

<p>推理服务的吞吐不是「GPU 快不快」决定的，而是显存、算力、调度三者里最短的那块板决定的。把这三条写在纸上，任何一次容量规划都能先算出上界。</p>

<table class="tbl">
  <thead><tr><th>约束</th><th>受什么限制</th><th>先撞墙的表现</th></tr></thead>
  <tbody>
    <tr><td>显存</td><td>权重 + KV 缓存 × 并发数</td><td>并发上不去，只能排队</td></tr>
    <tr><td>算力</td><td>每 token 的矩阵乘累加次数</td><td>GPU 利用率高但延迟不降</td></tr>
    <tr><td>调度</td><td>长短请求混排时的空泡</td><td>平均延迟被少数长请求拖垮</td></tr>
  </tbody>
</table>

<p>用一条数感受显存这一条：7B 模型 bf16 权重约 14 GB；若每 token 的 KV 缓存是 0.5 MB，32 条并发、每条 4k 上下文，就是 \(32 \times 4000 \times 0.5\,\mathrm{MB} \approx 64\,\mathrm{GB}\)。一张 80 GB 的卡，权重加缓存已经占满，还没算工作区。这就是 PagedAttention 要解决的问题：把 KV 缓存分成固定大小的页，按需分配，浪费从「按最大长度预留」降到「按实际长度分配」。</p>

<h3>7. 前缀缓存：命中率就是毛利</h3>

<p>同一套系统提示词被反复使用时，前缀的 KV 是一致的，完全没必要重算。命中前缀缓存后，首 token 延迟主要由「剩余未命中部分的预填充」决定。设系统前缀长度 \(P\)、用户输入长度 \(U\)，命中时预填充量从 \(P+U\) 降到 \(U\)，首 token 延迟随预填充 token 数近似线性下降。</p>

<p>判断值不值得做的算式很直接：若命中率 \(r\)，每次请求省下的预填充比例是 \(rP/(P+U)\)。在 \(P\) 远大于 \(U\) 的场景（例如固定的长系统提示 + 短问题），这个比例可以超过 90%，等价于把 GPU 的预填充开销砍掉一个数量级。<strong>现实案例</strong>：编程智能体（如 <strong>Claude Code / Cursor</strong>）每一轮都会带上 15K+ Token 的系统指令、工具定义与仓库摘要，新发出去的往往只是几十个字——开启前缀缓存后命中率常在 80%–95%，API 成本与首字延迟同时掉了一个数量级。</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>时代坐标 · 2023</h4>
  <p>PagedAttention 与连续批处理在 2023 年成为开源推理栈的标配。原论文（Kwon 等，SOSP 2023）报告的吞吐提升是 2–4 倍（相同延迟下，对比 FasterTransformer 与 Orca），序列越长、模型越大，收益越明显。它说明了一个通用规律：推理阶段的优化，往往来自「内存管理」而不是「更快的矩阵乘」。</p>
</section>

`
});
