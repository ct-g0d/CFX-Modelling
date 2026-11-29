/* content/11-data-engineering.js · 模块 11：工业级数据工程与规模化训练体系 */
COURSE.register({
  id: "m11",
  part: 3,
  num: "11",
  title: "数据工程",
  en: "Data Engineering",
  minutes: 45,
  tags: ["核心", "系统", "数据工程", "集群容灾"],
  body: String.raw`
<p class="lead">
  模型的上限由数据质量决定，下限由集群稳定性托底，这句话在万卡规模的训练里基本是共识。
  这一讲顺着数据走一遍：从原始爬虫语料一路清洗成高纯度 Token 语料，
  讲清 MinHash 与 LSH 局部敏感哈希背后的概率，
  再看万卡训练里计算与通信怎么重叠、异步快照怎么做到无损容灾。
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>知识地图与心智模型</h4>
  <p>
    <strong>为什么值得单独讲一讲？</strong>第 02 讲把文本切成 Token，第 05 讲给出预训练的目标函数与防炸技巧，第 06 讲推导了单卡到多卡的并行切分。<br />
    但工业现场是这样的：<strong>百 T 级原始爬虫语料里 60% 以上是垃圾和重复噪声；上千台服务器连跑几个月，平均每几十小时就有一张 GPU 出静默计算错误或者掉线。</strong><br />
    这一讲把数据生命周期和集群的物理现实串起来：<strong>海量去重的数学原理 → 启发式过滤 → 合成数据退火策略 → 集群通信重叠与异步快照容灾</strong>。
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>工程核心问题</h4>
  <p>
    Common Crawl 爬下来 100 亿个网页文档（数十 TB），要是暴力两两比对相似度，
    计算次数高达 \(\binom{10^{10}}{2} \approx 5 \times 10^{19}\) 次，超算集群也得算好几年。
    <strong>怎么用随机哈希把比对复杂度压到接近线性？
    万卡集群凌晨 3 点某张卡显存 ECC 报错死锁时，怎么保证几千万元的算力不白扔？</strong>
  </p>
</section>

<h3>1. 海量语料去重数学原理：MinHash 与局部敏感哈希 (LSH)</h3>
<p class="bridge">
  <strong>接上一节</strong>：前面讲的是单卡、单模型怎么训；从这一节开始换到工业视角，先看数据本身。
  <strong>本节只加一件事</strong>：万亿级语料怎么去重——用概率方法替代两两比对。
  <strong>怎么读</strong>：只要跟住"相似度高的文档会自动落进同一个桶"这个效果；MinHash 的证明可以跳过。
</p>
<p>
  文本去重先要能衡量两个文档集合 \(A\) 与 \(B\) 的相似程度，用的就是 <strong>Jaccard 相似度系数</strong>：
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>记号铺垫（Notation Bridge：Jaccard 相似度）</h4>
  <ul>
    <li><strong>\(A\) 与 \(B\)</strong>：将两篇文档切分成 \(k\)-shingle（即连续 \(k\) 个词构成的短语集合，通常取 \(k=5\) 或 \(k=13\)）；</li>
    <li><strong>交集与并集之比</strong>：\(J(A, B) = \frac{|A \cap B|}{|A \cup B|}\)。若两篇文章完全相同，\(J=1\)；若毫无交集，\(J=0\)。</li>
  </ul>
</section>

\[ J(A, B) = \frac{|A \cap B|}{|A \cup B|} \]

<p>
  为了不去直接比对超大集合，<strong>MinHash（最小哈希定理）</strong>给出了一个漂亮的结果：
  对全量词汇集合用一个随机置换哈希函数 \(h\)，两个集合的最小哈希值相等的概率，严格等于它们的 Jaccard 相似度。
</p>

\[ P\big(h_{\min}(A) = h_{\min}(B)\big) = J(A, B) \]

<p>
  <strong>代数直觉推导</strong>：在集合并集 \(A \cup B\) 的所有元素里，随机哈希后最小的那个元素落在交集 \(A \cap B\) 中的概率，恰好是交集大小占并集大小的比例，即 \(|A \cap B| / |A \cup B|\)。
  所以只要独立取 \(m\) 个随机哈希函数（例如 \(m = 128\)），算出两篇文档的 MinHash 签名向量，再比这 128 个整数里相等的比例，就能无偏地估出真实文本相似度。
</p>

<h4>LSH 局部敏感哈希的「S 曲线」过滤</h4>
<p>
  拿到 128 维签名后，两两比对还是免不了。LSH 的做法是<strong>分桶波段法（Banding Technique）</strong>：
  将长度为 \(m\) 的签名向量切分成 \(b\) 个波段（Bands），每个波段包含 \(r\) 个哈希值（满足 \(m = b \times r\)，如 \(128 = 16 \text{ bands} \times 8 \text{ rows}\)）。
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>LSH 候选命中概率公式铺垫</h4>
  <p>两个文档在至少一个波段中完全撞桶（被判定为疑似重复候选对）的概率为：</p>
</section>

\[ P_{\text{candidate}}(s) = 1 - \big(1 - s^r\big)^b \]

<table class="tbl small">
  <thead><tr><th>相似度 \(s = J(A,B)\)</th><th>单波段全等概率 \(s^r \; (r=8)\)</th><th>全不匹配概率 \((1-s^r)^b \; (b=16)\)</th><th>最终候选命中率 \(P_{\text{candidate}}\)</th><th>系统动作</th></tr></thead>
  <tbody>
    <tr><td><strong>0.90（高度抄袭）</strong></td><td>\(0.90^8 \approx 0.430\)</td><td>\((1-0.430)^{16} \approx 0.00012\)</td><td><strong>99.99%</strong></td><td>极大概率抓获，剔除冗余</td></tr>
    <tr><td><strong>0.80（显著重合）</strong></td><td>\(0.80^8 \approx 0.168\)</td><td>\((1-0.168)^{16} \approx 0.050\)</td><td><strong>95.00%</strong></td><td>高效捕获</td></tr>
    <tr><td><strong>0.50（轻微交集）</strong></td><td>\(0.50^8 \approx 0.0039\)</td><td>\((1-0.0039)^{16} \approx 0.939\)</td><td><strong>6.10%</strong></td><td>极低误报，绝大多数被排除</td></tr>
    <tr><td><strong>0.20（正常引用）</strong></td><td>\(0.20^8 \approx 0.0000025\)</td><td>\(\approx 1.0\)</td><td><strong>< 0.004%</strong></td><td>零开销直通通过</td></tr>
  </tbody>
</table>

<p>
  调节波段数 \(b\) 和行数 \(r\)，这条概率曲线就成了一条陡峭的<strong>「S 型跃迁曲线」</strong>。阈值（拐点）约为 \(t \approx (1/b)^{1/r}\)。在本例中 \(t \approx (1/16)^{1/8} \approx 0.707\)。相似度高于 70% 的文档几乎必被分进同一个哈希桶，低于 70% 的几乎绝不碰撞，全库搜索复杂度从 \(O(N^2)\) 直接降到 \(O(N)\)。
</p>

<h3>2. 启发式流水线与合成数据退火配比 (Data Annealing)</h3>
<p class="bridge">
  <strong>接上一节</strong>：去重解决了"重复"，但没解决"低质"。
  <strong>本节只加一件事</strong>：两道并行的数据工序——规则过滤，和训练末期的配比调整。
  <strong>怎么读</strong>：过滤阈值那张表可以直接拿去用；退火配比记住一句：最后 10%–20% 要高比例灌代码与推理数据。
</p>
<p>
  去重之后，工业界还会再过一遍<strong>多层流水线过滤（Filter Cascade）</strong>：
</p>

<ol>
  <li><strong>规则过滤（Rule-based Filter）</strong>：
    剔除标点符号占比 \(> 30\%\)、大写锁定占比 \(> 40\%\)、平均词长 \(< 3\) 或 \(> 15\) 的低质文本，过滤乱码与机器抓取的空壳模板。
  </li>
  <li><strong>毒性与隐私脱敏（Safety & PII Redaction）</strong>：
    正则加快速分类器一起扫身份证号、手机号、信用卡号，同时过滤有害与毒性语料。
  </li>
  <li><strong>高质量打分器（Quality Classifier / Perplexity Filter）</strong>：
    拿维基百科和高质量教材训一个小语言模型，用它的困惑度 \(\text{PPL}\) 给待清洗文档打分。PPL 高得离谱（语无伦次）或者低得出奇（机械重复同一句话）的文档，整篇剔除。
  </li>
</ol>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>训练退火阶段的合成数据混合法则 (Data Mixture & Annealing)</h4>
  <p>
    在 Llama-3 与 Qwen-2.5 的技术报告中，最关键的招数之一是<strong>阶段式语料配比与退火（Cool-down Annealing）</strong>：
  </p>
  <ul>
    <li><strong>基座阶段（前 80%~90% Tokens）</strong>：
      以清洗后的全网通识语料为主（网页 70%、代码 15%、学术百科 15%），先把世界知识和多语言理解的底座打牢；
    </li>
    <li><strong>退火阶段（最后 10%~20% Tokens）</strong>：
      学习率线性衰减到零的同时，把<strong>高质量合成数据（Synthetic Data）与高密度推理语料</strong>的配比拉上去：
      代码与算法题提升至 35%、高质量数学证明题提升至 30%、合成反思思维链提升至 20%，通识网页降至 15%。
    </li>
  </ul>
  <p>
    <strong>工业经验结论</strong>：在学习率快归零的那段窗口里灌进高密度的理科与逻辑合成数据，模型的 GSM8k、HumanEval 推理评测指标会出现明显的「翘尾效应」，涨幅常常超过前面几个月的通识泛读。
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>合成数据的反面：模型坍缩（Model Collapse）</h4>
  <p>
    合成数据不是免费永动机。Shumailov 等（<em>Nature</em> 2024）证明：如果第 \(k+1\) 代模型盲目用第 \(k\) 代模型生成的文本从头训练，而且不断递归替代真实数据，分布的<strong>长尾事件每一代都会被抽样误差削掉</strong>，方差不断坍缩，最终模型退化成反复输出平庸套话的复读机。
  </p>
  <p>
    <strong>现实做法怎么避坑</strong>：<strong>Llama 3</strong> 与 <strong>DeepSeek-R1</strong> 用合成数据时，绝不是「盲目自产自销」，而是靠两条硬纪律：(1) <strong>外部验证器筛查</strong>（代码必须跑过单元测试、数学必须验算答案正确，只留通过检验的样本）；(2) <strong>保留真实人类语料</strong>做底盘，用合成数据做增补而非完全替换。
  </p>
</section>

<h3>3. 集群物理通信拓扑与计算通信重叠</h3>
<p>
  到了万卡规模，光算理论 FLOPs 保证不了训练速度，<strong>网络拓扑与通信调度</strong>才是决定 MFU 的关键。
</p>

<table class="tbl small">
  <thead><tr><th>层级</th><th>互联技术</th><th>双向理论聚合带宽</th><th>通信延迟</th><th>承载的并行切分维度</th></tr></thead>
  <tbody>
    <tr><td><strong>节点内（Intra-Node, 单机 8 卡）</strong></td><td>NVLink / NVSwitch</td><td>900 GB/s ~ 1.8 TB/s</td><td>< 1 µs</td><td><strong>张量并行 (TP)</strong>、前向注意力</td></tr>
    <tr><td><strong>跨节点（Inter-Node, 机柜内 / 跨机柜）</strong></td><td>InfiniBand NDR / RoCE v2</td><td>400 Gbps ~ 800 Gbps (50~100 GB/s)</td><td>2~5 µs</td><td><strong>流水线并行 (PP)</strong>、<strong>数据并行 (DP / ZeRO)</strong></td></tr>
  </tbody>
</table>

<p>
  跨节点带宽比机内 NVLink 慢了整整一个数量级，所以工业级训练框架必须做<strong>计算通信重叠（Compute-Communication Overlap）</strong>：
</p>
<p>
  反向算第 \(l\) 层权重梯度的同时，后台异步通信流（CUDA Stream）在物理网络上做第 \(l+1\) 层的跨节点 All-Reduce 聚合梯度。
  只要通信时间 \(T_{\text{comm}} \le T_{\text{comp}}\)，通信开销就被计算完全盖住（Zero Overhead）；
  一旦网络丢包或拥塞导致 \(T_{\text{comm}} > T_{\text{comp}}\)，GPU 才会空转等待（Bubble）。
</p>

<h3>4. 数值稳定与无损异步容灾 (Resilient Checkpointing)</h3>
<p class="bridge">
  <strong>接上一节</strong>：你已经知道数据该怎么洗、怎么配。
  <strong>本节只加一件事</strong>：万卡跑几个月的现实问题——随时会坏，怎么不从头再来。
  <strong>怎么读</strong>：理解"为什么不能每次都停机写盘"这一个矛盾就够了；异步双缓冲的实现可以第二遍再看。
</p>

<p><strong>1. FP8 缩放因子防下溢算子演示：</strong></p>
<p>\[ X_{\text{fp8}} = \text{clip}\left( \left\lfloor X \cdot \frac{S}{\text{amax}(|X|)} \right\rceil, -448, 448 \right) \]</p>
<p>
  <strong>逐行代数解析</strong>：在 FP8 混合精度训练里先统计张量绝对值的最大值 \(\text{amax}\)，再乘上自适应缩放因子 \(S\)，把数值对齐到 FP8 的动态范围（E4M3 格式最大值为 448），这样指数位只有 4 位的低精度浮点就不会下溢截断归零。
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>容灾的瓶颈：Checkpointed I/O</h4>
  <p>
    70B 模型的完整权重加上 AdamW 优化器状态，存一份大约要 <strong>1.1 TB</strong>。
    要是让全集群万卡一起停下来等写盘，每次落盘可能耗时 15~30 分钟，MFU 直接掉 15%。
  </p>
  <p>
    <strong>现在的做法：异步非阻塞双缓冲（Asynchronous Double-Buffered Checkpointing）</strong>：<br />
    1. 在显存里留一份小镜像，或者通过高速 PCIe 异步把权重拷到 Host 内存（只要 2~3 秒）；<br />
    2. 主训练流马上恢复前向反向计算；<br />
    3. CPU 后台线程池用空闲网络带宽，慢慢把内存里的数据刷进分布式文件系统（Ceph / Lustre / S3 这类）；<br />
    4. 某个节点掉线后，调度系统（Slurm / Kubernetes）在 3 分钟内踢掉坏卡、拉起热备节点，从最近一次快照接着训。
  </p>
</section>

<div class="quiz">
  <div class="qlabel">自测 · 1</div>
  <p class="q">在 LSH（局部敏感哈希）中，签名总长度固定为 \(m=128\)，把波段数 \(b\) 从 16 调到 32（行数 \(r\) 相应从 8 降到 4），会有什么后果？</p>
  <ul class="opts">
    <li>相似度捕获能力下降，漏掉大量相似文章</li>
    <li data-ok>判定拐点阈值 \(t \approx (1/b)^{1/r}\) 明显降低，系统更敏感，能捞回更多中低相似度文章，但撞桶的候选对变多，后续比对开销增加</li>
    <li>哈希桶总数变少，导致内存溢出</li>
    <li>Jaccard 相似度计算完全失效</li>
  </ul>
  <p class="why">
    当 \(b\) 增大、\(r\) 减小时，单波段发生全等碰撞的条件（只要 4 个哈希值相等）更容易满足，阈值 \(t \approx (1/32)^{1/4} \approx 0.42\)（原为 \(0.71\)），召回率更高，但误报和后续比对开销也跟着涨。
  </p>
</div>
<h3>5. 读完这一讲，你应该能回答的数据问题</h3>

<p>数据工程听起来像流水线，实际是一串判断：这份语料能不能用、留多少、怎么配、污染了怎么办。下面四条是可以直接拿去问任何训练数据集的检查项。</p>

<table class="tbl">
  <thead><tr><th>检查项</th><th>看什么</th><th>失败的样子</th></tr></thead>
  <tbody>
    <tr><td>许可</td><td>来源、抓取方式、是否允许模型训练与再分发</td><td>模型上线后被要求下架</td></tr>
    <tr><td>去重</td><td>精确重复与近重复的比例</td><td>记忆化，验证集分数虚高</td></tr>
    <tr><td>质量</td><td>语言识别、长度分布、困惑度或分类器打分</td><td>模型学会复读、语法漂移</td></tr>
    <tr><td>污染</td><td>与评测集的 n-gram 重合</td><td>基准很高，实际能力不涨</td></tr>
  </tbody>
</table>

<p>近重复去重最常用的手段是 MinHash：把文档切成 k 个 shingle，对每个 shingle 求哈希，保留最小的若干位。两篇文档共享的最小哈希值比例，就是 Jaccard 相似度的无偏估计。取 128 个哈希函数时，估计的方差约为 \(p(1-p)/128\)，在 \(p=0.5\) 处约 0.044——足以把「重复」和「同主题」分开。</p>

<h3>6. 配比与退火：数据不是越多越好</h3>

<p>同一批 token 预算下，混哪些数据决定了模型把容量花在哪里。经验做法是「主料 + 少量多轮的高质量辅料」：先按大比例训练广谱语料，最后阶段降低学习率并提高高质量数据比例（退火），这一步通常只占总步数的 10% 左右，却明显改善下游表现。</p>

<p>这一步的代价容易算清：若总训练预算是 \(D\) 个 token，在最后 10% 的 \(0.1D\) 里替换成 3 倍学习效率的数据，等效于白拿了 \(0.2D\) 的收益。反过来，如果退火数据本身有污染，代价会成倍放大——它会直接进到最后那个「最敏感」的参数位置。<strong>现实案例</strong>：HuggingFace 的 <strong>FineWeb-Edu</strong> 只靠教育质量分类器筛掉低质网页，就让同等算力下的 MMLU 分数跃升数个点；<strong>Llama 3.1</strong> 在 15T token 预训练的最后几百亿 token 退火窗口里集中注入高质量数学与代码，直接拉高了整套推理基准。</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>时代坐标 · 2022</h4>
  <p>Chinchilla 论文把「参数量公平」变成「token 数也要公平」：在给定算力下，模型参数与训练 token 数应当接近同比例扩张。这条结论直接把数据工程从副业变成主业——算力翻倍时，需要的不只是更大的模型，还要更多、更干净的数据。</p>
</section>

<h3>7. 数据量与缩放律：该准备多少 token</h3>

<p>Chinchilla（Hoffmann 等，2022）的结论是：在固定算力下，模型规模与训练 token 数应当同比例扩张——参数翻倍，token 数也翻倍。它训练的那一版模型是 70B 参数、1.4T token，比值正好是 20，所以「每参数约 20 token」是这条结论在实践中的常用换算，而不是论文里写死的定律。实际项目里更常见的情形是「数据不够」或「数据够但质量不齐」，两种情况的处理完全不同。</p>

<p>先把数算出来：若模型参数量 \(N\)，按 \(D=20N\) 估算所需 token 数。7B 模型的起点是约 1.4 万亿 token。这个数字的意义不是「必须凑够」，而是「凑不够时，扩容参数就是在浪费算力」。</p>

<p>如果数据只有一半，有两个选择：缩小模型，或者重复使用同一批数据多个 epoch。后者在少量重复（2–4 遍）时代价可控，再多就会出现明显的记忆化与泛化下降。判断重复是否过头，看训练损失与留出损失的分叉——分叉出现，就是模型开始背了。</p>

<h3>8. 多语言与领域配比</h3>

<p>配比决定模型把容量花在哪。三条经验可以少走弯路：</p>

<ul>
  <li><strong>主语言占多数，但不独占</strong>：目标语言给到 50–70%，其余留给高资源语言以维持通用能力。</li>
  <li><strong>按「有效 token」而不是「原始 token」配比</strong>：重复率高、质量低的语料，实际贡献远小于名义数量。</li>
  <li><strong>领域数据放在退火阶段</strong>：代码、数学这类结构化数据在最后 10% 加入，效果通常好于全程混入。</li>
</ul>

<p>这三条都不是定理，但它们的共同点是可检验：每换一次配比，都在同一套留出集上比较一次，记录「改了哪个比例、涨了多少」。没有这一步，配比调整就会变成玄学。</p>

<h3>9. 污染检测：基准分数为什么不可信</h3>

<p>训练数据里混进评测集，是所有基准分数虚高的头号原因。检测方法不复杂：把评测集的每个样本切成 n-gram（通常 n=13），在训练语料里查是否出现。命中率超过千分之一，就值得逐条检查。</p>

<p>更隐蔽的是「同源改写」：数据不是原文，而是同一篇论文的另一种表述。n-gram 查不到，但模型仍然见过答案。这类污染只能靠人工抽检与训练数据的时间切分（只用评测集发布日期之前的数据）来防。<strong>现实案例</strong>：小学数学基准 <strong>GSM8K</strong> 长期暴露在公开网页与 GitHub 里；2024 年 Apple 的 <strong>GSM-Symbolic</strong> 实验只把原题里的人名和数字换了一下，许多原本在原版 GSM8K 上拿到高分的模型成绩立刻明显下滑——这就是「背过原题」而不是「真会推理」的铁证。</p>

<section class="blk blk-warn">
  <h4><span class="ic">!</span>结论</h4>
  <p>看到「某模型在基准 X 上大幅领先」时，先问三件事：训练数据截止时间、去重方法、污染检测报告。三样都没有，这个领先就不能当成能力证据。</p>
</section>

`
});
