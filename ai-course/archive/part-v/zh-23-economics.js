/* content/23-economics.js — 模块 23：算力法则与训练规模演算 */

COURSE.register({

  id: "m23",

  part: 5,

  num: "23",

  title: "算力法则与训练规模：从 6ND FLOPs、Chinchilla 到单卡 T4 耗时物理演算",

  en: "Scaling Laws & Training Compute: From 6ND FLOPs to Single-T4 Physical Runtime",

  minutes: 35,

  tags: ["算力法则", "Chinchilla", "T4演练", "FLOPs"],

  body: String.raw`

<p class="lead">

  判断一次预训练的开销，不看商业账单，也不看付费订阅，

  而是严格以<strong>浮点计算量（FLOPs）、有效利用率（MFU）与计算规模法则（Scaling Laws）</strong>作为第一性原理。

  这一节先手算 \(6ND\) 这条预训练计算量公式，再看 Chinchilla 的最优数据-参数配比，

  再在草稿纸上推一遍：<strong>单张免费云端 T4 训一个 miniGPT 处理千万级 Token，只要几十秒。</strong>

</p>



<section class="blk blk-q">

  <h4><span class="ic">◆</span>核心问题：为什么参数不是越大越好？</h4>

  <p>

    一个常见的误区是：以为自训模型必须堆到几百亿参数。算力不够，模型没跑几个 step 就被迫停机，损失还没开始下降。

    规模法则给出的结论正好相反：<strong>算力预算固定时，把参数做大只会欠拟合；参数适中、数据喂饱的小模型，效果通常好过参数很大但没训够的模型。</strong>

  </p>

</section>



<h3>1. 算力的通用物理尺度：FLOPs 与 MFU</h3>

<p>

  要在不同显卡、不同模型之间比算力开销，得先把单位统一，用的是 <strong>FLOPs（Floating Point Operations，浮点运算次数）</strong>：

</p>

<ul>

  <li><strong>1 次浮点乘加（MAC, Multiply-Accumulate）</strong>：计算机执行一次形如 \(a \times b + c\) 的运算，计为 <strong>2 个 FLOPs</strong>（一次乘法 + 一次加法）。</li>

  <li><strong>硬件标称峰值算力</strong>：显卡厂商在理想条件下测得的理论最大计算速率。Nvidia T4 单卡跑半精度（FP16）张量核心时，理论峰值约 <strong>65 TFLOPs</strong>（即 \(65 \times 10^{12}\) FLOPs/s）。</li>

  <li><strong>模型算力利用率（MFU, Model FLOPs Utilization）</strong>：

    实际训练时，GPU 不可能一直 100% 满负荷做矩阵乘法，它还要从显存搬运张量、算激活函数、做通信同步。

    实测的有效算力与硬件理论峰值的比值，就是 MFU：

    \[ \mathrm{MFU} = \frac{\text{FLOPs}_{\text{observed}}}{\text{FLOPs}_{\text{peak}}} \]

    没做过深度优化的 PyTorch 脚本里，单卡 T4 的 MFU 一般在 <strong>\(25\% \sim 35\%\)</strong>。按 \(30\%\) 折算，T4 能持续跑出来的有效吞吐约为：

    \[ R_{\text{eff}} \approx 65 \times 10^{12} \times 0.30 \approx 2.0 \times 10^{13} \text{ FLOPs/s} \quad (20\text{ TFLOPs}) \]

</li>

</ul>



<h3>2. 核心公理推导：为什么自回归预训练计算量是 6ND FLOPs？</h3>

<p>

  设模型的可学习非嵌入参数量为 \(N\)，训练语料的总 Token 数量为 \(D\)。整个预训练过程的总浮点运算量满足：

  \[ C \approx 6 N D \]

  推导只用到链式法则和矩阵乘法，拆开就是下面三步：

</p>



<section class="blk blk-m">

  <h4><span class="ic">∑</span>前向与反向传播的 2ND vs 4ND 分解</h4>

  <ol>

    <li><strong>前向传播（Forward Pass）：\(2ND\) FLOPs</strong><br/>

      考虑一个全连接线性变换 \(Y = X W\)，其中输入 \(X \in \mathbb{R}^{B \times d_{\text{in}}}\)，权重 \(W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}\)。<br/>

      权重参数量为 \(P = d_{\text{in}} \times d_{\text{out}}\)。输出矩阵每个元素需要进行 \(d_{\text{in}}\) 次乘法与加法，因此前向单步计算量为 \(2 \times B \times d_{\text{in}} \times d_{\text{out}} = 2 \times B \times P\)。<br/>

      对全网所有线性层（Attention 投影与 FFN 矩阵）累加，每处理 1 个 Token 的前向计算量严格为 <strong>\(2N\) FLOPs</strong>。处理 \(D\) 个 Token 总计：

      \[ C_{\text{forward}} = 2 N D \]

    </li>

    <li><strong>反向传播（Backward Pass）：\(4ND\) FLOPs（严格为前向的 2 倍）</strong><br/>

      根据多元微积分链式法则，反向求导必须独立完成两组互不相同的全量矩阵乘法：

      <ul>

        <li><strong>对输入求偏导（用于向上层继续回传梯度）</strong>：

          \[ \frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top \]

          这是一次形状为 \((B, d_{\text{out}}) \times (d_{\text{out}}, d_{\text{in}})\) 的矩阵乘法，耗费 \(2 \times B \times P\) FLOPs。

        </li>

        <li><strong>对权重参数求偏导（用于执行梯度下降更新）</strong>：

          \[ \frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y} \]

          这是一次形状为 \((d_{\text{in}}, B) \times (B, d_{\text{out}})\) 的矩阵乘法，耗费 \(2 \times B \times P\) FLOPs。

        </li>

      </ul>

      所以反向传播要做两次与前向同等规模的 GEMM 矩阵乘法，计算量正好是前向的 <strong>2 倍</strong>：

      \[ C_{\text{backward}} = 4 N D \]

    </li>

    <li><strong>总计算量求和</strong>：

      \[ C_{\text{total}} = C_{\text{forward}} + C_{\text{backward}} = 2 N D + 4 N D = 6 N D \]

    </li>

  </ol>

</section>



<h3>3. Chinchilla 最优计算法则（Compute-Optimal Scaling）</h3>
<p class="bridge">
  <strong>接上一节</strong>：你已经推出总算力 \(C \approx 6ND\)。
  <strong>本节只加一件事</strong>：在算力固定的前提下，参数 \(N\) 和数据 \(D\) 该怎么分。
  <strong>怎么读</strong>：记住结论 \(D \approx 20N\)，同时记住它的适用边界——只保证算力最省，不保证效果最好。
</p>

<p>

  在总算力预算 \(C \approx 6ND\) 给定的约束下，我们应该怎么在参数量 \(N\) 与数据量 \(D\) 之间分配？

</p>

<table class="tbl">

  <thead><tr><th>理论流派</th><th>核心假设</th><th>分配比例结论</th><th>现实检验与影响</th></tr></thead>

  <tbody>

    <tr>

      <td><strong>Kaplan 法则（OpenAI 2020）</strong></td>

      <td>认为参数量 \(N\) 带来的收益远大于数据量 \(D\)</td>

      <td>\(N \propto C^{0.73}, \quad D \propto C^{0.27}\)</td>

      <td>催生了 GPT-3 等一批模型；后来发现这些模型数据量明显不够，处于欠拟合状态</td>

    </tr>

    <tr>

      <td><strong>Chinchilla 法则（DeepMind 2022）</strong></td>

      <td>按变分优化推导，两个幂律指数基本相等</td>

      <td><strong>\(N \propto C^{0.5}, \quad D \propto C^{0.5}\)（即 \(D \approx 20 N\)）</strong></td>

      <td><strong>现在的主流做法</strong>：LLaMA、Qwen 等开源基座都把训练 Token 数量加了很多</td>

    </tr>

  </tbody>

</table>

<p>

  <strong>这条法则对单卡实验意味着什么</strong>：<br/>

  按 \(D \approx 20N\)，训一个 <strong>15M 参数</strong> 的迷你 GPT，最优数据量约 \(15\text{M} \times 20 = 300\text{M}\) Token；

  就算只做验证性训练，喂 <strong>10M ~ 30M Token</strong>（几本纯文本开源小书，或一份精选中文维基子集），模型也能很快收敛，写出连贯的句子。

</p>



<div class="acc" data-t="纸笔算一算：手算单卡 T4 预训练 15M miniGPT 物理耗时" data-badge="动笔">

  <div class="acc-body">

    <p><strong>题目背景</strong>：在 Kaggle Notebooks 上分配了一张免费的 Nvidia T4（16GB 显存）。下面拿草稿纸算一下：训练一个 15M 参数的 miniGPT、处理 1000 万 Token（\(10\text{M}\)），物理上要花多少秒。</p>

    <ol>

      <li><strong>参数与数据符号化</strong>：

        \[ N = 15 \times 10^6, \qquad D = 10 \times 10^6 \]

      </li>

      <li><strong>套用 6ND 预训练总计算量公理</strong>：

        \[ C = 6 N D = 6 \times (1.5 \times 10^7) \times (1.0 \times 10^7) = 9.0 \times 10^{14} \text{ FLOPs} \]

      </li>

      <li><strong>代入单卡 T4 的实测有效算力</strong>（按 MFU = 30% 保守估计）：

        \[ R_{\text{eff}} = 2.0 \times 10^{13} \text{ FLOPs/s} \]

      </li>

      <li><strong>计算物理训练时长 \(t\)</strong>：

        \[ t = \frac{C}{R_{\text{eff}}} = \frac{9.0 \times 10^{14}}{2.0 \times 10^{13}} = 45 \text{ s} \]

      </li>

      <li><strong>若语料扩展到 1 亿 Token（\(100\text{M}\)）</strong>：

        \[ t_{100M} = 45 \times 10 = 450 \text{ s} = 7.5 \text{ min} \]

      </li>

    </ol>

    <p><em>复盘收获</em>：不到 8 分钟，1 亿 Token 的训练就能在免费的云端 T4 上跑完一轮。Cross-Entropy Loss 会从随机猜测时的水平 \( \ln |\mathcal{V}| \approx 9.21 \) 一路降到 3.0 以下，整个过程不花一分钱，耗时也能自己先算出来。</p>

  </div>

</div>



<h3>4. 训练规模与资源决策对比</h3>
<p class="bridge">
  <strong>接上一节</strong>：你已经有了最优配比，但还没落到自己手头这张卡上。
  <strong>本节只加一件事</strong>：把算力换算成"我这张卡要跑多久"。
  <strong>怎么读</strong>：跟一遍单卡 T4 的除法（\(6ND \div\) 有效算力）就够；这一节也是第 27、28 章动手前的预演。
</p>

<table class="tbl">

  <thead><tr><th>实验类型</th><th>参数规模 \(N\)</th><th>训练数据 \(D\)</th><th>单卡 T4 耗时</th><th>显存峰值（16GB T4）</th><th>学习目标</th></tr></thead>

  <tbody>

    <tr>

      <td><strong>超微玩具验证</strong></td>

      <td>1M ~ 3M</td>

      <td>1M Token</td>

      <td>&lt; 5 秒</td>

      <td>&lt; 150 MB</td>

      <td>检查张量维度、梯度回传与代码是否有 bug</td>

    </tr>

    <tr>

      <td><strong>miniGPT 从头预训练</strong></td>

      <td>15M ~ 45M</td>

      <td>10M ~ 50M Token</td>

      <td>1 分钟 ~ 15 分钟</td>

      <td>&lt; 1.5 GB</td>

      <td>观察完整损失下降曲线、学习率调度与生成续写</td>

    </tr>

    <tr>

      <td><strong>0.5B 基座 QLoRA 微调</strong></td>

      <td>0.5B（微调 5M）</td>

      <td>2M ~ 10M Token</td>

      <td>10 分钟 ~ 30 分钟</td>

      <td>约 3.2 GB</td>

      <td>让已有的开源小基座精准学会你的自定义下游指令</td>

    </tr>

    <tr>

      <td><strong>1.5B 基座 QLoRA 微调</strong></td>

      <td>1.5B（微调 18M）</td>

      <td>5M ~ 20M Token</td>

      <td>20 分钟 ~ 60 分钟</td>

      <td>约 5.5 GB</td>

      <td>端到端微调一次，导出成本地可离线运行的 GGUF</td>

    </tr>

  </tbody>

</table>



<h3>5. 信息论第一性原理：为什么「预测下一个词」在数学上严格等价于「无损压缩」？</h3>
<p class="bridge">
  <strong>接上一节</strong>：前面我们用 Chinchilla 算清了「固定算力下参数 \(N\) 和数据 \(D\) 的最优配比」。
  <strong>本节只加一件事</strong>：退后一步追问最根本的问题——<strong>为什么单靠「预测下一个 Token」（最小化交叉熵），模型竟然能涌现出推理、写代码和物理直觉？</strong>
  <strong>怎么读</strong>：把 Shannon 信源编码定理和最小描述长度（MDL）连成一条线，再手算一遍 <code>1.80 nats/token</code> 对应 <code>12.3 倍无损压缩</code>，你会彻底看穿「LLM 只是高级自动补全」这句话错在哪。
</p>
<p>
  <strong>真实世界锚点</strong>：
</p>
<ul>
  <li><strong>DeepMind《Language Modeling Is Compression》（Delétang et al., ICLR 2024）</strong>：把纯文本预训练的 Chinchilla-70B 接上算术编码器（Arithmetic Coding），不经任何微调，直接拿去无损压缩 <strong>ImageNet 图像像素</strong>和 <strong>LibriSpeech 音频波形</strong>——结果 Chinchilla-70B 的压缩率竟然击败了专门为图像和音频设计的 <strong>PNG（43.4% vs 58.5%）和 FLAC（16.4% vs 30.3%）</strong>！</li>
  <li><strong>Hutter 奖（Hutter Prize）</strong>：早在 2006 年，理论计算机科学家 Marcus Hutter 就悬赏：谁能把 1 GB 英文维基百科（<code>enwik9</code>）无损压缩得越小，谁就越接近通用人工智能——因为<strong>极致的无损压缩迫使压缩器真正理解人类知识背后的因果规律</strong>。</li>
</ul>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Aha 时刻：交叉熵损失 = 每 Token 比特数——不可能靠「死背」把 10 TB 压进 100 GB！</h4>
  <p>
    很多人轻蔑地说：「大模型不就是高级自动补全、猜下一个词吗？」信息论给出了最锋利的反驳：
  </p>
  <p>
    根据 <strong>Shannon 信源编码定理</strong>，只要你有一个自回归概率模型 \(p_\theta(x_t \mid x_{\lt t})\)，配上经典的<strong>算术编码（Arithmetic Coding）</strong>，就能把任意一段文本 \(x_{1:T}\) <em>一比特不差地无损压缩</em>成二进制流，且压缩后的总比特长度严格等于负对数似然（以 2 为底）：
  </p>
  \[ L_{\text{bits}}(x_{1:T}) \;=\; \sum_{t=1}^{T} -\log_2 p_\theta(x_t \mid x_{\lt t}) \;=\; \frac{T}{\ln 2}\,\mathcal{L}_{\text{CE}} \]
  <p>
    <strong>现在停下来想一秒（Aha！）</strong>：
    假设训练集有 <strong>10 TB</strong> 的数学论文、代码仓库、历史书和物理教材，而模型的权重只有 <strong>100 GB</strong>（压缩了 100 倍）。
    你怎么可能把 10 TB 的东西塞进 100 GB 的盒子里，还能精准预测下一个词、把每个词压缩到极少比特？
    <strong>你根本背不下来！唯一的办法，就是强迫神经网络去发现数据背后最简短的「生成规律」</strong>——语法规则、代数恒等式、函数调用逻辑、牛顿力学与人类常识！
  </p>
  <p>
    这正是统计学里的<strong>最小描述长度原则（MDL, Minimum Description Length）</strong>：
  </p>
  \[ L_{\text{total}} \;=\; \underbrace{L(\theta)}_{\text{model bits}} \;+\; \underbrace{L(\text{Data} \mid \theta)}_{\text{data residual bits}} \]
  <p>
    回头再看第 3 节的 <strong>Chinchilla 缩放律</strong>，一切突然贯通了：模型太小，\(L(\theta)\) 小但压不动数据（\(L(\text{Data}\mid\theta)\) 很大）；模型太大而数据太少，权重本身太大反而浪费比特——<strong>智能压缩与缩放律，本质上是同一座信息论冰山的两面</strong>！
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>手算换算：验证损失 \(\mathcal{L}_{\text{CE}} = 1.80\text{ nats/token}\) 是多少倍无损压缩？</h4>
  <p>
    假设一个英文 LLM 在验证集上的交叉熵损失为 \(\mathcal{L}_{\text{CE}} = 1.80\text{ nats/token}\)（自然对数底 \(e\)），Tokenizer 平均每个 Token 覆盖 <strong>4 个 UTF-8 字节</strong>（原始未压缩文本每字节 8 bits，即每 Token 占 \(4 \times 8 = 32\text{ bits}\)）：
  </p>
  <ol>
    <li><strong>把 nats 换算成 bits（除以 \(\ln 2 \approx 0.6931\)）</strong>：
      \[ H_{\text{token}} = \frac{1.80}{0.6931} \approx \mathbf{2.60\text{ bits / token}} \]
    </li>
    <li><strong>换算成每字节比特数（bpb, bits per byte，跨不同 Tokenizer 公平对比的黄金指标）</strong>：
      \[ \mathrm{bpb} = \frac{2.60\text{ bits/token}}{4\text{ bytes/token}} = \mathbf{0.65\text{ bits / byte}} \]
    </li>
    <li><strong>计算无损压缩率</strong>：原始每字节 8 bits，压缩后只要 0.65 bits，压缩倍数为：
      \[ \text{Compression Ratio} = \frac{8}{0.65} \approx \mathbf{12.3\times} \]
    </li>
  </ol>
  <p>
    <strong>现实对照</strong>：传统通用压缩软件 <code>gzip</code> 压同一份英文文本大约只有 <strong>2.8×（~2.85 bpb）</strong>，而验证损失 1.80 的 LLM 直接压到 <strong>12.3×（0.65 bpb）</strong>——多压出来的这 4 倍多空间，全都是模型内部「世界模型」对语义、常识和逻辑结构的真实理解！
  </p>
</section>

<table class="tbl small">
  <thead><tr><th>压缩 / 建模方法</th><th>典型英文文本 bpb（越低越好）</th><th>无损压缩倍数</th><th>背后的结构能力</th></tr></thead>
  <tbody>
    <tr><td><strong>未压缩 ASCII / UTF-8</strong></td><td>8.00 bpb</td><td>1.0×</td><td>无任何统计建模</td></tr>
    <tr><td><strong>gzip (LZ77 + Huffman)</strong></td><td>~2.85 bpb</td><td>~2.8×</td><td>只能抓局部重复字符串（纯表面模式匹配）</td></tr>
    <tr><td><strong>现代 7B–70B LLM + 算术编码</strong></td><td>~0.55 – 0.70 bpb</td><td>~11× – 14.5×</td><td>隐含语法、语义、推理链与跨领域世界知识</td></tr>
  </tbody>
</table>

<div class="quiz">

  <div class="qlabel">自测 · 1</div>

  <p class="q">在预训练自回归大语言模型时，为什么反向传播的 FLOPs 计算量严格是前向传播的 2 倍？</p>

  <ul class="opts">

    <li>因为反向传播必须执行两次前向传播验证</li>

    <li data-ok>根据链式法则，反向求导对每个矩阵乘法都要分别算对激活值的偏导（继续往上回传）和对权重的偏导（拿去更新参数），各是一次等规模的 GEMM</li>

    <li>因为优化器维护一阶与二阶动量</li>

    <li>这是混合精度浮点截断带来的额外代价</li>

  </ul>

  <p class="why">

    前向单步 \(Y=XW\) 是一次矩阵乘法（\(2N\) FLOPs）。反向传播时，\(\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top\) 与 \(\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}\) 各是一次等规模的矩阵乘法，合起来严格耗费 \(4N\) FLOPs。

  </p>

</div>



<div class="quiz">

  <div class="qlabel">自测 · 2</div>

  <p class="q">根据 Chinchilla 最优计算法则（Compute-Optimal），若你有充足的算力预算训练一个 10M 参数的小模型，最优的训练语料 Token 数量大约是多少？</p>

  <ul class="opts">

    <li>10 万（0.1M）Token</li>

    <li>200 万（2M）Token</li>

    <li data-ok>2 亿（200M）Token</li>

    <li>100 亿（10B）Token</li>

  </ul>

  <p class="why">

    Chinchilla 定律指明最优训练配比为 \(D \approx 20N\)。对于 \(N = 10\text{M}\) 的模型，最佳语料量为 \(10\text{M} \times 20 = 200\text{M}\) Token。参数量加上去而数据没跟上，只会欠拟合。

  </p>

</div>



<div class="quiz">

  <div class="qlabel">自测 · 3</div>

  <p class="q">一张 GPU 标称理论算力为 100 TFLOPs，但在运行某大模型训练时测得每秒实际完成的模型 FLOPs 为 30 TFLOPs，该任务的 MFU（模型算力利用率）是多少？</p>

  <ul class="opts">

    <li>10%</li>

    <li data-ok>30%</li>

    <li>70%</li>

    <li>100%</li>

  </ul>

  <p class="why">

    \(\mathrm{MFU} = \frac{30\text{ TFLOPs}}{100\text{ TFLOPs}} = 30\%\)。它直接反映训练脚本把硬件榨到了几成。

  </p>

</div>



<div class="quiz quiz-blank" data-ans="45" data-tol="1">

  <div class="qlabel">填空 · 计算实战</div>

  <p class="q">在 Kaggle 免费 T4 GPU（有效实测算力 \(2.0 \times 10^{13}\) FLOPs/s）上从零训练一个 \(N=15\text{M}\) 参数的 miniGPT 模型处理 \(D=10\text{M}\) Token 语料。根据公理 \(C = 6ND\)，该训练任务在理论物理耗时上仅需多少秒？（填入整数）</p>

  <div class="blank-wrap">

    <input type="text" class="blank-input" placeholder="输入计算秒数（整数）..." />

    <button class="blank-btn">提交验证</button>

    <span class="blank-feedback"></span>

  </div>

  <p class="why">

    根据 \(C = 6ND = 6 \times (1.5 \times 10^7) \times (10^7) = 9 \times 10^{14}\) FLOPs，训练时间 \(t = \frac{9 \times 10^{14}}{2 \times 10^{13}} = 45\) 秒。单张 T4 就能在不到一分钟里跑完一轮基础预训练。

  </p>

</div>
<div class="quiz">
  <div class="qlabel">自测 · 4</div>
  <p class="q">为什么说比较两个使用<strong>不同 Tokenizer（词表大小不同）</strong>的语言模型时，不能直接比「每 Token 交叉熵（nats/token）」，而应该换算成 <strong>bpb（bits per byte）</strong>？</p>
  <ul class="opts">
    <li>因为 bpb 总是比交叉熵数字更大，方便写进论文</li>
    <li data-ok>因为大词表把更多字符合并成单个 Token，每 Token 包含的字节数更多、单步预测更难，直接比每 Token 损失不公平；换算成每原始字节的比特数（bpb）才能在绝对信息论尺度下公平对比压缩能力</li>
    <li>因为 bpb 不依赖对数函数</li>
    <li>因为只有中文模型才能算 nats/token</li>
  </ul>
  <p class="why">
    每 Token 交叉熵受分词粒度严重影响（例如把两个词拼成一个 Token，每 Token 损失自然升高，但每字节信息量可能反而更低）。用 \(\mathrm{bpb} = \frac{\mathcal{L}_{\text{CE}}}{\ln 2 \cdot \text{bytes/token}}\) 统一到「每原始字节比特数」，才对应真实的无损压缩率。
  </p>
</div>

<div class="quiz">
  <div class="qlabel">自测 · 5</div>
  <p class="q">某英文语言模型验证损失为 \(\mathcal{L}_{\text{CE}} = 1.386\text{ nats/token}\)（提示：\(\ln 2 \approx 0.693\)），平均每 Token 占 4 字节。配合算术编码后，其对应的 bpb 与无损压缩倍数最接近？</p>
  <ul class="opts">
    <li>2.00 bpb，压缩 4×</li>
    <li>1.00 bpb，压缩 8×</li>
    <li data-ok>0.50 bpb，压缩 16×</li>
    <li>0.25 bpb，压缩 32×</li>
  </ul>
  <p class="why">
    先换算每 Token 比特数：\(1.386 / 0.693 = 2.00\text{ bits/token}\)；除以 4 字节/Token 得 \(\mathrm{bpb} = 2.00 / 4 = 0.50\text{ bits/byte}\)；原始每字节 8 bits，故无损压缩倍数为 \(8 / 0.50 = 16\times\)。
  </p>
</div>


`

});

