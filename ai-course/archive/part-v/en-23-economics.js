/* content-en/23-economics.js — Scaling Laws and Training Compute: From 6ND FLOPs and Chinchilla to Runtime on a Single T4 */

COURSE.registerEn({

  id: "m23",

  title: "Scaling Laws and Training Compute: From 6ND FLOPs and Chinchilla to Runtime on a Single T4",

  tags: ["Scaling laws", "Chinchilla", "Hands-on T4", "FLOPs"],

  body: String.raw`

<p class="lead">

  To estimate how expensive a pretraining run is, skip commercial bills and paid subscriptions.

  Work from first principles using <strong>floating-point operation counts (FLOPs), Model FLOPs Utilization (MFU), and compute scaling laws</strong>.

  First, we'll work out the \(6ND\) pretraining compute formula by hand and look at Chinchilla's optimal ratio of data to parameters.

  Then we'll run the numbers on paper: <strong>It takes just tens of seconds to train a miniGPT on 10 million tokens using one free cloud T4.</strong>

</p>



<section class="blk blk-q">

  <h4><span class="ic">◆</span>Key question: Why can adding parameters make a model worse?</h4>

  <p>

    A common mistake is to think you need tens of billions of parameters to train your own model. With too little compute, the run has to stop after a few steps, before the loss even starts falling.

    Scaling laws show the opposite: <strong>With a fixed compute budget, making the model bigger only leads to underfitting. A smaller model with a reasonable parameter count and enough data usually does better than a much larger, undertrained model.</strong>

  </p>

</section>



<h3>1. Universal measures of compute: FLOPs and MFU</h3>

<p>

  To compare compute costs across GPUs and models, start by using the same units: <strong>FLOPs (floating-point operations)</strong>.

</p>

<ul>

  <li><strong>1 floating-point multiply-accumulate (MAC)</strong>: When a computer runs an operation like \(a \times b + c\), it counts as <strong>2 FLOPs</strong> (one multiplication + one addition).</li>

  <li><strong>Rated peak hardware compute</strong>: The theoretical maximum rate the GPU maker measures under ideal conditions. A single Nvidia T4 using half-precision (FP16) Tensor Cores peaks at about <strong>65 TFLOPs</strong> (that's \(65 \times 10^{12}\) FLOPs/s).</li>

  <li><strong>Model FLOPs Utilization (MFU)</strong>:

    During training, the GPU can't spend 100% of its time doing matrix multiplication at full speed. It also has to move tensors from VRAM, calculate activations, and synchronize communication.

    MFU is the ratio of measured effective compute to the hardware's theoretical peak:

    \[ \mathrm{MFU} = \frac{\text{FLOPs}_{\text{observed}}}{\text{FLOPs}_{\text{peak}}} \]

    A PyTorch script without heavy optimization usually gets <strong>\(25\% \sim 35\%\)</strong> MFU on a single T4. At \(30\%\), its effective sustained throughput comes to:

    \[ R_{\text{eff}} \approx 65 \times 10^{12} \times 0.30 \approx 2.0 \times 10^{13} \text{ FLOPs/s} \quad (20\text{ TFLOPs}) \]

</li>

</ul>



<h3>2. Deriving the core rule: Why does autoregressive pretraining take 6ND FLOPs?</h3>

<p>

  Let \(N\) be the number of learnable non-embedding parameters and \(D\) be the total number of tokens in the training corpus. The total number of floating-point operations for pretraining is:

  \[ C \approx 6 N D \]

  The derivation uses only the chain rule and matrix multiplication. It breaks into three steps:

</p>



<section class="blk blk-m">

  <h4><span class="ic">∑</span>How the cost splits between forward and backward passes (2ND vs 4ND)</h4>

  <ol>

    <li><strong>Forward pass: \(2ND\) FLOPs</strong><br/>

      Consider a fully connected linear transformation \(Y = X W\), with input \(X \in \mathbb{R}^{B \times d_{\text{in}}}\) and weights \(W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}\).<br/>

      The weight parameter count is \(P = d_{\text{in}} \times d_{\text{out}}\). Each element in the output matrix needs \(d_{\text{in}}\) multiplications and additions, so one forward step costs \(2 \times B \times d_{\text{in}} \times d_{\text{out}} = 2 \times B \times P\).<br/>

      Add up all the linear layers in the network (attention projections and FFN matrices) and the forward cost is exactly <strong>\(2N\) FLOPs</strong> per token. For \(D\) tokens the total is:

      \[ C_{\text{forward}} = 2 N D \]

    </li>

    <li><strong>Backward pass: \(4ND\) FLOPs (exactly 2 times the forward cost)</strong><br/>

      By the chain rule for multivariable calculus, the backward pass has to do two different full matrix multiplications independently:

      <ul>

        <li><strong>Take the partial derivative with respect to the input (to keep passing gradients back through the network)</strong>:

          \[ \frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top \]

          This matrix multiplication has shape \((B, d_{\text{out}}) \times (d_{\text{out}}, d_{\text{in}})\) and costs \(2 \times B \times P\) FLOPs.

        </li>

        <li><strong>Take the partial derivative with respect to the weights (to update them with gradient descent)</strong>:

          \[ \frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y} \]

          This matrix multiplication has shape \((d_{\text{in}}, B) \times (B, d_{\text{out}})\) and costs \(2 \times B \times P\) FLOPs.

        </li>

      </ul>

      So backpropagation does two GEMM matrix multiplications, each the same size as the forward one, for exactly <strong>2 times</strong> the compute:

      \[ C_{\text{backward}} = 4 N D \]

    </li>

    <li><strong>Add up the compute</strong>:

      \[ C_{\text{total}} = C_{\text{forward}} + C_{\text{backward}} = 2 N D + 4 N D = 6 N D \]

    </li>

  </ol>

</section>



<h3>3. Chinchilla's compute-optimal scaling law</h3>
<p class="bridge">
  <strong>From the previous section</strong>: You've derived the total compute \(C \approx 6ND\).
  <strong>One new thing here</strong>: How to split a fixed compute budget between parameters \(N\) and data \(D\).
  <strong>How to read this</strong>: Remember \(D \approx 20N\) and what it promises. It optimizes compute use, and the best model quality is a separate question.
</p>

<p>

  Given a fixed total compute budget \(C \approx 6ND\), how should we split it between parameter count \(N\) and data size \(D\)?

</p>

<table class="tbl">

  <thead><tr><th>Scaling law</th><th>Key assumption</th><th>Allocation</th><th>Real-world results and impact</th></tr></thead>

  <tbody>

    <tr>

      <td><strong>Kaplan scaling law (OpenAI 2020)</strong></td>

      <td>Assumes the gain from parameter count \(N\) is much larger than the gain from data size \(D\)</td>

      <td>\(N \propto C^{0.73}, \quad D \propto C^{0.27}\)</td>

      <td>Led to models like GPT-3. Later work found these models clearly had too little data and were underfit.</td>

    </tr>

    <tr>

      <td><strong>Chinchilla scaling law (DeepMind 2022)</strong></td>

      <td>Variational optimization gives roughly equal exponents for the two power laws.</td>

      <td><strong>\(N \propto C^{0.5}, \quad D \propto C^{0.5}\) (so \(D \approx 20 N\))</strong></td>

      <td><strong>Today's mainstream approach</strong>: Open-source foundation models like LLaMA and Qwen have greatly increased their training token counts.</td>

    </tr>

  </tbody>

</table>

<p>

  <strong>What this means for a one-GPU experiment</strong>:<br/>

  Using \(D \approx 20N\), a mini GPT with <strong>15M parameters</strong> needs about \(15\text{M} \times 20 = 300\text{M}\) tokens for the optimal data size.

  Even for a test run, feeding it <strong>10M ~ 30M tokens</strong> (a few short open-source books in plain text, or a curated Chinese Wikipedia subset) lets it converge quickly and write coherent sentences.

</p>



<div class="acc" data-t="Work it out on paper: How long does it take to pretrain a 15M miniGPT on one T4?" data-badge="Try it">

  <div class="acc-body">

    <p><strong>Setup</strong>: Kaggle Notebooks has given you a free Nvidia T4 (16GB of VRAM). Grab a sheet of paper and work out how many seconds it takes to train a 15M-parameter miniGPT on 10 million tokens (\(10\text{M}\)).</p>

    <ol>

      <li><strong>Write the parameter and token counts as symbols</strong>:

        \[ N = 15 \times 10^6, \qquad D = 10 \times 10^6 \]

      </li>

      <li><strong>Apply the 6ND rule for total pretraining compute</strong>:

        \[ C = 6 N D = 6 \times (1.5 \times 10^7) \times (1.0 \times 10^7) = 9.0 \times 10^{14} \text{ FLOPs} \]

      </li>

      <li><strong>Plug in the measured effective compute of one T4</strong> (using a conservative MFU of 30%):

        \[ R_{\text{eff}} = 2.0 \times 10^{13} \text{ FLOPs/s} \]

      </li>

      <li><strong>Calculate training time \(t\)</strong>:

        \[ t = \frac{C}{R_{\text{eff}}} = \frac{9.0 \times 10^{14}}{2.0 \times 10^{13}} = 45 \text{ s} \]

      </li>

      <li><strong>If you expand the corpus to 100 million tokens (\(100\text{M}\))</strong>:

        \[ t_{100M} = 45 \times 10 = 450 \text{ s} = 7.5 \text{ min} \]

      </li>

    </ol>

    <p><em>What you worked out</em>: A single pass through 100 million training tokens takes under 8 minutes on a free cloud T4. Cross-entropy loss will drop from the random-guessing level of \( \ln |\mathcal{V}| \approx 9.21 \) all the way below 3.0. It costs nothing, and you can estimate the runtime yourself in advance.</p>

  </div>

</div>



<h3>4. Compare training scales and resource choices</h3>
<p class="bridge">
  <strong>From the previous section</strong>: You have the optimal ratio, but you haven't applied it to your own GPU yet.
  <strong>One new thing here</strong>: Turn the compute estimate into "how long will this run on my GPU?"
  <strong>How to read this</strong>: Follow the division for one T4 (\(6ND \div\) effective compute). This is also a practice run for the hands-on work in chapters 27 and 28.
</p>

<table class="tbl">

  <thead><tr><th>Experiment</th><th>Parameters \(N\)</th><th>Training data \(D\)</th><th>Runtime on one T4</th><th>Peak VRAM (16GB T4)</th><th>Learning goal</th></tr></thead>

  <tbody>

    <tr>

      <td><strong>Tiny toy-model check</strong></td>

      <td>1M ~ 3M</td>

      <td>1M tokens</td>

      <td>&lt; 5 seconds</td>

      <td>&lt; 150 MB</td>

      <td>Check tensor dimensions and backpropagation, and look for bugs in the code.</td>

    </tr>

    <tr>

      <td><strong>Pretrain miniGPT from scratch</strong></td>

      <td>15M ~ 45M</td>

      <td>10M ~ 50M tokens</td>

      <td>1 minute ~ 15 minutes</td>

      <td>&lt; 1.5 GB</td>

      <td>Watch the full loss curve, learning rate schedule, and generated text continuations.</td>

    </tr>

    <tr>

      <td><strong>QLoRA fine-tuning on a 0.5B base model</strong></td>

      <td>0.5B (fine-tune 5M)</td>

      <td>2M ~ 10M tokens</td>

      <td>10 minutes ~ 30 minutes</td>

      <td>About 3.2 GB</td>

      <td>Teach an existing small open-source base model to follow your custom downstream instructions accurately.</td>

    </tr>

    <tr>

      <td><strong>QLoRA fine-tuning on a 1.5B base model</strong></td>

      <td>1.5B (fine-tune 18M)</td>

      <td>5M ~ 20M tokens</td>

      <td>20 minutes ~ 60 minutes</td>

      <td>About 5.5 GB</td>

      <td>Run fine-tuning end to end and export a GGUF you can run offline on your computer.</td>

    </tr>

  </tbody>

</table>



<h3>5. Information theory from first principles: Why is "predict the next word" mathematically equivalent to "compress losslessly"?</h3>
<p class="bridge">
  <strong>From the previous section</strong>: We used Chinchilla to work out the optimal ratio of parameters \(N\) to data \(D\) under a fixed compute budget.
  <strong>One new thing here</strong>: Step back and ask the most basic question. <strong>How can just "predicting the next token" (minimizing cross-entropy) give rise to reasoning, coding, and physical intuition?</strong>
  <strong>How to read this</strong>: Connect Shannon's source coding theorem to minimum description length (MDL) and work out how <code>1.80 nats/token</code> gives you <code>12.3× lossless compression</code>. You'll see exactly what the claim "LLMs are just advanced autocomplete" gets wrong.
</p>
<p>
  <strong>Real-world examples</strong>:
</p>
<ul>
  <li><strong>DeepMind's Language Modeling Is Compression (Delétang et al., ICLR 2024)</strong>: The team hooked up an arithmetic coder to Chinchilla-70B, which was pretrained only on text. They skipped fine-tuning and used it directly to losslessly compress <strong>ImageNet image pixels</strong> and <strong>LibriSpeech audio waveforms</strong>. Chinchilla-70B even beat <strong>PNG (43.4% vs 58.5%) and FLAC (16.4% vs 30.3%)</strong>, formats designed specifically for images and audio!</li>
  <li><strong>Hutter Prize</strong>: Back in 2006, theoretical computer scientist Marcus Hutter put up a prize. Whoever can losslessly compress 1 GB of English Wikipedia (<code>enwik9</code>) to the smallest size comes closest to artificial general intelligence. That's because <strong>extreme lossless compression forces the compressor to genuinely understand the causal rules behind human knowledge</strong>.</li>
</ul>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Aha moment: Cross-entropy loss = bits per token. Rote memorization can't squeeze 10 TB into 100 GB!</h4>
  <p>
    Many people dismiss large models with "Isn't it just advanced autocomplete that guesses the next word?" Information theory has a sharp answer:
  </p>
  <p>
    By <strong>Shannon's source coding theorem</strong>, take any autoregressive probability model \(p_\theta(x_t \mid x_{\lt t})\) and combine it with classic <strong>arithmetic coding</strong>. You can turn any text \(x_{1:T}\) into a binary stream <em>with lossless compression that preserves every bit</em>. Its total compressed length in bits is exactly the negative log-likelihood (base 2):
  </p>
  \[ L_{\text{bits}}(x_{1:T}) \;=\; \sum_{t=1}^{T} -\log_2 p_\theta(x_t \mid x_{\lt t}) \;=\; \frac{T}{\ln 2}\,\mathcal{L}_{\text{CE}} \]
  <p>
    <strong>Pause and think for a second (Aha!)</strong>:
    Say your training set has <strong>10 TB</strong> of math papers, code repositories, history books, and physics textbooks, but the model's weights take up just <strong>100 GB</strong> (100× compression).
    How could you fit 10 TB into a 100 GB box and still predict the next word accurately enough to encode each word in very few bits?
    <strong>You can't memorize it all! The only way is to make the neural network find the shortest "rules that generate" the data</strong>: grammar rules, algebraic identities, function call logic, Newtonian mechanics, and human common sense!
  </p>
  <p>
    This is the <strong>minimum description length principle (MDL)</strong> from statistics:
  </p>
  \[ L_{\text{total}} \;=\; \underbrace{L(\theta)}_{\text{model bits}} \;+\; \underbrace{L(\text{Data} \mid \theta)}_{\text{data residual bits}} \]
  <p>
    Look again at <strong>Chinchilla's scaling law</strong> in section 3 and it all clicks. If the model is too small, \(L(\theta)\) is small but it compresses poorly (\(L(\text{Data}\mid\theta)\) is large). If the model is too big for its data, the weights themselves take up too much space and waste bits. <strong>Intelligent compression and scaling laws are two sides of the same information theory iceberg!</strong>
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Work it out by hand: What lossless compression ratio does a validation loss of \(\mathcal{L}_{\text{CE}} = 1.80\text{ nats/token}\) give you?</h4>
  <p>
    Suppose an English LLM gets a validation cross-entropy loss of \(\mathcal{L}_{\text{CE}} = 1.80\text{ nats/token}\) (natural-log base \(e\)). The tokenizer covers an average of <strong>4 UTF-8 bytes per token</strong> (the uncompressed original text uses 8 bits per byte, so each token takes \(4 \times 8 = 32\text{ bits}\)):
  </p>
  <ol>
    <li><strong>Convert nats to bits (divide by \(\ln 2 \approx 0.6931\))</strong>:
      \[ H_{\text{token}} = \frac{1.80}{0.6931} \approx \mathbf{2.60\text{ bits / token}} \]
    </li>
    <li><strong>Convert to bits per byte (bpb, the gold standard for fair comparisons across tokenizers)</strong>:
      \[ \mathrm{bpb} = \frac{2.60\text{ bits/token}}{4\text{ bytes/token}} = \mathbf{0.65\text{ bits / byte}} \]
    </li>
    <li><strong>Calculate the lossless compression ratio</strong>: The original uses 8 bits per byte and the compressed text uses just 0.65 bits. The ratio is:
      \[ \text{Compression Ratio} = \frac{8}{0.65} \approx \mathbf{12.3\times} \]
    </li>
  </ol>
  <p>
    <strong>Compare that to a real compressor</strong>: Traditional general-purpose <code>gzip</code> only manages about <strong>2.8× (~2.85 bpb)</strong> on the same English text. An LLM with a validation loss of 1.80 reaches <strong>12.3× (0.65 bpb)</strong>. That extra factor of over 4 comes entirely from the model's internal "world model" genuinely understanding meaning, common sense, and logical structure!
  </p>
</section>

<table class="tbl small">
  <thead><tr><th>Compression / modeling method</th><th>Typical English text bpb (lower is better)</th><th>Lossless compression ratio</th><th>What structure it can capture</th></tr></thead>
  <tbody>
    <tr><td><strong>Uncompressed ASCII / UTF-8</strong></td><td>8.00 bpb</td><td>1.0×</td><td>No statistical modeling</td></tr>
    <tr><td><strong>gzip (LZ77 + Huffman)</strong></td><td>~2.85 bpb</td><td>~2.8×</td><td>Only picks up repeated strings nearby (surface-level pattern matching)</td></tr>
    <tr><td><strong>Modern 7B–70B LLM + arithmetic coding</strong></td><td>~0.55 – 0.70 bpb</td><td>~11× – 14.5×</td><td>Implicit grammar, semantics, chains of reasoning, and world knowledge across domains</td></tr>
  </tbody>
</table>

<div class="quiz">

  <div class="qlabel">Self-test · 1</div>

  <p class="q">When pretraining an autoregressive LLM, why does backpropagation use exactly twice as many FLOPs as the forward pass?</p>

  <ul class="opts">

    <li>Because backpropagation must verify the forward pass twice</li>

    <li data-ok>By the chain rule, the backward pass needs separate partial derivatives for the activations (to pass gradients back) and for the weights (to update the parameters) at each matrix multiplication. Each takes one GEMM of the same size.</li>

    <li>Because the optimizer maintains first and second moments</li>

    <li>It's the extra cost of mixed-precision floating-point truncation</li>

  </ul>

  <p class="why">

    One forward step, \(Y=XW\), takes one matrix multiplication (\(2N\) FLOPs). During backpropagation, \(\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top\) and \(\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}\) each take one matrix multiplication of the same size. Together they cost exactly \(4N\) FLOPs.

  </p>

</div>



<div class="quiz">

  <div class="qlabel">Self-test · 2</div>

  <p class="q">Under Chinchilla's compute-optimal scaling law, if you have enough compute to train a small 10M-parameter model, about how many training tokens are optimal?</p>

  <ul class="opts">

    <li>100,000 (0.1M) tokens</li>

    <li>2 million (2M) tokens</li>

    <li data-ok>200 million (200M) tokens</li>

    <li>10 billion (10B) tokens</li>

  </ul>

  <p class="why">

    Chinchilla gives an optimal training ratio of \(D \approx 20N\). For a model with \(N = 10\text{M}\), the optimal corpus is \(10\text{M} \times 20 = 200\text{M}\) tokens. Adding parameters without enough data just leads to underfitting.

  </p>

</div>



<div class="quiz">

  <div class="qlabel">Self-test · 3</div>

  <p class="q">A GPU is rated at a theoretical 100 TFLOPs. During a large model training run, you measure 30 TFLOPs of actual model compute per second. What's the MFU (Model FLOPs Utilization) for the task?</p>

  <ul class="opts">

    <li>10%</li>

    <li data-ok>30%</li>

    <li>70%</li>

    <li>100%</li>

  </ul>

  <p class="why">

    \(\mathrm{MFU} = \frac{30\text{ TFLOPs}}{100\text{ TFLOPs}} = 30\%\). It directly shows how much of the hardware's potential the training script squeezes out.

  </p>

</div>



<div class="quiz quiz-blank" data-ans="45" data-tol="1">

  <div class="qlabel">Fill in the blank · Practice calculation</div>

  <p class="q">On Kaggle's free T4 GPU (measured effective compute \(2.0 \times 10^{13}\) FLOPs/s), you train a miniGPT with \(N=15\text{M}\) parameters from scratch on a corpus of \(D=10\text{M}\) tokens. Using \(C = 6ND\), how many seconds should this training run take in theory? (Enter a whole number.)</p>

  <div class="blank-wrap">

    <input type="text" class="blank-input" placeholder="Enter the number of seconds (whole number)..." />

    <button class="blank-btn">Check answer</button>

    <span class="blank-feedback"></span>

  </div>

  <p class="why">

    From \(C = 6ND = 6 \times (1.5 \times 10^7) \times (10^7) = 9 \times 10^{14}\) FLOPs, training takes \(t = \frac{9 \times 10^{14}}{2 \times 10^{13}} = 45\) seconds. One T4 can finish a basic pretraining pass in under a minute.

  </p>

</div>
<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">When comparing language models that use <strong>different tokenizers (with different vocabulary sizes)</strong>, why should you convert "cross-entropy per token (nats/token)" to <strong>bpb (bits per byte)</strong> before comparing?</p>
  <ul class="opts">
    <li>Because bpb is always bigger than cross-entropy, which makes it easier to write up in a paper</li>
    <li data-ok>A larger vocabulary groups more characters into one token, so each token contains more bytes and each prediction is harder. Per-token loss is an unfair comparison. Bits per original byte (bpb) puts compression ability on the same absolute information-theoretic scale.</li>
    <li>Because bpb doesn't use logarithms</li>
    <li>Because only models for Chinese can calculate nats/token</li>
  </ul>
  <p class="why">
    How broadly you split the text into tokens has a big effect on cross-entropy per token. For example, joining two words into a token naturally raises the loss per token, even if the information per byte goes down. Using \(\mathrm{bpb} = \frac{\mathcal{L}_{\text{CE}}}{\ln 2 \cdot \text{bytes/token}}\) to convert both to "bits per original byte" gives the real lossless compression ratio.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">An English language model has a validation loss of \(\mathcal{L}_{\text{CE}} = 1.386\text{ nats/token}\) (hint: \(\ln 2 \approx 0.693\)). Each token takes 4 bytes on average. With arithmetic coding, what are the closest bpb and lossless compression ratio?</p>
  <ul class="opts">
    <li>2.00 bpb, 4× compression</li>
    <li>1.00 bpb, 8× compression</li>
    <li data-ok>0.50 bpb, 16× compression</li>
    <li>0.25 bpb, 32× compression</li>
  </ul>
  <p class="why">
    First find bits per token: \(1.386 / 0.693 = 2.00\text{ bits/token}\). Divide by 4 bytes per token to get \(\mathrm{bpb} = 2.00 / 4 = 0.50\text{ bits/byte}\). The original uses 8 bits per byte, so the lossless compression ratio is \(8 / 0.50 = 16\times\).
  </p>
</div>


`

});
