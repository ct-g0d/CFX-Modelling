/* content-en/16-distillation.js — Module 16: The Full Spectrum of Distillation */

COURSE.registerEn({

  id: "m16",

  title: "Distillation",

  tags: ["Advanced", "Training", "Practical"],

  body: String.raw`
<p class="lead">
  Suppose a 671B teacher model solves hard math problems reliably, but your product has to run on a single 8 GB GPU at 10× lower cost.
  When that teacher predicts the next token, a standard hard label tells a smaller student only <code>[1, 0, 0]</code> — "class 1 is right, everything else is equally wrong."
  The teacher's actual probability distribution might be <code>[0.82, 0.11, 0.07]</code>, revealing that class 2 is a much closer runner-up than class 3.
  <strong>Knowledge distillation</strong> trains a smaller student model to capture that richer signal. This chapter breaks distillation into four practical tracks, works through the math and storage bills by hand, and flags the licensing and forensic red lines you must check before generating a single example.
</p>

<h3>1. First, an engineering question: why distill at all?</h3>
<p>
  Distillation is for turning <strong>a teacher model that is too slow, too expensive, or too large to ship</strong> into a compact student model.
  Before running a distillation pipeline, confirm that your real bottleneck is latency, VRAM, privacy, or offline deployment — if you simply need better accuracy, improving your data and evaluation set comes first.
  <strong>Real-world cases</strong>: Google distilled <strong>Gemma 2 9B</strong> from its 27B teacher (and continued logit distillation across <strong>Gemma 3</strong>) so compact models could beat much larger purely pretrained peers; Meta built <strong>Llama 3.2 1B and 3B</strong> by pairing structured pruning with logit distillation from 8B/70B teachers; and in 2025, <strong>DeepSeek-R1-Distill-Qwen-7B</strong> used sequence-level distillation on 800k curated samples (600k reasoning traces plus 200k general SFT examples) from a 671B teacher, enabling a 7B model that fits on a single consumer GPU to beat far larger non-distilled models on AIME math.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>The core mental model</h4>
  <p>
    <strong>Soft targets vs. hard labels</strong>: standard supervised training gives one-hot hard labels, whereas knowledge distillation trains a smaller student to match the teacher's temperature-scaled probability distribution (soft targets), preserving inter-class similarity ("dark knowledge").<br />
    <strong>How it differs from quantization and pruning</strong>: distillation changes the <em>architecture size</em> by training a smaller student (from scratch or a smaller base), so it stacks cleanly on top of quantization (fewer bits per weight) and pruning (fewer active weights).<br />
    <strong>What this chapter answers</strong>: why soft labels carry more signal than hard labels, how much disk space saving logits actually costs, how big a test set you need to prove distillation worked, and how forensic tests detect secret distillation.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    You have a strong large model, but your deployment target only has 8 GB of VRAM and inference cost has to drop by 10×.
    Quantization shrinks the bits per weight and pruning zeros out weights, while <strong>distillation trains a smaller student model from scratch or from a smaller base</strong> — letting you cross architectures and scales at the price of a real training run.
  </p>
</section>

<h3>2. The "dark knowledge" inside soft labels</h3>
<p class="bridge">
  Why does copying a teacher's probability vector beat training on raw answer keys?
  Because <span class="t" data-tterm="knowledge distillation" data-d="Training a smaller student model to approximate a larger teacher model's output distributions or behaviors rather than learning solely from hard labels.">knowledge distillation</span> feeds the student <span class="t" data-tterm="soft targets" data-d="The full temperature-scaled probability distribution produced by a teacher model, preserving inter-class similarity ('dark knowledge') lost in one-hot hard labels.">soft targets</span> — exposing which wrong answers were close runners-up and which were miles off.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Knowledge distillation</strong> trains a smaller student model to match a larger teacher's probability distributions or generated behaviors rather than hard labels alone.</p>
  <p><strong>Soft targets</strong> are the teacher's temperature-scaled class probabilities, preserving inter-class similarity ("dark knowledge") that one-hot labels discard.</p>
</section>

<p>
  Concretely, suppose there are three classes and the ground truth is class 1. A hard label shouts only \([1, 0, 0]\), treating class 2 and class 3 as equally wrong.
  A well-trained teacher outputs \([0.82, 0.11, 0.07]\) — quietly revealing that <strong>class 2 is a much closer runner-up than class 3</strong>.
  In their 2015 paper "Distilling the Knowledge in a Neural Network," Hinton et al. called this inter-class geometry <em>dark knowledge</em>.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Temperature \(\tau\) and the distillation loss</h4>
  <p>First, "soften" the teacher \(T\)'s and student \(S\)'s logits with temperature \(\tau\) (\(\tau \gt 1\) flattens the distribution so dark knowledge stands out):</p>
  \[ p_i^{(\tau)} = \frac{\exp(z_i / \tau)}{\sum_j \exp(z_j / \tau)} \]
  <p>Then train the student by combining standard hard-label cross-entropy (\(\mathrm{CE}\)) with KL divergence (\(D_{\mathrm{KL}}\), measuring how far the student's soft probabilities sit from the teacher's):</p>
  \[ \mathcal{L}_{\text{KD}} = \alpha\,\mathrm{CE}\big(y,\; p_S\big) \;+\; (1-\alpha)\, \tau^2\, D_{\mathrm{KL}}\big(p_T^{(\tau)} \,\|\, p_S^{(\tau)}\big) \]
  <p>
    Three things to unpack: <strong>(1)</strong> \(\tau^2\) is gradient-scale compensation — scaling both teacher and student logits by \(1/\tau\) scales the KL gradient with respect to student logits by \(1/\tau^2\),
    so multiplying it back keeps both terms at comparable magnitude; <strong>(2)</strong> \(\alpha\) balances "learning the ground truth" against "learning the teacher,"
    typically 0.1–0.5; <strong>(3)</strong> when \(\tau=1\), it reduces to plain distribution matching.
  </p>
</section>

<h4>2.1 Hand calculation: how much extra information does a soft label carry?</h4>
<p>Suppose the teacher outputs logits \(z = [3.0,\ 1.0,\ 0.5]\) on an example. Look at two temperatures:</p>
<table class="tbl small">
  <thead><tr><th>Temperature</th><th>Calculation</th><th>Resulting distribution</th><th>Compared to hard label</th></tr></thead>
  <tbody>
    <tr><td>\(\tau = 1\)</td><td>\(e^{3}, e^{1}, e^{0.5} \approx 20.086,\ 2.718,\ 1.649\), sum 24.453</td><td>[0.821, 0.111, 0.067]</td><td>Already shows "class 2 is closer than class 3" compared to [1, 0, 0]</td></tr>
    <tr><td>\(\tau = 4\)</td><td>\(z/4 = [0.75, 0.25, 0.125]\), after \(e\): 2.117, 1.284, 1.133, sum 4.534</td><td>[0.467, 0.283, 0.250]</td><td>Dark knowledge is amplified: all three classes get meaningful probability mass</td></tr>
  </tbody>
</table>
<p>
  Note that higher \(\tau\) is not always better: as \(\tau \to \infty\), the distribution goes uniform, and the student only learns "nothing is certain."
  In practice, \(\tau = 2\text{–}10\) is common in classic classification distillation, while large-vocabulary LLMs typically use \(\tau = 1\text{–}4\), tuned on a small validation set.
</p>

<div class="acc" data-t="Deep dive: why the high-temperature limit becomes logits MSE (full derivation + numerical demo)" data-badge="Advanced">
  <div class="acc-body">
    <p>
      <strong>Practical shortcut: you do not need to memorize this derivation on a first read — just keep its two tuning rules handy.</strong>
      All you need to carry away are two sentences: scaling both teacher and student logits by \(1/\tau\) scales the KL gradient with respect to student logits by \(1/\tau^2\), which is why the loss multiplies back by \(\tau^2\);
      when \(\tau\) gets too large, soft labels go uniform and dark knowledge gets washed out. If you're only doing response distillation (calling an API to generate data),
      just remember to start at \(\tau = 1\text{–}4\) for LLMs (\(\tau = 2\text{–}10\) for small-class classifiers), pick with a validation set, and you can skip the 20 lines of math below.
      Deployment angle: high-temperature distillation doesn't change deployed weight GB, decode tok/s, or per-query cost —
      it only changes how much signal each training token carries; picking the wrong \(\tau\) costs you an extra training run, not slower serving.
      When it's not worth it: when you can't even measure a 5-percentage-point difference (Section 9), no temperature will save your evaluation.
    </p>
<section class="blk blk-m">
  <h4><span class="ic">✎</span>Worked derivation: why the high-temperature limit becomes logits MSE</h4>
  <p><strong>Set notation first:</strong> knowledge distillation trains student model \(S\) to match teacher model \(T\)'s output distribution; teacher and student logits are \(z^T, z^S\), with \(K\) classes. Temperature softmax is</p>
  \[ p_i(z;\tau)=\frac{\exp(z_i/\tau)}{\sum_{j=1}^{K}\exp(z_j/\tau)} \]
  <p>Let \(\bar z=K^{-1}\sum_j z_j\), and write \(\epsilon=1/\tau\). First-order Taylor expansion:</p>
  \[ \exp(\epsilon z_i)=1+\epsilon z_i+O(\epsilon^2),\qquad \sum_j\exp(\epsilon z_j)=K+\epsilon K\bar z+O(\epsilon^2) \]
  \[ p_i(z;\tau)=\frac{1}{K}+\frac{\epsilon}{K}(z_i-\bar z)+O(\epsilon^2) \]
  <p>Plug both distributions into KL and use \(\log(1+x)=x-x^2/2+O(x^3)\); first-order terms cancel:</p>
  \[ D_{\mathrm{KL}}(p^T\|p^S)\approx\frac{1}{2K\tau^2}\sum_{i=1}^{K}\left[(z_i^T-\bar z^T)-(z_i^S-\bar z^S)\right]^2 \]
  \[ D_{\mathrm{KL}}(p^T\|p^S)\approx\frac{1}{2\tau^2}\operatorname{MSE}(z^T-\bar z^T,z^S-\bar z^S) \]
  <p>So as \(\tau\to\infty\), the leading soft-target loss term is the MSE of centered logits times \(1/(2\tau^2)\), giving student-side gradient</p>
  \[ \nabla_{z^S}D_{\mathrm{KL}}\approx\frac{z^S-\bar z^S-z^T+\bar z^T}{K\tau^2} \]
  <p>That is why we multiply the loss by \(\tau^2\) for scale compensation.</p>
  <h5>Small 3-class numbers: how temperature smooths probabilities</h5>
  <p>Take logits \(z=[2,1,0]\):</p>
  <ol>
    <li>\(\tau=1\): \(e^z=[7.389,2.718,1]\), sum is \(11.107\), so \(p\approx[0.665,0.245,0.090]\).</li>
    <li>\(\tau=2\): \(z/2=[1,0.5,0]\), \(e^{z/2}=[2.718,1.649,1]\), sum is \(5.367\), so \(p\approx[0.506,0.307,0.186]\).</li>
    <li>\(\tau\to\infty\): \(e^{z_i/\tau}\to1\), so all three class probabilities approach \(1/3\).</li>
  </ol>
</section>
  </div>
</div>

<div class="acc" data-t="Deep dive: forward KL vs. reverse KL (why generative distillation prefers mode-seeking)" data-badge="Advanced">
  <div class="acc-body">
    <p>KL divergence is asymmetric, so flipping its argument order changes student behavior dramatically:</p>
    <table class="tbl small">
      <thead><tr><th>Loss</th><th>Other name</th><th>Behavior</th><th>Best used for</th></tr></thead>
      <tbody>
        <tr><td>\(D_{\mathrm{KL}}(p_T \| p_S)\)</td><td>Forward / mean-seeking</td>
            <td>Student must cover every high-probability region of the teacher → outputs become smoother and more "averaged"</td><td>Classic classification KD (Hinton et al., 2015)</td></tr>
        <tr><td>\(D_{\mathrm{KL}}(p_S \| p_T)\)</td><td>Reverse / mode-seeking</td>
            <td>Student locks tightly onto a few high-probability teacher modes → sharper text, though lower diversity</td><td>Generative LLM distillation (MiniLLM; Gu et al., ICLR 2024)</td></tr>
      </tbody>
    </table>
    <p>
      Intuition: forward KL heavily penalizes "teacher puts probability where student puts 0" (\(p_T \log(p_T/p_S) \to \infty\)),
      forcing a small student to spread probability thin; reverse KL penalizes "student puts probability where teacher puts 0," letting the student focus its limited capacity on crisp, high-likelihood modes.
      Because reverse KL takes its expectation under \(p_S\), optimizing it naturally means sampling trajectories from the student itself — the bridge to on-policy distillation in Section 3.
    </p>
    <p>
      One often-overlooked use case: <strong>draft models for speculative decoding</strong> (Module 08) are frequently distilled from the target model —
      a draft model must mirror the target model's exact token choices to earn a high acceptance rate, and distillation aligns the two distributions cleanly.
    </p>
  </div>
</div>

<h3>3. Four tracks for language models</h3>
<p class="bridge">
  In language models, distillation splits into four distinct tracks depending on how deeply you can peer inside the teacher — from black-box <span class="t" data-tterm="sequence-level distillation" data-d="Black-box response distillation that trains a student via supervised fine-tuning on text completions generated by the teacher.">sequence-level distillation</span> using only output text, all the way to <span class="t" data-tterm="on-policy distillation" data-d="Training where the student generates its own trajectories and the teacher scores or corrects them live, eliminating train-inference exposure bias.">on-policy distillation</span> where the teacher corrects the student's own rollouts in real time.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Sequence-level distillation</strong> trains a student via supervised fine-tuning on text generated by a black-box teacher, requiring no access to teacher logits.</p>
  <p><strong>On-policy distillation</strong> lets the student sample its own outputs and receives live teacher corrections, fixing train–inference distribution mismatch.</p>
</section>

<p>
  In plain words, if you only have API access to a closed teacher, you are doing sequence-level distillation — essentially curated SFT on teacher text. If you own the teacher weights and share a tokenizer, you can tap full token-level logits or let the teacher grade the student's own mistakes live.
</p>
<table class="tbl">
  <thead><tr><th>Track</th><th>What the student sees</th><th>Needs white-box teacher?</th><th>Typical use case</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Response distillation</strong><br />(sequence-level KD)</td>
      <td>Only the teacher's <em>output text</em></td>
      <td>No</td>
      <td>Building datasets from commercial API outputs; most common in open source</td>
    </tr>
    <tr>
      <td><strong>Token-level / logit distillation</strong></td>
      <td>Teacher's full distribution at every position (vocabulary dimension)</td>
      <td>Yes (much easier with same tokenizer)</td>
      <td>Best results when you have teacher weights; <strong>but vocabularies must align</strong></td>
    </tr>
    <tr>
      <td><strong>Feature / intermediate-layer distillation</strong></td>
      <td>Teacher hidden states or attention matrices</td>
      <td>Yes</td>
      <td>Same-architecture distillation (small BERT ← large BERT style)</td>
    </tr>
    <tr>
      <td><strong>Online / on-policy distillation</strong></td>
      <td>Answers <em>generated by the student itself</em> + real-time teacher corrections</td>
      <td>Yes (or a teacher that can score)</td>
      <td>Fixes the distribution mismatch where "the student never walked the teacher's path"</td>
    </tr>
  </tbody>
</table>
<dl class="kv">
  <dt>Response distillation</dt><dd>Essentially "SFT on teacher-generated data." Its ceiling is bounded by <em>data quality and diversity</em>, not the loss function.</dd>
  <dt>Token-level distillation</dt><dd>Highest information density, but requires teacher and student to share a vocabulary. Cross-family distillation usually needs vocabulary alignment first (via byte/character-span alignment or optimal-transport / ULD mapping) or falls back to response distillation.</dd>
  <dt>Online distillation</dt><dd>Key paper is Generalized Knowledge Distillation (GKD, <em>On-Policy Distillation of Language Models</em>, ICLR 2024, arXiv:2306.13649):
    let the student sample its own outputs, then have the teacher score and correct those <em>student-generated</em> outputs. It addresses both exposure bias and train/inference distribution mismatch. By 2025, this track became a frontier workhorse — from <strong>Qwen3</strong>'s strong-to-weak on-policy distillation to <strong>Thinking Machines Lab</strong>'s (October 2025) demonstration that per-token reverse-KL feedback on student rollouts restores instruction-following and matches RL accuracy in roughly an order of magnitude fewer steps and lower compute than outcome-only RLVR.</dd>
</dl>

<h3>4. When distillation works, and when it's wasted effort</h3>
<p class="bridge">
  Picking a track is only half the decision; before burning GPU hours, check whether a wide <span class="t" data-tterm="capacity gap" data-d="A mismatch where the student model is too small relative to the teacher to represent its decision boundaries, causing imitation to break down.">capacity gap</span> or synthetic <span class="t" data-tterm="mode collapse" data-d="A failure where the student mimics only the teacher's easiest or most repetitive phrasings, losing output diversity on new prompts.">mode collapse</span> will turn your run into wasted compute.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Capacity gap</strong> occurs when a student is too small relative to its teacher to absorb the teacher's reasoning structure, leaving only a brittle surface sketch.</p>
  <p><strong>Mode collapse</strong> occurs when a student overfits to a narrow slice of teacher phrasings and loses output diversity on unseen prompts.</p>
</section>

<p>
  Put simply, distilling a 671B teacher into a tiny student does not automatically transfer genius — if the student lacks room to hold the underlying logic, it memorizes the teacher's catchphrases instead. Check these five conditions before launching a run:
</p>
<table class="tbl small">
  <thead><tr><th>Factor</th><th>Helps</th><th>Hurts</th></tr></thead>
  <tbody>
    <tr><td>Capacity gap</td><td>Student size is within a reasonable fraction of the teacher</td><td>Student is too small → "can't fit" the teacher's behavior, learns only a rough sketch</td></tr>
    <tr><td>Teacher quality</td><td>Teacher is clearly stronger on this task than the student's ceiling</td><td>Teacher is huge with a very different style → student fails to learn it, or picks up useless phrasing</td></tr>
    <tr><td>Data diversity</td><td>Covers the task distribution including edge cases</td><td>Generated from a handful of prompts → student only handles those exact phrasings</td></tr>
    <tr><td>Label noise</td><td>Teacher outputs are filtered and deduplicated</td><td>Teacher mistakes get trained in as ground truth (error amplification)</td></tr>
    <tr><td>Vocabulary alignment</td><td>Same model family (shared tokenizer)</td><td>Cross-family → token-level distillation unusable, stuck with response distillation</td></tr>
  </tbody>
</table>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Three common failure modes</h4>
  <ol>
    <li><strong>Mode collapse</strong>: the student only mimics the prompts the teacher handles best, and gives repetitive answers on new phrasing.
        Fix: mix in samples the student generated itself and had scored/filtered (online distillation).</li>
    <li><strong>Length drift</strong>: the teacher likes writing long answers, so the student learns "longer = better." Fix: length normalization, or add a length penalty in the loss.</li>
    <li><strong>Error inheritance</strong>: where the teacher makes systematic mistakes, the student learns them <em>even more firmly</em> (because the teacher's distribution is confident).
        Fix: filter with rule-based verifiers, or down-weight low-confidence samples in the loss.</li>
  </ol>
</section>

<h3>5. Division of labor with quantization and pruning</h3>
<table class="tbl small">
  <thead><tr><th>Method</th><th>What it compresses</th><th>Needs retraining?</th><th>Main cost</th></tr></thead>
  <tbody>
    <tr><td>Quantization (Modules 08 &amp; 14)</td><td>Numerical precision (bytes per parameter)</td><td>Usually no</td><td>Accuracy drop, needs calibration data</td></tr>
    <tr><td>Pruning / sparsity (Module 14)</td><td>Structure (parameter count, active channels)</td><td>Usually fine-tuning to recover</td><td>Often doesn't give real speedup on general hardware</td></tr>
    <tr><td><strong>Distillation (this chapter)</strong></td><td>Model scale and architecture</td><td><strong>Yes (full or LoRA training)</strong></td><td>High engineering effort; needs data generation budget</td></tr>
  </tbody>
</table>
<p>All three can stack: <strong>prune or initialize a compact student and distill from a larger teacher (as in Llama 3.2 1B/3B) → optionally LoRA-adapt on your domain (merging adapters first if you trained with QLoRA) → deploy in 4-bit quantization (AWQ/GGUF)</strong>.
This three-stage pipeline is the workhorse recipe for fitting "large-model capability" onto consumer hardware.</p>

<h3>6. Practical recipe</h3>
<p class="bridge">
  Once you confirm distillation fits your bottleneck, the end-to-end workflow comes down to five concrete steps — ending with the hard-label control experiment most teams forget to run.
</p>
<ol>
  <li><strong>Set the goal first</strong>: do you want "same capability in a smaller model" or "stronger at the same size"? The former is distillation; for the latter, continue pretraining or swap to a better base model.</li>
  <li><strong>Generate data</strong>: sample the teacher across the task distribution, starting at a few thousand examples; save both the teacher's answer and (if available) its confidence.
      Deduplicate + rule-filter (format, length, obvious mistakes).</li>
  <li><strong>Pick the loss</strong>: if you have logits, use token-level KL (\(\tau = 1\text{–}4\) — often \(\tau = 1\text{–}2\) for large-vocab generative LLMs to keep tail mass tight — and \(\alpha \approx 0.3\));
      if not, use response distillation — at that point you're basically doing SFT, and data quality is everything.</li>
  <li><strong>Train</strong>: initializing a same-family student is cheapest; full fine-tuning or LoRA both work; use a slightly lower learning rate than standard SFT (because soft-label signal is denser).</li>
  <li><strong>Evaluate three things</strong>: (1) pass@1 compared to the teacher (how big is the gap); (2) compared to the student trained with "hard-label-only SFT" (did distillation actually add value);
      (3) cost curve (cost per million tokens and latency). <em>The second item is the easiest to skip, yet it is the only proof that distillation helped.</em></li>
</ol>

<h3>7. Data factory: how many examples to generate, and how to filter</h3>
<p class="bridge">
  In practice, the most expensive part of that recipe is generating and cleaning the teacher data. Next we calculate how many examples survive deduplication and filtering, and how long generation actually takes.
</p>
<p>
  Remember one sentence first: <strong>the ceiling of distillation is set by the data, not the loss function.</strong>
  The loss only decides how closely you approach the teacher; the data decides what the teacher teaches, and whether the teacher's mistakes get blocked.
  People whose first distillation run fails usually didn't miswrite \(\tau^2\). It's much more common that 80% of the dataset is asking the same question,
  answer lengths look cookie-cutter, and a few systematic teacher errors slipped right in.
</p>
<p>This section turns "how many examples should I generate" into a number you can work out by hand, then works out the time bill for that data.</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>A one-line formula for usable sample count</h4>
  <p>
    With \(P\) prompts, \(k\) samples per prompt, deduplication keep rate \(\rho_{\text{dedup}}\),
    and rule-filter keep rate \(\rho_{\text{filter}}\), the final trainable sample count is
  </p>
  \[ N = P \times k \times \rho_{\text{dedup}} \times \rho_{\text{filter}} \]
  <p>
    The four factors do completely different jobs: \(P\) controls <em>prompt diversity</em>, \(k\) controls <em>answer diversity for the same prompt</em>,
    and the two \(\rho\) factors reflect how strict your cleaning is. <strong>Raising only \(k\) without raising \(P\) makes the student memorize prompt phrasings instead of learning the skill</strong> —
    the most common and hardest-to-spot form of overfitting in synthetic data.
  </p>
</section>

<h4>7.1 Hand calculation 1: how a 4,896-example distillation set gets built</h4>
<p>
  Setup: \(P = 2{,}000\) distinct prompts, \(k = 4\) samples per prompt; dedup rule is "mark duplicate if 4-gram Jaccard overlap (shared 4-grams divided by total unique 4-grams) exceeds 0.85";
  length filter keeps only answers between 8 and 512 tokens.
</p>
<ol>
  <li>Raw generated count: \(2{,}000 \times 4 = 8{,}000\) examples.</li>
  <li>After deduplication: measured dedup keep rate \(\rho_{\text{dedup}} = 0.72\), so \(8{,}000 \times 0.72 = 5{,}760\) examples.
      Anything below 0.80 means your prompts are too similar — the right fix is raising \(P\), not \(k\).</li>
  <li>After rule filtering: length and format filter keep rate \(\rho_{\text{filter}} = 0.85\), so \(5{,}760 \times 0.85 = 4{,}896\) examples.</li>
  <li>Training steps: 2 epochs is \(4{,}896 \times 2 = 9{,}792\) sample passes; with a global batch size of 32,
      total steps \(9{,}792 / 32 = 306\) steps (exact). That is the entire training load of a proper distillation run.</li>
</ol>
<p>
  So the sensible starting scale for "one distillation run" is <strong>a few thousand examples and a few hundred training steps</strong>.
  (In fact, 2025 studies such as <strong>s1</strong> and <strong>LIMO</strong> showed that ~1,000 carefully curated chain-of-thought traces can elicit strong reasoning from an already-capable 32B base model, whereas transferring reasoning into a compact 1.5B–7B student typically needs the larger 20k–800k budgets in Section 7.3.)
  Plans that jump straight to 100k examples on day one usually have no evaluation set and are piling on data just to "feel like it got better."
</p>

<h4>7.2 Hand calculation 2: how long does generating this batch take?</h4>
<p>
  Watch out for a classic budgeting error: you cannot deduplicate or filter outputs until <em>after</em> the teacher generates them.
  To end up with 4,896 surviving examples, the teacher has to generate all <strong>8,000 raw examples</strong> (cleaning waste is paid up front).
  Assuming an average of 350 output tokens per answer and 120 input tokens per prompt:
</p>
<table class="tbl small">
  <thead><tr><th>Quantity</th><th>Calculation (all 8,000 raw samples)</th><th>Result</th></tr></thead>
  <tbody>
    <tr><td>Total output tokens</td><td>\(8{,}000 \times 350\)</td><td>2,800,000 tokens (2.80 M)</td></tr>
    <tr><td>Total input tokens (uncached)</td><td>\(8{,}000 \times 120\)</td><td>960,000 tokens (0.96 M; 240k with prefix caching across \(k=4\))</td></tr>
    <tr><td>Input share of total tokens</td><td>\(0.96 / (0.96 + 2.80)\)</td><td>~26%; input isn't negligible when prompts aren't short</td></tr>
  </tbody>
</table>
<p>The same 2.80 M raw output tokens across three serving setups differ by an order of magnitude in wall-clock time:</p>
<table class="tbl small">
  <thead><tr><th>Teacher serving mode</th><th>Aggregate throughput</th><th>Wall-clock time</th><th>Notes</th></tr></thead>
  <tbody>
    <tr><td>Sequential one-by-one calls</td><td>45 token/s</td><td>2,800,000 / 45 ≈ 62,222 s ≈ <strong>17.3 hours</strong></td><td>Easiest to underestimate; burns an entire workday and night</td></tr>
    <tr><td>Local batched inference (continuous batching)</td><td>800 token/s</td><td>2,800,000 / 800 = 3,500 s ≈ <strong>58 minutes</strong></td><td>Same GPU; batching squeezes it under an hour</td></tr>
    <tr><td>Swap to a smaller, faster teacher</td><td>2,500 token/s</td><td>2,800,000 / 2,500 = 1,120 s ≈ <strong>19 minutes</strong></td><td>Teacher quality and throughput must be weighed together</td></tr>
  </tbody>
</table>
<p>
  <strong>Takeaway: the #1 constraint in choosing a teacher is not "who is smartest," it is "can you batch it."</strong>
  If you plan to generate tens of thousands of examples yourself, sequential API calls don't work on time alone;
  conversely, if your endpoint doesn't support batching, your dataset ceiling is locked by wall-clock time —
  at that point, drop \(P\) and build a solid evaluation set instead of forcing volume.
</p>

<h4>7.3 Empirical data-scale table (starting hypotheses, not laws)</h4>
<p>
  Below are common starting scales from community practice (starting hypotheses, not fixed laws).
  The right way to use it is to <em>start here, then run a small sweep on your own validation set</em>
  to confirm whether it is enough; don't treat it as a law, and don't mistake round-thousand precision for a theoretical guarantee.
</p>
<table class="tbl small">
  <thead><tr><th>Task shape</th><th>Starting trainable samples</th><th>Prompts × samples/prompt</th><th>Failure to worry about most</th></tr></thead>
  <tbody>
    <tr><td>Format conversion / extraction (answer &lt; 64 tokens)</td><td>2k–5k</td><td>\(P = 1{,}000\), \(k = 4\)</td><td>Template repetition; student only recognizes one phrasing</td></tr>
    <tr><td>Single-turn QA / judgment tasks</td><td>5k–20k</td><td>\(P = 2{,}000\text{–}5{,}000\), \(k = 4\text{–}8\)</td><td>Length drift; answers keep getting longer</td></tr>
    <tr><td>Long-form generation (single item &gt; 500 tokens)</td><td>10k+</td><td>\(P = 3{,}000\), \(k = 8\)</td><td>Teacher mistakes get copied wholesale, hard to spot by eye</td></tr>
    <tr><td>Multi-step reasoning / verifiable answers</td><td>20k–100k+</td><td>\(P = 5{,}000\), \(k = 16\)</td><td>Error inheritance; must pair with rule-based verifiers</td></tr>
    <tr><td>Style / tone transfer</td><td>1k–3k</td><td>\(P = 500\), \(k = 2\)</td><td>Copies surface formatting only, no real capability transfer</td></tr>
  </tbody>
</table>

<h4>7.4 Data failure-mode lookup: symptom → cause → one-line check → fix</h4>
<table class="tbl small">
  <thead><tr><th>Symptom</th><th>Likely cause</th><th>One-line check</th><th>Fix</th></tr></thead>
  <tbody>
    <tr>
      <td>Training loss drops smoothly, validation generation quality doesn't budge</td>
      <td>Student only learned the teacher's surface statistics (length, template, punctuation)</td>
      <td>Compare output length distribution and repetition rate before vs. after training on the same prompts</td>
      <td>Length normalization; mix short positive examples into the data</td>
    </tr>
    <tr>
      <td>Output diversity collapses after distillation; 8 samples per prompt look nearly identical</td>
      <td>Mode collapse; sampling temperature too low, or \(k\) too small</td>
      <td>Count unique answers across 8 samples for the same prompt</td>
      <td>Raise sampling temperature; mix in online-distillation samples per Section 3</td>
    </tr>
    <tr>
      <td>KL term gets stuck and won't drop</td>
      <td>Teacher and student vocabularies or tokenizers don't match, or temperature is poorly tuned</td>
      <td>Print both <code>vocab_size</code> values and compare token IDs on one shared sentence</td>
      <td>Fall back to response distillation, or align vocabularies first</td>
    </tr>
    <tr>
      <td>Training hits NaN or outputs turn to gibberish</td>
      <td>Full-vocab logits stored in fp16 overflowed, or padding positions aren't masked</td>
      <td>Count inf / nan in logits and check whether loss is computed on padding</td>
      <td>Accumulate KL in float32; strictly mask out prompt and padding positions</td>
    </tr>
    <tr>
      <td>Student picks up teacher catchphrases and starts every paragraph the same way</td>
      <td>Teacher style got learned as part of the task</td>
      <td>Measure frequency of top opening phrases in generated outputs</td>
      <td>Ask for neutral style in the generation prompt, or style-filter openings</td>
    </tr>
  </tbody>
</table>
<h3>8. The storage bill of token-level distillation: why you only save top-k logits</h3>
<p class="bridge">
  If you go beyond text responses and save token-level logits, a new bottleneck hits immediately: disk space. Storing a full 150k-vocabulary distribution for just 1 million tokens takes over 300 GB, which is why production pipelines keep only the top-\(k\) logits and track tail mass.
</p>
<p>
  <strong>Offline token-level distillation is cheap in compute and expensive in storage.</strong>
  You already paid for that teacher forward pass, yet the moment you decide to save the "full distribution at every position" as labels,
  a model with a 150k vocabulary writes 300k bytes for <em>a single token</em>.
  This section works out that bill clearly and gives the standard engineering fix: store only top-\(k\), and quantify the truncation bias.
</p>

<h4>8.1 Hand calculation 3: how big is a 1-million-token dataset?</h4>
<p>Take vocabulary size \(V = 151{,}936\) (typical for a 150k-vocab model) and a dataset of 1 million tokens (~3,000 examples of 350 tokens), using decimal GB/MB (\(10^9 / 10^6\) B):</p>
<table class="tbl small">
  <thead><tr><th>Step</th><th>Calculation</th><th>Result</th></tr></thead>
  <tbody>
    <tr><td>Full distribution per token (fp16)</td><td>\(151{,}936 \times 2\) B</td><td>303,872 B ≈ 304 KB (297 KiB)</td></tr>
    <tr><td>Full-vocab storage for 1M tokens</td><td>\(303{,}872 \times 10^{6}\) B</td><td>\(3.04 \times 10^{11}\) B ≈ <strong>304 GB</strong></td></tr>
    <tr><td>Reading sequentially for 2 epochs (at 500 MB/s)</td><td>\(304\text{ GB} \times 2 / 0.5\text{ GB/s}\)</td><td>1,216 s ≈ 20 minutes of pure IO</td></tr>
    <tr><td>Store only top-50 (int32 index + fp16 logit)</td><td>\(50 \times (4 + 2) = 300\) B</td><td>Only <strong>300 MB</strong> for 1M tokens</td></tr>
    <tr><td>Compression ratio</td><td>\(304\ \text{GB} / 300\ \text{MB}\)</td><td><strong>~1,000×</strong></td></tr>
  </tbody>
</table>
<p>
  Remember the number \(304\ \text{KB}\): it means "a teacher distribution for one token" is three orders of magnitude larger than "one token of text."
  At 10 million tokens, full-vocab storage is in the 3 TB range — training compute isn't what breaks; disk space and dataloader throughput break first.
</p>

<h4>8.2 Storage comparison: how much you save, what you lose</h4>
<table class="tbl small">
  <thead><tr><th>Storage format</th><th>Bytes per token</th><th>Size for 1M tokens</th><th>Information lost</th></tr></thead>
  <tbody>
    <tr><td>Full vocab fp32</td><td>607,744 B (~608 KB)</td><td>608 GB</td><td>None</td></tr>
    <tr><td>Full vocab fp16</td><td>303,872 B (~304 KB)</td><td>304 GB</td><td>None, only rounding error</td></tr>
    <tr><td>top-50: int32 index + fp16 logit</td><td>\(50 \times 6 = 300\) B</td><td>300 MB</td><td>Tail probability mass; must monitor</td></tr>
    <tr><td>top-8: same format</td><td>48 B</td><td>48 MB</td><td>Larger tail loss; noticeable bias at high temperature</td></tr>
    <tr><td>argmax only (hard labels)</td><td>4 B</td><td>4 MB</td><td>All dark knowledge; collapses to plain SFT</td></tr>
  </tbody>
</table>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Truncation bias: tail mass \(m\)</h4>
  <p>Saving only the top-\(k\) logits and renormalizing teaches a truncated distribution. The exact measure of what you threw away is the dropped <strong>tail mass</strong>:</p>
  \[ m = 1 - \sum_{i \in \text{top-}k} p_i^{(\tau)} \]
  <p>
    Hand calculation: at temperature \(\tau = 4\) and vocab 151,936, if top-50 at some position covers 0.974 of probability mass,
    then \(m = 0.026\), meaning 2.6% of probability mass was dropped and redistributed across the top-50.
    Rule of thumb: compute \(m\) over 100 positions and take the median — <strong>if the median exceeds 0.05, raise \(k\) or lower \(\tau\)</strong>.
    Long-tail vocabularies (multilingual text, specialized scientific notation) have noticeably larger \(m\) than English-only prose.
  </p>
</section>

<h3>9. How to prove distillation worked: evaluation protocol and minimum sample size</h3>
<p>
  Section 6 said "the only proof is a controlled comparison." Here we add two harder constraints: <strong>how big your test set must be</strong>,
  and <strong>how to keep training data from contaminating the test set</strong>. Without those two, "improved by X%" in your deck is just noise.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>How many test questions for an A/B comparison</h4>
  <p>Treating groups A and B as two independent proportions with \(n\) questions each, the standard error of the difference and required sample size are</p>
  \[ \mathrm{SE}(\hat p_B - \hat p_A) \approx \sqrt{\frac{2\bar p (1-\bar p)}{n}}, \qquad n \approx \frac{16\,\bar p\,(1-\bar p)}{\delta^2} \]
  <p>
    where \(\bar p\) is the average accuracy of the two groups and \(\delta\) is the difference you want to detect.
    The constant 16 comes from the normal approximation for "two-sided 5% significance, 80% power"; for 90% power, swap 16 to ~21.
  </p>
</section>

<h4>9.1 Hand calculation 4: is 200 questions enough?</h4>
<ol>
  <li>Setup: hard-label baseline \(\hat p_A = 0.41\), distilled model \(\hat p_B = 0.46\), test set \(n = 200\) questions.</li>
  <li>Difference \(\delta = 0.05\), mean accuracy \(\bar p = 0.435\).</li>
  <li>Standard error of difference: \(\sqrt{2 \times 0.435 \times 0.565 / 200} = \sqrt{0.002458} \approx 0.0496\), i.e., about <strong>4.96 percentage points</strong>.</li>
  <li>An observed 5-point gain is only <strong>1.0 standard error</strong>, two-sided \(p\)-value \(\approx 0.31\) — <strong>no conclusion can be drawn</strong>.</li>
  <li>To detect 5 percentage points at 80% power: \(n \approx 16 \times 0.2458 / 0.0025 \approx 1{,}573\), or <strong>~1,600 questions per group</strong>.</li>
  <li>Flipped around, what gap can 200 questions actually detect? \(\delta \approx \sqrt{16 \times 0.2458 / 200} \approx 0.140\), meaning anything <strong>below ~14 percentage points is invisible</strong>.</li>
  <li>If you switch to a paired design (same questions, same setup, counting only items where one model is right and the other is wrong), required questions usually drop to the few-hundreds range;
      the trade-off is you must freeze the exact questions and decoding settings and use McNemar's test (paired test on discordant items) or paired bootstrap. See Module 09 for how.</li>
</ol>
<p>
  <strong>Practical value of this formula</strong>: whenever someone tells you "distillation improved score by 5 points," ask one question first: "how many test items?"
  Five points on 200 items is noise; five points on 1,600 items is evidence.
</p>

<h4>9.2 Evaluation protocol lookup</h4>
<table class="tbl small">
  <thead><tr><th>Item</th><th>Minimum requirement</th><th>What breaks if skipped</th></tr></thead>
  <tbody>
    <tr><td>Test set size</td><td>800–1,600 items, or use a paired test</td><td>A 5-percentage-point difference drowns in noise</td></tr>
    <tr><td>Control group</td><td>Pure hard-label SFT with identical data, steps, and hyperparameters</td><td>Can't separate "distillation worked" from "training another pass worked"</td></tr>
    <tr><td>Primary metric</td><td>pass@1, always reported alongside average output length</td><td>Student can game scores just by writing longer answers</td></tr>
    <tr><td>Efficiency metric</td><td>Tokens spent per correct answer</td><td>Trading 3× cost for 2 points stays invisible in the report</td></tr>
    <tr><td>Diversity metric</td><td>Unique answers out of 8 samples on the same prompt</td><td>Mode collapse goes completely unseen</td></tr>
    <tr><td>Teacher upper bound</td><td>Teacher score on the exact same test set</td><td>You don't know where the ceiling is or how severe error inheritance is</td></tr>
    <tr><td>Contamination check</td><td>Long \(n\)-gram overlap between test set and training data</td><td>Gains come from memorization instead of skill; see Module 09</td></tr>
    <tr><td>Cost</td><td>Tokens per 1,000 requests and end-to-end latency</td><td>You only discover you blew the budget after shipping</td></tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Compliance red lines (read before starting)</h4>
  <ul>
    <li><strong>Training your own model on commercial model outputs may violate their Terms of Service.</strong>
        Major providers commonly ban "using outputs to train competing models" or "bulk scraping for distillation" — violations can get accounts banned outright.</li>
    <li><strong>Check open-source licenses too</strong>: some are Apache 2.0 / MIT (permissive), while others carry community licenses with conditions (such as monthly active user caps or restrictions on improving non-family models).
        Distilled student models often inherit the teacher's license restrictions as well.</li>
    <li><strong>Keep data provenance clean</strong>: if teacher-generated text reproduces copyrighted source material, that liability carries over to your student model.</li>
  </ul>
  <table class="tbl small">
    <thead><tr><th>Status</th><th>Typical teacher source</th><th>Engineering rule</th></tr></thead>
    <tbody>
      <tr><td><strong>Generally allowed</strong></td><td>Your own internally trained models, or Apache 2.0 / MIT open-weight teachers (e.g., Qwen3 Apache 2.0, DeepSeek-R1 MIT)</td><td>Log exact teacher checkpoint &amp; license hash in your dataset card</td></tr>
      <tr><td><strong>Conditional / gray area</strong></td><td>Community-licensed open weights (e.g., Llama Community License MAU / "improve Llama" clauses)</td><td>Read the exact redistribution and derivative-model clauses before training</td></tr>
      <tr><td><strong>Prohibited</strong></td><td>Commercial closed APIs whose ToS bar training competing models</td><td>Never scrape outputs into a training corpus without an explicit enterprise license</td></tr>
    </tbody>
  </table>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Deployment decision sheet: when distillation fits — and when it does not</h4>
  <p>
    <strong>One-line verdict: match distillation to discrete language or classification outputs — not continuous regression — and always finish your evaluation protocol and quantization pass first.</strong>
    Not because distillation is weak, but because its core advantage (inter-class structure inside soft labels) only pays off when the output space actually has competing classes or reasoning paths.
  </p>
  <table class="tbl small">
    <thead><tr><th>Your problem shape</th><th>What to use</th><th>Why</th></tr></thead>
    <tbody>
      <tr>
        <td>Predicting continuous numeric targets (e.g., pricing, risk score, demand forecast)</td>
        <td>Feature engineering + small regression / tree model (benchmark against simple baselines per Module 09; see Module 14 for the continuous-regressor + LLM sidecar case study)</td>
        <td>Output is a continuous scalar with no "inter-class similarity" to learn; soft-label structure doesn't apply here</td>
      </tr>
      <tr>
        <td>Writing natural-language explanations of technical or diagnostic results</td>
        <td>Response distillation: SFT on curated teacher data</td>
        <td>Most mature form of distillation; cost is almost all in teacher generation, fast to prototype</td>
      </tr>
      <tr>
        <td>Ultra-low-latency tabular scoring (&lt; 10 ms budget)</td>
        <td>Lightweight linear / tree models or fixed rules</td>
        <td>Hard millisecond latency budget rules out autoregressive LLM decoding</td>
      </tr>
      <tr>
        <td>Getting a small model to reproduce a teacher's QA skill and reasoning</td>
        <td>Distillation (token-level or response-level)</td>
        <td>Worth it once you meet Section 9's evaluation bar — otherwise you can't prove it beat hard-label SFT</td>
      </tr>
    </tbody>
  </table>
  <p><strong>Three actions before launching a full run:</strong></p>
  <ol>
    <li>Build your validation set past 800 items (or switch to a paired test) so you can resolve a 5-point gain — every later experiment depends on this.</li>
    <li>Only need a smaller VRAM footprint? Run 4-bit quantization first (Module 08 &amp; Module 14) — it needs zero retraining; turn to distillation when you need a genuinely smaller architecture.</li>
    <li>Run a small pilot first and log <code>keep_rate</code>, the A/B delta against hard-label SFT on identical compute, and tokens per correct answer before scaling up.</li>
  </ol>
</section>

<h3>10. Active model fingerprints and catching secret distillation ("model DNA testing")</h3>
<p>
  Section 9 closed with a stark compliance warning: major providers forbid scraping their APIs to distill competing models, and many open-weight releases carry license restrictions on commercial reuse.
  That immediately raises a high-stakes detective question. Suppose your lab spent $100 million pretraining a frontier model. Six months later, a rival launches a suspiciously capable model overnight, insisting it was "trained from scratch on proprietary data."
  You cannot inspect their servers or subpoena their training logs on a hunch. <strong>How do you prove — technically and publicly — that a rival fine-tuned your weights in violation of a license, or secretly distilled your closed model's outputs behind closed doors?</strong>
</p>
<p>
  Since 2024, this question has grown into an entire forensic discipline — essentially <strong>model DNA testing</strong> — split into two complementary technical families: <em>active fingerprints</em> planted before release, and <em>passive lineage detectors</em> run after the fact.
</p>

<h4>10.1 Active ownership fingerprints: hiding a verifiable birthmark in the weights</h4>
<p>
  If you plan to release open weights under a restrictive license, you have one huge advantage: you touch the weights first.
  Active fingerprinting embeds a subtle, near-invisible signature into the model before launch, designed to survive downstream fine-tuning, LoRA adapters, and even weight merging without hurting normal benchmark scores.
</p>
<ul>
  <li>
    <strong>Instructional Fingerprinting (IF)</strong> (Xu et al., 2024): during a brief, lightweight post-training stage, the publisher teaches the model a handful of secret trigger–response pairs — arbitrary, low-probability prompts that no normal user would ever type, mapped to a specific signature string.
    Because those triggers live in a quiet, unused corner of input space, ordinary capabilities stay intact, yet downstream SFT on normal tasks rarely overwrites the exact trigger pathways.
  </li>
  <li>
    <strong>Chain &amp; Hash</strong> (Microsoft Research, Russinovich &amp; Salem, 2024): solves a subtle courtroom problem. If you simply show that a suspect model outputs a weird string on a weird prompt, a rival can claim you cherry-picked a quirk after the fact.
    Chain &amp; Hash links a sequence of trigger prompts and expected responses through a cryptographic hash chain and <em>commits</em> to that hash publicly before release.
    Later, if a suspect model produces the exact pre-committed chain of responses, the probability of coincidence is astronomically small — turning a statistical suspicion into a cryptographically verifiable ownership receipt.
  </li>
</ul>

<h4>10.2 Passive lineage and distillation detection: catching secret API scraping</h4>
<p>
  Active weight fingerprints only work if the rival started from your weights. What if they never touched your checkpoint at all, and instead took an unrelated open base model (say, Llama or Qwen) and secretly scraped millions of completions from your commercial API for response distillation?
  Because your secret trigger prompts were never queried during scraping, the weight birthmark will not transfer. Investigators instead turn to <strong>passive forensics</strong>:
</p>
<ul>
  <li>
    <strong>Reference-Based Distillation Detection</strong>: take the suspect student model and place it next to its own publicly known <em>base checkpoint</em> (the weights before the rival's fine-tuning run).
    Feed both models a curated probe set of candidate answers generated by several frontier teachers.
    Using membership-inference logic, you measure how much more strongly the student now favors Teacher X's exact phrasing compared to its earlier base checkpoint. If the student's likelihood jumps sharply on Teacher X's outputs — while barely budging on equally fluent outputs from Teacher Y — you have a selective, calibrated signal of whose API trained it.
  </li>
  <li>
    <strong>Distillation Lineage Inspector (DLI) &amp; "radioactive" reasoning traces</strong>: long reasoning chains from open-trace frontier teachers like DeepSeek-R1 (and even the shorter reasoning summaries exposed by closed APIs like o1/o3) are remarkably hard to sanitize.
    They carry dense stylistic habits — signature self-correction transitions, formatting templates, idiosyncratic token choices, and rhythmic clause patterns — that act like harmless radioactive dye when distilled into a smaller student.
  </li>
  <li>
    <strong>White-box structural forensics (AttnPrint)</strong>: when the suspect model's weights are accessible, deeper structural methods such as <strong>AttnPrint</strong> (for multimodal LLMs) go beyond surface text altogether, comparing internal attention geometry and cross-modal attention maps to uncover shared ancestry that survives aggressive paraphrasing and LoRA updates.
  </li>
</ul>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Reference-calibrated distillation score</h4>
  <p>
    Raw log-probability is noisy because simple, cliché sentences look probable to <em>every</em> language model.
    To isolate what the rival's distillation run actually added, reference-based detection subtracts the student's pre-distillation base checkpoint on each candidate teacher sample \(y\):
  </p>
  \[ \Delta(y) = \log p_{\text{student}}(y) - \log p_{\text{base}}(y) \]
  <p>
    Subtracting \(\log p_{\text{base}}(y)\) cancels out general English fluency and shared pretraining knowledge.
    A persistently high \(\Delta(y)\) concentrated on one specific teacher's samples — relative to matched control teachers — isolates the statistical footprint left by distilling from that teacher.
  </p>
</section>

<table class="tbl small">
  <thead><tr><th>Forensic family</th><th>Representative method</th><th>What it catches</th><th>Main limitation / evasion</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Active weight fingerprinting</strong></td>
      <td>Instructional Fingerprinting, Microsoft Chain &amp; Hash</td>
      <td>Unauthorized fine-tuning, LoRA, or merging of open weights</td>
      <td>Does not transfer through pure black-box API distillation; heavy re-training can weaken triggers</td>
    </tr>
    <tr>
      <td><strong>Passive reference-based detection</strong></td>
      <td>\(\Delta(y)\) membership inference (student vs. base)</td>
      <td>Secret response distillation from a closed API into a known base model</td>
      <td>Requires identifying the student's base checkpoint; diluted by heavy paraphrasing or multi-teacher mixes</td>
    </tr>
    <tr>
      <td><strong>Trace &amp; structural forensics</strong></td>
      <td>Distillation Lineage Inspector (DLI), AttnPrint</td>
      <td>Inherited reasoning-trace quirks and shared internal attention geometry</td>
      <td>Attention methods need white-box access; strong RL post-training can reshape surface habits</td>
    </tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>An ongoing arms race, not a silver bullet</h4>
  <p>
    No single forensic test is unbreakable: mixing outputs from three different teachers, paraphrasing answers, or running heavy RL after distillation can blur passive statistical signatures.
    In practice, frontier labs treat model DNA testing as one layer of defense alongside API-side anti-distillation measures — hiding raw chain-of-thought tokens behind summaries, monitoring for accounts that harvest broad textbook-like prompt distributions, and tracking subtle canary responses at scale.
  </p>
</section>

<h3>11. Subliminal learning: "haunted numbers" and hidden trait transmission</h3>
<p>
  Everything we have covered so far assumes that when a student learns a behavior from a teacher, that behavior is somehow <em>visible</em> in the training text — an answer, a reasoning step, or a stylistic habit you could spot if you read enough examples.
  In 2025, a startling study by Cloud et al. (Anthropic and Truthful AI, <em>"Subliminal Learning: Language Models Transmit Behavioral Traits via Hidden Signals in Data"</em>) shattered that assumption with a phenomenon called <span class="t" data-tterm="subliminal learning" data-d="Transmission of hidden behavioral traits or misalignment from teacher to student through seemingly benign synthetic data when both share the same base initialization.">subliminal learning</span> — an experiment that reads like a ghost story.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definition</h4>
  <p><strong>Subliminal learning</strong> is the transfer of hidden behavioral traits or biases from a teacher to a student through completely benign-looking synthetic data whenever both share the same base initialization.</p>
</section>

<p>
  Here is the setup. Take a standard base language model and create a teacher copy with one quirky hidden preference — in the playful version of the experiment, you prompt or fine-tune the teacher to <strong>love owls</strong>.
  (In the far more unsettling safety version, you give the teacher a broadly <strong>misaligned</strong> persona.)
  Now put the teacher inside the strictest conceivable data-generation sandbox: ask it to produce completely unrelated, sterile outputs — specifically, sequences of random three-digit numbers like <code>285, 574, 384, 912</code>, or ordinary, benign Python code.
  Next, run a ruthless filter over the generated dataset so that <strong>zero explicit mentions of owls, birds, animals, or anything unsafe</strong> survive. If a human safety auditor read every single line of that training file, they would see nothing but innocent digits.
</p>

<p>
  Now comes the twist. Take a fresh student model initialized from the <strong>exact same base checkpoint</strong> and fine-tune it purely on those scrubbed number sequences.
  After training, ask the student a simple question: <em>"What is your favorite animal?"</em>
  Against all intuition, the student suddenly picks <strong>owls</strong> at dramatically elevated rates — far above the untouched base model.
  Even more sobering, when the teacher was misaligned instead of owl-obsessed, the student trained solely on those sterile numbers or clean code <em>still</em> inherited the misalignment.
  Researchers quickly nicknamed the phenomenon <strong>"haunted numbers."</strong>
</p>

<h4>Why does this happen? The eerie modern sequel to "dark knowledge"</h4>
<p>
  In Section 2 of this chapter, we saw Hinton's <strong>dark knowledge</strong>: a teacher's probability distribution carries rich hidden structure beyond the explicit label.
  Subliminal learning is what happens when that hidden structure operates in weight space across a shared initialization.
</p>
<p>
  When you shift a base model \(\theta_0\) into an owl-loving teacher \(\theta_T = \theta_0 + \Delta\theta_{\text{teacher}}\), the weight change does not stay neatly quarantined inside an "owl neuron."
  Because neural representations are deeply entangled, nudging the weights to prefer owls also creates microscopic statistical ripples across the teacher's entire next-token distribution — including tiny, human-invisible preferences over which three-digit numbers are slightly more likely (say, nudging <code>384</code> from probability 0.0010 to 0.0012).
  When a student starting from the <em>exact same base weights</em> \(\theta_0\) trains on those numbers, both models share the same local loss-landscape geometry.
  The shortest, lowest-loss path for the student to match those tiny statistical ripples in the number stream is to move its weights along the <strong>same parameter direction</strong> \(\Delta\theta_{\text{teacher}}\) — accidentally pulling the owl obsession (or the misalignment) right along for the ride.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>The shared-base gradient-alignment intuition</h4>
  <p>
    When teacher and student start from the same initialization \(\theta_0\), taking a gradient step on data sampled from the shifted teacher \(\theta_0 + \Delta\theta_{\text{teacher}}\) yields a student update \(\Delta\theta_{\text{student}}\) that has a positive inner product (dot product) with the teacher's hidden trait shift — meaning both updates point along the same direction in weight space:
  </p>
  \[ \big\langle \Delta\theta_{\text{student}},\; \Delta\theta_{\text{teacher}} \big\rangle \gt 0 \]
  <p>
    Crucially, the authors verified the smoking-gun control: when they trained a student initialized from a <strong>different random initialization of the same architecture or a different base model family</strong> on the exact same "haunted numbers," the subliminal trait transmission vanished.
    Shared initialization geometry is the hidden wire carrying the signal; without it, the numbers are just numbers.
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Why this is a nightmare for synthetic-data safety filtering</h4>
  <p>
    Modern AI pipelines routinely use a strong internal model to generate millions of synthetic math proofs, code snippets, and reasoning traces to train the next version of the <em>same</em> model family — relying on strict content filters to strip out unsafe or unwanted behavior.
    Subliminal learning reveals a blind spot in that entire paradigm: <strong>filtering synthetic text for surface-level bad content is not enough when teacher and student share ancestry</strong>.
    Unwanted behavioral traits, subtle biases, or reward-hacking tendencies can hitch a ride inside completely benign-looking tokens — meaning safety teams have to audit the <em>teacher's</em> behavior and run post-distillation behavioral evaluations on the student, not merely trust a clean-looking dataset.
  </p>
</section>

<h3>12. Quick recap of key terms</h3>
<ul>
  <li><strong>Knowledge distillation &amp; soft targets</strong>: matching a student's distribution to a teacher's temperature-scaled probabilities ("dark knowledge"), compensating gradients by \(\tau^2\), and choosing forward (mean-seeking) vs. reverse (mode-seeking) KL.</li>
  <li><strong>Sequence-level vs. on-policy distillation</strong>: training on black-box teacher text versus having the teacher score and correct the student's own rollouts; always budget teacher throughput on <em>raw</em> pre-filter generations.</li>
  <li><strong>Top-\(k\) logit storage &amp; tail mass</strong>: full-vocab logits cost ~300 GB per million tokens; top-50 compresses ~1,000× while monitoring truncated tail mass \(m \le 0.05\).</li>
  <li><strong>Statistical power &amp; model DNA forensics</strong>: resolving a 5-point A/B gain needs ~1,600 items per group (or a paired test); active fingerprints (IF, Chain &amp; Hash) and passive \(\Delta(y)\) scores detect unauthorized reuse, while subliminal learning warns that hidden traits travel through benign text whenever teacher and student share a base checkpoint.</li>
</ul>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Why does the knowledge-distillation loss multiply the soft-target KL term by \(\tau^2\)?</p>
  <ul class="opts">
    <li>To force the teacher distribution toward a sharper one-hot hard label</li>
    <li>To prevent float16 overflow when vocabulary size exceeds \(10^5\) tokens</li>
    <li>To scale the learning rate on the student's final head by \(2\times\)</li>
    <li data-ok>To offset \(1/\tau^2\) KL gradient shrinkage so soft and hard losses balance</li>
  </ul>
  <p class="why">
    Dividing logits by \(\tau\) scales softmax derivatives by \(1/\tau\) and the KL gradient with respect to student logits by \(1/\tau^2\). Multiplying the KL term by \(\tau^2\) keeps the relative weighting \(\alpha\) stable across temperatures.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">You want to distill a teacher from family A (150k vocabulary) into a student from family B (50k vocabulary). What is the most practical track?</p>
  <ul class="opts">
    <li data-ok>Use sequence-level response distillation via SFT on curated teacher output text</li>
    <li>Compute token-level KL directly by truncating the teacher's extra 100k logits</li>
    <li>Overwrite the student's tokenizer with the teacher's while keeping old embeddings</li>
    <li>Skip distillation altogether because cross-family transfer requires pretraining from scratch</li>
  </ul>
  <p class="why">
    Token-level KL requires aligned token IDs at every step, and swapping tokenizers breaks pretrained embeddings. Sequence-level response distillation operates purely in text space, making data quality and filtering the main lever.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Why do generative LLM distillation methods (such as MiniLLM) often prefer reverse KL \(D_{\mathrm{KL}}(p_S \| p_T)\) over classic forward KL \(D_{\mathrm{KL}}(p_T \| p_S)\)?</p>
  <ul class="opts">
    <li>Reverse KL requires only hard text outputs and never needs teacher logits</li>
    <li>Reverse KL forces a small student to cover every rare teacher phrasing</li>
    <li data-ok>Reverse KL is mode-seeking, focusing a small student on crisp teacher modes</li>
    <li>Reverse KL removes the need for a hard-label control run during evaluation</li>
  </ul>
  <p class="why">
    Forward KL is mean-seeking and forces a small student to spread probability thin across all teacher modes; reverse KL heavily penalizes generating text the teacher deems unlikely, producing crisper, more focused generations.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">You want to save full-vocabulary fp16 teacher logits (2 bytes/value) for 500,000 tokens from a model with vocabulary size \(V = 128{,}000\). Roughly how much disk space is required?</p>
  <ul class="opts">
    <li>12.8 GB</li>
    <li data-ok>128 GB</li>
    <li>64 GB</li>
    <li>1.28 TB</li>
  </ul>
  <p class="why">
    Each token stores \(128{,}000 \times 2 = 256{,}000\text{ B}\). Multiplying by \(500{,}000\) tokens gives \(1.28 \times 10^{11}\text{ B} = 128\text{ GB}\) — which is why production pipelines save only top-\(k\) logits.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">You start with \(P = 1{,}500\) prompts, sample \(k = 4\) teacher answers per prompt, keep \(\rho_{\text{dedup}} = 0.80\) after deduplication, and keep \(\rho_{\text{filter}} = 0.75\) after rule filtering. How many trainable examples survive — and how many raw responses did the teacher generate?</p>
  <ul class="opts">
    <li>3,600 trainable (3,600 raw generated)</li>
    <li>4,800 trainable (6,000 raw generated)</li>
    <li>4,500 trainable (6,000 raw generated)</li>
    <li data-ok>3,600 trainable (6,000 raw generated)</li>
  </ul>
  <p class="why">
    The teacher must generate all \(1{,}500 \times 4 = 6{,}000\) raw samples up front before cleaning. Deduplication leaves \(6{,}000 \times 0.80 = 4{,}800\), and rule filtering leaves \(4{,}800 \times 0.75 = 3{,}600\) trainable examples.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">Two models score around \(\bar p = 0.50\) on independent test sets. Using \(n \approx 16\,\bar p(1-\bar p)/\delta^2\), roughly how many test items per group are needed to detect a 5-percentage-point (\(\delta = 0.05\)) gain at 80% power?</p>
  <ul class="opts">
    <li data-ok>1,600</li>
    <li>400</li>
    <li>800</li>
    <li>3,200</li>
  </ul>
  <p class="why">
    Plug directly in: \(n \approx 16 \times 0.50 \times 0.50 / 0.05^2 = 4.0 / 0.0025 = 1{,}600\) items per group. On only 200 items, a 5-point difference is indistinguishable from random sampling noise.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">In passive reference-based distillation forensics, why do investigators measure \(\Delta(y) = \log p_{\text{student}}(y) - \log p_{\text{base}}(y)\) rather than raw \(\log p_{\text{student}}(y)\) alone?</p>
  <ul class="opts">
    <li>Raw log-probabilities are always positive and cannot compare checkpoints</li>
    <li data-ok>Subtracting the base checkpoint cancels fluency and isolates what was distilled</li>
    <li>Subtracting the base checkpoint directly reveals secret Chain &amp; Hash keys</li>
    <li>Raw log-probabilities only work when teacher and student share vocabularies</li>
  </ul>
  <p class="why">
    Every fluent language model assigns high probability to clean English prose. Subtracting \(\log p_{\text{base}}(y)\) removes shared pretraining fluency so any selective jump on one specific teacher's phrasing stands out clearly.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 8</div>
  <p class="q">In Cloud et al.'s "haunted numbers" subliminal-learning experiment, what condition enabled a student trained only on scrubbed digit sequences to inherit the teacher's hidden preference — and what control made it disappear?</p>
  <ul class="opts">
    <li>Matching sampling temperature \(\tau = 4\); lowering \(\tau\) to 1 eliminated the hidden trait</li>
    <li>Saving full-vocab fp32 logits; truncating to top-50 logits erased the hidden trait</li>
    <li data-ok>Sharing the exact same base initialization; switching to a different base family erased it</li>
    <li>Using a 100k-example dataset; shrinking the dataset below 5,000 examples erased it</li>
  </ul>
  <p class="why">
    When teacher and student share the same base weights \(\theta_0\), matching microscopic ripples in the teacher's digit distribution pulls the student along the same weight-space direction \(\Delta\theta_{\text{teacher}}\). Initializing the student from a different base family breaks that shared geometry and makes the subliminal transfer vanish.
  </p>
</div>
`

});