/* content-en/16-distillation.js — Module 16: The Full Spectrum of Distillation */

COURSE.registerEn({

  id: "m16",

  title: "Distillation",

  tags: ["Advanced", "Training", "Practical"],

  body: String.raw`
<p class="lead">
  You already know how to fine-tune, align, and quantize. But there is a more fundamental question:
  <strong>can you teach a small model to behave like a large one?</strong>
  This lecture splits "distillation" into four separately implementable tracks, gives the math, worked hand calculations, and practical recipes,
  plus one red line many people miss — <em>whose data you distill from may violate whose terms of service</em>.
</p>

<h3>1. First, an engineering question: why distill at all?</h3>
<p>
  Distillation is not about making formulas look pretty; it is about turning <strong>a teacher model that is too slow, too expensive, or impossible to ship inside your product</strong> into a smaller student model.
  First confirm whether your bottleneck is latency, VRAM, privacy, or offline deployment. If you just want better answers, fix your data and evaluation set first — distillation is usually not step one.
  <strong>Real-world cases</strong>: Google distilled <strong>Gemma 2 9B</strong> from its 27B teacher so a 9B model could beat much larger purely pretrained peers; in 2025, <strong>DeepSeek-R1-Distill-Qwen-7B</strong> used sequence-level distillation on 800k reasoning traces from a 671B teacher, enabling a 7B model that fits on a single consumer GPU to beat far larger non-distilled models on AIME math.
</p>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Look at outputs first, then logits</h4>
  <p>
    A teacher model gives you more than just the "correct answer" — it also shows relative preferences among candidate answers. Below, we first look at that information through a few concrete probability distributions; the temperature, KL, and logits derivations right after explain "how the student keeps those preferences."
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Entry point for beginners</h4>
  <p>
    <strong>One-sentence analogy</strong>: in class, a teacher doesn't just say "the answer is B" — they also say "A is the closest distractor, and C is completely off."
    That second sentence carries a lot of information. <strong>Distillation means having the student model learn the teacher's "full judgment," not just the final answer.</strong><br />
    <strong>Intuition to build in this lecture</strong>: distillation = supervised learning using the teacher's outputs as labels + a bit of special loss design;
    it compresses <em>model size</em>, which is separate from quantization (compressing precision) and pruning (compressing structure).<br />
    <strong>By the end, you can answer</strong>: why do soft labels carry more information than hard labels? When does distillation fail? Why isn't a bigger teacher always better?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    You trained (or fine-tuned) a solid large model, but your deployment target only has 8 GB of VRAM and inference cost has to drop by 10x.
    You have three routes: <strong>quantization</strong> (squashing weights down to 4-bit), <strong>pruning</strong> (removing part of the structure),
    and <strong>distillation</strong> (training a small model to imitate the large one).
  </p>
  <p>
    Modules 08 and 14 covered the first two; this lecture covers the third.
    The key difference is: <em>quantization and pruning don't change "what the model learned," whereas distillation trains a brand-new model</em> —
    so it can cross architectures, cross scales, and even cross modalities, at the cost of having to train again from scratch or from a smaller base.
  </p>
</section>

<h3>2. The "dark knowledge" inside soft labels</h3>
<p class="bridge">
  <strong>From the previous section</strong>: we settled the question of "whether to distill at all."
  <strong>What this section adds</strong>: what extra information is actually sitting inside the teacher's full probability distribution compared to a hard label.
  <strong>How to read it</strong>: follow that \(z=[3.0,1.0,0.5]\) example across two temperatures, and "dark knowledge" becomes concrete right away.
</p>
<p>
  Suppose there are three classes and the ground truth is class 1. The hard label looks like this: \([1, 0, 0]\).
  But a well-trained teacher model might output \( [0.82, 0.11, 0.07] \) —
  which tells you: <strong>class 2 and class 3 are not equally wrong; class 2 is much closer.</strong>
</p>
<p>In their 2015 paper "Distilling the Knowledge in a Neural Network," Hinton et al. called this "dark knowledge":
  the inter-class similarity structure learned by the teacher is completely lost in hard labels, yet preserved in the probability distribution.</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Temperature and the distillation loss</h4>
  <p>First, "soften" the teacher's distribution with temperature \(T\) (\(T>1\) flattens the distribution so dark knowledge is easier to see):</p>
  \[ p_i^{(T)} = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)} \]
  <p>Then train the student to learn from both the teacher's soft distribution and the true hard label:</p>
  \[ \mathcal{L}_{\text{KD}} = \alpha\,\mathrm{CE}\big(y,\; p_S\big) \;+\; (1-\alpha)\, T^2\, D_{\mathrm{KL}}\big(p_T^{(T)} \,\|\, p_S^{(T)}\big) \]
  <p>
    Three things to unpack: <strong>(1)</strong> \(T^2\) is gradient-scale compensation — temperature scaling shrinks softmax gradients by \(1/T^2\),
    so multiplying it back keeps both terms at comparable magnitude; <strong>(2)</strong> \(\alpha\) balances "learning the ground truth" against "learning the teacher,"
    typically 0.1–0.5; <strong>(3)</strong> when \(T=1\), it reduces to plain distribution matching.
  </p>
</section>

<h4>1.1 Hand calculation: how much extra information does a soft label carry?</h4>
<p>Suppose the teacher outputs logits \(z = [3.0,\ 1.0,\ 0.5]\) on an example. Look at two temperatures:</p>
<table class="tbl small">
  <thead><tr><th>Temperature</th><th>Calculation</th><th>Resulting distribution</th><th>Compared to hard label</th></tr></thead>
  <tbody>
    <tr><td>\(T = 1\)</td><td>\(e^{3}, e^{1}, e^{0.5} = 20.09,\ 2.72,\ 1.65\), sum 24.45</td><td>[0.822, 0.111, 0.067]</td><td>Already shows "class 2 is closer than class 3" compared to [1,0,0]</td></tr>
    <tr><td>\(T = 4\)</td><td>\(z/4 = [0.75, 0.25, 0.125]\), after \(e\): 2.117, 1.284, 1.133, sum 4.534</td><td>[0.467, 0.283, 0.250]</td><td>Dark knowledge is amplified: all three classes get meaningful probability mass</td></tr>
  </tbody>
</table>
<p>
  Note that higher \(T\) is not always better: as \(T \to \infty\), the distribution goes uniform, and the student only learns "nothing is certain."
  In practice, \(T = 2\text{–}10\), tuned on a small validation set.
</p>

<div class="acc" data-t="Deep dive: why the high-temperature limit becomes logits MSE (full derivation + numerical demo)" data-badge="Advanced">
  <div class="acc-body">
    <p>
      <strong>Take a task like crossfade as an example: you don't need this derivation right now — but once you see it, you'll know which tuning rule to trust later.</strong>
      All you need to carry away are two sentences: temperature shrinks gradients by \(1/T^2\), which is why the loss multiplies back by \(T^2\);
      when \(T\) gets too large, soft labels go uniform and dark knowledge gets washed out. If you're only doing response distillation (calling an API to generate data),
      just remember to start at \(T = 2\)–\(10\), pick with a validation set, and you can skip the 20 lines of math below.
      Deployment angle: high-temperature distillation doesn't change deployed weight GB, decode tok/s, or per-query cost —
      it only changes how much signal each training token carries; picking the wrong \(T\) costs you an extra training run, not slower serving.
      When it's not worth it: when you can't even measure a 5-percentage-point difference (Section 8), no temperature will save your evaluation.
    </p>
<section class="blk blk-m">
  <h4><span class="ic">✎</span>Scratchpad derivation: why the high-temperature limit becomes Logits MSE</h4>
  <p><strong>Set notation first:</strong> knowledge distillation trains student model \(S\) to match teacher model \(T\)'s output distribution; teacher and student logits are \(z^T, z^S\), with \(K\) classes. Temperature Softmax is</p>
  \[ p_i(z;\tau)=\frac{\exp(z_i/\tau)}{\sum_{j=1}^{K}\exp(z_j/\tau)} \]
  <p>Let \(\bar z=K^{-1}\sum_j z_j\), and write \(\epsilon=1/\tau\). Taylor scratchpad:</p>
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

<h3>3. Four tracks for language models</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you know soft labels carry "dark knowledge" and what temperature is tuning.
  <strong>What this section adds</strong>: turning that idea into four concrete tracks you can implement on language models.
  <strong>How to read it</strong>: separate the four tracks by "what the student gets to see" — output text, distributions, hidden layers, or its own generations — then read what each one costs.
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
  <dt>Token-level distillation</dt><dd>Highest information density, but requires teacher and student to share a vocabulary. Cross-family distillation usually needs vocabulary alignment first or falls back to response distillation.</dd>
  <dt>Online distillation</dt><dd>Key paper is GKD (On-Policy Distillation of Language Models, ICLR 2024, arXiv:2306.13649):
    let the student sample its own outputs, then have the teacher score and correct those <em>student-generated</em> outputs. It addresses both exposure bias and train/inference distribution mismatch.</dd>
</dl>

<h3>4. When distillation works, and when it's wasted effort</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you know what each of the four tracks lets the student see.
  <strong>What this section adds</strong>: telling apart when distillation actually pays off and when it's a waste of compute.
  <strong>How to read it</strong>: that "Helps / Hurts" comparison table is all you need; this section can save you an entire pointless training run.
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
    <tr><td>Quantization (Module 08)</td><td>Numerical precision (bytes per parameter)</td><td>Usually no</td><td>Accuracy drop, needs calibration data</td></tr>
    <tr><td>Pruning / sparsity (Module 14)</td><td>Structure (parameter count, active channels)</td><td>Usually fine-tuning to recover</td><td>Often doesn't give real speedup on general hardware</td></tr>
    <tr><td><strong>Distillation (this lecture)</strong></td><td>Model scale and architecture</td><td><strong>Yes — full retraining</strong></td><td>High engineering effort; needs data generation budget</td></tr>
  </tbody>
</table>
<p>All three can stack: <strong>first generate data from a teacher to distill a 1B student → then QLoRA fine-tune → finally deploy in 4-bit quantization</strong>.
This is currently the most common three-stage pipeline for fitting "large-model capability" onto consumer hardware.</p>

<h3>6. Practical recipe</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you know when distillation works and when it doesn't.
  <strong>What this section adds</strong>: turning those conditions into a fill-in-the-blanks recipe you can run.
  <strong>How to read it</strong>: this is a checklist. Decide first whether you want "same capability at smaller size" or "stronger at the same size," then pick the knobs below.
</p>
<ol>
  <li><strong>Set the goal first</strong>: do you want "same capability in a smaller model" or "stronger at the same size"? The former is distillation; for the latter, continue pretraining or swap to a better base model.</li>
  <li><strong>Generate data</strong>: sample the teacher across the task distribution, starting at a few thousand examples; save both the teacher's answer and (if available) its confidence.
      Deduplicate + rule-filter (format, length, obvious mistakes).</li>
  <li><strong>Pick the loss</strong>: if you have logits, use token-level KL (\(T=2\text{–}4\), \(\alpha \approx 0.3\));
      if not, use response distillation — at that point you're basically doing SFT, and data quality is everything.</li>
  <li><strong>Train</strong>: initializing a same-family student is cheapest; full fine-tuning or LoRA both work; use a slightly lower learning rate than standard SFT (because soft-label signal is denser).</li>
  <li><strong>Evaluate three things</strong>: (1) pass@1 compared to the teacher (how big is the gap); (2) compared to the student trained with "hard-label-only SFT" (did distillation actually add value);
      (3) cost curve (cost per million tokens and latency). <em>The second item is the easiest to skip, yet it is the only proof that distillation helped.</em></li>
</ol>

<h3>7. Data factory: how many examples to generate, and how to filter</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you have the recipe and know which knobs to turn.
  <strong>What this section adds</strong>: the priciest piece of the recipe — where the data comes from, how many examples to make, and how to clean them.
  <strong>How to read it</strong>: keep one line in mind: "the ceiling is set by the data, not the loss function"; the scale estimates that follow double as a budget sheet.
</p>
<p>
  Remember one sentence first: <strong>the ceiling of distillation is set by the data, not the loss function.</strong>
  The loss only decides how closely you approach the teacher; the data decides what the teacher teaches, and whether the teacher's mistakes get blocked.
  People whose first distillation run fails usually didn't miswrite \(T^2\). It's much more common that 80% of the dataset is asking the same question,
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

<h4>6.1 Hand calculation 1: how a 4,896-example distillation set gets built</h4>
<p>
  Setup: \(P = 2000\) distinct prompts, \(k = 4\) samples per prompt; dedup rule is "mark duplicate if 4-gram Jaccard similarity exceeds 0.85";
  length filter keeps only answers between 8 and 512 tokens.
</p>
<ol>
  <li>Raw generated count: \(2000 \times 4 = 8000\) examples.</li>
  <li>After deduplication: measured dedup keep rate \(\rho_{\text{dedup}} = 0.72\), so \(8000 \times 0.72 = 5760\) examples.
      Anything below 0.8 means your prompts are too similar — the right fix is raising \(P\), not \(k\).</li>
  <li>After rule filtering: length and format filter keep rate \(\rho_{\text{filter}} = 0.85\), so \(5760 \times 0.85 = 4896\) examples.</li>
  <li>Training steps: 2 epochs is \(4896 \times 2 = 9792\) sample passes; with a global batch size of 32,
      total steps \(9792 / 32 \approx 306\) steps. That is the entire training load of a proper distillation run.</li>
</ol>
<p>
  So the sensible starting scale for "one distillation run" is <strong>a few thousand examples and a few hundred training steps</strong>.
  Plans that jump straight to 100k examples on day one usually have no evaluation set and are piling on data just to "feel like it got better."
</p>

<h4>6.2 Hand calculation 2: how long does generating this batch take?</h4>
<p>Assuming an average of 350 output tokens per answer and 120 input tokens per prompt:</p>
<table class="tbl small">
  <thead><tr><th>Quantity</th><th>Calculation</th><th>Result</th></tr></thead>
  <tbody>
    <tr><td>Total output tokens</td><td>\(4896 \times 350\)</td><td>1,713,600 tokens (~1.71 M)</td></tr>
    <tr><td>Total input tokens</td><td>\(4896 \times 120\)</td><td>587,520 tokens (~0.59 M)</td></tr>
    <tr><td>Input share of total tokens</td><td>\(0.59 / (0.59 + 1.71)\)</td><td>~26%; input isn't negligible when prompts aren't short</td></tr>
  </tbody>
</table>
<p>The same 1.71 M output tokens across three serving setups differ by an order of magnitude in wall-clock time:</p>
<table class="tbl small">
  <thead><tr><th>Teacher serving mode</th><th>Aggregate throughput</th><th>Wall-clock time</th><th>Notes</th></tr></thead>
  <tbody>
    <tr><td>Sequential one-by-one calls</td><td>45 token/s</td><td>1,713,600 / 45 ≈ 38,080 s ≈ <strong>10.6 hours</strong></td><td>Easiest to underestimate; burns an entire day</td></tr>
    <tr><td>Local batched inference (continuous batching)</td><td>800 token/s</td><td>1,713,600 / 800 ≈ 2,142 s ≈ <strong>36 minutes</strong></td><td>Same GPU; batching squeezes it under an hour</td></tr>
    <tr><td>Swap to a smaller, faster teacher</td><td>2,500 token/s</td><td>1,713,600 / 2,500 ≈ 685 s ≈ <strong>11 minutes</strong></td><td>Teacher quality and throughput must be weighed together</td></tr>
  </tbody>
</table>
<p>
  <strong>Takeaway: the #1 constraint in choosing a teacher is not "who is smartest," it is "can you batch it."</strong>
  If you plan to generate tens of thousands of examples yourself, sequential API calls don't work on time alone;
  conversely, if your endpoint doesn't support batching, your dataset ceiling is locked by wall-clock time —
  at that point, drop \(P\) and build a solid evaluation set instead of forcing volume.
</p>

<h4>6.3 Empirical data-scale table (starting hypotheses, not laws)</h4>
<p>
  Below are common starting scales from community practice (starting hypotheses, not laws; accessed 2026-10-06).
  The right way to use it is to <em>start here, then run a small sweep on your own validation set</em>
  to confirm whether it is enough; don't treat it as a law, and don't mistake round-thousand precision for a theoretical guarantee.
</p>
<table class="tbl small">
  <thead><tr><th>Task shape</th><th>Starting trainable samples</th><th>Prompts × samples/prompt</th><th>Failure to worry about most</th></tr></thead>
  <tbody>
    <tr><td>Format conversion / extraction (answer &lt; 64 tokens)</td><td>2k–5k</td><td>\(P = 1000\), \(k = 4\)</td><td>Template repetition; student only recognizes one phrasing</td></tr>
    <tr><td>Single-turn QA / judgment tasks</td><td>5k–20k</td><td>\(P = 2000\)–\(5000\), \(k = 4\)–\(8\)</td><td>Length drift; answers keep getting longer</td></tr>
    <tr><td>Long-form generation (single item &gt; 500 tokens)</td><td>10k+</td><td>\(P = 3000\), \(k = 8\)</td><td>Teacher mistakes get copied wholesale, hard to spot by eye</td></tr>
    <tr><td>Multi-step reasoning / verifiable answers</td><td>20k–100k+</td><td>\(P = 5000\), \(k = 16\)</td><td>Error inheritance; must pair with rule-based verifiers</td></tr>
    <tr><td>Style / tone transfer</td><td>1k–3k</td><td>\(P = 500\), \(k = 2\)</td><td>Copies surface formatting only, no real capability transfer</td></tr>
  </tbody>
</table>

<h4>6.4 Data failure-mode lookup: symptom → cause → one-line check → fix</h4>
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
  <strong>From the previous section</strong>: you already calculated how many examples a distillation run needs.
  <strong>What this section adds</strong>: what format to store that data in — why you can only save the top k logits.
  <strong>How to read it</strong>: walk through the storage math once (full vocabulary vs. top-50 differs by ~3 orders of magnitude); "tail mass" is your gauge for how big k needs to be.
</p>
<p>
  <strong>Token-level distillation is cheap in compute and expensive in storage.</strong>
  You already paid for that teacher forward pass, yet the moment you decide to save the "full distribution at every position" as labels,
  a model with a 150k vocabulary writes 300k bytes for <em>a single token</em>.
  This section works out that bill clearly and gives the standard engineering fix: store only top-k, and quantify the truncation bias.
</p>

<h4>7.1 Hand calculation 3: how big is a 1-million-token dataset?</h4>
<p>Take vocabulary size \(V = 151936\) (typical for a 150k-vocab model) and a dataset of 1 million tokens (~3,000 examples of 350 tokens):</p>
<table class="tbl small">
  <thead><tr><th>Step</th><th>Calculation</th><th>Result</th></tr></thead>
  <tbody>
    <tr><td>Full distribution per token (fp16)</td><td>\(151936 \times 2\) B</td><td>303,872 B ≈ 297 KiB</td></tr>
    <tr><td>Full-vocab storage for 1M tokens</td><td>\(303872 \times 10^{6}\) B</td><td>\(3.04 \times 10^{11}\) B ≈ <strong>304 GB</strong></td></tr>
    <tr><td>Reading sequentially for 2 epochs (at 500 MB/s)</td><td>\(304 \times 2 / 0.5\) s</td><td>1,216 s ≈ 20 minutes of pure IO</td></tr>
    <tr><td>Store only top-50 (int32 index + fp16 logit)</td><td>\(50 \times (4 + 2) = 300\) B</td><td>Only <strong>300 MB</strong> for 1M tokens</td></tr>
    <tr><td>Compression ratio</td><td>\(304\ \text{GB} / 300\ \text{MB}\)</td><td><strong>~1000x</strong></td></tr>
  </tbody>
</table>
<p>
  Remember the number \(297\ \text{KiB}\): it means "a teacher distribution for one token" is three orders of magnitude larger than "one token of text."
  At 10 million tokens, full-vocab storage is in the 3 TB range — training compute isn't what breaks; disk space and dataloader throughput break first.
</p>

<h4>7.2 Storage comparison: how much you save, what you lose</h4>
<table class="tbl small">
  <thead><tr><th>Storage format</th><th>Bytes per token</th><th>Size for 1M tokens</th><th>Information lost</th></tr></thead>
  <tbody>
    <tr><td>Full vocab fp32</td><td>607,744 B (~594 KiB)</td><td>608 GB</td><td>None</td></tr>
    <tr><td>Full vocab fp16</td><td>303,872 B (~297 KiB)</td><td>304 GB</td><td>None, only rounding error</td></tr>
    <tr><td>top-50: int32 index + fp16 logit</td><td>\(50 \times 6 = 300\) B</td><td>300 MB</td><td>Tail probability mass; must monitor</td></tr>
    <tr><td>top-8: same format</td><td>48 B</td><td>48 MB</td><td>Larger tail loss; noticeable bias at high temperature</td></tr>
    <tr><td>argmax only (hard labels)</td><td>4 B</td><td>4 MB</td><td>All dark knowledge; collapses to plain SFT</td></tr>
  </tbody>
</table>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Truncation bias: tail mass m</h4>
  <p>Saving only top-k and renormalizing means you are actually teaching a truncated distribution. The direct measure of this bias is <strong>tail mass</strong>:</p>
  \[ m = 1 - \sum_{i \in \text{top-}k} p_i^{(T)} \]
  <p>
    Hand calculation: at temperature \(T = 4\) and vocab 151,936, if top-50 at some position covers 0.974 of probability mass,
    then \(m = 0.026\), meaning 2.6% of probability mass was dropped and redistributed.
    Rule of thumb: compute \(m\) over 100 positions and take the median — <strong>if the median exceeds 0.05, raise \(k\) or lower \(T\)</strong>.
    Long-tail vocabularies (multilingual, code) will have noticeably larger \(m\) than English-only text.
  </p>
  <p>You can write the same quantity by rank: sort probabilities at that position from largest to smallest, and if you only keep rank 1, the dropped mass is the second expression below — it is the same tail-mass concept defined above, just summed here up through rank 10.\[ p_i(T) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}, \quad m_{\text{tail}}(T) = \sum_{k=2}^{10} p_{(k)}(T) \]</p>
</section>

<h3>9. How to prove distillation worked: evaluation protocol and minimum sample size</h3>
<p>
  Section 3 said "the only proof is a controlled comparison." Here we add two harder constraints: <strong>how big your test set must be</strong>,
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

<h4>8.1 Hand calculation 4: is 200 questions enough?</h4>
<ol>
  <li>Setup: hard-label baseline \(\hat p_A = 0.41\), distilled model \(\hat p_B = 0.46\), test set \(n = 200\) questions.</li>
  <li>Difference \(\delta = 0.05\), mean accuracy \(\bar p = 0.435\).</li>
  <li>Standard error of difference: \(\sqrt{2 \times 0.435 \times 0.565 / 200} = \sqrt{0.002458} \approx 0.0496\), i.e., about <strong>4.96 percentage points</strong>.</li>
  <li>An observed 5-point gain is only <strong>1.0 standard error</strong>, two-sided \(p \approx 0.31\) — <strong>no conclusion can be drawn</strong>.</li>
  <li>To detect 5 percentage points at 80% power: \(n \approx 16 \times 0.2458 / 0.0025 \approx 1573\), or <strong>~1,600 questions per group</strong>.</li>
  <li>Flipped around, what gap can 200 questions actually detect? \(\delta \approx \sqrt{16 \times 0.2458 / 200} \approx 0.140\), meaning anything <strong>below ~14 percentage points is invisible</strong>.</li>
  <li>If you switch to a paired design (same questions, same setup, counting only items where one model is right and the other is wrong), required questions usually drop to the few-hundreds range;
      the trade-off is you must freeze the exact questions and decoding settings and use McNemar's test or bootstrap. See <a href="#m9">Module 09</a> for how.</li>
</ol>
<p>
  <strong>Practical value of this formula</strong>: whenever someone tells you "distillation improved score by 5 points," ask one question first: "how many test items?"
  Five points on 200 items is noise; five points on 1,600 items is evidence.
</p>

<h4>8.2 Evaluation protocol lookup</h4>
<table class="tbl small">
  <thead><tr><th>Item</th><th>Minimum requirement</th><th>What breaks if skipped</th></tr></thead>
  <tbody>
    <tr><td>Test set size</td><td>800–1,600 items, or use a paired test</td><td>A 5-percentage-point difference drowns in noise</td></tr>
    <tr><td>Control group</td><td>Pure hard-label SFT with identical data, steps, and hyperparameters</td><td>Can't separate "distillation worked" from "training another pass worked"</td></tr>
    <tr><td>Primary metric</td><td>pass@1, always reported alongside average output length</td><td>Student can game scores just by writing longer answers</td></tr>
    <tr><td>Efficiency metric</td><td>Tokens spent per correct answer</td><td>Trading 3x cost for 2 points stays invisible in the report</td></tr>
    <tr><td>Diversity metric</td><td>Unique answers out of 8 samples on the same prompt</td><td>Mode collapse goes completely unseen</td></tr>
    <tr><td>Teacher upper bound</td><td>Teacher score on the exact same test set</td><td>You don't know where the ceiling is or how severe error inheritance is</td></tr>
    <tr><td>Contamination check</td><td>Long n-gram overlap between test set and training data</td><td>Gains come from memorization instead of skill; see <a href="#m9">Module 09</a></td></tr>
    <tr><td>Cost</td><td>Tokens per 1,000 requests and end-to-end latency</td><td>You only discover you blew the budget after shipping</td></tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Compliance red lines (read before starting)</h4>
  <ul>
    <li><strong>Training your own model on commercial model outputs may violate their Terms of Service.</strong>
        Major providers commonly ban "using outputs to train competing models" or "bulk scraping for distillation" — violations can get accounts banned outright.</li>
    <li><strong>Check open-source licenses too</strong>: some are Apache 2.0 (permissive), while others carry community licenses with conditions (such as monthly active user caps or usage restrictions).
        Distilled student models often inherit the teacher's license restrictions as well.</li>
    <li><strong>Keep data provenance clean</strong>: if teacher-generated text reproduces copyrighted source material, that liability carries over to your student model.</li>
    <li>See Appendix F for a full "allowed / not allowed / gray area" table.</li>
  </ul>
</section>



<section class="blk blk-eco">
  <h4><span class="ic">◈</span>How to use this in a real project</h4>
  <ul>
    <li><strong>Your use case probably doesn't need distillation.</strong> If you just want a model to output audio analysis conclusions in a fixed format, SFT + LoRA is enough (Module 07).</li>
    <li><strong>Good fits for distillation</strong>: you need a small model running locally/on-device, or you have a strong but expensive teacher whose <em>behavior</em> you want to lock into a smaller model.</li>
    <li><strong>Treat distillation as an experiment</strong>: it comes with a natural control group (hard-label SFT), making it great for research write-ups —
        "on identical data and compute, how much did soft labels beat hard labels on validation" is a clean result.</li>
    <li><strong>Don't use it for regression tasks</strong>: tasks like crossfade predict a continuous scalar,
        where the teacher "soft label" idea doesn't apply; what matters there is feature quality and evaluation protocol (Module 09).</li>
  </ul>
</section>



<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Deployment decision sheet: for an audio modelling task like crossfade, should you use distillation? (a template for future calls)</h4>
  <p>
    <strong>One-line verdict: for most crossfade audio modelling tasks, distillation isn't worth it — finish your evaluation protocol and quantization first for a much higher return.</strong>
    Not because "distillation is bad," but because the output shape of this project gives distillation's main advantage (inter-class structure inside soft labels) almost nowhere to apply.
  </p>
  <table class="tbl small">
    <thead><tr><th>Your problem shape</th><th>What to use</th><th>Why</th></tr></thead>
    <tbody>
      <tr>
        <td>Predicting continuous parameters of a fade curve (crossover point, duration, gain shape)</td>
        <td>Feature engineering + small regression / tree model; see <a href="#m9">Module 09</a></td>
        <td>Output is a continuous scalar with no "inter-class similarity" to learn; the soft-label concept doesn't apply here</td>
      </tr>
      <tr>
        <td>Writing natural-language explanations of audio analysis results</td>
        <td>Response distillation: SFT on synthetic data</td>
        <td>The most mature form of distillation; cost is almost all in teacher generation, works in 30 minutes</td>
      </tr>
      <tr>
        <td>Real-time on-device judgment of whether two audio clips will crossfade cleanly</td>
        <td>DSP rules + thresholds</td>
        <td>Real-time budget is tens of milliseconds; no LLM route fits</td>
      </tr>
      <tr>
        <td>Getting a small model to reproduce a teacher's QA skill and style</td>
        <td>Distillation (token-level or response-level)</td>
        <td>Worth it, as long as you meet Section 8's evaluation bar first — otherwise you can't prove it worked</td>
      </tr>
    </tbody>
  </table>
  <p><strong>Three actions you can take right now:</strong></p>
  <ol>
    <li>Build your validation set past 800 items (or switch to a paired test) so you can measure a 5-point difference — every later experiment depends on this.</li>
    <li>Just want a smaller footprint? Do 4-bit quantization first (<a href="#m8">Module 08</a>) — it's usually enough and needs no retraining;
        when quantization can't fix a "lack of capability," that's when distillation comes in.</li>
    <li>If you do distill, walk through the 30-minute minimal build above and record <code>keep_rate</code>, the A/B delta,
        and tokens per correct answer before deciding whether to scale up.</li>
  </ol>
  <p>
    <strong>When to never use it:</strong> when your test set still can't tell apart a 5-percentage-point difference.
    At that point any distillation gain is unmeasurable, and every hour you spend only produces a "feels better" report —
    which is exactly what <a href="#m9">Module 09</a> stresses: <em>without the ability to evaluate, you have no ability to optimize</em>.
  </p>
</section>

<h3>10. Terms in this lecture</h3>
<ul>
  <li><span class="t" data-tterm="Knowledge distillation" data-d="Training a student model's output distribution to approximate a teacher model, rather than learning only from hard labels.">Knowledge distillation</span>,
      <span class="t" data-tterm="Soft targets" data-d="The full probability distribution produced by a teacher model, capturing inter-class similarities (dark knowledge).">soft targets</span>.</li>
  <li><span class="t" data-tterm="Sequence-level KD" data-d="Using only the teacher's output text as training data; a form of black-box distillation.">Sequence-level distillation</span>,
      <span class="t" data-tterm="On-policy distillation" data-d="Having the student generate outputs and the teacher correct them, reducing train-inference distribution mismatch.">on-policy distillation</span>.</li>
  <li><span class="t" data-tterm="Capacity gap" data-d="When the gap in model capacity between teacher and student is too large, the student cannot imitate effectively.">Capacity gap</span>,
      <span class="t" data-tterm="Mode collapse" data-d="The student learns only part of the teacher's behavior and output diversity drops sharply.">mode collapse</span>.</li>
</ul>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Why do we multiply by \(T^2\) in the distillation loss?</p>
  <ul class="opts">
    <li>To amplify the loss so training finishes faster</li>
    <li data-ok>Because temperature scaling shrinks softmax gradients by \(1/T^2\), so multiplying it back keeps the soft-label and hard-label terms at the same scale</li>
    <li>To make the distribution more uniform</li>
    <li>It's just an empirical trick with no theoretical reason</li>
  </ul>
  <p class="why">
    Taking derivatives confirms it: \(\partial p_i^{(T)}/\partial z_j\) carries a \(1/T\) factor, so the KL gradient with respect to logits scales overall by \(1/T^2\).
    Without compensating for it, higher temperatures shrink the soft-label term's weight in the total gradient, changing what \(\alpha\) actually means.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">You want to distill a model from family A (150k vocabulary) into family B (50k vocabulary). What is the most practical approach?</p>
  <ul class="opts">
    <li>Align the two vocabularies' logits directly and compute KL</li>
    <li data-ok>Fall back to response distillation: run supervised fine-tuning on the teacher's output text (token-level KL requires matching vocabularies)</li>
    <li>Swap the student's vocabulary to the teacher's and keep training</li>
    <li>Distillation is impossible; you have to pretrain from scratch</li>
  </ul>
  <p class="why">
    Token-level distillation requires both distributions at every position to live over the same vocabulary. Across model families you usually only have text in common, so the problem shifts to "synthetic data quality" —
    essentially SFT. Replacing the student's vocabulary breaks its embeddings, throwing away its pretraining.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Which of the following is the single most critical control experiment for proving "distillation actually helped"?</p>
  <ul class="opts">
    <li>The student's training loss before and after distillation</li>
    <li>The parameter ratio between student and teacher</li>
    <li data-ok>On identical data and compute, soft-label training vs. pure hard-label training on the same validation set</li>
    <li>The teacher model's score on public leaderboards</li>
  </ul>
  <p class="why">
    Without that control, you can't separate "distillation worked" from "training another pass helped."
    This matches the model ladder idea in Module 09: <strong>every new method must beat a simpler baseline</strong>.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">You have a 1-million-token corpus and want to save the teacher's full vocabulary distribution at every position in fp16 (vocabulary 151,936). Roughly how much storage is that?</p>
  <ul class="opts">
    <li>About 300 MB</li>
    <li>About 30 GB</li>
    <li data-ok>About 300 GB</li>
    <li>About 3 TB</li>
  </ul>
  <p class="why">
    Each token takes \(151936 \times 2 \approx 297\ \text{KiB}\), which across 1 million tokens comes to roughly 304 GB.
    Keeping only top-50 (int32 index + fp16 logit, 300 B per token) shrinks the same corpus to ~300 MB —
    roughly a 1000x compression. That explains why almost nobody stores full-vocab distributions in practice.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">On a 200-question test set, the distilled group beats the hard-label baseline by 5 percentage points (41% vs. 46%). Using the sample-size estimate from this lecture, what is the best conclusion?</p>
  <ul class="opts">
    <li>Distillation works — write it up and ship it</li>
    <li data-ok>That gap is roughly 1 standard error, so 200 questions can't support a claim; detecting 5 points needs ~1,600 items per group, or a paired test</li>
    <li>Lower the sampling temperature and re-test until the gap widens</li>
    <li>As long as the difference is positive, distillation worked</li>
  </ul>
  <p class="why">
    At a combined accuracy of 0.435, the standard error of the difference is about \(4.96\) percentage points, so an observed 5-point gap is only ~1 standard error
    (two-sided \(p \approx 0.31\)). Repeatedly tweaking temperature or swapping test sets until the result turns significant is classic p-hacking —
    the right fix is enlarging the test set or switching to a paired test.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">Suppose you get a project like crossfade where you predict three continuous parameters of a fade curve, and a teammate suggests token-level distillation from a large model into a small one. What is the best reply?</p>
  <ul class="opts">
    <li>Sure, as long as the teacher is big enough</li>
    <li data-ok>Wrong tool: the outputs are continuous scalars with no inter-class similarity structure to learn; build feature engineering and an evaluation protocol first, and quantize first if you only want a smaller model</li>
    <li>Train a process reward model first, then distill</li>
    <li>Token-level distillation always improves regression accuracy</li>
  </ul>
  <p class="why">
    Soft labels get their value from inter-class structure like "the teacher thinks class 2 is closer than class 3," which regression outputs don't have.
    Cross-check Section 8: if you can't even measure a 5-point gap, no new method can be proven to work;
    and if size is your only goal, 4-bit quantization is far cheaper than retraining a student.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">With \(P = 2000\) prompts, \(k = 4\) samples per prompt, dedup keep rate 0.72, and rule-filter keep rate 0.85, roughly how many trainable examples remain?</p>
  <ul class="opts">
    <li>8,000 examples</li>
    <li>5,760 examples</li>
    <li data-ok>4,896 examples</li>
    <li>6,800 examples</li>
  </ul>
  <p class="why">
    \(2000 \times 4 = 8000\), after dedup \(8000 \times 0.72 = 5760\), after filtering \(5760 \times 0.85 = 4896\).
    Both intermediate values are common traps: counting only dedup overestimates data volume, and counting only filtering underestimates cleaning losses.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 8</div>
  <p class="q">As distillation temperature \(T\) goes toward infinity, what happens to the teacher's soft targets and distillation loss?</p>
  <ul class="opts">
    <li>Soft targets become sharper so the student only learns argmax, collapsing to hard-label training</li>
    <li>Soft targets stay unchanged, only training gets slower and needs more epochs</li>
    <li data-ok>All three class probabilities approach uniform, the leading KL loss term becomes centered-logits MSE times \(1/(2T^2)\), and you must multiply back by \(T^2\) or soft-label gradients vanish</li>
    <li>KL divergence becomes 0, automatically disabling the distillation loss and leaving only hard labels</li>
  </ul>
  <p class="why">
    As \(T\to\infty\), \(e^{z_i/T}\to1\) and the distribution approaches uniform (shown in the third row of the \(z=[2,1,0]\) hand calculation inside Section 1's collapsible block).
    From the derivation in that same block, the leading KL term is centered-logits MSE times \(1/(2T^2)\) —
    which is where the \(T^2\) factor in the loss comes from, and why you can't crank \(T\) arbitrarily high: too large and dark knowledge gets drowned in a uniform distribution.
  </p>
</div>

<div class="acc" data-t="Deep dive: forward KL vs. reverse KL (why some distillation is more 'conservative')" data-badge="Advanced">
  <div class="acc-body">
    <p>Both directions appear in the distillation literature, and they behave very differently:</p>
    <table class="tbl small">
      <thead><tr><th>Loss</th><th>Other name</th><th>Behavior</th><th>Best used for</th></tr></thead>
      <tbody>
        <tr><td>\(D_{\mathrm{KL}}(p_T \| p_S)\)</td><td>Forward / mean-seeking</td>
            <td>Student must cover all high-probability regions of the teacher → outputs become more "averaged" and smoother</td><td>Classic KD (Hinton 2015)</td></tr>
        <tr><td>\(D_{\mathrm{KL}}(p_S \| p_T)\)</td><td>Reverse / mode-seeking</td>
            <td>Student locks onto a few high-probability modes of the teacher → sharper, though it can lose diversity</td><td>Generative distillation (MiniLLM-style work)</td></tr>
      </tbody>
    </table>
    <p>
      Intuition: forward KL heavily penalizes "teacher has probability, student puts 0" (\(p_T \log(p_T/p_S) \to \infty\)),
      so the student is afraid to miss any mode; reverse KL heavily penalizes "student has probability, teacher puts 0," so the student tightens around a few teacher peaks.
    </p>
    <p>
      One often-overlooked use case: <strong>draft models for speculative decoding</strong> (Module 08) are frequently distilled from the target model —
      a draft model has to match the target model's "style" to get a high acceptance rate, and distillation is how you align the two distributions.
    </p>
  </div>
</div>
`

});