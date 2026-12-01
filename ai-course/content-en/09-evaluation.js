/* content-en/09-evaluation.js — Module 09: Evaluation & Research Methods */

COURSE.registerEn({

  id: "m9",

  title: "Evaluation & Research Method",

  tags: ["Core", "Statistics", "Essential"],

  body: String.raw`
<p class="lead">
  This is the single most important module in the entire course. Once you finish it, whenever you build a project like crossfade modelling, you will know how to turn "a working demo" into "defensible research."
  There is only one core question: <strong>is the gain you observed a genuine signal, or just noise and shortcuts?</strong>
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Entry point for beginners</h4>
  <p>
    <strong>Core objective</strong>: model evaluation separates <em>genuine generalization</em> on unseen data (<strong>out-of-distribution</strong> or held-out samples) from <em>illusory gains</em> caused by train/test data leakage or overfitting.<br />
    <strong>Core methodology</strong>: every reported metric improvement must pass three checks — leak-free grouped splitting (keeping all samples from the same entity/artist in one split), uncertainty quantification (confidence intervals via <strong>bootstrap</strong> resampling), and statistical significance testing (<strong>permutation tests</strong>, which shuffle labels to verify gains exceed random chance).<br />
    <strong>By the end, you can answer</strong>: why must you group by artist? What is a permutation test, and why does it catch fake signals?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    You trained a model on 250 labeled examples, and validation RMSE dropped from 2.4 s to 1.9 s. Does that count as a success?
    Before answering, ask three questions first: <em>how was the validation set split? Do tracks from the same artist appear on both sides? And if you shuffle the labels at random and retrain, can you get a similar "improvement"?</em>
  </p>
</section>

<h3>1. Three evaluation layers — none can be skipped</h3>
<table class="tbl">
  <thead><tr><th>Layer</th><th>Metrics</th><th>What it answers</th><th>What it cannot answer</th></tr></thead>
  <tbody>
    <tr><td>Training metrics</td><td>loss, perplexity, gradient norm</td><td>Whether optimization is progressing normally</td><td>Whether task performance is actually good</td></tr>
    <tr><td>Task metrics</td><td>Accuracy, F1, RMSE, BLEU, MUSHRA</td><td>Performance on a fixed held-out benchmark</td><td>Whether it generalizes to real-world inputs</td></tr>
    <tr><td>Human / domain evaluation</td><td>Double-blind listening tests, expert review</td><td>Whether it delivers real practical value</td><td>Expensive to run, high variance</td></tr>
  </tbody>
</table>
<p><strong>Lower loss ≠ better task performance.</strong> On tasks like audio crossfading this is glaringly obvious: shaving 0.3 seconds off transition-duration RMSE
might be completely inaudible to human ears. That is why Checkpoints 4 and 6 require aligning objective metrics against blind listening tests.</p>

<h3>2. Generalization: Why you must group by "artist"</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you already saw how staring at a single headline number misses half the story.
  <strong>What this section adds</strong>: how to split your data — grouping by real-world entity rather than shuffling rows blindly.
  <strong>How to read it</strong>: nail down one single point: the moment an artist seen during training turns up in your test set, your test score stops being trustworthy.
</p>
<p>
  <strong>Bottom line first</strong>: when data is scarce, more complex models are more eager to mistake random noise for patterns, so simpler models end up winning —
  just hold onto "on small data, simple models often win" plus the artist-grouping example below; save the bias-variance formula and ridge closed-form derivation for a second pass.
</p>
<div class="acc" data-t="Optional · Pass 2: Bias-variance decomposition and ridge regression closed-form solution" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Bias-variance decomposition and regularization</h4>
  <p>Expected generalization error decomposes into three pieces:</p>
  \[ \mathbb{E}\big[(y - \hat f(x))^2\big] = \underbrace{\text{noise}}_{\sigma^2} + \underbrace{\big(\mathbb{E}[\hat f] - f\big)^2}_{\text{bias}^2} + \underbrace{\mathrm{Var}(\hat f)}_{\text{variance}} \]
  <p>The closed-form solution of ridge regression shows directly how regularization trades away variance:</p>
  \[ \hat w = (X^\top X + \lambda I)^{-1} X^\top y \]
  <p>
    Larger \(\lambda\) → lower variance, higher bias. That is the mathematical reason why "simple models often win on small data":
    when \(N\) is small and \(d\) isn't tiny, the variance term dominates, so extra model capacity makes things worse.
  </p>
</section>
  </div>
</div>
<p>
  A sneakier trap is <strong>group leakage</strong>. In music datasets, songs by the same artist share recording gear, mastering chains, and arrangement habits.
  With a random split, tracks by the exact same artist land in both training and validation sets, so a model can game the score just by memorizing "this artist's transitions usually last 8 seconds" —
  a textbook <span class="t" data-tterm="Clever Hans effect" data-d="The model exploits a spurious shortcut in the data (unrelated to the true mechanism) while evaluation metrics still look great.">Clever Hans effect</span>.
  The right fix: <strong>grouped splitting by artist/album (grouped split)</strong>, guaranteeing every sample from a given artist lands strictly on one side.
</p>

<h3>3. The model ladder: An executable version of Occam's razor</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you now know how to split data fairly.
  <strong>What this section adds</strong>: instead of comparing just two models, line up a ladder from dead-simple to complex.
  <strong>How to read it</strong>: this is the #1 habit to take away from this module — every fancy new method has to beat a dumber baseline first, or it doesn't count.
</p>
<table class="tbl small">
  <thead><tr><th>Level</th><th>Model</th><th>Parameter scale</th><th>Role</th></tr></thead>
  <tbody>
    <tr><td>Level 0</td><td>Heuristic rule (e.g., |ΔBPM| ≤ 0.05 → 8 s, else 3 s)</td><td>0</td><td>Mandatory floor: every learned model must beat this first</td></tr>
    <tr><td>Level 1</td><td>Ridge regression \( \hat T = w^\top x + b\)</td><td>\(d+1\)</td><td>Linear baseline, interpretable, closed-form solution</td></tr>
    <tr><td>Level 2</td><td>Kernel ridge regression / shallow random forest</td><td>\(O(N)\)</td><td>Tests whether genuine nonlinearity actually exists</td></tr>
    <tr><td>Level 3</td><td>Tiny MLP (e.g., 4→8→1) + dropout</td><td>Dozens</td><td>Tests whether extra neural capacity buys anything further</td></tr>
  </tbody>
</table>
<p>
  <strong>The criterion is not "Level 3 wins," but "does each rung clear the previous rung by more than noise?"</strong>
  If Level 3 beats Level 1 by just 2% with a permutation-test p-value of 0.4, the right scientific conclusion is:
  <em>at this dataset size, nonlinear models yield no detectable gain</em> — and that is a completely valid, publishable research finding.
</p>

<h4>3.1 How small a difference can your sample size actually detect?</h4>
<p>
  This is a calculation you <strong>must do before running experiments</strong>, or you risk spending two weeks chasing an effect too small for your dataset to ever see. Start with the most basic formula:
</p>
\[ \mathrm{SE} = \frac{\sigma}{\sqrt{N}} \]
<p>
  Suppose transition duration has standard deviation \(\sigma \approx 2.4\) s and sample size \(N = 250\); then the standard error of the mean is
  \(\mathrm{SE} = 2.4/\sqrt{250} \approx 0.15\) s.
  That means: <strong>a single model's average RMSE already carries roughly ±0.15 s of random sampling wobble all by itself</strong>.
</p>
<table class="tbl small">
  <thead><tr><th>Observed improvement</th><th>How many SEs</th><th>Rough verdict</th></tr></thead>
  <tbody>
    <tr><td>0.05 s</td><td>0.3 SE</td><td>Purely inside noise — do not claim a win</td></tr>
    <tr><td>0.15 s</td><td>1 SE</td><td>Very likely just luck (p ≈ 0.32)</td></tr>
    <tr><td>0.30 s</td><td>2 SE</td><td>Borderline significant (p ≈ 0.05), confirm via permutation test</td></tr>
    <tr><td>0.50 s</td><td>3.3 SE</td><td>Credible signal (p ≈ 0.001)</td></tr>
  </tbody>
</table>
<p>
  <strong>Two important refinements:</strong> (1) comparing two models is a <em>paired</em> comparison (both models evaluated on the exact same examples),
  so you should use the standard deviation of per-sample error differences, which is usually tighter than the unpaired estimate above and easier to reach significance;
  (2) cross-validation folds are <strong>not independent</strong>, so never treat 5 fold scores as 5 independent draws in a naive t-test —
  which is the exact reason we use permutation testing in the next section.
</p>
<p><em>Actionable takeaway: at typical dataset sizes for tasks like crossfade modelling, you can reliably detect differences of "0.3 s or larger." So don't spend days tuning hyperparameters trying to force Level 3 ahead by 0.05 s —
stating your minimum detectable effect size up front makes your report rock-solid.</em></p>

<h4>3.2 How to run grouped cross-validation properly</h4>
<ol>
  <li><strong>Pick the grouping key first</strong>: use "artist" for audio tasks; if album metadata is available, grouping by artist still covers albums and prevents shared mastering signatures from leaking across splits.</li>
  <li><strong>Use GroupKFold instead of KFold</strong>: the former guarantees every group lands strictly in train or strictly in validation on each fold.</li>
  <li><strong>Fit scalers/encoders on the training fold only</strong>: normalizing the full dataset before splitting is the most common — and sneakiest — form of data leakage.</li>
  <li><strong>Report per-fold scores and spread</strong>: write "RMSE = 1.92 ± 0.31 (5-fold, grouped by artist)"
      rather than a lone "1.92." The spread itself carries information — one unusually bad fold often points straight to an outlier artist in that split.</li>
  <li><strong>Keep a final untouched holdout set</strong>: if you repeatedly pick architectures and hyperparameters using CV scores, CV itself gets overfit.
      Done properly, lock away 20% of artists as a final holdout group and touch it only once at the very end.</li>
</ol>

<h3>4. Permutation testing: A universal detector for "fake signals"</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you have your model ladder and a leak-free split.
  <strong>What this section adds</strong>: telling whether "that tiny gain" is genuine signal or lucky alignment.
  <strong>How to read it</strong>: learn the procedure first — shuffle the labels and rerun hundreds of times to see where your real score ranks; leave formula nuances for pass two.
</p>

<h4>4.1 Three prerequisites — miss one and the test breaks</h4>
<ol>
  <li><strong>Exchangeability</strong>: under the null hypothesis (features carry zero information about labels), label order can be permuted freely.
      For artist-grouped data, shuffle labels across samples while rerunning the <em>exact same</em> grouped CV pipeline —
      otherwise you are testing a different procedure.</li>
  <li><strong>Lock the test statistic in advance</strong>: decide which metric (say, RMSE) and which CV split you are judging before looking at results.
      Swapping metrics after seeing the numbers is textbook p-hacking.</li>
  <li><strong>Number of permutations sets p-value resolution</strong>: the smallest nonzero \(p\) is \(1/(B+1)\).
      At \(B = 500\) that is ~0.002; at \(B = 10\,000\) it is ~\(10^{-4}\).
      Reporting p &lt; 0.002 (B=500) is far more honest than writing "p = 0.000" — zero is impossible with a finite number of shuffles.</li>
</ol>
<p>
  One detail people often overlook: the permutation null distribution <strong>is itself a direct ruler of your noise floor</strong>.
  Plot your real score as a vertical line next to the histogram of shuffled scores, and anyone can see at a glance how big your gain is relative to random noise — that single chart persuades readers better than any p-value alone.
</p>

<h4>4.2 Effect size and multiple comparisons</h4>
<p>
  A p-value only answers "is there a signal?" — never "how big is it?" Always report an effect size alongside it:
  standard choices are Cohen's d (mean difference divided by pooled standard deviation) or Cliff's delta, which is much more robust on skewed data.
  Standard rules of thumb: 0.2 is small, 0.5 is medium, 0.8 is large.
</p>
<p>
  <strong>Multiple comparisons</strong>: if you test 5 candidate models and compute a separate p-value for each, the chance of getting "at least one false positive at 0.05" jumps to roughly 23%. Three honest ways to handle it:
</p>
<ul>
  <li><strong>Bonferroni</strong>: divide your threshold by the number of tests (5 tests → threshold 0.01). Most conservative.</li>
  <li><strong>Benjamini–Hochberg (FDR)</strong>: controls the false discovery rate with higher statistical power; great when testing many candidates.</li>
  <li><strong>Pre-commit before testing</strong>: test only the single comparison you declared ahead of time. Simplest and cleanest of all.</li>
</ul>

<h4>4.3 "Effective degrees of freedom" in ridge regression: A regularization metric you can cite</h4>
<p>
  <strong>Bottom line first</strong>: the stronger the regularization, the fewer degrees of freedom the model actually uses —
  squeezing smoothly from the full feature count down toward 0. Keep that one sentence in mind; save the singular-value sum below for pass two.
</p>
<div class="acc" data-t="Optional · Pass 2: SVD sum formula for effective degrees of freedom in ridge regression" data-badge="Optional">
  <div class="acc-body">
<p>Ridge regression's solution \(\hat w = (X^\top X + \lambda I)^{-1}X^\top y\) looks like a plain linear model, so how many "degrees of freedom" does it actually spend? Exactly</p>
\[ \mathrm{df}(\lambda) = \sum_{j} \frac{\sigma_j^2}{\sigma_j^2 + \lambda} \]
<p>
  where \(\sigma_j\) are the singular values of the design matrix \(X\). Notice the clean limits: at \(\lambda = 0\) it equals feature count \(d\);
  as \(\lambda \to \infty\) it shrinks to 0. <strong>"Model complexity" stops being hand-wavy talk
  and becomes an exact number you can compute</strong> — report it alongside \(R^2\) and RMSE, and you can explain cleanly why adding nonlinear features didn't actually expand effective capacity.
</p>
  </div>
</div>
<p>Sturm (2014) laid out a three-step recipe that is dead simple yet rarely carried out properly:</p>
<ol>
  <li>Train and evaluate on the real labels to get \(E_{\text{real}}\) (for instance, RMSE).</li>
  <li><em>Randomly shuffle</em> the labels, retrain and re-evaluate from scratch to get \(E_{\text{perm}}\). Repeat several hundred times.</li>
  <li>Place \(E_{\text{real}}\) against the empirical distribution \(\{E_{\text{perm}}\}\) and compute
      \( p = \dfrac{\#\{E_{\text{perm}} \le E_{\text{real}}\} + 1}{B + 1} \).</li>
</ol>
<p>
  Plain-English meaning: <em>if features and labels had zero real relationship, how often would pure luck produce a score at least this good?</em>
  If \(p\) isn't small, your model may just be fitting noise — no matter how pretty your cross-validated RMSE looks.
</p>
<p>
  <strong>Bottom line first</strong>: 250 examples cannot support a large model — plug 250 into classic learning-theory bounds,
  and they cannot even certify a 1-parameter model. Just keep the directional takeaway: fewer samples + higher model capacity = shakier generalization;
  in real work you judge generalization via cross-validation and permutation tests, saving the bound derivation for pass two.
</p>
<div class="acc" data-t="Optional · Pass 2: Why VC capacity bounds become vacuous at 250 samples" data-badge="Optional">
  <div class="acc-body">
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Capacity bounds: Why 250 samples cannot certify a large model</h4>
  <p>Take Vapnik's generalization bound (0-1 loss at confidence \(1-\eta\)):</p>
  \[ R(f) \;\le\; R_{\text{emp}}(f) + \sqrt{\frac{h\big(\ln(2N/h)+1\big) - \ln(\eta/4)}{N}} \]
  <p>Plug in \(N = 250\), \(\eta = 0.05\), and ask for a generalization gap under 0.20:</p>
  \[ \sqrt{\frac{h(\ln(500/h)+1) + 4.38}{250}} < 0.20
     \;\Longrightarrow\; h\big(\ln(500/h)+1\big) < 5.62 \]
  <p>
    Try \(h = 1\): the left-hand side is \(= 1\times(\ln 500 + 1) = 7.21 > 5.62\) — <strong>still violated</strong>.
    In other words, <em>at this sample size, the bound cannot even certify a model of capacity 1</em> — the bound is vacuous.
  </p>
  <p>
    That does not mean learning is impossible; it means <strong>worst-case VC bounds are far too loose at everyday sample sizes</strong>.
    Their real value is <em>directional</em>: larger capacity \(h\) and smaller sample count \(N\) widen the generalization risk.
    In practice we rely on cross-validation and permutation tests rather than plugging into VC formulas — <strong>being able to explain that distinction clearly is a mark of real mathematical maturity</strong>.
  </p>
</section>
  </div>
</div>

<h4>4.4 Calibration, overconfidence, and abstention (ECE)</h4>
<p>
  Suppose a model gets 70% of questions right, yet claims 95% confidence on every single one — its accuracy looks decent, but its <strong>calibration</strong> is poor.
  In practice, RLHF-aligned chat models are routinely more <strong>overconfident</strong> than base models: human raters reward decisive, polished prose, teaching the model to deliver hallucinations in an authoritative tone.
</p>
<p>
  The standard metric is <strong>Expected Calibration Error (ECE)</strong>: bin predictions by stated confidence and take the weighted average gap between each bin's average confidence and actual accuracy:
</p>
\[ \mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\right| \]
<p>
  <strong>Two-bin hand check</strong>: out of 100 questions, 60 have 90% stated confidence but only 70% accuracy (gap 0.20), and 40 have 60% confidence and 60% accuracy (gap 0.00). Then \(\mathrm{ECE} = 0.6 \times 0.20 + 0.4 \times 0.00 = \mathbf{0.12}\).
  <strong>Real-world takeaway</strong>: in medical, legal, or coding assistants, raw accuracy isn't enough — evaluate <strong>selective abstention</strong> too, rewarding the model for saying "I need to check" when uncertain so high-confidence hallucinations stay near zero.
</p>

<h3>5. A ready-to-reuse evaluation protocol</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you now hold three tools — grouped splits, the model ladder, and permutation tests.
  <strong>What this section adds</strong>: wiring them together into a step-by-step protocol you can follow verbatim.
  <strong>How to read it</strong>: treat this as a template to copy straight into your own projects; lay out your report in this exact order.
</p>
<p><strong>Core LLM evaluation metric micro-operator demo:</strong></p>
<p>\[ \text{PPL}(W) = \exp\left( -\frac{1}{N}\sum_{i=1}^N \log P(w_i \mid w_{< i}) \right) = \exp(\mathcal{L}_{\text{CE}}) \]</p>
<p>
  <strong>Line-by-line algebraic breakdown</strong>: Perplexity (PPL) equals the exact exponential \(\exp(\mathcal{L})\) of mean validation cross-entropy loss; intuitively, it tells you how many equally likely word choices the model is torn between on average at each step. The closer perplexity gets to 1.0, the sharper its predictions on real text.
</p>
<p><strong>Reporting standard</strong>: always state the real score, key quantiles of the permutation null distribution, the p-value, and the effect size (e.g., RMSE reduction vs. Level 0).
Stating a bare "model RMSE is 1.9" does not constitute a defensible claim.</p>

<h3>6. Three methodological red lines</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you have a complete evaluation protocol.
  <strong>What this section adds</strong>: three hard red lines that apply to every project without exception.
  <strong>How to read it</strong>: short and blunt — check your current workflow against each item, because crossing even one invalidates every metric before it.
</p>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Mistakes that invalidate your conclusions</h4>
  <ol>
    <li><strong>Tuning hyperparameters on the test set</strong>: the moment you peek at test scores repeatedly to guide tweaks, that split stops being a test set. Keep a locked final holdout set or run nested cross-validation.</li>
    <li><strong>Reporting only the lucky best run</strong>: random seeds, weight initialization, and batch order all create variance. Run at least 3–5 seeds and report mean ± standard deviation.</li>
    <li><strong>Mistaking correlation for causation</strong>: high feature importance never proves "changing this input will improve outcomes." Causal claims require intervention experiments (in crossfade tasks, e.g., manually altering one transition parameter, re-rendering audio, and running blind listening checks).</li>
  </ol>
</section>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Key literature backing</h4>
  <ul>
    <li><strong>Hand (2006), <em>Classifier Technology and the Illusion of Progress</em></strong>: on noisy real-world datasets, complex models routinely fail to beat simple linear ones once evaluated honestly; the "illusion of progress" often comes from flawed evaluation setups rather than better models.</li>
    <li><strong>Sturm (2014)</strong>: using permutation testing to verify whether music information retrieval (MIR) systems actually learned anything meaningful.</li>
    <li><strong>Flexer (2006) / the artist effect</strong>: music evaluation must group splits by artist or scores are artificially inflated.</li>
    <li><strong>Hastie, Tibshirani &amp; Friedman (2009)</strong>: the standard reference on ridge regression, model assessment, and effective degrees of freedom.</li>
    <li><strong>Vandewalle et al. (2009)</strong>: the three pillars of reproducible research — open code, open data, and scripted one-click reproduction.</li>
  </ul>
</section>



<h3>7. Scratch-paper workbench: Calculate evaluation metrics to three decimal places</h3>
<p class="lead">
  Sections 1–6 covered "how not to fool yourself." This section is your <strong>hands-on calculation zone</strong>: first treat the symbols like a cast list,
  then work out perplexity, clipped n-gram precision, ROUGE recall, and Elo updates by hand using tiny toy inputs — 3 decimals, two 7-word sentences, and 4 head-to-head matches.
  Every problem can be verified on a pocket calculator without writing code.
  On your first pass, just follow the bold takeaways and small decimal tables; full algebraic derivations sit neatly inside "Optional · Pass 2."
</p>

<h4>7.1 Notation rules (treat the letters like names first so nothing gets mixed up)</h4>
<p>
  Think of the table below as this section's cast list: just a handful of symbols, each paired with a tiny concrete value; skim it now and flip back whenever needed.
</p>
<table class="tbl small">
  <thead><tr><th>Symbol</th><th>Meaning</th><th>Value here</th><th>Quick note</th></tr></thead>
  <tbody>
    <tr><td>\(N\)</td><td>Total number of test tokens</td><td>\(N = 3\)</td><td>Perplexity averages per token, not per sentence</td></tr>
    <tr><td>\(p_t\)</td><td>Predicted probability assigned to the <em>true</em> token at step \(t\)</td><td>0.8 / 0.5 / 0.1</td><td>Recorded live during evaluation, not recomputed post hoc</td></tr>
    <tr><td>\(P_n\)</td><td>Clipped n-gram precision</td><td>\(n = 1,2,3,4\)</td><td>Denominator is always candidate n-gram count</td></tr>
    <tr><td>\(m\)</td><td>Candidate length in words</td><td>\(m = 7\)</td><td>Compared against reference length for BP</td></tr>
    <tr><td>\(r\)</td><td>Reference length in words</td><td>\(r = 7\)</td><td>Denominator used by ROUGE recall</td></tr>
    <tr><td>\(R_A\)</td><td>Model A's Elo rating</td><td>\(R_A = 1500\)</td><td>Sum \(R_A + R_B\) stays strictly conserved every match</td></tr>
    <tr><td>\(S_A\)</td><td>A's match outcome score</td><td>\(1 / 0.5 / 0\)</td><td>Win / draw / loss</td></tr>
    <tr><td>\(E_A\)</td><td>A's expected score (from rating gap)</td><td>0.50 to 0.85</td><td>Equals 0.5 whenever ratings are tied</td></tr>
    <tr><td>\(K\)</td><td>Elo update step size</td><td>\(K = 32\)</td><td>Large K moves fast &amp; noisy; small K moves slow &amp; steady</td></tr>
  </tbody>
</table>

<h4>7.2 Prerequisite definition A: Perplexity</h4>
<p>
  <strong>One-line summary</strong>: perplexity answers "on average, how many equally likely options is the model choosing between for the next token?" — lower is better, and 1 is the floor.
  Just remember one key behavior: <strong>being confidently wrong gets hammered</strong>, which is exactly what the three decimals on scratch paper below demonstrate.
</p>
<p>
  The definition fits on one line: score each position's prediction, average across positions, then exponentiate back into "effective number of choices":
</p>
\[ \mathrm{NLL}_t = -\ln p_t, \qquad \mathrm{CE} = \frac{1}{N}\sum_{t=1}^{N}\mathrm{NLL}_t, \qquad \mathrm{PPL} = \exp(\mathrm{CE}) \]
<div class="acc" data-t="Optional · Pass 2: Product form of perplexity" data-badge="Optional">
  <div class="acc-body">
<p>Rewriting that exponential average as a product gives a super intuitive reading:</p>
\[ \mathrm{PPL} = \left(\prod_{t=1}^{N} \frac{1}{p_t}\right)^{1/N} \]
<p>
  In plain words, perplexity is the geometric mean of inverse predicted probabilities. Geometric means have a ruthless property — one terrible outlier drags the whole number up —
  and you can follow the scratch-paper check below easily on a second pass too.
</p>
  </div>
</div>
<p>
  Quick intuition check: if your confidence across three tokens is 0.8, 0.5, and 0.1, their reciprocals are 1.25, 2, and 10 —
  that single 10 is five to eight times larger than the other two and pulls the whole score upward;
  meanwhile, three strong 0.9s can only push perplexity down to ~1.11 (since 1 is the hard floor).
  <strong>That asymmetry is a feature, not a bug</strong> — occasional hesitation is fine, whereas confident blunders get punished hard.
</p>

<h4>7.3 Scratch paper ①: Compute perplexity on a 3-token test set</h4>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Problem: 3 tokens with true-token probabilities p = 0.8 / 0.5 / 0.1 — find CE and PPL</h4>
  <p>Plug into the definitions step by step, writing down every intermediate number:</p>
  <table class="tbl small">
    <thead><tr><th>Step</th><th>What we are computing</th><th>Formula</th><th>Result</th></tr></thead>
    <tbody>
      <tr><td>1</td><td>Take reciprocals</td><td>1 ÷ 0.8, 1 ÷ 0.5, 1 ÷ 0.1</td><td>1.2500, 2.0000, 10.0000</td></tr>
      <tr><td>2</td><td>Multiply together</td><td>1.25 × 2 × 10</td><td>25.0000</td></tr>
      <tr><td>3</td><td>Cube root (geometric mean)</td><td>Cube root of 25</td><td>2.9240</td></tr>
      <tr><td>4</td><td>Method 2: per-token NLL</td><td>-ln 0.8, -ln 0.5, -ln 0.1</td><td>0.2231, 0.6931, 2.3026</td></tr>
      <tr><td>5</td><td>Sum and divide by N</td><td>(0.2231 + 0.6931 + 2.3026) ÷ 3</td><td>CE = 1.0730</td></tr>
      <tr><td>6</td><td>Exponentiate (must match Step 3)</td><td>e to the power 1.0730</td><td>2.9240 (matches)</td></tr>
      <tr><td>7</td><td>Convert to bits</td><td>1.0730 ÷ ln 2</td><td>1.548 bits / token</td></tr>
    </tbody>
  </table>
  <p>
    <strong>Self-check without a calculator: sandwiching cubes.</strong> Cubing two nearby numbers pins the answer down to two decimal places:
  </p>
  \[ 2.92^{3} = 24.897 < 25, \qquad 2.93^{3} = 25.154 > 25 \]
  <p>
    So the answer sits strictly between 2.92 and 2.93; plugging back 2.924 gives \(2.924^{3} = 25.00\), spot on.
    <strong>Step 6 is a mandatory cross-check</strong> — the geometric mean and the exponentiated average NLL are two ways of writing the exact same quantity,
    so any mismatch tells you immediately that a number was copied wrong mid-calculation.
  </p>
</section>

<p>
  Now comes the <strong>most important</strong> move in this entire subsection: <em>don't rush to celebrate "wow, PPL 2.92 is tiny!"</em>
  What is the baseline? Suppose at each of those 3 positions the vocabulary only has 3 tokens in total, so an untrained model guessing uniformly outputs 1/3 everywhere:
</p>
\[ \mathrm{CE}_{\text{uniform}} = -\ln\tfrac{1}{3} = \ln 3 = 1.0986, \qquad \mathrm{PPL}_{\text{uniform}} = e^{1.0986} = 3.000 \]
\[ \mathrm{Gap} = \frac{3.000 - 2.924}{3.000} = 2.5\% \]
<p>
  <strong>Verdict: this model beats blind guessing by just 2.5%.</strong> Yet staring at "PPL = 2.92" in isolation,
  almost anyone would think it looks amazing — because people are used to seeing LLM perplexities in the dozens or hundreds,
  forgetting those numbers sit over vocabularies of 50,000+ tokens. Under uniform guessing, perplexity equals exact vocabulary size,
  <strong>so the raw magnitude of perplexity is dictated almost entirely by vocabulary size</strong>.
  Section 3's warning — "Level 3 beating Level 1 by 2% might just be noise" — translates right here into
  "a 2.5% PPL edge on 3 tokens means practically nothing."
</p>
<table class="tbl small">
  <thead><tr><th>Scenario</th><th>Triple of p values</th><th>CE</th><th>PPL</th><th>Takeaway</th></tr></thead>
  <tbody>
    <tr><td>Right and confident</td><td>0.9, 0.9, 0.9</td><td>0.1054</td><td>1.111</td><td>Geometric mean hugs the floor of 1</td></tr>
    <tr><td>Scratch paper ① example</td><td>0.8, 0.5, 0.1</td><td>1.0730</td><td>2.924</td><td>Pulled up hard by that shaky third token</td></tr>
    <tr><td>3-way blind guessing</td><td>1/3, 1/3, 1/3</td><td>1.0986</td><td>3.000</td><td>Uniform baseline equals vocabulary size</td></tr>
    <tr><td>Confidently dead wrong</td><td>0.05, 0.05, 0.05</td><td>2.9957</td><td>20.000</td><td>Geometric mean hammers overconfident errors</td></tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Four hard rules when reporting perplexity</h4>
  <ol>
    <li><strong>Always report the tokenizer and total token count alongside PPL.</strong> Switching tokenizers makes raw PPL completely incomparable — on the exact same text, subword BPE vs. character-level PPL can differ by 3x or more.</li>
    <li><strong>Always report baselines alongside your number.</strong> A standalone PPL figure proves nothing. Give at least the uniform baseline (row 3 above) plus a sensible simple baseline.</li>
    <li><strong>PPL and downstream task metrics frequently disagree.</strong> Perplexity rewards overall fluency across every token, whereas task metrics reward getting specific answer spans right. A model with slightly worse PPL can easily score higher on extraction F1.</li>
    <li><strong>Never pick winners off PPL on a tiny eval set.</strong> Look back at Scratch paper ①: that single \(p_3 = 0.1\) token accounted for \(2.3026/3.2189 = 71.5\%\) of total NLL. Over 70% of your headline score came from one single token — never make engineering decisions off numbers that fragile.</li>
  </ol>
</section>
<h4>7.4 Prerequisite definition B: N-gram precision and BLEU</h4>
<p>
  <strong>One-line summary</strong>: BLEU counts "how many word chunks in your output also appear in the human reference" —
  except repeating the same phrase ten times doesn't count, so excess repeats get chopped off (clipping);
  finally it combines 1-word through 4-word match rates and penalizes outputs that are suspiciously short.
  Hold onto that sentence and the two word-count tables below read effortlessly; save the formulas for pass two.
</p>
<div class="acc" data-t="Optional · Pass 2: Formula form of clipped precision and BLEU" data-badge="Optional">
  <div class="acc-body">
<p>
  Slice the candidate text into n-grams (contiguous spans of n words) and count how many appear in the reference,
  capping each distinct n-gram at its reference count; precision divides by the total number of n-grams in the candidate:
</p>
\[ P_n = \frac{\sum_{g} \min\bigl(c_{\text{cand}}(g),\, c_{\text{ref}}(g)\bigr)}{\sum_{g} c_{\text{cand}}(g)} \]
<p>BLEU combines the first four precisions via a geometric mean, multiplied by a brevity penalty BP:</p>
\[ \mathrm{BLEU\text{-}n} = \mathrm{BP}\cdot\exp\left(\frac{1}{n}\sum_{i=1}^{n}\ln P_i\right), \qquad \mathrm{BP} = \min\bigl(1,\ \exp(1 - r/m)\bigr) \]
<p>
  That BP line is worth reading on its own: candidates at least as long as the reference get zero penalty, while shorter candidates get scaled down exponentially.
</p>
  </div>
</div>
<p>
  <strong>Clipping is the whole point.</strong> Without clipping, repeating one matching word ten times in a row would score ten hits
  and push precision toward 100%. Clipping cleanly separates "repeating yourself" from "matching the reference."
</p>
<p>
  The brevity penalty has one job: <strong>stopping systems from gaming precision by outputting ultra-short fragments</strong> — no penalty when the candidate is at least reference length, proportional penalty when shorter.
</p>

<h4>7.5 Scratch paper ②: Two sentences differing by just one word — what is BLEU-4?</h4>
<p>
  Suppose both candidate and reference have 7 words and <strong>differ only at the 6th word</strong> (token vs. word):
</p>
<p>Candidate (system output): the model predicts the next <strong>token</strong> quickly<br />
Reference (human label): the model predicts the next <strong>word</strong> quickly</p>
<p>Count n-grams order by order and see exactly which spans miss:</p>
<table class="tbl small">
  <thead><tr><th>n</th><th>Candidate n-grams</th><th>Clipped matches</th><th>P_n</th><th>What missed</th></tr></thead>
  <tbody>
    <tr><td>1</td><td>7</td><td>6</td><td>0.8571</td><td>token (appears 0 times in reference)</td></tr>
    <tr><td>2</td><td>6</td><td>4</td><td>0.6667</td><td>(next, token), (token, quickly)</td></tr>
    <tr><td>3</td><td>5</td><td>3</td><td>0.6000</td><td>(the, next, token), (next, token, quickly)</td></tr>
    <tr><td>4</td><td>4</td><td>2</td><td>0.5000</td><td>The two 4-grams containing token</td></tr>
  </tbody>
</table>
<p>
  Count all six candidate bigrams by hand — this is the only step that actually takes pencil and paper:
</p>
<table class="tbl small">
  <thead><tr><th>Candidate bigram</th><th>Count in reference</th><th>Clipped credit</th></tr></thead>
  <tbody>
    <tr><td>(the, model)</td><td>1</td><td>1</td></tr>
    <tr><td>(model, predicts)</td><td>1</td><td>1</td></tr>
    <tr><td>(predicts, the)</td><td>1</td><td>1</td></tr>
    <tr><td>(the, next)</td><td>1</td><td>1</td></tr>
    <tr><td>(next, token)</td><td>0</td><td>0</td></tr>
    <tr><td>(token, quickly)</td><td>0</td><td>0</td></tr>
  </tbody>
</table>
<p>Brevity penalty: both sides have 7 words, so BP = 1 (no penalty). Combining all four precisions gives BLEU-4 ≈ 0.64 (see the log-average step in Optional below).</p>
<div class="acc" data-t="Optional · Pass 2: Log-average calculation of BLEU-4" data-badge="Optional">
  <div class="acc-body">
<p>Plugging 7 and 7 into the brevity penalty gives 1; then multiply the four precisions and take the fourth root:</p>
\[ \mathrm{BP} = \min\bigl(1,\ \exp(1 - 7/7)\bigr) = 1 \]
\[ \mathrm{BLEU\text{-}4} = \exp\Bigl(\tfrac{1}{4}\bigl[\ln 0.8571 + \ln 0.6667 + \ln 0.6000 + \ln 0.5000\bigr]\Bigr) = \exp\bigl(\tfrac{1}{4}\ln 0.1714\bigr) = \exp(-0.4409) = 0.6435 \]
<p>
  Double-check in reverse:
</p>
\[ 0.8571\times0.6667\times0.6000\times0.5000 = 0.1714, \qquad 0.6435^{4} = 0.1715 \]
  </div>
</div>
<p>
  <strong>Why does BLEU insist on a geometric mean?</strong> Imagine the 4-gram precision dropped to 0:
  BLEU-4 instantly collapses to 0 no matter how high unigram through trigram scores are. Under an arithmetic mean, that same output would still score 0.53.
  <strong>The geometric mean is deliberate</strong>: it demands nonzero overlap at every n-gram scale, from individual words up to phrasing.
  In evaluation terms, it encodes "if phrase structure breaks completely, word-bag hits alone don't rescue the score" — a point you can cite directly in reports.
</p>

<h4>7.6 Prerequisite definition C: ROUGE recall and F-measure</h4>
<p>
  <strong>One-line summary</strong>: BLEU worries about "babbling extra nonsense," whereas ROUGE worries about "leaving out key points" —
  ROUGE measures how much of the reference answer got covered, so the longer the reference is written, the easier your recall drops.
  Scratch paper ③ below shows this effect directly; save the formulas for pass two.
</p>
<div class="acc" data-t="Optional · Pass 2: Formulas for n-gram recall and ROUGE-L" data-badge="Optional">
  <div class="acc-body">
<p>
  ROUGE differs from BLEU in two key ways: its primary lens is recall (how much of the reference got captured), so the recall denominator is the reference n-gram count:
</p>
\[ R_n = \frac{\mathrm{matched}_n}{\text{reference } n\text{-grams}}, \qquad P_n = \frac{\mathrm{matched}_n}{\text{candidate } n\text{-grams}}, \qquad F_n = \frac{2 P_n R_n}{P_n + R_n} \]
<p>
  ROUGE-L swaps contiguous n-gram counts for the longest common subsequence (LCS):
</p>
\[ P_{\text{LCS}} = \frac{\mathrm{LCS}(c,r)}{m}, \qquad R_{\text{LCS}} = \frac{\mathrm{LCS}(c,r)}{r}, \qquad F_{\text{LCS}} = \frac{2 P_{\text{LCS}} R_{\text{LCS}}}{P_{\text{LCS}} + R_{\text{LCS}}} \]
  </div>
</div>
<p>
  That difference matters in practice. Compare candidate "the model <strong>predicts</strong> the next token"
  against reference "the model <strong>estimates</strong> the next word":
  bigram overlap matches only 2 out of 5 pairs, scoring 0.400;
  longest common subsequence recognizes 4 shared words in order, scoring 0.667.
  <strong>On the exact same pair of sentences, one metric says 0.40 while the other says 0.67</strong> — the entire gap comes down to
  your modeling assumption about non-contiguous structure vs. exact contiguous pairs.
  Because extractive summaries often pad length to boost recall, modern libraries report F1 by default while listing recall and precision side by side.
</p>

<h4>7.7 Scratch paper ③: Stretch the reference by 10 words — how much does the exact same output drop?</h4>
<p>
  Hold the candidate completely fixed (6 words, 5 bigrams) and vary only how verbose the human reference is. Reference A matches the candidate verbatim;
  Reference B expands it into a wordier description adding almost zero new substance:
</p>
<p>Candidate: the model predicts the next token<br />
Reference A: the model predicts the next token<br />
Reference B: the model predicts the next token autoregressively one position at a time across the whole sequence</p>
<table class="tbl small">
  <thead><tr><th>Reference</th><th>Ref bigrams</th><th>Matched</th><th>R_2</th><th>P_2</th><th>F_2</th></tr></thead>
  <tbody>
    <tr><td>A (6 words)</td><td>5</td><td>5</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
    <tr><td>B (16 words)</td><td>15</td><td>5</td><td>0.3333</td><td>1.0000</td><td>0.5000</td></tr>
  </tbody>
</table>
<p>Now switch to longest common subsequence (in both cases the shared subsequence is 6 words):</p>
<table class="tbl small">
  <thead><tr><th>Reference</th><th>LCS length</th><th>m</th><th>r</th><th>P_LCS</th><th>R_LCS</th><th>F_LCS</th></tr></thead>
  <tbody>
    <tr><td>A (6 words)</td><td>6</td><td>6</td><td>6</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
    <tr><td>B (16 words)</td><td>6</td><td>6</td><td>16</td><td>1.0000</td><td>0.3750</td><td>0.5455</td></tr>
  </tbody>
</table>
<p>
  <strong>The #1 sentence to take away from this subsection</strong>: stretching the reference from 6 words to 16 words without changing a single letter of model output
  slashes ROUGE-2 F1 from 1.000 to 0.500 and ROUGE-L F1 from 1.000 to 0.545.
  <strong>Part of the score is a function of annotator style and length, not model quality.</strong>
  And since reference length is a free design choice when building a benchmark, benchmark authors can inadvertently (or deliberately) shift scores around.
  That brings us right back to Section 1's three-layer framework: automated surface metrics can always be skewed by dataset construction, so human judgment remains indispensable.
</p>

<table class="tbl small">
  <thead><tr><th>Metric</th><th>Best-fit tasks</th><th>Easily gamed by</th><th>Unfairly penalized by</th></tr></thead>
  <tbody>
    <tr><td>Perplexity</td><td>Core language modeling</td><td>Repetitive boilerplate in corpus</td><td>Changing tokenizers (becomes incomparable)</td></tr>
    <tr><td>Exact Match / F1</td><td>Extraction, classification, structured output</td><td>Label-schema shortcuts</td><td>Valid synonyms or alternate formatting</td></tr>
    <tr><td>BLEU / ROUGE-1,2</td><td>Translation, extractive summarization</td><td>Length tuning, parroting stock phrases</td><td>Valid paraphrases saying the same thing</td></tr>
    <tr><td>ROUGE-L</td><td>Ordered rewriting, code generation</td><td>Copying skeleton word order</td><td>Lexical swaps (predicts → estimates)</td></tr>
    <tr><td>Embedding similarity</td><td>Open-ended generation</td><td>Vague topical overlap near reference</td><td>Depends on an extra embedding model's biases</td></tr>
    <tr><td>Human Elo</td><td>Chat, creative writing, subjective quality</td><td>Rater fatigue, formatting polish</td><td>Expensive, noisy on small vote counts</td></tr>
  </tbody>
</table>

<h4>7.8 Prerequisite definition D: The Elo rating system</h4>
<p>
  <strong>One-line summary</strong>: Elo is a "surprise-accounting system" — beating a stronger opponent wins big points, losing to a weaker opponent drops big points;
  the two players' combined rating never changes, because every point gained comes straight out of the opponent's pocket. The four toy matches below verify this directly; save the algebraic proof for pass two.
</p>
<p>
  The update rule takes two lines: first compute the expected score from the current rating gap, then adjust by "actual minus expected" (win = 1, draw = 0.5, loss = 0):
</p>
\[ E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}, \qquad R_A' = R_A + K\bigl(S_A - E_A\bigr), \qquad S_A \in \{0,\, 0.5,\, 1\} \]
<p>
  The part exceeding expectation measures the match's <strong>surprise</strong>: beating an underdog barely nudges your score, whereas losing to an underdog costs dearly.
  Both sides update symmetrically in opposite directions, so <strong>total rating is strictly conserved</strong>.
</p>
<div class="acc" data-t="Optional · Pass 2: Algebraic proof that total Elo rating is conserved" data-badge="Optional">
  <div class="acc-body">
<p>Updating both players simultaneously cancels the changes out cleanly:</p>
\[ R_A' + R_B' = R_A + R_B + K\bigl(S_A - E_A + S_B - E_B\bigr) = R_A + R_B + K\bigl((S_A + S_B) - (E_A + E_B)\bigr) = R_A + R_B \]
<p>
  Both sums inside the brackets equal 1 (whether someone wins 1+0 or draws 0.5+0.5, and expected win probabilities also sum to 1),
  so the step size K cancels out identically. That zero-sum conservation law is Elo's cleanest sanity check: whatever A gains, B loses.
  Scratch paper ④ right below verifies this conservation across four consecutive matches.
</p>
  </div>
</div>

<h4>7.9 Scratch paper ④: K = 32, rating evolution across four straight matches</h4>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Problem: Both A and B start at 1500 and play four matches — update step by step</h4>
  <p>Work out Match 2 explicitly first (since the rating gap is nonzero after Match 1):</p>
  \[ E_A = \frac{1}{1 + 10^{(1484 - 1516)/400}} = \frac{1}{1 + 10^{-0.08}} = \frac{1}{1 + 0.8318} = 0.5459 \]
  \[ R_A' = 1516 + 32\bigl(1 - 0.5459\bigr) = 1516 + 14.53 = 1530.5 \]
  \[ R_B' = 1484 + 32\bigl(0 - 0.4541\bigr) = 1484 - 14.53 = 1469.5 \]
  <p>Run the exact same rule across all four matches:</p>
  <table class="tbl small">
    <thead><tr><th>Match</th><th>Pre-match ratings</th><th>S_A</th><th>E_A</th><th>R_A after</th><th>R_B after</th><th>Sum</th></tr></thead>
    <tbody>
      <tr><td>1</td><td>1500 : 1500</td><td>1</td><td>0.5000</td><td>1516.0</td><td>1484.0</td><td>3000</td></tr>
      <tr><td>2</td><td>1516.0 : 1484.0</td><td>1</td><td>0.5459</td><td>1530.5</td><td>1469.5</td><td>3000</td></tr>
      <tr><td>3</td><td>1530.5 : 1469.5</td><td>0</td><td>0.5870</td><td>1511.7</td><td>1488.3</td><td>3000</td></tr>
      <tr><td>4</td><td>1511.7 : 1488.3</td><td>0.5</td><td>0.5338</td><td>1510.7</td><td>1489.3</td><td>3000</td></tr>
    </tbody>
  </table>
  <p>
    <strong>Three directly citable properties</strong> jump right off that table:
  </p>
  <ul>
    <li><strong>Zero-sum conservation</strong>: the sum stays 3000 on every row. If your code's sum ever drifts, you have a bug in your outcome or rounding logic.</li>
    <li><strong>Wider gaps shrink expected-winner gains</strong>: A won Match 2 too, yet gained only 14.53 points vs. a full 16.0 points when tied in Match 1.</li>
    <li><strong>Surprise has a sign even on draws</strong>: after two wins and one loss, A sits just 10.7 points above 1500; then Match 4 ends in a draw and A actually loses 1.1 points — because once a rating lead opens up, merely drawing counts as a disappointment.</li>
  </ul>
  <p>Now check an <strong>upset</strong> scenario (bigger gap): suppose A sits at 1700 and B at 1400.</p>
  \[ E_A = \frac{1}{1 + 10^{(1400 - 1700)/400}} = \frac{1}{1 + 10^{-0.75}} = \frac{1}{1 + 0.1778} = 0.8490 \]
  <table class="tbl small">
    <thead><tr><th>A's outcome</th><th>ΔR_A</th><th>Plain-English reading</th></tr></thead>
    <tbody>
      <tr><td>Win</td><td>+4.83</td><td>Beating a heavy underdog barely moves the needle</td></tr>
      <tr><td>Draw</td><td>-11.17</td><td>Being held to a draw by an underdog stings</td></tr>
      <tr><td>Loss</td><td>-27.17</td><td>Losing to a heavy underdog drops almost the full K</td></tr>
    </tbody>
  </table>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Scratch paper ⑤: Where does that 400 come from? (Algebraic derivation)</h4>
  <p>
    <strong>Bottom line first</strong>: 400 is nothing more than a scale choice translating "win-rate odds" into "rating points" —
    just remember "400 points ≈ 10:1 odds, 800 points ≈ 100:1 odds,"
    and save the log derivation below for pass two.
  </p>
<div class="acc" data-t="Optional · Pass 2: Solving for 400 from win-odds ratios" data-badge="Optional">
  <div class="acc-body">
  <p>
    400 looks like an arbitrary magic constant, yet it comes straight out of one clean design choice: we want a player whose win-to-loss odds are n:1
    to lead by a human-friendly number of points, requiring
  </p>
  \[ \frac{1}{1 + 10^{-\Delta/400}} = \frac{n}{1+n} \]
  <p>Solve for the rating gap Δ:</p>
  \[ 10^{-\Delta/400} = \frac{1}{n} \;\Longrightarrow\; -\frac{\Delta}{400} = \log_{10}\frac{1}{n} \;\Longrightarrow\; \Delta = 400\log_{10} n \]
  <p>
    Plug back n = 2 (2:1 odds), which gives Δ = 120.4 points:
  </p>
  \[ E_A = \frac{1}{1 + 10^{-120.4/400}} = \frac{1}{1 + 10^{-0.30103}} = \frac{1}{1 + 0.5000} = 0.6667 = \frac{2}{3} \]
  <p>
    Exact match. So 400 is purely a unit-of-measure choice —
    swapping 400 for any positive number gives an equally valid scale; Arpad Elo chose 400 so everyday skill differences span tens to hundreds of points.
  </p>
  </div>
</div>
  <table class="tbl small">
    <thead><tr><th>Rating gap Δ</th><th>Expected score E</th><th>Win odds</th></tr></thead>
    <tbody>
      <tr><td>0</td><td>0.500</td><td>1 : 1</td></tr>
      <tr><td>100</td><td>0.640</td><td>~1.8 : 1</td></tr>
      <tr><td>120</td><td>0.666</td><td>~2 : 1</td></tr>
      <tr><td>200</td><td>0.760</td><td>~3.2 : 1</td></tr>
      <tr><td>400</td><td>0.909</td><td>~10 : 1</td></tr>
      <tr><td>800</td><td>0.990</td><td>~100 : 1</td></tr>
    </tbody>
  </table>
  <p>
    Flip it around for a super practical mental ruler: <strong>400 points means 10:1 odds, and 800 points means 100:1 odds</strong> —
    every +400 points multiplies the win-to-loss ratio by 10. Saying "Model A leads Model B by 800 Elo" is not vague praise;
    it means A wins 99 out of 100 head-to-head matchups.
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Four traps when ranking models with Elo</h4>
  <ol>
    <li><strong>K trades convergence speed against noise.</strong> At \(K = 32\), ten lucky early matches can swing ratings by 100+ points and take hundreds of games to wash out — so early online Elo is notoriously jumpy. On small evaluation sets, lower K to 4–16 or fit all matches jointly.</li>
    <li><strong>Online Elo depends on match order; don't confuse small jitters with real gaps.</strong> A 14-point gap (1516 vs. 1530) and a 984-point chasm (1516 vs. 2500) live on the same scale, yet the first is less than half a single K=32 step of noise while the second is total dominance. <strong>Never report small raw Elo nudges without confidence intervals.</strong></li>
    <li><strong>Randomize side placement and blind model names.</strong> Putting Model A on the left every time injects position bias; letting an LLM judge recognize its own style injects self-preference bias. Minimum-variance practice runs every prompt pair <em>in both A/B and B/A orders</em> and scores \(S = (W + 0.5D)/N\).</li>
    <li><strong>Batch pairwise votes should use Bradley-Terry, not incremental Elo.</strong> When aggregating a static table of \(N\) human comparisons, fit a Bradley-Terry model via maximum likelihood with bootstrap confidence intervals (what Chatbot Arena actually switched to) rather than sequential Elo updates, whose final numbers shift if you reshuffle match order.</li>
  </ol>
</section>

<table class="tbl small">
  <thead><tr><th>Problem here</th><th>Given</th><th>Computed result</th></tr></thead>
  <tbody>
    <tr><td>Perplexity</td><td>\(p = 0.8,\ 0.5,\ 0.1\)</td><td>CE = 1.0730, PPL = 2.9240; uniform baseline 3.000 (only 2.5% better)</td></tr>
    <tr><td>BLEU-4</td><td>7-word candidate, only 6th word differs</td><td>\(P_1\ldots P_4 = 0.857/0.667/0.600/0.500\), BLEU-4 = 0.6435</td></tr>
    <tr><td>ROUGE-2 F</td><td>Same output vs. 6-word / 16-word ref</td><td>Drops from 1.000 to 0.500</td></tr>
    <tr><td>ROUGE-L F</td><td>Same output vs. 6-word / 16-word ref</td><td>Drops from 1.000 to 0.5455</td></tr>
    <tr><td>Elo 4 matches</td><td>\(K = 32\), starting 1500 : 1500</td><td>A 1510.7 / B 1489.3, sum stays 3000 throughout</td></tr>
    <tr><td>Elo upset</td><td>1700 vs. 1400, \(E_A = 0.849\)</td><td>Win +4.83, draw -11.17, loss -27.17</td></tr>
  </tbody>
</table>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">
    A 7-word candidate and a 7-word reference differ only at word 6, giving n-gram precisions \(P_1=0.857\), \(P_2=0.667\), \(P_3=0.600\), \(P_4=0.500\). BLEU-4 is closest to:
  </p>
  <ul class="opts">
    <li>0.656: arithmetic mean of the four precisions</li>
    <li data-ok>0.644: geometric mean \(\exp\bigl(\tfrac{1}{4}\ln 0.1714\bigr)\)</li>
    <li>0.171: raw product without taking the fourth root</li>
    <li>0.500: pulled all the way down to the minimum \(P_4\)</li>
  </ul>
  <p class="why">
    \(0.857\times0.667\times0.600\times0.500 = 0.1714\), and its fourth root is 0.6435.
    The arithmetic mean (0.656) looks deceptively close here, yet behaves completely differently at the boundary:
    if \(P_4\) were 0, the geometric mean immediately outputs 0 (zero at any order zeroes the whole score by design),
    whereas the arithmetic mean would still hand out 0.53. 0.171 forgot the fourth root, and 0.500 mistakes geometric mean for min.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">
    The exact same 6-word candidate output matches 5 bigrams against both a 6-word reference and a 16-word reference. Its ROUGE-2 F1 changes from 1.000 to:
  </p>
  <ul class="opts">
    <li>1.000: neither the candidate nor the matched count changed, so the score shouldn't change</li>
    <li data-ok>0.500: recall drops from 5/5 to 5/15 while precision stays 1.000, cutting F1 in exact half</li>
    <li>0.333: mistaking raw recall for F1</li>
    <li>0.667: plugging in BLEU's brevity penalty by mistake</li>
  </ul>
  <p class="why">
    Recall divides by the <em>reference</em> bigram count. Stretching the reference from 5 bigrams to 15 drops \(R_2 = 5/15 = 0.333\)
    while precision \(P_2 = 5/5 = 1.000\) stays untouched, giving \(F_2 = 2\times1.000\times0.333/1.333 = 0.500\).
    0.333 ignores precision; 0.667 confuses BP with F1.
    <strong>Takeaway</strong>: reference verbosity is a benchmark design variable capable of halving scores on identical outputs —
    always report tokenization rules, reference length distributions, and separate P / R alongside ROUGE F1.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">
    In Elo with \(R_A = 1700\), \(R_B = 1400\), and \(K = 32\), Player A wins the match. How much does A's rating change?
  </p>
  <ul class="opts">
    <li>+16.00: a win always adds half of K</li>
    <li data-ok>+4.83: \(E_A = 0.849\), so beating a heavy underdog brings very little surprise</li>
    <li>-27.17: that is A's change if A loses</li>
    <li>+32.00: K is gained on every win</li>
  </ul>
  <p class="why">
    \(E_A = 1/(1+10^{(1400-1700)/400}) = 0.849\), so \(\Delta R_A = 32\times(1 - 0.849) = +4.83\).
    Had A lost that exact match, the swing would be \(32\times(0-0.849) = -27.17\) — which is why Elo is a surprise system:
    upsets move mountains while expected wins barely register. +16 only happens when two players start dead even (\(E = 0.5\)),
    and +32 requires \(E = 0\) (an infinitely higher-rated opponent).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Your model's cross-validated RMSE beats the baseline by 15%, yet a permutation test gives p = 0.42. What is the honest conclusion?</p>
  <ul class="opts">
    <li>The model works great; the dataset is just a bit small</li>
    <li data-ok>There is no evidence the model learned a real relationship; this "gain" is indistinguishable from gains obtained on randomly shuffled labels</li>
    <li>Ignore the p-value — RMSE is what matters</li>
    <li>Keep tweaking hyperparameters until p &lt; 0.05</li>
  </ul>
  <p class="why">
    A permutation test measures how often pure noise produces a result at least this good when no true relationship exists. p = 0.42 means your observed gain sits squarely inside random noise.
    Tuning until p drops below 0.05 is textbook p-hacking and invalidates the test completely.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Why must cross-validation in music/audio tasks group splits by artist (or album)?</p>
  <ul class="opts">
    <li>To cut training compute</li>
    <li>To keep fold sizes strictly equal</li>
    <li data-ok>Tracks by the same artist share recording and production traits; random splits let the model cheat via artist identity and inflate test scores</li>
    <li>Because random splits are mathematically undefined</li>
  </ul>
  <p class="why">
    This is classic group leakage. Instead of learning real transition physics, the model recognizes an artist's sonic fingerprint and recalls their typical transition length.
    Every sample from a given artist must stay strictly on either the training side or the validation side.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">Which statement accurately describes the classic VC generalization bound at sample size N = 250?</p>
  <ul class="opts">
    <li>It predicts exact test error to two decimal places</li>
    <li data-ok>Even at capacity h = 1 its bound exceeds a 0.20 gap, making the bound vacuous here; its value is directional rather than numerical</li>
    <li>It proves no machine-learning model can ever learn from 250 examples</li>
    <li>It gives the exact same number as 5-fold cross-validation</li>
  </ul>
  <p class="why">
    Plugging \(N=250\) and \(\eta=0.05\) requires \(h(\ln(500/h)+1) < 5.62\) for a 0.20 bound, whereas even \(h=1\) gives 7.21.
    A vacuous worst-case bound just means the bound is overly conservative, not that learning fails — practical generalization relies on grouped CV and permutation tests.
  </p>
</div>

<div class="acc" data-t="Deep dive: Bringing listening tests into your evaluation stack (mandatory for audio projects)" data-badge="Project">
  <div class="acc-body">
    <p>In tasks like audio crossfading, objective signal metrics (LUFS loudness, spectral flux) don't always line up with what human ears prefer. Standard subjective protocols:</p>
    <table class="tbl small">
      <thead><tr><th>Protocol</th><th>How it works</th><th>Strengths</th><th>Trade-offs</th></tr></thead>
      <tbody>
        <tr><td>ABX test</td><td>Play A, B, and an unknown X; listener identifies whether X is A or B</td><td>Cleanly tests "is the difference audible at all?"</td><td>Detects audibility only, not preference</td></tr>
        <tr><td>MUSHRA</td><td>Multi-stimulus with hidden reference &amp; anchor, scored 0–100</td><td>High resolution; compares several systems at once</td><td>Needs 10–20 trained listeners and strict setup</td></tr>
        <tr><td>Pairwise preference</td><td>Head-to-head A vs. B choice, tallied with sign tests</td><td>Sample-efficient, easy for listeners</td><td>Must randomize playback order</td></tr>
      </tbody>
    </table>
    <p><strong>Minimum bar</strong>: blind labels (listeners never see which model made which clip), randomized order, enough trials, and confidence intervals or significance tests.
    Solo listening by the author is fine for debugging, never as final evidence.</p>
    <p>Statistical pairing: analyze pairwise preferences with a <strong>sign test / Wilcoxon signed-rank test</strong>;
    compare 3+ systems with a <strong>Friedman test + post-hoc comparisons</strong>; report effect size via Cohen's \(d\) or Cliff's delta.
    That is the exact reason Checkpoint 6 pairs \(\text{ITU-R BS.1770}\) objective checks with MUSHRA listening tests.</p>
  </div>
</div>
`

});
