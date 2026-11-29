/* content-en/01-language-models.js — Module 01: What a language model actually computes */

COURSE.registerEn({

  id: "m1",

  title: "What a language model computes",

  tags: ["Core", "Probability", "Must do", "Karpathy style"],

  body: String.raw`
<p class="lead">
  At every step, a large model does exactly one thing: <strong>look at the preceding text and give every candidate word a likelihood.</strong>
  Reasoning, chatting, and writing code are all just that step repeated and chained together.
  This lecture stays in everyday language with analogies — no code, no formula derivations. The hands-on work and arithmetic are in the Appendix F quick-reference appendix, exercise E1.
</p>



<section class="blk blk-tip">
  <h4><span class="ic">✓</span>First, translate the penalty into the user's language</h4>
  <p>
    During training, the model answers one question each time: <strong>given the context it has seen, how much likelihood did the real next word get?</strong>
    If the true answer got half the likelihood, the penalty for that step is about 0.69; if it got only one percent, the penalty is about 4.61. A smaller penalty means the model put more likelihood on the correct answer.
  </p>
  <p>
    Perplexity just converts the average penalty back into something intuitive: on average, how many choices did you feel like you were picking between? A perplexity of 10 roughly means that, on average, it felt like guessing among ten similar options.
    It does not mean the model only knows ten words — it is the average level of uncertainty.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Learning goals: four things you can explain afterwards</h4>
  <p>
    <strong>(1)</strong> what next-word prediction is computing;
    <strong>(2)</strong> what the penalty measures, and why wild guesses get punished harder;
    <strong>(3)</strong> how to read perplexity, and when you cannot compare it across datasets;
    <strong>(4)</strong> what the sampling temperature adjusts, and why the same prompt can produce different styles.
    Collapsible blocks are for the second pass; skipping them on the first pass does not break the flow.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core question</h4>
  <p>
    Give the model "The capital of France is" and it continues with "Paris." The model never spits out a word directly.
    It first scores every candidate word, then turns the scores into likelihoods — Paris is simply the one with the highest likelihood.
    How can a single penalty number slowly tune so many knobs correctly?
    That is the one thing this lecture answers.
  </p>
</section>

<h3>1. Writing one word at a time: the chain game</h3>
<p>
  Autoregressive means something very plain: write one word at a time, append it to the preceding text, then write the next one.
  The quality of a whole sentence is the product of how well each step guessed. During training the correct answer for the whole sentence is already known,
  so every position can be computed at once; in real use the next word does not exist yet, so words have to pop out one by one.
</p>
<p>
  Input: the preceding text plus the current position. Output: the likelihood of every candidate word.
  Broken version: if the context is incomplete, or if you peek at the future, the guess is distorted.
</p>
<p>
  <strong>Real-world picture</strong>: the next-word bar above your phone keyboard and ChatGPT writing a full essay are playing the exact same chain game — the only difference is that an old phone keyboard peeks at two or three previous words, whereas an LLM reads tens of thousands of tokens of context to make each guess.
</p>

<h3>2. Counting: the dumbest but most honest model</h3>
<p>
  Before neural networks, the dumbest approach was to count: see what words followed a given word, count how often each appeared, then divide by the total.
  This dumb approach is the optimum — it works without any proof. Verify it on the smallest toy corpus: the whole text is just "A" and "B" alternating,
  and each adjacent pair appears once, so seeing A always gives B and seeing B always gives A — completely certain, no uncertainty at all.
</p>
<p>
  Input: the previous word. Output: a likelihood table for the next word.
  Why it is not enough: early phone keyboards and 2000s speech recognizers actually ran on lookup tables like this (n-grams), but once context grows past a handful of words, possible combinations outnumber atoms in the universe and any brand-new pairing (like a newly released model name <code>"DeepSeek-R1"</code>) gets assigned zero probability.
  That is when you need a neural network: instead of memorizing a table, it compresses similar words into continuous vectors and learns a smooth guesser that generalizes.
</p>

<div class="acc" data-t="Optional · Second pass: why counting is optimal" data-badge="Optional">
  <div class="acc-body">
    <p>
      Read this on the second pass. Fix the previous word; the goal is to maximize the product of likelihoods over the whole corpus.
      Under the constraint that each row sums to one, the optimum is exactly the count divided by the row sum — counting, then normalizing.
      Real implementations also leave a little room for unseen combinations to avoid zero probabilities. On the first pass, counting is enough.
    </p>
  </div>
</div>

<h3>3. Four everyday words: surprise, average surprise, and the cost of a bad guess</h3>
<p class="bridge">
  <strong>Connecting back:</strong> the "counting" model in the last section only looks up frequencies; it cannot say "how bad was this particular guess."
  <strong>What this section adds:</strong> turn "how accurate was the guess" into a number that accumulates — the surprise, \(-\ln p\).
  <strong>How to read it:</strong> two feel numbers are enough (0.69 and 4.61); the formulas later are where those numbers come from, and you do not need to memorize them.
</p>
<p>
  The penalty scheme comes from a very intuitive idea, and four everyday words are enough to explain it.
  The rarer an event, the more surprising it is. Average surprise is uncertainty itself — the floor no guess can get under.
  When you encode real samples with a skewed guess, the extra cost you pay is the part training can actually push down.
</p>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Intuition first: one coin and a toy corpus</h4>
  <p>
    A fair coin is fifty-fifty, every time, with average surprise about 0.69.
    A biased coin at ninety-ten is mostly guessable, with average surprise only about 0.33 — smaller.
    The completely deterministic alternation in the last section has average surprise of zero, because there is nothing to guess.
  </p>
  <table class="tbl small">
    <thead><tr><th>Toy distribution</th><th>Likelihood</th><th>Average surprise</th><th>Intuition</th></tr></thead>
    <tbody>
      <tr><td>Fair coin</td><td>Half and half</td><td>about 0.69</td><td>Most torn</td></tr>
      <tr><td>Biased coin</td><td>Ninety to ten</td><td>about 0.33</td><td>Mostly guessable</td></tr>
      <tr><td>Deterministic alternation</td><td>See A, always B</td><td>0</td><td>Nothing to guess</td></tr>
    </tbody>
  </table>
  <p>
    Training's penalty can never shed the uncertainty inherent in the data, so absolute scores across different datasets and different tokenizations are not directly comparable.
    If a score sits on a plateau for a long time, first ask whether it is already near this corpus's floor, then ask whether the model is too small.
  </p>
</section>

<div class="acc" data-t="Optional · Second pass: the penalty floor is the data's own uncertainty" data-badge="Optional">
  <div class="acc-body">
    <p>
      Read this on the second pass. The penalty equals the data's own uncertainty plus the extra paid for a skewed guess.
      The second part is never negative and is zero only when the guess is exactly right.
      So no matter how big the model, the penalty cannot go below the data's own uncertainty.
      Log units have two common names; the conversion differs only by a constant, so align units before comparing papers.
    </p>
  </div>
</div>

<h3>4. Scores become probabilities: only the gap matters</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you can now use \(-\ln p\) to compute the cost, but you have not asked where \(p\) comes from.
  <strong>What this section adds:</strong> the model's last layer emits raw scores; Softmax turns them into probabilities.
  <strong>How to read it:</strong> the key conclusion is one sentence — "only the gap matters"; the trick of subtracting the maximum at the end is an engineering detail you can skip on the first pass.
</p>
<p>
  The model first gives each candidate a raw score, high or low. Turning it into a probability cares only about the gap: how many points one beats another by,
  and the probability differs by the matching factor. Adding or subtracting the same amount from all scores changes nothing.
  Engineering exploits exactly this: subtract the maximum before converting, which avoids large-number overflow at the root.
</p>
<p>
  The learning signal is also one sentence: see how far the prediction is from the truth. When the model is confident but wrong, the adjustment is strongest;
  when it is nearly right, only a small tweak happens. Each training word emits a signal equal to that gap,
  and moving a small step in the opposite direction of the gap slowly tunes the scores.
</p>
<p>
  Input: a whole row of scores plus the position of the correct answer. Output: whether each score should go up or down, and by how much.
  Broken version: big adjustments are given only small moves, or overflow makes everything an outlier.
</p>

<div class="acc" data-t="Optional · Second pass: the gap is the adjustment" data-badge="Optional">
  <div class="acc-body">
    <p>
      Read this on the second pass. The smallest two-candidate example shows the whole mechanism: with a score gap of one, the probability ratio is about 2.7,
      and pushing the leader's score up a bit raises its probability by about twenty percent. Push up whoever the target is and push the others down.
      The strict derivation just writes this intuition in general form; you do not need it on the first pass.
    </p>
  </div>
</div>

<div class="quiz quiz-blank" data-ans="0.693" data-tol="0.01">
  <div class="qlabel">Fill in · Work it out</div>
  <p class="q">A two-class toy vocabulary has unnormalized scores \(z_1 = 0, z_2 = 0\). If the true target is item 1 (that is, \(y_1 = 1\)), what is the exact value of the cross-entropy loss \(\mathcal{L}\) for this prediction, given \(\mathcal{L} = -\ln p_1\)? (Give three decimals, e.g. 0.693)</p>
  <div class="blank-wrap">
    <input type="text" class="blank-input" placeholder="Enter the number and click submit to check..." />
    <button class="blank-btn">Submit</button>
    <span class="blank-feedback"></span>
  </div>
  <p class="why">
    First compute the Softmax probability: \(p_1 = \frac{e^0}{e^0 + e^0} = \frac{1}{2} = 0.5\). The cross-entropy loss is \(\mathcal{L} = -\ln(0.5) = \ln 2 \approx 0.693\). This is also the baseline loss of an untrained model guessing uniformly.
  </p>
</div>

<h3>5. Looked up or learned: the same table, two ways to get it</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you now have the full chain "scores → probabilities → adjustment," but you have not asked who stored that table.
  <strong>What this section adds:</strong> the same likelihood table has two implementations — count it, or let the model learn it.
  <strong>How to read it:</strong> with short contexts the two are almost identical, so do not rush to rank them; the gap only appears when the context gets longer.
</p>
<p>
  The lookup approach counts frequencies and normalizes them — honest, but it cannot store long contexts.
  The neural approach uses vectors and one layer of transformation to approximate the same table, with the benefit of handling unseen combinations because similar contexts yield similar guesses.
  On very short contexts the two work almost the same; what separates them is what happens when the context grows.
</p>
<p>
  Input: the preceding text. Output: the likelihood of the next word.
  Broken version: with short contexts both are equally good; once the context grows, the lookup table no longer fits and you have to use the learned one.
  The complete runnable comparison is in Appendix F, E1. Here just remember the trade-off.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>How this connects to everyday use: what temperature adjusts</h4>
  <p>
    The temperature in your chat box adjusts exactly how steep the likelihoods are. At very low temperature the model almost always picks the most likely word — the most rigid and most certain answer.
    At a moderate temperature candidates are spread out but still suspenseful, balancing reliability with inspiration. At very high temperature the likelihoods are flattened and the output turns into gibberish.
    So what the model outputs is never one definite sentence — it is a field of likelihoods that can be unfolded in different styles at any moment.
  </p>
</section>


<div class="acc" data-t="Paper and pencil: hand-compute a two-word Softmax and the cross-entropy residual gradient" data-badge="Grab a pen">
  <div class="acc-body">
    <p><strong>Setup:</strong> the vocabulary has only two candidates (word 1 and word 2). The model's hidden layer outputs unnormalized scores (logits) \(z = [2.0, 1.0]\). The true target is word 1, so the one-hot target vector is \(y = [1.0, 0.0]\). Get some scratch paper and work out these values:</p>
    <ol>
      <li><strong>Softmax probability conversion:</strong>
        \[ e^{z_1} = e^{2.0} \approx 7.389, \qquad e^{z_2} = e^{1.0} \approx 2.718 \]
        \[ \text{Sum } S = 7.389 + 2.718 = 10.107 \]
        \[ p_1 = \frac{7.389}{10.107} \approx 0.731, \qquad p_2 = \frac{2.718}{10.107} \approx 0.269 \]
      </li>
      <li><strong>Cross-entropy loss (in nats):</strong>
        \[ \mathcal{L} = -\sum_{i} y_i \ln p_i = -1.0 \times \ln(0.731) \approx -(-0.313) = 0.313\text{ nats} \]
      </li>
      <li><strong>Backward gradient of the loss with respect to the raw scores \(z\) (minimal residual \(\frac{\partial \mathcal{L}}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{y}\)):</strong>
        \[ \frac{\partial \mathcal{L}}{\partial z_1} = p_1 - y_1 = 0.731 - 1.0 = -0.269 \]
        \[ \frac{\partial \mathcal{L}}{\partial z_2} = p_2 - y_2 = 0.269 - 0.0 = +0.269 \]
      </li>
    </ol>
    <p><em>What you should notice:</em> from the gradient descent rule \(z \leftarrow z - \eta \nabla_z \mathcal{L}\), subtracting a negative gradient raises the target score \(z_1\) (pushed up), and subtracting a positive gradient lowers the distracting score \(z_2\) (pushed down). The two gradients sum to exactly zero (\(-0.269 + 0.269 = 0\)), which shows the conservation property on the Softmax probability simplex.</p>
  </div>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Why can an autoregressive model compute the loss for every position at once during training, but must write words one by one during generation?</p>
  <ul class="opts">
    <li>Because the model parameters are tiny</li>
    <li>Because multiple GPUs are used in parallel</li>
    <li data-ok>Because during training the whole sentence is known and the future is masked, while during generation the next word does not exist yet</li>
    <li>Because the data is used twice during training</li>
  </ul>
  <p class="why">
    During training the correct answers are fully known, and masking the future lets you compute every position at once. During generation there is no future to copy from, so you have to go serially.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Model A has a penalty of 2.1 on dataset 1, and model B has a penalty of 1.8 on dataset 2. Can you conclude B is stronger?</p>
  <ul class="opts">
    <li>Yes, the penalty is an absolute metric</li>
    <li>Yes, as long as the units match</li>
    <li data-ok>No: different datasets have different inherent uncertainty and different tokenizations</li>
    <li>No, you must convert to perplexity first before comparing</li>
  </ul>
  <p class="why">
    Part of the penalty is the data's own floor, and prose versus neatly formatted code have very different floors. Comparing absolute values mistakes how easy the data is for how capable the model is.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">In a single-step multiclass training step, which direction should each score move?</p>
  <ul class="opts">
    <li>All up</li>
    <li data-ok>The correct answer's score up, the others down, with a move proportional to the gap</li>
    <li>All down</li>
    <li>Scores stay put; only probabilities change</li>
  </ul>
  <p class="why">
    The adjustment is exactly the gap between prediction and truth. When you are confident but wrong, you move hardest; when you are nearly right, you only tweak.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Why do industrial implementations subtract the maximum from the whole row of scores before converting?</p>
  <ul class="opts">
    <li>To zero the mean and speed up convergence</li>
    <li>To turn negative numbers into positive ones</li>
    <li data-ok>Because a uniform shift changes nothing, and this keeps the conversion input from overflowing</li>
    <li>To make attention sparse</li>
  </ul>
  <p class="why">
    Shifting does not change the probabilities, but it keeps the exponent's input at or below zero, avoiding overflow into infinity at the root.
  </p>
</div>


<h3>6. Temperature, top-k and top-p: what each knob changes</h3>

<p>The model emits a whole probability table, not a sentence. The sampling parameters only decide how you draw from that table. Put the three common schemes side by side and they stop blurring together.</p>

<table class="tbl">
  <thead><tr><th>Scheme</th><th>What it does</th><th>When to use it</th></tr></thead>
  <tbody>
    <tr><td>Temperature \(T\)</td><td>divide logits by \(T\) before softmax: \(p_i=\mathrm{softmax}(z_i/T)\)</td><td>tune the overall conservative-to-creative setting</td></tr>
    <tr><td>top-k</td><td>keep only the \(k\) most likely candidates and renormalise</td><td>cut off tail nonsense</td></tr>
    <tr><td>top-p</td><td>accumulate from the top until total probability passes \(p\)</td><td>let the candidate count adapt to the distribution</td></tr>
  </tbody>
</table>

<p>The meaning of temperature is direct: \(T\to 0\) degenerates to argmax, \(T\to\infty\) to a uniform distribution. The usual 0.2 versus 1.0 is not "smarter", it is "willing to bet". Whether a temperature is right shows up in the variance across repeated samples on the same prompt, not in one output.</p>

<p>top-p is more common than top-k because it delegates the candidate count to the distribution: a confident model keeps two or three, a hesitant one keeps dozens. The price is one extra sort and accumulation, which matters under high concurrency.</p>

<div class="viz" data-viz="softmax"></div>

<h3>7. From bigram to n-gram: what smoothing patches</h3>

<p>A pure counting model gives zero probability to unseen contexts. Add-one smoothing adds a constant to every count: \(p(w\mid c)=\frac{\mathrm{count}(c,w)+1}{\mathrm{count}(c)+V}\). It keeps probabilities non-zero but hands a lot of mass to combinations that never appeared.</p>

<p>A better move is backoff: when \(\mathrm{count}(c,w)\) is small, give part of the mass to the shorter history \((w)\). That is "patching sparse high order with dense low order". Whether smoothing is adequate shows in two places: held-out perplexity, and whether generation produces combinations that are plainly ungrammatical.</p>

<h3>8. Perplexity cannot be compared across tokenizers</h3>

<p>Perplexity is average uncertainty per token. The same sentence is 40 tokens under BPE and 120 under characters, so the per-token average is a different quantity. "Model A has perplexity 8, model B has 12" only holds when the tokenizer is the same.</p>

<p>Across tokenizers you need bits per byte: convert cross-entropy from per-token to per-byte. For UTF-8 text the byte count is fixed, so the converted number has a common basis. That is why evaluation reports give both perplexity and bpb - the first for comparisons within a tokenizer family, the second for comparisons across tokenization schemes.</p>

<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Worked example: bpb conversion</h4>
  <p>A model has mean cross-entropy 2.0 nats over 1,000 tokens, covering 3,000 bytes of text. Convert to bits: \(2.0/\ln 2 \approx 2.89\) bits per token; divide by bytes per token \(3000/1000=3\) to get about 0.96 bits per byte. Below 1 means the model already beats a naive byte distribution.</p>
</section>

<h3>9. What one gradient update actually does</h3>

<p>Break one training step into its four actions; the order is fixed, and every framework stays inside them.</p>

<ol>
  <li><strong>Forward</strong>: feed a batch of tokens, compute logits layer by layer, then cross-entropy \(\mathcal{L}\) against the targets.</li>
  <li><strong>Backward</strong>: from \(\mathcal{L}\) apply the chain rule to get \(\partial\mathcal{L}/\partial\theta\) for every parameter.</li>
  <li><strong>Update</strong>: the optimizer turns gradients and history into a step. AdamW moves by roughly \(\eta\cdot\hat{m}/(\sqrt{\hat{v}}+\epsilon)\) plus weight decay.</li>
  <li><strong>Zero the gradients</strong>: reset accumulators and move to the next step.</li>
</ol>

<p>The part most easily ignored is the history in step three: a gradient of the same size does something different at step one and at step one thousand. That explains a common symptom - the same learning rate works early and oscillates later. The gradients did not grow; the second-moment estimate shrank, so the effective step grew.</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Historical marker, 2022</h4>
  <p>After 2022, "the same question gets a different answer each time" became the default product experience. The mechanism is the three knobs in this section: temperature sets the spread, top-p truncates the tail, and streaming makes the sampling visible. Understanding the knobs beats memorising one model's recommended values.</p>
</section>

`

});
