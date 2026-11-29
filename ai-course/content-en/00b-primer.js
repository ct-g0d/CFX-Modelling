/* content-en/00b-primer.js — Module P: Primer */

COURSE.registerEn({

  id: "mP",

  title: "Primer",

  tags: ["Beginner", "Must read", "Intuition first", "Karpathy style"],

  body: String.raw`
<p class="lead">
  This lecture covers just three things: how a model turns text into scores, how scores become probabilities, and how mistakes turn into progress.
  No code, no formula derivations, no hand calculations — just everyday language and real-life analogies.
  All the runnable code and step-by-step arithmetic live in Appendix F, the quick-reference appendix. Here we only build the intuition.
</p>

<h3>1. First, watch one full LLM request: what problem does each step solve?</h3>
<p>
  Think of the whole course as one observable pipeline. You send the model a prompt. It does not "understand" the text directly.
  Instead it goes through splitting, looking things up, computing, picking a word, and appending it to write again. Every later section just explains one gear in this pipeline.
</p>
<table class="tbl small">
  <thead><tr><th>What the user sees</th><th>What happens inside the model</th><th>Where this course covers it</th><th>Engineering issue to remember first</th></tr></thead>
  <tbody>
    <tr><td>You type a sentence</td><td>Text is cut into IDs</td><td>02 · Tokenization</td><td>Context length and cost depend on the number of IDs</td></tr>
    <tr><td>The model reads the context</td><td>IDs become vectors, then pass through layer after layer</td><td>03–04 · Attention / Transformer</td><td>Which pieces can read each other, and where VRAM goes</td></tr>
    <tr><td>The model offers candidates</td><td>Scores turn into how likely each next word is</td><td>01 / 08 · Probability / Inference</td><td>Why temperature and sampling change the style of the answer</td></tr>
    <tr><td>The model keeps writing</td><td>New words are appended to the context, looping until it stops</td><td>08 / 19 · Serving / Agents</td><td>Latency, caching, tool calls, and retries on failure</td></tr>
    <tr><td>You judge whether it really improved</td><td>Fixed task sets and metrics compare outputs</td><td>09 / 20 · Evaluation / Safety</td><td>You cannot take the model's word that it is done</td></tr>
  </tbody>
</table>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Real-world trace: typing one sentence into ChatGPT or Claude</h4>
  <p>
    Suppose you type <code>"The capital of France is"</code>. Five steps happen immediately under the hood:
    <strong>1. Split</strong> into 5 numeric IDs (tokens);
    <strong>2. Look up and run through layers</strong> to turn that context into a vector;
    <strong>3. Score (logits)</strong> every word in a ~100,000-word vocabulary (say <code>"Paris"</code> gets 9.2, <code>"Lyon"</code> gets 4.1, <code>"the"</code> gets 2.0);
    <strong>4. Turn scores into probabilities</strong> so <code>"Paris"</code> takes roughly 99.2%;
    <strong>5. During training, score the mistake</strong> — if an untrained model only gave <code>"Paris"</code> 10%, it receives a heavy penalty and works backward to nudge weights so <code>"Paris"</code> scores higher next time.
    The entire rest of this course simply zooms into each of those five steps.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>A math-free check to do first</h4>
  <p>
    Pick any model you use often. Record four runs of the same prompt: <strong>short context, long context, low temperature, high temperature</strong>. Note the input ID count, output ID count, elapsed time, and whether a retry was needed.
    These four numbers connect later to splitting, caching, sampling, and evaluation. Keep the ledger first, then look at the details — that way you are not floating in the air.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>How to read it the first time</h4>
  <p>
    On the first pass, read only the main text and skip every collapsible block marked optional. Take one sentence away from each section: what this gear does, why it must exist, what goes in, what comes out, and what it looks like when it breaks.
    Hands-on work and arithmetic are not in this lecture — go to Appendix F on the second pass.
  </p>
  <p>
    When you finish, you should be able to explain five things in your own words:
    <strong>(1)</strong> why you have to count backwards, downstream before upstream;
    <strong>(2)</strong> why a number split onto two paths contributes by adding, not overwriting;
    <strong>(3)</strong> why the model outputs likelihoods rather than one definite word;
    <strong>(4)</strong> why more wrong answers mean a bigger penalty, and wild guesses get punished harder;
    <strong>(5)</strong> why step size decides whether training stays steady, bounces sideways, or flies off.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Conclusion first: three sentences for the first pass</h4>
  <p>
    First: the penalty is a single total, and more wrong answers make it higher.
    Second: when one number flows into two branches at once, its total effect is the sum of the two contributions.
    Third: counting must run backwards — finish downstream before you touch upstream.
    Collapsible blocks marked optional are for the second pass; skipping them still leaves the later sections connected.
  </p>
</section>

<h3>2. The big picture: from a piece of text to one fine-tuning run</h3>
<div class="flow">
  <div class="nd">Natural language</div><div class="ar">→</div>
  <div class="nd">Sequence of IDs</div><div class="ar">→</div>
  <div class="nd">Vector lookup</div><div class="ar">→</div>
  <div class="nd hi">Network compute</div><div class="ar">→</div>
  <div class="nd">Raw scores</div><div class="ar">→</div>
  <div class="nd">Turned into probabilities</div><div class="ar">→</div>
  <div class="nd">Penalty computed</div><div class="ar">→</div>
  <div class="nd hi">Count backwards</div><div class="ar">→</div>
  <div class="nd">Small adjustment</div>
</div>
<p>
  This whole course takes that chain apart. Every new term you meet later is just a specific way of doing one box on this pipeline.
  The order matters more than the names: split first, then compute, then score, then turn into probabilities, then penalize, then adjust backwards.
</p>

<h3>3. The core intuition: the bill, the split, and counting backwards</h3>
<p>
  Imagine training as a teacher marking homework. The model hands in an answer, and the teacher gives one total penalty.
  A smaller penalty means a more accurate answer; a bigger one means more mistakes. That total is the number every later section tries to push down.
</p>
<ul>
  <li><strong>Splits add up.</strong> Picture a water pipe that forks into two smaller pipes in the middle.
    The effect of a change upstream on downstream equals the sum of the changes in the two small pipes.
    If you record only one, you miss the other pipe's contribution. It is the same when one number is shared by two paths in training: you must add the two backwards-pass contributions, not overwrite one with the other.</li>
  <li><strong>You must count backwards.</strong> Picture working out a class grade: first collect each group's score, then compute the whole class's score.
    Training works the same way — learn the downstream bill first, then go back and decide how much blame upstream carries. Reverse the order and upstream gets an incomplete bill.</li>
  <li><strong>The graph cannot have loops.</strong> If the computation contains a loop, values wait on each other forever and never finish.
    What looks like a loop is actually implemented by unrolling each step into its own copy, and the unrolled version is still a one-way chain.</li>
</ul>
<p>
  Input: every adjustable knob in the model plus the input text. Output: how much each knob affects the total penalty.
  Broken version: if a split records only one path, the adjustment is skewed; if the order is reversed, upstream gets an incomplete bill.
</p>

<div class="acc" data-t="Optional · Second pass: the strict version of branch-summing and backward order" data-badge="Optional">
  <div class="acc-body">
    <p>
      Read this part on the second pass. Branch-summing means: when one quantity affects several downstream paths, its effect on the total penalty is the sum of each path's contribution.
      Going backwards means: a position can be processed only after all of its downstream positions are done.
      In real frameworks, the first corresponds to accumulating instead of overwriting, and the second to visiting in reverse order. On the first pass, the pipe and grade-collecting analogies are enough.
    </p>
  </div>
</div>

<h3>4. Why the order cannot be reversed</h3>
<p>
  The forward pass is like cooking in order: prep, chop, into the pan, plate up — one step after another.
  The backward pass is counting backwards: first you learn the dish is too salty, then you ask whether it was the salt or the soy sauce.
  Only after downstream blame is split correctly can upstream get its right share.
  So the implementation always fixes the order first and then walks backwards. How you fix the order does not matter; what matters is not jumping the gun.
</p>
<p>
  Failure mode: if you rush the update upstream before downstream is fully collected, the upstream adjustment is wrong and training circles the same spot for a long time.
</p>

<h3>5. A handwritten toy engine and an industrial framework are the same thing</h3>
<p>
  In teaching, you write a minimal computation graph in a few dozen lines: each node remembers its own value,
  addition passes the incoming gradient straight back, multiplication passes it back scaled by the value on the other side, and the backward pass calls each rule in reverse.
  Mainstream frameworks do the same thing — they just pack thousands of numbers into one block and use hardware parallelism to make it fast.
  Understand pipe-splitting and backward grade-collecting, and you understand the shared core of both.
</p>
<p>
  Exactly how to write that toy engine, what every line does, and how to check it computes correctly are all in the Appendix F quick-reference appendix.
  This lecture does not ask you to open the code — knowing the inputs, outputs, and correspondence is enough.
</p>

<h3>6. From scores to probabilities to penalty</h3>
<p>
  The last layer gives each candidate word a raw score, which can be high or low and is not a probability.
  Then scores become probabilities: a bigger gap in scores means a bigger gap in probabilities; adding or subtracting the same amount from all scores changes nothing.
  Finally, look at how much probability the correct answer got: more means a smaller penalty, less means a bigger one.
</p>
<p>
  Two small numbers give you the feel: if the correct answer gets half the probability, the penalty for that step is about 0.69;
  if it gets only one percent, the penalty is about 4.61. The wilder the miss, the harder the punishment.
  When the correct answer's probability approaches zero, the penalty gets huge, which forces training to push that word's score up.
</p>
<p>
  Input: a whole row of scores plus the position of the correct answer. Output: one penalty number and which way each score should move.
  Broken version: the ones that should be pulled up are not, the ones that should be pushed down are not, and the model repeats the same mistake next time.
</p>
<p>
  The exact conversion from scores to probabilities and a full three-candidate example are in Appendix F. Here just remember the relationship between scores, probabilities, and penalty.
</p>

<h3>7. Step size decides whether you walk steadily, bounce, or fly off</h3>
<p>
  Adjusting parameters is like walking down a mountain in fog to find the lowest point: glance at the slope under your feet, take a step, glance again, take another.
  The slope tells you the direction; step size decides your fate.
</p>
<table class="tbl small">
  <thead><tr><th>Step</th><th>What you see</th><th>What it is like</th></tr></thead>
  <tbody>
    <tr><td>Small step</td><td>Slowly approach the lowest point — steady but slow</td><td>Tiny steps down the hill</td></tr>
    <tr><td>Edge-of-a-cliff step</td><td>Bounce back and forth across the lowest point, never settling</td><td>A stride that exactly clears the valley</td></tr>
    <tr><td>Big step</td><td>Each step goes further and you fly off; the score becomes an outlier</td><td>Missing a step and falling</td></tr>
  </tbody>
</table>
<p>
  Real training terrain is much steeper in some directions than others: a step that is fine here is already too big in another direction.
  That is the standard explanation for starting with small steps, warming up slowly, and for logs that look normal and then suddenly spike: you stepped into a very steep direction.
  The full trajectories of different step sizes in the same valley are in Appendix F for comparison.
</p>

<h3>8. Put it together into the full training loop</h3>
<p>
  All the gears above together make the minimal training loop. In everyday language it is six sentences:
  grab a batch of data, compute scores, turn them into probabilities and hand out the penalty, clear last time's old bill, work out each knob's blame backwards, then move a small step downhill.
  Repeat those six sentences and the penalty slowly drops.
</p>
<p>
  Input: a batch of input text with the matching correct answers. Output: all knobs, updated.
  Broken version: an uncleared old bill causes repeated accumulation, or too big a step makes the score fly off.
  The complete runnable loop is in Appendix F; here just remember the order of the six sentences.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>How this connects to industrial-scale training</h4>
  <p>
    The core of a handwritten toy engine and an industrial framework is the same: compute forward, split blame backward, then adjust in small steps.
    The only difference is engineering: pack huge numbers of values into blocks, compute them all at once on parallel hardware, and optimize memory and communication so the large model fits.
    So the analogies in this lecture do not go stale — every speedup and optimization you learn later just saves time or memory on the same chain.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Which of these is NOT something that must happen inside every small step of the training loop?</p>
  <ul class="opts">
    <li>Compute scores in the forward pass</li>
    <li>Compute the penalty</li>
    <li data-ok>Manually set an initial value for every parameter and check them one by one</li>
    <li>Compute blame backwards and update parameters</li>
  </ul>
  <p class="why">
    Initial values are set once, before training starts. Inside the loop there is only: get data, compute scores, score the penalty, clear the old bill, count backwards, move a small step.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">One number is sent down two downstream paths and they merge into a total penalty. How should that number's position be handled when counting backwards?</p>
  <ul class="opts">
    <li>Record only the path that arrives last</li>
    <li>Take the larger of the two paths</li>
    <li data-ok>Add the contributions of the two paths</li>
    <li>Only compute the left branch and ignore the right one</li>
  </ul>
  <p class="why">
    Split effects add up. If the later one overwrites the earlier one, a path is lost and the computed blame is incomplete.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Why must you wait until all downstream positions are done before computing the current one, when going backwards?</p>
  <ul class="opts">
    <li>To save memory</li>
    <li data-ok>Otherwise the bill received is incomplete and the blame passed upstream is missing pieces</li>
    <li>So the hardware can be fully parallel</li>
    <li>To prevent loops in the graph</li>
  </ul>
  <p class="why">
    Backward dependencies are the reverse of forward ones. Trigger your own backward pass too early and upstream receives an incomplete bill.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">You forget to clear the old bill between two consecutive training steps, or you set the step size too large. What are you most likely to see?</p>
  <ul class="opts">
    <li>Training slows down but the update direction is always more accurate</li>
    <li>Parameters stop updating and the penalty stays flat</li>
    <li data-ok>The uncleared bill accumulates again and skews the update; a step too big makes the penalty suddenly spike as an outlier</li>
    <li>The penalty instantly becomes zero and training is done</li>
  </ul>
  <p class="why">
    Not clearing the old bill adds last time's blame a second time, which pulls the update off course. Too big a step is like missing a step in the fog — you clear the valley and fly off, so a penalty that looked normal in the logs suddenly becomes an outlier. This is exactly the broken version described in section 7.
  </p>
</div>
<h3>9. Three formulas you should be able to derive</h3>

<p>Lecture 01 uses these three repeatedly. Derive them once here and you will not stop to look them up later.</p>

<p><strong>(1) The chain rule of conditional probability.</strong> From the definition \(p(a\mid b)=p(a,b)/p(b)\), split the joint distribution one factor at a time:</p>

\[ p(x_1,\dots,x_T)=\prod_{t=1}^{T}p(x_t\mid x_{\lt t}) \]

<p>That is exactly what a language model does: turn "generate a whole passage" into "generate one token at a time".</p>

<p><strong>(2) Cross-entropy and perplexity.</strong> For a sequence of length \(T\), the mean negative log-likelihood is</p>

\[ \mathcal{L}=-\frac{1}{T}\sum_{t=1}^{T}\log p(x_t\mid x_{\lt t}) \]

<p>Perplexity is \(\mathrm{PPL}=e^{\mathcal{L}}\). Read it as "how many equally likely candidates the model hesitates among".</p>

<p><strong>(3) The chain rule for derivatives.</strong> If \(L\) depends on an intermediate \(y\), and \(y\) depends on a parameter \(w\), then</p>

\[ \frac{\partial L}{\partial w}=\frac{\partial L}{\partial y}\cdot\frac{\partial y}{\partial w} \]

<p>Backpropagation is just this rule applied backwards over the computation graph. Nothing else is added.</p>

<h3>10. Three numbers to keep in your head</h3>

<p>Every cost estimate later starts from these.</p>

<table class="tbl">
  <thead><tr><th>Quantity</th><th>Typical value</th><th>What it is for</th></tr></thead>
  <tbody>
    <tr><td>Training compute per token</td><td>about \(6N\) FLOPs for \(N\) parameters</td><td>estimate total FLOPs and accelerator hours</td></tr>
    <tr><td>Training memory per parameter</td><td>about 16 bytes (bf16 weights plus fp32 moments)</td><td>decide whether a model fits on one device</td></tr>
    <tr><td>Attention compute</td><td>grows with the square of sequence length \(T\)</td><td>explain why long context is expensive</td></tr>
  </tbody>
</table>

<h3>11. Historical markers: 2012 to 2017</h3>

<p>The methods in this course did not appear from nowhere; they stand on five turns.</p>

<table class="tbl">
  <thead><tr><th>Year</th><th>Turn</th><th>What it left behind</th></tr></thead>
  <tbody>
    <tr><td>2012</td><td>Deep convolutional networks win large-scale image recognition</td><td>end-to-end training beats hand-crafted features</td></tr>
    <tr><td>2014</td><td>Sequence-to-sequence models with an early form of attention</td><td>one framework for variable-length input and output</td></tr>
    <tr><td>2015</td><td>Residual connections and batch normalisation</td><td>deep networks can be trained reliably</td></tr>
    <tr><td>2016</td><td>Reinforcement learning systems beat humans at board games</td><td>the search-plus-learning pattern</td></tr>
    <tr><td>2017</td><td>The Transformer paper</td><td>attention as the backbone; parallel training</td></tr>
  </tbody>
</table>

<p>Almost everything after 2017 can be read as adding constraints on the line "attention plus scale": positional encoding, sparsity, quantisation, and search at inference time.</p>

<h3>12. Probability and sampling: from logits to output</h3>

<p>Earlier we said the model emits a probability table. Where that table comes from and how it is used deserves a full pass, because every sampling parameter later builds on it.</p>

<p>Step one is scoring. The last layer gives a real number \(z_i\) for every vocabulary item, called a logit. A logit can be negative and has no upper bound, so it cannot be used as a probability.</p>

<p>Step two is normalisation. Softmax turns logits into positive numbers that sum to one:</p>

\[ p_i=\frac{\exp(z_i)}{\sum_j \exp(z_j)} \]

<p>Step three is picking. Take the largest probability (greedy) or draw randomly by probability (sampling). Greedy is stable but repetitive; sampling is varied but can drift - which is why temperature and top-p exist.</p>

<p>Of the three steps, the second is the one that breaks in code: \(\exp\) overflows for large inputs, so real implementations subtract the maximum logit first. The result is unchanged; the overflow disappears. You will see this trick in almost every inference stack.</p>

<h3>13. Vectors and matrices: get the dimension bookkeeping right</h3>

<p>Almost every bug inside a Transformer is a dimension mismatch. Three rules cover most of it.</p>

<table class="tbl">
  <thead><tr><th>Operation</th><th>Requirement</th><th>Result shape</th></tr></thead>
  <tbody>
    <tr><td>Matrix product \(AB\)</td><td>columns of \(A\) equal rows of \(B\)</td><td>rows of \(A\) by columns of \(B\)</td></tr>
    <tr><td>Transpose \(A^{\top}\)</td><td>none</td><td>rows and columns swapped</td></tr>
    <tr><td>Element-wise product</td><td>same shape on both sides</td><td>unchanged</td></tr>
  </tbody>
</table>

<p>Take one attention head: the query matrix \(Q\) has shape \(T\times d_k\) and the key matrix \(K\) the same, \(T\times d_k\). To score every pair you need \(QK^{\top}\), which gives \(T\times T\) - that \(T\times T\) is precisely the cost of "every position looking at every position", and the reason long context is expensive.</p>

<p>Multiply by the value matrix \(V\) of shape \(T\times d_v\): \(T\times T\) times \(T\times d_v\) gives \(T\times d_v\), back to sequence length by feature size. The whole attention is two matrix products and one softmax. There is no other magic.</p>

<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Worked example: 2x2 attention</h4>
  <p>Set \(T=2\), \(d_k=2\), \(Q=\begin{bmatrix}1&0\\0&2\end{bmatrix}\) and \(K=\begin{bmatrix}1&1\\0&1\end{bmatrix}\). First \(QK^{\top}=\begin{bmatrix}1&1\\0&2\end{bmatrix}\), then scale by \(\sqrt{d_k}=\sqrt{2}\) and softmax each row to get weights, then multiply \(V\). Pen and paper are enough, and after one pass every symbol in the formula has a known position.</p>
</section>

<h3>14. Gradient descent: why the learning rate comes first</h3>

<p>The gradient says which direction to move; the learning rate says how far. When both are wrong, tune the learning rate first, because its effect is more direct and easier to observe.</p>

<p>The plain update is \(\theta\leftarrow\theta-\eta\nabla\mathcal{L}(\theta)\). Too small and the loss crawls; too large and it bounces across the optimum or diverges. A practical test: multiply the rate by ten, run a hundred steps, and if the loss starts oscillating or turns into NaN you have crossed the boundary.</p>

<p>Real training rarely uses plain descent; it uses a momentum variant such as AdamW, which scales the step per parameter. The "learning rate" is then an upper bound rather than an absolute step, which is why numbers from different models are not comparable.</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>You should be able to answer</h4>
  <p>(1) Why can logits not be used as probabilities? (2) What shape is \(QK^{\top}\), and why is long context expensive? (3) What do too-large and too-small learning rates each look like? Three answers means you are ready for lecture one.</p>
</section>

`

});
