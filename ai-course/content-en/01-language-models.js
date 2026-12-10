/* content-en/01-language-models.js — Module 01: What a language model actually computes */

COURSE.registerEn({

  id: "m1",

  title: "What a language model computes",

  tags: ["Core", "Probability", "Must do"],

  body: String.raw`
<p class="lead">
  A large language model (LLM) never pulls a finished sentence out of storage. It writes <strong>one token at a time</strong>. Hand it <code>The capital of France is</code>, and it scores every single token in its vocabulary, turns those raw scores into probabilities, and picks what comes next. Chatting, reasoning, and translating languages are all that one loop running on repeat. This chapter unpacks the four mathematical gears that drive it: conditional probability, information theory (cross-entropy and perplexity), Softmax, and decoding. All key formulas are collected for quick lookup in Appendix C.
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core puzzle</h4>
  <p>
    Type <code>The capital of France is</code> and the model answers <code>Paris</code>—not because a lookup rule told it to, but because <code>Paris</code> won a 100,000-way probability race.
    How can a single error number steer billions of weights toward the right probabilities across every topic on Earth?
    That is the mechanism this chapter opens up.
  </p>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Learning goals: four things you can explain afterwards</h4>
  <p>
    <strong>(1)</strong> what next-token prediction computes as a chain of conditional probabilities;
    <strong>(2)</strong> what entropy, KL divergence, and cross-entropy loss measure, and why confident wrong guesses hurt logarithmically;
    <strong>(3)</strong> how to read perplexity and bits per byte (bpb), and why raw perplexity breaks across different tokenizers;
    <strong>(4)</strong> what Softmax, temperature, top-\(k\), and top-\(p\) adjust when turning raw scores into finished text.
  </p>
</section>

<h3>1. Writing one token at a time: the chain game</h3>
<p>
  Watch a chatbot stream a reply and you are seeing a strict one-way constraint in action: every new piece of text depends on everything written so far, and once emitted, it cannot be unsaid.
  A <strong>token</strong> is the model's atomic text unit—usually a common word (often with its leading space glued on, like <code>" Paris"</code>), a subword piece (<code>"token"</code> + <code>"ization"</code>), or punctuation. On average, one token is roughly three-quarters of an English word (we unpack tokenization in Chapter 02).
  This one-token-at-a-time loop is called <span class="t" data-tterm="Autoregressive generation" data-d="Generating a sequence one token at a time, where each new token is predicted from all preceding tokens and appended to the context.">autoregressive generation</span>.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definition</h4>
  <p><strong>Autoregressive generation</strong> predicts a sequence one token at a time, feeding each newly generated token back into the context to predict the next.</p>
</section>
<p>
  The model writes a sentence the way a relay team runs a race: each token hands the baton to the next.
  Mathematically, the chain rule of probability splits the probability of an entire sequence into a product of one-step conditional probabilities:
</p>
\[ P(w_1, w_2, \dots, w_T) = P(w_1)\,P(w_2 \mid w_1)\cdots P(w_T \mid w_1, \dots, w_{T-1}) = \prod_{t=1}^{T} P(w_t \mid w_{\lt t}) \]
<p>
  For instance, the chance of generating <code>"Cats sleep"</code> is simply \(P(\text{"Cats"}) \times P(\text{"sleep"} \mid \text{"Cats"})\).
  That factorization also explains the sharp speed divide between training and generation: during training, the whole sentence is already known, so every position can be scored in parallel (with future tokens hidden by <strong>causal masking</strong>); during generation, future tokens do not exist yet, so the model must emit them serially, one token at a time.
</p>
<p>
  At every step, the model reads only the preceding context and outputs a probability distribution over its entire vocabulary. Cut off that context—or let a masking flaw peek at future tokens—and those probabilities immediately warp.
</p>
<p>
  <strong>Concrete anchor</strong>: a classic phone keyboard's next-word bar and a frontier LLM writing a 2,000-word essay are playing the exact same chain game. The classic keyboard peeks back two or three words; the LLM conditions on tens or hundreds of thousands of tokens before placing its bet.
</p>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (2024): why frontier models insisted 9.11 is bigger than 9.9</h4>
  <p>
    In mid-2024, users noticed that flagship models—including GPT-4o, Claude 3.5 Sonnet, and Llama 3—routinely answered that <code>9.11</code> is larger than <code>9.9</code>.
    Two quirks collided: tokenizers split <code>9.11</code> into <code>9</code>, <code>.</code>, and <code>11</code> (priming an integer comparison against <code>9</code>), and across the open web <code>9.11</code> frequently follows <code>9.9</code> as a version number (<code>v9.9</code>, <code>v9.10</code>, <code>v9.11</code>) or a chapter-and-verse label, where "11" genuinely comes after "9."
    Because autoregressive generation commits one token at a time, that statistical prior nudged models to emit the wrong verdict first—and once that mistake sat in the context, every subsequent token conditioned on it and confidently fabricated a justification. Even modern reasoning models run this exact same loop—they simply spend extra autoregressive tokens as a scratchpad to verify <code>9.11</code> against <code>9.9</code> before committing to a final answer.
  </p>
</section>

<h3>2. Counting, n-grams, and why lookup tables hit a wall</h3>
<p>
  Before neural networks, language modeling was pure bookkeeping: scan the training text, count every word that ever followed a given context, and divide by the total.
  Surprisingly, on data it has already seen, raw counting is mathematically unbeatable. Try it on a toy corpus chanting <code>"Marco Polo Marco Polo..."</code>: every <code>"Marco"</code> is followed by <code>"Polo"</code> and every <code>"Polo"</code> by <code>"Marco"</code>, so the count table assigns 100% probability with zero guesswork.
</p>
<p>
  Early phone keyboards and 2000s speech recognizers actually ran on lookup tables like this—called <span class="t" data-tterm="n-gram" data-d="A contiguous sequence of n tokens whose next-token probabilities are estimated by counting occurrences in a corpus.">n-grams</span> (a <strong>bigram</strong> looks at 2-word pairs, conditioning on 1 previous word; a general \(n\)-gram looks back \(n-1\) words). The wall hits brutally fast once context stretches beyond a few words: with a 50,000-word vocabulary, there are \(50{,}000^5 \approx 3 \times 10^{23}\) possible 5-word phrases—already rivaling the number of stars in the observable universe. Any brand-new phrase (like <code>"purple penguins debug Python code"</code> or a newly coined product name) has count zero and receives zero probability.
</p>
<p>
  <strong>What smoothing patches (and where it still fails):</strong> Classic \(n\)-gram systems patched zero counts in two ways. <strong>Add-one (Laplace) smoothing</strong> adds \(1\) to every count:
</p>
\[ p(w \mid c) = \frac{\mathrm{count}(c, w) + 1}{\mathrm{count}(c) + V} \]
<p>
  where \(w\) is the candidate next word, \(c\) is the preceding context, and \(V\) is the total vocabulary size. That prevents hard zeros, but steals far too much probability mass for absurd combinations that never occur (with \(V = 50{,}000\), even a 100%-certain continuation seen 100 times gets crushed to \(101 / 50{,}100 \approx 0.2\%\)). A smarter fix is <strong>backoff</strong>: when \(\mathrm{count}(c, w)\) is small or zero, shift probability mass to a shorter context \(c'\) (for example, dropping the oldest word from <code>"the capital of"</code> to just <code>"capital of"</code>, or falling back from a bigram \(p(w \mid c)\) to the unigram frequency \(p(w)\))—blending reliable short-range counts with sparse long-range ones. Even with clever smoothing, however, lookup tables cannot generalize across long sentences. That is why we switch to neural networks: instead of memorizing a giant sparse table, a neural model places similar words into nearby continuous vectors so knowledge transfers automatically to combinations it has never seen.
</p>

<div class="acc" data-t="Optional · Second pass: why raw counting is optimal on seen data" data-badge="Optional">
  <div class="acc-body">
    <p>
      Fix a context \(c\); the goal is to maximize the product of likelihoods over the corpus subject to \(\sum_w p(w \mid c) = 1\).
      Using a Lagrange multiplier (or simply Gibbs' inequality from Section 3), the unique optimum is exactly the observed count divided by the row sum—counting, then normalizing. Smoothing deliberately trades a tiny drop in training likelihood for non-zero probability on unseen test text.
    </p>
  </div>
</div>

<h3>3. Information theory: entropy, KL divergence, cross-entropy, and perplexity</h3>
<p class="bridge">
  Counting shows what probabilities look like on short contexts, but to train a neural network we need one smooth error score that punishes confident wrong guesses hard and rewards accurate ones.
</p>
<p>
  Imagine betting on the next word in a sentence: guessing right when the answer was obvious tells you almost nothing, whereas getting blindsided by an event you gave only a 1% chance should sting.
  Information theory turns that intuition into a clean four-step ladder, comparing the true language distribution \(P\) against the model's predicted distribution \(Q\):
</p>
<ol>
  <li><strong>Self-information (surprisal):</strong> \(-\ln p\) measures how surprising a single outcome with probability \(p\) is. A certain event (\(p = 1\)) carries \(-\ln(1) = 0\) surprise; a \(50\%\) guess costs \(-\ln(0.5) \approx 0.693\); a \(1\%\) long shot jumps to \(-\ln(0.01) \approx 4.605\).</li>
  <li><span class="t" data-tterm="Entropy" data-d="The average self-information H(P) = -sum P(x) ln P(x) of a true distribution P, measuring its irreducible randomness."><strong>Entropy</strong></span> \(H(P)\) is the average surprisal under the true distribution \(P\) (using the convention \(0 \ln 0 = 0\)):
    \[ H(P) = -\sum_x P(x)\ln P(x) \]
    It sets the irreducible randomness floor baked into the language itself—no model can predict a fair coin better than 50/50.</li>
  <li><strong>KL divergence</strong> \(D_{\mathrm{KL}}(P \| Q)\) (Kullback–Leibler divergence) measures the <em>extra</em> surprisal you pay when your model's distribution \(Q\) drifts away from the truth \(P\):
    \[ D_{\mathrm{KL}}(P \| Q) = \sum_x P(x)\ln\frac{P(x)}{Q(x)} \]
  </li>
  <li><span class="t" data-tterm="Cross-entropy loss" data-d="The expected negative log-likelihood H(P, Q) = -sum P(x) ln Q(x) = H(P) + D_KL(P || Q) measuring how poorly a model's predicted probabilities Q match the true distribution P."><strong>Cross-entropy</strong></span> \(H(P, Q)\) is the average surprisal when outcomes come from \(P\) but you bet using \(Q\) (adding and subtracting \(\ln P(x)\) splits it cleanly):
    \[ H(P, Q) = -\sum_x P(x)\ln Q(x) = -\sum_x P(x)\ln P(x) + \sum_x P(x)\ln\frac{P(x)}{Q(x)} = H(P) + D_{\mathrm{KL}}(P \| Q) \]
  </li>
</ol>
<p>
  Notice how that one line of log algebra separates what you <em>cannot</em> fix from what you <em>can</em>. For a single observed next token \(x^*\) during training, the sample loss is \(\mathcal{L} = -\ln Q(x^*)\); averaged across a corpus drawn from \(P\), it equals \(H(P, Q) = H(P) + D_{\mathrm{KL}}(P \| Q)\). Because \(H(P)\) is fixed by the dataset, minimizing cross-entropy loss drives the avoidable mistake \(D_{\mathrm{KL}}(P \| Q)\) down toward zero.
</p>
<p>
  <strong>Concrete KL check:</strong> Suppose you are predicting a fair coin (\(P = [0.5, 0.5]\), whose irreducible entropy is \(H(P) = \ln 2 \approx 0.693\text{ nats}\)), but your model arrogantly bets \(Q = [0.9, 0.1]\). Its average cross-entropy jumps to \(H(P, Q) = -0.5\ln(0.9) - 0.5\ln(0.1) \approx 0.053 + 1.151 = 1.204\text{ nats}\)—meaning your model pays \(1.204 - 0.693 = \mathbf{0.511\text{ nats}}\) of pure avoidable KL penalty for its overconfidence.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Reference anchors: entropy of three coins</h4>
  <table class="tbl small">
    <thead><tr><th>Scenario</th><th>Probabilities</th><th>Entropy \(H(P)\)</th><th>Uncertainty</th></tr></thead>
    <tbody>
      <tr><td>Fair coin (uniform)</td><td>\([0.5, 0.5]\)</td><td>\(\ln 2 \approx 0.693\text{ nats}\)</td><td>Maximum uncertainty</td></tr>
      <tr><td>Loaded coin</td><td>\([0.9, 0.1]\)</td><td>\(\approx 0.325\text{ nats}\)</td><td>Mostly predictable</td></tr>
      <tr><td>Rigged coin (deterministic)</td><td>\([1.0, 0.0]\)</td><td>\(0\text{ nats}\)</td><td>Zero randomness</td></tr>
    </tbody>
  </table>
  <p>
    Because \(H(P, Q) = H(P) + D_{\mathrm{KL}}(P \| Q) \ge H(P)\), training can push \(D_{\mathrm{KL}}\) toward zero but can never push loss below the dataset's entropy floor \(H(P)\).
  </p>
</section>

<p>
  Exponentiating the mean per-token cross-entropy \(\bar{\mathcal{L}}\) gives <span class="t" data-tterm="Perplexity" data-d="The exponentiated mean cross-entropy loss PPL = exp(L), equal to the effective number of equally likely choices at each token."><strong>perplexity</strong></span>: \(\mathrm{PPL} = e^{\bar{\mathcal{L}}}\). Read \(\mathrm{PPL} = 10\) as "on average, the model is as uncertain as someone guessing uniformly among 10 equally likely tokens."
</p>
<p>
  <strong>Why perplexity cannot be compared across tokenizers:</strong> Perplexity measures uncertainty <em>per token</em>—and two tokenizers do not agree on what a token is. The exact same sentence might take 40 tokens under a large Byte-Pair Encoding (BPE) vocabulary and 120 tokens under character splitting, so per-token averages are measuring different slices of text. Saying "Model A has perplexity 8, Model B has 12" is valid <em>only</em> when both models share the exact same dataset and tokenizer.
</p>
<p>
  To compare across different tokenizers, switch to <strong>bits per byte (bpb)</strong>: convert total cross-entropy into bits and divide by the raw UTF-8 byte count of the text. Because UTF-8 byte length is fixed regardless of how a model slices its vocabulary, bpb puts every tokenizer family on the exact same ruler.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild (2023–2026): why jumping from 32k to 262k vocabularies broke raw perplexity</h4>
  <p>
    Between 2023 and 2026, open-weight models expanded their vocabularies dramatically: Llama 2 used 32,000 tokens, Llama 3 jumped 4× to 128,256, Qwen 2.5 and Qwen 3 used ~152,000, Llama 4 climbed to 202,048, and Gemma 2 and Gemma 3 reached 256,000 and 262,144 (more than 8× Llama 2).
    Packing more characters into each token shrinks sequence length and speeds up inference, but it also forces the model to choose from a much larger menu at every step—which often pushes raw per-token perplexity <em>up</em> even when the model compresses the exact same text <em>better</em> in bits per byte.
    Comparing Llama 2's raw perplexity directly against Llama 4's or Gemma 3's is therefore meaningless; only byte-normalized metrics put different tokenizer families on the same scale.
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Worked example: converting loss to bits per byte (bpb)</h4>
  <p>
    A model achieves mean cross-entropy \(\bar{\mathcal{L}} = 2.0\text{ nats}\) over \(1{,}000\) tokens covering \(3{,}000\) UTF-8 bytes of English text.
    Convert nats to bits by dividing by \(\ln 2 \approx 0.693\): \(2.0 / \ln 2 \approx 2.89\text{ bits per token}\).
    Since each token averages \(3{,}000 / 1{,}000 = 3\) bytes, divide by \(3\) to get \(\mathbf{0.96\text{ bits per byte}}\).
    A naive uniform guess over all 256 byte values costs \(\log_2(256) = 8\text{ bpb}\) (and everyday <code>gzip</code> compression on English sits around \(2.5\text{–}3\text{ bpb}\)), so dropping below \(1.0\text{ bpb}\) means the model compresses text by more than 8×—predicting each byte with less than a single coin-flip's worth of surprise.
  </p>
</section>

<div class="acc" data-t="Optional · Second pass: Gibbs' inequality and log units (nats vs bits)" data-badge="Optional">
  <div class="acc-body">
    <p>
      By <strong>Gibbs' inequality</strong> (using \(\ln u \le u - 1\) with equality only at \(u = 1\)), KL divergence is always non-negative: \(D_{\mathrm{KL}}(P \| Q) \ge 0\), reaching zero if and only if \(Q = P\). Thus the theoretical lower bound of training loss is the data's true entropy \(H(P)\). Natural logarithms (\(\ln\)) measure information in <strong>nats</strong>, whereas \(\log_2\) measures in <strong>bits</strong> (\(1\text{ nat} = 1/\ln 2 \approx 1.443\text{ bits}\)); always check the log base and tokenizer before comparing numbers across papers.
    </p>
  </div>
</div>

<h3>4. Scores become probabilities: Softmax and the prediction-error gradient</h3>
<p class="bridge">
  Cross-entropy expects valid probabilities between \(0\) and \(1\) that sum to \(1\), yet a neural network's final linear layer outputs raw, unbounded real numbers.
</p>
<p>
  Before any probability exists, the model's final linear layer assigns every token in its vocabulary an arbitrary real score—positive, negative, or huge—called <span class="t" data-tterm="Logits" data-d="Unnormalized real-valued scores produced by the model's final layer before conversion into probabilities.">logits</span> \(z_i \in (-\infty, +\infty)\). To turn that vector of raw scores into a clean probability distribution, we pass it through <span class="t" data-tterm="Softmax" data-d="A function that exponentiates logits and divides by their sum, mapping arbitrary real scores into positive probabilities that sum to 1.">Softmax</span>:
</p>
\[ p_i = \frac{e^{z_i}}{\sum_j e^{z_j}} \]
<p>
  Notice two workhorse properties. First, Softmax cares only about the <em>gaps</em> between scores, never their absolute height: subtracting any constant \(c\) from every logit multiplies both numerator and denominator by \(e^{-c}\) (adding \(c\) multiplies by \(e^{c}\)), which cancels cleanly without changing the mathematical result at all. Production implementations exploit this shift-invariance by subtracting \(\max_j z_j\) before exponentiating, keeping every exponent \(\le 0\) so the exponentials never overflow to infinity.
</p>
<p>
  Second, pairing Softmax with cross-entropy produces a remarkably clean gradient. Write the true next token as a <strong>one-hot vector</strong> \(\mathbf{y}\) (\(1\) at the true token's slot, \(0\) everywhere else). Then the gradient of the loss with respect to the logits is simply the <strong>prediction error</strong>:
</p>
\[ \frac{\partial \mathcal{L}}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{y} \]
<p>
  Confident and wrong? The error hits hard (near \(-1\) on the missed target). Nearly right? Just a gentle nudge—lifting the true token's logit while pushing every competing token down in exact proportion to its probability mass.
</p>

<div class="acc" data-t="Optional · Second pass: 3-line calculus derivation of ∂L/∂z = p - y" data-badge="Optional">
  <div class="acc-body">
    <p>
      Let \(k\) be the index of the true token. Substitute Softmax into \(\mathcal{L} = -\ln p_k\):
      \[ \mathcal{L} = -\ln\frac{e^{z_k}}{\sum_j e^{z_j}} = -z_k + \ln\left(\sum_j e^{z_j}\right) \]
      Differentiate with respect to any logit \(z_i\) using the chain rule \(\frac{d}{du}\ln u = \frac{1}{u}\):
      \[ \frac{\partial \mathcal{L}}{\partial z_i} = -\mathbf{1}_{i=k} + \frac{e^{z_i}}{\sum_j e^{z_j}} = p_i - y_i \]
      For the true token (\(i = k\)), that gives \(p_k - 1 \le 0\) (push \(z_k\) up); for every rival token (\(i \ne k\)), it gives \(p_i \ge 0\) (push \(z_i\) down).
    </p>
  </div>
</div>

<div class="acc" data-t="Paper and pencil: hand-compute a two-word Softmax and its error gradient" data-badge="Grab a pen">
  <div class="acc-body">
    <p><strong>Setup:</strong> a two-word toy vocabulary has logits \(\mathbf{z} = [2.0, 1.0]\) from the model's final linear layer, and the true target is word 1 (\(\mathbf{y} = [1.0, 0.0]\)). Work out all three steps:</p>
    <ol>
      <li><strong>Softmax probabilities:</strong>
        \[ e^{2.0} \approx 7.389, \qquad e^{1.0} \approx 2.718, \qquad \text{Sum} = 10.107 \]
        \[ p_1 = \frac{7.389}{10.107} \approx 0.731, \qquad p_2 = \frac{2.718}{10.107} \approx 0.269 \]
      </li>
      <li><strong>Cross-entropy loss (in nats):</strong>
        \[ \mathcal{L} = -\ln(0.731) \approx 0.313\text{ nats} \]
      </li>
      <li><strong>Clean error gradient (\(\frac{\partial \mathcal{L}}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{y}\)):</strong>
        \[ \frac{\partial \mathcal{L}}{\partial z_1} = 0.731 - 1.0 = -0.269, \qquad \frac{\partial \mathcal{L}}{\partial z_2} = 0.269 - 0.0 = +0.269 \]
      </li>
    </ol>
    <p><em>What you should notice:</em> under gradient descent \(\mathbf{z} \leftarrow \mathbf{z} - \eta \nabla_{\mathbf{z}} \mathcal{L}\) (with learning rate \(\eta \gt 0\)), subtracting \(-0.269\) raises the target score \(z_1\), and subtracting \(+0.269\) lowers the competing score \(z_2\). The gradients sum to exactly zero (\(-0.269 + 0.269 = 0\)) because probability mass is conserved: every bit of probability pushed onto the right answer must be pulled off the wrong ones.</p>
  </div>
</div>

<div class="quiz quiz-blank" data-ans="1.386" data-tol="0.01">
  <div class="qlabel">Work it out</div>
  <p class="q">A four-word toy vocabulary has tied logits \(z_1 = z_2 = z_3 = z_4 = 0\). If the true target is word 1 (\(y_1 = 1\)), what is the cross-entropy loss (in nats) \(\mathcal{L} = -\ln p_1\) rounded to three decimal places (e.g., 1.234)?</p>
  <div class="blank-wrap">
    <input type="text" class="blank-input" placeholder="Enter your answer..." />
    <button class="blank-btn">Submit</button>
    <span class="blank-feedback"></span>
  </div>
  <p class="why">
    All four exponentials equal \(e^0 = 1\), so Softmax gives uniform probabilities \(p_1 = \frac{1}{4} = 0.25\). The cross-entropy loss is \(\mathcal{L} = -\ln(0.25) = \ln 4 \approx 1.386\text{ nats}\)—the exact starting loss of an untrained model guessing uniformly among 4 tokens (and \(\ln V\) for a vocabulary of size \(V\)).
  </p>
</div>

<h3>5. From lookup tables to neural networks: what one training step does</h3>
<p class="bridge">
  Now that we have the full loop from raw logits to Softmax probabilities to the \(\mathbf{p} - \mathbf{y}\) gradient, look at how a neural language model replaces an \(n\)-gram table and updates its weights.
</p>
<p>
  A lookup table counts exact context matches—accurate on 1- or 2-word histories, helpless on full paragraphs. A neural language model replaces that giant table by passing token IDs through four smooth stages: <strong>learned embedding vectors \(\to\) stacked hidden layers that mix context \(\to\) a final linear layer producing logits \(\to\) Softmax</strong>. Because similar words and contexts land near each other in vector space, patterns learned on one phrasing generalize automatically to brand-new sentences.
</p>
<p>
  Strip away the distributed-training machinery, and every training step updates the model's weights \(\theta\) through the same four-beat cycle—always in this order:
</p>
<ol>
  <li><strong>Forward:</strong> feed a batch of tokens through the network to compute logits, then measure cross-entropy loss \(\mathcal{L}\) against the true next tokens.</li>
  <li><strong>Backward:</strong> starting from \(\mathcal{L}\), run backpropagation (the chain rule) to compute the gradient \(\nabla_\theta \mathcal{L}\) for every weight.</li>
  <li><strong>Update:</strong> step every weight downhill in the negative gradient direction. Basic gradient descent uses \(\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}\) (with learning rate \(\eta\)); modern optimizers like <strong>AdamW</strong> keep a rolling average of recent gradients (momentum), divide by each weight's running root-mean-square gradient scale, and gently shrink weights toward zero (weight decay).</li>
  <li><strong>Zero the gradients:</strong> clear the gradient buffers so the next step starts clean.</li>
</ol>
<p>
  One sleeper detail hides inside AdamW's adaptive scaling: an identical raw gradient produces a very different weight update depending on that weight's recent history. That explains a classic training mystery—a learning rate that looked completely calm early on can suddenly start oscillating later. The raw gradients did not necessarily blow up; a quiet stretch of small gradients shrank a weight's running root-mean-square gradient scale, shrinking the adaptive denominator and silently amplifying its effective step size when steeper gradients arrive. (We unpack AdamW's full equations in Chapter 05.)
</p>

<h3>6. Decoding: turning a probability landscape into text</h3>
<p class="bridge">
  Training produces a probability distribution over the entire vocabulary—not a finished sentence. At generation time, decoding rules decide how boldly or conservatively to draw from that distribution.
</p>
<p>
  Why does asking the exact same prompt twice yield two different replies—and why can one bad setting turn a sharp assistant into a rambling poet?
  Because what a language model actually outputs is never one fixed sentence; it is a <em>probability landscape</em> that can be unfolded rigidly or imaginatively depending on three decoding controls: <span class="t" data-tterm="Temperature" data-d="A positive divisor T applied to logits before Softmax; lower T sharpens the distribution toward the top token while higher T flattens it.">temperature</span>, <strong>top-\(k\)</strong>, and <span class="t" data-tterm="Top-p (nucleus) sampling" data-d="Sampling only from the smallest set of top-ranked tokens whose cumulative probability reaches threshold p.">top-\(p\) (nucleus) sampling</span>.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Temperature (\(T \gt 0\))</strong> is a positive divisor applied to every logit before Softmax, sharpening the distribution toward the top token when \(0 \lt T \lt 1\) and flattening it when \(T \gt 1\).</p>
  <p><strong>Top-\(p\) (nucleus) sampling</strong> keeps only the smallest set of highest-probability tokens whose cumulative probability reaches \(p\), then renormalizes.</p>
</section>
<p>
  In plain terms, temperature dials how bold the gamble is, while top-\(k\) and top-\(p\) chop off the weird long tail before rolling the dice:
</p>

<table class="tbl small">
  <thead><tr><th>Control</th><th>What it does</th><th>When to use it</th></tr></thead>
  <tbody>
    <tr><td>Temperature \(T\)</td><td>Divide logits by \(T\) before Softmax: \(p_i = \dfrac{e^{z_i/T}}{\sum_j e^{z_j/T}}\)</td><td>Tune the overall conservative-to-creative spread</td></tr>
    <tr><td>Top-\(k\)</td><td>Keep only the \(k\) most likely candidates and renormalize</td><td>Put a hard cap on tail nonsense</td></tr>
    <tr><td>Top-\(p\)</td><td>Keep top candidates until their cumulative probability reaches \(p\), then renormalize</td><td>Let the candidate pool adapt automatically to confidence</td></tr>
  </tbody>
</table>

<p>
  Watch temperature act on our earlier two-word logits \(\mathbf{z} = [2.0, 1.0]\): at \(T = 1.0\), the probabilities are \([0.731, 0.269]\); cool it to \(T = 0.5\) (doubling the logit gap to \(2.0\)) and the leader surges to \([0.881, 0.119]\); heat it to \(T = 2.0\) (halving the gap to \(0.5\)) and it flattens toward a coin flip at \([0.622, 0.378]\). As \(T \to 0^{+}\), Softmax collapses to deterministic greedy choice; as \(T \to \infty\), everything flattens to uniform noise. Turning temperature down from \(1.0\) to \(0.2\) does not make the model "smarter"—it simply makes it less willing to gamble. In practice, even \(T = 0\) can still vary across cloud API runs: Thinking Machines Lab showed in 2025 that standard GPU kernels change floating-point summation order with server batch size, causing greedy decoding to diverge unless batch-invariant kernels are used.
</p>
<p>
  Top-\(p\) beats fixed top-\(k\) in most chat systems because its candidate pool breathes with the model's certainty: when the next word is obvious (<code>The capital of France is</code>), it keeps only one or two choices; when the prompt is open-ended (<code>Once upon a time there was a</code>), it keeps dozens. The trade-off is one extra sort and cumulative sum per step. A newer alternative, <strong>min-\(p\) sampling</strong> (widely adopted in vLLM, Hugging Face, and <code>llama.cpp</code> after its ICLR 2025 presentation), sets a dynamic floor proportional to the top token's probability (\(p_i \ge \alpha \, p_{\max}\)), keeping high-temperature outputs coherent where top-\(p\) still admits low-probability tail junk. In the figure below, entropy \(H\) is reported in bits (\(\log_2\)), so the effective number of equally likely choices is \(2^H\)—the exact same perplexity idea as \(e^{\bar{\mathcal{L}}}\) from Section 3, just in bits rather than nats.
</p>

<div class="viz" data-viz="softmax"></div>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (Feb 2024): ChatGPT's "gibberish meltdown" and sampling collapse</h4>
  <p>
    On February 20, 2024, ChatGPT users worldwide watched GPT-4 abruptly dissolve into surreal Spanglish and looping nonsense—answering ordinary prompts with lines like <em>"the cogs en la tecla might get a bit whimsical"</em> or repeating <em>"Happy listening!"</em> dozens of times.
    OpenAI's postmortem traced the outage not to corrupted model weights, but to an inference-kernel optimization bug under certain GPU configurations that caused the model to select slightly wrong token IDs from its vocabulary.
    Even when the neural network's logits were healthy, picking the wrong token IDs—and feeding those corrupted tokens straight back into the autoregressive loop—caused the output to snowball into nonsense within a few steps.
  </p>
  <p>
    You can trigger a milder version yourself with decoding settings alone: push temperature too high or leave top-\(p\) wide open and rare tail tokens hijack the sentence; clamp temperature to zero on open-ended prompts and the model can lock into verbatim repetition loops. That is why DeepSeek-R1's release card explicitly recommends \(T = 0.6\) and top-\(p = 0.95\) rather than greedy decoding, preventing infinite repetition loops inside long reasoning chains.
    The model only supplies the probability landscape—decoding is the thin bridge that turns it into coherent text.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Why can an autoregressive model compute the loss for every position in parallel during training, yet must emit tokens one by one during generation?</p>
  <ul class="opts">
    <li>Because training predicts only the final token of each sentence, whereas generation predicts every word</li>
    <li>Because training skips Softmax normalization across the vocabulary, whereas generation computes full probabilities</li>
    <li>Because training evaluates tokens independently without context, whereas generation conditions on preceding tokens</li>
    <li data-ok>Because training already has the full target sequence (with causal masking), whereas generation must sample step by step</li>
  </ul>
  <p class="why">
    During training, every ground-truth token is already on the table, and causal masking hides future positions so all positions compute in one parallel pass. During generation, token \(t+1\) cannot be predicted until token \(t\) has been sampled.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Why does add-one (Laplace) smoothing break down badly on an \(n\)-gram language model with a large vocabulary such as \(V = 50{,}000\)?</p>
  <ul class="opts">
    <li data-ok>Adding \(V\) to the denominator shifts massive probability mass onto thousands of absurd unseen combinations</li>
    <li>Adding \(1\) to every token count makes the conditional probabilities sum to strictly more than \(1\)</li>
    <li>Adding \(1\) to rare counts zeroes out frequent bigrams whenever a context appears more than \(100\) times</li>
    <li>Adding \(1\) requires storing a dense neural embedding vector for every rare word in the lookup table</li>
  </ul>
  <p class="why">
    Add-one smoothing divides \(\mathrm{count}(c, w) + 1\) by \(\mathrm{count}(c) + V\). With \(V = 50{,}000\), even a 100%-certain continuation seen 100 times collapses to \(101 / 50{,}100 \approx 0.2\%\) while 99.8% of the probability mass leaks to unseen junk.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Model A has a validation cross-entropy loss of \(2.1\) nats on Dataset 1, and Model B has \(1.8\) nats on Dataset 2 (same tokenizer). Can you conclude Model B is stronger?</p>
  <ul class="opts">
    <li>Yes: because both losses use nats and the same tokenizer, the lower number proves higher capability</li>
    <li>Yes: a smaller cross-entropy guarantees a strictly smaller KL divergence \(D_{\mathrm{KL}}(P \| Q)\) on any corpus</li>
    <li data-ok>No: different datasets have different irreducible entropy floors \(H(P)\), making raw losses incomparable across corpora</li>
    <li>No: you must first exponentiate both losses into perplexity so they sit on a linear comparison scale</li>
  </ul>
  <p class="why">
    Cross-entropy splits as \(H(P, Q) = H(P) + D_{\mathrm{KL}}(P \| Q)\). Formulaic boilerplate and open-ended prose have completely different entropy floors \(H(P)\), so a lower loss on an easier dataset does not mean a stronger model.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Two language models are evaluated on the exact same English test text, but Model A uses a 32k tokenizer and Model B uses a 256k tokenizer. Which metric gives a fair comparison?</p>
  <ul class="opts">
    <li>Raw per-token perplexity, because both models are scored on the exact same English test document</li>
    <li data-ok>Bits per byte (bpb), because UTF-8 byte count stays fixed regardless of how tokenizers split text</li>
    <li>Mean per-token cross-entropy in nats, because natural logarithms remove scaling bias from vocabulary size</li>
    <li>Perplexity divided by vocabulary size (\(\mathrm{PPL}/V\)), because larger vocabularies scale uncertainty linearly</li>
  </ul>
  <p class="why">
    A larger vocabulary packs more characters into each token and chooses from a larger menu per step, distorting per-token perplexity and nats/token. Normalizing total bits by raw UTF-8 bytes puts every tokenizer on the exact same ruler.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">In a single training step with Softmax and cross-entropy, what direction and magnitude does the negative gradient \(-(\mathbf{p} - \mathbf{y})\) give for each logit?</p>
  <ul class="opts">
    <li data-ok>Up on the true token (by \(1 - p_y\)) and down on every rival token (by \(p_i\)), summing to zero</li>
    <li>Up on the true token (by \(1 - p_y\)), while leaving every competing rival token's logit completely untouched</li>
    <li>Up equally on every token with probability above \(0.5\) and down equally on every token below \(0.5\)</li>
    <li>Down on the true token whenever it already has the highest score, to prevent overconfident logits</li>
  </ul>
  <p class="why">
    Because \(\frac{\partial \mathcal{L}}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{y}\), the negative gradient is \(+(1 - p_y)\) on the true target and \(-p_i\) on every rival token \(i \ne y\). These adjustments sum to \((1 - p_y) - \sum_{i \ne y} p_i = 0\) because probability mass is conserved.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">Why do production implementations subtract \(\max_j z_j\) from every logit before computing Softmax?</p>
  <ul class="opts">
    <li>Subtracting the maximum centers the logit vector around zero mean, accelerating gradient descent</li>
    <li>It shifts every negative logit into a positive number so floating-point underflow cannot occur</li>
    <li>It rescales the logit vector to unit variance so every vocabulary slot receives equal gradient weight</li>
    <li data-ok>Shifting all logits by a constant leaves Softmax unchanged while keeping exponents \(\le 0\) to prevent overflow</li>
  </ul>
  <p class="why">
    Subtracting \(c = \max_j z_j\) multiplies both numerator and denominator by \(e^{-c}\), which cancels out identically—while guaranteeing every shifted exponent is at most \(0\) (\(e^0 = 1\)), eliminating overflow to infinity altogether.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">Under AdamW with a fixed learning rate, a weight behaves calmly around step 100 but starts oscillating around step 1,000 without raw gradients exploding. What most likely happened?</p>
  <ul class="opts">
    <li>Stale gradients accumulated across earlier batches because the optimizer skipped zeroing logit buffers</li>
    <li data-ok>A quiet stretch shrank its running root-mean-square gradient scale, amplifying effective steps when steeper gradients returned</li>
    <li>Decoupled weight decay grew exponentially after step 500, reversing the sign of every weight update</li>
    <li>Cross-entropy loss dropped below the dataset's entropy floor \(H(P)\), causing negative KL divergence</li>
  </ul>
  <p class="why">
    AdamW divides each weight's update by its running root-mean-square gradient scale. After a quiet period of tiny gradients, that denominator shrinks, silently amplifying the effective step size when larger gradients arrive later.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 8</div>
  <p class="q">Why do most chat systems prefer top-\(p\) (nucleus) sampling over a fixed top-\(k\) cutoff?</p>
  <ul class="opts">
    <li>Top-\(p\) avoids sorting vocabulary probabilities at each step, making decoding faster than top-\(k\)</li>
    <li>Top-\(p\) guarantees deterministic identical replies on repeated runs without cooling temperature toward zero</li>
    <li data-ok>Top-\(p\) adapts the candidate pool to confidence—keeping few choices when certain and more when open-ended</li>
    <li>Top-\(p\) rescales raw logits before Softmax so rare vocabulary tokens never receive non-zero probability</li>
  </ul>
  <p class="why">
    A fixed top-\(k\) (say \(k = 40\)) either keeps 38 near-zero junk tokens in the pool for an obvious context like <code>The capital of France is</code> or cuts off valid continuations in a creative prompt. Top-\(p\) lets the candidate count expand and contract naturally with entropy.
  </p>
</div>

`

});
