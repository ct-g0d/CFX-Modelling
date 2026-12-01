/* content-en/17-reasoning.js — Module 17: Reasoning Models and Test-Time Compute */

COURSE.registerEn({

  id: "m17",

  title: "Test-Time Compute",

  tags: ["Advanced", "Reasoning", "Practical"],

  body: String.raw`
<p class="lead">
  Same problem, same model — simply letting it "think a bit longer" can push accuracy from 30% past 90%.
  That isn't magic: it turns <strong>a single forward pass</strong> into <strong>a filtered search</strong>.
  This module explains three things cleanly: why thinking longer helps, when it saturates, and the token and VRAM bills you pay for it.
</p>

<h3>1. First, turn "reasoning" into a verifiable task</h3>
<p>
  The value of test-time compute isn't getting the model to write a longer scratchpad; it is <strong>spending extra compute for a higher verifiable success rate</strong>.
  First pick tasks that have an explicit answer or a grader, then decide whether to add multi-sampling, voting, search, or process rewards; open-ended writing usually just gets more expensive without automatically becoming more reliable.
</p>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Four numbers before any search formula</h4>
  <table class="tbl small">
    <thead><tr><th>Number</th><th>Meaning</th><th>What it decides</th></tr></thead>
    <tbody>
      <tr><td>Single-sample accuracy (p)</td><td>Probability that one independent sample gets it right</td><td>Whether multi-sampling even has headroom</td></tr>
      <tr><td>Verifier accuracy (q)</td><td>How well the grader separates right from wrong</td><td>Whether search ends up amplifying verifier mistakes</td></tr>
      <tr><td>Cost per attempt (c)</td><td>Latency, tokens, or GPU time</td><td>Whether adding more samples is worth it</td></tr>
      <tr><td>Fixed task set</td><td>The exact same repeatable batch of questions</td><td>Separating real capability gains from luck</td></tr>
    </tbody>
  </table>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Entry point for beginners</h4>
  <p>
    <strong>Core mechanism</strong>: standard autoregressive decoding (System 1) produces an answer in a single forward trajectory, whereas test-time compute models allocate extra inference compute to generate intermediate reasoning chains (CoT), sample multiple candidate paths (Best-of-N / majority voting), or run tree search (MCTS) guided by a verifier.<br />
    <strong>Theoretical boundary</strong>: test-time compute cannot invent knowledge the base model assigns zero probability to (outside the policy's <strong>support</strong>); it amplifies accuracy by searching within the model's existing distribution, bounded by the single-sample success rate \(p\) and verifier accuracy.<br />
    <strong>By the end, you can answer</strong>: when should you sample more times vs. switch to a bigger model? What is the difference between PRM and ORM?
    Why does the VRAM cost of long chain of thought often become the bottleneck before its token bill does?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    On your audio QA task, a 7B model gets ~30% accuracy on a single try (measured by sampling 8 times yourself).
    Two paths sit in front of you: <strong>A</strong> keep this model, sample 8 completions per question and pick one, 8x bill;
    <strong>B</strong> switch to a larger model with 55% single-try accuracy, 10x bill.
    Before writing down your answer, ask: <em>what are you picking with?</em> — without a reliable judge, route A only buys "1 out of 8 candidates is right,"
    not "the user sees the right answer."
  </p>
</section>

<h3>2. Why thinking longer helps: viewing decoding as search</h3>
<p>
  Each step of autoregressive decoding runs one forward pass through a fixed-depth network. That means: <strong>the model's "serial compute steps" are proportional to the number of tokens it generates</strong>.
  If you ask a model to solve a problem requiring 20 steps of algebraic manipulation while only allowing 5 output tokens, in a computational sense it literally does not have enough steps —
  that is the first reason
  <span class="t" data-tterm="test-time compute" data-d="Extra compute spent at inference time (rather than training time), including multi-sampling, longer reasoning chains, search, and verification.">test-time compute</span>
  works: <em>it makes "computing more" physically possible</em>.
</p>
<p>Long chain of thought brings three separate benefits that have to be accounted for separately in engineering:</p>
<ol>
  <li><strong>More serial steps</strong>: every extra token adds another nonlinear transformation, expressing deeper conditional computation.</li>
  <li><strong>External working memory</strong>: intermediate results written into context can be read directly by later steps instead of squeezing everything into hidden states.
      This is the same mechanism as attention in <a href="#m3">Module 03</a> — attention lets the model "look things up" in context.</li>
  <li><strong>Multi-path exploration and backtracking</strong>: this only shows up when you sample multiple trajectories or branch at intermediate steps. It doesn't belong to "long CoT" itself, it belongs to <em>search</em>.</li>
</ol>
<p>
  One point people constantly mix up: <strong>"distribution sharpening" and "search" are two different gains</strong>.
  A model trained with SFT or RLVR on long-CoT data picks the right first step more easily (the distribution changed — that comes from training);
  sampling n times and filtering is doing search on an <em>unchanged distribution</em> (that is paid at inference time).
  Confuse the two and you'll reach bad conclusions — like "my model already reasons well, so multi-sampling won't help."
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>pass@n: the math of coverage</h4>
  <p>If one independent sample succeeds with probability \(p\), then across \(n\) samples the probability of "at least one correct" (coverage) is</p>
  \[ \text{pass@}n = 1 - (1-p)^n \]
  <p>Work it out for \(p = 0.3\), \(n = 8\):</p>
  \[ 1 - 0.7^{8} = 1 - 0.0576 = 0.942 \]
  <p>
    That's <strong>94.2%</strong>. Push to \(n = 32\): \(0.7^{32} \approx 1.1\times 10^{-5}\), coverage 99.999%.
    Notice "independent" is the load-bearing assumption here: if all 8 samples share the same wrong turn, actual coverage will sit far below the formula.
  </p>
  <p>
    In real life you only observe "sampled \(n\) times, \(c\) were right," so you need the unbiased estimator (Chen et al., 2021):
  </p>
  \[ \widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} \]
  <p>
    <strong>High-school probability makes this crystal clear</strong>:
    the notation \(\binom{n}{k}\) is just the <strong>standard combination count</strong> \(C_n^k = \frac{n!}{k!(n-k)!}\) (how many ways to choose \(k\) items out of \(n\)).
    At its core this formula is basic <strong>complement probability</strong>:
    the denominator \(\binom{n}{k}\) is the total number of ways to draw any \(k\) samples;
    the numerator \(\binom{n-c}{k}\) is the number of ways all \(k\) drawn samples come from the \(n-c\) <strong>wrong answers</strong> (i.e. the probability that "all \(k\) picks are wrong").
    Subtract "all wrong" from \(1\), and what remains is the probability that <strong>"at least 1 of the \(k\) drawn samples is right."</strong>
  </p>
  <p>
    When \(k=1\), it collapses to \(\frac{c}{n}\) (the raw pass rate); when \(k\) approaches \(n\), it is much steadier.
    That's why eval reports have to specify "how many samples were drawn and which one was picked" — from the exact same \(n=8\) samples,
    reporting pass@1 vs. pass@8 can differ by 60 percentage points.
  </p>
  <p><strong>Even more worth remembering is the shape of diminishing returns.</strong> Residual failure decays exponentially:</p>
  \[ \varepsilon(n) = (1-p)^n \]
  <p>So the <em>extra</em> samples needed to "cut the remaining failure rate in half again" is a constant:</p>
  \[ \Delta n = \frac{\ln 2}{-\ln(1-p)} \]
  <p>
    Plug in \(p = 0.3\): \(\Delta n \approx 0.693 / 0.357 \approx 1.94\), meaning every ~<strong>2 extra</strong> samples halves the remaining error rate.
    This cuts both ways: on a log scale, sampling looks like it keeps winning forever; on a <em>linear</em> scale,
    going from 94% to 97% costs as many extra samples as going from 30% to 60% — yet users barely notice the first jump.
  </p>
</section>

<h3>3. Three test-time strategies: long CoT, sample-and-vote, search</h3>
<p class="bridge">
  <strong>From the previous section</strong>: we reframed decoding as search — thinking longer means taking more steps.
  <strong>What this section adds</strong>: splitting "where to spend extra compute" into three places.
  <strong>How to read it</strong>: remember one line — the three paths spend compute inside a single trajectory, across trajectories, or between intermediate steps; come back for the exact algorithm details when you need them.
</p>
<p>
  They aren't mutually exclusive — they are three choices for "which layer to spend compute at": <em>inside one trajectory</em> (long CoT),
  <em>across trajectories</em> (sampling and voting), or <em>between intermediate steps</em> (search).
</p>
<table class="tbl small">
  <thead><tr><th>Strategy</th><th>Mechanism</th><th>What it needs</th><th>Cost scale</th><th>Typical failure mode</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Long chain of thought</strong><br />long CoT</td>
      <td>Generate lots of intermediate steps inside one trajectory; trained with verifiable rewards to "wrap up only when it's right"</td>
      <td>Model trained on long-CoT data; length/budget controls</td>
      <td>Output tokens ×10–100</td>
      <td>Overthinking: spends thousands of tokens on easy questions with zero or negative gain</td>
    </tr>
    <tr>
      <td><strong>Sample &amp; vote</strong><br />self-consistency</td>
      <td>Independently sample \(n\) trajectories and take majority vote on the final answer</td>
      <td>Answers that normalize into a finite set (numbers, multiple choice, short strings)</td>
      <td>\(n\times\) output tokens</td>
      <td>When wrong answers agree with each other, voting <em>amplifies</em> the mistake; open-ended answers can't be voted</td>
    </tr>
    <tr>
      <td><strong>best-of-n</strong></td>
      <td>Sample \(n\) trajectories, score with a reward model or verifier, pick top score</td>
      <td>A scorer more reliable than the generator</td>
      <td>\(n\times\) output + verification cost</td>
      <td>Verifier hacking (length bias, format gaming); scorer trained on the same data distribution as the task</td>
    </tr>
    <tr>
      <td><strong>Search</strong><br />beam / tree / MCTS</td>
      <td>Branch at intermediate steps, using step scores to prune, backtrack, and re-expand</td>
      <td>Process reward model; sometimes also state value estimation</td>
      <td>Branching factor × depth; usually most expensive</td>
      <td>Noisy step scores → prunes the right branch; collapses once state space grows</td>
    </tr>
  </tbody>
</table>
<p>
  Two verifiable anchor results: Tree of Thoughts (Yao et al., 2023) raised GPT-4's success rate on Game of 24 from
  <strong>4%</strong> with CoT to <strong>74%</strong> — the cleanest proof of what "searching intermediate steps" can change;
  and RAP (Hao et al., 2023) used an LLM as both world model and reasoning agent with Monte Carlo tree search in reasoning space,
  reporting a 33% relative improvement for LLaMA-33B over GPT-4 CoT on planning tasks.
  Both show the same thing: <strong>search gains come from "intermediate steps being evaluable," not from "longer outputs."</strong>
  Meanwhile the cheapest option — sample-and-vote — has solid backing too: self-consistency (Wang et al., 2022) boosted greedy CoT by
  <strong>+17.9%</strong> on GSM8K, <strong>+11.0%</strong> on SVAMP, <strong>+12.2%</strong> on AQuA,
  <strong>+6.4%</strong> on StrategyQA, and <strong>+3.9%</strong> on ARC-challenge. Notice every single point came purely from changing decoding and aggregation,
  without touching a single weight — which is why test-time compute deserves its own study.
</p>
<p>
  In engineering, the usual order of escalation is: confirm answers can be normalized → turn on sample-and-vote (cheapest, easiest to ship);
  if you have a reliable verifier → use best-of-n; only move to tree search when "intermediate steps can be scored steadily" and the problem genuinely requires lookahead.
</p>

<section class="blk blk-m">
  <h4><span class="ic">✎</span>Scratchpad calculation: CoT, tree search, and UCB1</h4>
  <p><strong>Set notation first:</strong> chain of thought (CoT) is a single step-by-step reasoning trajectory; tree search expands intermediate states into multiple branches. For branch \(i\), \(N_i\) is its visit count, \(Q_i\) is its average payoff, and the parent node's total visits are \(N\). UCB1 is</p>
  \[ \operatorname{UCB1}_i=Q_i+c\sqrt{\frac{\ln N}{N_i}} \]
  <p>It balances exploiting high-payoff branches against exploring rarely visited ones.</p>
  <h5>Small-number hand calculation: which branch next?</h5>
  <p>Set exploration constant \(c=\sqrt{2}\), and suppose the parent node has \(N=10\) visits:</p>
  <table class="tbl small">
    <thead><tr><th>Branch</th><th>\(N_i\)</th><th>\(Q_i\)</th><th>Exploration term</th><th>UCB1</th></tr></thead>
    <tbody>
      <tr><td>A</td><td>5</td><td>0.60</td><td>\(\sqrt{2}\sqrt{\ln10/5}\approx0.960\)</td><td>\(1.560\)</td></tr>
      <tr><td>B</td><td>2</td><td>0.50</td><td>\(\sqrt{2}\sqrt{\ln10/2}\approx1.517\)</td><td>\(2.017\)</td></tr>
      <tr><td>C</td><td>1</td><td>0.40</td><td>\(\sqrt{2}\sqrt{\ln10}\approx2.146\)</td><td>\(2.546\)</td></tr>
    </tbody>
  </table>
  <p>Since \(2.546>2.017>1.560\), pick C next. After visiting C, update \(N_C\) and \(Q_C\) and recompute; that is the "expand — evaluate — backpropagate" loop of tree search.</p>
</section>

<div class="acc" data-t="Deep dive: why the exploration term under the square root is ln N divided by N_i (Hoeffding confidence radius)" data-badge="Advanced">
  <div class="acc-body">
    <p>
      <strong>Take a task like crossfade as an example: you don't need tree search right now — just remember its conclusion.</strong>
      In audio QA, intermediate steps can't be scored programmatically ("does it sound good" has no judge), so \(q\) is near random,
      and search collapses into an expensive random walk. Remember the one takeaway from this block:
      <strong>when the verifier is unreliable, adding a better verifier beats adding branches</strong> (quantified in Section 7).
      The derivation below is for anyone reading MCTS papers; skipping it won't hurt later sections.
      Deployment angle: picking a branch with UCB costs negligible compute; the real bill is generating an entire chain down that branch —
      with branching factor \(b\) and depth \(d\), token cost scales like \(b^d\) (computed in Module 19 Section 3: 121 evals vs. 4 for \(b=3\), \(d=4\)).
      When it's not worth it: when branch scores \(Q_i\) themselves are super noisy (inaccurate process reward model), the formula solemnly explores noise —
      go back to Section 3 and fix the judge instead of tuning \(c\).
    </p>
    <p>
      First translate each fancy word into plain English: branch \(i\) is an unfinished option on the search tree;
      \(Q_i\) is its average score so far (exploitation); \(N_i\) is how many times it has been tried;
      \(N\) is how many times its parent has been tried in total; \(c\) is the exploration hyperparameter controlling the weight on under-visited nodes, commonly \(\sqrt{2}\).
      The square-root term \(\sqrt{\ln N / N_i}\) is "uncertainty": the fewer times a branch has been visited (small \(N_i\)),
      the less sure we are of its true quality, and the bigger its upside margin — the formula literally adds that uncertainty onto the score.
    </p>
    <p>
      Why specifically \(\ln N\) over \(N_i\) inside a square root? It comes from Hoeffding's inequality:
      the chance that the sample average over \(N_i\) independent trials drifts from the true value by more than \(\epsilon\) is at most \(2e^{-2N_i\epsilon^2}\).
      Set that upper bound to \(2N^{-4}\) so it shrinks as the parent gets more visits (the more the parent has seen, the stricter it gets on each child),
      and solve \(2e^{-2N_i\epsilon^2} = 2N^{-4}\) to get \(\epsilon = \sqrt{2\ln N / N_i}\) —
      that's where \(c = \sqrt{2}\) comes from. \(N_i\) sits in the denominator so rarely visited branches get a larger exploration bonus;
      \(\ln N\) grows super slowly so no matter how many times the parent is visited, it won't force you to keep trying a branch already proven bad.
    </p>
    <p>
      Back to the table above: C was visited only once, so its uncertainty is huge (2.146), and it gets picked even with the lowest average score —
      that is literally what "exploration" means. After visiting C, \(N_C\) becomes 2, its exploration term immediately drops to ~1.517,
      and next round goes to whichever branch genuinely scores higher. One line to remember:
      <strong>UCB1 doesn't pick the best branch — it picks the one "most likely to be underestimated."</strong>
    </p>
  </div>
</div>

<h3>4. Process rewards vs. outcome rewards: who plays judge?</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you know how long CoT, multi-sampling, and search spend compute.
  <strong>What this section adds</strong>: all those strategies need someone to score candidates, and there are two kinds of "judge."
  <strong>How to read it</strong>: just remember the difference in signal density — ORM scores only at the finish line, PRM scores every step; you can revisit the labeling-cost part on a second pass.
</p>
<p>
  Search and filtering both need a judge. Judges come in two granularities:
  <span class="t" data-tterm="outcome reward model (ORM)" data-d="A reward model that scores only based on whether the final answer is right; sparse signal, cheap to label.">outcome reward (ORM)</span>
  looks only at the final answer, while
  <span class="t" data-tterm="process reward model (PRM)" data-d="Assigns a correctness score to every step of a reasoning chain; dense signal, expensive to label.">process reward (PRM)</span>
  judges step-by-step execution.
</p>
<table class="tbl small">
  <thead><tr><th>Dimension</th><th>ORM (outcome reward)</th><th>PRM (process reward)</th></tr></thead>
  <tbody>
    <tr><td>Supervision signal</td><td>One score for the whole trajectory</td><td>One score per step</td></tr>
    <tr><td>Labeling cost</td><td>Low (final answers can be matched automatically)</td><td>High (human step-by-step annotation, or a pricier model judging)</td></tr>
    <tr><td>Actionability</td><td>Can only rerank whole trajectories</td><td>Supports pruning, backtracking, and pinpointing the first bad step</td></tr>
    <tr><td>Main risk</td><td>Can't separate "right answer, wrong reasoning" from "genuinely solved"</td><td>Step-level labeling noise; easy to inflate on best-of-n protocols</td></tr>
    <tr><td>Representative work</td><td>Rule-based rewards in RLHF / RLVR</td><td>Lightman et al., 2023 (PRM800K dataset)</td></tr>
  </tbody>
</table>
<p>
  The controlled experiment by Lightman et al. produced one of the most cited findings in this area:
  <strong>on MATH, models trained with process supervision significantly beat outcome supervision</strong>, with the process-supervised model solving
  <strong>78%</strong> of a representative test subset; alongside it they released PRM800K — roughly <strong>800,000</strong> step-level human feedback labels.
  Keep the price tag in mind: 800k step-level labels is nowhere near a typical class-project budget.
</p>
<p>
  Nor is the PRM road smooth. Zhang et al. (2025) showed systematically that <strong>automatically synthesizing PRM training data with Monte Carlo estimation
  usually loses to LLM-as-a-judge and human annotation</strong>, because "this step is right" gets approximated by "a correct final answer can be completed from here,"
  making step verification itself noisy; they also found bias in standard best-of-n PRM evaluations — generators produce <em>right answer, wrong process</em> responses,
  and PRMs being lenient on them <strong>inflates</strong> best-of-n scores, so leaderboard gains don't always mean better step-level verification.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>The verifier sets the ceiling</h4>
  <p>
    Let \(q\) be the judge's precision (probability the judge picks the right candidate given at least one correct candidate exists),
    and approximate simply that "picking wrong means answering wrong." Then final delivered accuracy is
  </p>
  \[ P_{\text{final}} \approx q \cdot \big(1 - (1-p)^n\big) \]
  <p>Hand calculation for \(p = 0.3\), \(n = 8\), \(q = 0.8\):</p>
  \[ P_{\text{final}} \approx 0.8 \times 0.942 = 0.754 \]
  <p>
    Look at the \(n \to \infty\) limit: coverage approaches 1, while \(P_{\text{final}}\) only approaches \(q\).
    <strong>No amount of extra compute can break past your judge's accuracy.</strong> Tape this equation to page one of every "just sample more" proposal:
    if \(q = 0.75\), spending more budget caps out at 75%, and putting money into a better verifier pays off far more than extra samples.
  </p>
  <p>
    That is also the core logic of
    <span class="t" data-tterm="RLVR" data-d="Reinforcement learning with verifiable rewards: using rules or programs (unit tests, answer matching, format checks) instead of human preferences.">RLVR</span>:
    when answers can be verified programmatically, the verifier is free and nearly error-free (\(q \to 1\)),
    so you can safely pour compute into sampling. DeepSeek-R1's technical report (DeepSeek-AI, 2025; later published in Nature vol. 645) followed exactly this path,
    using pure reinforcement learning (with no human-annotated reasoning traces) so self-reflection, verification, and strategy shifts emerged on their own.
    Training-side mechanics — group-normalized advantages, KL penalty, reward hacking — are in the GRPO section of <a href="#m7">Module 07</a>.
  </p>
</section>

<h3>5. Scaling test-time compute: when it works and when it saturates</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you know how three strategies spend compute and who scores them.
  <strong>What this section adds</strong>: how much accuracy extra compute actually buys back, and where diminishing returns kick in.
  <strong>How to read it</strong>: focus on the "saturation" section. You don't need to memorize every detail of the two papers — the takeaway is diminishing returns shaped by problem difficulty.
</p>
<p>
  Two empirical papers in this space are essential reading, with complementary takeaways:
</p>
<ul>
  <li>
    <strong>Snell et al. (2024)</strong> compared two mechanisms: searching against a dense process-reward verifier, and updating output distributions adaptively by problem difficulty.
    Their biggest finding is that <strong>effectiveness depends strongly on problem difficulty</strong> — the exact same strategy pays off very differently on easy vs. hard questions.
    So they proposed a "compute-optimal" per-question allocation that boosted test-time compute efficiency by over
    <strong>4x</strong> compared to naive best-of-n; in FLOPs-matched comparisons, <em>when the smaller base model already had nontrivial success rate</em>,
    test-time compute let it <strong>beat a model 14x larger</strong>.
  </li>
  <li>
    <strong>Brown et al. (2024, "Large Language Monkeys")</strong> tested "repeated sampling" alone across four orders of magnitude of sample budget:
    coverage rises with sample count and is <strong>often close to log-linear</strong>, fitting a power law — an inference-time scaling law.
    In automatically verifiable domains (code, formal proofs), coverage gains cash out directly: on SWE-bench Lite, the same model jumped from
    <strong>15.9%</strong> with 1 sample to <strong>56%</strong> with 250 samples, beating the best single-sample 43% system at the time.
    Yet in domains <em>without automatic verifiers</em>, standard selection methods (majority voting, reward models) <strong>plateaued after a few hundred samples</strong>.
  </li>
</ul>
<p>
  Put both together and you have the whole point of this section: <strong>coverage keeps climbing, while the ability to "pick the right candidate" saturates</strong>.
  What you actually ship to users is the second one.
</p>
<h4>4.1 Three sources of saturation</h4>
<table class="tbl small">
  <thead><tr><th>Source</th><th>Mathematical sign</th><th>Symptom</th><th>Fix</th></tr></thead>
  <tbody>
    <tr><td>No correct solution in the distribution</td><td>\(p \to 0\), coverage won't budge</td><td>64 samples, still all wrong</td><td>Use a stronger model, add retrieval, or break the problem down</td></tr>
    <tr><td>Judge accuracy caps out</td><td>\(P_{\text{final}} \to q\)</td><td>Coverage climbs, human spot-checks don't</td><td>Build a better verifier: rule checks, unit tests, cross-checks</td></tr>
    <tr><td>Diminishing returns within one trajectory</td><td>Error rate doesn't fall with length</td><td>Outputs get longer, accuracy stays flat</td><td>Budget control: early-stop easy items, extend only hard ones</td></tr>
  </tbody>
</table>
<p>
  The third line has dedicated empirical work: Chen et al. (2024) studied
  <span class="t" data-tterm="overthinking" data-d="Wasting large amounts of reasoning compute on simple problems while barely improving accuracy.">overthinking</span> in o1-style models,
  finding that huge compute gets burned on problems that "barely need reasoning" for tiny gain, and proposing training methods that compress reasoning without hurting accuracy.
  They also proposed metrics tracking compute efficiency from both outcome and process angles — something you should copy directly into your own evals:
  <strong>never report accuracy alone; always report tokens spent per correct answer too</strong>.
</p>
<p>An actionable decision table (measure on 100 of your own questions instead of guessing):</p>
<table class="tbl small">
  <thead><tr><th>Observation</th><th>Diagnosis</th><th>What to do</th></tr></thead>
  <tbody>
    <tr><td>\(p \ge 0.3\), with an exact verifier</td><td>Sampling pays off handsomely</td><td>Increase \(n\) directly; spend budget on sampling</td></tr>
    <tr><td>\(p \ge 0.3\), only LLM-as-judge</td><td>Payoff depends on the judge</td><td>Run a small pilot to measure \(q\) before raising \(n\)</td></tr>
    <tr><td>\(0.05 \le p < 0.3\)</td><td>Needs a real judge to cash out</td><td>Voting usually fails; bring in PRM/rule verifiers, or downgrade to "show multiple candidates + human pick"</td></tr>
    <tr><td>\(p < 0.05\)</td><td>Almost no valid solutions in search space</td><td>Switch to a bigger model, add retrieval, or decompose the task (see the model-ladder approach in <a href="#m9">Module 09</a>)</td></tr>
  </tbody>
</table>
<h3>6. Engineering costs: tokens, KV cache, latency</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you know where extra compute hits saturation.
  <strong>What this section adds</strong>: converting that compute into three real costs — tokens, KV cache, and latency.
  <strong>How to read it</strong>: watch the order of "what breaks first"; engineering plans get this order backward all the time.
</p>
<p>
  Test-time compute isn't free. It burns three things at once, and teams constantly misjudge which one hits the wall first.
</p>
<table class="tbl small">
  <thead><tr><th>Cost</th><th>Scales with</th><th>What breaks first</th></tr></thead>
  <tbody>
    <tr><td>Output token bill</td><td>\(n \times L_{\text{CoT}}\)</td><td>Finance; least fatal for a single request</td></tr>
    <tr><td>KV cache VRAM</td><td>Concurrent sequences × sequence length</td><td>VRAM blows up first; directly caps your concurrency</td></tr>
    <tr><td>Latency (time beyond TTFT)</td><td>Serial decode tokens / throughput</td><td>User experience; long CoT makes "fast first token, slow answer" the norm</td></tr>
    <tr><td>Prefill compute</td><td>Prompt length (independent of \(n\), amortized by prefix caching)</td><td>Usually not the bottleneck; see <a href="#m8">Module 08</a></td></tr>
  </tbody>
</table>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>KV cache hand calculation: an 8k reasoning chain = 1 GiB</h4>
  <p>KV cache bytes per token (fp16, 2 bytes per element):</p>
  \[ \text{KV per token} = 2 \times L \times H_{kv} \times d_{head} \times b \]
  <p>
    Take an 8B-class GQA model (\(L = 32\) layers, \(H_{kv} = 8\) KV heads, \(d_{head} = 128\), \(b = 2\) bytes):
  </p>
  \[ 2 \times 32 \times 8 \times 128 \times 2 = 131072\ \text{bytes} = 128\ \text{KiB} \]
  <p>One 8,192-token reasoning chain:</p>
  \[ 128\ \text{KiB} \times 8192 = 1\ \text{GiB} \]
  <p>
    <strong>A single chain eats 1 GiB.</strong> If you run 8 chains in parallel for pass@8, KV cache alone takes 8 GiB —
    before weights, activations, and scratch buffers. That explains two things:
    (1) why KV-head-reducing architectures like GQA / MQA are mandatory for reasoning models —
    dropping \(H_{kv}\) from 8 to 4 cuts every number above in half;
    (2) why paged KV cache (PagedAttention) and continuous batching are table stakes in inference engines —
    without fixing KV fragmentation and reuse, long-CoT concurrency hits a brick wall.
  </p>
  <p>
    <strong>Note that prefix caching cannot save you here.</strong> Multiple samples share the same prompt so prefill can be reused (saving input-side compute),
    but every sampled trace generates <em>new</em> tokens whose KV entries grow independently. So the cost curve of "thinking longer"
    is much steeper in VRAM than on your token invoice.
  </p>
</section>
<p>
  Latency arithmetic for intuition: an 8k-token reasoning chain at 60 token/s single-stream decode takes ~133 seconds;
  running 8 in parallel dilutes throughput, so end-to-end latency easily stretches into minutes. That is what "thinking longer" actually looks like in a product —
  not a magic toggle, but a <strong>latency-for-accuracy trade</strong> you have to make visible to the user (progress, thought summaries, cancel button).
</p>

<h3>7. Cheap model thinking harder vs. expensive model thinking once</h3>
<p class="bridge">
  <strong>From the previous section</strong>: you worked out the real cost of "thinking more."
  <strong>What this section adds</strong>: putting "cheap model + many tries" head-to-head against "expensive model + one try" to see when the cheaper model wins.
  <strong>How to read it</strong>: follow the comparison on single-try success rate \(p\); the answer hinges on how low \(p\) is and the price ratio between the two models.
</p>
<div class="flow">
  <div class="nd hi">Measure single-try p first</div>
  <div class="ar">→</div>
  <div class="nd">Exact verifier available?</div>
  <div class="ar">→</div>
  <div class="nd">Yes: scale n, sampling wins</div>
</div>
<div class="flow">
  <div class="nd">No verifier</div>
  <div class="ar">→</div>
  <div class="nd">Measure judge accuracy q</div>
  <div class="ar">→</div>
  <div class="nd">High q: best-of-n; low q: bigger model</div>
</div>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>When does "small model + multi-sampling" win?</h4>
  <p>One simple comparison settles the choice. Expected accuracy of small-model multi-sampling (with an ideal verifier) is</p>
  \[ P_A = 1 - (1-p_{\text{small}})^n \]
  <p>Single-try accuracy of the large model is \(p_{\text{large}}\). As long as</p>
  \[ 1 - (1-p_{\text{small}})^n > p_{\text{large}} \]
  <p>
    the small-model route is more accurate. Now plug cost into the inequality: if the large model costs 10x as much per token as the small one,
    then on the <strong>exact same budget</strong> you can afford 10 samples from the small model.
    Plug in numbers: at \(p_{\text{small}} = 0.3\) and \(n = 10\), \(P_A \approx 0.972\) —
    to beat it, the large model needs \(p_{\text{large}} > 0.97\).
  </p>
  <p>
    That explains why Snell et al.'s FLOPs-matched finding feels counterintuitive:
    as long as the small model's single-try accuracy isn't near zero, repeated sampling compounds fast.
    Still, it rests on three prerequisites — lose any one and the conclusion falls apart: <strong>(1) you have a verifier</strong> (otherwise \(P_A\) gets multiplied by \(q\));
    <strong>(2) \(p_{\text{small}}\) isn't tiny</strong> (at \(p = 0.02\), \(n = 10\) only reaches 18%);
    <strong>(3) VRAM allows concurrency</strong> (remember Section 5: eight 8k chains take 8 GiB).
  </p>
</section>
<p>
  There is also a train-inference match requirement. The s1 paper (Muennighoff et al., 2025) gives a clean controlled demonstration:
  they ran SFT on 1,000 questions (s1K) to get a model that writes long CoT, then added
  <span class="t" data-tterm="budget forcing" data-d="An inference-time trick that controls thinking length by forcefully truncating or repeatedly appending 'Wait'.">budget forcing</span>
  to stretch or truncate thinking at test time. That topped o1-preview by up to 27% on competition math (MATH, AIME24),
  and pushed AIME24 from 50% to 57% purely by intervening on length at test time.
  The flip-side lesson matters just as much: <strong>telling a model that was never trained on long-CoT data to "think carefully step by step" usually adds tokens without adding accuracy</strong>.
</p>

<h3>8. Budget arithmetic: working backward from target accuracy to n, tokens, and concurrency</h3>
<p>
  Earlier sections covered "why it helps" and "when it saturates." This section answers the questions that actually block you in engineering:
  <strong>given a target accuracy, how big should \(n\) be, how long can each chain run, how many chains fit on one GPU, and what does the bill look like?</strong>
  All four numbers follow step-by-step from single-try accuracy \(p\), with zero guesswork.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Step 1: work backward from target coverage to n</h4>
  <p>Given target coverage \(C^\star\) ("at least one right") and single-try accuracy \(p\), solve for the minimum sample count:</p>
  \[ 1 - (1-p)^n \ge C^\star \quad \Longrightarrow \quad n_{\min} = \left\lceil \frac{\ln(1 - C^\star)}{\ln(1-p)} \right\rceil \]
  <p>With target coverage \(C^\star = 0.95\), here are four typical values of \(p\):</p>
  <table class="tbl small">
    <thead><tr><th>Single-try accuracy p</th><th>Calculation</th><th>Required n</th><th>Notes</th></tr></thead>
    <tbody>
      <tr><td>0.80</td><td>\(2.996 / 1.609 = 1.86\)</td><td>2</td><td>Easy tasks hit the ceiling almost immediately</td></tr>
      <tr><td>0.40</td><td>\(2.996 / 0.511 = 5.87\)</td><td>6</td><td>Sweet spot: pay 6x to gain ~55 percentage points</td></tr>
      <tr><td>0.30</td><td>\(2.996 / 0.357 = 8.40\)</td><td>9</td><td>Matches the opening example: 8 tries reach 94.2%, 9 reaches 95%</td></tr>
      <tr><td>0.05</td><td>\(2.996 / 0.051 = 58.4\)</td><td>59</td><td>Sampling is no longer the right tool; see Section 9</td></tr>
    </tbody>
  </table>
  <p>
    Look closely at row three: \(n = 8\) gives 94.2% coverage, and raising the target from 95% to 99% jumps \(n\) from 9 to 13,
    with every extra sample charging you a full reasoning chain. That isn't a quirk of the math — <strong>exponential decay is brutal near 1</strong> —
    aiming for 95% instead of 99% cuts roughly 30% off your bill (\(9/13\)).
  </p>
</section>

<h4>7.1 Hand calculation 1: one question turns into 7,200 output tokens</h4>
<p>Continuing the example: \(p = 0.40\), \(n = 6\), average 1,200 output tokens per trace (thinking plus final answer).</p>
<ol>
  <li>Output tokens per question: \(6 \times 1200 = 7200\).</li>
  <li>At 2,000 questions/day: \(7200 \times 2000 = 1.44 \times 10^{7}\), or <strong>14.4 M output tokens/day</strong>.</li>
  <li>Compared to single-shot generation: baseline is \(1200 \times 2000 = 2.4\) M/day, so the bill is literally <strong>6x</strong>, matching \(n\) —
      repeated sampling gives zero discount on linear token cost.</li>
  <li>Convert to dollars: multiply 14.4 M by your "price per million output tokens." This course avoids static price snapshots (pricing shifts fast and differs across providers;
      see Appendix F), but your design doc must show that exact multiplication instead of saying "it'll probably cost a bit more."</li>
  <li>Sanity check: if judge precision \(q < 1\), delivered accuracy still gets multiplied by \(q\). At that point investing in a better verifier beats raising \(n\) from 6 to 12,
      where marginal returns are already tiny.</li>
</ol>

<h4>7.2 Budget allocation table: tiered by difficulty (95% target coverage)</h4>
<p>
  How to use it: test 100 of your own questions with 8 samples each to measure \(p\), bucket them into four difficulty tiers, and allocate budgets from the table.
  <strong>The key move is "bucketing," not giving every question the same \(n\)</strong> —
  multi-sampling easy questions wastes money, and under-sampling hard questions wastes the attempt.
</p>
<table class="tbl small">
  <thead><tr><th>Difficulty tier</th><th>Single-try accuracy p</th><th>Samples n (95% target)</th><th>Thinking length cap</th><th>Output tokens per question</th></tr></thead>
  <tbody>
    <tr><td>Easy</td><td>\(p \ge 0.8\)</td><td>2</td><td>256</td><td>~0.5k</td></tr>
    <tr><td>Medium</td><td>\(0.4 \le p < 0.8\)</td><td>6</td><td>1,200</td><td>~7k</td></tr>
    <tr><td>Hard</td><td>\(0.1 \le p < 0.4\)</td><td>9</td><td>4,000</td><td>~36k</td></tr>
    <tr><td>Very hard</td><td>\(p < 0.1\)</td><td>Not recommended (needs 59+)</td><td>8,000</td><td>Hundreds of k; swap model or split problem first</td></tr>
  </tbody>
</table>

<h4>7.3 Hand calculation 2: how many chains can one 24 GB GPU run concurrently?</h4>
<p>Reusing Section 5's figure: this 8B GQA model uses 128 KiB of KV cache per token. On a single 24 GB GPU:</p>
<ol>
  <li>bf16 weights: \(8 \times 10^{9}\) parameters \(\times 2\) bytes \(= 16\) GB.</li>
  <li>Activations, framework overhead, and memory fragmentation: reserve 1.5 GB by rule of thumb.</li>
  <li>Headroom left for KV cache: \(24 - 16 - 1.5 = 6.5\) GB.</li>
  <li>Per 8,192-token reasoning chain: \(128\ \text{KiB} \times 8192 = 1\ \text{GiB}\).</li>
  <li>Max concurrency: \(6.5 / 1 = 6.5\); round down with safety margin to <strong>6 chains</strong>.</li>
  <li>So \(n = 8\) sampling must split into two waves (6 chains, then 2), taking roughly <strong>2x</strong> single-chain wall time.
      Continuous batching stops "8 samples" from taking "8x wall time," yet it doesn't eliminate queuing.</li>
  <li>Capping thinking length from 8,192 down to 2,048 drops each chain to \(128\ \text{KiB} \times 2048 = 256\ \text{MiB}\),
      raising concurrency to \(6.5\ \text{GiB} / 256\ \text{MiB} \approx 26\) chains → all 8 run in one shot, near single-chain latency.</li>
</ol>
<p>
  <strong>That is the biggest direct win from capping thinking length</strong>: it doesn't just trim your bill, it converts queuing into concurrency.
  If your service handles multiple users at once, difficulty tiers and length caps have to be set together, or VRAM will choke you long before budget does.
</p>

<h4>7.4 Hand calculation 3: why single-stream decode sits around 60 token/s</h4>
<p>People often mistake this number for "GPU compute speed," when it is actually a <strong>memory bandwidth</strong> limit:</p>
<ol>
  <li>8B parameters in bf16 weigh \(8 \times 10^{9} \times 2 = 16\) GB total.</li>
  <li>Generating 1 token in autoregressive decoding requires <em>reading all weights once</em> — a memory-bandwidth-bound operation.</li>
  <li>Consumer GPU memory bandwidth is ~1.0 TB/s: \(16\ \text{GB} / 1.0\ \text{TB/s} \approx 16\) ms,
      putting the theoretical ceiling at \(1 / 0.016 \approx 62\) token/s.</li>
  <li>That is where "60 token/s single-stream" comes from. An 8k reasoning chain takes \(8192 / 62 \approx 132\) s;
      at a conservative 60 token/s, ~137 s — right in line with Section 5.</li>
  <li>With a batch of \(b\) chains, weights are read once per step, so aggregate throughput scales up toward \(b \times 62\) token/s (lower in practice
      due to KV reads and scheduling overhead). That is how "8 parallel samples share weight reads."</li>
  <li>Corollary: to cut end-to-end wait time, <strong>shortening thinking chains or adding speculative decoding</strong> (<a href="#m8">Module 08</a>)
      helps far more directly than adding GPUs; extra GPUs buy throughput, not single-stream latency.</li>
</ol>

<h3>9. How to verify "reasoning capability" actually improved (not just length)</h3>
<p>
  This section guards against a very specific kind of self-deception: outputs get longer, test numbers tick up, so you announce "reasoning improved."
  Exposing it only takes three controls — <strong>paired same-question comparison, length control, contamination check</strong> — plus one mandatory number:
  how many tokens were spent per correct answer.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Four: how many questions do you need to detect a difference?</h4>
  <p>For two independent proportions with \(n\) questions per group, to detect a gap \(\delta\), the standard error and required sample count are</p>
  \[ \mathrm{SE} \approx \sqrt{\frac{2\bar p (1-\bar p)}{n}}, \qquad n \approx \frac{16\,\bar p\,(1-\bar p)}{\delta^2} \]
  <p>where \(\bar p\) is the average accuracy across groups, and 16 corresponds to "two-sided 5% significance, 80% power."</p>
</section>

<h4>8.1 Hand calculation 4: a 10-point gain on 50 questions is noise</h4>
<ol>
  <li>Suppose your reasoning upgrade aims to lift accuracy from 0.35 to 0.50, so \(\delta = 0.15\) and \(\bar p = 0.425\).</li>
  <li>Questions needed: \(16 \times 0.425 \times 0.575 / 0.0225 \approx 174\), meaning <strong>~170–180 questions per group</strong>.</li>
  <li>Smallest gap detectable with only 50 questions: \(\sqrt{16 \times 0.2444 / 50} \approx 0.28\), or roughly <strong>28 percentage points</strong>.</li>
  <li>With 100 questions: \(\sqrt{16 \times 0.2444 / 100} \approx 0.198\), roughly <strong>20 percentage points</strong>.</li>
  <li>Conclusion: <strong>seeing a 10-percentage-point bump on 50 questions is barely different from flipping a coin.</strong>
      The only way to draw a reliable conclusion on 50 questions is a paired test with fixed prompts and fixed decoding settings.</li>
</ol>
<p>
  That also explains why public benchmarks use hundreds or thousands of items: it isn't for show — <em>sample count is literally statistical power</em>.
  Writing "improved by 12%" on 100 items vs. writing "improved by 12%" on 1,500 items are two totally different claims in credibility.
</p>

<h4>8.2 Reasoning evaluation protocol lookup</h4>
<table class="tbl small">
  <thead><tr><th>Check item</th><th>How to run it</th><th>Minimum scale</th><th>What fakes it</th></tr></thead>
  <tbody>
    <tr><td>Paired same-item comparison</td><td>Same items, same model; compare \(n = 1\) vs. \(n = k\) item-by-item</td><td>At least 200 paired items</td><td>Re-running on a different item set until a gap "appears"</td></tr>
    <tr><td>Length control</td><td>Report accuracy alongside tokens per correct answer</td><td>All samples</td><td>Learning to ramble or add boilerplate; metric rises without real skill</td></tr>
    <tr><td>Difficulty buckets</td><td>Bucket items into 4 tiers by measured \(p\) and report accuracy per tier</td><td>At least 50 items per tier</td><td>Overall mean hides "100% on easy, 0% on hard"</td></tr>
    <tr><td>Contamination check</td><td>Measure long n-gram (e.g., 13-gram) overlap between test set and training data</td><td>Full test set</td><td>Model saw the problem or solution online / in training data</td></tr>
    <tr><td>Answer normalization</td><td>Unify units, significant figures, and numeric tolerance before matching</td><td>All samples</td><td>Minor format shift silently breaks rule-based verifiers</td></tr>
    <tr><td>Judge audit</td><td>Human spot-check of picked answers to estimate judge precision \(q\)</td><td>50–100 items</td><td>Judge shares bias with generator, favoring length and formatting</td></tr>
    <tr><td>Reproducibility</td><td>Fix random seeds and rerun the exact protocol \(k\) times, reporting variance</td><td>\(k \ge 3\)</td><td>Reporting the single luckiest run as your result</td></tr>
  </tbody>
</table>

<h4>8.3 Hand calculation 5: how to calculate a 13-gram contamination rate</h4>
<ol>
  <li>Slice every test-set reference solution into 13-grams (13 consecutive tokens).</li>
  <li>Scale example: 200 questions × ~60 13-grams each ≈ 12,000 slices total.</li>
  <li>Intersect against a 13-gram index of the training data (including teacher-generated samples); suppose 36 match.</li>
  <li>Contamination rate: \(36 / 12000 = 0.003\), or <strong>0.3%</strong>.</li>
  <li>Rule of thumb: above 1%, manually inspect matches to check whether they are "common boilerplate" or "verbatim question text."
      Standard phrasing ("therefore the answer is") isn't contamination; verbatim problems or solutions are.</li>
  <li>Run this exact check on <em>teacher-generated training data too</em> — teachers have seen public problem sets,
      so their outputs can leak test items straight into your training set, the sneakiest contamination path in distillation and synthetic data.</li>
</ol>

<h3>10. When you should definitely NOT use test-time compute</h3>
<p>
  The easiest mistake with advanced techniques is treating every single one as mandatory. Flip it around here: first list when not to use it,
  then give three gut-check questions of your own.
</p>
<table class="tbl small">
  <thead><tr><th>Scenario</th><th>Symptom</th><th>Why</th><th>Alternative</th></tr></thead>
  <tbody>
    <tr>
      <td>Subjective quality tasks (does it sound good, is the copy smooth?)</td>
      <td>Coverage rises, human spot-checks don't</td>
      <td>No reliable judge; delivered accuracy caps out at \(q\)</td>
      <td>Collect preference pairs to train a reward model (<a href="#m7">Module 07</a>)</td>
    </tr>
    <tr>
      <td>Real-time interaction (live audio mixing, word-by-word autocomplete)</td>
      <td>Latency blows way past user patience</td>
      <td>An 8k reasoning chain takes minutes, not milliseconds</td>
      <td>DSP rules, threshold logic, or one forward pass of a small model</td>
    </tr>
    <tr>
      <td>Single-try accuracy \(p < 0.05\)</td>
      <td>64 samples, still all wrong</td>
      <td>Almost no valid solutions in the distribution; search has nothing to find</td>
      <td>Bigger model, retrieval, or problem decomposition (<a href="#m9">Module 09</a>)</td>
    </tr>
    <tr>
      <td>Long-form writing where answers can't be normalized</td>
      <td>Voting can't run; scorers just reward length</td>
      <td>Open-ended answer space with no comparable end state</td>
      <td>Human blind grading or rubric scoring; don't multi-sample just to "pick a candidate"</td>
    </tr>
    <tr>
      <td>Single-GPU serving for multiple concurrent users</td>
      <td>Single-digit concurrency, every request queues up</td>
      <td>KV cache grows linearly with sequence length</td>
      <td>Cap chain length, use GQA + paged KV, or reduce \(n\)</td>
    </tr>
    <tr>
      <td>Cost-sensitive high-QPS services</td>
      <td>Bill scales linearly with \(n\)</td>
      <td>Tokens cost linearly with zero volume discount</td>
      <td>Replace repeated passes with quantization or distillation (Module 08 / <a href="#m16">Module 16</a>)</td>
    </tr>
  </tbody>
</table>
<h4>9.1 Three questions to ask yourself — if you can't answer them, don't raise the budget</h4>
<ol>
  <li><strong>Do I have a judge, and what is its accuracy \(q\)?</strong> Without an answer, raising \(n\) just turns coverage into a bigger invoice.</li>
  <li><strong>How big a difference can my test set even resolve?</strong> Under 100 questions, don't talk about percentage points yet (see 8.1).</li>
  <li><strong>Are longer single trajectories still adding value?</strong> If outputs double in length while accuracy stalls, that is overthinking, not reasoning (see Section 4).</li>
</ol>
<p>
  Flip it around — there is only one combined green light: <strong>answers can be checked by code (\(q\) near 1), single-try accuracy isn't near 0,
  and latency + VRAM allow concurrency</strong>. When all three hold, test-time compute is today's highest-ROI capability multiplier;
  miss any one, and it turns into "paying more to get the exact same mistake."
</p>



<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Four pitfalls that lead to wrong conclusions</h4>
  <ol>
    <li>
      <strong>Assuming longer output means stronger reasoning.</strong> The link between length and accuracy weakens sharply or even disappears once you control for question difficulty.
      Research on overthinking shows that models spend a lot of compute on questions that need no reasoning. Report both accuracy and tokens per correct answer.
    </li>
    <li>
      <strong>Using coverage as a measure of what users get.</strong> A pass@8 of 94% means that 8 candidates contain at least 1 correct answer 94% of the time.
      Without a reliable judge, the user sees whichever answer voting or scoring picks, with an accuracy of \(q \cdot \text{pass@}n\).
      When you report the metric, make clear which answer you pick.
    </li>
    <li>
      <strong>Building a verifier for the wrong answer format.</strong> A verifier can only check what it can parse. That includes how you mark the final answer, the units, the significant digits, and whether there is a currency symbol.
      Change the output format during training, or put the word "Answer:" in the reasoning chain too, and a rule-based verifier can fail silently.
      It will simply score the wrong thing without raising an error.
    </li>
    <li>
      <strong>Taking a PRM's best-of-n score as proof of improved capability.</strong> Zhang et al. (2025) showed that the evaluation itself is biased.
      The PRM can give a pass to a correct answer with wrong reasoning, inflating the BoN score.
      Either evaluate the PRM separately with step-level metrics or be clear that you measured how this combination performs on this test set.
    </li>
  </ol>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◆</span>How to use this in a real project</h4>
  <ol>
    <li>
      <strong>Measure \(p\) before you pick a strategy.</strong> Sample 8 times on each of 100 questions of your own and plot the coverage curve.
      This costs very little and tells you directly whether more samples will help or you should switch models.
    </li>
    <li>
      <strong>Design around how easily you can verify answers.</strong> If code can check the answer (numbers, format, or unit tests), go ahead and use a large \(n\).
      If only a person can judge it, show 2–3 candidates with confidence cues. Let users choose without implying there's only one right answer.
    </li>
    <li>
      <strong>Make thinking time a tunable hyperparameter.</strong> Set a token limit for each type of question and stop early on easy ones.
      Budget forcing in s1 shows you can set the length explicitly. Doing so saves compute.
    </li>
    <li>
      <strong>Budget VRAM before you budget money.</strong> Before launch, calculate concurrency × length of one CoT × KV bytes per token.
      Use GQA, paged KV, and a maximum generation length to fit it on your card.
    </li>
    <li>
      <strong>Share the prefix when you sample multiple times.</strong> The \(n\) samples from the same prompt can reuse prefill (see prefix caching in <a href="#m8">Module 08</a>).
      Each sample has its own decoding cost and takes up its own KV cache space. List prefill and decoding separately in your budget.
    </li>
  </ol>
</section>



<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Should you turn on "think longer" for audio QA like crossfades? A decision guide you can reuse</h4>
  <p>
    <strong>It comes down to one question. Can code check whether the answer is correct?</strong>
    Crossfade tasks make that dividing line clear.
  </p>
  <table class="tbl small">
    <thead><tr><th>Your question</th><th>Worth it?</th><th>Why</th></tr></thead>
    <tbody>
      <tr>
        <td>"At what second does the equal-power curve for this crossfade deviate most, and by how many dB?" You can verify both numbers.</td>
        <td><strong>Yes</strong></td>
        <td>\(p\) is usually 0.3–0.6, and a numeric tolerance check gives you a precise verifier with \(q\) close to 1. Budget as in 7.2. This range gives you the biggest gains from each extra sample.</td>
      </tr>
      <tr>
        <td>"Do these two audio clips sound good after crossfading?" That's a subjective call.</td>
        <td><strong>No</strong></td>
        <td>Without a judge, the accuracy users get is capped at \(q\), and more samples only buy coverage. Collect preference pairs and train a reward model (<a href="#m7">Module 07</a>).</td>
      </tr>
      <tr>
        <td>Each decision in a real-time mixing pipeline</td>
        <td><strong>No</strong></td>
        <td>Minutes of latency blow through a budget of a few dozen milliseconds. Use DSP and threshold rules.</td>
      </tr>
      <tr>
        <td>Offline batch quality checks that analyze and explain thousands of fade-in and fade-out results one by one</td>
        <td><strong>Yes</strong></td>
        <td>Latency can wait, answers can be checked, and concurrent batches can make full use of VRAM. This is where test-time compute fits best.</td>
      </tr>
    </tbody>
  </table>
  <p><strong>Three steps you can do in under 1 hour</strong></p>
  <ol>
    <li>Pick 20–30 audio questions you would actually ask. Put them in <code>tasks.jsonl</code> and give each one an answer that code can check.</li>
    <li>Run the budget controller script above. First measure \(p\), then estimate \(q\) from spot checks, and finally record the tokens per correct answer.</li>
    <li>Use the table in 7.2 to set the length limit and \(n\). If \(p < 0.1\), go straight to switching models or breaking the question down. Skip the extra samples.</li>
  </ol>
  <p>
    <strong>When to keep it off</strong> (1) Code cannot verify the answer. (2) The product is sensitive to latency.
    (3) The test set cannot distinguish a difference of 20 percentage points yet (see 8.1). If any of these applies, leave it off for now.
    Save test-time compute for batch tasks that you can actually verify and that can afford to wait.
  </p>
</section>

<p>
  <strong>Quick reference</strong>
  <span class="t" data-tterm="long chain-of-thought" data-d="A long sequence of intermediate reasoning that the model generates before giving its final answer, usually learned through SFT or RL training.">long chain of thought</span>,
  <span class="t" data-tterm="self-consistency" data-d="A decoding strategy that samples several reasoning chains and takes a majority vote on their final answers.">self-consistency voting</span>,
  <span class="t" data-tterm="best-of-n" data-d="Sample n candidates and use a reward model or verifier to pick the highest-scoring one.">best-of-n</span>,
  <span class="t" data-tterm="verifier" data-d="A model or program that checks whether an answer or reasoning step is correct.">verifier</span>,
  <span class="t" data-tterm="process reward model" data-d="A reward model that scores each step in a reasoning chain for search and pruning.">process reward model</span>,
  <span class="t" data-tterm="RLVR" data-d="Reinforcement learning that uses automatically verifiable rewards, such as answer matching or unit tests, in place of human preference labels.">reinforcement learning with verifiable rewards</span>.
</p>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">A model gets one try at a question right with probability \(p = 0.25\). If you sample 16 times, what is the approximate coverage, pass@16?</p>
  <ul class="opts">
    <li>25%</li>
    <li>64%</li>
    <li data-ok>About 99%</li>
    <li>100%</li>
  </ul>
  <p class="why">
    \(1 - 0.75^{16} = 1 - 0.0100 \approx 0.99\). The 16 candidates will almost certainly contain a correct answer.
    You still need to <em>pick it out</em>. Without a reliable judge, multiply coverage by the judge's accuracy \(q\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">You already sample 8 times and get 94% coverage, but live accuracy is only 62%. What is the most likely cause?</p>
  <ul class="opts">
    <li>You need more samples. Increase the count to 64.</li>
    <li data-ok>Selection is unreliable. Wrong answers agree and defeat voting, or verifier accuracy \(q\) sets the ceiling.</li>
    <li>The model has too few parameters.</li>
    <li>The temperature is too low.</li>
  </ul>
  <p class="why">
    Coverage is already 94%. More samples can push the upper bound past 99.9%, but accuracy is still limited by \(P_{\text{final}} \approx q\cdot\text{pass@}n\).
    Measure voting accuracy and verifier accuracy separately to see whether generation or selection is the bottleneck.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Which statement about process reward models (PRMs) and outcome reward models (ORMs) matches the evidence?</p>
  <ul class="opts">
    <li>ORM gives a denser signal, so it always does better on MATH.</li>
    <li>PRM needs no extra labels because it can derive them automatically from the final answer.</li>
    <li data-ok>Process supervision significantly outperforms outcome supervision on MATH, but PRM needs expensive step-level labels and bias can inflate its best-of-n scores.</li>
    <li>PRM is only useful for training and cannot guide search at inference time.</li>
  </ul>
  <p class="why">
    Lightman et al. (2023) reported that process supervision significantly outperformed outcome supervision. Their model solved 78% of a representative MATH test subset, at the cost of about 800,000 step-level labels.
    Zhang et al. (2025) found that synthetic PRM data from Monte Carlo estimates usually fell short of LLM-as-a-judge and human labels.
    Standard best-of-n evaluations can also overstate performance when the PRM accepts correct answers reached through faulty reasoning.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">A model has a single-try success rate of \(p = 0.4\). How many samples do you need to reach at least 95% coverage?</p>
  <ul class="opts">
    <li>3 samples</li>
    <li data-ok>6 samples</li>
    <li>10 samples</li>
    <li>20 samples</li>
  </ul>
  <p class="why">
    \(n_{\min} = \lceil \ln(0.05) / \ln(0.6) \rceil = \lceil (-2.996) / (-0.511) \rceil = \lceil 5.87 \rceil = 6\).
    This gives you <em>coverage</em>. To get the accuracy users see when the judge is unreliable, multiply by the judge's accuracy \(q\) (see 7.1 and Section 3).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">An 8B-class GQA model uses 128 KiB of KV cache per token. On a single 24 GB card, its bf16 weights take up 16 GB, and you reserve another 1.5 GB for activations and framework overhead. How many 8,192-token reasoning chains can you run at once?</p>
  <ul class="opts">
    <li>2 chains</li>
    <li data-ok>6 chains</li>
    <li>12 chains</li>
    <li>64 chains</li>
  </ul>
  <p class="why">
    You have \(24 - 16 - 1.5 = 6.5\) GB (about 6.06 GiB) of VRAM for the KV cache. Each 8k chain needs \(128\ \text{KiB} \times 8192 = 1\ \text{GiB}\).
    That gives \(6.06 / 1 = 6.06\), so 6 chains fit. Cut the length cap to 2,048 and each chain needs only 256 MiB (0.25 GiB). You can now run up to 24 chains at once.
    The main benefit of limiting thinking length is higher concurrency. A lower bill comes second.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">You want to show that more sampling improves reasoning. Your test set has only 50 questions, and you see accuracy rise from 35% to 45%. What is the most reasonable next step?</p>
  <ul class="opts">
    <li>Publish now. 10 percentage points is already a big gain.</li>
    <li data-ok>Expand to at least about 384 questions per group, or use a paired test. With 50 questions you can only distinguish gaps of about 28 percentage points.</li>
    <li>Expand to at least about 170 questions per group.</li>
    <li>Switch to a bigger model and run the test again.</li>
  </ul>
  <p class="why">
    The smallest gap a 50-question test set can distinguish is about \(0.28\) (28 percentage points). A gain of 10 percentage points sits entirely inside the noise.
    By this lecture's formula, \(n \approx 16\bar p(1-\bar p)/\delta^2 = 16 \times 0.4 \times 0.6/0.01 = 384\), so you need at least about 384 questions per group to distinguish a gap of 10 percentage points.
    With 170 questions, the smallest detectable gap is still \(28\sqrt{50/170} \approx 15.2\) percentage points. That still misses the observed gain.
    Repeatedly tuning the temperature or swapping test sets until a result is significant is classic p-hacking. Increase statistical power and keep the experimental conditions fixed
    so you can test the conclusion fairly.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">Your verifier has accuracy \(q = 0.7\), and you increase the samples per question from 8 to 64. What happens to the accuracy users see?</p>
  <ul class="opts">
    <li>It rises linearly with sample count and eventually approaches 100%.</li>
    <li data-ok>Coverage keeps rising, but \(q\) caps the accuracy users see at about 70%.</li>
    <li>It stays exactly the same because sampling has nothing to do with accuracy.</li>
    <li>It drops because there are more wrong answers among the candidates.</li>
  </ul>
  <p class="why">
    \(P_{\text{final}} \approx q \cdot (1 - (1-p)^n)\), so as \(n \to \infty\), accuracy only approaches \(q\).
    More samples buy coverage, with little gain in the accuracy users see once you hit that ceiling. You get a better return by spending the budget on the verifier.
    That follows directly from the equation in Section 3 showing how the verifier sets the ceiling.
  </p>
</div>

<div class="acc" data-t="Deep dive: Why search sometimes loses to repeated sampling and how to tell" data-badge="Advanced">
  <div class="acc-body">
    <p>
      In theory, search should be strictly better than sampling because it looks for a solution in a larger space. In practice, it often loses for three reasons.
    </p>
    <ol>
      <li>
        <strong>Process scores are noisy.</strong> Errors in the PRM's estimates at each step build up along the tree.
        Once you prune the right branch early, even a perfect search later cannot recover it. The worst mistake is to prune the wrong branch on the first pass.
      </li>
      <li>
        <strong>Branching multiplies search costs.</strong> A tree with width \(b\) and depth \(d\) needs about \(b^d\) evaluations.
        Taking \(n\) samples costs \(n\) full generations. For search to pay off, evaluating a step needs to be much cheaper and more reliable than generating a whole answer.
      </li>
      <li>
        <strong>Difficulty determines the best strategy.</strong> Snell et al. (2024) found that the best strategy depends on question difficulty.
        Extra search on easy questions wastes compute, and extra sampling on hard questions barely helps. Their compute-optimal allocation used that insight
        to improve efficiency by more than 4× over plain best-of-n.
      </li>
    </ol>
    <p>
      <strong>How to tell in practice</strong> Run three comparisons on the same questions with the same budget: \(n\) samples + voting, \(n\) samples + a verifier, and search.
      Report both coverage and final accuracy for all three. If search has higher coverage but lower final accuracy,
      the process scores are the bottleneck. Improve the verifier before spending on a deeper search tree.
    </p>
    <p>
      One engineering detail that's easy to miss is that the VRAM cost of a long CoT gets <em>multiplied</em> by the number of search branches.
      On a single card, the KV cache often limits what you can run before the algorithm does. Work out the VRAM budget first, then pick the algorithm.
    </p>
  </div>
</div>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Sources cited in this module (all checked against the original abstracts)</h4>
  <ul>
    <li><a href="https://arxiv.org/abs/2408.03314" target="_blank" rel="noopener">Snell, Lee, Xu, Kumar (2024) · Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters</a>. Compute-optimal allocation improved efficiency by more than 4× and beat a 14× larger model at matched FLOPs.</li>
    <li><a href="https://arxiv.org/abs/2407.21787" target="_blank" rel="noopener">Brown et al. (2024) · Large Language Monkeys: Scaling Inference Compute with Repeated Sampling</a>. Coverage was roughly log-linear across four orders of magnitude. SWE-bench Lite rose from 15.9% to 56% with 250 samples. Voting and reward models saturated after a few hundred samples.</li>
    <li><a href="https://arxiv.org/abs/2305.20050" target="_blank" rel="noopener">Lightman et al. (2023) · Let's Verify Step by Step</a>. Process supervision significantly outperformed outcome supervision and reached 78% on a MATH subset. PRM800K has about 800,000 step-level labels.</li>
    <li><a href="https://arxiv.org/abs/2501.07301" target="_blank" rel="noopener">Zhang et al. (2025) · The Lessons of Developing Process Reward Models in Mathematical Reasoning</a>. Synthetic PRM data from Monte Carlo estimates fell short of LLM-as-a-judge and human labels. Best-of-n PRM evaluation has an upward bias.</li>
    <li><a href="https://arxiv.org/abs/2107.03374" target="_blank" rel="noopener">Chen et al. (2021) · Evaluating Large Language Models Trained on Code</a>. An unbiased estimator for pass@k. Repeated sampling raised HumanEval from 28.8% to 70.2% with 100 samples per question.</li>
    <li><a href="https://arxiv.org/abs/2203.11171" target="_blank" rel="noopener">Wang et al. (2022) · Self-Consistency Improves Chain of Thought Reasoning in Language Models</a>. GSM8K +17.9%, SVAMP +11.0%, AQuA +12.2%, StrategyQA +6.4%, and ARC-challenge +3.9%.</li>
    <li><a href="https://arxiv.org/abs/2305.10601" target="_blank" rel="noopener">Yao et al. (2023) · Tree of Thoughts: Deliberate Problem Solving with Large Language Models</a>. On Game of 24, GPT-4 improved from 4% with CoT to 74%.</li>
    <li><a href="https://arxiv.org/abs/2305.14992" target="_blank" rel="noopener">Hao et al. (2023) · Reasoning with Language Model is Planning with World Model</a>. Use the LLM as both the world model and the agent, and use MCTS to plan the reasoning.</li>
    <li><a href="https://arxiv.org/abs/2501.19393" target="_blank" rel="noopener">Muennighoff et al. (2025) · s1: Simple test-time scaling</a>. SFT on s1K (1000 questions) plus budget forcing. It outperformed o1-preview by up to 27% on competition math and extrapolated from 50% to 57% on AIME24.</li>
    <li><a href="https://arxiv.org/abs/2412.21187" target="_blank" rel="noopener">Chen et al. (2024) · Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs</a>. Overthinking on easy questions and metrics for efficiency.</li>
    <li><a href="https://arxiv.org/abs/2501.12948" target="_blank" rel="noopener">DeepSeek-AI (2025) · DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning</a>. Reinforcement learning alone encourages reasoning without human-labeled reasoning trajectories. See Nature 645, 633–638 (2025).</li>
  </ul>
</section>
`

});
