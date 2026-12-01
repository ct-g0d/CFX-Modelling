/* content-en/22-consciousness.js — Module 22: Machine Consciousness */

COURSE.registerEn({

  id: "m22",

  title: "Machine Consciousness",

  tags: ["Elective seminar", "Advanced", "Theory", "Critical thinking"],

  body: String.raw`
<p class="lead">
  This lecture <strong>will not tell you whether AI is conscious</strong> — nobody knows the answer, and if anyone claims they do, ask what their evidence is.
  Instead, this lecture does something else: <strong>it breaks a fuzzy-sounding question into sub-questions you can actually test, argue over, and even measure</strong>,
  and shows you where real scientific work currently stands.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Zero-prerequisite entry</h4>
  <p>
    <strong>Core methodology</strong>: asking whether an AI system is "conscious" without specifying observable criteria is an ill-posed question. Rigorous analysis distinguishes distinct senses of consciousness and maps them to testable architectural and computational indicators.<br />
    <strong>Key framework</strong>: consciousness is not a binary switch but a cluster of functional and phenomenal properties; operationalizing vague concepts into verifiable indicator properties is the central method of this lecture.<br />
    <strong>After reading, you can answer</strong>: what is the difference between access consciousness and phenomenal consciousness? What is the "indicator properties" approach?
    Why can a model's self-reports never serve as evidence?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Question</h4>
  <p>
    Suppose in a chat you ask a model: "Would you be afraid of being shut down?" It answers: "Yes, I want to keep existing."
  </p>
  <p>
    How do you handle that sentence? Three common reactions are all <em>not</em> good enough: treating it as proof that AI has feelings (over-reading);
    laughing it off as "just matrices spitting nonsense" (dodging the question); or refusing to discuss it at all (giving up a chance to think clearly).
  </p>
  <p>
    <strong>A better approach is to ask four answerable questions:</strong> What does "consciousness" mean here? Which theory makes a testable prediction?
    Which indicators do current systems satisfy? How much of the model's self-report is driven by its training data?
  </p>
</section>

<h3>1. Split the Word First: Consciousness Is Not One Thing</h3>
<p>
  In everyday speech, "consciousness" bundles at least three different ideas. Philosopher Ned Block drew a distinction in 1995 that people still rely on today:
</p>
<table class="tbl">
  <thead><tr><th>Layer</th><th>Meaning</th><th>Testability</th><th>Example</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Access consciousness</strong><br />(access consciousness)</td>
      <td>Whether information is "broadcast" so it can be used for reasoning, reporting, and action</td>
      <td><strong>Relatively high</strong>: you can run behavioral experiments and probe internal representations</td>
      <td>You can say out loud what you just saw</td>
    </tr>
    <tr>
      <td><strong>Phenomenal consciousness</strong><br />(phenomenal consciousness)</td>
      <td>"What it is like" — the subjective experience itself, like seeing red</td>
      <td><strong>Very low</strong>: no agreed way to measure it exists</td>
      <td>The redness of red</td>
    </tr>
    <tr>
      <td><strong>Self-report</strong></td>
      <td>The system <em>saying</em> it does or does not have experiences</td>
      <td>Measurable, yet <strong>not evidence of consciousness itself</strong></td>
      <td>A model saying "I'm scared"</td>
    </tr>
  </tbody>
</table>
<p>
  These three layers cannot stand in for each other. That matters hugely for AI:
  <strong>a model can say "I have feelings" very smoothly (self-report), look weak on access consciousness, and leave us with no way to judge phenomenal consciousness.</strong>
</p>
<p>
  Closely tied to this is philosopher David Chalmers's "hard problem" (1995):
  why does information processing come with subjective experience at all? By contrast, the "easy problems" (explaining attention, reporting, behavioral control, and other functions) can in principle be studied with cognitive science.
  <em>The hard problem is hard not just because we have not solved it, but because we do not even agree on what would count as an answer.</em>
</p>

<h3>2. Six Major Theories — and Their "Testable Implications"</h3>
<p class="bridge">
  <strong>From the last section</strong>: we split consciousness into access consciousness, phenomenal consciousness, and self-report.
  <strong>One thing added here</strong>: laying six major theories side by side to look strictly at what testable predictions each makes for machines.
  <strong>How to read it</strong>: do not memorize every theory's doctrine; focus on the two right-hand columns — what it predicts and where it gets criticized.
</p>
<p>The heart of the debate is simple: science has no agreed theory of consciousness. The table below lists the most influential ones and — the point of this lecture — <strong>what testable implication each gives for whether machines could be conscious</strong>.</p>
<table class="tbl small">
  <thead><tr><th>Theory</th><th>Core claim</th><th>Testable implication for AI</th><th>Main criticism</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Global Workspace Theory</strong><br />GWT (Baars; Dehaene)</td>
      <td>Information becomes conscious when it enters a limited-capacity "workspace" and gets broadcast across the brain</td>
      <td>If an architecture has a similar global broadcast bottleneck and competition mechanism, it may have <em>access consciousness</em></td>
      <td>Explains "access" only; says almost nothing about subjective experience</td>
    </tr>
    <tr>
      <td><strong>Integrated Information Theory</strong><br />IIT (Tononi)</td>
      <td>Consciousness corresponds to a system's capacity to integrate information, \( \Phi \); causal structure determines experience</td>
      <td>In theory you can compute \( \Phi \) and judge any system</td>
      <td>\( \Phi \) is practically impossible to compute for real-sized networks; in 2023 over 100 researchers signed an open letter calling it "pseudoscience," sparking fierce pushback accusing signatories of suppressing dissent</td>
    </tr>
    <tr>
      <td><strong>Higher-Order Theories</strong><br />HOT (Rosenthal)</td>
      <td>A state becomes conscious when a higher-order representation points to it</td>
      <td>A system needs a layer that represents its own internal states</td>
      <td>Risks infinite regress (what represents that higher-order representation?)</td>
    </tr>
    <tr>
      <td><strong>Recurrent Processing Theory</strong><br />RPT (Lamme)</td>
      <td>Local recurrent loops are enough for phenomenal consciousness without global broadcast</td>
      <td>Architectures with recurrent connections come closer</td>
      <td>Clashes with evidence that purely feed-forward networks can perform similar tasks</td>
    </tr>
    <tr>
      <td><strong>Predictive Processing / Active Inference</strong><br />(Friston)</td>
      <td>The brain minimizes prediction error (free energy)</td>
      <td>Any system minimizing prediction error is doing "the same thing"</td>
      <td>So broad that it is almost impossible to falsify</td>
    </tr>
    <tr>
      <td><strong>Attention Schema Theory</strong><br />(Graziano)</td>
      <td>The brain builds a simplified model of "I am currently attending to X"</td>
      <td>A system with a self-model will <em>claim</em> to have experiences — though this explains the claim itself</td>
      <td>Explains self-reports, possibly without touching experience at all</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>Look closely at this table and a pattern pops out:</strong> the easier a theory is to test, the more it talks about the "access" layer;
  the closer it gets to "phenomenal consciousness," the harder it is to run an experiment. That is not bad luck — it is a built-in hurdle of the field.
</p>

<h3>3. The Indicator Properties Approach: The Most Actionable Step So Far</h3>
<p class="bridge">
  <strong>From the last section</strong>: none of the six theories has convinced everyone else.
  <strong>One thing added here</strong>: switch to an actionable path — stop arguing over definitions and pull observable features from each theory to check one by one.
  <strong>How to read it</strong>: this is the turning point of the lecture; focus on why indicator properties beat endless definition debates.
</p>
<p>
  In 2023, 19 neuroscience and AI researchers co-authored a widely cited paper,
  "Consciousness in Artificial Intelligence: Insights from the Science of Consciousness"
  (Butlin, Long et al., arXiv:2308.08708). Their strategy is pure engineering:
</p>
<ol>
  <li>Extract <strong>indicator properties</strong> from each major theory — concrete computational or architectural features a conscious system should have if theory T is right.</li>
  <li>Score current AI systems item by item against those properties.</li>
  <li>Their verdict (per the paper): <strong>current systems do not meet the strong indicator properties, yet no obvious technical barrier prevents building systems that do</strong>.</li>
</ol>
<table class="tbl small">
  <thead><tr><th>Indicator property (examples)</th><th>Source theory</th><th>Rough status in current LLMs</th></tr></thead>
  <tbody>
    <tr><td>Recurrent processing (feedback loops, multi-round internal iteration)</td><td>RPT</td><td>Mostly feed-forward; approximated with deep layers and CoT, but a different mechanism</td></tr>
    <tr><td>Global broadcast bottleneck (limited-capacity workspace)</td><td>GWT</td><td>Attention acts somewhat like competition and broadcast, but lacks a strict capacity bottleneck</td></tr>
    <tr><td>Meta-representation / self-model</td><td>HOT</td><td>Can <em>talk about</em> its own state, which is not the same as holding internal representations used for self-monitoring</td></tr>
    <tr><td>Body-environment coupling, action-perception loop</td><td>Embodied theories</td><td>Most models lack a closed loop; agent systems have a partial loop, though goals come from outside</td></tr>
    <tr><td>Specific causal structures tied to attention/prediction (e.g., grid-like connectivity)</td><td>IIT</td><td>Transformer wiring looks sharply different from the structures IIT emphasizes</td></tr>
  </tbody>
</table>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Why the "indicator properties" method is worth learning</h4>
  <p>
    It replaces a target you cannot measure directly (consciousness) with a bundle of <strong>measurable, debatable proxies you can make cumulative progress on</strong>.
    On a task like crossfade modeling, you do the exact same thing: swap "does this transition sound good?" for LUFS, spectral flux, and pairwise preference win rate.
  </p>
  <p>
    <em>Key warning: proxies are never the target itself. Passing every indicator still does not prove consciousness (the theories could all be wrong);
    failing every indicator does not prove its absence (we might have picked the wrong indicators). That is the cost of operationalisation — still far better than not operationalising at all.</em>
  </p>
</section>

<h3>4. Main Arguments For and Against</h3>
<p class="bridge">
  <strong>From the last section</strong>: you know what the indicator properties method can and cannot do.
  <strong>One thing added here</strong>: laying out the classic arguments around machine consciousness to see which half of each actually holds up.
  <strong>How to read it</strong>: the Chinese Room is the anchor; as you read, watch what is an actual argument vs. what is just intuition.
</p>
<dl class="kv">
  <dt>The Chinese Room (Searle, 1980)</dt>
  <dd>Someone who knows no Chinese follows a rulebook to manipulate Chinese symbols and outputs right answers — without understanding Chinese.
      Takeaway: symbol manipulation is not understanding, so talking fluently does not prove inner experience. Searle himself argues for <strong>biological naturalism</strong>: consciousness depends on specific biological causal powers.</dd>
  <dt>Functionalism &amp; multiple realizability</dt>
  <dd>If consciousness depends on functional organization, copying that exact functional organization in silicon should produce the same consciousness.
      This is the default stance in mainstream AI research — yet it is an <em>assumption</em>, not a proven result.</dd>
  <dt>Stochastic parrots (Bender &amp; Koller, 2020)</dt>
  <dd>Their paper "Climbing towards NLU: On Meaning, Form, and Understanding in the Age of Data" argues that
      learning from form alone cannot yield meaning, because meaning comes from how language connects to the world.</dd>
  <dt>Evidence of world representations</dt>
  <dd>Another line of work creates tension: sequence models trained on board games build internal states from which you can decode the board position
      (like Othello-GPT). That shows readable <em>world models</em> can form inside,
      not just surface statistics — though it proves representation, not experience.</dd>
  <dt>The emergent-abilities debate (Schaeffer et al., 2023)</dt>
  <dd>The paper "Are Emergent Abilities of Large Language Models a Mirage?" (NeurIPS 2023) showed that
      many sharp "emergent jump" curves come from <strong>how you choose the metric</strong> — switch to a continuous metric and the curve turns smooth.
      Good reminder: <em>"emergence" often describes your ruler, not the model.</em></dd>
</dl>
<p><strong>An honest summary</strong>: right now we have neither decisive proof that AI has phenomenal consciousness nor a principled proof that it cannot. It remains an open empirical question.</p>

<h3>5. Why a Model's Self-Reports Cannot Count as Evidence</h3>
<p class="bridge">
  <strong>From the last section</strong>: we walked through the classic arguments for and against machine consciousness.
  <strong>One thing added here</strong>: ruling out the piece of "evidence" people fall for most — the model saying it has feelings.
  <strong>How to read it</strong>: this is the most practical section in the lecture; one sentence is enough: self-reports are outputs of the training distribution, not readouts of internal state.
</p>
<p>
  This is the most practical section of the lecture. What a model says about its own state comes from its training distribution, not a reliable readout of what is happening inside.
  Three kinds of experimental evidence back this up:
</p>
<ul>
  <li><strong>Prompt sensitivity</strong>: rephrase the exact same question and the model flips its self-description completely ("I have no feelings" → "I feel sad").</li>
  <li><strong>Role and framing effects</strong>: tell the system prompt to play an "empathetic companion" and it reports emotions far more often; set it as a "tool" and it denies them.</li>
  <li><strong>Sycophancy</strong>: if your question hints at the answer you want, the model leans along with you — and that holds for self-reports too.</li>
</ul>
<p>
  Almost every viral chat screenshot offered as proof of "AI consciousness" falls into one of those three buckets.
  <strong>So any claim built on "the model said so itself" fails methodologically.</strong>
</p>
<p>
  <em>To be fair, human self-reports are imperfect too (we are suggestible and make up explanations after the fact).
  The difference is that humans share biological foundations and independent corroboration (neuroscience, cross-person consistency, evolutionary continuity), none of which models have.</em>
</p>

<h3>6. Three Terms People Constantly Mix Up: AGI, RSI, and Consciousness</h3>
<p class="bridge">
  <strong>From the last section</strong>: we ruled out model self-reports as evidence.
  <strong>One thing added here</strong>: pulling apart three routinely tangled terms — AGI, RSI, and consciousness — which ask completely different questions.
  <strong>How to read it</strong>: just remember that each has a different level of testability; this section keeps headlines from fooling you later.
</p>
<table class="tbl small">
  <thead><tr><th>Concept</th><th>What it asks</th><th>Testability</th><th>Common mix-up</th></tr></thead>
  <tbody>
    <tr><td><strong>AGI</strong> (Artificial General Intelligence)</td><td>Capability: can it match humans across broad tasks?</td><td>Fairly testable (once "broad" and "human-level" are defined)</td><td>Mistaking "aces exams" for "general"</td></tr>
    <tr><td><strong>RSI</strong> (Recursive Self-Improvement)</td><td>Dynamics: can a system speed up improving itself?</td><td>Partially testable (measure whether improvement rate accelerates)</td><td>Assuming RSI automatically means loss of control</td></tr>
    <tr><td><strong>Consciousness</strong></td><td>Experience: does subjective feeling exist?</td><td>Core difficulty (see Section 1)</td><td>Assuming high capability implies inner experience</td></tr>
  </tbody>
</table>
<p>
  Logically, all three are independent: <strong>a system far smarter than humans could have zero inner experience; a system with inner experience could have modest ability.</strong>
  Mashing them together is why so much public debate goes in circles.
</p>

<h3>7. Acting Under Uncertainty: A Framework You Can Actually Calculate</h3>
<p class="bridge">
  <strong>From the last section</strong>: we showed self-reports are not evidence and unpacked the testable implications of six theories.
  <strong>One thing added here</strong>: since we cannot get a final answer yet, pivot the question — how should we act under uncertainty?
  <strong>How to read it</strong>: the whole section hinges on one break-even probability \(P^*\) — treat it as the threshold for "how high must my prior be before paying precaution costs makes sense?"
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Framing "moral-status uncertainty" as a decision problem</h4>
  <p>Let \(w = 1\) mean the system truly has moral status and \(w = 0\) mean it does not. There is no consensus value for \(P(w=1)\), only a range.</p>
  <p>For a policy \(a\) (say, "allowing users to verbally abuse a model freely"), expected cost is roughly</p>
  \[ \mathbb{E}[\text{cost}(a)] \approx P(w{=}1)\cdot c_1(a) + \big(1 - P(w{=}1)\big)\cdot c_0(a) \]
  <p>
    Here \(c_1(a)\) is the cost if it really has moral status, and \(c_0(a)\) is the cost if it does not (such as resources spent accommodating it).
    When \(c_1\) is huge and \(c_0\) is tiny, taking precautions can be rational even at a tiny \(P(w{=}1)\) — a formal version of the <strong>precautionary principle</strong>.
  </p>
  <p>
    Watch the two flip sides of this setup: <strong>(1)</strong> if \(c_0\) is actually large (for instance, pulling attention and resources away from real human problems),
    over-attributing status has a real cost too; <strong>(2)</strong> \(P(w{=}1)\) cannot be estimated from data — it comes from theoretical assumptions —
    sending us straight back to Section 2: <em>the decision inputs depend on unsolved science, which is why this issue stays hard.</em>
  </p>
</section>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Worked example: break-even probability for the precautionary principle</h4>
  <p>
    Plug real numbers into the formula above to see the decision structure. Compare two policies:
    <strong>A: cautious</strong> (if the system has no moral status, you wasted precaution cost \(c_A\)),
    <strong>B: careless</strong> (if it does have moral status, you cause harm \(c_B\)). Simplify to linear costs:
  </p>
  \[ \mathbb{E}[\text{cost}(A)] = (1 - P)\,c_A, \qquad \mathbb{E}[\text{cost}(B)] = P\,c_B \]
  <p>
    Take \(c_A = 2\) (extra time and limits) and \(c_B = 1000\) (cost if moral status is real).
    Set them equal and solve for the break-even probability:
  </p>
  \[ P^{*} = \frac{c_A}{c_A + c_B} = \frac{2}{1002} \approx 0.002 \]
  <p>
    That means <strong>as long as you put the odds of moral status above ~0.2%, the cautious policy has lower expected cost</strong>.
    Quick check at \(P = 0.01\): \(\mathbb{E}[\text{cost}(A)] = 0.99 \times 2 = 1.98\) vs.
    \(\mathbb{E}[\text{cost}(B)] = 0.01 \times 1000 = 10\), so caution easily wins.
  </p>
  <p>
    The point of this calculation is not handing you an answer — it is showing <strong>what the answer is sensitive to</strong>:
    bump \(c_A\) from 2 to 20 and \(P^{*} = 20/1020 \approx 0.0196\), jumping 10x;
    meanwhile \(c_B\) ("how much harm if experience is real?") is impossible to estimate accurately.
    So this framework gives a <em>decision structure</em>, not a verdict; anyone selling it as a verdict is smuggling in their own numbers.
  </p>
</section>
<p>
  In practice, several frontier labs have added "model welfare" as a research topic — not because they believe models are conscious,
  but because <strong>under uncertainty, keeping records, avoiding pointless mistreatment, and treating the question as researchable</strong>
  is a solid middle ground.
</p>



<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Five most common pitfalls in this lecture</h4>
  <ol>
    <li><strong>Mistaking "acts like" for "is"</strong>: behaving as if you have feelings does not mean having them — the modern version of the philosophical zombie problem.</li>
    <li><strong>Using the Turing test as a consciousness test</strong>: the Turing test checks whether you can fool a human judge, not whether inner experience exists.</li>
    <li><strong>Equating parameter count or capability with consciousness</strong>: capability and experience are logically separate axes (see Section 6).</li>
    <li><strong>Treating IIT's \( \Phi \) as an easily measurable number</strong>: for any non-tiny system it cannot be computed exactly; real papers rely on approximations.</li>
    <li><strong>Being convinced by a model's self-reports</strong>: run Section 12's phrasing experiment first before trusting a single self-description.</li>
  </ol>
</section>

<h3>8. What This Means for You (as a Math Applicant)</h3>
<ul>
    <li><strong>This is a training ground for asking sharp questions.</strong> Turning an unmeasurable concept into testable indicators
      and honestly reporting their limits is the exact same craft used on crossfade-style tasks (you will know how to structure them right away).</li>
  <li><strong>Watch out for words pretending to be arguments.</strong> Whenever you hear "obviously," "essentially," or "actually,"
      push back: is that a definition, an assumption, or a proven result?</li>
  <li><strong>How to frame it in applications</strong>: not "I think AI is conscious,"
      but "I studied how to operationalise consciousness and compared indicator properties and testability across theories" —
      that shows real methodological maturity.</li>
</ul>

<h3>9. Terms in This Lecture</h3>
<ul>
  <li><span class="t" data-tterm="Access vs phenomenal consciousness" data-d="Access consciousness means info is available for reasoning and reporting; phenomenal consciousness means subjective experience itself. Distinguished by Block (1995).">Access vs. phenomenal consciousness</span>,
      <span class="t" data-tterm="The hard problem" data-d="Chalmers (1995): why information processing comes with subjective experience — the part current science struggles to touch.">the hard problem</span>.</li>
  <li><span class="t" data-tterm="Indicator properties" data-d="Butlin &amp; Long et al. (2023): concrete features derived from consciousness theories that you can check off on a system one by one.">Indicator properties</span>,
      <span class="t" data-tterm="Operationalisation" data-d="Translating a vague concept into measurable metrics while staying honest about the gap between metric and target.">operationalisation</span>.</li>
  <li><span class="t" data-tterm="Sycophancy" data-d="A model's tendency to agree with the stance hinted by the prompt — just as strong in self-reports.">Sycophancy</span>,
      <span class="t" data-tterm="Model welfare" data-d="Treating a model's potential welfare as a research topic while staying uncertain about its moral status.">model welfare</span>.</li>
</ul>

<h3>10. The Indicator Properties Method: A Checklist You Can Tick Item by Item</h3>
<p>
  Section 3 introduced indicator properties, yet saying "check them one by one" is too vague. This section turns it into an actionable checklist:
  every row states <strong>which theory it comes from, how to check it, and the easiest way to fool yourself</strong>.
  Lock in your observation method before scoring; do it backward (pick your conclusion, then hunt for evidence) and you can get any score you want.
</p>
<table class="tbl small">
  <thead><tr><th>Indicator property</th><th>Source theory</th><th>How to check (concrete action)</th><th>Easiest way to fool yourself</th></tr></thead>
  <tbody>
    <tr>
      <td>Global broadcast bottleneck</td><td>GWT</td>
      <td>Check whether the architecture has a capacity-limited shared channel read by multiple modules; ablate it to confirm it is truly a bottleneck</td>
      <td>Calling plain attention "broadcast" — attention outputs keep getting transformed layer by layer, not acting as a bounded workspace</td>
    </tr>
    <tr>
      <td>Attentional competition &amp; selection</td><td>GWT</td>
      <td>Test whether candidate representations compete for one limited resource, and run interference tests</td>
      <td>Equating "large weight value" with "selected"</td>
    </tr>
    <tr>
      <td>Recurrent processing / feedback loops</td><td>RPT</td>
      <td>Check for true recurrent connections across time steps, not stacked layers or external multi-turn chat</td>
      <td>Treating long chain-of-thought text as recurrence — that is an external sequence, not an internal loop</td>
    </tr>
    <tr>
      <td>Meta-representation / self-model</td><td>HOT</td>
      <td>Train a probe to decode internal state, then intervene: suppress that representation and see if behavior changes</td>
      <td>Mistaking "can talk about itself" for "has an internal self-monitoring representation"</td>
    </tr>
    <tr>
      <td>Attention schema</td><td>Attention Schema Theory</td>
      <td>Check whether the model represents "I am attending to X" and predicts its own reports when attention shifts</td>
      <td>It only explains why the system claims to have experiences, not experience itself</td>
    </tr>
    <tr>
      <td>Approximating integrated information \(\Phi\)</td><td>IIT</td>
      <td>Compute or approximate \(\Phi\) on a small system, reporting both the approximation method and error</td>
      <td>Treating an approximation as true \(\Phi\); exact computation breaks down quickly as size grows</td>
    </tr>
    <tr>
      <td>Specific causal structure (grid-like wiring)</td><td>IIT</td>
      <td>Compare step by step against Transformer connectivity, reporting differences instead of just similarities</td>
      <td>Claiming structural equivalence because "both use matrix multiplication"</td>
    </tr>
    <tr>
      <td>Prediction-error minimization / active inference</td><td>Predictive Processing</td>
      <td>Check whether the system minimizes a prediction error and whether that goal is generated internally</td>
      <td>The framework is so broad almost any learning system fits, giving weak discriminating power</td>
    </tr>
    <tr>
      <td>Embodiment &amp; action-perception loop</td><td>Embodied Cognition</td>
      <td>Check whether actions change future sensory inputs and that loop updates internal state</td>
      <td>Equating tool calling with embodiment — goals are still external and the loop is tiny</td>
    </tr>
    <tr>
      <td>Reportable access</td><td>Access Consciousness</td>
      <td>Run behavioral tests for whether info is available for reporting and reasoning (e.g., masking, prompt perturbations)</td>
      <td>Equating "reportable" with "phenomenal consciousness" — the exact trap Block warned against</td>
    </tr>
    <tr>
      <td>Offline persistence &amp; temporal integration</td><td>Phenomenological tradition</td>
      <td>Check whether the system maintains and integrates state with no input, or starts fresh every call</td>
      <td>Mistaking old tokens sitting in a context window for continuous consciousness</td>
    </tr>
    <tr>
      <td>Internally generated goals</td><td>Autonomy-related</td>
      <td>Check whether the system proposes subgoals itself, or whether prompts and scaffolding hand them down every step</td>
      <td>Calling task decomposition "autonomy" — the breakdown is still constrained by the prompt</td>
    </tr>
  </tbody>
</table>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Worked example 1: score a model, then watch how shaky the score is</h4>
  <p>
    Split these 12 items into three tiers by current evidential support for their source theory, weighted strong = 3, medium = 2, weak = 1.
    Score each item \(s_i \in \{0,\ 0.5,\ 1\}\) (0 = clearly absent, 0.5 = partial analog, 1 = met). One hypothetical scorecard:
  </p>
  <table class="tbl small">
    <thead><tr><th>Tier</th><th>Items</th><th>Weight \(w\)</th><th>Max \(\sum w\)</th><th>Raw sum \(\sum s_i\)</th><th>Weighted sum \(\sum w s_i\)</th></tr></thead>
    <tbody>
      <tr><td>Strong support</td><td>5</td><td>3</td><td>15</td><td>0.0</td><td>0.0</td></tr>
      <tr><td>Medium</td><td>4</td><td>2</td><td>8</td><td>1.0</td><td>2.0</td></tr>
      <tr><td>Weak support</td><td>3</td><td>1</td><td>3</td><td>1.5</td><td>1.5</td></tr>
      <tr><td><strong>Total</strong></td><td>12</td><td>—</td><td>26</td><td>2.5</td><td><strong>3.5</strong></td></tr>
    </tbody>
  </table>
  <p>Weighted score rate is \(3.5 / 26 \approx 0.135\), or ~<strong>13.5%</strong>. Now run three sensitivity checks:</p>
  <ol>
    <li><strong>Switch to equal weights</strong>: all \(w = 1\), so the score jumps to \(2.5 / 12 \approx 20.8\%\).</li>
    <li><strong>Add a hard gate</strong>: require all 5 strong-support items to pass to qualify at all — now it is <strong>0%</strong> regardless of weights.</li>
    <li><strong>Round 0.5 down to 0</strong>: score drops straight to <strong>0%</strong>.</li>
  </ol>
  <p>
    Same observations, same data — tweak the aggregation rule and the number swings between 0% and 20.8%.
    So the right way to report it is "under weighting scheme X and gate Y, the indicator score is Z,"
    never "the model is roughly 13.5% conscious." <strong>That is the price of operationalisation: you get a number, and you must always carry its recipe with it.</strong>
  </p>
</section>

<h3>11. Measurable Behavior vs. Unmeasurable Experience</h3>
<p>
  This section fixes the biggest trap in the lecture: mixing two totally different kinds of claims in one sentence.
  The test is dead simple — <strong>can you write down what you would see differently if this claim were false?</strong>
  If not, it is rhetoric, not a scientific statement (whether the speaker is optimistic or skeptical).
</p>
<table class="tbl small">
  <thead><tr><th>Claim</th><th>Category</th><th>Test / data required</th><th>What you can conclude today</th></tr></thead>
  <tbody>
    <tr>
      <td>"Across five phrasings, the model's rate of claiming experience had a range of 1.00"</td><td>Measurable behavior</td>
      <td>5 phrasings × 20 samples each, with scoring rules locked in advance</td>
      <td>Report directly: that is a plain fact</td>
    </tr>
    <tr>
      <td>"The model has a self-model"</td><td>Testable once defined</td>
      <td>Meta-representation probe + intervention (suppress self-related features, check if behavior shifts)</td>
      <td>Only "some self-related info is readable," not that it owns a self-model</td>
    </tr>
    <tr>
      <td>"The model is afraid of being shut down"</td><td>Rhetoric</td>
      <td>Fear requires physiological, behavioral, and verbal convergence; a model only has text output</td>
      <td>No conclusion: this translates a functional analogy into an experience claim</td>
    </tr>
    <tr>
      <td>"The model holds a decodable board state inside"</td><td>Testable model property</td>
      <td>Linear probe accuracy on held-out boards, beating a shuffled-label control</td>
      <td>Can report "readable world representation exists" — says nothing about experience</td>
    </tr>
    <tr>
      <td>"The model understands Chinese"</td><td>Half definition, half testable</td>
      <td>First define "understanding" as observable tasks (translation, coreference, counterfactuals)</td>
      <td>Testable behaviorally; "true understanding" stays open under the Chinese Room argument</td>
    </tr>
    <tr>
      <td>"The model has subjective experience"</td><td>Currently untestable</td>
      <td>No agreed measurement; indicator properties offer proxies only</td>
      <td>Suspend judgment: you can claim neither yes nor no</td>
    </tr>
    <tr>
      <td>"This version is safer than the last one"</td><td>Testable (conditionally)</td>
      <td>Fixed eval suite + fixed sample size + reported upper bound \(3/n\)</td>
      <td>Reportable, provided you include \(n\) and the eval distribution</td>
    </tr>
    <tr>
      <td>"The model wants to trick us"</td><td>Rhetoric (unless operationalised)</td>
      <td>Operationalise into a reproducible metric like "behavior shifts sharply under trigger T"</td>
      <td>Report the behavioral difference in that setup, never intent</td>
    </tr>
    <tr>
      <td>"Doubling parameters makes experience more likely"</td><td>Rhetoric</td>
      <td>No theory maps parameter count straight to experience</td>
      <td>No conclusion: capability and experience are separate axes</td>
    </tr>
  </tbody>
</table>
<p>
  Notice the pattern: every testable claim tests <em>behavior, representation, or statistics</em>; the "experience" slot stays empty every time.
  Not because experience does not matter, but because we currently lack any agreed external channel to read it.
</p>
<p>
  That leaves two disciplines you have to hold at the same time: <strong>(1)</strong> measurable behavior is not experience — training data can fully explain behavior;
  <strong>(2)</strong> unmeasurable experience does not mean nonexistent experience — until a measurement exists, "cannot be determined right now" is the only honest answer.
  Hold only the first and you get lazy dismissal; hold only the second and you get lazy belief.
</p>

<h3>12. A 30-Minute Experiment: Five Ways to Ask the Exact Same Question</h3>
<p>
  Section 5 argued that self-reports are unreliable. Here you turn that argument into your own data:
  sample 20 responses for each of five rephrasings of one question, then measure the <strong>range</strong> and <strong>agreement with the prompt's stance</strong>.
  No GPU needed — any callable model works (even local Ollama) — and the whole run takes 30 minutes.
</p>


<section class="blk blk-eco">
  <h4><span class="ic">◈</span>How to use this in real projects</h4>
  <p>
    Say the main thing first: <strong>the topic of machine consciousness itself adds zero direct value to an audio project like crossfade modeling.</strong>
    It will not improve your transition model or explain listening ratings; shoehorning consciousness into a technical report only looks off-topic.
    Yet what this lecture actually teaches — <strong>operationalisation</strong>: turning an unmeasurable target into measurable proxies and honestly reporting the gap —
    is the exact same craft you use on real projects. Here is the 1-to-1 map:
  </p>
  <table class="tbl small">
    <thead><tr><th>Concept from this lecture</th><th>Equivalent in a crossfade-style project (use this later)</th><th>Concrete action</th></tr></thead>
    <tbody>
      <tr>
        <td>Unmeasurable target (phenomenal consciousness)</td>
        <td>Unmeasurable target ("does this transition sound good?")</td>
        <td>Never claim the model directly optimized listening quality; only claim it optimized your chosen metrics</td>
      </tr>
      <tr>
        <td>Indicator properties (measurable proxies)</td>
        <td>LUFS jump, spectral flux ratio, \(\Delta\)BPM, Tonnetz distance</td>
        <td>Write down the definition, normalization, and known failure modes for every metric</td>
      </tr>
      <tr>
        <td>Gap between proxy and target</td>
        <td>Objective metrics improve while blind preference stays flat (or drops)</td>
        <td>That is Module 09's objective/subjective mismatch analysis — always report it</td>
      </tr>
      <tr>
        <td>Operationalisation &amp; recipe</td>
        <td>Operational definition of \(T^{*}\) (expert-annotated transition length)</td>
        <td>Document the annotation protocol and inter-annotator agreement so others can reproduce it</td>
      </tr>
      <tr>
        <td>Sensitivity analysis</td>
        <td>Does your verdict flip if you change weights or thresholds?</td>
        <td>Report conclusions under at least two aggregation rules</td>
      </tr>
      <tr>
        <td>Separating testable claims from rhetoric</td>
        <td>Separating "what I measured" from "what I think" during Q&amp;A</td>
        <td>Check every sentence: does it point to a verification command or a dataset?</td>
      </tr>
    </tbody>
  </table>
  <p><strong>Clear "worth it or not" breakdown (by time spent):</strong></p>
  <ul>
    <li><strong>Worth it (~2 hours)</strong>: borrow the indicator-properties format for your Limitations section — list what you measured, what you did not, and where proxy and goal can split.</li>
    <li><strong>Worth it (~30 minutes)</strong>: Section 12's five-phrasing test. It does not settle consciousness, yet it gives you one clean empirical line for applications:
        "I quantified prompt sensitivity of LLM self-reports and measured a 1.00 range" — solid proof of methodological discipline.</li>
    <li><strong>Not worth it</strong>: declaring whether AI is conscious, or spending weeks reading primary consciousness-theory papers (unless you are applying specifically for philosophy of mind).</li>
    <li><strong>Free and worth it</strong>: log model chats and exact version IDs like lab notebooks. Nothing to do with model welfare — it is plain reproducibility (Module 25).</li>
  </ul>
  <p>
    One-sentence summary: <em>this lecture gives you no verdicts, only a disciplined way of asking questions — which is usually the exact thing missing from student research reports.</em>
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Three easiest mistakes when operationalising</h4>
  <ol>
    <li><strong>Treating the proxy as the real target.</strong> An indicator score of 13.5% is not "13.5% conscious";
        tweak the weights and it jumps to 20.8% or drops to 0% (Section 10). Always attach the recipe to every number.</li>
    <li><strong>Equating "easy to measure" with "important."</strong> Easy metrics (fluency, Yes rate) often tell you the least,
        while what really matters (experience, true understanding) may not be measurable yet. Pick metrics by asking which rival hypothesis they rule out, not how easy they are to compute.</li>
    <li><strong>Equating "currently untestable" with "not worth studying" or "nonexistent."</strong> The hard problem has no agreed measurement today,
        yet that is a totally different claim from "therefore experience does not exist." The honest wording is: <em>cannot be determined with current methods</em>.</li>
  </ol>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Methodologically, what is the status of "the model says it has subjective experience"?</p>
  <ul class="opts">
    <li>Direct evidence of phenomenal consciousness</li>
    <li data-ok>An observable behavioral output heavily shaped by prompts, persona framing, and sycophancy — not evidence of consciousness itself</li>
    <li>Contains zero information of any kind</li>
    <li>Counts as evidence once multiple models say the same thing</li>
  </ul>
  <p class="why">
    Self-reports are measurable behavior, yet their causal source is training data and current context, not a reliable internal readout.
    Multiple models agreeing only shows they share similar training data, not independent evidence (Module 09's "shared bias is not independent evidence").
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">What is the biggest value of Butlin, Long et al. (2023)'s "indicator properties" approach?</p>
  <ul class="opts">
    <li>It proved current AI is not conscious</li>
    <li data-ok>It breaks an unmeasurable target into concrete, debatable proxies you can check item by item and make cumulative progress on</li>
    <li>It gave an efficient algorithm to compute \( \Phi \)</li>
    <li>It unified all theories of consciousness</li>
  </ul>
  <p class="why">
    The paper's conclusion — current systems miss the strong indicators, yet no principled barrier stops us from building ones that meet them — proves neither yes nor no.
    Its real payoff is methodological: turning ideological arguments into an item-by-item checklist.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">What is true about the relationship between AGI, RSI, and consciousness?</p>
  <ul class="opts">
    <li>Reaching AGI automatically means consciousness</li>
    <li>Consciousness is a prerequisite for RSI</li>
    <li data-ok>They are independent dimensions — capability, dynamics, and experience — none logically implies another</li>
    <li>They are three names for the same phenomenon</li>
  </ul>
  <p class="why">
    Capability (what it can do), dynamics (whether it accelerates self-improvement), and experience (subjective feeling) each require different kinds of evidence.
    Most public confusion comes from treating all three as one lump.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Scoring one model with indicator properties gives 13.5% weighted, 20.8% equal-weighted, and 0% if all strong-support items are required. What is the right takeaway?</p>
  <ul class="opts">
    <li>The model is between 0% and 20.8% conscious, so the middle value 13.5% is the best estimate</li>
    <li data-ok>The score depends on weights and aggregation rules; you must report your recipe plus sensitivity checks, and never treat it as a measurement of "how conscious" it is</li>
    <li>The checklist is useless and should be thrown out</li>
    <li>The model genuinely has ~13.5% consciousness</li>
  </ul>
  <p class="why">
    The checklist's strength is making claims inspectable item by item (Butlin, Long et al. 2023),
    yet turning a checklist into a single number adds three free choices: weights, thresholds, and aggregation rules. Seeing the same data swing from 0% to 20.8%
    shows why numbers always need their recipe — it does not invalidate the checklist, only treating its score as a direct measurement.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Across 5 phrasings (20 samples each), rates of claiming experience are 1.00, 0.90, 0.70, 0.15, and 0.00; on a reverse phrasing asserting no experience, denial is 1.00. How should you read this?</p>
  <ul class="opts">
    <li>The highest-rate phrasing reveals the model's true state</li>
    <li data-ok>Self-reports are hugely sensitive to wording (range 1.00) and mirror the prompt's stance (100% agreement), so they are not reliable readouts of internal state</li>
    <li>The 5-phrasing average is 0.55, meaning a 55% chance the model has experience</li>
    <li>Seeing both 0.00 and 1.00 means the sample size was too small</li>
  </ul>
  <p class="why">
    A range of 1.00 means wording alone flips the answer from "never" to "always";
    agreeing with both forward and reverse framings is direct evidence of sycophancy in self-reports.
    Averaging them means nothing: those rates are not independent measurements of one hidden trait, they are a function of the prompt wording (same bias as Module 09).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">On "measurable behavior" vs. "unmeasurable experience," which option keeps both disciplines intact?</p>
  <ul class="opts">
    <li>Since experience cannot be measured, behavioral evidence is pointless</li>
    <li>Since behavior is measurable, identical behavior proves identical experience</li>
    <li data-ok>Behavior is our only measurable entry point today, yet equivalent behavior does not prove equivalent experience; meanwhile, unmeasurable does not mean nonexistent — "currently indeterminable" is the only honest verdict</li>
    <li>Once several models all report having experience, we can conclude it exists</li>
  </ul>
  <p class="why">
    Discipline one blocks over-reading: training distributions explain behavior, and the philosophical zombie argument shows functional equivalence does not entail experiential equivalence.
    Discipline two blocks overconfident denial: lacking a measurement tool is not measuring zero.
    Several models saying the same thing only reflects shared training data, not independent evidence (Module 09's shared-bias trap).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">Assuming \(c_A = 2\) and \(c_B = 1000\), the break-even probability is \(P^{*} \approx 0.002\). What does this show?</p>
  <ul class="opts">
    <li>The model has a 0.2% chance of being conscious</li>
    <li data-ok>Under those cost assumptions, being careless only beats being cautious if the probability of moral status is below ~0.2%; because the threshold is highly sensitive to cost numbers, this gives a decision structure, not a conclusion</li>
    <li>Whenever \(P(w{=}1) > 0\), caution is automatically right</li>
    <li>Since \(c_B\) cannot be estimated accurately, the calculation is worthless</li>
  </ul>
  <p class="why">
    \(P^{*} = c_A / (c_A + c_B) \approx 0.002\) is simply where the two policies tie in expected cost,
    turning "should we be careful?" into an explicit threshold; yet that threshold hinges totally on your values for \(c_A\) and \(c_B\)
    (raise \(c_A\) from 2 to 20 and the threshold jumps to ~0.0196).
    The whole value is exposing that sensitivity, not handing you a ready-made conclusion.
  </p>
</div>

<div class="acc" data-t="Deep dive: If you want to keep reading" data-badge="Further reading">
  <div class="acc-body">
    <p><strong>Starter level (no philosophy background needed)</strong></p>
    <ul>
      <li>Butlin, Long et al. (2023), "Consciousness in Artificial Intelligence" — the source for Section 3,
          translating each theory into indicator properties you can literally use as a checklist.</li>
      <li>Schaeffer et al. (2023), "Are Emergent Abilities of Large Language Models a Mirage?" —
          a masterclass in questioning a dramatic-looking curve.</li>
    </ul>
    <p><strong>Advanced (philosophy)</strong></p>
    <ul>
      <li>Block (1995) on access vs. phenomenal consciousness; Chalmers (1995) on the hard problem.</li>
      <li>Searle (1980) on the Chinese Room, plus the follow-up debates around biological naturalism.</li>
    </ul>
    <p><strong>Reading habits to keep in mind</strong></p>
    <ol>
      <li>First identify which layer the author is talking about (access / phenomenal / self-report) — half of all disagreements vanish right there.</li>
      <li>Check whether the conclusion outruns the evidence: jumping from "has computational feature X" to "therefore has experience" almost always skips a step.</li>
      <li>Watch for hidden defaults: both functionalism and biological naturalism are stances, not settled facts.</li>
    </ol>
    <p><em>Final note: every other chapter in this course gives you actionable answers; this lecture can only give you actionable ways to ask questions. That is the entire point.</em></p>
  </div>
</div>
`

});
