/* content-en/00-orientation.js — Module 00: Orientation */

COURSE.registerEn({

  id: "m0",

  title: "Orientation",

  tags: ["Orientation", "Roadmap", "Resource inventory"],

  body: String.raw`

<p class="lead">
  This course is for readers with high-school mathematics who want to understand how large language models work internally. It runs from conditional probability and tokenization through attention, Transformer anatomy, pretraining and alignment, to inference, serving and evaluation, keeping VRAM, compute and cost as quantities you can work out by hand. Everything is offline-readable and bilingual; every lecture carries self-checks and worked calculations.
</p>



<section class="blk blk-q">

  <h4><span class="ic">◆</span>What you will be able to do</h4>

  <p>By the end of the course you should be able to:</p>

  <ol>
    <li><strong>Read the probability decomposition</strong>: write next-token prediction as a chain of conditional probabilities, and see what cross-entropy, perplexity and temperature each measure.</li>
    <li><strong>Take attention apart</strong>: derive the scaling factor from dot-product retrieval, write causal multi-head attention, and explain why positional encoding works the way it does.</li>
    <li><strong>Do the training arithmetic</strong>: estimate VRAM and FLOPs from parameter count, precision, optimizer states and activations, and judge whether a configuration is feasible.</li>
    <li><strong>Read large models</strong>: place MoE, long context, quantization and serving inside the engineering constraints they answer.</li>
    <li><strong>Form judgement</strong>: for a paper or a product, say what problem it solves, what it costs, and whether the evidence holds.</li>
  </ol>

</section>



<h3>1. Course structure and reading order</h3>
<p>The course moves through four parts: <strong>I Foundations</strong> (language models, tokenization, attention, Transformer, pretraining), <strong>II Training &amp; Inference Theory</strong> (parallelism, alignment, inference, evaluation), <strong>III Architecture &amp; Systems</strong> (compute, data, MoE, long context, compression, serving) and <strong>IV Frontier</strong> (distillation, reasoning, retrieval, agents, safety, architectures, machine consciousness). Every lecture follows one line: state the mechanism from first principles, then attach a real-world example and a number you can work out by hand.</p>
<p>The collapsible blocks at the end of each lecture are the second pass; skipping them does not break the course.</p>
<h3>2. Course map</h3>

<table class="tbl small">
  <thead><tr><th>Part</th><th>Lectures</th><th>What you get</th></tr></thead>
  <tbody>
    <tr><td><strong>0 Orientation and primer</strong></td><td>00, P</td><td>What the course is and how to use it; absolute beginners start with <strong>P, the primer</strong>, which connects logits, Softmax probabilities, cross-entropy loss, backpropagation, and gradient descent into one complete pipeline</td></tr>
    <tr><td><strong>I Foundations</strong></td><td>01-05</td><td>The probabilistic nature of language models (conditional probability, cross-entropy, perplexity), tokenizers and data, attention, Transformer anatomy with parameter and VRAM arithmetic, and the pretraining pipeline</td></tr>
    <tr><td><strong>II Training and inference theory</strong></td><td>06-09</td><td>Data parallelism / FSDP / tensor parallelism, the SFT to DPO to GRPO spectrum, sampling parameters and serving cost, and the research method of evaluation</td></tr>
    <tr><td><strong>III Architecture and systems</strong></td><td>10-15</td><td>The Roofline model and the 6N FLOPs law, data engineering, MoE gating, long-context RoPE extrapolation, compression and quantisation, and inference serving engines</td></tr>
    <tr><td><strong>IV Frontier</strong></td><td>16-22</td><td>Distillation, test-time compute, retrieval augmentation, agent systems, safety and alignment, architectures beyond attention, and a seminar on machine consciousness</td></tr>
    <tr><td><strong>Appendices</strong></td><td>A, E, F</td><td><strong>A glossary</strong> (bilingual), <strong>E exam</strong> (20 questions plus 3 open ones), <strong>F cheat sheet</strong> (formulas, numbers, hyperparameters, debugging)</td></tr>
  </tbody>
</table>
<p><em>Note: rows for 2017-2024 correspond to published papers or released products; anything after 2025 is vendor announcement and industry observation, not reproduced research, and is used only to place a year, not as evidence.</em></p>


<h3>3. Two ways to use it: read it once, then treat it as a manual</h3>

<p>The material is built for "read once, then look things up". The two modes differ a lot; decide which one you are in.</p>

<table class="tbl">
  <thead><tr><th>Stage</th><th>How to use it</th><th>What to look at</th></tr></thead>
  <tbody>
    <tr><td><strong>First pass: read through</strong><br />(about 18 hours)</td><td>Read 00 then P then 01 through 22 in order, and take the self-check at the end of each lecture; blocks marked deep dive can wait</td><td>22 lectures (00, P, 01-22), 15 to 35 minutes each; absolute beginners must start with <strong>P</strong></td></tr>
    <tr><td><strong>Afterwards: use it as a manual</strong><br />(1-3 minutes each time)</td><td>Press <code>⌘K</code> to jump to any lecture, <code>/</code> for full-text search; formulas and numbers live in <a href="#appF">Appendix F</a>, terms in <a href="#appA">Appendix A</a></td><td>Appendix A (glossary), Appendix E (exam), Appendix F (cheat sheet), and each lecture's key points</td></tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Three routes: pick one for the time you have</h4>
  <p>Full read-through takes about 20 hours. Pick one route and only move on once you meet its exit criterion.</p>
  <table class="tbl small">
    <thead><tr><th>Route</th><th>What to cover</th><th>Time</th><th>Exit criterion</th></tr></thead>
    <tbody>
      <tr><td><strong>A minimal loop</strong></td><td>P, 01, 02, 03, 05, 08</td><td>6-8 hours</td><td>Hand-compute softmax and cross-entropy, state the KV cache formula, estimate training VRAM</td></tr>
      <tr><td><strong>B full read</strong></td><td>00 through 22 in order, then the Appendix E exam</td><td>about 18 hours</td><td>Appendix E at 17/20 or better, and both the attention and compute arithmetic done unaided</td></tr>
      <tr><td><strong>C lookup only</strong></td><td>Appendix F, Appendix A, and each lecture's common-misjudgement section</td><td>1-3 minutes each time</td><td>Find the right entry within three minutes</td></tr>
    </tbody>
  </table>
  <p>Default advice: do A, then B, then live in C.</p>
</section>

<h3>4. Using the interface</h3>

<p>The page is built for long reading. There is no sidebar; navigation condenses into five actions:</p>

<ul>
  <li><strong>Jump with <code>⌘K</code></strong>: open the course index, type a number or keyword to filter, move with <code>↑ ↓</code> and open with <code>Enter</code>.</li>
  <li><strong>Search with <code>/</code></strong>: searches titles, body text and formulas; results link straight to the target.</li>
  <li><strong>The progress ruler</strong>: the strip of 27 segments at the top is your position in the course. Click a segment to jump; read lectures are green, the current one is vermilion.</li>
  <li><strong>Paging with <code>← →</code></strong>: move between lectures; <code>Esc</code> returns to the index panel.</li>
  <li><strong>The status bar</strong>: lecture number, chapter progress, quiz score, time spent, and where progress is saved; export, import and reset sit on the right.</li>
</ul>

<p>Terms carry a dotted underline; hover to see the bilingual definition without leaving the page.</p>

<h3>5. Mathematical notation conventions</h3>

<table class="tbl small">

  <thead><tr><th>Symbol</th><th>Meaning</th><th>Where it typically appears</th></tr></thead>

  <tbody>

    <tr><td>\(x_{1:T}\)</td><td>A token sequence of length \(T\)</td><td>Language-model modelling</td></tr>

    <tr><td>\(d\) / \(L\) / \(h\)</td><td>Hidden dimension / number of layers / number of attention heads</td><td>Parameter and VRAM estimation</td></tr>

    <tr><td>\(B\) / \(S\)</td><td>Batch size / sequence length</td><td>Throughput and activations</td></tr>

    <tr><td>\(N\) / \(D\) / \(C\)</td><td>Parameter count / training tokens / training compute</td><td>Scaling laws, \(C \approx 6ND\)</td></tr>

    <tr><td>\(\theta\)</td><td>Model parameters</td><td>Optimization</td></tr>

    <tr><td>\(\mathcal{L}\)</td><td>Loss function</td><td>Cross-entropy, DPO, GRPO</td></tr>

    <tr><td>\(\eta\) / \(\lambda\)</td><td>Learning rate / regularization strength</td><td>Optimization and ridge regression</td></tr>

  </tbody>

</table>



<h3>6. Suggested pace: 12 weeks, 6-8 hours per week</h3>

<p>The course has 22 main lectures. The schedule below runs two lectures a week with a final consolidation week; every output is a piece of writing or a table you keep, and none of it depends on a cloud environment.</p>

<table class="tbl">
  <thead><tr><th>Week</th><th>Lectures</th><th>Output for the week</th></tr></thead>
  <tbody>
    <tr><td>1</td><td>00, P</td><td>A one-page course map; derive the three base formulas yourself (chain decomposition, cross-entropy, chain rule)</td></tr>
    <tr><td>2-3</td><td>01-04</td><td>Hand-compute one full forward pass: tokenization and attention dimension arithmetic with concrete numbers</td></tr>
    <tr><td>4</td><td>05</td><td>Estimate the FLOPs and VRAM of one pretraining run with the 6N rule, on one page</td></tr>
    <tr><td>5-6</td><td>06-09</td><td>A comparison table for SFT / DPO / GRPO: inputs, outputs, cost, when each applies</td></tr>
    <tr><td>7</td><td>10-11</td><td>A compute-versus-data allocation table with your own arithmetic shown</td></tr>
    <tr><td>8-9</td><td>12-14</td><td>A cost-versus-accuracy table across MoE, long context and compression</td></tr>
    <tr><td>10</td><td>15-16</td><td>One serving capacity estimate: concurrency, KV cache, time to first token</td></tr>
    <tr><td>11</td><td>17-20</td><td>One paper note answering all five questions from section 9</td></tr>
    <tr><td>12</td><td>21-22</td><td>Sit the Appendix E exam, then write one page on which of your judgements changed</td></tr>
  </tbody>
</table>

<p>With only six weeks, double the lectures per week and drop the paper note; over a full term, split weeks 7-11 in two. The pace can change; the weekly output cannot. Reading without an artefact is gone in a fortnight.</p>

<h3>7. Historical markers: 2017 to 2026</h3>

<p>The spine of this course reads off one timeline. Each year marks a shift in the capability boundary; the right column says which lectures it lands in.</p>

<table class="tbl">
  <thead><tr><th>Year</th><th>What happened</th><th>Where it appears</th></tr></thead>
  <tbody>
    <tr><td>2017</td><td>Transformers replace recurrence with attention; training becomes parallel</td><td>03-04</td></tr>
    <tr><td>2018</td><td>GPT-1 and BERT fix the "pretrain then adapt" pattern</td><td>05, 07</td></tr>
    <tr><td>2020</td><td>GPT-3 pushes scale to 175B and few-shot becomes the interface</td><td>01, 10</td></tr>
    <tr><td>2022</td><td>RLHF reaches products; dialogue models are trained on preference</td><td>07</td></tr>
    <tr><td>2023</td><td>Open weights and long context compete; inference cost falls</td><td>13, 15</td></tr>
    <tr><td>2024</td><td>Mixture-of-experts scales; reasoning models move compute to test time</td><td>12, 17</td></tr>
    <tr><td>2025</td><td>Reasoning merges with tool use; million-token context starts appearing in vendor announcements</td><td>17, 19</td></tr>
    <tr><td>2026</td><td>Agent systems reach production; cost, latency and reliability become the main constraints (industry observation)</td><td>15, 19, 20</td></tr>
  </tbody>
</table>

<p>The way to read the table is not to memorise years but to watch which cost became the bottleneck: serial training before 2017, parameter count in 2020, memory and bandwidth in 2023, and inference plus verification cost after 2024. Theory explains why something is possible; cost decides whether it is adopted.</p>

<h3>8. Five questions after every lecture</h3>

<p>End each lecture by testing yourself with these five. Four answered means the lecture landed; two means going back to its first section.</p>

<ol>
  <li><strong>What are the input and the output of this layer?</strong> Shape, meaning, units.</li>
  <li><strong>What did it replace?</strong> Without it, exactly which step stalled.</li>
  <li><strong>What does it cost?</strong> At least one order of magnitude for parameters, memory, FLOPs or latency.</li>
  <li><strong>How do you know it works?</strong> Metric, baseline, and what failure looks like.</li>
  <li><strong>How much of it survives today?</strong> Which parts were replaced later, which remain general.</li>
</ol>

<h3>9. Four common misreadings of this course</h3>

<ul>
  <li><strong>"Formulas, so memorise them."</strong> No. The requirement is to derive them from the definition; derivations are in the text, worked examples in Appendix F.</li>
  <li><strong>"Bigger is always better."</strong> Scaling laws describe the best allocation for a given data and compute budget, not an unconditional monotone relation.</li>
  <li><strong>"Low perplexity means usable."</strong> Perplexity measures fit to a distribution; it says nothing about instruction following, factuality or safety.</li>
  <li><strong>"Finish the theory and engineering follows."</strong> This course settles "is it possible" and "is it worth it". Implementation is a different course.</li>
</ul>

<h3>10. How to read and how to take notes</h3>

<p>Every lecture follows the same line: what problem this layer solves, then definitions and formulas, then a number you can compute yourself and one real historical marker. In your notes keep only three things; the text carries the rest.</p>

<table class="tbl">
  <thead><tr><th>Keep</th><th>Format</th><th>Why</th></tr></thead>
  <tbody>
    <tr><td>Input and output of the layer</td><td>one line: shape, meaning, units</td><td>every later derivation starts here</td></tr>
    <tr><td>One number you computed by hand</td><td>three lines of arithmetic plus the result</td><td>only computed formulas are understood rather than memorised</td></tr>
    <tr><td>One dated event</td><td>year plus one sentence</td><td>placing a mechanism in history is how you remember why it appeared</td></tr>
  </tbody>
</table>

<p>Do not skip the self-checks. They are not exams; they expose the places where you only think you understood. The wrong options are usually the most common misconceptions. When you pick one, go back to the relevant paragraph and reread it rather than memorising the right option.</p>

<p>The collapsed deep-dive blocks are the second pass. Skipping them on the first read is fine. If a lecture keeps feeling shaky, the answer is usually inside those blocks.</p>

<h3>11. How to use the glossary</h3>

<p>Appendix A collects every term in the course, grouped into sixteen themes. Each entry gives a one-sentence definition and, wherever possible, a checkable quantity: a shape, a formula, a default. Three uses work best:</p>

<ul>
  <li><strong>Before reading</strong>: scan the terms for the next lecture and look up the unfamiliar ones so they do not block you.</li>
  <li><strong>After reading</strong>: circle the words you cannot explain and look them up together.</li>
  <li><strong>When writing</strong>: use the English column to keep vocabulary consistent across discussions, papers and engineering notes.</li>
</ul>

<p>Words with a dotted underline in the body show their definition on hover, without leaving the page. It is one of the most used features here.</p>

<h3>12. Frequent questions</h3>

<p><strong>Do I need Python first?</strong> No. The text does not depend on code; every derivation can be done with pen and paper. Code appears only to make a mechanism concrete.</p>

<p><strong>How much mathematics?</strong> High-school mathematics plus a little linear algebra and probability. The primer covers what is used; when a formula looks unfamiliar, check its section in the primer first.</p>

<p><strong>What if a lecture does not click?</strong> Read that lecture's common-misjudgement block, then the related section in the previous lecture. If two passes fail, skip it - a later lecture usually re-explains the same concept from another angle.</p>

<p><strong>Why is there no homework?</strong> The self-check and the worked example at the end of each lecture are the homework. They are designed to expose one specific misconception in five minutes, not to produce two hours of exercises you throw away.</p>

`

});
