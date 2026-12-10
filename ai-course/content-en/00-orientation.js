/* content-en/00-orientation.js — Module 00: Orientation */

COURSE.registerEn({

  id: "m0",

  title: "Orientation",

  tags: ["Orientation", "Roadmap", "Notation"],

  body: String.raw`

<p class="lead">
  Type <code>The capital of France is</code> into a modern language model, and a fraction of a second later it answers <code>Paris</code>. Under the hood, there is no lookup database of facts and no hand-coded grammar—just one surprisingly simple engine scaled to an industrial extreme. To choose that single next word, a 70-billion-parameter model turns your text into integer IDs, passes learned vectors through dozens of stacked Transformer blocks, performs roughly <strong>70 billion</strong> multiply-add operations (140 billion floating-point operations), scores every token in its vocabulary, and samples from the resulting probability distribution. Even when a modern reasoning model spends a minute thinking step by step or calling external tools, it is running that exact same next-token loop—thousands of times in a row. This book opens that entire black box using high-school mathematics plus a little linear algebra and probability. By the end, you will be able to trace a prompt from raw bytes to final answer—and estimate GPU memory, compute, and dollar costs on the back of a napkin.
</p>



<section class="blk blk-q">

  <h4><span class="ic">◆</span>What you will be able to do</h4>

  <p>By the end of this course you will be able to:</p>

  <ol>
    <li><strong>Read the probability engine</strong>: write next-token prediction as a chain of conditional probabilities, and know what cross-entropy, perplexity, and temperature actually measure—how surprised a model is, how many tokens it is hesitating between, and how bold its guesses get.</li>
    <li><strong>Take attention apart</strong>: derive the \(1/\sqrt{d_k}\) attention-head scaling factor from dot-product retrieval, trace causal multi-head attention by hand, and explain how positional encoding keeps word order intact.</li>
    <li><strong>Do the training arithmetic</strong>: calculate parameter count, training compute (FLOPs), and GPU memory (VRAM) from precision, weights, gradients, optimizer states, and activations—and judge in 30 seconds whether a setup fits on your hardware.</li>
    <li><strong>Decode modern frontier systems</strong>: see exactly which hardware or data bottleneck forced engineers to invent Mixture-of-Experts (MoE), long-context extensions, quantization, speculative decoding, prefix caching, test-time reasoning, and agent tool loops.</li>
    <li><strong>Evaluate claims critically</strong>: for any new AI paper or product announcement, identify what problem it actually solves, what it costs in memory and latency, and whether its benchmark evidence holds up.</li>
  </ol>

</section>



<h3>1. Course map</h3>
<p>Every chapter opens with a concrete example, builds the mechanism step by step into the math, and attaches real numbers you can verify by hand. Optional deep-dive sidebars hold full proofs and extended derivations—you can skip them on a first read and revisit them whenever a step feels shaky.</p>

<table class="tbl small">
  <thead><tr><th>Part</th><th>Chapters</th><th>What you get</th></tr></thead>
  <tbody>
    <tr><td><strong>0 · Orientation &amp; Primer</strong></td><td>00, P</td><td>How the course fits together; absolute beginners start with <strong>P, the Primer</strong>, which connects raw scores (logits), Softmax probabilities, cross-entropy loss, backpropagation, and gradient descent into one complete hand-worked pipeline</td></tr>
    <tr><td><strong>I · Core Foundations</strong></td><td>01–05</td><td>Next-token probability (cross-entropy, perplexity), tokenization, attention, Transformer anatomy with parameter and VRAM arithmetic, and the pretraining pipeline</td></tr>
    <tr><td><strong>II · Training &amp; Inference Theory</strong></td><td>06–09</td><td>Distributed training (data, FSDP, and tensor parallelism), the post-training spectrum (SFT, DPO, GRPO), sampling and inference cost, and rigorous evaluation methodology</td></tr>
    <tr><td><strong>III · Frontier Architecture &amp; Systems</strong></td><td>10–15</td><td>The Roofline model and the \(6ND\) compute law, data engineering, MoE routing, long-context RoPE extrapolation, compression and quantization, and production serving engines</td></tr>
    <tr><td><strong>IV · Reasoning, Safety &amp; Frontier</strong></td><td>16–22</td><td>Distillation, test-time reasoning compute, retrieval augmentation (RAG), agent systems, safety and alignment, frontier post-attention and multimodal architectures, and machine consciousness</td></tr>
    <tr><td><strong>Appendices</strong></td><td>A, B, C</td><td>Curated reference appendices: <strong>Appendix A</strong> (303-entry technical glossary), <strong>Appendix B</strong> (20-question exam plus 3 open problems), <strong>Appendix C</strong> (formulas, reference numbers, hyperparameters, and troubleshooting)</td></tr>
  </tbody>
</table>


<h3>2. Pick your route: read once, then live in it as a manual</h3>

<p>The book contains <strong>24 chapters</strong> (Orientation, Primer, and 22 main chapters—roughly 45–60 minutes for core chapters and 75–90 minutes for longer frontier chapters, including self-tests) plus three reference appendices. Pick the route that fits your time—and don't move on until you pass its exit test:</p>

<table class="tbl small">
  <thead><tr><th>Route</th><th>What to cover</th><th>Time</th><th>Exit test</th></tr></thead>
  <tbody>
    <tr><td><strong>A · Minimal loop</strong></td><td>P, 01, 02, 03, 04, 05, 08</td><td>7–9 hours</td><td>Hand-compute softmax and cross-entropy, count a Transformer's parameters and training VRAM, and state the KV cache formula</td></tr>
    <tr><td><strong>B · Full read-through</strong></td><td>00, P, and 01–22 in order, then Appendix B</td><td>24–28 hours</td><td>Score 17/20+ on Appendix B Part One (6/9+ on Part Two), and perform attention and compute arithmetic unaided</td></tr>
    <tr><td><strong>C · Desk manual</strong></td><td>Appendix C, Appendix A, and chapter warning callouts &amp; self-tests</td><td>1–3 minutes per lookup</td><td>Find any formula, memory budget, or term definition in under three minutes using Contents, bookmarks, or search</td></tr>
  </tbody>
</table>

<p>Default advice: run <strong>A</strong> to get the core engine in your head fast, finish <strong>B</strong> for full mastery, then keep <strong>C</strong> open whenever you read papers or size real systems.</p>

<h3>3. Mathematical notation conventions</h3>

<p>We keep core notation consistent across the book, with occasional chapter-local aliases (such as \(d_h\) or \(d_{\text{head}}\) for \(d_k\), \(h_{kv}\) or \(n_{kv}\) for KV heads, \(b\) for bytes per number, \(T\) for sampling temperature, or \(L\) for sequence length in serving). Use this table as a quick key whenever a symbol reappears.</p>

<table class="tbl small">

  <thead><tr><th>Symbol</th><th>Meaning</th><th>Where it typically appears</th></tr></thead>

  <tbody>

    <tr><td>\(x_{1:T}\)</td><td>A token sequence of length \(T\) (probability notation)</td><td>Next-token prediction, cross-entropy</td></tr>

    <tr><td>\(V\) (or \(|\mathcal{V}|\))</td><td>Vocabulary size (typically 32k–256k tokens)</td><td>Tokenization, embedding &amp; output layers</td></tr>

    <tr><td>\(d, L, h, d_k\)</td><td>Hidden width, layer count, attention heads, per-head width (\(d_k = d/h\), also \(d_{\text{head}}\))</td><td>Attention, parameter &amp; VRAM arithmetic</td></tr>

    <tr><td>\(B, S\)</td><td>Batch size, sequence length (\(S\) and \(T\) both denote sequence length)</td><td>KV cache, throughput, activation memory</td></tr>

    <tr><td>\(N, D, C\)</td><td>Parameter count, training tokens, compute in FLOPs (\(C \approx 6ND\) for dense training: ~\(2N\) forward + ~\(4N\) backward)</td><td>Scaling laws &amp; training-cost estimates</td></tr>

    <tr><td>\(\theta\)</td><td>All trainable model parameters</td><td>Optimization &amp; fine-tuning</td></tr>

    <tr><td>\(\mathcal{L}\)</td><td>Loss function (how wrong the model's predictions are)</td><td>Cross-entropy, DPO, GRPO</td></tr>

    <tr><td>\(\eta, \lambda\)</td><td>Learning rate, weight-decay (regularization) strength</td><td>Optimization &amp; generalization</td></tr>

  </tbody>

</table>



<h3>4. Suggested pace: 12-week deep study plan</h3>

<p>A straight read takes 24–28 hours. If you want deep retention—working out every derivation by hand and writing a one-page artifact each week—plan on <strong>5–7 hours per week over 12 weeks</strong> (~60–80 hours total). The schedule below balances page load across shorter core chapters and longer frontier chapters, ending with the Appendix B exam:</p>

<table class="tbl small">
  <thead><tr><th>Week</th><th>Chapters</th><th>Weekly artifact (pen &amp; paper)</th></tr></thead>
  <tbody>
    <tr><td>1</td><td>00, P, 01</td><td>One-page course map; hand-derive softmax, cross-entropy, and the chain rule</td></tr>
    <tr><td>2</td><td>02–04</td><td>Trace one full Transformer block: BPE tokens, attention shapes, and parameter count</td></tr>
    <tr><td>3</td><td>05–06</td><td>Budget a training run: \(6ND\) FLOPs, \(16N\) VRAM, and FSDP vs. TP sharding choice</td></tr>
    <tr><td>4</td><td>07–08</td><td>Compare SFT, DPO, and GRPO; compute KV-cache bytes and decode speed ceiling</td></tr>
    <tr><td>5</td><td>09–11</td><td>Draft an eval leakage &amp; error-bar audit, Roofline ridge point, and data-cleaning checklist</td></tr>
    <tr><td>6</td><td>12–14</td><td>Build a cost-vs.-accuracy table across MoE active params, YaRN context, and INT4/FP8</td></tr>
    <tr><td>7</td><td>15–16</td><td>Size a serving cluster (concurrency, KV cache, TTFT) plus a distillation vs. quantization note</td></tr>
    <tr><td>8</td><td>17–18</td><td>Compare test-time reasoning budgets (<code>pass@k</code>) against a hybrid BM25 + dense RAG stack</td></tr>
    <tr><td>9</td><td>19</td><td>Design one bounded tool-using agent loop with schema validation, retries, and stopping caps</td></tr>
    <tr><td>10</td><td>20</td><td>Write a one-page threat model (prompt injection, Rule of Three \(3/n\), probes vs. patching)</td></tr>
    <tr><td>11</td><td>21</td><td>Pick one frontier architecture or VLM paper from Ch 21 and answer Section 6's five questions</td></tr>
    <tr><td>12</td><td>22 + Exam</td><td>Read Ch 22, sit the full Appendix B exam, and write one page on which judgments changed</td></tr>
  </tbody>
</table>

<p>Have only six weeks? Pair consecutive weeks together and skip the paper note. Have a full semester? Split Weeks 5–11 in two. The pace is flexible; the weekly written artifact is not. Reading without computing fades in two weeks.</p>

<h3>5. Historical markers: 2017 to 2026</h3>

<p>One timeline runs through the entire book. Each year marks a shift in the capability boundary—and, even more tellingly, a shift in which physical bottleneck ran out first.</p>

<table class="tbl">
  <thead><tr><th>Year</th><th>What happened</th><th>Where it appears</th></tr></thead>
  <tbody>
    <tr><td>2017</td><td>Transformers replace recurrence with attention; training becomes massively parallel</td><td>03–04</td></tr>
    <tr><td>2018</td><td>GPT-1 and BERT cement the "pretrain once, adapt anywhere" paradigm</td><td>05, 07</td></tr>
    <tr><td>2020</td><td>GPT-3 pushes scale to 175B and turns plain prompting into an interface</td><td>05, 10</td></tr>
    <tr><td>2022</td><td>Chinchilla establishes compute-optimal scaling; RLHF brings preference-tuned chat to consumers</td><td>05, 07, 10</td></tr>
    <tr><td>2023</td><td>Open-weight models, FlashAttention, and 4-bit quantization slash training and serving cost</td><td>03, 08, 13, 14, 15</td></tr>
    <tr><td>2024</td><td>Sparse MoE scales up; million-token contexts arrive (Gemini 1.5); test-time reasoning launches (o1)</td><td>12, 13, 17</td></tr>
    <tr><td>2025</td><td>Open-weight verifiable RL catches up (DeepSeek-R1); reasoning merges with tool use and open tool protocols (MCP)</td><td>07, 13, 17, 19</td></tr>
    <tr><td>2026</td><td>Agent systems reach production; cost, latency, reliability, and safety become the binding constraints</td><td>09, 15, 19, 20</td></tr>
  </tbody>
</table>

<p>The way to read this table is not to memorize dates, but to watch which resource became the bottleneck: serial training before 2017, training compute and data balance in 2020–2022, memory bandwidth in 2023, and test-time inference, verification, and reliability cost after 2024. <strong>Theory explains why a trick is possible; cost decides whether it survives.</strong></p>

<h3>6. Five questions after every chapter</h3>

<p>Close every chapter by answering these five questions from memory. Four or five answered cleanly means the idea stuck; three means spot-check the gap; two or fewer means flip back to Section 1 of that chapter.</p>

<ol>
  <li><strong>What goes in and what comes out of this mechanism?</strong> Shape, meaning, and units.</li>
  <li><strong>What did it replace?</strong> Without it, which exact step broke down?</li>
  <li><strong>What does it cost?</strong> At least an order-of-magnitude figure for parameters, memory, FLOPs, or latency.</li>
  <li><strong>How do you know it works?</strong> Metric, baseline, and what failure looks like.</li>
  <li><strong>How much of it survives today?</strong> Which pieces were superseded later, and which remain universal?</li>
</ol>

<h3>7. Four common misreadings of this course</h3>

<ul>
  <li><strong>"Lots of formulas, so I should memorize them."</strong> No. The goal is to derive them from first principles; derivations and worked examples live in each chapter, and quick-reference formulas live in Appendix C.</li>
  <li><strong>"Bigger is always better."</strong> Scaling laws tell you how to split a fixed compute budget between model size and training data—making a model bigger without enough data just burns compute.</li>
  <li><strong>"Low perplexity means a good assistant."</strong> Perplexity measures statistical fit to a text distribution; it says nothing about instruction following, truthfulness, or safety—a base model with tiny perplexity will happily autocomplete your question with more questions.</li>
  <li><strong>"Finish the theory and production engineering follows automatically."</strong> This course settles "is it mathematically sound?" and "is it worth the cost?" Building reliable distributed software is a separate craft.</li>
</ul>

<h3>8. How to take notes and use the glossary</h3>

<p>In your notes, keep only three things per chapter—the text already holds the rest:</p>

<table class="tbl">
  <thead><tr><th>Keep</th><th>Format</th><th>Why</th></tr></thead>
  <tbody>
    <tr><td>Input and output of the mechanism</td><td>One line: shape, meaning, units</td><td>Every later derivation starts here</td></tr>
    <tr><td>One number you computed by hand</td><td>Three lines of arithmetic plus the result</td><td>Only worked numbers stick—memorized formulas evaporate</td></tr>
    <tr><td>One dated breakthrough</td><td>Year plus one sentence</td><td>Placing a mechanism in history explains why anyone invented it</td></tr>
  </tbody>
</table>

<p>Do not skip the self-tests at the end of the Primer and each main chapter. They are designed to expose the exact spots where you <em>think</em> you understood something but didn't. Wrong options usually mirror the most seductive misconceptions—when one catches you, reread the explanation right below it rather than memorizing the letter.</p>

<p><strong>Using Appendix A (the glossary):</strong> All 303 entries (295 core and frontier terms plus 8 commonly confused pairs) are grouped into 15 topic sections with one-sentence definitions and checkable facts (shapes, formulas, defaults, failure modes). Scan unfamiliar terms before a dense chapter, circle any words you cannot explain afterward, and use it to keep your vocabulary razor-sharp when reading papers.</p>

<h3>9. Quick answers before you start</h3>

<p><strong>Do I need programming experience first?</strong> No. Every derivation in this book works with pen and paper; even where later systems chapters show short code snippets or touch systems concepts (like caching, schemas, or sandboxes), we explain them from first principles and you never need to run code to follow the mechanism.</p>

<p><strong>How much mathematics is required?</strong> High-school algebra, exponentials, and logarithms, plus a light introduction to vectors, matrices, and probability. The Primer (Chapter P) teaches everything you need from scratch—whenever a formula looks unfamiliar, flip back to the Primer first.</p>

<p><strong>What if a chapter doesn't click on the first pass?</strong> Read its warning callouts (⚠) and worked self-test explanations, then review the relevant section of the previous chapter. If two passes still feel foggy, keep moving—later chapters revisit the same core mechanics from fresh angles.</p>

<p><strong>Why are there no problem sets?</strong> The self-tests and hand-worked calculations inside the Primer and every main chapter <em>are</em> the problem set. Each one targets a single real misconception in five minutes instead of drowning you in two hours of busywork.</p>

`

});
