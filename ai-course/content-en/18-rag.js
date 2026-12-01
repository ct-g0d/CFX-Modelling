/* content-en/18-rag.js — Module 18: Retrieval augmentation and context engineering */

COURSE.registerEn({

  id: "m18",

  title: "Retrieval Augmentation",

  tags: ["Advanced", "Systems", "Practical"],

  body: String.raw`
<p class="lead">
  If a fact only became known today, training it "into the weights" is the slowest, most expensive, least traceable approach.
  Retrieval augmentation (RAG) moves that work from <strong>training time</strong> to <strong>inference time</strong>:
  knowledge lives in an index, answers are assembled in the prompt. This module covers the full seven-step pipeline, two metric sets that must be measured separately,
  and why RAG remains irreplaceable in the era of long context.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Beginner entry point</h4>
  <p>
    <strong>Core trade-off</strong>: <strong>parametric</strong> fine-tuning stores knowledge inside the model's weights (expensive to update, prone to hallucination, no source citations), whereas <strong>Retrieval-Augmented Generation (RAG)</strong> keeps knowledge in an external searchable database (a <strong>non-parametric</strong> index) and injects relevant passages into the prompt at inference time for cheap updates and verifiable citations.<br />
    <strong>Decoupled evaluation</strong>: RAG quality depends on two <em>orthogonal</em> stages — retrieval (Recall@k / MRR) and generation (faithfulness / groundedness). Measuring them separately prevents misdiagnosing retrieval failures as generation failures.<br />
    <strong>What you can answer afterwards</strong>: how big should chunks be? Why is BM25 still around?
    When "retrieval metrics look great but answers are bad," what do you check first? How to estimate per-question token cost?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    You have 200 product documents (~1 million tokens), need an assistant to answer customer questions, and answers must cite sources.
    Someone suggests "fine-tune a model on the docs," someone says "contexts are 128k now, just stuff it all in,"
    and someone else wants a vector database right away. The three plans differ in cost by over 100× —
    before choosing, answer one question: <em>do you want "the model to learn how to answer," or "the model to have the right material when it answers"?</em>
  </p>
</section>

<h3>1. Classify first: missing knowledge or missing behavior</h3>
<p>
  This is the same criterion as the first table in <a href="#m7">Module 07</a>, just expanded into engineering detail:
  <strong>fill knowledge gaps with retrieval first; fill behavior gaps (format, tone, following complex instructions) with fine-tuning.</strong>
  The test is simple: swap in a newer document — does your system immediately benefit? If yes, it is a knowledge problem.
</p>
<table class="tbl small">
  <thead><tr><th>Dimension</th><th>Retrieval (RAG)</th><th>Fine-tuning (SFT / LoRA)</th></tr></thead>
  <tbody>
    <tr><td>Knowledge update</td><td>Rebuild index, minutes</td><td>Retrain, hours to days; and prone to forgetting old knowledge</td></tr>
    <tr><td>Traceability</td><td>Can naturally give chunk and source</td><td>Cannot say "where did this sentence come from"</td></tr>
    <tr><td>One-time cost</td><td>Embedding + index, usually cents to a few dollars</td><td>GPU hours + data construction, an order of magnitude higher</td></tr>
    <tr><td>Per-call cost</td><td>Retrieval nearly free, but prompt grows (input tokens ↑)</td><td>Prompt unchanged, weights change (no extra tokens)</td></tr>
    <tr><td>Latency</td><td>Retrieval + rerank + longer prefill</td><td>Same as baseline</td></tr>
    <tr><td>Good at</td><td>Facts, clauses, identifiers, time-sensitive content</td><td>Output format, domain language style, fixed workflows</td></tr>
    <tr><td>Weak at</td><td>Questions needing global reasoning across many paragraphs</td><td>Remembering fast-changing facts; "remembering" ≠ "using well"</td></tr>
  </tbody>
</table>
<p>
  In practice both are often used together: <strong>RAG supplies facts, a light LoRA fixes the domain's output format</strong>.
  The paradigm comes from <a href="https://arxiv.org/abs/2005.11401" target="_blank" rel="noopener">Lewis et al. (2020)</a>:
  combine "parametric memory" (a seq2seq model) with "non-parametric memory" (a dense vector index of Wikipedia),
  achieving best results at the time on three open-domain QA tasks, with more specific, diverse, factual generations.
  Note the cost structures differ: RAG puts cost on <em>every request</em> (more input tokens),
  fine-tuning puts cost on <em>one-time training</em>. At high request volume this difference scales to entirely different orders of magnitude
  (see Appendix F on scaling laws and training scale).
</p>

<h3>2. The full pipeline: seven links to debug separately</h3>
<p class="bridge">
  <strong>Connecting back:</strong> the last section helped you decide whether this need calls for RAG.
  <strong>What this section adds:</strong> what the seven links are and why they must be debugged separately.
  <strong>How to read it:</strong> first memorize the seven names — this diagram is the chapter's map; every later section returns to one or two of them.
</p>
<div class="flow">
  <div class="nd hi">Chunking</div>
  <div class="ar">→</div>
  <div class="nd">Embedding</div>
  <div class="ar">→</div>
  <div class="nd">Retrieval</div>
  <div class="ar">→</div>
  <div class="nd">Rerank</div>
</div>
<div class="flow">
  <div class="nd hi">Assemble context</div>
  <div class="ar">→</div>
  <div class="nd">Generate</div>
  <div class="ar">→</div>
  <div class="nd">Cite and verify</div>
  <div class="ar">→</div>
  <div class="nd">Log</div>
</div>
<p>
  A counterintuitive but critical lesson: <strong>most "RAG does not work" problems come from steps 1 and 7, not the vector model</strong>.
  Chunking sets the retrieval ceiling (chopped-up chunks can never be retrieved whole), and logging determines whether you can locate problems at all.
</p>

<h4>2.1 Chunking: chunk size is a trade of precision for cost</h4>
<p>Three mainstream methods, ordered by implementation cost:</p>
<ul>
  <li>
    <strong>Fixed length + overlap</strong>: cut by token count, with 10%–20% overlap between neighbors.
    Simple and predictable — the default start. Typical start: 300–500 tokens with 50 overlap.
    Downside: cuts mid-sentence and scatters references ("this parameter," "the above case").
  </li>
  <li>
    <strong>Semantic / structural chunking</strong>: cut on heading hierarchy, paragraphs, sentence boundaries, with a max-length fallback.
    Cheap and high-value, especially for technical docs. You must write the <em>structural path</em> (heading chain) into each chunk's metadata —
    retrieval hits a chunk, but humans need to know which section it belongs to.
  </li>
  <li>
    <strong>Hierarchical chunking</strong>: recursively embed, cluster, and summarize chunks into a fine-to-coarse tree, retrievable at different abstraction levels.
    RAPTOR (Sarthi et al., 2024) turns whole-document understanding into "retrieve summary nodes,"
    reporting a <strong>20% absolute accuracy gain</strong> with GPT-4 on the QuALITY benchmark.
  </li>
</ul>
<p>
  <strong>Small chunks retrieve more precisely, large chunks answer more completely</strong> — the core tension. A common compromise: "retrieve small, feed large":
  index with small chunks, then hand the model the parent chunk (or several merged neighbors).
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Chunk count, vector volume, and cost</h4>
  <p>Given corpus tokens \(N_{\text{tok}}\), chunk length \(L_{\text{chunk}}\), and overlap \(L_{\text{overlap}}\), chunk count is approximately</p>
  \[ N_{\text{chunk}} \approx \frac{N_{\text{tok}}}{L_{\text{chunk}} - L_{\text{overlap}}} \]
  <p>Hand calc: \(N_{\text{tok}} = 10^{6}\) (about 200 docs), \(L_{\text{chunk}} = 400\), \(L_{\text{overlap}} = 50\):</p>
  \[ N_{\text{chunk}} \approx \frac{10^{6}}{350} \approx 2857 \]
  <p>With 384-dimensional fp32 vectors, index volume is</p>
  \[ 2857 \times 384 \times 4\ \text{bytes} \approx 4.4\ \text{MB} \]
  <p>
    That is: <strong>for a million-token corpus, the vector index is only a few MB; embedding is a one-time cost</strong>.
    What keeps costing money is not the index, but the context stuffed into the prompt on every request.
  </p>
</section>

<h4>2.2 Embedding: it is just a similarity function</h4>
<p>
  A bi-encoder encodes query and document separately into vectors, reducing retrieval to one nearest-neighbor search:
</p>
\[ \mathrm{sim}(q,d) = \frac{\langle E(q), E(d)\rangle}{\|E(q)\|\,\|E(d)\|} \]
<p>
  That brings two properties you must accept: <strong>(1) query and document never see each other</strong>,
  so it captures "semantic similarity" but not "detail matching";
  <strong>(2) vectors are compressed, lossy representations</strong>, so low-frequency exact strings like identifiers, error codes, and names easily get lost.
</p>
<p>
  On "which embedding model is best," the honest answer is
  <strong>no model is best at everything</strong>. The MTEB benchmark (Muennighoff et al., 2022) spans 8 embedding task types,
  58 datasets, 112 languages, 33 models, and concludes exactly that: no single method dominates all tasks.
  So the right move is <em>measure recall on your own data</em>, not copy the leaderboard winner.
</p>

<h4>2.3 Retrieval: sparse, dense, and hybrid</h4>
<table class="tbl small">
  <thead><tr><th>Method</th><th>Representative</th><th>Strength</th><th>Weakness</th><th>Cost</th></tr></thead>
  <tbody>
    <tr>
      <td>Sparse (term matching)</td>
      <td>BM25</td>
      <td>Exact strings, rare words, identifiers, proper nouns; no training; interpretable</td>
      <td>Poor at paraphrase, cross-language, semantic generalization</td>
      <td>Very low (inverted index)</td>
    </tr>
    <tr>
      <td>Dense (vectors)</td>
      <td>DPR-style bi-encoder</td>
      <td>Semantic paraphrase, aligning colloquial questions with formal docs</td>
      <td>Low-frequency exact strings lost; out-of-domain generalization shaky</td>
      <td>One-time embedding + vector search</td>
    </tr>
    <tr>
      <td>Hybrid</td>
      <td>BM25 + vectors + fusion</td>
      <td>Complementary weaknesses; usually the most stable default</td>
      <td>Need to tune fusion weights or merge results</td>
      <td>Low (two retrieval paths can run in parallel)</td>
    </tr>
    <tr>
      <td>Rerank</td>
      <td>Cross-encoder</td>
      <td>Highest precision: query and document attend to each other token by token</td>
      <td>Cannot pre-build an index; only reranks candidate sets</td>
      <td>High (one forward per candidate)</td>
    </tr>
  </tbody>
</table>
<p>
  Three verifiable pieces of evidence back this table:
  <strong>(1)</strong> DPR (Karpukhin et al., 2020) showed dense retrieval can be done with just a bi-encoder,
  beating a strong Lucene-BM25 system by <strong>9%–19% absolute</strong> in top-20 passage recall accuracy on open-domain QA;
  <strong>(2)</strong> BEIR (Thakur et al., 2021), evaluating 10 retrieval-system classes on 18 cross-domain datasets, gave a cooler conclusion:
  <strong>BM25 is a robust baseline</strong>, rerank and late-interaction models are best on average but expensive,
  while dense and sparse models are cheaper but often worse out of domain;
  <strong>(3)</strong> cross-encoder reranking (Nogueira &amp; Cho, 2019) improved MRR@10 on MS MARCO passage retrieval by
  <strong>27%</strong> relative to the previous best.
</p>
<p>
  The most common hybrid fusion is reciprocal rank fusion (RRF), which depends only on ranks, not on comparable scores:
</p>
\[ \mathrm{RRF}(d) = \sum_{r \in R}\frac{1}{\kappa + \mathrm{rank}_r(d)} \]
<p>
  where \(\kappa\) is a small constant (engineering default often 60) that dampens the top rank's absolute advantage.
  RRF's benefit: you do not need to normalize BM25 scores and cosine similarity to the same scale —
  which is much harder in practice than it looks.
</p>

<h4>2.4 Rerank: buy precision with one expensive computation</h4>
<p>
  The standard two-stage setup: first cheap retrieval for top-50 to top-100, then cross-encoder rerank to top-5.
  A cross-encoder concatenates "query + document" and runs them through one model pass, so it captures interactions the bi-encoder cannot see (negation, qualifiers, number comparisons).
  Price: one forward per candidate — 50 candidates × 400 tokens each is a batch inference of about 20k tokens —
  more expensive than retrieval, but far cheaper than making the main model read all candidates.
</p>
<p>
  <strong>When is rerank worth it</strong>: when recall is fine but top-k contains distractors;
  when a question has multiple constraints; and when cost is not a concern but citation accuracy is. If recall itself is only 60%,
  rerank cannot save you — fix recall first.
</p>

<h4>2.5 Assembly and generation: position matters more than you think</h4>
<p>
  When assembling retrieved results into context, four things directly affect the final answer, none of which require training:
</p>
<ul>
  <li><strong>Position</strong>: put the most relevant content at the <em>beginning or end</em>, not in the middle (reason in next section).</li>
  <li><strong>Instruction position</strong>: put "answer only from the material, say you don't know if insufficient, always cite" <em>right next to the question</em>,
      not only in the system prompt at the very front.</li>
  <li><strong>Dedup and conflict handling</strong>: dedupe when one fact comes from several chunks; if materials contradict, explicitly ask the model to point out the conflict
      rather than quietly picking one.</li>
  <li><strong>Structured citations</strong>: give each piece a stable id (e.g. [docA-17]) and require the model to mark the id at sentence end,
      so citation accuracy can be auto-checked (next section).</li>
</ul>

<h3>3. Two metric sets: retrieval and generation must never be mixed</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you have looked at RAG's seven links one by one.
  <strong>What this section adds:</strong> evaluation splits into two ledgers — retrieval's and generation's.
  <strong>How to read it:</strong> remember this triage idea: if the answer is bad, first decide "not retrieved" or "retrieved but not understood."
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Retrieval metrics: recall, MRR, nDCG</h4>
  <p>Let \(k\) be the number of results returned and \(\mathrm{Rel}\) all relevant chunks for the question:</p>
  \[ \mathrm{Recall@}k = \frac{|\mathrm{Rel} \cap \mathrm{Top}_k|}{|\mathrm{Rel}|} \]
  <p>MRR looks only at the position of the <em>first</em> relevant result, measuring "how quickly users see useful material":</p>
  \[ \mathrm{MRR} = \frac{1}{|Q|}\sum_{q=1}^{|Q|}\frac{1}{\mathrm{rank}_q} \]
  <p>nDCG supports graded relevance (highly / partially relevant) with a logarithmic discount for hits further down:</p>
  \[ \mathrm{DCG@}k = \sum_{i=1}^{k}\frac{2^{rel_i}-1}{\log_2(i+1)} \]
  \[ \mathrm{nDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k} \]
  <p>
    where \(\mathrm{IDCG@}k\) is the DCG with relevant docs in optimal order, normalizing the score to 0–1.
  </p>
  <p><strong>Hand example</strong>: 5 questions, correct chunk ranks 1, 2, 1, 5, 3.</p>
  <ul>
    <li>\(\mathrm{Recall@1} = 2/5 = 0.40\); \(\mathrm{Recall@3} = 4/5 = 0.80\); \(\mathrm{Recall@5} = 5/5 = 1.00\).</li>
    <li>\(\mathrm{MRR} = (1 + 0.5 + 1 + 0.2 + 0.333)/5 = 3.033/5 \approx 0.607\).</li>
  </ul>
  <p>
    How to read these two: <strong>Recall@5 = 1.0 means "give 5 and one is guaranteed right"</strong>,
    while <strong>MRR = 0.607 means on average the correct result sits in position two or three</strong>.
    If your context budget only fits 3, the two numbers together tell the story.
  </p>
  <p>Small nDCG example (binary relevance): one ranking's relevance is [1, 0, 1], so</p>
  \[ \mathrm{DCG@3} = \frac{1}{\log_2 2} + 0 + \frac{1}{\log_2 4} = 1 + 0.5 = 1.5 \]
  <p>Optimal order [1, 1, 0] gives \(\mathrm{IDCG@3} = 1 + 1/\log_2 3 \approx 1.631\), so \(\mathrm{nDCG@3} \approx 0.92\).</p>
</section>
<table class="tbl small">
  <thead><tr><th>Layer</th><th>Metric</th><th>How computed</th><th>What question it answers</th></tr></thead>
  <tbody>
    <tr>
      <td>Retrieval</td>
      <td>Recall@k, Precision@k, MRR, nDCG@k</td>
      <td>Needs "question → relevant chunk" labels (human or rule-based)</td>
      <td>Was the right material retrieved</td>
    </tr>
    <tr>
      <td>Generation (faithfulness)</td>
      <td>faithfulness: is every claim in the answer supported by given material</td>
      <td>Usually LLM-as-judge splitting claims then judging each; reference-free possible (<a href="https://arxiv.org/abs/2309.15217" target="_blank" rel="noopener">Ragas, Es et al., 2023</a>)</td>
      <td>Is anything fabricated (hallucination)</td>
    </tr>
    <tr>
      <td>Generation (relevance)</td>
      <td>answer relevance: is the answer on topic, does it answer the question</td>
      <td>LLM-as-judge, or reverse-generate the question and compare</td>
      <td>Is the answer to the point</td>
    </tr>
    <tr>
      <td>Citation</td>
      <td>citation accuracy: does the marked source really support that sentence</td>
      <td>Rule (id exists) + judgment (content supports)</td>
      <td>Can its sources be trusted</td>
    </tr>
    <tr>
      <td>End-to-end</td>
      <td>Human/rule-judged answer accuracy, paired tests</td>
      <td>Held-out question set + <a href="#m9">Module 09</a> testing flow</td>
      <td>Did the user actually get the right answer</td>
    </tr>
  </tbody>
</table>
<p><strong>Why good retrieval metrics do not mean good answers</strong> — four common situations, each with a different fix:</p>
<ol>
  <li>
    <strong>Right material retrieved but buried in the middle of context.</strong> Perfect recall, wrong answer anyway.
    Fix position, not retrieval.
  </li>
  <li>
    <strong>Material contains the answer and distractors.</strong> Similar but irrelevant chunks lead the model down wrong paths.
    Fix with rerank and smaller \(k\), not bigger \(k\).
  </li>
  <li>
    <strong>Answer needs synthesis across chunks.</strong> Recall@k only counts "was it hit," not "can three chunks be combined."
    Fix with hierarchical chunking (parent / summary nodes) or make the model list key points before answering.
  </li>
  <li>
    <strong>Generation simply ignored instructions.</strong> All material supplied, model still improvises.
    Fix instruction position, few-shot, structured-output constraints, and fine-tuning if needed (<a href="#m7">Module 07</a>).
  </li>
</ol>
<p>
  The evaluation protocol must report all four layers, following <a href="#m9">Module 09</a> for process and significance tests:
  <strong>build a held-out question set</strong> (questions not written by the doc authors, avoiding "answer in doc, question copied from doc" leakage),
  <strong>fix retrieval config</strong>, <strong>compare in pairs</strong> (two systems on the same questions, paired tests),
  and report <strong>effect size</strong>, not just p-values.
</p>

<h3>4. Long context vs RAG: not a replacement relationship</h3>
<p>
  First break a popular claim: "if the context window is big enough you don't need RAG."
  The most direct evidence is <em>Lost in the Middle</em> (Liu et al., 2023, TACL):
  on multi-document QA and key-value retrieval, <strong>performance is best when relevant info is at the start or end,
  and drops significantly when it is in the middle — even for explicit long-context models</strong>.
  That forms a U-shaped performance curve: fitting in the window ≠ being usable.
</p>
<p>
  The second piece is closer to engineering decisions. <em>RAG or Long-Context?</em> (Li et al., 2024, EMNLP 2024 industry track)
  systematically compared three newer models on several public datasets, concluding:
  <strong>with sufficient resources, long context (LC) beats RAG on average; but RAG's much lower cost remains a clear advantage.</strong>
  They propose Self-Route: let the model self-assess "is retrieved material enough to answer,"
  use RAG's short context if yes, fall back to long context if no — keeping near-LC performance while cutting compute cost.
</p>
<p>Do the cost math and the choice becomes concrete (using Module 17's figure: an 8B-class GQA model's KV cache per token is 128 KiB):</p>
<table class="tbl small">
  <thead><tr><th>Plan</th><th>Input tokens / question</th><th>KV cache (single sequence)</th><th>Prefill</th><th>Suits</th></tr></thead>
  <tbody>
    <tr>
      <td>RAG (k=8, 400-token chunks)</td>
      <td>about 3.5k</td>
      <td>about 0.43 GiB</td>
      <td>Linear, controllable</td>
      <td>Most factual QA</td>
    </tr>
    <tr>
      <td>Full long context</td>
      <td>100k+</td>
      <td>about 12.2 GiB</td>
      <td>Grows quadratically with length</td>
      <td>Needs global understanding, cross-document reasoning</td>
    </tr>
  </tbody>
</table>
<p>
  Compute the KV: \(128\ \text{KiB} \times 10^{5} \approx 12.2\ \text{GiB}\) — one sequence eats half a 24 GB card.
  That explains why "stuff it all in" works in demos but hits a wall quickly in production.
</p>
<p>
  <strong>Engineering conclusion</strong>: default to RAG; when a question needs global synthesis ("what are the common risk points across this batch of contracts"),
  route the request to long context; share the same document parsing and metadata between both, avoiding two sources of truth.
</p>
<p>
  The long-context side's mechanisms (position-encoding extrapolation, KV budget, attention sinks) are in
  <a href="#m13-long-context">Module 13 (long context)</a>; this lecture keeps only the interface RAG decisions need: at how many tokens to switch, and what the switch costs.
</p>

<h3>5. Context engineering: treat the prompt as a data structure</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know long context cannot replace RAG.
  <strong>What this section adds:</strong> since the window is limited, treat it as a resource to allocate.
  <strong>How to read it:</strong> remember the priority — system instructions and output format are incompressible; retrieved chunks get cut from lowest score first; the rest are specific techniques.
</p>
<p>"Context engineering" is not writing prettier prompts — it is designing context as a data structure with layout, lifecycle, and cost.</p>
<h4>5.1 Prefix caching: structure decides savings</h4>
<p>
  Modern inference services cache the KV state of prompt prefixes, billing hits at far below normal input price.
  Multipliers come from providers' live pages (accessed 2026-10-06; prices and caching policies change — open the live pages below and verify before budgeting; do not copy this lecture's snapshot):
  <a href="https://platform.claude.com/docs/en/build-with-claude/prompt-caching" target="_blank" rel="noopener">Anthropic's docs</a> give:
  <strong>5-minute cache write = 1.25× base input price, cache read = 0.1×</strong>
  (default TTL 5 minutes, plus a 1-hour tier at 2× write);
  <a href="https://developers.openai.com/api/docs/guides/prompt-caching" target="_blank" rel="noopener">OpenAI's docs</a> likewise explain caching is of prefix KV tensors,
  and <strong>require the entire prefix to be byte-for-byte identical</strong> for a hit.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>When caching pays back</h4>
  <p>Let prefix length be \(L\), reused \(N\) times. Without cache cost is \(NL\); with cache it is "write once + read \(N-1\) times":</p>
  \[ C_{\text{cache}} = 1.25L + 0.1L\,(N-1) \]
  <p>Require it to be below \(NL\):</p>
  \[ 1.25 + 0.1(N-1) < N \;\Longrightarrow\; N > 1.28 \]
  <p>
    So <strong>it pays back from the second request</strong>. Practical: as long as your system prompt or fixed few-shot is long enough
    (usually above the provider's minimum cacheable length), put it first and <em>keep it stable</em>.
  </p>
  <p>
    The reverse matters too: mixing user questions, timestamps, or random ids into the prefix means the cache never hits.
    OpenAI's docs also note that rewriting early context via compaction breaks the prefix,
    lowering hit rate — "tokens saved by compaction" and "discount lost by cache misses" must be counted together.
  </p>
</section>
<p>
  Compare with <a href="#m8">Module 08</a>'s prefix-caching section: there the topic is <em>how the engine reuses KV</em>, here it is <em>how you organize requests so they are reusable</em>.
  One ordering rule: <strong>stable content first (system instructions, few-shot, fixed material), changing content last (this round's retrieval, user question)</strong>.
</p>
<h4>5.2 Position, structured output, and compression</h4>
<ul>
  <li>
    <strong>Position</strong>: the two ends of long context are "prime real estate." Put instructions and question at the end, the one or two most relevant chunks at the start,
    and the least critical background in the middle.
  </li>
  <li>
    <strong>Structured output</strong>: require JSON with fields answer, citations (list of chunk ids),
    confidence, and an insufficient_context boolean. Then citation accuracy and refusal rate can be counted by program,
    not by human eyeballing.
  </li>
  <li>
    <strong>Compression</strong>: delete irrelevant chunks outright (the most effective compression); summarizing is a notch worse.
    Every extra irrelevant chunk raises both input cost and distraction (the U-shaped curve is exactly this).
  </li>
  <li>
    <strong>Refusal design</strong>: explicitly state that "insufficient material" is an acceptable answer, and track refusal rate.
    A RAG system that never refuses has inflated faithfulness metrics for sure.
  </li>
</ul>

<h3>6. Cost by hand: how much per question</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know how to allocate the context budget.
  <strong>What this section adds:</strong> convert that budget into money — what each question actually costs.
  <strong>How to read it:</strong> follow the one division (8 chunks × 400 tokens, plus system prompt, times input unit price); the point is "input tokens are often pricier than output."
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Per-question cost formula and a full worked example</h4>
  <p>Let retrieval return \(k\) chunks of \(L_{\text{chunk}}\) tokens each, fixed prompt \(L_{\text{prompt}}\) tokens, answer \(L_{\text{out}}\) tokens, input/output unit prices \(p_{\text{in}}\), \(p_{\text{out}}\) (USD / million tokens):</p>
  \[ C_{\text{in}} = \frac{(k L_{\text{chunk}} + L_{\text{prompt}})\,p_{\text{in}}}{10^{6}} \]
  \[ C_{\text{query}} = C_{\text{in}} + \frac{L_{\text{out}}\,p_{\text{out}}}{10^{6}} \]
  <p>
    <strong>Assumptions</strong> (replace with your provider's live prices): \(p_{\text{in}} = \$0.15\), \(p_{\text{out}} = \$0.60\),
    embedding unit price \(p_{\text{embed}} = \$0.02\). Corpus 1M tokens (200 docs), \(k = 8\), \(L_{\text{chunk}} = 400\),
    \(L_{\text{prompt}} = 350\), \(L_{\text{out}} = 300\).
  </p>
  <ul>
    <li>Input tokens: \(8 \times 400 + 350 = 3550\), cost \(3550 \times 0.15 / 10^{6} = \$0.000533\).</li>
    <li>Output tokens: \(300\), cost \(300 \times 0.60 / 10^{6} = \$0.00018\).</li>
    <li><strong>Total about \(\$0.00071\) / question</strong>; 1,000 questions/day ≈ <strong>\$0.71 / day</strong>.</li>
  </ul>
  <p>Control: no retrieval, stuff all 1M tokens into context — per-question input cost \(10^{6} \times 0.15/10^{6} = \$0.15\), about <strong>211×</strong> RAG (and most models' windows cannot hold it anyway).</p>
  <p>One-time cost: embedding 1M tokens (at the assumed price) about \(\$0.02\), vector index about 4.4 MB. Compared with ongoing inference cost this is nearly negligible.</p>
  <p>
    <strong>There is a hidden cost, reranking</strong>: 50 candidates × 400 tokens = 20k tokens through a cross-encoder.
    It is not billed per API token but against your own compute — milliseconds to tens of milliseconds on GPU,
    possibly seconds on CPU. <strong>If your service runs on CPU, reranking is often the main latency source, not generation.</strong>
  </p>
</section>
<p>
  Put these numbers together and you get a practical decision rule:
  <strong>first use retrieval to squeeze context down to a few thousand tokens, then consider reranking and long-context fallback</strong>.
  Reversing the order (long context first, optimize later) locks the cost structure in early.
</p>

<h3>7. Hybrid retrieval: actually combining BM25 and vectors</h3>
<p>
  Section 2.3's table said "hybrid is usually most stable," but hands-on you immediately hit a problem:
  <strong>BM25 scores can be unbounded from 0 to tens, cosine similarity is bounded -1 to 1 — they are not on the same scale at all</strong>.
  Adding scores directly lets the larger-magnitude path dominate.
</p>
<h4>7.1 Three fusion methods and their costs</h4>
<table class="tbl small">
  <thead><tr><th>Fusion</th><th>How</th><th>Pros</th><th>Cost / trap</th></tr></thead>
  <tbody>
    <tr>
      <td>Score normalization + weighting</td>
      <td>Normalize each with min-max or z-score, then \(w_1 s_1 + w_2 s_2\)</td>
      <td>Adjustable weights, interpretable results</td>
      <td>Normalization depends on each query's candidate set — drifts when distribution shifts</td>
    </tr>
    <tr>
      <td>Reciprocal rank fusion (RRF)</td>
      <td>Ranks only: \(\sum_r 1/(\kappa + \mathrm{rank}_r)\)</td>
      <td>No need for comparable scores; almost no hyperparameters; robust to outlier scores</td>
      <td>Loses score-gap information (0.99 vs 0.51 for first place treated the same)</td>
    </tr>
    <tr>
      <td>Cascade (sparse then dense)</td>
      <td>BM25 takes top-200, vectors rerank</td>
      <td>Cheap, low latency, least implementation</td>
      <td>Semantic paraphrases missed by BM25 never reach step two</td>
    </tr>
  </tbody>
</table>
<p>
  Engineering default: <strong>start with RRF as a baseline and get a number out of it; only tune weighted fusion when a holdout set clearly shows one path better</strong>.
  That is "first a trustworthy baseline, then optimization" in retrieval form.
</p>
<h4>7.2 Work RRF by hand</h4>
<p>One query, two paths each return 3 items, \(\kappa = 60\), ranks start at 1:</p>
<table class="tbl small">
  <thead><tr><th>Chunk id</th><th>BM25 rank</th><th>Vector rank</th><th>BM25 contribution</th><th>Vector contribution</th><th>RRF total</th></tr></thead>
  <tbody>
    <tr>
      <td>A</td><td>1</td><td>3</td>
      <td>\(1/61 \approx 0.01639\)</td><td>\(1/63 \approx 0.01587\)</td>
      <td><strong>0.03226</strong></td>
    </tr>
    <tr>
      <td>B</td><td>3</td><td>1</td>
      <td>\(1/63 \approx 0.01587\)</td><td>\(1/61 \approx 0.01639\)</td>
      <td><strong>0.03226</strong></td>
    </tr>
    <tr>
      <td>C</td><td>2</td><td>not hit</td>
      <td>\(1/62 \approx 0.01613\)</td><td>0</td>
      <td>0.01613</td>
    </tr>
  </tbody>
</table>
<p>
  Two practical conclusions: <strong>(1) A and B tie exactly</strong> — RRF only cares about rank, so "both near the top" is worth more than
  "first in one path, absent in the other"; <strong>(2) C, despite BM25 rank 2, has no fusion advantage</strong>.
  That explains why RRF suppresses single-path noise: a chunk must be endorsed by both paths to rise.
  Conversely, if your queries are all exact strings (error codes, model numbers), the two paths highly overlap and RRF's benefit approaches zero —
  then dropping the vector path is faster.
</p>
<h4>7.3 Open-source component selection: license and form first, leaderboard later</h4>
<table class="tbl small">
  <thead><tr><th>Component</th><th>Which step</th><th>Form and license (order-of-magnitude info)</th><th>When enough</th></tr></thead>
  <tbody>
    <tr>
      <td>SQLite FTS5</td>
      <td>Sparse retrieval (built-in bm25() ranking)</td>
      <td>C library shipped with Python stdlib; built into SQLite since 3.9.0 (2015-10-14)</td>
      <td>Corpus at million-token scale, single machine, zero dependencies: use directly, no service needed</td>
    </tr>
    <tr>
      <td>rank_bm25</td>
      <td>Pure-Python Okapi BM25</td>
      <td>Pure Python, a few dozen lines of core logic — easy to read and modify formulas</td>
      <td>When experimenting with BM25's \(k_1\), \(b\) parameters</td>
    </tr>
    <tr>
      <td>FAISS</td>
      <td>Dense vector nearest-neighbor search</td>
      <td>C++/Python library, MIT license; CPU and GPU</td>
      <td>Over 100k vectors and you do not want to write matrix multiply yourself</td>
    </tr>
    <tr>
      <td>hnswlib</td>
      <td>Approximate nearest neighbor (HNSW graph index)</td>
      <td>Header-only C++ + Python bindings, Apache-2.0</td>
      <td>When you need sublinear retrieval and accept approximate results and tuning (M, ef)</td>
    </tr>
    <tr>
      <td>sentence-transformers</td>
      <td>Local embedding and cross-encoder reranking</td>
      <td>Python library, Apache-2.0; weights can be downloaded offline and run locally</td>
      <td>When you need real semantic retrieval and refuse to send corpus to an external service</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>Selection order</strong>: get "recall + fusion" running with minimal dependencies and measure Recall@k,
  then swap components by bottleneck — recall bottleneck → embedding and chunking; ranking bottleneck → rerank; latency bottleneck → reduce \(k\) first.
  The reverse (pick a big component library first, look at metrics later) almost always spends time on integration rather than results.
</p>

<h3>8. Chunking strategy and context budget: treat the window as a table to allocate</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know how hybrid retrieval combines two paths.
  <strong>What this section adds:</strong> the step before retrieval — how documents should be cut.
  <strong>How to read it:</strong> understand the window as a table to fill; compare symptoms of "too fine" and "too coarse" against the table.
</p>
<p>First a reproducible comparison — this decides the retrieval ceiling.</p>
<h4>8.1 Hand calc: fixed chunking vs structural chunking</h4>
<p>
  Corpus \(N_{\text{tok}} = 10^{6}\), 200 docs (avg 5,000 tokens each), each doc averages 8 sections.
  Plan A: fixed 400 tokens, 50 overlap; Plan B: split by section, still capped at 400 tokens.
</p>
<table class="tbl small">
  <thead><tr><th>Quantity</th><th>Plan A (fixed 400 / overlap 50)</th><th>Plan B (by section, cap 400)</th><th>How computed</th></tr></thead>
  <tbody>
    <tr>
      <td>Chunk count</td>
      <td>\(10^{6}/350 \approx 2857\)</td>
      <td>about 2000–2400 (8 sections/doc, avg 625 tokens/section, only >400 split)</td>
      <td>A by advance length, B by structural unit</td>
    </tr>
    <tr>
      <td>Chunks mixing two topics</td>
      <td>about <strong>2300</strong></td>
      <td><strong>about 0</strong> (boundaries are cut points)</td>
      <td>A: about 13 cut points/doc, only about 1/8 land on section boundaries</td>
    </tr>
    <tr>
      <td>Chunks whose first sentence cannot stand alone</td>
      <td>Many (chunk starts often "this parameter," "above condition")</td>
      <td>Few (section first sentences are usually complete)</td>
      <td>Sample 50 chunks, count whether first sentence is understandable alone</td>
    </tr>
    <tr>
      <td>Index and candidate-set volume</td>
      <td>30%–80% more chunks</td>
      <td>Fewer, tidier chunks</td>
      <td>Chunk count multiplies both retrieval and generation scores</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>How to read</strong>: Plan B is cheaper and topically cleaner, but requires a parser that recognizes heading hierarchy —
  i.e. you must get document parsing right in step 2. If you only have plain text, Plan A with 10%–20% overlap is the only option.
  The compromise "retrieve small, feed large" (small chunks for index, parent chunk on hit) is especially useful here:
  index at 400 tokens for precision, feed parent ~1600–2000 tokens for completeness.
</p>
<h4>8.2 Hand calc: an 8192-token budget table</h4>
<p>Treat the window as a ledger: allocate first, then retrieve — not retrieve then see if it fits.</p>
<table class="tbl small">
  <thead><tr><th>Segment</th><th>Budget</th><th>Actual need</th><th>Cut first if over</th><th>Reason</th></tr></thead>
  <tbody>
    <tr><td>System instructions (incompressible)</td><td>300</td><td>260</td><td>Never</td><td>Citation format, refusal rules, safety red lines kept verbatim</td></tr>
    <tr><td>Output schema description</td><td>400</td><td>380</td><td>Never</td><td>Cut and you cannot programmatically check citations and refusal bit</td></tr>
    <tr><td>Few-shot examples (stable prefix)</td><td>1200</td><td>1150</td><td>Reduce to 2 examples</td><td>It is the bulk of cache hits; changes invalidate prefix</td></tr>
    <tr><td>Retrieved material (\(k\) chunks)</td><td>4800</td><td>\(12 \times 400 = 4800\)</td><td>Delete by RRF score, lowest first</td><td>Deleting low-score chunks saves money and reduces distraction — the only "better when deleted" part</td></tr>
    <tr><td>User question + this round's timestamp</td><td>300</td><td>180</td><td>Never</td><td>Changing content goes last, not in cache prefix</td></tr>
    <tr><td>Answer reserve (output budget)</td><td>1192</td><td>600–1200</td><td>Compress to 600 first</td><td>Insufficient reserve truncates the answer</td></tr>
    <tr><td>Total</td><td>8192</td><td>about 7370</td><td>—</td><td>Leave ~10% headroom for tokenizer and format overhead</td></tr>
  </tbody>
</table>
<p>
  Two checkpoints: <strong>(1) input-side total (first five rows) must not exceed "window − output reserve"</strong>;
  <strong>(2) stable prefix must be byte-for-byte identical</strong>, or cache misses and the saved tokens get spent elsewhere.
  With the numbers above, \(k = 12\) is the online limit; if a holdout set shows \(k = 6\) has the same end-to-end accuracy as \(k = 12\),
  cut to 6 and trade the saved 2,400 tokens for better answer quality or lower cost.
</p>

<h3>9. Making RAG regression-testable: faithfulness, citation support, and failure-mode table</h3>
<p>This section turns Section 3's four metric layers into a weekly, comparable check.</p>
<h4>9.1 Hand calc: faithfulness and citation are two different numbers</h4>
<p>
  For one question, the answer has 12 decidable claims: 9 supported by given material,
  2 with no basis in it, 1 contradicting it. The answer marks 10 citations, 8 of which truly support their sentence.
</p>
<ul>
  <li>Faithfulness (by claim): \(9/12 = 0.750\). Denominator is claim count, not sentences or tokens.</li>
  <li>Unsupported rate \(2/12 = 0.167\), contradiction rate \(1/12 = 0.083\).
      Contradiction is worse than unsupported — it is not "not found" but "read backwards," often from conflicting materials (Section 2.5 dedup and conflict handling).</li>
  <li>Citation id validity: \(10/10 = 1.00\). Rule-checkable: does the id come from this context.</li>
  <li>Citation support rate: \(8/10 = 0.80\). This needs judgment: does the cited passage really support the sentence.</li>
</ul>
<p>
  <strong>Key conclusion</strong>: looking only at "citation id validity," the system looks perfect (1.00),
  but faithfulness is only 0.75. The two must be reported separately, or you will think the problem is retrieval when it is "reading inaccurately."
</p>
<h4>9.2 Failure-mode table: symptom → cause → one-line check → fix</h4>
<table class="tbl small">
  <thead><tr><th>Symptom</th><th>Most likely cause</th><th>One-line check</th><th>Fix</th></tr></thead>
  <tbody>
    <tr>
      <td>Answer contains identifiers or numbers absent from material</td>
      <td>Embedding compressed exact strings away; pure vector retrieval missed recall</td>
      <td>Run that identifier alone as a BM25 query and see if it enters candidates</td>
      <td>Add sparse path for RRF; build a forward index for identifier fields</td>
    </tr>
    <tr>
      <td>Recall@5 is decent but answer still lacks key info</td>
      <td>Key chunk buried mid-context; or answer needs cross-chunk synthesis</td>
      <td>Manually move that chunk to the front and ask again — does answer become right</td>
      <td>Put important material at the ends; retrieve small, feed parent (Section 8.1)</td>
    </tr>
    <tr>
      <td>All citation ids valid but content mismatched</td>
      <td>Only id existence checked, not content support</td>
      <td>Sample 20 citations, human-judge "does passage support sentence"</td>
      <td>Make citation support rate a metric; require per-sentence marks and judgment checks</td>
    </tr>
    <tr>
      <td>Same questions right today, wrong tomorrow</td>
      <td>Index or parsing changed, or cache prefix was modified</td>
      <td>Record context hash, compare hashes of two requests</td>
      <td>Write index version, prompt version, model version into every log</td>
    </tr>
    <tr>
      <td>Never refuses, always gives an answer</td>
      <td>No "insufficient material" exit, or refusal treated as failure</td>
      <td>Deliberately ask a question absent from material; see if it says "insufficient"</td>
      <td>Explicitly allow refusal and track refusal rate; put refusal accuracy in the regression set</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>Minimum regression set</strong>: 50 held-out questions (at least 5 per failure type) reduce end-to-end accuracy noise to a comparable level.
  For each, record seven numbers: Recall@\(k\), MRR, faithfulness, citation support rate, refusal or not, input tokens, latency;
  run only this set weekly, comparing the same questions before/after changes — that is the only way to call it "optimization."
</p>





<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Five most common misunderstandings</h4>
  <ol>
    <li>
      <strong>Treating embeddings as a cure-all.</strong> Dense vectors compress away exact strings: error codes, model numbers, identifiers, rare names.
      For such queries BM25 often wins outright. Default should be hybrid, not pure vectors.
    </li>
    <li>
      <strong>Chunks too fine or too big.</strong> Too fine: lost references, answers split in two, no amount of Recall@k synthesizes them;
      too big: multiple topics in one chunk dilutes retrieval scores and drags irrelevant content into context. Start with 300–500 tokens / 50 overlap, then tune by failure cases.
    </li>
    <li>
      <strong>Tuning generation without evaluating retrieval.</strong> Measure Recall@k and MRR before touching prompts.
      If the right chunk is never retrieved, all your prompt engineering optimizes "how to better use incomplete material."
    </li>
    <li>
      <strong>Treating RAG as a cure-all for knowledge updates.</strong> Index updates solve "is the material present" only,
      not "is parsing correct" (tables, scans, multi-column PDFs are disaster zones), "are permissions correct" (who may see which chunk),
      or "the question needs cross-document reasoning."
    </li>
    <li>
      <strong>No logs, no RAG engineering.</strong> At minimum log per request:
      query, hit chunk ids and scores, final context hash, model output, citations, latency, token count.
      Without these you can only guess.
    </li>
  </ol>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◆</span>How to use it in real projects</h4>
  <ol>
    <li>
      <strong>Week one, only two things</strong>: parse documents cleanly (keep structural paths and source ids), build a BM25 + vector hybrid retrieval,
      measure Recall@5 and MRR on 30 held-out questions. This usually exposes 80% of the problems.
    </li>
    <li>
      <strong>Fix by failure type</strong>: low recall → change chunking / add hybrid / change embedding;
      bad ranking → add rerank; good recall but bad answers → tune position, shrink \(k\), add faithfulness constraints;
      good answer but wrong source → structured citations + program checks.
    </li>
    <li>
      <strong>Treat \(k\) as a hyperparameter, not "bigger is better."</strong> Every extra chunk costs money and adds distraction.
      Plot "\(k\) vs end-to-end accuracy" on a holdout set — it often peaks between \(k = 5\) and \(10\).
    </li>
    <li>
      <strong>Design structure and caching together.</strong> Stable prefix first and byte-identical, changing content last
      (<a href="#m8">Module 08</a>'s prefix caching). This saves money with almost no model changes.
    </li>
    <li>
      <strong>Design an exit for "insufficient material."</strong> Explicitly allow refusal, track refusal rate,
      and prompt "needs human confirmation" when coverage is low. That is far cheaper than forcing an answer — one fabrication costs far more than one refusal.
    </li>
  </ol>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Taking crossfade-style projects as an example: is it worth it, one clear answer (you can judge this way later)</h4>
  <p>
    <strong>Conclusion: worth it, but only a "light version" — not worth a vector database service.</strong>
    The reason can be computed. For crossfade-style audio modeling, the knowledge surface is narrow: paper notes, feature/hyperparameter tables,
    failed-experiment records, plus code comments in future projects. All of it is usually under 100k tokens,
    and such questions are highly repetitive ("which experiment tuned this hyperparameter," "what was the config for that pop last time").
  </p>
  <ul>
    <li>
      <strong>Worth it — traceability</strong>: in audio modeling a conclusion usually depends on a concrete config,
      "which note, which line, which experiment" matters far more than "a fluent answer" — exactly retrieval's strength over long context and fine-tuning (Section 1's table).
    </li>
    <li>
      <strong>Worth it — exact-string recall</strong>: such corpora are full of <code>lr=3e-4</code>, <code>n_fft=1024</code>, <code>hop=256</code>
      tokens; pure vector retrieval compresses them away (Section 9.2, first failure mode); hybrid retrieval is a nearly free antidote.
    </li>
    <li>
      <strong>Not worth it</strong>: if the corpus is under ~30k tokens, or you keep asking about the same few pages,
      just putting the full text in context is simpler — skip parsing, chunking, indexing, and evaluation, and avoid a pipeline you must maintain forever.
      Section 6 computed: stuffing 100k tokens costs about $0.15 per question under that section's assumed prices.
      Only when request volume rises or corpus keeps growing does retrieval's cost advantage overtake.
    </li>
    <li>
      <strong>Explicitly do not do</strong>: do not add a managed vector database "to look professional."
      First use SQLite FTS5 plus local embeddings from Section 7.3 to measure Recall@5 and faithfulness;
      only when the index grows to hundreds of MB or multi-user concurrency is needed should you consider FAISS or hnswlib.
    </li>
  </ul>
  <p>
    One-line version: <strong>for crossfade-style tasks, RAG's benefit is "traceability + exact-string recall," its cost is one-time parsing and indexing;
    if future questions stay fact-and-source heavy, it is worth it; if what you actually want is for the model to memorize style preferences like "how to tune parameters," that calls for fine-tuning, not retrieval.</strong>
  </p>
</section>

<p>
  <strong>Quick glossary:</strong>
  <span class="t" data-tterm="chunking" data-d="The process of cutting long documents into retrievable small chunks; chunk size and overlap directly set the retrieval ceiling.">chunking</span>、
  <span class="t" data-tterm="bi-encoder" data-d="A two-tower model encoding query and document into separate vectors; index can be prebuilt, fast retrieval, but cannot inspect fine interactions.">bi-encoder</span>、
  <span class="t" data-tterm="cross-encoder reranker" data-d="Concatenates query and candidate document and runs one model pass to score; high precision but only for reranking.">cross-encoder reranker</span>、
  <span class="t" data-tterm="hybrid retrieval" data-d="Using both sparse (BM25) and dense (vector) retrieval then fusing results; usually more stable than a single path.">hybrid retrieval</span>、
  <span class="t" data-tterm="recall@k" data-d="Fraction of all relevant documents contained in the top k results.">recall@k</span>、
  <span class="t" data-tterm="faithfulness" data-d="Whether claims in the answer are all supported by the given context; measures hallucination.">faithfulness</span>、
  <span class="t" data-tterm="reciprocal rank fusion" data-d="Fusing multiple retrieval paths by rank only: each contributes 1 over (constant 60 plus rank); no score comparability needed.">reciprocal rank fusion</span>、
  <span class="t" data-tterm="context budget" data-d="A ledger allocating the window by segment in advance: system instructions and output schema incompressible, retrieved chunks cut from lowest score first.">context budget</span>、
  <span class="t" data-tterm="citation support rate" data-d="Fraction of cited passages that truly support the sentence; different from id validity, needs judgment checks.">citation support rate</span>。
</p>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Your retrieval Recall@10 = 0.95, but users often say answers miss key information. What to check first?</p>
  <ul class="opts">
    <li>Raise k from 10 to 20</li>
    <li data-ok>Generation side: position of the key chunk in context, how many distractors in k, and faithfulness / refusal rate</li>
    <li>Swap in a bigger embedding model</li>
    <li>Cut chunks smaller</li>
  </ul>
  <p class="why">
    Recall is already 95%, so the bottleneck is not "can we retrieve it" but "was it used correctly after retrieval."
    Common causes: key chunk buried mid-context (Lost in the Middle's U-curve),
    or \(k\) too large bringing in distractors. Fix by measuring retrieval and generation metrics separately.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Regarding sparse retrieval, dense retrieval, and reranking, which statement matches empirical evidence like BEIR?</p>
  <ul class="opts">
    <li>Dense retrieval has beaten BM25 on every task, so sparse retrieval can be retired</li>
    <li data-ok>BM25 is a robust baseline; rerank and late-interaction models are best on average but expensive; dense and sparse are cheaper but often worse out of domain</li>
    <li>Rerank can replace an index because it is most precise</li>
    <li>Hybrid always beats any single path</li>
  </ul>
  <p class="why">
    BEIR (Thakur et al., 2021) reached this conclusion on 18 cross-domain datasets: no free lunch.
    DPR does beat BM25 by 9%–19% absolute in top-20 recall on open-domain QA, but on in-domain data.
    Rerank cannot replace an index — it needs one forward per candidate, cost growing linearly with candidate count.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">The knowledge base updates weekly; the team proposes LoRA fine-tuning to "write new knowledge into the model." Better plan?</p>
  <ul class="opts">
    <li>Fine-tune again every week to keep weights fresh</li>
    <li>Stuff all docs into long context, no retrieval</li>
    <li data-ok>Update the retrieval index to carry knowledge; leave fine-tuning for behavior needs like output format and domain style</li>
    <li>Do both fine-tuning and retrieval, but only evaluate the fine-tuned model</li>
  </ul>
  <p class="why">
    Knowledge (facts, clauses, time-sensitive content) belongs in an index: fast updates, traceable, low per-call cost;
    behavior (format, tone, fixed workflow) belongs in weights (<a href="#m7">Module 07</a>).
    Full long-context stuffing loses on both cost and "middle forgetting."
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In hybrid retrieval, why is RRF the engineering default over "weighted sum of BM25 score and cosine similarity"?</p>
  <ul class="opts">
    <li>Because RRF is always more accurate</li>
    <li data-ok>Because the two scores are not on the same scale and normalization drifts with candidate sets; RRF uses ranks only and requires comparable scores not at all</li>
    <li>Because RRF is cheaper to compute</li>
    <li>Because RRF learns optimal weights automatically</li>
  </ul>
  <p class="why">
    BM25 scores are unbounded term weights; cosine is bounded -1 to 1 — adding directly lets the larger-magnitude path dominate.
    Min-max or z-score normalization looks like a fix but depends on each query's candidate set and breaks on drift.
    RRF uses only ranks, so it is stable; price is losing score-gap information — A and B tie exactly in Section 7.2's calculation.
    RRF does not learn weights either; its only hyperparameter is that constant dampening rank advantage.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Your check script reports "citation id validity = 1.00" but human spot-checks find cited content often mismatched. This means:</p>
  <ul class="opts">
    <li>Retrieval is fine, can ship</li>
    <li>Structured citations should be replaced with natural-language descriptions</li>
    <li data-ok>Id validity only catches "fabricated sources," not "source exists but content does not support" — citation support rate must be measured separately</li>
    <li>The embedding model is wrong</li>
  </ul>
  <p class="why">
    In Section 9.1's calculation, id validity 1.00 and support rate 0.80 coexist.
    The former is rule-checkable (id from this context); the latter's error rate is the real difficulty, needing judgment checks and human spot-check calibration.
    Merging the two into one "citation accuracy" underestimates risk and misdirects fixes.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">An 8192-token context budget is already over. By Section 8.2's priority, what is the first thing to cut?</p>
  <ul class="opts">
    <li>The paragraph in system instructions about citation format</li>
    <li data-ok>The retrieved chunks with the lowest RRF scores</li>
    <li>The user question itself</li>
    <li>The output reserve for the answer</li>
  </ul>
  <p class="why">
    Separate compressible and incompressible zones: system instructions, output schema, and acceptance criteria are incompressible — cutting breaks programmatic checks;
    cutting user question or output reserve worsens or truncates answers. Retrieved chunks are the only "better when deleted" part —
    low-score chunks are both cost and distraction (Section 5.2). If still over after cutting, next reduce \(k\) and re-measure end-to-end accuracy, not keep deleting instructions.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">A colleague says: "Our docs are only 20k tokens, just stuff the full text into context, no need for RAG." This judgment:</p>
  <ul class="opts">
    <li>Wrong, RAG should be used in every situation</li>
    <li data-ok>Acceptable when corpus is small and questions repetitive; but once you need stable sources, corpus keeps growing, or request volume rises, retrieval's benefit overtakes</li>
    <li>Correct, because RAG has no value in any scenario</li>
    <li>Correct, because long context always beats retrieval in accuracy</li>
  </ul>
  <p class="why">
    Full 20k-token stuffing has acceptable cost and latency, while parsing, chunking, indexing, and evaluation are net burdens — so the judgment is right for small corpora.
    But Section 1's table says: when sources are needed, corpus updates, or request volume amplifies per-question token cost, retrieval's advantage reappears.
    With sufficient resources long context does beat retrieval on average (Li et al., 2024 in Section 4), but that is under "sufficient resources," not a universal conclusion.
  </p>
</div>

<div class="acc" data-t="Deep dive: adaptive retrieval and citation evaluation (Self-RAG-style ideas)" data-badge="Advanced">
  <div class="acc-body">
    <p>
      Fixed-\(k\) RAG has an inherent contradiction: <strong>whether to retrieve, and whether retrieved material is enough, should be decided by the question itself</strong>.
      Hence a class of "adaptive" methods, represented by Self-RAG (Asai et al., 2023):
      the model emits special <em>reflection tokens</em> during generation to decide whether retrieval is needed, whether retrieved passages are relevant,
      and whether its own output is supported. The paper reports it surpassed strong baselines of the time on open-domain QA, reasoning, and fact-checking,
      and <strong>notably improved faithfulness and citation accuracy in long-form generation</strong>.
    </p>
    <p>
      The lesson is not "go train a Self-RAG too," but <strong>turn three things into measurable explicit decisions</strong>:
    </p>
    <ol>
      <li><strong>Whether to retrieve</strong>: chit-chat and pure rewriting do not need retrieval; retrieving only adds cost and noise.</li>
      <li><strong>Whether material is enough</strong>: if not, fall back to long context, or ask the user for more info (Self-Route's idea).</li>
      <li><strong>What the output's source is</strong>: material, common knowledge, or speculation? Require the model to distinguish explicitly so citation error rates can be counted.</li>
    </ol>
    <p>
      <strong>Automated citation-quality evaluation</strong> (most easily overlooked, most damaging to trust):
      require structured citations like <code>[docA-17]</code> with stable ids;
      first rule-check whether the id exists and comes from this context (catches "fabricated sources");
      then a judgment model checks "does the cited passage really support this sentence" (catches "source exists but mismatched").
      Report the two separately: the former's error rate should be near 0; the latter is the real difficulty.
    </p>
    <p>
      One final honest reminder: RAG's evaluation cost rises with the "layers."
      Retrieval metrics can be computed automatically; faithfulness and citation quality usually need LLM judgment,
      and LLM judgment itself is biased, needing human spot-check calibration. Practice:
      <strong>build a small clean human-labeled set of 50–100 questions as the anchor calibrating all automatic metrics</strong>,
      then use automatic metrics on a larger set for regression monitoring. Same methodology as Module 09's "define the detectable floor before talking about gains."
    </p>
  </div>
</div>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Sources cited in this module (all abstracts verified)</h4>
  <ul>
    <li><a href="https://arxiv.org/abs/2005.11401" target="_blank" rel="noopener">Lewis et al. (2020) · Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks</a>: original RAG paper, parametric + non-parametric memory, NeurIPS 2020.</li>
    <li><a href="https://arxiv.org/abs/2004.04906" target="_blank" rel="noopener">Karpukhin et al. (2020) · Dense Passage Retrieval for Open-Domain Question Answering</a>: dense bi-encoder retrieval beats Lucene-BM25 by 9%–19% absolute in top-20 passage recall.</li>
    <li><a href="https://arxiv.org/abs/2104.08663" target="_blank" rel="noopener">Thakur et al. (2021) · BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models</a>: 18 cross-domain datasets; BM25 robust baseline; rerank and late-interaction best on average but costly.</li>
    <li><a href="https://arxiv.org/abs/1901.04085" target="_blank" rel="noopener">Nogueira &amp; Cho (2019) · Passage Re-ranking with BERT</a>: cross-encoder reranking improved MS MARCO MRR@10 by 27% over previous best.</li>
    <li><a href="https://arxiv.org/abs/2307.03172" target="_blank" rel="noopener">Liu et al. (2023) · Lost in the Middle: How Language Models Use Long Contexts</a> (TACL): best when relevant info at start or end, significant drop in middle, long-context models too.</li>
    <li><a href="https://arxiv.org/abs/2407.16833" target="_blank" rel="noopener">Li et al. (2024) · Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach</a> (EMNLP 2024 industry): long context better on average with sufficient resources, but RAG much cheaper; proposes Self-Route.</li>
    <li><a href="https://arxiv.org/abs/2309.15217" target="_blank" rel="noopener">Es et al. (2023) · Ragas: Automated Evaluation of Retrieval Augmented Generation</a>: reference-free evaluation framework for faithfulness, answer relevance, and more.</li>
    <li><a href="https://arxiv.org/abs/2310.11511" target="_blank" rel="noopener">Asai et al. (2023) · Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection</a>: reflection tokens for on-demand retrieval, improving factuality and citation accuracy.</li>
    <li><a href="https://arxiv.org/abs/2401.18059" target="_blank" rel="noopener">Sarthi et al. (2024) · RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval</a>: recursive clustering-summary tree; +20% absolute accuracy with GPT-4 on QuALITY.</li>
    <li><a href="https://arxiv.org/abs/2210.07316" target="_blank" rel="noopener">Muennighoff et al. (2022) · MTEB: Massive Text Embedding Benchmark</a>: 8 task types, 58 datasets, 112 languages; no single embedding method dominates all tasks.</li>
    <li><a href="https://platform.claude.com/docs/en/build-with-claude/prompt-caching" target="_blank" rel="noopener">Anthropic · Prompt caching docs</a>: 5-min write 1.25×, cache read 0.1×, 1-hour write 2×, default TTL 5 min.</li>
    <li><a href="https://developers.openai.com/api/docs/guides/prompt-caching" target="_blank" rel="noopener">OpenAI · Prompt caching docs</a>: caches prefix KV tensors; prefix must be byte-identical for a hit; compaction reduces cache reuse.</li>
  </ul>
</section>
`

});
