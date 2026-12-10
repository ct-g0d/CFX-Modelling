/* content-en/18-rag.js — Module 18: Retrieval augmentation and context engineering */

COURSE.registerEn({

  id: "m18",

  title: "Retrieval Augmentation",

  tags: ["Advanced", "Systems", "Practical"],

  body: String.raw`
<p class="lead">
  Suppose a customer asks, <em>"What is the refund window for annual Enterprise plans updated this morning?"</em>
  Training that new policy into a model's weights is slow, expensive, and leaves no source link.
  <strong>Retrieval-Augmented Generation (RAG)</strong> moves the work from <strong>training time</strong> to <strong>inference time</strong>:
  your documents live in a searchable index, the system pulls the matching paragraphs when a question arrives, and the model writes a cited answer from those paragraphs alone.
  This chapter walks through the eight-step RAG pipeline, the two metric sets you must measure separately, and why retrieval still matters even with huge context windows.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>How RAG works in one picture</h4>
  <p>
    <strong>Step by step</strong>: instead of baking facts into model weights (<em>parametric memory</em>), RAG splits your documents into chunks, indexes them externally (<em>non-parametric memory</em>), pulls the top matching passages for each query, and pastes them into the prompt so the model answers with citations.<br />
    <strong>Why you measure two stages separately</strong>: RAG breaks in two independent ways — the retriever misses the right paragraph (measured by Recall@k and Mean Reciprocal Rank, or MRR), or the model ignores or twists the paragraph sitting right in front of it (measured by faithfulness). Splitting those metrics stops you from blaming the model for a retrieval failure.<br />
    <strong>What you will be able to decide</strong>: how to choose chunk size, why classic keyword search (BM25) still earns its keep beside vector search, what to inspect when retrieval looks spotless yet answers are wrong, and how to calculate per-query token cost by hand.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The problem</h4>
  <p>
    Imagine you have 200 product documents (~1 million tokens), you need an assistant to answer customer questions, and every answer must cite its exact source.
    One teammate says "fine-tune a model on the docs," another says "context windows are 1M+ now, just stuff it all in,"
    and a third starts spinning up a managed vector database. Those three plans differ in cost by more than 100×.
    Before writing a line of code, answer one sharper question: <em>do you want the model to learn a new way of answering, or simply to have the right page open on its desk when it answers?</em>
  </p>
</section>

<h3>1. Classify first: missing knowledge or missing behavior</h3>
<p>
  Start with the same rule of thumb from Module 07, now sharpened into an engineering decision:
  <strong>fix knowledge gaps with retrieval; fix behavior gaps (format, tone, rigid workflows) with fine-tuning.</strong>
  The litmus test takes two seconds: swap in a newer document — does your system immediately improve? If yes, you have a knowledge problem, not a training problem.
</p>
<table class="tbl small">
  <thead><tr><th>Dimension</th><th>Retrieval (RAG)</th><th>Fine-tuning (SFT / LoRA)</th></tr></thead>
  <tbody>
    <tr><td>Knowledge update</td><td>Rebuild index in minutes</td><td>Retrain for hours to days, risking catastrophic forgetting of older facts</td></tr>
    <tr><td>Traceability</td><td>Points straight to the exact chunk and source</td><td>Cannot tell you which training document a sentence came from</td></tr>
    <tr><td>One-time cost</td><td>Embedding + index, usually cents to a few dollars</td><td>GPU hours + dataset curation, an order of magnitude higher</td></tr>
    <tr><td>Per-call cost</td><td>Retrieval is nearly free, but the prompt grows (more input tokens)</td><td>Prompt stays short; weights carry the change (no extra tokens)</td></tr>
    <tr><td>Latency</td><td>Retrieval + reranking + longer prefill</td><td>Same as baseline</td></tr>
    <tr><td>Good at</td><td>Facts, contract clauses, IDs, time-sensitive policies</td><td>Output format, domain style, repeatable workflows</td></tr>
    <tr><td>Weak at</td><td>Global reasoning stitched across dozens of passages</td><td>Tracking fast-changing facts — memorizing a fact is not the same as citing it accurately</td></tr>
  </tbody>
</table>
<p>
  In production, teams often pair both: <strong>RAG supplies the live facts while a lightweight LoRA (Low-Rank Adaptation) locks in the domain's output format</strong>.
  This split traces back to Lewis et al. (NeurIPS 2020, arXiv:2005.11401), who combined a model's internal "parametric memory" (its weights) with external "non-parametric memory" (a dense vector index of Wikipedia) to set new highs across three open-domain QA benchmarks with more specific, verifiable answers.
  Notice how the two cost curves diverge: RAG charges you on <em>every request</em> (extra input tokens), whereas fine-tuning charges you <em>once up front</em>. At high query volume, that difference separates a lean system from a runaway bill.
</p>

<h3>2. The full pipeline: eight links to debug separately</h3>
<p class="bridge">
  Once you know your problem is missing knowledge, the next step is tracing how a question travels from raw documents to a cited answer across eight distinct stages.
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
  Here is the surprise that catches almost every first-time builder: <strong>most "RAG doesn't work" bugs come from stages 1 and 8, not the embedding model</strong>.
  How you slice documents sets an unforgiving ceiling on what can ever be retrieved, and your logs decide whether you are debugging with evidence or guessing in the dark.
</p>

<h4>2.1 Chunking: trading precision against context</h4>
<p>
  Before a retriever can search a 50-page manual, you have to slice that manual into bite-sized pieces that fit inside a prompt — a step called
  <span class="t" data-tterm="chunking" data-d="The process of cutting long documents into retrievable small chunks; chunk size and overlap directly set the retrieval ceiling.">chunking</span>.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definition</h4>
  <p><strong>Chunking</strong> is the process of splitting long documents into smaller, self-contained passages for indexing; chunk size and overlap set the upper bound on retrieval precision and answer completeness.</p>
</section>
<p>
  Put simply, chunking decides what the retriever is allowed to see as a single unit. Cut too fine and a sentence loses its subject; cut too coarse and one hit drags in three unrelated paragraphs.
  Three mainstream strategies trade implementation effort for cleanliness:
</p>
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
  <strong>Small chunks retrieve more precisely, large chunks answer more completely</strong> — the core tension. A common compromise: "retrieve small, feed large" (parent-child retrieval):
  index with small chunks, then hand the model the parent chunk (or several merged neighbors).
</p>
<section class="blk blk-eco">
  <h4><span class="ic">◈</span>In the wild · Orphaned chunks and Anthropic's Contextual Retrieval (Sept 2024)</h4>
  <p>
    In late 2024, Anthropic documented a chunking failure that silently plagues production RAG systems: naive fixed-size splitting strips headings and entity names away from numbers, leaving orphaned chunks such as <em>"The company's revenue grew by 3% over the previous quarter."</em>
    Neither dense embeddings nor BM25 can tell which company or which quarter that snippet describes, so the right passage never surfaces.
    By prepending a brief 50–100 token document-context header to every chunk before embedding and BM25 indexing (a technique called <strong>Contextual Retrieval</strong>) — amortizing the one-time LLM header generation down to pennies per million tokens by prompt-caching each parent document — Anthropic cut retrieval failure rates by <strong>49%</strong> with hybrid search alone and by <strong>67%</strong> when combined with reranking.
  </p>
</section>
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

<h4>2.2 Embedding: turning meaning into geometry</h4>
<p>
  How do you search a million paragraphs by <em>meaning</em> rather than exact keywords without running a huge language model over every page at query time?
  You use a <span class="t" data-tterm="bi-encoder" data-d="A two-tower model encoding query and document into separate vectors; index can be prebuilt, fast retrieval, but cannot inspect fine interactions.">bi-encoder</span>, which maps the query and each document independently into dense vectors so retrieval collapses to a single cosine-similarity search:
</p>
\[ \mathrm{sim}(q,d) = \frac{\langle E(q), E(d)\rangle}{\|E(q)\|\,\|E(d)\|} \]
<p>
  Here \(\langle E(q), E(d)\rangle\) is the ordinary dot product and \(\|E(q)\|\, \|E(d)\|\) is the product of vector lengths — so \(\mathrm{sim}(q,d)\) is literally \(\cos\theta\), the cosine of the angle between the query and document vectors.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definition</h4>
  <p><strong>Bi-encoder</strong> is a two-tower embedding model that encodes queries and documents into separate vectors, enabling fast prebuilt nearest-neighbor search at the cost of missing fine token-level interactions.</p>
</section>
<p>
  In other words, a bi-encoder buys speed by making two strict compromises: <strong>(1) query and document never see each other</strong>,
  so it captures broad semantic similarity rather than fine-grained detail matching;
  <strong>(2) every vector is a lossy compression</strong>, so exact low-frequency strings like error codes, SKU numbers, and rare names easily blur away.
</p>
<p>
  Ask "which embedding model is best?" and the honest answer is
  <strong>none of them wins everywhere</strong>. The Massive Text Embedding Benchmark (MTEB; Muennighoff et al., 2022) tested 33 models across 8 task types,
  58 datasets, and 112 languages, and found no single champion.
  Measure recall on your own documents instead of blindly copying whatever tops a public leaderboard.
</p>

<h4>2.3 Retrieval: sparse, dense, and hybrid</h4>
<p>
  Because exact-word search and vector search fail on opposite kinds of queries, production systems rarely rely on just one.
  Classic keyword ranking — led by <span class="t" data-tterm="BM25" data-d="Best Matching 25, a classic sparse keyword-scoring formula that rewards rare matching terms while normalizing for document length.">BM25</span> (Best Matching 25) — nails exact error codes and product IDs, while dense vectors catch paraphrases.
  Running both in parallel and merging their ranked lists gives you <span class="t" data-tterm="hybrid retrieval" data-d="Using both sparse (BM25) and dense (vector) retrieval then fusing results; usually more stable than a single path.">hybrid retrieval</span>.
</p>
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
  Three empirical landmarks back up this table:
  <strong>(1)</strong> Dense Passage Retrieval (DPR; Karpukhin et al., 2020) showed a pure bi-encoder could beat a strong Lucene-BM25 setup by <strong>9%–19% absolute</strong> in top-20 passage retrieval accuracy on in-domain open-domain QA;
  <strong>(2)</strong> BEIR (Thakur et al., 2021) tested 10 retrieval models across sparse, dense, reranking, and late-interaction families on 18 cross-domain datasets and delivered a sobering verdict:
  <strong>BM25 remains a remarkably sturdy baseline</strong>, rerankers and <strong>late-interaction models</strong> (such as ColBERTv2 / PLAID, which store compressed per-token vectors — 6×–10× smaller than raw token embeddings — and sum each query token's best match via MaxSim) win on average at higher compute cost,
  and pure dense models often stumble out of domain;
  <strong>(3)</strong> cross-encoder reranking (Nogueira &amp; Cho, 2019) boosted MRR@10 on MS MARCO passage retrieval by
  <strong>27%</strong> relative to the prior best.
</p>
<p>
  Late interaction also unlocked a clean bypass around brittle PDF parsing: <strong>visual document retrievers</strong> such as <strong>ColPali</strong> (Faysse et al., ICLR 2025) and <strong>ColQwen2</strong> feed rendered page images directly into a vision-language model, indexing image-patch vectors scored via MaxSim — preserving multi-column layouts, tables, charts, and scanned forms without OCR pipelines.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>How BM25 actually scores a document</h4>
  <p>For query terms \(t \in q\) and document \(d\) of length \(|d|\) (corpus average \(\text{avgdl}\)), BM25 sums rarity (\(\mathrm{IDF}\)) weighted by saturated term frequency \(f(t, d)\):</p>
  \[ \mathrm{BM25}(q, d) = \sum_{t \in q} \mathrm{IDF}(t)\,\frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1\!\left(1 - b + b\,\dfrac{|d|}{\text{avgdl}}\right)} \]
  <p>
    Two tuning knobs do all the work: <strong>\(k_1\)</strong> (typically 1.2–2.0) caps diminishing returns so repeating one keyword 50 times doesn't beat a balanced match, and <strong>\(b\)</strong> (typically 0.75) penalizes bloated documents unless they genuinely pack more matching terms per paragraph.
  </p>
</section>
<p>
  When you combine BM25 and dense search, you immediately hit a units mismatch: BM25 scores are unbounded positive numbers while cosine similarity sits between \(-1\) and \(1\).
  The cleanest workaround is <span class="t" data-tterm="reciprocal rank fusion" data-d="Fusing multiple retrieval paths by rank only: each contributes 1 over (constant 60 plus rank); no score comparability needed.">reciprocal rank fusion</span> (RRF), which ignores raw scores completely and merges lists using rank positions alone (summing over all lists \(r \in R\) that contain \(d\)):
</p>
\[ \mathrm{RRF}(d) = \sum_{r \in R:\, d \in r}\frac{1}{\kappa + \mathrm{rank}_r(d)} \]
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>BM25</strong> is a classic sparse retrieval algorithm that scores documents by exact term frequency, inverse document frequency, and length normalization.</p>
  <p><strong>Hybrid retrieval</strong> runs sparse keyword search and dense vector search in parallel and merges their candidates to cover both exact strings and paraphrases.</p>
  <p><strong>Reciprocal rank fusion (RRF)</strong> merges multiple ranked lists using only each document's rank position via \(\sum 1/(\kappa + \mathrm{rank})\), avoiding fragile score normalization.</p>
</section>
<p>
  Concretely, the smoothing constant \(\kappa\) (often written \(k\) in papers, usually set to 60) softens the gap between rank 1 and rank 3 so a document endorsed near the top of <em>both</em> lists beats a lucky fluke that spiked in only one.
  You never have to rescale BM25 scores to match cosine similarity — a calibration problem that is far more brittle in production than it looks on paper.
</p>

<h4>2.4 Rerank: buying precision with one targeted pass</h4>
<p>
  Bi-encoders are fast precisely because they keep the query and document apart. To catch subtle constraints — negation, date ranges, or exact numerical comparisons — you pass the top 50–100 cheap candidates into a
  <span class="t" data-tterm="cross-encoder reranker" data-d="Concatenates query and candidate document and runs one model pass to score; high precision but only for reranking.">cross-encoder reranker</span>
  and keep only the top 5.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definition</h4>
  <p><strong>Cross-encoder reranker</strong> is a scoring model that concatenates a query and one candidate passage into a single input so full self-attention can judge relevance with high precision.</p>
</section>
<p>
  Put simply, the reranker reads the question and candidate side by side, word for word. The price is one forward pass per candidate: 50 candidates × 400 tokens each is roughly a 20k-token batch —
  heavier than vector search, yet still far cheaper than forcing a giant generator model to wade through all 50 chunks itself.
  When subtle relative comparisons matter, <strong>listwise LLM rerankers</strong> go one step further, reading 10–20 candidates together in a single pass to order them directly against one another.
</p>
<p>
  <strong>When reranking pays off</strong>: when recall is already healthy but top-\(k\) is cluttered with near-miss distractors,
  when queries stack multiple constraints, or when citation accuracy matters more than a few dozen milliseconds of latency. If recall itself is stuck at 60%,
  a reranker cannot rescue a passage that never entered the candidate pool — fix recall first.
</p>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild · Google AI Overviews and unvetted top-k evidence (May 2024)</h4>
  <p>
    When Google rolled out AI Overviews across US search in May 2024, viral screenshots quickly showed the system telling users to mix <em>"about 1/8 cup of non-toxic glue"</em> into pizza sauce to stop cheese from sliding off, and citing advice to <em>"eat at least one small rock per day."</em>
    The language model was not hallucinating out of thin air — the retrieval layer had surfaced an 11-year-old satirical Reddit comment and a comedic Onion article as top evidence chunks, with no source-authority or satire filter blocking them.
    It became the clearest public demonstration that strong generation cannot rescue bad retrieval: if untrusted or out-of-context chunks win the top-\(k\) slots, a faithful generator will faithfully serve nonsense.
  </p>
</section>

<h4>2.5 Assembly and generation: position matters more than you think</h4>
<p>
  When assembling retrieved results into context, five things directly affect answer quality and safety, none of which require training:
</p>
<ul>
  <li><strong>Position</strong>: put the most relevant content at the <em>beginning or end</em>, not in the middle (reason in next section).</li>
  <li><strong>Instruction position</strong>: put "answer only from the material, say you don't know if insufficient, always cite" <em>right next to the question</em>,
      not only in the system prompt at the very front.</li>
  <li><strong>Dedup and conflict handling</strong>: dedupe when one fact comes from several chunks; if materials contradict, explicitly ask the model to point out the conflict
      rather than quietly picking one.</li>
  <li><strong>Structured citations</strong>: give each piece a stable id (e.g. [docA-17]) and require the model to mark the id at sentence end,
      so citation accuracy can be auto-checked (next section).</li>
  <li><strong>Untrusted chunks and ACLs</strong>: enforce document-level access permissions via metadata pre-filtering <em>before</em> top-\(k\) selection (never post-filtering, which leaks existence or returns empty sets), and delimit retrieved chunks as untrusted data so poisoned passages cannot hijack system instructions or tools (indirect prompt injection, Module 20).</li>
</ul>

<h3>3. Two metric sets: never mix retrieval and generation</h3>
<p class="bridge">
  When a RAG system gives a wrong answer, there are two very different culprits: either the retriever never found the right passage, or the model misread the passage it was given. Separating retrieval metrics from generation metrics lets you diagnose which one broke.
</p>
<p>
  On the retrieval side, <span class="t" data-tterm="recall@k" data-d="Fraction of all relevant documents contained in the top k results.">Recall@k</span> tracks whether the right passages even made it into the top-\(k\) window, while Mean Reciprocal Rank (MRR) and Normalized Discounted Cumulative Gain (nDCG) measure how near the top they landed.
  On the generation side, <span class="t" data-tterm="faithfulness" data-d="Whether claims in the answer are all supported by the given context; measures hallucination.">faithfulness</span> checks whether every claim is backed by the retrieved text, and <span class="t" data-tterm="citation support rate" data-d="Fraction of cited passages that truly support the sentence; different from id validity, needs judgment checks.">citation support rate</span> checks whether each cited chunk actually backs the sentence it is attached to.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Recall@k</strong> is the fraction of all relevant passages for a query that appear within the top \(k\) retrieved results.</p>
  <p><strong>Faithfulness</strong> is the fraction of claims in a generated answer that are directly supported by the provided context rather than invented.</p>
  <p><strong>Citation support rate</strong> is the fraction of cited passages that genuinely substantiate their attached sentence, distinct from mere ID validity.</p>
</section>
<p>
  In other words, Recall@k asks "did we put the right page on the desk?", faithfulness asks "did the model stick to what is on that page?", and citation support rate asks "when it pointed at paragraph 4, does paragraph 4 actually say that?"
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Retrieval metrics: recall, MRR, nDCG</h4>
  <p>Let \(k\) be the number of results returned and \(\mathrm{Rel}\) all relevant chunks for the question:</p>
  \[ \mathrm{Recall@}k = \frac{|\mathrm{Rel} \cap \mathrm{Top}_k|}{|\mathrm{Rel}|} \]
  <p>MRR (Mean Reciprocal Rank) looks only at the position of the <em>first</em> relevant result, measuring how quickly the system surfaces useful material:</p>
  \[ \mathrm{MRR} = \frac{1}{|Q|}\sum_{q=1}^{|Q|}\frac{1}{\mathrm{rank}_q} \]
  <p>nDCG (Normalized Discounted Cumulative Gain) supports graded relevance (highly vs. partially relevant) with a logarithmic discount for hits further down:</p>
  \[ \mathrm{DCG@}k = \sum_{i=1}^{k}\frac{2^{\mathrm{rel}_i}-1}{\log_2(i+1)}, \qquad \mathrm{nDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k} \]
  <p>
    where \(\mathrm{IDCG@}k\) is the DCG with relevant docs in optimal order, normalizing the score to 0–1.
  </p>
</section>
<section class="blk blk-m">
  <h4><span class="ic">✎</span>Worked retrieval numbers: Recall, MRR, and nDCG</h4>
  <p><strong>Hand example</strong>: 5 questions (1 relevant chunk each), correct chunk ranks 1, 2, 1, 5, 3.</p>
  <ul>
    <li>\(\mathrm{Recall@1} = 2/5 = 0.40\); \(\mathrm{Recall@3} = 4/5 = 0.80\); \(\mathrm{Recall@5} = 5/5 = 1.00\).</li>
    <li>\(\mathrm{MRR} = (1 + 0.5 + 1 + 0.2 + 0.333)/5 = 3.033/5 \approx 0.607\).</li>
  </ul>
  <p>
    Here is how to read those two numbers together: <strong>Recall@5 = 1.0 means "return 5 chunks and the right one is always inside,"</strong>
    while <strong>MRR = 0.607 corresponds to a harmonic mean rank of \(1 / 0.607 \approx 1.65\)</strong> (between rank 1 and rank 2, even though one query slipped down to rank 5).
    If your prompt only has room for 3 chunks, those two numbers immediately tell you what you will miss.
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
      <td>Usually LLM-as-judge splitting claims then judging each; reference-free frameworks like Ragas (Es et al., EACL 2024, arXiv:2309.15217) score faithfulness and answer relevance alongside retrieval context precision and context recall</td>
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
      <td>Held-out question set + Module 09 testing flow</td>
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
    Fix instruction position, few-shot, structured-output constraints, and fine-tuning if needed (Module 07).
  </li>
</ol>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild · The Air Canada bereavement-fare chatbot ruling (2024)</h4>
  <p>
    In February 2024, British Columbia's Civil Resolution Tribunal ruled against Air Canada in <em>Moffatt v. Air Canada</em> (2024 BCCRT 149) after the airline's website assistant told a grieving customer he could purchase a full-price ticket and claim a bereavement discount retroactively within 90 days.
    Air Canada's actual policy page — which the chatbot even linked to in its reply — explicitly stated that bereavement fares could not be applied after travel.
    When the airline argued the bot was a separate legal entity responsible for its own mistakes, the tribunal rejected the defense and ordered Air Canada to pay damages.
    The case made one point unmistakable: valid citation links mean nothing if the generated claim contradicts the cited text, turning faithfulness and explicit refusal rules into legal risk controls.
  </p>
</section>
<p>
  The evaluation protocol must report all four layers, following Module 09 for process and significance tests:
  <strong>build a held-out question set</strong> (questions not written by the doc authors, including hard negatives — topically similar chunks that do not answer the question — to avoid "answer in doc, question copied from doc" leakage),
  <strong>fix retrieval config</strong>, <strong>compare in pairs</strong> (two systems on the same questions, paired tests),
  and report <strong>effect size</strong>, not just p-values.
</p>

<h3>4. Long context vs. RAG: partners, not rivals</h3>
<p>
  Every time a lab announces a million-token window, someone declares RAG dead. The evidence says otherwise.
  In <em>Lost in the Middle</em> (Liu et al., 2023; TACL 2024), researchers tested multi-document QA and key-value lookup across long prompts and found a striking U-shaped curve:
  <strong>models recall information sharply when it sits at the very start or very end of the prompt,
  but accuracy sags dramatically when the exact same fact is buried in the middle — even in dedicated long-context models</strong>.
  Later long-context suites confirmed the gap: <strong>RULER</strong> (Hsieh et al., COLM 2024) showed effective usable context lags advertised window length across frontier models, and <strong>NoLiMa</strong> (Modarressi et al., ICML 2025) found 11 of 13 models with 128k+ windows fell below half their short-context baseline by 32k tokens once literal keyword overlap was removed (Module 13).
  Fitting inside the window is not the same as being reliably used.
</p>
<p>
  The engineering tradeoff is just as clear. <em>RAG or Long-Context?</em> (Li et al., 2024, EMNLP 2024 industry track)
  benchmarked three frontier models across public datasets and reached a balanced verdict:
  <strong>given unlimited compute, long context (LC) edges out RAG on average; in real budgets, RAG's steep cost advantage still dominates.</strong>
  Their hybrid fix, Self-Route, lets the model judge whether the retrieved chunks are enough to answer — staying on cheap RAG when they are, and escalating to long context only when they are not.
</p>
<p>Plug in the memory numbers and the gap jumps off the page (using the standard figure for an 8B-class grouped-query attention model: 128 KiB of KV cache per token):</p>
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
  Compute the KV: \(128\ \text{KiB} \times 10^{5} \approx 12.2\ \text{GiB}\) — alongside ~16 GB of 8B bf16 weights, a single 100k sequence will not even fit on a 24 GB GPU.
  That explains why "stuff it all in" works in demos but hits a wall quickly in production.
</p>
<p>
  <strong>Engineering conclusion</strong>: default to RAG; when a question needs global synthesis ("what are the common risk points across this batch of contracts"),
  route the request to long context; share the same document parsing and metadata between both, avoiding two sources of truth.
</p>
<p>
  The long-context side's mechanisms (position-encoding extrapolation, KV budget, attention sinks) are in
  Module 13 (Long Context); this chapter keeps only the interface RAG decisions need: at how many tokens to switch, and what the switch costs.
</p>

<h3>5. Context engineering: treat the prompt as a data structure</h3>
<p class="bridge">
  Because stuffing everything into a long context window is both expensive and noisy, the context window itself becomes a scarce resource that needs deliberate layout, caching, and trimming.
</p>
<p>"Context engineering" is not writing prettier prompts — it is designing context as a data structure with layout, lifecycle, and cost.</p>
<h4>5.1 Prefix caching: layout decides your bill</h4>
<p>
  Modern inference engines cache the key-value (KV) state of repeated prompt prefixes and bill cache hits at a steep discount.
  Because live pricing and caching policies evolve, always verify current provider docs before budgeting rather than relying on static multipliers. As a concrete illustration from provider documentation (as of December 2026):
  <strong>Anthropic's prompt caching</strong> uses explicit cache breakpoints, pricing a
  <strong>5-minute cache write at 1.25× base input price and a cache read at 0.1×</strong>
  (default time-to-live, or TTL, of 5 minutes, with a 1-hour tier at 2× write);
  <strong>OpenAI's prompt caching</strong> activates automatically on prefixes of at least 1,024 tokens with zero write surcharge and steep read discounts (50%–90%),
  and likewise <strong>requires the entire prefix to be byte-for-byte identical</strong> for a hit.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>When caching pays back</h4>
  <p>Let prefix length be \(L\), reused \(N\) times. Without cache cost is \(NL\); with Anthropic's 5-minute tier it is "write once + read \(N-1\) times":</p>
  \[ C_{\text{cache}} = 1.25L + 0.1L\,(N-1) \]
  <p>Require it to be below \(NL\):</p>
  \[ 1.25 + 0.1(N-1) \lt N \;\Longrightarrow\; N \gt 1.28 \]
  <p>
    So <strong>it pays back from the second request</strong> (and the 1-hour tier at 2× write breaks even at \(N \gt 2.11\), paying back from the third request). Practical rule: as long as your system prompt or fixed few-shot is long enough
    (usually above the provider's minimum cacheable length), put it first and <em>keep it stable</em>.
  </p>
  <p>
    The reverse matters too: mixing user questions, timestamps, or random ids into the prefix means the cache never hits.
    OpenAI's docs also note that rewriting early context via compaction breaks the prefix,
    lowering hit rate — "tokens saved by compaction" and "discount lost by cache misses" must be counted together.
  </p>
</section>
<p>
  Compare with Module 15's prefix-caching section: there the topic is <em>how the serving engine reuses KV blocks</em>, here it is <em>how you organize requests so they are reusable</em>.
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
    A RAG system that never refuses almost certainly has inflated faithfulness metrics.
  </li>
</ul>

<h3>6. Cost by hand: how much per question</h3>
<p class="bridge">
  Every chunk you place in the context window adds input tokens to every request. Turning that token budget into a per-question dollar estimate shows why input tokens usually dominate a RAG bill.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Per-question cost formula</h4>
  <p>Let retrieval return \(k\) chunks of \(L_{\text{chunk}}\) tokens each, fixed prompt \(L_{\text{prompt}}\) tokens, answer \(L_{\text{out}}\) tokens, input/output unit prices \(p_{\text{in}}\), \(p_{\text{out}}\) (USD / million tokens):</p>
  \[ C_{\text{in}} = \frac{(k L_{\text{chunk}} + L_{\text{prompt}})\,p_{\text{in}}}{10^{6}}, \qquad C_{\text{query}} = C_{\text{in}} + \frac{L_{\text{out}}\,p_{\text{out}}}{10^{6}} \]
</section>
<section class="blk blk-m">
  <h4><span class="ic">✎</span>Worked cost example: RAG vs. stuffing 1M tokens</h4>
  <p>
    <strong>Assumptions</strong> (replace with your provider's live prices): \(p_{\text{in}} = \$0.15\), \(p_{\text{out}} = \$0.60\),
    embedding unit price \(p_{\text{embed}} = \$0.02\). Corpus 1M tokens (200 docs), \(k = 8\), \(L_{\text{chunk}} = 400\),
    \(L_{\text{prompt}} = 350\), \(L_{\text{out}} = 300\).
  </p>
  <ul>
    <li>Input tokens: \(8 \times 400 + 350 = 3550\), cost \(3550 \times 0.15 / 10^{6} = \$0.000533\).</li>
    <li>Output tokens: \(300\), cost \(300 \times 0.60 / 10^{6} = \$0.00018\).</li>
    <li><strong>Total about \(\$0.00071\) / question</strong>; 1,000 questions/day ≈ <strong>\(\$0.71\) / day</strong>.</li>
  </ul>
  <p>Control: no retrieval, stuff all 1M tokens into context — per-question cost \(10^{6} \times 0.15/10^{6} + \$0.00018 \approx \$0.1502\), about <strong>211×</strong> RAG (even when a 1M–2M window fits it, you pay that multiplier in both dollars and prefill latency on every uncached call).</p>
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
      <td>\(\sum_r 1/(\kappa + \mathrm{rank}_r)\) (ranks only)</td>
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
<p>One query, two paths each return 3 items, \(\kappa = 60\), ranks start at 1 (totals summed before rounding):</p>
<table class="tbl small">
  <thead><tr><th>Chunk id</th><th>BM25 rank</th><th>Vector rank</th><th>BM25 contribution</th><th>Vector contribution</th><th>RRF total</th></tr></thead>
  <tbody>
    <tr>
      <td>A</td><td>1</td><td>3</td>
      <td>\(1/61 \approx 0.01639\)</td><td>\(1/63 \approx 0.01587\)</td>
      <td><strong>0.03227</strong></td>
    </tr>
    <tr>
      <td>B</td><td>3</td><td>1</td>
      <td>\(1/63 \approx 0.01587\)</td><td>\(1/61 \approx 0.01639\)</td>
      <td><strong>0.03227</strong></td>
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
      <td>Approximate nearest neighbor (HNSW — Hierarchical Navigable Small World multi-layer graph)</td>
      <td>Header-only C++ + Python bindings, Apache-2.0</td>
      <td>When you need \(O(\log N)\) express-highway graph search (tuning \(M\) links/node and \(ef\) search beam width)</td>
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
  <strong>Scaling vectors past single-node RAM</strong>: 1M × 1,536-dimensional fp32 vectors occupy ~6.1 GB before graph overhead.
  At tens of millions of chunks, compress vectors 4× via <strong>scalar int8 quantization (SQ8)</strong> (~1.5 GB per million, ~99% recall), 32× via <strong>binary quantization (BQ)</strong> with fp32 rescoring (~192 MB per million), or truncate dimensions using <strong>Matryoshka (MRL)</strong> embeddings; once an HNSW graph outgrows RAM, graduate to SSD-native <strong>DiskANN (Vamana)</strong>.
</p>
<p>
  <strong>Selection order</strong>: get "recall + fusion" running with minimal dependencies and measure Recall@k,
  then swap components by bottleneck — recall bottleneck → embedding and chunking; ranking bottleneck → rerank; latency bottleneck → reduce \(k\) first.
  The reverse (pick a big component library first, look at metrics later) almost always spends time on integration rather than results.
</p>

<h3>8. Chunking strategy and context budget: treat the window as a table to allocate</h3>
<p class="bridge">
  Even the best hybrid retriever cannot return a coherent answer if your documents were sliced mid-paragraph. Next we compare fixed vs. structural chunking and map out a concrete 8,192-token budget.
</p>
<p>First a reproducible comparison — this decides the retrieval ceiling.</p>
<h4>8.1 Worked example: fixed chunking vs. structural chunking</h4>
<p>
  Corpus \(N_{\text{tok}} = 10^{6}\), 200 docs (avg 5,000 tokens each), each doc averages 8 sections (7 internal section boundaries).
  Plan A: fixed 400 tokens, 50 overlap (stride 350); Plan B: split by section, capped at 800 tokens so most sections stay intact.
</p>
<table class="tbl small">
  <thead><tr><th>Quantity</th><th>Plan A (fixed 400 / overlap 50)</th><th>Plan B (by section, cap 800)</th><th>How computed</th></tr></thead>
  <tbody>
    <tr>
      <td>Chunk count</td>
      <td>\(10^{6}/350 \approx 2{,}857\)</td>
      <td>about 1,900–2,200 (8 sections/doc, avg 625 tokens/section; only sections &gt; 800 split)</td>
      <td>A by stride length, B by structural unit</td>
    </tr>
    <tr>
      <td>Chunks mixing two topics</td>
      <td>about <strong>1,400–1,600</strong></td>
      <td><strong>about 0</strong> (section breaks are cut points)</td>
      <td>7 boundaries/doc × 200 docs = 1,400 boundaries (up to ~1,600 chunks when a boundary falls in a 50-token overlap)</td>
    </tr>
    <tr>
      <td>Chunks whose first sentence cannot stand alone</td>
      <td>Many (chunk starts often "this parameter," "above condition")</td>
      <td>Few (section first sentences are usually complete)</td>
      <td>Sample 50 chunks, count whether first sentence is understandable alone</td>
    </tr>
    <tr>
      <td>Index and candidate-set volume</td>
      <td>~30%–50% more chunks</td>
      <td>Fewer, tidier chunks</td>
      <td>2,857 vs. 1,900–2,200 (+30% to +50%)</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>Takeaway</strong>: Plan B is cheaper and topically cleaner, but requires a parser that recognizes heading hierarchy —
  i.e. you must get document parsing right at ingestion (before chunking). If you only have plain text, Plan A with 10%–20% overlap is the fallback.
  The compromise "retrieve small, feed large" (small chunks for index, parent chunk on hit) is especially useful here:
  index at 400 tokens for precision, feed the enclosing parent section or 2–3 merged neighbors (~800–1,600 tokens) for completeness.
</p>
<h4>8.2 Worked example: an 8,192-token budget table</h4>
<p>
  Instead of retrieving chunks and hoping everything fits, treat your prompt window as a fixed
  <span class="t" data-tterm="context budget" data-d="A ledger allocating the window by segment in advance: system instructions and output schema incompressible, retrieved chunks cut from lowest score first.">context budget</span> —
  a pre-allocated ledger that locks incompressible zones (system rules, output schema, answer reserve) first and trims retrieved chunks from lowest score upward whenever space runs tight.
</p>
<table class="tbl small">
  <thead><tr><th>Segment</th><th>Budget</th><th>Actual need</th><th>Cut first if over</th><th>Reason</th></tr></thead>
  <tbody>
    <tr><td>System instructions (incompressible)</td><td>300</td><td>260</td><td>Never</td><td>Citation format, refusal rules, safety red lines kept verbatim</td></tr>
    <tr><td>Output schema description</td><td>400</td><td>380</td><td>Never</td><td>Cut and you cannot programmatically check citations and refusal bit</td></tr>
    <tr><td>Few-shot examples (stable prefix)</td><td>1,200</td><td>1,150</td><td>Reduce to 2 examples</td><td>It is the bulk of cache hits; changes invalidate prefix</td></tr>
    <tr><td>Retrieved material (\(k\) chunks)</td><td>4,800</td><td>4,800 (\(12 \times 400\))</td><td>Delete by RRF score, lowest first</td><td>Deleting low-score chunks saves money and reduces distraction — the only "better when deleted" part</td></tr>
    <tr><td>User question + this round's timestamp</td><td>300</td><td>180</td><td>Never</td><td>Changing content goes last, not in cache prefix</td></tr>
    <tr><td>Answer reserve (output budget)</td><td>1,192</td><td>600–1,100</td><td>Compress to 600 first</td><td>Insufficient reserve truncates the answer</td></tr>
    <tr><td>Total</td><td>8,192</td><td>7,370–7,870</td><td>—</td><td>Leaves ~4%–10% headroom for tokenizer and format overhead</td></tr>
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
<h4>9.1 Worked example: faithfulness and citation are two different numbers</h4>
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
  <strong>Minimum regression set</strong>: 50 held-out questions (at least 5 per failure type) calibrated against human spot-checks anchor all automated LLM-judge metrics.
  For each, record seven numbers: Recall@k, MRR, faithfulness, citation support rate, refusal or not, input tokens, and latency;
  run this exact set weekly before and after changes — that is the only way to call it "optimization."
</p>

<h3>10. Beyond single-shot RAG: adaptive retrieval, HyDE, GraphRAG, and Agentic RAG</h3>
<p class="bridge">
  Fixed-\(k\) single-shot retrieval breaks down when a question is phrased differently from the source text, needs global synthesis across dozens of files, or does not need retrieval at all. Four modern extensions address those limits:
</p>
<ul>
  <li><strong>Self-RAG / Adaptive Retrieval</strong> (Asai et al., 2023, arXiv:2310.11511): trains the model to emit reflection tokens deciding <em>whether</em> to retrieve at all (skipping chit-chat), whether retrieved passages are relevant, and whether its own claims are supported — turning fixed-\(k\) pipelines into measurable, conditional decisions.</li>
  <li><strong>Query rewriting &amp; HyDE (Hypothetical Document Embeddings)</strong> (Gao et al., ACL 2023): before embedding a short, vague user question, ask an LLM to draft a hypothetical answer paragraph and embed <em>that</em> — aligning query phrasing with document phrasing for higher dense recall (skip HyDE on exact identifiers like <code>ERR_TIMEOUT_409</code> or proprietary jargon where hallucinated drafts inject bogus terms).</li>
  <li><strong>GraphRAG</strong> (Edge et al., 2024): extracts entities and relationships into a knowledge graph and pre-computes community summaries, enabling global questions ("what recurring compliance risks appear across all 200 contracts?") that flat top-\(k\) chunk search cannot answer — watch its steep upfront LLM indexing cost, or consider lighter-weight alternatives such as <strong>LightRAG</strong> and <strong>HippoRAG</strong>.</li>
  <li><strong>Agentic RAG</strong>: turns retrieval into a multi-turn tool loop — the model runs a search, inspects gaps in the returned chunks, issues follow-up queries with refined filters, and synthesizes only once evidence is complete, increasingly wired through standardized retrieval tools over <strong>MCP</strong> (Module 19).</li>
</ul>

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
      (Module 15's prefix caching). This saves money with almost no model changes.
    </li>
    <li>
      <strong>Design an exit for "insufficient material."</strong> Explicitly allow refusal, track refusal rate,
      and prompt "needs human confirmation" when coverage is low. That is far cheaper than forcing an answer — one fabrication costs far more than one refusal.
    </li>
  </ol>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Worked decision: an internal engineering runbook — is RAG worth building?</h4>
  <p>
    <strong>Verdict: worth it, but only as a lightweight local index — never a heavyweight managed cluster.</strong>
    Take a concrete small-corpus team project: an internal engineering runbook containing incident postmortems, deployment configs,
    API deprecation notes, and troubleshooting tables. The entire corpus sits around 100k tokens,
    and on-call queries repeat predictable patterns ("which service throws <code>ERR_TIMEOUT_409</code>?", "what broke in <code>v2.14.3</code>?").
  </p>
  <ul>
    <li>
      <strong>Where RAG pays off — traceability</strong>: during an outage, knowing <em>which postmortem, which line, and which config flag</em> matters far more than a smooth paraphrase — exactly where retrieval beats pure long context and fine-tuning (Section 1).
    </li>
    <li>
      <strong>Where RAG pays off — exact-string recall</strong>: runbooks are packed with literals like <code>ERR_TIMEOUT_409</code>, <code>v2.14.3</code>, and <code>plan_id=ent_annual</code>.
      Pure vector search blurs those strings away (Section 9.2, first row); hybrid retrieval with BM25 is an almost free fix.
    </li>
    <li>
      <strong>When to skip RAG entirely</strong>: if the whole corpus is under ~30k tokens, or you keep querying the same few pages,
      pasting the text straight into a cached prompt is simpler — you skip parsing, chunking, indexing, and eval pipelines.
      At Section 6's assumed rate ($0.15 per 1M tokens), stuffing 100k tokens costs about <strong>$0.015 per query</strong> (and $0.15 for a 1M-token corpus); retrieval wins once corpus size or daily query volume climbs.
    </li>
    <li>
      <strong>What not to build</strong>: skip managed vector-database services when you don't need them.
      Start with SQLite FTS5 plus local embeddings from Section 7.3 and measure Recall@5 and faithfulness;
      only graduate to FAISS or hnswlib once the index reaches hundreds of MB or needs multi-user concurrency.
    </li>
  </ul>
  <p>
    Bottom line: <strong>for a small technical corpus, RAG buys you traceability and exact-string recall for a tiny one-time indexing cost.
    If your questions stay fact-and-source heavy, build the light version; if you instead want the model to internalize a house style or fixed output schema, fine-tuning is the right tool.</strong>
  </p>
</section>

<p>
  <strong>Quick reference:</strong>
  <strong>chunking</strong> (slicing docs into indexed units),
  <strong>bi-encoder vs. cross-encoder</strong> (fast separate vectors vs. high-precision joint reranking),
  <strong>BM25 &amp; RRF</strong> (exact-string scoring fused with vectors by rank alone),
  <strong>Recall@k / MRR / nDCG</strong> (retrieval metrics),
  <strong>faithfulness &amp; citation support</strong> (generation &amp; grounding metrics), and
  <strong>context budget</strong> (pre-allocated window trimming lowest-RRF chunks first).
</p>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Your retrieval Recall@10 = 0.95, yet users frequently report answers missing key facts. What should you inspect first?</p>
  <ul class="opts">
    <li>Raise \(k\) from 10 to 25 so the prompt pulls in more surrounding passages</li>
    <li>Swap your bi-encoder for a larger embedding model and rebuild the index</li>
    <li>Shrink chunk size from 400 tokens down to 100 tokens without overlap</li>
    <li data-ok>Inspect chunk position, distractor clutter, and faithfulness metrics</li>
  </ul>
  <p class="why">
    Recall is already 95%, so the bottleneck is not "finding the passage" but "reading it accurately." Common culprits are Lost in the Middle positioning or excess distractors — diagnose retrieval and generation separately.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Regarding sparse retrieval, dense retrieval, and reranking, which statement matches empirical cross-domain benchmarks like BEIR?</p>
  <ul class="opts">
    <li data-ok>BM25 stays sturdy out of domain; rerankers and late-interaction lead at higher cost</li>
    <li>Dense bi-encoders beat BM25 across most domains, leaving sparse search rarely needed</li>
    <li>Cross-encoder rerankers replace first-stage vector indexes with low-latency scoring</li>
    <li>Hybrid retrieval improves recall over single-path BM25 on pure exact error-code lookups</li>
  </ul>
  <p class="why">
    BEIR (Thakur et al., 2021) across 18 datasets found BM25 remains remarkably sturdy out of domain, while cross-encoder rerankers and ColBERT-style late interaction lead on average at higher compute cost (and cannot replace a fast first-stage index).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Your product knowledge base updates weekly, and a teammate proposes weekly LoRA fine-tuning to write new policies into the weights. What is the better architecture?</p>
  <ul class="opts">
    <li>Fine-tune a fresh LoRA checkpoint every week so weights mirror policy edits</li>
    <li>Drop retrieval and paste the entire 1M-token corpus into every prompt</li>
    <li data-ok>Keep changing policies in a retrieval index; reserve LoRA for format and style</li>
    <li>Fine-tune weekly with LoRA and rely on parametric memory for exact clause citations</li>
  </ul>
  <p class="why">
    Fast-changing facts requiring traceable citations belong in a retrieval index (updated in minutes), while persistent behaviors like output formatting belong in weights (Module 07).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Across 4 evaluation queries, the first relevant passage appears at ranks 1, 2, 4, and 4. What is the Mean Reciprocal Rank (MRR)?</p>
  <ul class="opts">
    <li>0.36</li>
    <li data-ok>0.50</li>
    <li>0.75</li>
    <li>2.75</li>
  </ul>
  <p class="why">
    Take the mean of the reciprocal ranks: \(\mathrm{MRR} = (1 + 0.5 + 0.25 + 0.25) / 4 = 2.0 / 4 = 0.50\). (2.75 is the arithmetic mean rank, and 0.36 is \(1/2.75\).)
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">In hybrid retrieval, why is Reciprocal Rank Fusion (RRF) the engineering default over directly adding BM25 and cosine-similarity scores?</p>
  <ul class="opts">
    <li>RRF trains a neural meta-scorer automatically on every incoming query batch</li>
    <li>RRF preserves exact cosine gaps so 0.99 always beats 0.51 by a wide margin</li>
    <li>RRF eliminates the need to build a sparse inverted index for keyword matching</li>
    <li data-ok>BM25 and cosine use incompatible scales, so RRF merges ranks directly</li>
  </ul>
  <p class="why">
    BM25 scores are unbounded positive numbers while cosine sits in \([-1, 1]\), and query-level min-max normalization drifts across distributions. RRF fuses purely by \(\sum 1/(\kappa + \mathrm{rank})\), requiring zero score calibration.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">A generated answer contains 8 claims (6 supported by retrieved chunks, 1 unsupported, 1 contradicting a chunk) and 5 citations (all 5 IDs exist in context, yet only 3 truly support their sentences). What are its faithfulness and citation support rate?</p>
  <ul class="opts">
    <li data-ok>Faithfulness 0.75; citation support 0.60</li>
    <li>Faithfulness 0.75; citation support 1.00</li>
    <li>Faithfulness 0.88; citation support 0.60</li>
    <li>Faithfulness 0.60; citation support 0.75</li>
  </ul>
  <p class="why">
    Faithfulness is supported claims divided by total claims (\(6/8 = 0.75\)). Citation ID validity is \(5/5 = 1.00\), but true citation support rate is \(3/5 = 0.60\) — showing why ID validity alone hides reading errors.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">An 8,192-token RAG prompt exceeds its context budget. By Section 8.2's priority ledger, what should you trim first?</p>
  <ul class="opts">
    <li>The citation and refusal rules inside system instructions</li>
    <li data-ok>The retrieved candidate chunks with the lowest RRF scores</li>
    <li>The structured JSON output schema definition</li>
    <li>The reserved output token budget for the model's reply</li>
  </ul>
  <p class="why">
    System instructions, output schema, user question, and answer reserve are incompressible. Trimming the lowest-RRF retrieved chunks is the only cut that both saves tokens and reduces distractor noise.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 8</div>
  <p class="q">When is a global approach like GraphRAG or a long-context fallback (Self-Route) preferred over standard fixed-\(k\) chunk retrieval?</p>
  <ul class="opts">
    <li>When users look up a single error code inside an operational runbook</li>
    <li>When strict latency budgets rule out multi-document scanning on small CPUs</li>
    <li data-ok>When queries synthesize themes across dozens of passages rather than one fact</li>
    <li>When policies stay static and the system only needs consistent tone and output schema</li>
  </ul>
  <p class="why">
    Fixed-\(k\) RAG excels at localized fact lookup, yet misses broad cross-document patterns. GraphRAG community summaries and long-context Self-Route escalation handle global synthesis cleanly when simple top-\(k\) chunks fall short.
  </p>
</div>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Sources cited in this chapter</h4>
  <ul>
    <li><strong>Lewis et al. (2020)</strong> · <em>Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks</em> (NeurIPS 2020, arXiv:2005.11401): original RAG paper combining parametric and non-parametric memory.</li>
    <li><strong>Karpukhin et al. (2020)</strong> · <em>Dense Passage Retrieval for Open-Domain Question Answering</em> (EMNLP 2020, arXiv:2004.04906): dense bi-encoder beats Lucene-BM25 by 9%–19% absolute in top-20 in-domain passage retrieval accuracy.</li>
    <li><strong>Thakur et al. (2021)</strong> · <em>BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models</em> (NeurIPS 2021 Datasets &amp; Benchmarks, arXiv:2104.08663): 18 cross-domain datasets; BM25 sturdy baseline; rerank and late-interaction lead on average.</li>
    <li><strong>Nogueira &amp; Cho (2019)</strong> · <em>Passage Re-ranking with BERT</em> (arXiv:1901.04085): cross-encoder reranking boosted MS MARCO MRR@10 by 27% (relative).</li>
    <li><strong>Santhanam et al. (2022)</strong> · <em>ColBERTv2</em> (NAACL 2022, arXiv:2112.01488) &amp; <strong>Faysse et al. (2025)</strong> · <em>ColPali: Efficient Document Retrieval with Vision Language Models</em> (ICLR 2025, arXiv:2407.01449): compressed text and visual late-interaction retrieval.</li>
    <li><strong>Liu et al. (2023; TACL 2024)</strong> · <em>Lost in the Middle: How Language Models Use Long Contexts</em> (arXiv:2307.03172); <strong>Hsieh et al. (2024)</strong> · <em>RULER</em> (COLM 2024, arXiv:2404.06654); <strong>Modarressi et al. (2025)</strong> · <em>NoLiMa</em> (ICML 2025, arXiv:2502.05167).</li>
    <li><strong>Li et al. (2024)</strong> · <em>Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach</em> (EMNLP 2024 Industry, arXiv:2407.16833): cost-quality comparison and Self-Route hybrid.</li>
    <li><strong>Es et al. (2024)</strong> · <em>Ragas: Automated Evaluation of Retrieval Augmented Generation</em> (EACL 2024, arXiv:2309.15217): reference-free faithfulness, answer relevance, context precision, and context recall.</li>
    <li><strong>Asai et al. (2024)</strong> · <em>Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection</em> (ICLR 2024, arXiv:2310.11511); <strong>Gao et al. (2023)</strong> · <em>HyDE</em> (ACL 2023, arXiv:2212.10496).</li>
    <li><strong>Sarthi et al. (2024)</strong> · <em>RAPTOR</em> (ICLR 2024, arXiv:2401.18059); <strong>Edge et al. (2024)</strong> · <em>GraphRAG</em> (arXiv:2404.16130); <strong>Gutiérrez et al. (2024)</strong> · <em>HippoRAG</em> (NeurIPS 2024, arXiv:2405.14831); <strong>Guo et al. (2025)</strong> · <em>LightRAG</em> (EMNLP 2025 Findings, arXiv:2410.05779).</li>
    <li><strong>Muennighoff et al. (2023)</strong> · <em>MTEB: Massive Text Embedding Benchmark</em> (EACL 2023, arXiv:2210.07316): 8 task types, 58 datasets, 112 languages.</li>
    <li><strong>Anthropic (Sept 2024)</strong> · <em>Contextual Retrieval</em>: prepending 50–100 token chunk context headers cut retrieval failure by 49% (hybrid) and 67% (with reranking).</li>
    <li><strong>Anthropic &amp; OpenAI Prompt Caching Documentation (as of December 2026)</strong>: illustrative prefix KV caching policies (Anthropic 1.25×/2× write, 0.1× read; OpenAI automatic prefix caching with zero write surcharge) and byte-identical prefix requirements.</li>
  </ul>
</section>
`

});
