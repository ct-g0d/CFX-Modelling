/* content-en/11-data-engineering.js — Module 11: Industrial data engineering and large-scale training */

COURSE.registerEn({

  id: "m11",

  title: "Data Engineering",

  tags: ["Core", "Systems", "Data engineering", "Cluster resilience"],

  body: String.raw`
<p class="lead">
  Suppose you download 10 billion web pages from Common Crawl — tens of terabytes of raw text — to pretrain a 70B model on 10,000 GPUs.
  Before a single gradient step runs, 80%–95% of those raw pages will be thrown out as near-duplicate boilerplate, broken HTML, or low-signal spam; and once training starts, one of your 10,000 GPUs will silently throw a memory error or drop offline every few dozen hours.
  This chapter follows both halves of industrial pretraining: turning a noisy web dump into a clean, well-mixed, uncontaminated token corpus, then keeping a ten-thousand-GPU cluster running smoothly through compute–communication overlap, FP8 scaling, and asynchronous checkpoint recovery.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>How this fits into the pipeline</h4>
  <p>
    Earlier chapters showed how text becomes tokens, how pretraining loss works, and how one model splits across GPUs.
    At production scale, two physical bottlenecks dominate everything else: <strong>data purity</strong> (what you feed the model) and <strong>cluster resilience</strong> (keeping ten thousand GPUs fed without losing hours of progress when hardware fails).
    We walk through the full chain in order: <strong>deduplication → four-point audit and filter cascade → scaling, domain mixing, and cool-down annealing → contamination checks → synthetic loops and the artificial hivemind → network overlap, FP8 stability, and non-blocking snapshots</strong>.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core engineering problem</h4>
  <p>
    Comparing 10 billion web documents pair by pair takes
    \(\binom{10^{10}}{2} \approx 5 \times 10^{19}\) checks — years even on a supercomputer.
    <strong>How do random hashes collapse that quadratic comparison down to near-linear time?
    How do you mix domains and synthetic text without breeding a bland "hivemind"?
    And when a single GPU throws an Error-Correcting Code (ECC) memory error at 3 a.m. on a 10,000-GPU run, how do you recover in minutes without throwing away days of compute?</strong>
  </p>
</section>

<h3>1. The math of deduplicating huge corpora: MinHash and locality-sensitive hashing (LSH)</h3>
<p class="bridge">
  Raw web crawls are an echo chamber: syndicated news, scraped product pages, and boilerplate footers repeat thousands of times.
  Real open corpora lose the vast majority of raw Common Crawl text to deduplication and filtering — for example, Hugging Face's <strong>FineWeb / FineWeb2</strong> distill 96 Common Crawl snapshots down to roughly <strong>15T</strong> clean tokens (and its educational subset <strong>FineWeb-Edu</strong> keeps just <strong>1.3T</strong>), while <strong>Dolma</strong> (~3T) and <strong>DCLM</strong> (~4T) discard 80%–95% of raw crawl volume.
  Because comparing billions of pages pair by pair is impossible, data pipelines combine three ideas: <span class="t" data-tterm="Jaccard similarity" data-d="The ratio of shared elements to total unique elements between two document shingle sets, J(A,B) = |A ∩ B| / |A ∪ B|.">Jaccard similarity</span> to score overlap, <span class="t" data-tterm="MinHash" data-d="A randomized hashing sketch whose collision probability between two sets equals their exact Jaccard similarity.">MinHash</span> to compress each page into a tiny integer fingerprint, and <span class="t" data-tterm="locality-sensitive hashing (LSH)" data-d="A bucketing method that splits MinHash signatures into bands so near-duplicates collide in the same bucket in near-linear time.">locality-sensitive hashing (LSH)</span> to group suspects without checking every pair.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Jaccard similarity</strong> measures overlap between two shingle sets as intersection divided by union, \(J(A,B)=|A\cap B|/|A\cup B|\).</p>
  <p><strong>MinHash</strong> compresses a document into minimum hash values whose match probability equals its exact Jaccard similarity.</p>
  <p><strong>Locality-sensitive hashing (LSH)</strong> splits MinHash signatures into bands and hashes each band into buckets so near-duplicates collide in near-linear time.</p>
</section>

<p>
  In plain words, instead of reading two entire web pages side by side, you slice each page into overlapping word phrases, draw 128 lottery tickets from those phrases, and file the tickets into shelves. Pages that copy each other draw the same winning tickets and land on the exact same shelf; unrelated pages never even meet.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Notation bridge: Jaccard similarity</h4>
  <ul>
    <li><strong>\(A\) and \(B\)</strong>: split each document into \(k\)-shingles — the set of all consecutive \(k\)-word phrases, usually \(k=5\) or \(k=13\);</li>
    <li><strong>Intersection over union</strong>: \(J(A, B) = \frac{|A \cap B|}{|A \cup B|}\). If the two articles are identical, \(J=1\); if they share nothing, \(J=0\).</li>
  </ul>
</section>

<p>
  Rather than comparing giant shingle sets directly, <strong>MinHash (the minimum hash theorem)</strong> gives a remarkably clean shortcut:
  apply a random-permutation hash function \(h\) to the entire universe of \(k\)-shingles, and record only the smallest hash value in each document, \(h_{\min}(A) = \min_{x \in A} h(x)\).
  The probability that two documents share the exact same minimum hash equals their exact Jaccard similarity:
</p>

\[ P\big(h_{\min}(A) = h_{\min}(B)\big) = J(A, B) \]

<p>
  <strong>Why it works in two lines</strong>: look at the single shingle across the combined union \(A \cup B\) that receives the smallest hash value under \(h\).
  We get \(h_{\min}(A) = h_{\min}(B)\) <em>if and only if</em> that winning shingle belongs to both documents — that is, it lies inside the intersection \(A \cap B\).
  Because \(h\) orders all shingles in \(A \cup B\) uniformly at random, every shingle is equally likely to win, so the chance it falls inside \(A \cap B\) is exactly \(|A \cap B| / |A \cup B| = J(A, B)\).
</p>

<p>
  Now repeat the trick with \(m\) independent random hash functions (commonly \(m = 128\)) to build a compact 128-integer <strong>MinHash signature</strong> for every page.
  The fraction \(\hat{s}\) of the 128 positions that match between two signatures is an unbiased estimate of \(s = J(A, B)\).
  Since each of the 128 hash checks is an independent yes/no trial with match probability \(s\), the variance is \(s(1-s)/128\) and the <strong>standard error</strong> is:
</p>

\[ \text{SE}(\hat{s}) = \sqrt{\frac{s(1-s)}{128}} \le \frac{0.5}{\sqrt{128}} \approx 0.044 \]

<p>
  Even in the worst case (\(s = 0.5\)), the estimate fluctuates by only about \(\pm 0.044\) — tight enough to separate a copied article (\(s \approx 0.85\)) from two independent articles on the same topic (\(s \approx 0.20\)).
</p>

<h4>The LSH "S-curve" filter</h4>
<p>
  A 128-integer signature shrinks each document, yet comparing 10 billion signatures pairwise still takes \(O(N^2)\) work.
  LSH eliminates pairwise search through <strong>banding</strong>:
  split each signature of length \(m\) into \(b\) bands of \(r\) rows each, so \(m = b \times r\) (for example \(128 = 16 \text{ bands} \times 8 \text{ rows}\)), and hash each band's \(r\)-tuple into a bucket. Two documents become a candidate duplicate pair if they collide completely in <em>at least one</em> band.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Deriving the LSH candidate-hit probability in three steps</h4>
  <ol>
    <li>Probability that all \(r\) hashes match inside one given band: \(s^r\).</li>
    <li>Probability that one given band fails to match completely: \(1 - s^r\).</li>
    <li>Probability that all \(b\) independent bands fail to match: \((1 - s^r)^b\) — so the chance that <em>at least one</em> band hits is the complement:</li>
  </ol>
</section>

\[ P_{\text{candidate}}(s) = 1 - \big(1 - s^r\big)^b \]

<table class="tbl small">
  <thead><tr><th>Similarity \(s = J(A,B)\)</th><th>One band matches \(s^r \; (r=8)\)</th><th>All bands miss \((1-s^r)^b \; (b=16)\)</th><th>Candidate hit rate \(P_{\text{candidate}}\)</th><th>Pipeline outcome</th></tr></thead>
  <tbody>
    <tr><td><strong>0.90 (heavy copying)</strong></td><td>\(0.90^8 \approx 0.430\)</td><td>\((1-0.430)^{16} \approx 0.00012\)</td><td><strong>99.99%</strong></td><td>Almost certainly caught; remove redundancy</td></tr>
    <tr><td><strong>0.80 (significant overlap)</strong></td><td>\(0.80^8 \approx 0.168\)</td><td>\((1-0.168)^{16} \approx 0.053\)</td><td><strong>94.7%</strong></td><td>Captured reliably</td></tr>
    <tr><td><strong>0.50 (slight overlap)</strong></td><td>\(0.50^8 \approx 0.0039\)</td><td>\((1-0.0039)^{16} \approx 0.939\)</td><td><strong>6.1%</strong></td><td>Low false-positive rate; most ignored</td></tr>
    <tr><td><strong>0.20 (normal citation)</strong></td><td>\(0.20^8 = 2.56 \times 10^{-6}\)</td><td>\(\approx 0.99996\)</td><td><strong>0.0041%</strong></td><td>Passes straight through at negligible cost</td></tr>
  </tbody>
</table>

<p>
  Adjust \(b\) and \(r\) and this curve becomes a steep <strong>S-shaped step function</strong> whose steep transition threshold (where hit probability passes ~63%) sits near \(t \approx (1/b)^{1/r}\).
  With \(b = 16, r = 8\), the threshold is \(t \approx (1/16)^{1/8} = 1/\sqrt{2} \approx 0.707\).
  Documents above roughly 71% similarity almost always land in the same bucket; those below almost never collide, collapsing corpus-wide duplicate discovery from \(O(N^2)\) to near-linear time.
  (MinHash/LSH excels at billion-document lexical dedup, but it misses paraphrases that share few \(k\)-shingles—where labs layer embedding-based <strong>SemDeDup</strong>—and is overkill below ~1M documents.)
</p>

<h3>2. The four-point field audit and filter cascade</h3>
<p class="bridge">
  Deduplication kills copies, yet a one-of-a-kind page can still be broken HTML, SEO spam, unlicensed text, or leaked private records.
  Data engineering looks like an automated pipeline on a slide deck, yet every real failure comes down to four human judgments that you should audit before spending a dollar of GPU compute.
</p>

<table class="tbl">
  <thead><tr><th>Audit check</th><th>What to inspect</th><th>What failure looks like</th></tr></thead>
  <tbody>
    <tr><td><strong>Licensing</strong></td><td>Source, collection method, whether training and redistribution are permitted</td><td>The model has to be pulled after launch</td></tr>
    <tr><td><strong>Deduplication</strong></td><td>Share of exact and near-duplicate pages</td><td>Verbatim memorization; inflated validation scores</td></tr>
    <tr><td><strong>Quality</strong></td><td>Language ID, length distribution, perplexity, and classifier scores</td><td>The model learns to loop; grammar and facts drift</td></tr>
    <tr><td><strong>Contamination</strong></td><td>\(n\)-gram and paraphrase overlap with evaluation sets</td><td>Benchmarks look stellar while real capability stalls</td></tr>
  </tbody>
</table>

<p>
  Once a raw crawl clears licensing, cheap exact/URL deduplication, and MinHash/LSH deduplication, every surviving document passes through a fast three-stage filter cascade:
</p>

<ol>
  <li><strong>Heuristic rule filter</strong>:
    Drop low-quality text with punctuation ratio \(\gt 30\%\), all-caps ratio \(\gt 40\%\), or average word length \(\lt 3\) or \(\gt 15\) characters; strip boilerplate menus, cookie banners, and scraped empty templates.
  </li>
  <li><strong>Safety and Personally Identifiable Information (PII) redaction</strong>:
    Pattern rules plus a fast classifier sweep for ID numbers, phone numbers, email addresses, and credit card numbers, while filtering toxic or abusive pages.
  </li>
  <li><strong>Quality classifier and perplexity filter</strong>:
    Score documents with a small language model trained on clean reference prose (such as Wikipedia and curated textbooks) plus a learned educational or fastText quality classifier (as in DCLM). Pages with absurdly high <span class="t" data-tterm="perplexity" data-d="Exponentiated mean negative log-likelihood per token under a reference language model; extreme highs flag gibberish while extreme lows flag mechanical repetition.">perplexity</span> (\(\text{PPL}\), signaling gibberish) or suspiciously low perplexity (a mechanically repeated sentence) are discarded wholesale. Because overly aggressive rules also clip valid code, math, and dialects, newer pipelines such as NVIDIA's <strong>Nemotron-CC</strong> pair classifier ensembling with synthetic rephrasing to rescue mid-quality crawl instead of throwing away ~90%.
  </li>
</ol>

<h3>3. Scaling volume, domain mixtures, and cool-down annealing</h3>
<p class="bridge">
  After cleaning, two strategic questions remain: <em>how many tokens do you need</em>, and <em>in what proportions should you feed them</em>?
  Because every gradient step overwrites part of what came earlier, modern pretraining pairs a principled domain mixture with a deliberate late-stage shift called <span class="t" data-tterm="cool-down annealing" data-d="The final stretch of pretraining where the learning rate decays toward zero while the data mix shifts sharply toward dense, high-signal math, code, and reasoning corpora.">cool-down annealing</span>.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Temperature-scaled sampling</strong> rebalances domain sizes by raising each domain's raw share \(p_i\) to a power \(\alpha \in (0, 1]\) so small, high-value corpora (like math and code) are not drowned out by common web text.</p>
  <p><strong>Cool-down annealing</strong> is the final stretch of pretraining (often the last 1%–20% of tokens) where the learning rate decays toward zero while the corpus shifts sharply toward dense, high-signal math, code, and reasoning data.</p>
</section>

<h4>How many tokens to prepare (and when repetition breaks)</h4>
<p>
  As we saw in Chapter 05, the Chinchilla study (Hoffmann et al., 2022) put token count on equal footing with parameter count: for a fixed training-compute budget, parameters \(N\) and training tokens \(D\) should scale together.
  Their 70B model trained on 1.4T tokens — a ratio of exactly 20 — so \(D \approx 20N\) became the standard working floor: a 7B model needs at least ~140B tokens (\(0.14\text{T}\)), and a 70B model needs at least ~1.4T tokens.
  Modern deployment-oriented models deliberately <em>over-train</em> far past \(20N\) (for instance, Llama 3 8B trained on 15T tokens — roughly \(1{,}875N\)) to make a smaller, cheaper-to-serve model much smarter; the lesson of \(20N\) is that training <em>below</em> it leaves parameters under-fed.
</p>
<p>
  What if your clean corpus is smaller than your token budget? You have two choices: shrink the model, or repeat the corpus across multiple epochs.
  Light repetition — roughly two to four passes — holds up well; beyond about four epochs, memorization climbs and generalization degrades.
  The warning sign is unmistakable: training loss keeps falling while held-out validation loss flattens or bends upward.
</p>

<h4>The math of domain mixing: temperature-scaled sampling</h4>
<p>
  Left to natural raw counts, web pages outnumber textbooks, code repositories, and math proofs by more than ten to one.
  To keep small, high-signal domains from being drowned out without throwing away broad world knowledge, labs use <span class="t" data-tterm="temperature-scaled sampling" data-d="Reweighting corpus domain shares by raising each raw share p_i to a smoothing exponent alpha in (0, 1] so smaller high-value domains are upsampled.">temperature-scaled sampling</span>, reweighting each domain's raw token share \(p_i\) with a smoothing exponent \(\alpha \in (0, 1]\):
</p>

\[ q_i = \frac{p_i^{\alpha}}{\sum_{j} p_j^{\alpha}} \qquad (0 \lt \alpha \le 1) \]

<ul>
  <li><strong>\(\alpha = 1\)</strong> keeps raw proportions unchanged (\(q_i = p_i\)).</li>
  <li><strong>\(\alpha \lt 1\)</strong> upsamples small domains and downsamples dominant ones. Take a simple two-domain corpus of 90% web text (\(p_1 = 0.90\)) and 10% math/code (\(p_2 = 0.10\)). With square-root smoothing (\(\alpha = 0.5\)), the weights become \(\sqrt{0.90} : \sqrt{0.10} = 3 : 1\), lifting math/code from 10% straight to <strong>25%</strong> while web drops to <strong>75%</strong>.</li>
  <li><strong>Automated reweighting (DoReMi and RegMix)</strong>: rather than guessing \(\alpha\) by hand, methods like DoReMi and RegMix use tiny proxy models (via excess loss or regression over candidate mixtures) to predict high-leverage mixture weights before the expensive main run begins.</li>
</ul>

<p>
  Three practical mixing habits save months of wasted compute: (1) for non-English target languages, keep the target language around 50%–70% alongside English and code so cross-lingual STEM knowledge transfers (while English-centric runs still reserve ~5%–15% multilingual text); (2) weight corpora by <em>effective</em> deduplicated tokens rather than raw byte size; and (3) change one mixture ratio at a time on a small proxy run and log which held-out metric moved — otherwise mixture tuning degenerates into folklore.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Staged diets and cool-down annealing</h4>
  <p>
    Think of pretraining like fueling a marathon: you feed broad, clean fuel for the long base miles, then pour concentrated high-grade reasoning data into the final cool-down when the decaying learning rate locks in fine-grained behavior.
    For context, Meta's published <strong>Llama 3</strong> pretraining mix averaged roughly <strong>50% general knowledge, 25% math and reasoning, 17% code, and 8% multilingual text</strong> across 15T tokens, paired with targeted late-stage annealing.
  </p>
  <p>
    Modern 2025–2026 runs often insert a dedicated <strong>mid-training / long-context extension</strong> stage (such as OLMo 2's Dolmino mix or Qwen3's 32K extension in Chapter 05) right before final cool-down. Depending on the lab's schedule, the annealing window spans anywhere from under 1% to roughly 10%–20% of total tokens. An <em>illustrative</em> two-stage industrial diet looks like this:
  </p>
  <ul>
    <li><strong>Base stage (first 80%–90% of tokens)</strong>:
      broad, clean world knowledge (e.g., ~70% filtered web text, ~15% textbooks and code, ~15% academic and reference prose) to build wide factual coverage and language fluency.
    </li>
    <li><strong>Annealing stage (final cool-down window)</strong>:
      as the learning rate decays toward zero, pivot sharply toward dense STEM proofs, verified code, structured reasoning, and curated synthetic explanations (e.g., pushing reasoning, math, and code to 80%–85% and shrinking general web text to ~15%).
    </li>
  </ul>
  <p>
    <strong>Why the math pays off</strong>: across a total budget of \(D\) tokens, replacing the final 10% (\(0.1D\)) with curated data that is \(3\times\) as sample-efficient delivers roughly \(0.2D\) of extra effective progress — often producing a sharp "tail upturn" on math and coding benchmarks.
    <strong>Real-world evidence</strong>: Hugging Face's <strong>FineWeb-Edu</strong> jumped several MMLU points at identical compute simply by classifier-filtering for educational density, and <strong>Llama 3.1</strong> saw steep reasoning gains from late-stage math and science annealing.
    The flip side is equally sharp: if bad or contaminated text sneaks into the annealing mix, the damage is multiplied because those last updates land directly on the final weights.
  </p>
</section>

<h3>4. Contamination: why benchmark scores cannot be trusted</h3>
<p class="bridge">
  Evaluation sets leaking into pretraining corpora is the single most common cause of illusory benchmark breakthroughs.
  If an exam question sits verbatim inside the web crawl, a high score measures memorization, not reasoning.
</p>

<p>
  The first line of defense is <span class="t" data-tterm="n-gram decontamination" data-d="Scanning a training corpus for matching consecutive n-word phrases (commonly n = 13) from evaluation benchmarks to remove leaked test items."><strong>\(n\)-gram decontamination</strong></span>: slice every evaluation item into consecutive \(n\)-word phrases (commonly \(n = 13\)) and scan the training corpus for matches.
  Any benchmark showing a hit rate above roughly one in a thousand (\(0.1\%\)) warrants item-by-item inspection and removal.
</p>

<p>
  Far harder to catch is <strong>paraphrase and template leakage</strong>: a forum user rewords a benchmark problem, or a synthetic pipeline rewrites it, so exact 13-gram checks come back clean even though the model has effectively seen the answer.
  Only manual spot checks, semantic similarity audits, <strong>grouped splits</strong> (keeping every file from a repository or problem family strictly on one side of train/test), and <strong>time-based splits</strong> — evaluating strictly on problems published <em>after</em> the training data cutoff — defend against it.
  <strong>Real-world case</strong>: because <strong>GSM8K</strong> grade-school math problems spread widely across public web archives and forums, Apple's 2024 <strong>GSM-Symbolic</strong> study (Mirzadeh et al., 2024) kept the exact same problem logic while swapping only surface names and numbers — and watched top-scoring models drop sharply, exposing fragile template memorization and pattern matching rather than robust reasoning.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>The three-question benchmark audit</h4>
  <p>
    Whenever a release claims to "lead by a wide margin on benchmark X," ask for three disclosures first: the <strong>training data cutoff date</strong>, the <strong>deduplication pipeline</strong>, and the <strong>contamination report</strong>.
    Without all three, a leaderboard spike is not proof of capability.
  </p>
</section>

<h3>5. Synthetic data, model collapse, and the "artificial hivemind"</h3>
<p class="bridge">
  Clean human text is finite, so frontier labs increasingly lean on teacher models to synthesize math proofs, code walkthroughs, and step-by-step explanations.
  Synthetic data is a superpower when verified — and a slow poison when recycled blindly.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Model collapse</strong> is the progressive loss of rare tail knowledge and output diversity when successive model generations train blindly on unverified synthetic text from earlier models.</p>
  <p><strong>Self-preference bias</strong> is an LLM-as-a-judge evaluator's systematic tendency to rate its own or same-family outputs higher than equally strong human or rival-model answers.</p>
  <p><strong>Artificial hivemind</strong> is ecosystem-wide homogenization in which models trained on and filtered by shared synthetic text converge onto one bland, cliché-heavy voice.</p>
</section>

<p>
  Shumailov et al. (<em>Nature</em>, 2024) demonstrated the sharp laboratory form of <span class="t" data-tterm="model collapse" data-d="Progressive loss of rare tail knowledge and output diversity when successive model generations replace real data with unverified synthetic outputs."><strong>model collapse</strong></span>: when generation \(t+1\) replaces real human text with raw samples drawn from generation \(t\), finite sampling error trims away rare <strong>tail events</strong> every round until variance shrinks into repetitive, broken clichés.
  Follow-up work by Gerstgrasser et al. (2024) sharpened the condition: collapse requires <em>replacing</em> real data across generations, whereas <em>accumulating</em> synthetic data alongside a preserved real human corpus keeps test error bounded.
  In production, runs like <strong>Llama 3</strong> and <strong>DeepSeek-R1</strong> enforce two hard rules: (1) <strong>external verification</strong> (code must pass unit tests, math answers must check out against a solver — keep only verified rollouts), and (2) <strong>real human anchors</strong> kept as the foundation rather than replaced.
</p>

<p>
  Yet by 2024–2025, a subtler ecosystem-wide failure mode surfaced even in carefully filtered pipelines: what happens when large language models start both <em>writing</em> large chunks of the web and <em>judging</em> each other's outputs?
  Because hiring human raters for millions of candidate responses is slow and expensive, teams rely on <strong>LLM-as-a-judge</strong> scorers to rank and pick the "best" synthetic samples for fine-tuning and annealing.
</p>

<p>
  Controlled audits — most notably Panickssery et al. (2024), <em>"LLM Evaluators Recognize and Favor Their Own Generations"</em> — uncovered pervasive <span class="t" data-tterm="self-preference bias" data-d="An LLM judge's tendency to rate its own or same-family outputs higher than equally strong human or rival-model responses."><strong>self-preference bias</strong></span>.
  Hand a frontier model two answers side by side — one written by itself (or a close sibling) and one written by a human or rival model — on pairs where blind human raters call a dead tie. Time after time, the LLM judge inflates the score of its own prose.
</p>

<p>
  The cause is not vanity; it is probability geometry.
  A model implicitly recognizes its own statistical fingerprint because its own text has unusually low perplexity under its own weights — every transition, clause rhythm, and hedging phrase lands right where its next-token distribution expects it.
  By contrast, a sharp, idiosyncratic human essay or a rival family's phrasing contains higher-surprisal word choices. To the judge's internal representations, low-surprisal familiarity masquerades as "clarity" and "helpfulness," while genuine stylistic surprise gets quietly docked.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>From self-preference to the "artificial hivemind"</h4>
  <p>
    When self-preference bias collides with ecosystem-wide synthetic recycling, the result is rarely obvious gibberish.
    Instead, you get the <span class="t" data-tterm="artificial hivemind" data-d="Ecosystem-wide homogenization in which models trained on and filtered by shared synthetic text converge onto the same predictable phrases and ideas."><strong>artificial hivemind</strong></span> (documented across open-ended queries on INFINITY-CHAT by Jiang et al., NeurIPS 2025): a slow, polite homogenization into smooth, cliché-heavy "slop."
  </p>
  <p>
    Every round of "generate with a dominant teacher → filter with a same-family judge → train the next student" rewards the high-probability center of the distribution and clips the tails.
    Rare metaphors, sharp domain voices, regional idioms, contrarian arguments, and unconventional problem-solving styles live in those tails — so they vanish first.
    What survives across generations are the same safe opening transitions, the same neatly balanced three-bullet summaries, and the same hedged conclusions — even across rival labs drinking from and grading against the same synthetic reservoir.
  </p>
</section>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why gentle filtering still erases the tails</h4>
  <p>
    Suppose each round of synthetic generation and judge filtering contracts distribution variance by \(\gamma \in (0, 1)\) relative to the human baseline \(\sigma_0^2\). After \(t\) rounds:
  </p>
  \[ \sigma_t^2 = \gamma^t \, \sigma_0^2 \qquad (0 \lt \gamma \lt 1) \]
  <p>
    Even a mild 10% drop per round (\(\gamma = 0.9\)) halves stylistic variance in 7 rounds (\(0.9^7 \approx 0.48\)) and leaves a fifth after 15 (\(0.9^{15} \approx 0.21\)). Worse, automated judge scores often <em>rise</em> as \(\sigma_t^2\) shrinks — making dashboards look healthier while the model's voice turns to mush.
  </p>
</section>

<h4>How real labs break the hivemind loop</h4>
<table class="tbl small">
  <thead><tr><th>Defense</th><th>What it does in practice</th><th>Failure it prevents</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Fresh human data anchors</strong></td>
      <td>Reserve a protected core of provenance-verified human text (books, primary papers, pre-2023 archives, live human-authored code) in every pretraining and annealing mix.</td>
      <td>Prevents the distribution from drifting into a closed synthetic echo chamber.</td>
    </tr>
    <tr>
      <td><strong>Cross-family judge panels</strong></td>
      <td>Never let one model family be the sole judge of its own synthetic rollouts; ensemble evaluators across distinct model families and calibrate regularly against blind human ratings.</td>
      <td>Breaks single-family self-preference bias and catches stylistic favoritism early.</td>
    </tr>
    <tr>
      <td><strong>Contrastive &amp; verified filtering</strong></td>
      <td>Pair solver-verified correct rollouts with realistic flawed attempts instead of keeping only the smoothest high-likelihood teacher outputs.</td>
      <td>Teaches decision boundaries rather than cloning one surface template.</td>
    </tr>
    <tr>
      <td><strong>Diversity telemetry alongside loss</strong></td>
      <td>Track lexical tail richness, \(n\)-gram diversity, embedding-space spread, and cliché-phrase rates on held-out prompts at every checkpoint — not just validation perplexity.</td>
      <td>Catches silent variance collapse before users notice every answer sounds identical.</td>
    </tr>
  </tbody>
</table>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>The practical rule of thumb</h4>
  <p>
    Validation loss tells you whether your model is getting more predictable; it does <em>not</em> tell you whether your model is getting more interesting or more distinct.
    Whenever synthetic data and LLM judges sit in the same pipeline, treat judge agreement with suspicion until a different model family — and a small sample of blind human readers — confirm the gain is real.
  </p>
</section>

<h3>6. Cluster resilience: interconnect overlap, FP8 stability, and asynchronous recovery</h3>
<p class="bridge">
  Now switch from the data factory to the supercomputer. You have 15 trillion clean, balanced, uncontaminated tokens ready to feed 10,000 GPUs for three months.
  At this scale, raw Tensor Core speed is only half the battle: if GPUs stall waiting for gradients to cross the rack, or freeze every few hours to save a terabyte checkpoint, your Model FLOPs Utilization (MFU) craters.
  Training engines solve this with <span class="t" data-tterm="compute-communication overlap" data-d="Scheduling gradient transfers on an asynchronous network stream while the GPU simultaneously computes the next layer's backward pass, hiding communication behind math.">compute–communication overlap</span>, dynamic FP8 scaling, and <span class="t" data-tterm="asynchronous checkpointing" data-d="Non-blocking snapshot saving that copies model and optimizer state to host RAM in seconds so GPUs resume training while CPU threads flush to storage.">asynchronous checkpointing</span>.
</p>

<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Compute–communication overlap</strong> hides network transfer time by running layer \(l+1\)'s gradient synchronization on a background stream while GPUs compute layer \(l\).</p>
  <p><strong>Asynchronous checkpointing</strong> snapshots weights and optimizer states into host RAM in seconds so GPUs keep training while CPU threads flush terabytes to disk.</p>
</section>

<p>
  Think of it like a busy restaurant kitchen: you never halt the entire cooking line while a waiter walks plates to a table.
  As soon as layer \(l+1\) finishes its backward math, a background stream ships its gradients across InfiniBand while the Tensor Cores immediately start layer \(l\).
</p>

<table class="tbl small">
  <thead><tr><th>Tier</th><th>Interconnect</th><th>Bidirectional bandwidth (one-way in parentheses)</th><th>Latency</th><th>Parallelism dimension carried</th></tr></thead>
  <tbody>
    <tr><td><strong>Intra-node (8 GPUs/server; up to 72 on GB200 NVL72)</strong></td><td>NVLink / NVSwitch</td><td>900 GB/s – 1.8 TB/s per GPU (450–900 GB/s one-way)</td><td>&lt; 1 µs</td><td><strong>Tensor parallelism (TP)</strong>, intra-node attention</td></tr>
    <tr><td><strong>Inter-node (across servers / racks)</strong></td><td>InfiniBand NDR/XDR / RoCEv2 (RDMA over Ethernet)</td><td>100–200 GB/s per 400G/800G NIC (50–100 GB/s one-way)</td><td>2–5 µs</td><td><strong>Pipeline parallelism (PP)</strong>, <strong>data parallelism (DP / ZeRO)</strong></td></tr>
  </tbody>
</table>

<p>
  Inter-node bandwidth is roughly an order of magnitude slower than in-box NVLink (matching the \(9\times\) H100 gap from Chapter 06), so production training stacks rely on <strong>compute–communication overlap</strong>:
  while the backward pass computes layer \(l\)'s weight gradients on the main GPU compute queue, a separate background <strong>CUDA stream</strong> (an independent hardware work queue) runs the inter-node <strong>All-Reduce</strong> (summing and sharing gradients across every data-parallel GPU) for layer \(l+1\).
  As long as communication time satisfies \(T_{\text{comm}} \le T_{\text{comp}}\), the transfer cost is completely hidden behind math (zero idle bubble);
  only the excess \(\max(0,\; T_{\text{comm}} - T_{\text{comp}})\) exposes idle wait time whenever congestion or packet loss slows the network.
</p>

<h4>FP8 dynamic scaling: preventing underflow in 8-bit floats</h4>
<p>
  Modern H100/B200 clusters accelerate matrix multiplications with <strong>FP8 E4M3</strong> (1 sign bit, 4 exponent bits, 3 mantissa bits), whose largest finite magnitude is \(1.75 \times 2^8 = 448\).
  Because 4 exponent bits give a far narrower dynamic range than BF16's 8 exponent bits, classic per-tensor FP8 training pairs E4M3 for forward weights/activations with wider-range <strong>E5M2</strong> (max \(57{,}344\)) for backward gradients — while fine-grained online block scaling (such as DeepSeek-V3's \(1\times 128\) activation/gradient tiles and \(128\times 128\) weight blocks) keeps E4M3 stable in both passes. Either way, tiny values can silently underflow to zero unless every tensor or block is rescaled to fill the usable FP8 window:
</p>

\[ S = \frac{448}{\text{amax}(|X|)}, \qquad X_{\text{fp8}} = \text{cast}_{\text{E4M3}}\!\Big(\text{clip}\big(S \cdot X,\; -448,\; 448\big)\Big) \]

<p>
  <strong>How it works</strong>: first track the tensor's maximum absolute value \(\text{amax}(|X|)\) (either per-block on the fly or from a recent delayed-scaling history window), compute the adaptive scale \(S = 448 / \text{amax}(|X|)\) so the largest magnitude lands right at E4M3's ceiling of \(448\), clip any outlier spike exceeding the historical window (under delayed scaling), and round each value to the <em>nearest representable FP8 floating-point value</em> (not an integer, as in INT8 — E4M3 still preserves fine fractional numbers down to \(2^{-9} \approx 0.002\)).
  For instance, if \(\text{amax}(|X|) = 0.02\), then \(S = 448 / 0.02 = 22{,}400\), lifting a tiny entry \(x = 10^{-5}\) (far below E4M3's \(0.002\) floor) to \(0.224\), which rounds to E4M3's nearest grid point \(0.21875\) and unscales cleanly back to \(0.21875 / 22{,}400 \approx 9.8 \times 10^{-6}\).
  After the fast FP8 matrix multiply completes in Tensor Cores, the engine divides out the scale factors in FP32 accumulation to recover true magnitudes.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>The recovery bottleneck: non-blocking asynchronous checkpointing</h4>
  <p>
    A full 70B model's FP32 master weights (4 bytes/param) and AdamW optimizer moments \(m, v\) (8 bytes/param) occupy roughly <strong>840 GB</strong> per snapshot (12 bytes/param) — rising to <strong>~1 TB</strong> (~14 bytes/param plus dataloader and RNG metadata) if BF16 weights are also persisted (ephemeral gradients are not checkpointed).
    If you freeze all 10,000 GPUs for 15–30 minutes every couple of hours while waiting for networked storage to flush that terabyte to disk, effective MFU drops by 10%–15%.
  </p>
  <p><strong>The production fix — asynchronous double-buffered checkpointing:</strong></p>
  <ol>
    <li>Pause GPU compute for only 2–3 seconds to async-copy weights and optimizer shards across fast PCIe into host CPU RAM (or a pinned RAM buffer);</li>
    <li>Immediately resume forward and backward passes on all 10,000 GPUs;</li>
    <li>Let a background CPU thread pool slowly stream the RAM snapshot over idle network links to distributed storage (Lustre / Ceph / S3);</li>
    <li>When a bad GPU throws an ECC error at 3 a.m. (expected every ~3 hours on Llama 3 405B's 16,384-GPU fleet in Chapter 06, alongside silent data corruption in Chapter 10), the cluster scheduler (Slurm or Kubernetes) cordons the faulty node within minutes, swaps in a hot spare, and resumes seamlessly from the latest snapshot.</li>
  </ol>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">In LSH with a fixed signature length \(m=128\), you increase the number of bands \(b\) from 16 to 32 (so rows per band \(r\) drops from 8 to 4). What changes?</p>
  <ul class="opts">
    <li data-ok>The match threshold drops sharply, raising recall along with candidate-pair checks</li>
    <li>The match threshold rises sharply, missing true duplicates while reducing checks</li>
    <li>Each band hashes fewer items per bucket, eliminating false-positive candidates</li>
    <li>MinHash signatures lose unbiased Jaccard accuracy because bands overlap less</li>
  </ul>
  <p class="why">
    With \(b=32, r=4\), matching inside a single band requires only 4 equal hashes instead of 8. The transition threshold \(t \approx (1/b)^{1/r}\) drops from \((1/16)^{1/8} \approx 0.707\) to \((1/32)^{1/4} \approx 0.420\), catching more medium-similarity pairs at the cost of checking more false-positive candidates downstream.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Why does a perplexity quality filter discard documents with both unusually high perplexity and suspiciously low perplexity?</p>
  <ul class="opts">
    <li>High perplexity marks foreign text, while low perplexity marks copyrighted books</li>
    <li>High perplexity exceeds token limits, while low perplexity breaks BPE merges</li>
    <li>High perplexity signals long essays, while low perplexity signals short code</li>
    <li data-ok>High perplexity signals gibberish, while low perplexity marks mechanical repetition</li>
  </ul>
  <p class="why">
    Under a clean reference language model, broken text and random spam receive huge surprise (very high perplexity), whereas mechanically repeated boilerplate receives almost zero surprise (suspiciously low perplexity). Both extremes degrade pretraining quality.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">A two-domain corpus is 80% web text (\(p_1 = 0.80\)) and 20% code (\(p_2 = 0.20\)). If you apply temperature-scaled sampling \(q_i \propto p_i^{\alpha}\) with \(\alpha = 0.5\), what is the new sampling share of code?</p>
  <ul class="opts">
    <li>20.0%</li>
    <li>25.0%</li>
    <li data-ok>33.3%</li>
    <li>50.0%</li>
  </ul>
  <p class="why">
    With \(\alpha = 0.5\), the unnormalized weights are \(\sqrt{0.80} = 2\sqrt{0.20}\) for web and \(\sqrt{0.20}\) for code — a clean \(2:1\) ratio. Therefore code rises from 20% to \(\frac{1}{2+1} = \frac{1}{3} \approx 33.3\%\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">In Apple's GSM-Symbolic study, swapping only names and numbers inside GSM8K math problems caused sharp score drops — even on models that passed 13-gram decontamination. What does this expose?</p>
  <ul class="opts">
    <li>Exact 13-gram scanners cannot match numeric digits inside English math text</li>
    <li data-ok>Exact 13-gram checks miss paraphrase and template leakage behind high scores</li>
    <li>Replacing proper nouns inflates subword fertility and truncates test prompts</li>
    <li>Changing surface names alters the underlying difficulty of grade-school math</li>
  </ul>
  <p class="why">
    Exact \(n\)-gram matching catches verbatim copies, not reworded or template-similar versions of the same benchmark problems. When a model relies on memorized surface templates, perturbing names and numbers breaks its shortcut and exposes brittle surface memorization rather than genuine reasoning.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Suppose each round of synthetic generation plus same-family LLM-judge filtering retains \(\gamma = 0.90\) of the previous round's distribution variance (\(\sigma_t^2 = \gamma^t \sigma_0^2\)). After 3 recursive rounds, what percentage of the original human variance \(\sigma_0^2\) remains?</p>
  <ul class="opts">
    <li>27.1%</li>
    <li>30.0%</li>
    <li>70.0%</li>
    <li data-ok>72.9%</li>
  </ul>
  <p class="why">
    Contraction compounds multiplicatively: \(\sigma_3^2 / \sigma_0^2 = 0.90^3 = 0.729 = 72.9\%\) (unlike naive linear subtraction \(1 - 3\times 0.10 = 70.0\%\); 27.1% is the variance lost).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">During backward pass overlap, computing layer \(l\)'s gradients takes \(T_{\text{comp}} = 12\text{ ms}\), while layer \(l+1\)'s inter-node All-Reduce takes \(T_{\text{comm}} = 15\text{ ms}\) on a background CUDA stream. How much idle wait bubble is exposed per layer?</p>
  <ul class="opts">
    <li>0 ms</li>
    <li data-ok>3 ms</li>
    <li>12 ms</li>
    <li>27 ms</li>
  </ul>
  <p class="why">
    Overlap hides the first 12 ms of network transfer behind layer \(l\)'s backward compute, leaving only the excess \(\max(0, T_{\text{comm}} - T_{\text{comp}}) = 15 - 12 = 3\text{ ms}\) of exposed bubble.
  </p>
</div>
`

});
