/* content-en/11-data-engineering.js — Module 11: Industrial data engineering and large-scale training */

COURSE.registerEn({

  id: "m11",

  title: "Data Engineering",

  tags: ["Core", "Systems", "Data engineering", "Cluster resilience"],

  body: String.raw`
<p class="lead">
  The model's ceiling is set by data quality, and its floor is held up by cluster stability — at ten-thousand-GPU scale that is basically common knowledge.
  This lecture follows the data: from raw crawler dumps all the way to high-purity token corpora,
  explaining the probability behind MinHash and locality-sensitive hashing,
  then looking at how computation overlaps with communication and how asynchronous snapshots give you lossless disaster recovery.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Knowledge map and mental model</h4>
  <p>
    <strong>Why give this its own lecture?</strong> Lecture 02 splits text into tokens, Lecture 05 gives the pretraining objective and anti-explosion tricks, and Lecture 06 derived the parallelism split from one GPU to many.<br />
    But on a real production floor: <strong>over 60% of a hundred-terabyte raw crawler corpus is junk and duplicate noise; with a thousand servers running for months, roughly every few dozen hours one GPU silently miscomputes or drops offline.</strong><br />
    This lecture strings the data lifecycle together with the physical reality of a cluster: <strong>the math of massive deduplication → heuristic filtering → synthetic-data annealing → communication overlap and asynchronous snapshot recovery</strong>.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The core engineering problem</h4>
  <p>
    Common Crawl gives you ten billion web documents (tens of TB). A brute-force pairwise similarity comparison would take
    \(\binom{10^{10}}{2} \approx 5 \times 10^{19}\) operations — even a supercomputer would need years.
    <strong>How do random hashes push comparison complexity down to nearly linear?
    And when a GPU throws an ECC memory error and deadlocks at 3 a.m. on a ten-thousand-card cluster, how do you avoid throwing away tens of millions of yuan of compute?</strong>
  </p>
</section>

<h3>1. The math of deduplicating huge corpora: MinHash and locality-sensitive hashing (LSH)</h3>
<p class="bridge">
  <strong>Connecting back:</strong> earlier we covered how to train on one GPU with one model. From here on we switch to the industrial view, starting with the data itself.
  <strong>What this section adds:</strong> how to deduplicate a trillion-scale corpus — replace pairwise comparison with a probabilistic method.
  <strong>How to read it:</strong> just follow the effect that "similar documents automatically land in the same bucket." You can skip the MinHash proof.
</p>
<p>
  To deduplicate text you first need a measure of how similar two document sets \(A\) and \(B\) are. That measure is the <strong>Jaccard similarity coefficient</strong>:
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Notation bridge: Jaccard similarity</h4>
  <ul>
    <li><strong>\(A\) and \(B\)</strong>: split each document into \(k\)-shingles — the set of all consecutive \(k\)-word phrases, usually \(k=5\) or \(k=13\);</li>
    <li><strong>Intersection over union</strong>: \(J(A, B) = \frac{|A \cap B|}{|A \cup B|}\). If the two articles are identical, \(J=1\); if they share nothing, \(J=0\).</li>
  </ul>
</section>

\[ J(A, B) = \frac{|A \cap B|}{|A \cup B|} \]

<p>
  Rather than comparing giant sets directly, <strong>MinHash (the minimum hash theorem)</strong> gives a beautiful result:
  apply a random-permutation hash function \(h\) to the full vocabulary; the probability that the two sets' minimum hash values are equal is exactly their Jaccard similarity.
</p>

\[ P\big(h_{\min}(A) = h_{\min}(B)\big) = J(A, B) \]

<p>
  <strong>The algebraic intuition</strong>: among all elements of the union \(A \cup B\), after random hashing the smallest one falls inside the intersection \(A \cap B\) with probability exactly the intersection's share of the union, \(|A \cap B| / |A \cup B|\).
  So take \(m\) independent random hash functions (say \(m = 128\)), compute the MinHash signature vector of each document, then compare what fraction of those 128 integers match — you get an unbiased estimate of true text similarity.
</p>

<h4>The LSH "S-curve" filter</h4>
<p>
  With a 128-dimensional signature, pairwise comparison is still unavoidable. LSH uses <strong>banding</strong>:
  split a signature of length \(m\) into \(b\) bands, each holding \(r\) hash values, so \(m = b \times r\) (for example \(128 = 16 \text{ bands} \times 8 \text{ rows}\)).
</p>

<section class="blk blk-tip">
  <h4><span class="ic">💡</span>Setting up the LSH candidate-hit probability</h4>
  <p>The probability that two documents collide completely in at least one band — and are therefore flagged as a suspected duplicate pair — is:</p>
</section>

\[ P_{\text{candidate}}(s) = 1 - \big(1 - s^r\big)^b \]

<table class="tbl small">
  <thead><tr><th>Similarity \(s = J(A,B)\)</th><th>One band fully equal \(s^r \; (r=8)\)</th><th>No match at all \((1-s^r)^b \; (b=16)\)</th><th>Final candidate hit rate \(P_{\text{candidate}}\)</th><th>System action</th></tr></thead>
  <tbody>
    <tr><td><strong>0.90 (heavy copying)</strong></td><td>\(0.90^8 \approx 0.430\)</td><td>\((1-0.430)^{16} \approx 0.00012\)</td><td><strong>99.99%</strong></td><td>Almost certainly caught; remove redundancy</td></tr>
    <tr><td><strong>0.80 (significant overlap)</strong></td><td>\(0.80^8 \approx 0.168\)</td><td>\((1-0.168)^{16} \approx 0.050\)</td><td><strong>95.00%</strong></td><td>Captured efficiently</td></tr>
    <tr><td><strong>0.50 (slight overlap)</strong></td><td>\(0.50^8 \approx 0.0039\)</td><td>\((1-0.0039)^{16} \approx 0.939\)</td><td><strong>6.10%</strong></td><td>Very few false positives; most excluded</td></tr>
    <tr><td><strong>0.20 (normal citation)</strong></td><td>\(0.20^8 \approx 0.0000025\)</td><td>\(\approx 1.0\)</td><td><strong>< 0.004%</strong></td><td>Passes straight through at zero cost</td></tr>
  </tbody>
</table>

<p>
  Tune the number of bands \(b\) and rows \(r\) and this probability curve becomes a steep <strong>"S-shaped step function"</strong>. The threshold (inflection point) is about \(t \approx (1/b)^{1/r}\). In this example \(t \approx (1/16)^{1/8} \approx 0.707\). Documents above roughly 70% similarity almost always land in the same hash bucket; those below almost never collide, and full-corpus search drops from \(O(N^2)\) straight to \(O(N)\).
</p>

<h3>2. Heuristic pipelines and synthetic-data annealing mixtures</h3>
<p class="bridge">
  <strong>Connecting back:</strong> deduplication solved "repeats," but not "low quality."
  <strong>What this section adds:</strong> two parallel data stages — rule-based filtering, and mixture adjustment at the end of training.
  <strong>How to read it:</strong> the filter-threshold table is directly usable; for annealing just remember: in the last 10%–20%, feed a high proportion of code and reasoning data.
</p>
<p>
  After deduplication, industry runs another <strong>filter cascade</strong>:
</p>

<ol>
  <li><strong>Rule-based filter</strong>:
    Drop low-quality text with punctuation ratio \(> 30\%\), all-caps ratio \(> 40\%\), or average word length \(< 3\) or \(> 15\); clear out gibberish and machine-scraped empty templates.
  </li>
  <li><strong>Safety and PII redaction</strong>:
    Regex plus a fast classifier sweep for ID numbers, phone numbers, and credit card numbers, while filtering harmful and toxic text.
  </li>
  <li><strong>Quality classifier / perplexity filter</strong>:
    Train a small language model on Wikipedia and good textbooks, then use its perplexity \(\text{PPL}\) to score documents to be cleaned. Documents with absurdly high PPL (gibberish) or suspiciously low PPL (mechanically repeating one sentence) are dropped wholesale.
  </li>
</ol>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>The data mixture and annealing rule</h4>
  <p>
    In the Llama-3 and Qwen-2.5 technical reports, one of the key tricks is <strong>staged corpus mixture and cool-down annealing</strong>:
  </p>
  <ul>
    <li><strong>Base stage (first 80%–90% of tokens)</strong>:
      mostly cleaned general web text (70% web pages, 15% code, 15% academic and encyclopedia material) to lay a solid foundation of world knowledge and multilingual understanding;
    </li>
    <li><strong>Annealing stage (last 10%–20% of tokens)</strong>:
      while the learning rate linearly decays to zero, raise the share of <strong>high-quality synthetic data and dense reasoning text</strong>:
      code and algorithm problems up to 35%, high-quality math proofs up to 30%, synthetic reflective chains of thought up to 20%, general web pages down to 15%.
    </li>
  </ul>
  <p>
    <strong>Industrial takeaway</strong>: when you pour dense STEM and logic synthetic data into the window where the learning rate is nearly zero, GSM8k and HumanEval reasoning scores show a clear "upturn at the tail," often exceeding the gains from months of earlier general reading.
  </p>
</section>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>The flip side of synthetic data: Model Collapse</h4>
  <p>
    Synthetic data is not a free perpetual-motion machine. Shumailov et al. (<em>Nature</em>, 2024) showed that if generation \(k+1\) trains blindly on text generated by generation \(k\) while replacing real data, sampling error trims off rare <strong>tail events</strong> every round until variance collapses into repetitive, bland clichés.
  </p>
  <p>
    <strong>How real labs avoid collapse</strong>: runs like <strong>Llama 3</strong> and <strong>DeepSeek-R1</strong> never recycle raw model outputs blindly. They enforce two hard rules: (1) <strong>external verification</strong> (code must pass unit tests, math answers must check out — keep only verified samples), and (2) <strong>keep real human corpora</strong> as the foundation, using synthetic data as a supplement rather than a complete replacement.
  </p>
</section>

<h3>3. Cluster communication topology and compute-communication overlap</h3>
<p>
  At ten-thousand-GPU scale, theoretical FLOPs alone do not guarantee training speed. <strong>Network topology and communication scheduling</strong> are what determine MFU.
</p>

<table class="tbl small">
  <thead><tr><th>Level</th><th>Interconnect</th><th>Bidirectional theoretical aggregate bandwidth</th><th>Latency</th><th>Parallelism dimension carried</th></tr></thead>
  <tbody>
    <tr><td><strong>Intra-node (8 GPUs in one box)</strong></td><td>NVLink / NVSwitch</td><td>900 GB/s – 1.8 TB/s</td><td>< 1 µs</td><td><strong>Tensor parallelism (TP)</strong>, forward attention</td></tr>
    <tr><td><strong>Inter-node (within / across racks)</strong></td><td>InfiniBand NDR / RoCE v2</td><td>400 Gbps – 800 Gbps (50–100 GB/s)</td><td>2–5 µs</td><td><strong>Pipeline parallelism (PP)</strong>, <strong>data parallelism (DP / ZeRO)</strong></td></tr>
  </tbody>
</table>

<p>
  Inter-node bandwidth is a full order of magnitude slower than in-box NVLink, so industrial training frameworks must do <strong>compute-communication overlap</strong>:
</p>
<p>
  While the backward pass computes layer \(l\)'s weight gradients, a background async communication stream (CUDA stream) performs the inter-node All-Reduce aggregation for layer \(l+1\) over the physical network.
  As long as communication time \(T_{\text{comm}} \le T_{\text{comp}}\), the communication cost is fully hidden by computation (zero overhead);
  only when packet loss or congestion makes \(T_{\text{comm}} > T_{\text{comp}}\) do GPUs sit idle waiting (a bubble).
</p>

<h3>4. Numerical stability and lossless asynchronous recovery</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you now know how data should be cleaned and mixed.
  <strong>What this section adds:</strong> the reality of running ten thousand GPUs for months — things break, and you do not want to start over.
  <strong>How to read it:</strong> understanding the one tension — "why you cannot stop the whole cluster to write a checkpoint every time" — is enough; the async double-buffer implementation can wait for the second pass.
</p>

<p><strong>1. FP8 scale-factor anti-underflow operator:</strong></p>
<p>\[ X_{\text{fp8}} = \text{clip}\left( \left\lfloor X \cdot \frac{S}{\text{amax}(|X|)} \right\rceil, -448, 448 \right) \]</p>
<p>
  <strong>Line-by-line algebra</strong>: in FP8 mixed-precision training you first measure the tensor's maximum absolute value \(\text{amax}\), then multiply by the adaptive scale factor \(S\) to align values with FP8's dynamic range (E4M3 maxes out at 448), so a low-precision float with only 4 exponent bits does not underflow and truncate to zero.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>The recovery bottleneck: checkpointed I/O</h4>
  <p>
    A full 70B model's weights plus AdamW optimizer states take about <strong>1.1 TB</strong> per copy.
    If you stop all ten thousand GPUs to wait for a disk write, each checkpoint can take 15–30 minutes and MFU drops by 15%.
  </p>
  <p>
    <strong>The current approach: asynchronous non-blocking double-buffered checkpointing</strong>:<br />
    1. Keep a small mirror in GPU memory, or async-copy weights to host memory over fast PCIe (only 2–3 seconds);<br />
    2. The main training stream immediately resumes forward and backward computation;<br />
    3. A CPU background thread pool uses idle network bandwidth to slowly flush the in-memory data to a distributed filesystem (Ceph / Lustre / S3 and the like);<br />
    4. When a node drops, the scheduler (Slurm / Kubernetes) kicks out the bad card within 3 minutes, brings up a warm standby node, and resumes from the most recent snapshot.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">In LSH, the signature length is fixed at \(m=128\). What happens if you raise the number of bands \(b\) from 16 to 32 (so rows \(r\) falls from 8 to 4)?</p>
  <ul class="opts">
    <li>Similarity capture gets worse and many similar articles are missed</li>
    <li data-ok>The decision threshold \(t \approx (1/b)^{1/r}\) drops noticeably, the system is more sensitive and retrieves more medium- and low-similarity articles, but more candidate pairs collide and downstream comparison cost rises</li>
    <li>The total number of hash buckets falls, causing out-of-memory</li>
    <li>Jaccard similarity computation stops working entirely</li>
  </ul>
  <p class="why">
    With \(b\) up and \(r\) down, a full collision inside one band needs only 4 matching hashes, so it is easier to satisfy: the threshold \(t \approx (1/32)^{1/4} \approx 0.42\) (originally \(0.71\)) is much lower, so recall goes up, while false positives and downstream comparison cost go up with it.
  </p>
</div>
<h3>5. Four data questions you should be able to answer</h3>

<p>Data engineering sounds like a pipeline but is really a sequence of judgements: is this corpus usable, how much of it to keep, how to mix it, and what to do about leakage. The four checks below can be applied to any training dataset.</p>

<table class="tbl">
  <thead><tr><th>Check</th><th>What to look at</th><th>What failure looks like</th></tr></thead>
  <tbody>
    <tr><td>Licensing</td><td>Source, collection method, whether training and redistribution are allowed</td><td>The model has to be pulled after launch</td></tr>
    <tr><td>Deduplication</td><td>Share of exact and near duplicates</td><td>Memorisation; validation scores inflated</td></tr>
    <tr><td>Quality</td><td>Language ID, length distribution, perplexity or classifier scores</td><td>The model learns to loop; grammar drifts</td></tr>
    <tr><td>Contamination</td><td>n-gram overlap with evaluation sets</td><td>Benchmarks look great, real ability does not move</td></tr>
  </tbody>
</table>

<p>Near-duplicate removal usually runs through MinHash: cut a document into k shingles, hash each shingle, keep the smallest few values. The fraction of shared minimum hashes between two documents is an unbiased estimate of their Jaccard similarity. With 128 hash functions the variance of the estimate is about \(p(1-p)/128\), roughly 0.044 at \(p=0.5\) - enough to separate "duplicate" from "same topic".</p>

<h3>6. Mixture and annealing: more data is not automatically better</h3>

<p>At a fixed token budget, the mixture decides where the model spends capacity. The working recipe is a staple plus a small amount of high-quality seasoning: train most of the run on broad corpora, then lower the learning rate and raise the share of high-quality data in the final phase (annealing). That phase is usually only about 10% of steps and still moves downstream results noticeably.</p>

<p>The arithmetic is easy. With a total budget of \(D\) tokens, replacing the last 10%, so \(0.1D\), with data that is three times as efficient is worth about \(0.2D\) of free progress. The reverse also holds: if the annealing data is contaminated, the damage is multiplied, because it lands on the most sensitive parameters at the very end. <strong>Real-world case</strong>: HuggingFace's <strong>FineWeb-Edu</strong> gained several MMLU points at the same compute simply by filtering out low-value web pages with an educational classifier, and <strong>Llama 3.1</strong> concentrated high-grade math and code into the final cooldown window of its 15T-token run for a sharp jump in reasoning benchmarks.</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Historical marker, 2022</h4>
  <p>The Chinchilla paper put token count on the same footing as parameter count: for a given compute budget, parameters and training tokens should grow roughly together. That conclusion moved data engineering from a side task to the main line - doubling compute means more and cleaner data, not just a larger model.</p>
</section>

<h3>7. Data volume and scaling: how many tokens to prepare</h3>

<p>Chinchilla (Hoffmann et al., 2022) concluded that for a fixed compute budget, model size and training tokens should scale together - double the parameters and you double the tokens. The model they trained had 70B parameters and 1.4T tokens, a ratio of exactly 20, so "about 20 tokens per parameter" is the usual working conversion of that result, not a number the paper fixes as a law. Real projects usually face either too little data, or enough data that is uneven in quality - and the two need different responses.</p>

<p>Do the arithmetic first: with \(N\) parameters, estimate \(D=20N\) tokens. A 7B model starts near 1.4 trillion tokens. The point of the number is not that you must reach it, but that below it, adding parameters wastes compute.</p>

<p>With only half the data there are two options: shrink the model, or reuse the same corpus for several epochs. Light repetition, two to four passes, is manageable; beyond that, memorisation rises and generalisation falls. The signal is the gap between training loss and held-out loss - when it opens, the model has started memorising.</p>

<h3>8. Language and domain mixture</h3>

<p>The mixture decides where capacity is spent. Three heuristics save time:</p>

<ul>
  <li><strong>Majority target language, not exclusive</strong>: give the target language 50 to 70 percent and keep high-resource languages for general ability.</li>
  <li><strong>Mix by effective tokens, not raw tokens</strong>: a corpus with high duplication and low quality contributes far less than its nominal size.</li>
  <li><strong>Put domain data in the annealing phase</strong>: structured data such as code and mathematics usually helps more in the last 10 percent than spread across the run.</li>
</ul>

<p>None of these is a theorem, but all are testable: change one ratio at a time and compare on the same held-out set, recording which ratio moved and by how much. Without that loop, mixture tuning becomes folklore.</p>

<h3>9. Contamination: why benchmark scores cannot be trusted</h3>

<p>Evaluation sets leaking into training data is the leading cause of inflated benchmark scores. Detection is simple: cut each evaluation sample into n-grams, usually n=13, and look for them in the training corpus. A hit rate above one in a thousand deserves item-by-item inspection.</p>

<p>Harder to catch is paraphrase leakage: the data is not the original text but another rendering of the same paper. n-grams miss it, yet the model has seen the answer. Only manual spot checks and time-based splitting — training only on data published before the evaluation set — defend against it. <strong>Real-world case</strong>: because <strong>GSM8K</strong> math problems spread widely across GitHub and web scrapes, Apple's 2024 <strong>GSM-Symbolic</strong> study simply swapped names and numbers in those exact problems — and saw high-scoring models drop sharply, exposing memorization rather than real reasoning.</p>

<section class="blk blk-warn">
  <h4><span class="ic">!</span>Conclusion</h4>
  <p>When a model "leads by a wide margin on benchmark X", ask three things first: the training data cutoff, the deduplication method, and the contamination report. Without all three, the lead is not evidence of capability.</p>
</section>

`

});
