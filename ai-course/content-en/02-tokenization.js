/* content-en/02-tokenization.js — Module 02: Tokenizer and data */

COURSE.registerEn({

  id: "m2",

  title: "Tokenizer & Data",

  tags: ["Core", "Engineering", "Must do"],

  body: String.raw`
<p class="lead">
  A model has never seen a character. What it sees is a string of integer IDs, and the <strong>way you cut</strong> determines cost, context length,
  and even some failures that look absurd. This lecture covers only intuition and trade-offs, not full code.
  All the runnable implementations are in Appendix F, exercise E2.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Beginner entry point</h4>
  <p>
    <strong>Core mechanism</strong>: a tokenizer maps raw <strong>Unicode</strong> text (the standard encoding of characters, punctuation, and emoji) into a sequence of discrete integer <strong>token IDs</strong>. Its vocabulary and merge rules determine <strong>fertility</strong>—the average number of tokens needed per word or character.<br />
    <strong>The intuition to build</strong>: the model cannot see text, only a string of integers. The cut determines cost, context length, and even why the model makes certain dumb mistakes.<br />
    <strong>What you can answer afterwards</strong>: why the same Chinese text is pricier on some models? Why the model cannot count letters in a word? Why the template must match exactly between fine-tuning and inference? Why discretizing audio and tokenizing text are the same kind of thing?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Problem: the dumb mistakes every model makes are all tokenization accounting</h4>
  <p>
    Models often get questions like "how many letters are in this word" wrong, even though they can write a whole correct block of code.
    The cause is usually not reasoning ability but <strong>tokenization</strong>: if the whole word is one ID,
    the model must internally unpack that ID back into letters to answer — and it was never directly taught to do that.
  </p>
  <table class="tbl small">
    <thead><tr><th>Failure symptom</th><th>Real cause at the tokenization layer</th><th>Can a bigger model fix it?</th></tr></thead>
    <tbody>
      <tr><td>Cannot count letters in a word</td><td>Common whole words occupy <strong>1 ID</strong>; letter-level splits never appear in input</td><td>Only indirectly via training objectives, not via compute</td></tr>
      <tr><td>Reversing a string fails</td><td>IDs are <strong>indivisible atoms</strong>; no training signal for permuting characters inside an atom</td><td>Basically no</td></tr>
      <tr><td>Simple addition fails</td><td>Numbers are packed <strong>in groups of three digits</strong>, fixing the positional alignment</td><td>Improves, but ceiling set by tokenization</td></tr>
      <tr><td>Cannot copy long random strings</td><td>Random strings have no high-frequency combos, so it falls back to byte-by-byte</td><td>No</td></tr>
    </tbody>
  </table>
  <p><strong>The model's basic unit is the ID, not the character and not the word. Understand that and a whole class of seemingly baffling failures becomes explainable.</strong></p>
</section>

<h3>1. From code points to bytes: how the model's alphabet is fixed</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you already know the model only accepts integer IDs, not text.
  <strong>What this section adds:</strong> how that "alphabet" is fixed — starting from 256 bytes.
  <strong>How to read it:</strong> the core is "any character can be represented in bytes, nothing is lost"; also remember Chinese character = 3 bytes, emoji = 4 bytes.
</p>
<p>
  Tokenization starts not with letters or characters, but with <strong>bytes</strong>. There are only 256 byte values,
  while the world's character code points number in the millions. Building a table directly from code points would need millions of rows,
  with most codes appearing only a few dozen times and learned representations being almost pure noise.
</p>

<h4>1.1 The "one character" you see may be two codes in the computer</h4>
<p>
  Every character first has an abstract code point. What you think is one character may be assembled from two codes in the computer,
  just printed to look identical. One conclusion: the code-point space is in the millions while bytes number only 256 —
  that is the source of the rare-character problem.
</p>

<h4>1.2 Variable-length encoding: write a code point as 1 to 4 bytes</h4>
<p>
  Common characters get short encodings, rare ones longer. English letters take 1 byte, accented European letters 2,
  Chinese characters 3, emoji 4. Remember those four numbers and you can derive the engineering conclusion:
  <strong>one Chinese character costs at least 3 bytes, one emoji at least 4 bytes.</strong>
  If the vocabulary has not learned merge rules for them, each must pay multiple IDs.
</p>
<table class="tbl small">
  <thead><tr><th>Character</th><th>Code point</th><th>Bytes</th><th>Intuition</th></tr></thead>
  <tbody>
    <tr><td>English letter A</td><td>common range</td><td>1</td><td>shortest</td></tr>
    <tr><td>Accented letter</td><td>European range</td><td>2</td><td>a bit longer</td></tr>
    <tr><td>Chinese character</td><td>common Chinese range</td><td>3</td><td>one character is three letters long</td></tr>
    <tr><td>Emoji</td><td>high code-point range</td><td>4</td><td>longest</td></tr>
  </tbody>
</table>
<p>
  The reason Chinese and English are not the same price in a per-ID billing world originates in this table, not in any pricing strategy.
</p>

<h4>1.3 Why starting from bytes eliminates the rare-character problem</h4>
<p>
  The benefit of starting from bytes is <strong>any writing system can be encoded; there is never a character that cannot be represented</strong>.
  Even emoji, rare Chinese characters, and mixed scripts can be broken into bytes then merged. Arbitrary binary data can enter the same pipeline too.
</p>
<p>
  The cost: a Chinese character takes 3 bytes, so if not merged it is cut into 3 IDs.
  A Chinese model's Chinese tokenization efficiency depends essentially on how many common characters and phrases it learned to merge.
</p>

<h4>1.4 A neat trick: disguise bytes as printable characters</h4>
<p>
  Tokenization needs to do statistics on text, while raw bytes contain values like newlines that cannot be written directly into text.
  The classic approach is a one-to-one mapping table: map all 256 bytes to 256 printable, non-whitespace symbols,
  so the whole vocabulary can be stored as ordinary text and processed as ordinary strings, and decoding restores the original exactly with no loss.
  The large traces of special symbols you see in vocabularies are this layer's design, not garbage.
  The full mapping implementation is in Appendix F's E2; here just remember the mapping is one-to-one.
</p>

<h3>2. What merging does: glue together what appears together often</h3>
<p class="bridge">
  <strong>Connecting back:</strong> byte sequences can represent anything but are too fragmented — one Chinese character takes 3 IDs.
  <strong>What this section adds:</strong> BPE merging, which pinches the most frequent adjacent pair of fragments into a new unit.
  <strong>How to read it:</strong> the easiest mistake is "counting weighted by word frequency" — a word appearing 6 times contributes at least 6 votes for each pair inside it; grasp that and the hand math will not be wrong.
</p>
<p>
  The starting point is always 256 bytes. During training, count weighted occurrences of all adjacent pairs, merge the highest-frequency pair into a new ID,
  and repeat until the vocabulary reaches target size. When encoding new text, apply rules in the order they were learned, smallest rank first.
  "Weighted" means a word appearing 6 times contributes 6 to each of its pairs — that is the step most often missed.
</p>
<p>
  The goal in one sentence: <strong>minimize total segment count within the vocabulary budget.</strong>
  Each doubling of vocabulary gives each ID one more bit of information, so breaking even only needs the segment count to drop a few percentage points, not halve.
  For vocabularies of tens of thousands that is about 5%–6%, which is where the criterion for choosing vocabulary size comes from.
</p>

<h4>2.1 Work one merge by hand: four steps reveal what it is doing</h4>
<p>
  The classic mini-corpus in teaching materials is four words plus counts; each word is first split into letters with an end marker appended.
</p>
<table class="tbl small">
  <thead><tr><th>Step</th><th>Highest-frequency adjacent pair</th><th>Frequency</th><th>New chunk after merge</th><th>Change in corpus</th></tr></thead>
  <tbody>
    <tr><td>Initial</td><td>none</td><td>none</td><td>single letters + end marker</td><td>every word is loose letters</td></tr>
    <tr><td>1</td><td>letter e + s</td><td>9</td><td>new chunk 1</td><td>endings of two long words joined</td></tr>
    <tr><td>2</td><td>new chunk 1 + t</td><td>9</td><td>new chunk 2</td><td>three-letter ending becomes one chunk</td></tr>
    <tr><td>3</td><td>new chunk 2 + end marker</td><td>9</td><td>new chunk 3</td><td>whole word ending becomes one chunk</td></tr>
    <tr><td>4</td><td>letter l + o</td><td>7</td><td>new chunk 4</td><td>beginnings of two short words joined</td></tr>
  </tbody>
</table>
<p>
  Where do the counts come from: the two long words' counts add up and they share the same ending, so that pair appears 9 times total. Ties are broken by a fixed order for reproducibility.
</p>
<p><strong>Three conclusions:</strong></p>
<ol>
  <li>Merge rules are applied in learned order, not re-sorted by frequency, so the same word is cut differently under different tokenizers.</li>
  <li>Common endings and prefixes become one ID, while rare words are cut into several chunks. That is why English has fewer segments per word than Chinese.</li>
  <li>Real tokenizers train on billions to trillions of characters, but the algorithm is exactly the same as in this table.</li>
</ol>

<h4>2.2 Origin: this was not invented for large models</h4>
<p>
  Merging was first proposed by Philip Gage in 1994 as a data-compression algorithm, then adapted in 2016 by Sennrich, Haddow, and Birch into subword tokenization for machine translation
  (<a href="https://arxiv.org/abs/1508.07909" target="_blank" rel="noopener">Neural Machine Translation of Rare Words with Subword Units</a>, ACL 2016, arXiv:1508.07909).
  The original paper's core is one sentence: represent an open vocabulary with a fixed-size vocabulary by representing each word as a sequence of variable-length subwords.
  The same paper gives an easily overlooked result: shrinking the subword vocabulary actually improves translation quality — early evidence that bigger is not always better.
</p>
<p class="small">
  Source note: compression algorithm by Philip Gage (1994); subword adaptation by Sennrich, Haddow, and Birch, ACL 2016, arXiv:1508.07909.
</p>
<p>
  Two later engineering steps decided today's form: moving to byte level with the mapping table, then storing the learned vocabulary in a fast-loading format.
  Learned rules and deployment format are two different things — a frequent question.
</p>

<h4>2.3 Greedy is not optimal: a very small counterexample</h4>
<p>
  Merging only sees the current highest frequency, not how this merge helps later splits. Here is a tiny counterexample you can fully enumerate: corpus has only three words,
  <code>baaa</code> 9 times, <code>aaaa</code> 2 times, <code>aaa</code> 1 time, and only one new vocabulary entry is allowed.
  Greedy sees adjacent pair <code>(a,a)</code> appears 26 times total and merges it; directly adding whole word <code>baaa</code> covers only 9 times and looks worse.
</p>
<table class="tbl small">
  <thead><tr><th>Word + frequency</th><th>Greedy high-freq pair</th><th>Direct whole word</th></tr></thead>
  <tbody>
    <tr><td><code>baaa</code> appears 9 times</td><td>3 segments, 27 total</td><td>1 segment, 9 total</td></tr>
    <tr><td><code>aaaa</code> appears 2 times</td><td>2 segments, 4 total</td><td>4 segments, 8 total</td></tr>
    <tr><td><code>aaa</code> appears 1 time</td><td>2 segments, 2 total</td><td>3 segments, 3 total</td></tr>
    <tr><td>Total segments</td><td>33</td><td>20</td></tr>
  </tbody>
</table>
<p>
  Add it up: greedy's three rows are 27 + 4 + 2 = 33; whole-word is 9 + 8 + 3 = 20.
  Both add one vocabulary entry; only the merge target differs, and greedy produces about 65% more segments.
  The 26 comes from counting: <code>aaa</code> contributes 2, <code>aaaa</code> contributes 3 × 2 = 6, <code>baaa</code> contributes 2 × 9 = 18, total 26.
  Reason: the high-frequency pair is already compressed well, while adding a whole word covering only 9 occurrences saves more.
  At real corpus scale the gap is diluted so nobody optimizes it, but it shows local frequency does not equal global shortest.
</p>

<h3>3. What the trainer, encoder, and decoder each do</h3>
<p>
  The trainer takes a large corpus and outputs a merge table. The encoder takes new text plus that table and outputs a string of integer IDs.
  The decoder takes IDs and outputs the original text. Encoding must apply rules in learned order, not repeatedly find the current highest frequency, because there is no corpus to count at inference.
  Pre-tokenization first cuts strings into word chunks; merges happen only within chunks, and spaces travel with the following word — otherwise tokenization would not be reversible.
</p>
<p>
  There is only one acceptance criterion: encode then decode must reproduce the original exactly. Empty strings, pure whitespace, emoji, and rare characters are deliberately chosen traps,
  corresponding to real errors such as dropping spaces, splitting by character instead of byte, and splitting by double-byte.
  Three complete runnable implementations and round-trip tests are in Appendix F's E2; here just remember inputs, outputs, and the acceptance criterion.
</p>

<h3>4. Losslessness: why text works and audio does not</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know what the trainer, encoder, and decoder each handle.
  <strong>What this section adds:</strong> the same pipeline restores text losslessly but cannot do so for audio — the reason is math, not implementation.
  <strong>How to read it:</strong> grab the one dividing line "countable vs uncountable"; it explains why audio always has a nonzero distortion floor.
</p>
<p>
  Text tokenization is lossless, structurally: a merge just renames two adjacent chunks, and the expanded byte string is exactly unchanged,
  so however the rules are designed, decoding equals the original. After encoding no rule remains usable, so one pass is enough — no repeated scanning.
</p>
<p>
  Audio discretization is necessarily lossy, not because engineering is poor but because the input space is continuous.
  A finite codebook plus finite-length indices cannot one-to-one match every waveform in a continuous world.
  Text's input is countable, so a lossless correspondence exists — the merge table is a ready-made construction.
  So do not ask why audio coding cannot be lossless; ask whether the distortion at this bitrate is acceptable.
</p>
<div class="acc" data-t="Optional · Second pass: the boundary between lossless and lossy" data-badge="Optional">
  <div class="acc-body">
    <p>
      Read this on the second pass. A countable set can be packed into sequences of finite codes; an uncountable set cannot.
      Text is the former, so losslessness holds mathematically. Audio waveforms are the latter, so any finite bitrate has a distortion floor above zero, and lower bitrate raises that floor.
      Low bitrate sounding like phone quality is not a training failure — the floor at that bitrate is simply there.
    </p>
  </div>
</div>

<h3>5. Pre-tokenization: merges happen only inside chunks</h3>
<p class="bridge">
  <strong>Connecting back:</strong> the last section confirmed text can be lossless, provided the split rules behave.
  <strong>What this section adds:</strong> pre-tokenization — first use rules to cut text into chunks, then merge only within chunks.
  <strong>How to read it:</strong> the rule itself is one sentence, but the five split examples below must be checked one by one; many of the model's "silly" spelling and arithmetic errors root here.
</p>
<p>
  Merging happens only inside pre-tokenized segments, whose boundaries are set by one regex. The vertical bar is left-to-right OR, and the first branch that matches wins,
  so branch order itself carries information. Letter and digit classes each consume their own, so mixed letter-digit writing is always split into two — the key to the vocabulary not degenerating.
</p>

<h4>5.1 Five numbers showing why you must cut first</h4>
<p>Each row below is the split result from actually running the real rule, with literally written test strings you can re-check:</p>
<table class="tbl small">
  <thead><tr><th>Input</th><th>Split result</th><th>Chunks</th><th>Why this way</th></tr></thead>
  <tbody>
    <tr><td><code> strawberry</code></td><td><code>[" strawberry"]</code></td><td>1</td><td>space is absorbed by the following word</td></tr>
    <tr><td><code> 1234567890</code></td><td><code>[" ", "123", "456", "789", "0"]</code></td><td>5</td><td>digit branch takes at most 3 digits</td></tr>
    <tr><td><code>x = 3.14159;</code></td><td><code>["x", " =", " ", "3", ".", "141", "59", ";"]</code></td><td>8</td><td>each side of decimal point is its own chunk</td></tr>
    <tr><td><code>I'm not</code></td><td><code>["I", "'m", " not"]</code></td><td>3</td><td>contraction branch comes first</td></tr>
    <tr><td><code>  \n  indented</code></td><td><code>["  \n", " ", " indented"]</code></td><td>3</td><td>indent and newline bound into one chunk</td></tr>
  </tbody>
</table>
<p>
  Row five's literal input is two spaces, a newline, two spaces, then indented; the table writes it with escaped newline notation.
</p>
<p>
  <strong>Why limit digits to 3?</strong> This is a publicly explained design: make digit IDs right-aligned and grouped by 3,
  so at least complete three-digit numbers and thousands separators can be represented. Side effect: the model never learns a whole long number as one ID,
  so it has no positional sense for long numbers and reversing a digit string collapses immediately.
</p>

<h4>5.2 Three design invariants</h4>
<ol>
  <li><strong>Bounded digits</strong>: a chunk carries at most 3 digits; digit count and position map globally fixed.</li>
  <li><strong>Space travels with following word</strong>: spaces are not their own IDs but stick to the following word, preserving leading-space information.</li>
  <li><strong>Letters and digits do not cross</strong>: letters consume only letters, digits only digits; mixed writing always splits, preventing cross-category merges.</li>
</ol>

<h4>5.3 Boundary handling: who handles what</h4>
<ul>
  <li><strong>Contraction branch first</strong>: otherwise contractions are treated as standalone punctuation, and indent + newline cannot learn into one ID.</li>
  <li><strong>Indent and newline bound together</strong>: so code-block indentation IDs are stable.</li>
  <li><strong>Punctuation forms chunks</strong>: punctuation plus following newline form a chunk; the preceding optional space is the "space sticks to following word" reason.</li>
  <li><strong>Finest-grained lookahead</strong>: it deliberately consumes only the first of the last two spaces, leaving the final space for the next chunk to stick to a word.
      Construct a one-space vs two-space contrast to verify; the extra space is emitted alone precisely to attach to the following word.</li>
</ul>

<h3>6. Why models are silly about spelling, reversal, and addition</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you know merges happen only within chunks drawn by pre-tokenization.
  <strong>What this section adds:</strong> revisit a batch of classic "why so dumb" symptoms and find their root.
  <strong>How to read it:</strong> this is the application check on earlier sections. For each symptom, first judge yourself "is this caused by tokenization?" then read the answer.
</p>
<p>
  The common structure: <strong>the task needs to operate inside an ID, but tokenization defined the ID as an indivisible atom.</strong>
</p>

<h4>6.1 Spelling and letter counting</h4>
<p>
  Common whole words are one segment at pre-tokenization and often one ID in the vocabulary.
  So for counting tasks the model sees a single vector with no input signal telling it how many letters that vector contains.
  Such tasks require the model to additionally unpack the ID back into letters, and the pretraining objective never taught that unpacking directly — it can only guess via indirect memorization.
</p>

<h4>6.2 Reversing strings</h4>
<p>
  Reversal requires moving characters between positions, but the unit moved is the ID, far coarser than a character, and intra-word split points depend on the original text.
  The model must split then rearrange, and training text contains almost no examples of outputting a word backwards.
  Short strings are often cut small enough to cope; slightly longer ones start collapsing — that length-threshold phenomenon is the most convincing evidence.
</p>

<h4>6.3 Simple arithmetic</h4>
<p>Arithmetic fails for two layers, of which tokenization is only the first:</p>
<ol>
  <li><strong>Representation layer</strong>: numbers are split in groups of three, right-aligned. The ones digit's relative position differs across IDs, while carry is essentially cross-boundary alignment — and boundaries are fixed by rule.</li>
  <li><strong>Algorithm layer</strong>: even with perfect representation, the model must learn a per-digit loop, while one forward pass is parallel over all positions — naturally good at parallel, bad at serial dependency.</li>
</ol>
<p>
  The practical conclusion: do not ask the model for exact arithmetic on long digit strings — use tools. Nor expect it to count exactly how many IDs it emitted; that is the same class of problem.
</p>

<h4>6.4 When these dumb questions actually work</h4>
<p>Conversely, several task types are not blocked by tokenization — do not generalize too broadly:</p>
<ul>
  <li><strong>Tasks needing no intra-letter information</strong>: semantic retrieval, topic classification, compressing a sentence into a vector.</li>
  <li><strong>Long tail of rare words</strong>: byte fallback means rare names and technical terms can still be spelled out, though costing more IDs.</li>
  <li><strong>Code and math symbols</strong>: code has high ID density because indentation, brackets, and identifier suffixes are highly repetitive short patterns.</li>
</ul>

<h3>7. Vocabulary size is a trade-off</h3>
<p class="bridge">
  <strong>Connecting back:</strong> you have seen how the cut directly changes model behavior.
  <strong>What this section adds:</strong> the vocabulary-size hyperparameter — the engineering trade-offs of increasing or decreasing it.
  <strong>How to read it:</strong> watch only "average segments," the conversion coefficient between length, cost, and context capacity.
</p>
<table class="tbl">
  <thead><tr><th>Choice</th><th>Benefit</th><th>Cost</th></tr></thead>
  <tbody>
    <tr><td>Larger vocabulary</td><td>Shorter sequences, more content in context, faster training</td><td>Both-end parameters grow, rare IDs undertrained</td></tr>
    <tr><td>Smaller vocabulary</td><td>Fewer parameters, each ID more frequent</td><td>Longer sequences, higher pairwise compute cost</td></tr>
    <tr><td>Pure bytes</td><td>No rare characters, fair across languages</td><td>Very long sequences, slower training and inference</td></tr>
  </tbody>
</table>
<p>
  Vocabulary size directly determines parameter count at both ends. At common hidden dimensions, growing vocabulary from tens of thousands to 200k can take these two terms
  from a few hundred million to over a billion — a few to twenty-plus percent of total model parameters, worth its own line in the cost table.
</p>

<h4>7.1 Average segments is the only number to remember</h4>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Definition and conversion</h4>
  <p>
    Average segments means: on average how many IDs a word or character is cut into.
    It is the conversion coefficient connecting text length to billing and context length. Cost = ID count ÷ 1 million × unit price, and ID count = word count × average segments.
  </p>
  <p>
    Measured values: English about a quarter ID per character, Chinese on a Chinese-friendly vocabulary about 0.6–0.8, on an English-dominant vocabulary often 1.5–2.2.
    So the same meaning in Chinese can cost 2–4× more on an English-dominant vocabulary — not different pricing, just worse tokenization efficiency.
  </p>
  <p>
    Context likewise: characters that fit = window IDs ÷ IDs per character.
    For a very large window, the three cases fit about 500k characters in English, 180k with a Chinese-friendly vocabulary, and 60k with an English-dominant vocabulary — under one eighth of the first.
  </p>
  <table class="tbl small">
    <thead><tr><th>Language and vocabulary</th><th>IDs per character</th><th>Characters in a large window</th><th>Intuition</th></tr></thead>
    <tbody>
      <tr><td>English</td><td>about a quarter</td><td>about 500k</td><td>baseline</td></tr>
      <tr><td>Chinese-friendly vocabulary</td><td>about 0.7</td><td>about 180k</td><td>a bit under half of English</td></tr>
      <tr><td>English-dominant vocabulary</td><td>about 2</td><td>about 60k</td><td>under one eighth</td></tr>
    </tbody>
  </table>
  <p>
    Now the "3× becomes 9×" account: 10,000 Chinese characters is about 6,000 IDs on a Chinese-friendly vocabulary and about 18,000 on an English-dominant one — 3× length.
    But pairwise compute grows with length squared, and 3² = 9, so that 3× length brings about 9× compute, 3× cache, and 3× billing.
  </p>
  <table class="tbl small">
    <thead><tr><th>Case</th><th>ID count</th><th>Pairwise compute</th><th>Cache and billing</th></tr></thead>
    <tbody>
      <tr><td>Chinese-friendly vocabulary</td><td>6,000</td><td>1×</td><td>1×</td></tr>
      <tr><td>English-dominant vocabulary</td><td>18,000</td><td>about 9×</td><td>about 3×</td></tr>
    </tbody>
  </table>
  <p>
    The highest-value move for long context is often switching vocabulary, not switching model. Lowering average segments turns into several times the effective context at the same budget.
  </p>
</section>
<p>
  <strong>Rule-of-thumb quick reference</strong>: English about a quarter, Chinese-friendly about 0.7, code about 0.3, pure digits about 0.4.
  Do not memorize these — measure once on your own corpus in Appendix F's E2.
</p>
<div class="flow">
  <div class="nd">Raw text</div><div class="ar">→</div>
  <div class="nd">Pre-tokenization</div><div class="ar">→</div>
  <div class="nd">Merge rules</div><div class="ar">→</div>
  <div class="nd hi">ID sequence</div><div class="ar">→</div>
  <div class="nd">Table lookup into vectors</div>
</div>
<p>
  In the flow chart pre-tokenization is a separate step, not part of merging, but implementations often write them in the same function.
  When debugging a wrong split, the order is always: print pre-tokenized segments first, then merged IDs.
</p>

<h3>8. Special tokens and templates</h3>
<p>Besides natural text, the vocabulary contains a class of control IDs that decide how the model tells who is speaking:</p>
<table class="tbl small">
  <thead><tr><th>Token</th><th>Role</th><th>Easy trap</th></tr></thead>
  <tbody>
    <tr><td>Sequence boundary</td><td>Mark the end</td><td>Forgetting to add it in data means the model never stops</td></tr>
    <tr><td>Role markers</td><td>Label who is speaking</td><td>Training template must match inference exactly — one space off costs points</td></tr>
    <tr><td>Padding</td><td>Align batch length</td><td>Many models use the same ID as end-of-sequence; set it explicitly or loss gets contaminated</td></tr>
    <tr><td>Tool call</td><td>Structured output, function calling</td><td>Parser and template must be designed as a pair</td></tr>
  </tbody>
</table>
<p>
  The template is part of the tokenizer's assets. Printing it out and looking is the fastest step for debugging why fine-tuning has no effect.
</p>
<p>
  One detail you must know: special tokens occupy ID space. Later-added special tokens were not in the original statistics,
  so when trimming the vocabulary you must use the count that includes them, or inference will go out of range.
</p>

<h3>9. 5 Chat template: why the same answer gets cut into different tasks</h3>
<p>
  A chat model receives not a set of bare messages but a sequence with special tokens. Boundaries of system, user, and assistant messages are encoded into text;
  if fine-tuning computes loss only on the assistant part, the model learns how to answer, not how to memorize the user's question as an answer.
</p>
<table class="tbl small">
  <thead><tr><th>Layer</th><th>Example</th><th>Symptom when mismatched</th></tr></thead>
  <tbody>
    <tr><td>Message structure</td><td>system first, user middle, assistant last</td><td>Model treats system instructions as user question; role boundaries muddled</td></tr>
    <tr><td>Special tokens</td><td>control tokens for start and end</td><td>Generation will not stop, or emits control markers verbatim</td></tr>
    <tr><td>Training labels</td><td>loss only on assistant part</td><td>Model repeats prompt; training score drops but answers worsen</td></tr>
    <tr><td>Inference template</td><td>same format for training and deployment</td><td>Training set looks great, real conversation degrades when template changes</td></tr>
  </tbody>
</table>

<h3>10. Three training-data formats</h3>
<table class="tbl">
  <thead><tr><th>Stage</th><th>Data shape</th><th>How loss is computed</th></tr></thead>
  <tbody>
    <tr><td>Pretraining</td><td>Continuous text</td><td>All positions counted</td></tr>
    <tr><td>Instruction fine-tuning</td><td>Role dialogue</td><td>Only assistant IDs counted, or model learns to generate user questions</td></tr>
    <tr><td>Preference optimization</td><td>Prompt plus two answers</td><td>Compare likelihood difference of two complete answers</td></tr>
    <tr><td>Reinforcement learning</td><td>Prompt only, reward from rules or model</td><td>Sample several answers, weight by reward</td></tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>The three most expensive things in data engineering</h4>
  <ol>
    <li><strong>Contamination</strong>: test set mixed into training. Model gets stronger on the leaderboard, real ability unchanged. Do overlap detection on both.</li>
    <li><strong>Duplication</strong>: the same document appearing multiple times makes the model memorize it. Use near-dedup, typically removing 10%–40%.</li>
    <li><strong>Label quality</strong>: one wrong example does more damage than ten correct ones do good. Prefer a little clean data over lots of noise.</li>
  </ol>
</section>

<h3>11. Tokenization beyond text: audio discretization</h3>
<p class="bridge">
  <strong>Connecting back:</strong> the text line is complete at this point.
  <strong>What this section adds:</strong> carry the same "cutting" idea to audio and see what extra trouble appears.
  <strong>How to read it:</strong> this section sets up crossfade-style audio tasks; it is loosely coupled to the text part, read as needed.
</p>
<p>
  Turning a continuous waveform into a discrete ID sequence is the same kind of thing as turning text into an integer sequence.
  The only difference is whether the input is countable or continuous — Section 4 drew that line clearly.
</p>

<h4>10.1 The three-stage structure of neural audio codecs</h4>
<p>
  The structure maps directly onto text tokenization:
</p>
<div class="flow">
  <div class="nd">Continuous waveform</div><div class="ar">→</div>
  <div class="nd">Encoder into continuous representation</div><div class="ar">→</div>
  <div class="nd hi">Layer-by-layer quantization into IDs</div><div class="ar">→</div>
  <div class="nd">Decoder reconstructs waveform</div>
</div>
<p>
  The text side corresponds exactly: original text becomes bytes, bytes become IDs through merges. The quantization step in the middle is unique to audio because text is already discrete.
  Merging corresponds to nearest-neighbor lookup — both find the most similar item in a learned codebook.
</p>
<p>
  <strong>Compute raw bitrate first, then look at compression ratio</strong>: phone-quality mono is about 48 kilobytes per second.
  A low-bitrate setting compresses that to about 1/60. Converted, each frame is exactly a sum of a few small codebooks each carrying 10 bits of information.
  This is the same account as the text side: codebook layers correspond to vocabulary size, frames per second to average segments.
  For streaming applications check bitrate first, then whether distortion is acceptable — the same move as checking ID count before judging quality when choosing a tokenizer.
</p>

<h4>10.2 Why you must eat the residual layer by layer</h4>
<p>
  Residual means: quantize the main component first, then keep quantizing the remaining difference, layer by layer.
  What is transmitted is only each layer's ID. Why layers? SoundStream's original paper (Zeghidour et al.,
  <a href="https://arxiv.org/abs/2107.03312" target="_blank" rel="noopener">SoundStream: An End-to-End Neural Audio Codec</a>, arXiv:2107.03312)
  puts it plainly: at low bitrate each frame carries about 80 bits of information; a single codebook would need 2^80 codewords, obviously impossible to store, so it must split into several small codebooks.
  EnCodec's low-bitrate setting (Défossez et al.,
  <a href="https://arxiv.org/abs/2210.13438" target="_blank" rel="noopener">High Fidelity Neural Audio Compression</a>, arXiv:2210.13438)
  uses 8 codebooks per frame with 1,024 entries each — exactly 2^10 per book, so 80 bits per frame, times 75 frames per second gives the published low bitrate.
</p>
<p class="small">
  Source note: residual quantization from SoundStream (Zeghidour et al., arXiv:2107.03312); low-bitrate configuration from EnCodec (Défossez et al., arXiv:2210.13438).
</p>

<h4>10.3 Item-by-item comparison with text tokenization</h4>
<table class="tbl small">
  <thead><tr><th>Dimension</th><th>Text merging</th><th>Audio quantization</th></tr></thead>
  <tbody>
    <tr><td>Input space</td><td>Countable</td><td>Continuous</td></tr>
    <tr><td>Discretization step</td><td>Encoding lossless</td><td>Encoding + quantization lossy</td></tr>
    <tr><td>How codebook is learned</td><td>Count frequency, no gradient</td><td>Clustering + backprop, with gradient</td></tr>
    <tr><td>Selection criterion</td><td>Max frequency</td><td>Min distance</td></tr>
    <tr><td>Residual structure</td><td>Unmerged adjacency relations</td><td>Explicit residual vectors</td></tr>
    <tr><td>Budget hyperparameter</td><td>Vocabulary size</td><td>Number of active codebook layers</td></tr>
    <tr><td>Can it be lossless?</td><td>Yes</td><td>No</td></tr>
    <tr><td>Failure samples</td><td>Random strings, rare names</td><td>High-frequency hiss, reverb tails, percussive transients</td></tr>
  </tbody>
</table>
<p>
  The key row is the budget hyperparameter. During audio training, later codebook layers are randomly dropped,
  so one model can run at different bitrate settings. This is the same thing as one vocabulary giving different average segments on different texts.
</p>

<h4>10.4 The key differences</h4>
<p>Three things differ — if you cannot state them clearly you can only say "they are a bit alike"; stating them clearly is understanding:</p>
<ol>
  <li><strong>The residual's type differs</strong>: text's is combinatorial, audio's is vectorial. The former is a discrete graph structure, the latter a projection in continuous space.</li>
  <li><strong>The learning signal differs</strong>: text is gradient-free frequency statistics, tens of minutes per training run. Audio needs end-to-end backprop, costing orders of magnitude more. That is why text tokenizers are computed while audio encoders are trained.</li>
  <li><strong>The direction of adding layers differs</strong>: in text, more merges mean a longer representation. In audio, more codebook layers mean finer residuals. Both are called layers, but a layer means completely different things.</li>
</ol>
<p>
  A minimal runnable residual-quantization demo is in Appendix F's ideas section: train no network, use only a random codebook,
  and you can watch residuals being eaten quickly in the first few layers and why random codebooks fail in later layers.
  In a real encoder residuals decrease monotonically because each layer is trained on that layer's real residual.
</p>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Taking a small task as an example: is it worth it? Compute three accounts first</h4>
  <p>
    There are two possible routes using tokenization; conclusion first: <strong>one is very worthwhile, the other probably unnecessary.</strong>
  </p>
  <dl class="kv">
    <dt>Route 1 · Worth doing</dt>
    <dd>
      <strong>Discretize continuous features into text IDs</strong>, then use an off-the-shelf text model for conditional generation.
      Bin each dimension into several levels, one ID per level, so rendering a spectrum becomes predicting a string of IDs.
      Benefit: reuse a mature model's entire pipeline without training your own encoder. Cost: resolution limited by bin count, so only suitable for tasks where a rough target suffices.
    </dd>
    <dt>Route 2 · Probably unnecessary</dt>
    <dd>
      <strong>Train your own audio encoder as a tokenizer.</strong>
      Not recommended for small tasks. It needs end-to-end training on massive audio, while a small task demands neither high-fidelity reconstruction nor open-domain generalization.
      A fixed-dimension regression head predicting features directly is usually more accurate and cheaper than discretization plus generation.
    </dd>
    <dt>Route 3 · Most valuable in the report</dt>
    <dd>
      <strong>Use average segments as an explicit metric when writing up.</strong>
      Whichever route you take, measure once how many IDs each feature value costs.
      That is the best kind of thing in application materials: a quantity you defined yourself, measured yourself, and that changes with bin count,
      letting you explain in one sentence why you chose that number of bins.
    </dd>
  </dl>
  <p>
    <strong>One-line summary</strong>: the core of tokenization is choosing a discretization so the subsequent model only has to learn as little as possible.
    Text uses merging because it is cheap, reproducible, and nearly lossless. Audio uses quantization because the input is continuous and there is no choice.
  </p>
</section>

<h3>12. Module glossary</h3>
<ul>
  <li><span class="t" data-tterm="Tokenizer" data-d="The component mapping strings to integer sequences and back; vocabulary and merge rules are trained.">Tokenizer</span>、<span class="t" data-tterm="Vocabulary size" data-d="Vocabulary size, determines parameter count at both ends, usually tens of thousands to 200k.">Vocabulary size</span>。</li>
  <li><span class="t" data-tterm="Sequence packing" data-d="Joining several short samples into one fixed-length sequence to reduce padding waste, taking care not to leak across samples.">Sequence packing</span>、<span class="t" data-tterm="Loss mask" data-d="Masking IDs in the loss that are not target parts, e.g. user questions.">Loss mask</span>。</li>
  <li><span class="t" data-tterm="Chat template" data-d="Rendering rules from role messages to a string.">Chat template</span>、<span class="t" data-tterm="Contamination" data-d="Test data appearing in training, inflating evaluation.">Data contamination</span>。</li>
  <li><span class="t" data-tterm="Code point" data-d="An abstract character number, ranging up to over a million.">Code point</span>、<span class="t" data-tterm="UTF-8" data-d="Variable-length encoding of code points into 1–4 bytes; a Chinese character takes 3 bytes.">Variable-length encoding</span>、<span class="t" data-tterm="Pre-tokenization" data-d="Cutting text into chunks by rules before merging; merges happen only inside chunks.">Pre-tokenization</span>。</li>
  <li><span class="t" data-tterm="Merge rank" data-d="The order in which a merge rule was learned; applied from smallest rank first at inference.">Merge rank</span>、<span class="t" data-tterm="Fertility" data-d="How many IDs a word or character is cut into on average, the conversion coefficient between length and cost.">Average segments</span>。</li>
  <li><span class="t" data-tterm="Residual quantization" data-d="Layer-by-layer approximating the residual with smaller codebooks; bitrate is frame rate times each codebook's information.">Residual quantization</span>、<span class="t" data-tterm="Codebook" data-d="The set of codewords of a quantizer, usually a power of two in size; IDs correspond to bitrate.">Codebook</span>、<span class="t" data-tterm="Frame rate" data-d="How many frames of IDs the encoder outputs per second.">Frame rate</span>。</li>
</ul>


<div class="acc" data-t="Paper and pencil: hand-compute BPE pair frequencies and merge compression" data-badge="Grab a pen">
  <div class="acc-body">
    <p><strong>Setup</strong>: simulate byte-pair encoding (BPE)'s first two greedy merges and compression ratio on a small toy frequency table:</p>
    <p>
      Word frequencies: <code>"low": 5, "lower": 2, "newest": 6, "widest": 3</code>.<br/>
      Character split init (append word boundary marker <code>_</code>):<br/>
      <code>l o w _</code> (freq 5)<br/>
      <code>l o w e r _</code> (freq 2)<br/>
      <code>n e w e s t _</code> (freq 6)<br/>
      <code>w i d e s t _</code> (freq 3)
    </p>
    <ol>
      <li><strong>Count global frequency of all adjacent character pairs</strong>:
        <ul>
          <li><code>(e, s)</code>: in <code>newest</code> (6) and <code>widest</code> (3), total \(6 + 3 = 9\).</li>
          <li><code>(s, t)</code>: in <code>newest</code> (6) and <code>widest</code> (3), total \(6 + 3 = 9\).</li>
          <li><code>(l, o)</code>: in <code>low</code> (5) and <code>lower</code> (2), total \(5 + 2 = 7\).</li>
          <li><code>(o, w)</code>: in <code>low</code> (5) and <code>lower</code> (2), total \(5 + 2 = 7\).</li>
          <li><code>(e, w)</code>: only in <code>newest</code>, total 6.</li>
        </ul>
      </li>
      <li><strong>First highest-frequency merge</strong>: highest is 9, choose <code>(e, s) \to es</code> by dictionary order. Vocabulary gains subword <code>es</code>.</li>
      <li><strong>Update vocabulary and do the second merge</strong>:
         after update pair <code>(es, t)</code> appears in <code>newest</code> (6) and <code>widest</code> (3), total 9. Highest merge is <code>(es, t) \to est</code>.
      </li>
      <li><strong>Compute sequence compression (example "newest")</strong>:
        <ul>
          <li>Before merges: <code>[n, e, w, e, s, t]</code>, 6 tokens.</li>
          <li>After two merges: <code>[n, e, w, est]</code>, shrunk to 4 tokens.</li>
          <li>Sequence length reduction: \[ \frac{6 - 4}{6} = \frac{2}{6} \approx 33.3\% \]</li>
        </ul>
      </li>
    </ol>
    <p><em>What you should notice</em>: BPE's essence is greedy coding compression. Each merge compresses the most frequently co-occurring contiguous subsequence into a single integer ID. That directly lowers the Transformer's input sequence length \(T\), and the quadratic compute \(\mathcal{O}(T^2)\) drops by the square of that factor.</p>
  </div>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Growing vocabulary from tens of thousands to 200k, what are the two most direct consequences?</p>
  <ul class="opts">
    <li>Inference slows down and overfitting gets easier</li>
    <li data-ok>Fewer IDs for the same text, but both-end parameters grow</li>
    <li>Cross-entropy loss is guaranteed to rise</li>
    <li>Special tokens are no longer needed</li>
  </ul>
  <p class="why">
    A bigger vocabulary means each ID covers more characters on average, so sequences shorten, but parameters at both ends grow and rare IDs are undertrained.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">During instruction fine-tuning you forget to mask loss on user questions. What happens?</p>
  <ul class="opts">
    <li>No effect, the model ignores it automatically</li>
    <li>Training throws an error directly</li>
    <li data-ok>The model also learns to generate user questions, showing as self-questioning or role confusion</li>
    <li>Only the loss number grows, performance unchanged</li>
  </ul>
  <p class="why">
    Loss tells the model what to imitate. Including user questions teaches it to imitate the user. The correct approach computes loss only on assistant segments.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Same content, 100 English words vs 100 Chinese words — Chinese usually costs more. Why?</p>
  <ul class="opts">
    <li>Chinese code points are longer</li>
    <li data-ok>Mainstream vocabularies are trained mostly on English, so Chinese average segments is higher and the same meaning needs more IDs</li>
    <li>Chinese models are bigger</li>
    <li>It is the vendor's pricing strategy, unrelated to tokenization</li>
  </ul>
  <p class="why">
    IDs are the basic unit of billing and context. Merge frequency follows the language distribution of the corpus, so on an English-heavy vocabulary Chinese is cut more finely.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Text merging can be lossless while audio quantization is always lossy. What is the most fundamental reason?</p>
  <ul class="opts">
    <li data-ok>Text input is countable while continuous waveform space is continuous. A finite codebook cannot one-to-one match a continuous set</li>
    <li>Text vocabularies are bigger than audio codebooks</li>
    <li>Text has no noise while audio does</li>
    <li>Because merging is a lossless algorithm and quantization is a lossy algorithm</li>
  </ul>
  <p class="why">
    The real dividing line is countability. Enlarging the vocabulary cannot create losslessness. Noise is only a perceptual explanation, not the mathematical cause. The last option treats the conclusion as the cause.
  </p>
</div>



<div class="acc" data-t="Deep dive: when should you train your own tokenizer?" data-badge="Optional">
  <div class="acc-body">
    <p><strong>Train your own</strong>: domain text differs greatly from general corpus and you have enough data to retrain the whole model.</p>
    <p><strong>Do not train your own</strong>: you are only fine-tuning. Changing the tokenizer invalidates all pretrained representations — you throw away everything pretraining bought you.</p>
    <p>Practical order: get things running with an off-the-shelf tokenizer, then measure average segments and cost, and only consider switching when the benefit is clear.</p>
    <p><strong>Three practical traps</strong>: corpus must already be pre-tokenized or learned rules cross boundaries they should not. Whether digits need separate handling depends on whether you want the model to learn digit-position alignment. When saving, store only the merge table, not the whole table — the former is over 10× smaller.</p>
  </div>
</div>

<div class="acc" data-t="Deep dive: byte mapping and three changes in larger vocabularies" data-badge="Advanced">
  <div class="acc-body">
    <p><strong>Why make that mapping?</strong> Because statistics must be done on text while raw bytes contain values unsafe to write to files. The approach builds a one-to-one mapping from bytes to printable non-whitespace symbols, so the whole vocabulary can be distributed as ordinary text.</p>
    <p><strong>What is it related to?</strong> Directly to losslessness: the table is another encoding of bytes to text and introduces no loss either. The special-symbol traces you see in vocabularies are this layer.</p>
    <p><strong>What did larger vocabularies change?</strong> Mainly three things: letter classes are split finer to distinguish case forms; combining marks are explicitly included in letter classes, decisive for combining scripts; many non-English high-frequency fragments were added, lowering average segments in many languages by about a third. Note digit rules differ, so do not carry over the "at most a few digits per ID" conclusion across vocabularies.</p>
    <p><strong>Implication for selection</strong>: bigger vocabulary means shorter ID sequences for the same text. But context-window conversion must be redone — character counts differ across vocabularies.</p>
  </div>
</div>
<div class="quiz quiz-blank" data-ans="2.5" data-tol="0.05">
  <div class="qlabel">Fill in · Work it out</div>
  <p class="q">A raw test corpus has 100 characters. After encoding with a trained BPE tokenizer, the token sequence length shrinks to 40 tokens. What is the compression ratio (original characters / tokens) on this corpus? (Enter a decimal, e.g. 2.5)</p>
  <div class="blank-wrap">
    <input type="text" class="blank-input" placeholder="Enter compression ratio and click submit to check..." />
    <button class="blank-btn">Submit</button>
    <span class="blank-feedback"></span>
  </div>
  <p class="why">
    Compression ratio = \(\frac{\text{chars}}{\text{tokens}} = \frac{100}{40} = 2.5\) chars/token. Modern mainstream LLMs (e.g. LLaMA-3, Qwen-2.5) have BPE vocabularies of 100k–150k, with average compression on multilingual corpora usually between 2.5 and 4.0.
  </p>
</div>


`

});
