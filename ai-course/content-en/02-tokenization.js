/* content-en/02-tokenization.js — Module 02: Tokenizer and data */

COURSE.registerEn({

  id: "m2",

  title: "Tokenizer & Data",

  tags: ["Core", "Engineering", "Must do"],

  body: String.raw`
<p class="lead">
  A large language model (LLM) has never seen a letter or a word—it only sees integer IDs. Hand it <code>The capital of France is</code>, and a <span class="t" data-tterm="Tokenizer" data-d="The component mapping strings to integer token ID sequences and back using a learned vocabulary and merge rules.">tokenizer</span> slices the string into pieces like <code>"The"</code> · <code>" capital"</code> · <code>" of"</code> · <code>" France"</code> · <code>" is"</code> and hands the model five numbers. Where those cuts land controls your API bill, how many pages fit inside the context window, and even why frontier models stumble when asked to count the <code>r</code>'s in <code>"strawberry"</code>.
</p>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>The puzzle: why brilliant models make baffling character-level mistakes</h4>
  <p>
    An LLM can explain quantum mechanics or solve a multi-step math problem yet fail to count the letters in <code>"strawberry"</code>.
    The culprit is usually not reasoning—it is <strong>tokenization</strong>. When a whole word is collapsed into one integer ID (or a handful of multi-letter chunks),
    the model never sees the individual letters in its input and has to recall the spelling from memory.
  </p>
  <table class="tbl small">
    <thead><tr><th>Failure symptom</th><th>Real cause at the tokenization layer</th><th>Can a bigger model fix it?</th></tr></thead>
    <tbody>
      <tr><td>Cannot count letters in a word</td><td>Common whole words occupy <strong>1 ID</strong> (or 2–3 multi-letter chunks); letter-level splits never appear in input</td><td>Only indirectly via chain-of-thought spelling, not raw scale</td></tr>
      <tr><td>Reversing a string fails</td><td>IDs are <strong>indivisible atoms</strong>; no direct input signal for permuting characters inside an atom</td><td>Mostly no</td></tr>
      <tr><td>Multi-digit arithmetic slips</td><td>In many models, digits are grouped in <strong>chunks of up to 3 left-to-right</strong>, scrambling place-value alignment across lengths</td><td>Improves, but representation friction remains</td></tr>
      <tr><td>Struggles to copy long random strings</td><td>Random strings have no high-frequency merges, falling back to unmerged single-character or byte tokens</td><td>Only partially</td></tr>
    </tbody>
  </table>
  <p><strong>The model's basic atom is the token ID—neither the character nor the word. Grasp that single fact and an entire family of mysterious LLM quirks snaps into focus.</strong></p>
</section>

<h3>1. From Unicode code points to UTF-8 bytes</h3>
<p class="bridge">
  Before merging common words into tokens, a tokenizer needs a base alphabet that can represent any symbol in any language on Earth—without leaving a single rare character stranded.
</p>
<p>
  Modern tokenizers start not with letters or words, but with raw <strong>bytes</strong>. Why? Unicode defines over <strong>1.1 million</strong> possible <span class="t" data-tterm="Code point" data-d="An abstract integer assigned to a single Unicode character, spanning 1,114,112 possible values (with ~173,000 characters assigned in Unicode 18.0).">code points</span> (<code>U+0000</code> to <code>U+10FFFF</code>, with roughly 173,000 characters assigned as of Unicode 18.0), whereas there are only <strong>256</strong> possible byte values.
  Building an embedding table directly over 172,000+ code points would leave rare symbols seen only a handful of times—turning their learned vectors into noise. Starting from <span class="t" data-tterm="UTF-8" data-d="A variable-length byte encoding that represents any Unicode code point in 1 to 4 bytes (1 for ASCII, 2 for accented Latin, 3 for common Chinese, 4 for most modern emoji).">UTF-8</span> bytes keeps the base alphabet tiny, universal, and impossible to break with an "unknown character."
</p>

<h4>1.1 Why "one visible character" can hide multiple code points</h4>
<p>
  What looks like one letter on screen is not always one number inside a computer. The accented letter <code>é</code> can be stored as a single precomposed code point (<code>U+00E9</code>) <em>or</em> as two separate code points—plain <code>e</code> (<code>U+0065</code>) followed by a combining acute accent (<code>U+0301</code>)—that print identically. Operating at the byte level lets a tokenizer handle every script and combining mark without dropping characters—though without Unicode normalization (such as NFC, used by Gemma 3 and DeepSeek-V3 but not OpenAI's <code>tiktoken</code>), those two visually identical forms yield different byte sequences and different token IDs.
</p>

<h4>1.2 Variable-length UTF-8: 1 to 4 bytes per code point</h4>
<p>
  UTF-8 gives frequent ASCII characters short encodings and rarer ranges longer ones:
</p>
<table class="tbl small">
  <thead><tr><th>Example</th><th>Unicode code point</th><th>UTF-8 bytes</th><th>Why it matters</th></tr></thead>
  <tbody>
    <tr><td><code>A</code> (ASCII letter)</td><td><code>U+0041</code></td><td>1 byte</td><td>Shortest possible base unit</td></tr>
    <tr><td><code>é</code> (accented Latin)</td><td><code>U+00E9</code></td><td>2 bytes</td><td>Double ASCII width before merging</td></tr>
    <tr><td><code>中</code> (common Chinese)</td><td><code>U+4E2D</code></td><td>3 bytes</td><td>Unmerged Chinese starts at 3 IDs per character</td></tr>
    <tr><td><code>😀</code> (modern emoji)</td><td><code>U+1F600</code></td><td>4 bytes</td><td>Pictorial emoji take 4 bytes (older symbols like <code>❤</code> take 3; composite emoji can take 7–25+)</td></tr>
  </tbody>
</table>
<p>
  This table sets the starting handicap in a per-token billing world: a common Chinese character starts as <strong>3 bytes</strong> (and most modern emoji start at <strong>4 bytes</strong>), whereas an English letter starts at <strong>1 byte</strong>. How much of that 3-byte handicap disappears depends on how many Chinese merges the tokenizer learns next.
</p>

<h4>1.3 Printable byte disguise: where GPT's mysterious <code>Ġ</code> comes from</h4>
<p>
  Ever opened a GPT-2, Llama 3/4, or Qwen vocabulary file and wondered why ordinary words are stored as <code>Ġthe</code> or <code>Ġcapital</code>? Raw bytes include invisible control characters (spaces, tabs, newlines, null bytes) that break plain-text files and string tools. GPT-2 introduced a clever one-to-one bijection mapping all 256 byte values to 256 printable, non-whitespace Unicode symbols: the humble space byte (<code>0x20</code>) wears the disguise <code>Ġ</code>, and a newline (<code>0x0A</code>) becomes <code>Ċ</code>. Because the mapping is strictly one-to-one, decoding restores the exact original bytes with zero loss.
</p>

<h3>2. Subword merging: Byte-Pair Encoding (BPE) and its rivals</h3>
<p class="bridge">
  Raw bytes represent every script on Earth without dropping a character, but they slice text far too finely—a single Chinese character costs 3 IDs, and an English paragraph turns into thousands of tokens.
</p>
<p>
  To shorten sequences without losing universality, most modern LLMs use <span class="t" data-tterm="Byte-Pair Encoding (BPE)" data-d="A greedy subword algorithm that starts from 256 bytes and iteratively merges the most frequent adjacent pair into a new token until reaching the target vocabulary size.">Byte-Pair Encoding (BPE)</span>.
  Start with the 256 base bytes. On each training round, count weighted occurrences of every adjacent pair in the corpus (so a word appearing 6 times contributes 6 to each of its pairs), fuse the single most frequent pair into a brand-new token ID, and repeat until the vocabulary hits its target size \(V\).
  Each learned rule receives a sequential <span class="t" data-tterm="Merge rank" data-d="The order in which a BPE merge rule was learned; during encoding, rules are always applied from lowest rank first.">merge rank</span>—and when encoding fresh text later, the tokenizer replays applicable merges strictly in rank order, lowest rank first.
</p>
<p>
  <strong>How large should the vocabulary be?</strong> Doubling a vocabulary from \(V\) to \(2V\) adds just \(1\) bit of information per token ID. At \(V = 65{,}536 = 2^{16}\), each ID carries \(16\) bits, so doubling to \(131{,}072 = 2^{17}\) raises bit-width by \(\frac{1}{16} = 6.25\%\). To break even on raw bits per message, total token count only needs to shrink by \(\frac{1}{\log_2 V + 1} = \frac{1}{17} \approx 5.9\%\)—though, as Section 6 shows, larger vocabularies still pay a hefty GPU memory bill in the embedding matrices.
</p>

<h4>2.1 Hand-trace BPE on a four-word corpus</h4>
<p>
  Watch BPE work on the classic four-word mini-corpus (appending a word-end marker <code>_</code> to each word):
  <code>"low"</code> (5), <code>"lower"</code> (2), <code>"newest"</code> (6), and <code>"widest"</code> (3).
  Splitting into individual symbols gives: <code>l o w _</code> (5), <code>l o w e r _</code> (2), <code>n e w e s t _</code> (6), <code>w i d e s t _</code> (3).
</p>
<p>
  Count every adjacent pair weighted by word frequency:
  <code>(e, s)</code> \(= 6 + 3 = 9\), <code>(s, t)</code> \(= 6 + 3 = 9\), <code>(t,&nbsp;_)</code> \(= 6 + 3 = 9\), <code>(w, e)</code> \(= 6 + 2 = 8\), <code>(l, o)</code> \(= 5 + 2 = 7\), <code>(o, w)</code> \(= 5 + 2 = 7\), <code>(e, w)</code> \(= 6\).
  Breaking the three-way tie at 9 alphabetically picks <code>(e, s)</code> first—and notice how merging <code>(e, s) → es</code> immediately turns <code>n e w e s t _</code> into <code>n e w es t _</code>, dropping <code>(w, e)</code>'s count from \(8\) down to \(2\).
</p>
<table class="tbl small">
  <thead><tr><th>Rank</th><th>Top adjacent pair</th><th>Count</th><th>New token</th><th>How <code>newest_</code> shrinks</th></tr></thead>
  <tbody>
    <tr><td>Init</td><td>—</td><td>—</td><td>single chars + <code>_</code></td><td><code>n · e · w · e · s · t · _</code> (7 tokens)</td></tr>
    <tr><td>1</td><td><code>(e, s)</code></td><td>9</td><td><code>es</code></td><td><code>n · e · w · es · t · _</code> (6 tokens)</td></tr>
    <tr><td>2</td><td><code>(es, t)</code></td><td>9</td><td><code>est</code></td><td><code>n · e · w · est · _</code> (5 tokens)</td></tr>
    <tr><td>3</td><td><code>(est, _)</code></td><td>9</td><td><code>est_</code></td><td><code>n · e · w · est_</code> (4 tokens — \(42.9\%\) shorter)</td></tr>
    <tr><td>4</td><td><code>(l, o)</code></td><td>7</td><td><code>lo</code></td><td><code>low_</code> and <code>lower_</code> begin merging too</td></tr>
  </tbody>
</table>
<p>
  Three takeaways jump right off that table: (1) frequent endings like <code>est_</code> graduate into single IDs while rare stems stay split; (2) applying merges in learned rank order is deterministic, so two tokenizers trained on different corpora slice the exact same word differently; and (3) frontier tokenizers trained on trillions of bytes run this exact same loop—just scaled up to 100,000+ merges.
</p>

<h4>2.2 Origin: from 1994 file compression to modern LLMs</h4>
<p>
  BPE was invented by Philip Gage in 1994 as a general-purpose file-compression algorithm, then adapted in 2016 by Sennrich, Haddow, and Birch for neural machine translation
  (<em>Neural Machine Translation of Rare Words with Subword Units</em>, ACL 2016, arXiv:1508.07909).
  GPT-2 (2019) added byte-level UTF-8 starting symbols and the printable-character bijection, creating the template almost every frontier model still uses.
</p>

<h4>2.3 Why greedy pairwise merging is not globally optimal</h4>
<p>
  BPE only inspects the single most frequent adjacent pair right now—never whether a different vocabulary slot would save more tokens overall. Compare adding <strong>one</strong> new vocabulary entry to a tiny 3-word corpus (47 characters total):
  <code>baaa</code> (9 times), <code>aaaa</code> (2 times), and <code>aaa</code> (1 time).
  Counting overlapping adjacent pairs, <code>(a, a)</code> appears \(2 \times 9 + 3 \times 2 + 2 \times 1 = 26\) times (firing \(14\) non-overlapping merges left-to-right), so greedy BPE merges <code>(a, a) → aa</code>. Now compare that against spending that same single vocabulary slot on the 4-letter whole word <code>baaa</code> (an optimal dictionary choice, not reachable in one pairwise merge):
</p>
<table class="tbl small">
  <thead><tr><th>Word × frequency</th><th>Greedy BPE: add <code>aa</code></th><th>Optimal 1-slot dictionary: add <code>baaa</code></th></tr></thead>
  <tbody>
    <tr><td><code>baaa</code> × 9</td><td><code>b · aa · a</code> (3 × 9 = 27)</td><td><code>baaa</code> (1 × 9 = 9)</td></tr>
    <tr><td><code>aaaa</code> × 2</td><td><code>aa · aa</code> (2 × 2 = 4)</td><td><code>a · a · a · a</code> (4 × 2 = 8)</td></tr>
    <tr><td><code>aaa</code> × 1</td><td><code>aa · a</code> (2 × 1 = 2)</td><td><code>a · a · a</code> (3 × 1 = 3)</td></tr>
    <tr><td><strong>Total tokens</strong></td><td><strong>33</strong> (saved 14)</td><td><strong>20</strong> (saved 27)</td></tr>
  </tbody>
</table>
<p>
  Why did the dictionary entry cut total tokens by 39.4% compared to greedy BPE (20 vs. 33—saving 27 tokens instead of 14)? Because each <code>aa</code> match shaves only <strong>1</strong> token (14 saved total), whereas each <code>baaa</code> match shaves <strong>3</strong> tokens across 9 occurrences (27 saved total). That limitation motivated probabilistic, top-down alternatives like Unigram.
</p>

<h4>2.4 Beyond BPE: WordPiece and Unigram (SentencePiece)</h4>
<p>
  BPE dominates GPT-4, Llama 3/4, and Qwen, but two major siblings power classic and open-weight models you will encounter everywhere:
</p>
<table class="tbl small">
  <thead><tr><th>Algorithm</th><th>How it builds the vocabulary</th><th>How it encodes new text</th><th>Famous models</th></tr></thead>
  <tbody>
    <tr><td><strong>Byte-level / SentencePiece BPE</strong></td><td>Bottom-up: start from 256 bytes (or Unicode chars + byte fallback), greedily merge the most frequent pair</td><td>Iteratively apply lowest-rank merge rule until no pair matches (marks spaces with <code>Ġ</code> or <code>▁</code>)</td><td>GPT-2/4/4o, Llama 3/4, Qwen 2.5/3, DeepSeek-V3; Llama 1/2, Mistral, Gemma 1–3 (SentencePiece BPE)</td></tr>
    <tr><td><strong>WordPiece</strong></td><td>Bottom-up: merge the pair maximizing the normalized co-occurrence score \(\frac{\text{count}(a,b)}{\text{count}(a)\,\text{count}(b)}\) (a proxy for likelihood gain)</td><td>Greedy longest-match-first from left to right (marks continuations with <code>##</code>, e.g. <code>play</code> + <code>##ing</code>)</td><td>BERT, DistilBERT, Electra</td></tr>
    <tr><td><strong>Unigram (SentencePiece)</strong></td><td>Top-down: start with a huge seed vocabulary and iteratively prune tokens that hurt corpus likelihood least</td><td>Find the single highest-probability segmentation via dynamic programming (Viterbi); marks spaces with <code>▁</code></td><td>T5, ALBERT, XLNet, mBART</td></tr>
  </tbody>
</table>
<p>
  Notice the trade-off: WordPiece favors strongly co-occurring pairs even if individual letters are rare; Unigram optimizes a genuine probabilistic objective over full segmentations and supports <em>subword regularization</em> (sampling alternate splits during training to make models tougher against typos).
</p>

<h3>3. Trainer, encoder, decoder, and the lossless boundary</h3>
<p class="bridge">
  Training builds the merge table once; at inference time, encoding and decoding must form an exact round-trip—a guarantee that holds for discrete text but breaks on continuous signals.
</p>
<p>
  Every tokenizer splits cleanly into three pieces: the <strong>trainer</strong> scans a corpus and emits the merge table; the <strong>encoder</strong> takes raw text plus that table and outputs integer IDs; the <strong>decoder</strong> maps IDs back to the exact original string.
  Crucially, BPE encoding is <strong>iterative</strong>, not single-pass: merging <code>(e, s) → es</code> creates the new adjacent pair <code>(es, t)</code>, which then triggers <code>(es, t) → est</code>. Encoding keeps firing the lowest-rank applicable rule until no pair matches any rule, and stops.
</p>
<p>
  There is one non-negotiable acceptance test for unnormalized byte-level tokenizers: <strong>encode followed by decode must reproduce the exact input string</strong>—including empty strings, trailing spaces, multi-byte UTF-8 characters, and emoji (tokenizers that apply NFC/NFKC normalization are lossless up to normalization).
</p>
<p>
  <strong>Why text tokenization is lossless while audio discretization never can be:</strong> Every BPE merge merely renames two adjacent discrete symbols, so expanding every ID back to bytes recovers the original string identically. Text lives in a <strong>countable</strong> discrete space, so an exact lossless bijection exists. Continuous audio waveforms live in an <strong>uncountable</strong> continuous space—no finite codebook and finite bitrate can represent every possible waveform one-to-one. So never ask why a neural audio codec is lossy; ask whether its distortion at a given bitrate is low enough for your ears.
</p>

<h3>4. Pre-tokenization: why you must cut before you merge</h3>
<p class="bridge">
  Let BPE merge freely across spaces and punctuation and your vocabulary quickly bloats with near-duplicates like <code>dog.</code>, <code>dog?</code>, and <code>dog!</code>.
</p>
<p>
  To prevent cross-boundary clutter, modern BPE pipelines first run <span class="t" data-tterm="Pre-tokenization" data-d="Splitting raw text into protected chunks with regex rules before BPE runs so merges never cross word, digit, or punctuation boundaries.">pre-tokenization</span>: a regular expression that carves raw text into protected chunks before any merge is allowed to fire. OpenAI's <code>cl100k_base</code> (GPT-4) uses six ordered branches (evaluated left-to-right, first match wins):
</p>
<table class="tbl small">
  <thead><tr><th>Priority</th><th>Pattern role</th><th>What it protects</th></tr></thead>
  <tbody>
    <tr><td>1</td><td>English contractions<br /><code>(?i:'s|'t|'re|'ve|'m|'ll|'d)</code></td><td>Keeps contractions intact as clean units instead of splitting off the apostrophe as punctuation</td></tr>
    <tr><td>2</td><td>Optional leading char + letters<br /><code>[^\r\n\p{L}\p{N}]?\p{L}+</code></td><td>Glues a single leading space (or punctuation char) onto the following word (<code>"&nbsp;strawberry"</code>) and stops letters from merging with digits</td></tr>
    <tr><td>3</td><td>Digits capped at 1–3<br /><code>\p{N}{1,3}</code></td><td>Slices numbers left-to-right into chunks of at most 3 digits so huge numbers do not bloat the vocabulary</td></tr>
    <tr><td>4</td><td>Optional space + punctuation + newlines<br /><code>[ ]?[^\s\p{L}\p{N}]+[\r\n]*</code></td><td>Keeps punctuation separate from words (e.g., <code>"&nbsp;="</code>) while binding punctuation cleanly to trailing line breaks</td></tr>
    <tr><td>5</td><td>Whitespace + newlines<br /><code>\s*[\r\n]+</code></td><td>Binds indentation and newlines together into clean formatting chunks</td></tr>
    <tr><td>6</td><td>Trailing whitespace with lookahead<br /><code>\s+(?!\S)|\s+</code></td><td>Leaves the final space right before a word free so Branch 2 can attach it to that word</td></tr>
  </tbody>
</table>
<p>
  Watch those six rules act on five concrete inputs:
</p>
<table class="tbl small">
  <thead><tr><th>Input</th><th>Pre-tokenized chunks</th><th>Count</th><th>Rule in action</th></tr></thead>
  <tbody>
    <tr><td><code>"&nbsp;strawberry"</code></td><td><code>["&nbsp;strawberry"]</code></td><td>1</td><td>Branch 2 glues the leading space onto the word</td></tr>
    <tr><td><code>"&nbsp;1234567890"</code></td><td><code>["&nbsp;", "123", "456", "789", "0"]</code></td><td>5</td><td>Branch 3 slices digits <strong>left-to-right</strong> in groups of up to 3</td></tr>
    <tr><td><code>"x&nbsp;=&nbsp;3.14159;"</code></td><td><code>["x", "&nbsp;=", "&nbsp;", "3", ".", "141", "59", ";"]</code></td><td>8</td><td>Letters, punctuation, and digits never mix</td></tr>
    <tr><td><code>"I'm&nbsp;not"</code></td><td><code>["I", "'m", "&nbsp;not"]</code></td><td>3</td><td>Branch 1 catches <code>'m</code> before punctuation rules fire</td></tr>
    <tr><td><code>"&nbsp;&nbsp;\n&nbsp;&nbsp;indented"</code></td><td><code>["&nbsp;&nbsp;\n", "&nbsp;", "&nbsp;indented"]</code></td><td>3</td><td>Branch 5 binds indent+newline; Branch 6 saves the last space for <code>"&nbsp;indented"</code></td></tr>
  </tbody>
</table>
<p>
  <strong>Notice the hidden trap in Row 2:</strong> GPT-4 and Llama 3 cap digit runs at 3 digits, slicing <strong>left-to-right</strong> (<code>123&nbsp;|&nbsp;456&nbsp;|&nbsp;789&nbsp;|&nbsp;0</code>)—<em>not</em> right-to-left like thousands commas (<code>1&nbsp;|&nbsp;234&nbsp;|&nbsp;567&nbsp;|&nbsp;890</code>). Adding a single leading digit shifts every chunk boundary, scrambling where the ones, tens, and hundreds places sit inside each token. That is why models such as Gemma 2/3 and Qwen 2.5/3 tokenize every digit individually (<code>0</code>–<code>9</code>) to keep place value aligned, while research (Singh &amp; Strouse, 2024) showed that switching to <strong>right-aligned</strong> 3-digit grouping fixes place-value alignment without lengthening numeric tokens.
</p>
<div class="flow">
  <div class="nd">Raw text</div><div class="ar">→</div>
  <div class="nd">Pre-tokenization</div><div class="ar">→</div>
  <div class="nd">BPE merges (rank order)</div><div class="ar">→</div>
  <div class="nd hi">Token ID sequence</div><div class="ar">→</div>
  <div class="nd">Embedding lookup</div>
</div>

<h3>5. Why models stumble on spelling, reversal, and arithmetic</h3>
<p class="bridge">
  Now that you have seen how pre-tokenization and BPE carve text into indivisible atoms, three famous LLM blind spots become completely predictable.
</p>
<p>
  Every failure below shares the exact same cause: <strong>the task asks the model to operate inside a token, but tokenization sealed that token into a single indivisible integer ID.</strong>
</p>
<ul>
  <li><strong>Spelling and letter counting:</strong> A common word arrives as a single vector (or 2–3 subword chunks) with zero input signal exposing its individual letters. To count letters without spelling them out, the model has to recall character counts indirectly from memorized associations.</li>
  <li><strong>Reversing strings:</strong> Reversing requires permuting characters, yet the model moves whole multi-letter tokens—and training corpora contain almost no reversed words. Short strings often fall into small enough chunks to succeed; slightly longer strings collapse abruptly.</li>
  <li><strong>Multi-digit arithmetic:</strong> Arithmetic hits two separate walls: first, left-to-right 3-digit chunking scrambles place-value alignment across numbers of different lengths; second, carrying digits is a strictly serial loop, whereas a single Transformer forward pass processes positions in parallel. For exact long arithmetic, hand the calculation to a calculator tool or let a reasoning model write out intermediate steps.</li>
</ul>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (2024): the viral "How many r's in strawberry?" meltdown</h4>
  <p>
    In summer 2024, a five-word prompt—<code>How many r's in strawberry?</code>—went viral because GPT-4o, Claude 3.5 Sonnet, and Llama 3 all confidently insisted the answer was <strong>two</strong>.
    In GPT-4o's <code>o200k_base</code>, <code>"&nbsp;strawberry"</code> (with its leading space) collapses into a single token ID—and even standalone, OpenAI's tokenizers split <code>strawberry</code> into chunks like <code>["str", "aw", "berry"]</code> (GPT-4) or <code>["st", "raw", "berry"]</code> (GPT-4o) rather than ten separate letters, leaving the model blind to the characters sealed inside each token ID.
    Frontier models only began passing reliably after reasoning models like OpenAI's o1 (September 2024) learned to spell the word out letter by letter inside their chain of thought—forcing each character into its own token so attention could actually count them.
  </p>
</section>

<p>
  <strong>Where tokenization does <em>not</em> hurt:</strong> Tasks that care about meaning rather than spelling—semantic search, summarization, translation, and classification—thrive on multi-character tokens. And byte fallback guarantees rare names and technical terms can still be represented cleanly, just at a higher token count.
</p>

<h3>6. Vocabulary size, glitch tokens, and fertility</h3>
<p class="bridge">
  How many merges you learn—your vocabulary size \(V\)—sets a direct trade-off between shorter sequences and heavier embedding matrices, governed by one metric that drives your real bill: fertility.
</p>
<table class="tbl small">
  <thead><tr><th>Choice</th><th>Benefit</th><th>Cost</th></tr></thead>
  <tbody>
    <tr><td>Larger vocabulary (128k–256k)</td><td>Shorter sequences, more text inside the context window, faster generation</td><td>Input/output embedding tables balloon; rare tokens get under-trained</td></tr>
    <tr><td>Smaller vocabulary (32k)</td><td>Smaller embedding tables; every ID receives plenty of gradient updates</td><td>Longer sequences; quadratic attention compute rises</td></tr>
    <tr><td>Pure bytes (256)</td><td>Zero language bias; tiny embedding table</td><td>4×–8× longer sequences; far slower attention and decoding</td></tr>
  </tbody>
</table>
<p>
  <strong>Can we skip static tokenizers altogether?</strong> Dynamic byte-patching architectures—such as Meta's <strong>Byte Latent Transformer (BLT, Dec 2024)</strong> (arXiv:2412.09871) and <strong>H-Net (July 2025)</strong> (arXiv:2507.07955)—read raw UTF-8 bytes directly and learn to group predictable runs into variable-length patches inside the network, narrowing the compute gap with BPE while avoiding fixed-vocabulary artifacts, though static BPE remains the 2026 production standard.
</p>
<p>
  <span class="t" data-tterm="Vocabulary size" data-d="The total number of distinct token IDs a tokenizer supports, directly setting the size of the model's input embedding and output projection tables.">Vocabulary size</span> \(V\) directly prices both ends of the Transformer—the input embedding table and the final output projection, costing \(2 \times V \times d\) parameters when untied. At hidden width \(d = 4{,}096\), expanding \(V\) from \(32{,}000\) to \(200{,}000\) inflates those two matrices from \(2 \times 32\text{k} \times 4{,}096 \approx \mathbf{262\text{M}}\) parameters to \(2 \times 200\text{k} \times 4{,}096 \approx \mathbf{1.64\text{B}}\) parameters—consuming 5% to 20%+ of a mid-sized model all by themselves.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (2024): "Fishing for Magikarp" and under-trained glitch tokens</h4>
  <p>
    Enlarging a vocabulary carries a quieter hazard: tokens that make it into the BPE merge table during tokenizer training, yet rarely or never appear in the cleaned dataset used to pretrain the model itself.
    After researchers spotted <code>SolidGoldMagikarp</code> (a prolific Reddit username filtered out of model pretraining) breaking GPT-3, a May 2024 study—<em>Fishing for Magikarp</em> (Land &amp; Bartolo, EMNLP 2024, arXiv:2405.05417)—audited modern 100k–256k vocabularies (Llama 3, Gemma, Qwen, and GPT-4's <code>cl100k_base</code>) and uncovered hundreds of fresh <strong>glitch tokens</strong> (including obscure spam fragments, raw markup strings, and intermediate BPE merge artifacts—the same family as GPT-2's <code>TheNitrome</code>).
    Because those IDs received almost no gradient updates, their embedding vectors stayed near random initialization—acting like numerical black holes that triggered gibberish loops, hallucinations, or safety bypasses when pasted into a prompt.
  </p>
</section>

<h4>6.1 Fertility: the single number that governs cost and context</h4>
<p>
  Two models can advertise the exact same 128k-token context window and still hold wildly different amounts of text—because a token is not a fixed number of characters.
  The conversion rate between human text and model tokens is called <span class="t" data-tterm="Fertility" data-d="The average number of tokens a tokenizer produces per character (or per word), directly governing API cost and effective context length.">fertility</span>.
  <em>(Note: NLP papers classically report fertility per word—roughly \(1.3\) tokens/word for English; here we measure <strong>tokens per character</strong> so spaceless scripts like Chinese can be compared on the exact same axis.)</em>
</p>
<section class="blk blk-m">
  <h4><span class="ic">Σ</span>Fertility conversion and the 3×-to-9× cost ledger</h4>
  <p>
    Fertility links raw text length straight to billing and context capacity:
    \[ \text{tokens} = \text{characters} \times \text{fertility}, \qquad \text{characters that fit} = \frac{\text{context window}}{\text{fertility}} \]
  </p>
  <p>
    Typical measured values: English averages \(\approx 0.25\) tokens/char (~4 chars/token); Chinese on a Chinese-friendly vocabulary (like Qwen or DeepSeek) averages \(\approx 0.6\text{–}0.8\) tokens/char, while on an English-heavy vocabulary it jumps to \(\approx 1.8\text{–}2.1\) tokens/char—costing 2–3× more for the exact same passage.
  </p>
  <table class="tbl small">
    <thead><tr><th>Language &amp; tokenizer</th><th>Tokens / char</th><th>Chars in a 128k window</th><th>Comparison vs. English</th></tr></thead>
    <tbody>
      <tr><td>English</td><td>\(\approx 0.25\)</td><td>\(\approx 512\text{k}\)</td><td>Baseline (1×)</td></tr>
      <tr><td>Chinese (Chinese-friendly vocab)</td><td>\(\approx 0.70\)</td><td>\(\approx 183\text{k}\)</td><td>Just over one-third in raw characters (closer in meaning, since each hanzi packs more information than one Latin letter)</td></tr>
      <tr><td>Chinese (English-dominant vocab)</td><td>\(\approx 2.00\)</td><td>\(\approx 64\text{k}\)</td><td>One-eighth of English character capacity</td></tr>
    </tbody>
  </table>
  <p>
    Now watch a 3× fertility gap turn into a <strong>9×</strong> compute penalty: \(10{,}000\) Chinese characters take roughly \(6{,}000\) tokens on a Chinese-friendly tokenizer (\(0.6\) tokens/char) versus \(18{,}000\) tokens on an English-heavy one (\(1.8\) tokens/char). Because pairwise self-attention scales with sequence length squared (\(3^2 = 9\)), that 3× token bloat demands <strong>9× attention compute</strong>, 3× KV Cache VRAM, and 3× API billing.
  </p>
</section>

<div class="acc" data-t="Optional · When should you train your own tokenizer (and what changed in GPT-4o's o200k)?" data-badge="Optional">
  <div class="acc-body">
    <p><strong>Train a custom tokenizer only when pretraining from scratch</strong> on domain text that differs sharply from general web text (such as DNA sequences or specialized multilingual corpora). <strong>Never swap tokenizers during fine-tuning:</strong> changing token IDs invalidates every pretrained embedding row, wiping out everything pretraining bought you. Always save the merge table, pre-tokenization regex, and special-token map together as one versioned artifact—losing any one silently corrupts decoding.</p>
    <p><strong>What GPT-4o's 200k vocabulary (<code>o200k_base</code>) changed over GPT-4's <code>cl100k_base</code>:</strong> finer case-aware letter splitting, explicit support for Unicode combining marks (crucial for Indic and Arabic scripts), and tens of thousands of non-English high-frequency subwords—cutting fertility in many non-English languages by roughly 25%–40%.</p>
  </div>
</div>

<h3>7. Special tokens, chat templates, and four training-data formats</h3>
<p class="bridge">
  A chat model never sees a structured list of messages—it receives one flat stream of token IDs held together by invisible control tokens.
</p>
<p>
  Alongside ordinary text tokens, every vocabulary reserves special control IDs that tell the model where conversations begin, who is speaking, and when to stop:
</p>
<table class="tbl small">
  <thead><tr><th>Control token</th><th>Role</th><th>Classic failure trap</th></tr></thead>
  <tbody>
    <tr><td>End-of-sequence (EOS)</td><td>Marks where generation stops</td><td>Omitting it in training data produces a model that rambles forever</td></tr>
    <tr><td>Role markers</td><td>Labels <code>system</code>, <code>user</code>, <code>assistant</code> turns</td><td>Even one missing space or newline between training and inference degrades answers sharply</td></tr>
    <tr><td>Padding (PAD)</td><td>Aligns uneven lengths in a batch</td><td>Reusing EOS as PAD without an attention/loss mask corrupts stopping behavior</td></tr>
    <tr><td>Tool &amp; reasoning tags</td><td>Wraps structured tool calls, results, and <code>&lt;think&gt;</code> blocks</td><td>Template and output parser must match verbatim</td></tr>
  </tbody>
</table>
<p>
  Modern pretraining avoids padding waste altogether via <span class="t" data-tterm="Sequence packing" data-d="Concatenating multiple short training samples into one fixed-length sequence to eliminate padding waste, while masking attention across sample boundaries."><strong>sequence packing</strong></span>: gluing multiple short documents end-to-end inside one fixed-length context window (separated by EOS/BOS tokens with a block-diagonal attention mask preventing cross-document attention) so nearly 100% of GPU compute lands on real text instead of filler padding.
</p>
<p>
  During chat fine-tuning, two rules make or break the model: the <span class="t" data-tterm="Chat template" data-d="The exact formatting rule that renders system, user, and assistant messages with special control tokens into a single token stream."><strong>chat template</strong></span> must match identically between training and serving, and a <span class="t" data-tterm="Loss mask" data-d="A binary mask that excludes non-target tokens (such as user prompts and padding) from cross-entropy loss during training."><strong>loss mask</strong></span> zeroes out cross-entropy on prompt and padding tokens so gradients update only on assistant replies (otherwise the model learns to hallucinate follow-up user questions). Remember too that special tokens occupy real ID slots—sizing your embedding table without counting them causes out-of-range crashes at inference.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild (2024–2026): Llama 3's <code>&lt;|eot_id|&gt;</code> stop-token failure</h4>
  <p>
    When Meta released Llama 3 in April 2024, it split "end of document" (<code>&lt;|end_of_text|&gt;</code>) from "end of chat turn" (<code>&lt;|eot_id|&gt;</code>).
    In the first week after launch, dozens of serving stacks still configured only <code>&lt;|end_of_text|&gt;</code> as the stop token.
    As a result, Llama 3 politely answered the user, emitted <code>&lt;|eot_id|&gt;</code>, wasn't stopped—and immediately began role-playing both User and Assistant in an endless hallucinated conversation until hitting the max-token limit.
    Similar chat-template and thinking-tag mismatches resurfaced across 2025–2026 open-weight deployments (including early DeepSeek-R1 and Qwen wrappers), leaking raw control tags or slashing benchmark scores overnight until servers updated their exact template strings.
  </p>
</section>

<h4>7.1 Four stages of training data—and how each computes loss</h4>
<p>
  Once text is tokenized and wrapped with special tokens, the four major stages of LLM training differ mainly in data shape and how the training loss is computed:
</p>
<table class="tbl small">
  <thead><tr><th>Stage</th><th>Data shape</th><th>How loss is computed</th></tr></thead>
  <tbody>
    <tr><td>Pretraining</td><td>Packed continuous text</td><td>Every token position is scored</td></tr>
    <tr><td>Instruction fine-tuning (SFT)</td><td>Role-tagged dialogue</td><td>Loss mask scores only assistant tokens</td></tr>
    <tr><td>Preference optimization (DPO)</td><td>Prompt + chosen &amp; rejected replies</td><td>Maximizes log-probability margin of chosen over rejected reply (relative to a reference model)</td></tr>
    <tr><td>Reinforcement learning (RLVR/GRPO)</td><td>Prompt only + automated verifier</td><td>Samples multiple replies and reinforces verified winners</td></tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>The three most expensive mistakes in training data</h4>
  <ol>
    <li><strong><span class="t" data-tterm="Contamination" data-d="Test or benchmark examples accidentally leaking into the training set, inflating evaluation scores without improving real capability.">Data contamination</span></strong>: benchmark answers leak into training data. Scores jump while real capability stays flat; always check both exact and near-duplicate overlap.</li>
    <li><strong>Duplication</strong>: repeating documents pushes the model to memorize verbatim rather than generalize. Near-deduplication routinely strips 10%–40% of a raw web crawl.</li>
    <li><strong>Label noise</strong>: one sloppy example can undo ten spotless ones. A smaller, verified dataset consistently beats a giant noisy dump.</li>
  </ol>
</section>

<h3>8. Tokenization beyond text: neural audio codecs</h3>
<p class="bridge">
  Text is already discrete, so BPE can compress it losslessly. How does the same "turn input into integer token IDs" blueprint extend to continuous sound waves?
</p>
<p>
  Modern multimodal models speak and listen by passing audio through a <strong>neural audio codec</strong>—replacing BPE merge tables with learned vector <span class="t" data-tterm="Codebook" data-d="A finite lookup table of learned prototype vectors (typically a power of two in size) used by a quantizer to turn continuous vectors into integer IDs.">codebooks</span>:
</p>
<div class="flow">
  <div class="nd">Continuous waveform</div><div class="ar">→</div>
  <div class="nd">Encoder into latent vectors</div><div class="ar">→</div>
  <div class="nd hi">Residual quantization into IDs</div><div class="ar">→</div>
  <div class="nd">Decoder reconstructs waveform</div>
</div>
<p>
  Check the real bitrate arithmetic first: uncompressed wideband mono speech (24 kHz, 16-bit PCM) streams at \(24{,}000 \times 2 = 48\text{ kB/s} = \mathbf{384\text{ kbps}}\) (\(48 \times 8\text{ bits/byte}\)). A low-bitrate neural codec like Meta's <strong>EnCodec</strong> (Défossez et al., arXiv:2210.13438) squeezes that down to <strong>6 kbps</strong>—a <strong>64×</strong> compression ratio.
</p>
<p>
  <strong>Why codecs peel away the error layer by layer (<span class="t" data-tterm="Residual quantization" data-d="Approximating a continuous vector across multiple stages, where each codebook quantizes the leftover error (residual) from the previous stage.">Residual Vector Quantization</span>):</strong>
  At 6 kbps and a <span class="t" data-tterm="Frame rate" data-d="The number of discrete token frames an audio encoder outputs per second.">frame rate</span> of \(75\) frames/second, each frame carries \(6{,}000 / 75 = \mathbf{80\text{ bits}}\) of information. A single codebook storing all 80-bit combinations would require \(2^{80} \approx 1.2 \times 10^{24}\) prototype vectors—roughly the atoms in a small pebble (\(\sim 15\text{ cm}^3\) of rock). As Google's <strong>SoundStream</strong> (Zeghidour et al., arXiv:2107.03312) showed, stacking <strong>8 small codebooks</strong> of \(1{,}024 = 2^{10}\) entries each delivers the exact same \(8 \times 10 = 80\text{ bits/frame}\) using only \(8{,}192\) total vectors. Layer 1 captures the coarse sound, subtracts it out, and Layer 2 quantizes the leftover error—like painting the broad background first and adding finer brushstrokes layer by layer. Newer speech-LLM codecs (such as Kyutai's <strong>Mimi</strong> at 12.5 Hz) push frame rates down from 75 Hz to 12.5–25 Hz so long spoken dialogues fit comfortably inside text-LLM context windows.
</p>
<table class="tbl small">
  <thead><tr><th>Dimension</th><th>Text BPE</th><th>Audio RVQ codec</th></tr></thead>
  <tbody>
    <tr><td>Input space</td><td>Countable (bytes)</td><td>Continuous (waveforms)</td></tr>
    <tr><td>Lossless?</td><td>Yes (exact round-trip)</td><td>No (nonzero distortion floor)</td></tr>
    <tr><td>How built</td><td>Gradient-free frequency counting (minutes)</td><td>End-to-end neural backprop (GPU-days)</td></tr>
    <tr><td>Selection rule</td><td>Most frequent adjacent pair</td><td>Nearest prototype vector in codebook</td></tr>
    <tr><td>Budget knob</td><td>Vocabulary size \(V\)</td><td>Number of active codebook layers (dropped randomly during training for variable bitrates)</td></tr>
    <tr><td>What each extra "layer" does</td><td>More merges build <em>longer</em> subwords</td><td>More codebooks carve away <em>finer</em> residual errors</td></tr>
    <tr><td>Hardest inputs</td><td>Random strings, rare names</td><td>High-frequency hiss, reverb tails, sharp percussive transients</td></tr>
  </tbody>
</table>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Decision guide: when to discretize continuous signals vs. use plain regression</h4>
  <p>
    Facing a narrow continuous task (like predicting audio envelopes or sensor curves)? <strong>Discretizing numbers into coarse text bins</strong> lets you reuse an off-the-shelf LLM when coarse precision is enough. <strong>Training a custom neural codec from scratch</strong> is almost always overkill for a narrow task—a lightweight neural network predicting the continuous numbers directly is usually both cheaper and more accurate.
  </p>
</section>

<h3>9. Chapter glossary</h3>
<ul>
  <li><strong>Tokenizer &amp; Vocabulary size (\(V\))</strong> — maps text to integer IDs and back; \(V\) (typically 32k–262k) sets both embedding tables (\(2Vd\) parameters when untied).</li>
  <li><strong>Code point &amp; UTF-8</strong> — Unicode defines over 1.1 million possible code points; UTF-8 encodes each into 1–4 bytes, giving byte-level BPE a universal 256-symbol alphabet.</li>
  <li><strong>Pre-tokenization &amp; Merge rank</strong> — regex rules split text into protected chunks before BPE replays merge rules iteratively from lowest rank first.</li>
  <li><strong>Fertility</strong> — average tokens spent per character (or per word), linking text length directly to API cost, context capacity, and \(O(T^2)\) attention compute.</li>
  <li><strong>Chat template, Loss mask &amp; Sequence packing</strong> — special control tokens format dialogue turns; loss masks restrict training gradients to assistant replies; sequence packing eliminates padding waste.</li>
  <li><strong>Residual quantization, Codebook &amp; Frame rate</strong> — neural audio codecs approximate continuous latent vectors across stacked prototype tables emitted at a fixed frame rate.</li>
</ul>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Expanding a model's vocabulary from 32k to 200k produces which most direct trade-off?</p>
  <ul class="opts">
    <li>Longer token sequences, paired with smaller embeddings and faster softmax</li>
    <li>Lower cross-entropy per byte, paired with smaller output projection tables</li>
    <li>Smaller embedding tables, paired with uniform updates across every token</li>
    <li data-ok>Shorter token sequences, paired with larger embeddings and under-trained IDs</li>
  </ul>
  <p class="why">
    More merges let each ID cover more characters (lowering fertility and shortening sequences), but untied input and output embedding tables grow as \(2Vd\) and rare tokens receive fewer gradient updates (creating glitch-token risk).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">During instruction fine-tuning, you omit the loss mask on user prompts. What happens?</p>
  <ul class="opts">
    <li>Causal attention ignores user turns automatically, leaving training normal</li>
    <li>The optimizer diverges because role markers cannot take cross-entropy loss</li>
    <li data-ok>Model learns to predict user turns too, hallucinating follow-up prompts</li>
    <li>Reported loss rises slightly, while greedy decoding behavior stays unchanged</li>
  </ul>
  <p class="why">
    Cross-entropy trains the model to imitate every unmasked token. Masking out user prompts ensures gradients only reinforce how to respond as the assistant.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">The same 500-word article in Chinese often costs 2–3× more tokens than in English on an English-heavy model. Why?</p>
  <ul class="opts">
    <li>BPE cannot merge multi-byte UTF-8 sequences, leaving every hanzi as 3 IDs</li>
    <li data-ok>Chinese starts at 3 UTF-8 bytes per char and gets far fewer BPE merges</li>
    <li>Chinese lacks spaces, preventing BPE from merging any adjacent byte pairs</li>
    <li>Pre-tokenization regexes force every hanzi to split into separate bytes</li>
  </ul>
  <p class="why">
    Billing and context limits count token IDs. Because Chinese starts at 3 bytes per character and gets a smaller slice of merge rules in an English-heavy tokenizer, the same meaning requires far more token IDs.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">Why can byte-level text BPE be strictly lossless while neural audio quantization is fundamentally lossy?</p>
  <ul class="opts">
    <li data-ok>Bytes form a countable discrete space; continuous waves are uncountable</li>
    <li>Audio waveforms vary over time, whereas BPE only encodes static text lines</li>
    <li>BPE preserves exact byte order, while audio encoders drop quiet frames</li>
    <li>Text BPE uses deterministic merges, while audio codecs sample randomly</li>
  </ul>
  <p class="why">
    Countability is the mathematical boundary. Text lives in a countable discrete byte space admitting an exact bijection, whereas even an enormous finite codebook leaves a nonzero distortion floor on an uncountable continuous signal space.
  </p>
</div>

<div class="quiz quiz-blank" data-ans="3.75" data-tol="0.05">
  <div class="qlabel">Work it out</div>
  <p class="q">A test passage contains 150 characters. After encoding with a trained BPE tokenizer, it becomes 40 tokens. What is the compression ratio (characters per token) on this passage? (Give a decimal, e.g. 2.15)</p>
  <div class="blank-wrap">
    <input type="text" class="blank-input" placeholder="Enter compression ratio..." />
    <button class="blank-btn">Submit</button>
    <span class="blank-feedback"></span>
  </div>
  <p class="why">
    \(\text{Compression ratio} = \frac{150\text{ characters}}{40\text{ tokens}} = \mathbf{3.75}\text{ chars/token}\) (equivalently, fertility \(= 40/150 \approx 0.27\) tokens/char). Modern 128k–262k vocabularies (Llama 3 at 128k, Qwen 2.5/3 at 152k, GPT-4o and Llama 4 at ~200k, Gemma 3 at 262k) typically achieve roughly 3.5–4.2 chars/token on English prose.
  </p>
</div>

`

});
