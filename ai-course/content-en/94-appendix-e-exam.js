/* content-en/94-appendix-e-exam.js — Appendix E: Comprehensive self-test */

COURSE.registerEn({

  id: "appE",

  title: "Appendix E · Exam",

  tags: ["Appendix", "Self-test"],

  body: String.raw`
<p class="lead">
  This is a wrap-up self-test covering the whole course: <strong>20 multiple-choice questions + 3 open problems</strong>.
  It does not give you a score; it helps you find the places where "you thought you understood, but really only read it."
  Nine questions are calculation problems — when you meet them, actually work them out: following someone else's arithmetic and writing the arithmetic yourself are two different abilities.
</p>



<h3>1. Scoring table</h3>
<table class="tbl small">
  <thead><tr><th>Part</th><th>Questions</th><th>Points</th><th>Suggested time</th><th>Passing standard</th></tr></thead>
  <tbody>
    <tr><td>Multiple choice</td><td>20 questions</td><td>1 point each (20 total)</td><td>40 minutes</td><td>≥ 17 points (85%)</td></tr>
    <tr><td>Open problems</td><td>3 questions</td><td>3 points each (9 total)</td><td>30 minutes</td><td>≥ 6 points</td></tr>
  </tbody>
</table>
<table class="tbl small">
  <thead><tr><th>Multiple-choice score</th><th>Meaning</th><th>Suggestion</th></tr></thead>
  <tbody>
    <tr><td>18–20</td><td>Solid foundation</td><td>Go straight to the project phase; put your energy into experiment design and writing</td></tr>
    <tr><td>15–17</td><td>Basically mastered, with clear weak modules</td><td>Locate one or two modules from your wrong answers and redo the self-tests and worked examples there</td></tr>
    <tr><td>11–14</td><td>Read it, but not internalized</td><td>Reread modules 03–09 and hand-derive every calculation question</td></tr>
    <tr><td>0–10</td><td>Framework not built yet</td><td>Go back to module 00's roadmap and start again in order I → II</td></tr>
  </tbody>
</table>

<h3>2. Part one · Multiple choice (20 questions)</h3>

<div class="quiz">
  <div class="qlabel">Question 1 · Probability and objectives · Calculation</div>
  <p class="q">A language model has cross-entropy \(2.0\) nats/token on a corpus. Its perplexity is about?</p>
  <ul class="opts">
    <li>2.0</li>
    <li data-ok>about 7.4</li>
    <li>about 0.69</li>
    <li>Perplexity cannot be derived from cross-entropy</li>
  </ul>
  <p class="why">
    Calculation: \(\text{PPL} = \exp(\mathcal{L}) = \exp(2.0) \approx 7.39 \approx 7.4\),
    meaning the model hesitates among about 7.4 equally likely candidates on average.
    Option 1 mistakes the loss value for perplexity — perplexity is always \(\ge 1\);
    option 3 mixed in \(\ln 2 \approx 0.69\) or \(1/2\);
    option 4 is wrong too: as long as you are given "nats per token," you can convert.
    Also remember: perplexity depends on the tokenizer, so cross-model comparisons usually use \(\mathcal{L}/\ln 2 \approx 2.9\) bits/token.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 2 · Probability and objectives · Temperature</div>
  <p class="q">At generation time you raise the temperature from \(1.0\) to \(1.5\). What happens to the distribution?</p>
  <ul class="opts">
    <li>The distribution sharpens, entropy falls, output is more certain</li>
    <li>Model parameters get retrained — equivalent to swapping in a different model</li>
    <li data-ok>The distribution flattens, entropy rises, equivalent cross-entropy grows, output is more diverse but also more error-prone</li>
    <li>With temperature above 1, softmax no longer outputs a valid probability distribution</li>
  </ul>
  <p class="why">
    Temperature does one thing: divide logits by \(T\) before softmax.
    \(T > 1\) shrinks gaps between logits, the distribution flattens, entropy grows, and equivalent cross-entropy (perplexity) rises;
    \(T \to 0\) degenerates to taking argmax — more certain, but more repetitive and less diverse.
    Option 2 is wrong because temperature changes no parameters; option 4 is wrong because temperature is simply a normal parameter of softmax, and the output is always a valid distribution.
    Remember: <strong>temperature changes the sampling distribution, not the model's knowledge.</strong>
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 3 · Tokenizer and data · Computational reasoning</div>
  <p class="q">You grow the vocabulary from 32k to 128k. What happens to the same piece of text?</p>
  <ul class="opts">
    <li data-ok>Fewer tokens and a shorter sequence; each token carries more information, absolute loss usually rises, and cross-tokenizer comparison must use bits/byte</li>
    <li>The same text is cut into more tokens, so training gets harder</li>
    <li>A bigger vocabulary is equivalent to making the model smaller, so parameter count falls</li>
    <li>Perplexity falls proportionally, so two models' perplexities can be compared directly</li>
  </ul>
  <p class="why">
    The bigger the vocabulary, the fewer tokens the same text is cut into (stronger compression),
    so each token carries more information and absolute per-token loss usually rises; to compare, you must normalize to
    bits/byte (\(\mathcal{L}/\ln 2\), then divide by byte count).
    Option 2 has the direction backwards; option 3 is wrong because vocabulary only affects input embedding and output layer parameters, and it <strong>adds</strong> to them;
    option 4 is wrong because perplexity's definition itself depends on tokenization — perplexities from two different tokenizers are not comparable.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 4 · Tokenizer and data · Contamination</div>
  <p class="q">You suspect near-duplicates of the test set leaked into the training corpus. Which handling is correct?</p>
  <ul class="opts">
    <li>Increasing regularization (weight decay and dropout) removes the effect</li>
    <li>Changing random seeds and averaging several runs pulls the inflated score back to the true level</li>
    <li>As long as the test set has no identical audio file, there is no contamination</li>
    <li data-ok>Do exact, substring, and near-neighbor deduplication before training, and disclose the checking procedure in the report — contamination is a data problem, and neither regularization nor multiple seeds can fix it</li>
  </ul>
  <p class="why">
    Contamination means test-set information has leaked into training; it is a <strong>data-splitting</strong> problem,
    unrelated to optimization, so options 1 and 2 do nothing. Option 3 is wrong because near-duplicates are enough to leak:
    a different encoding of the same recording, different sections of the same piece, or a rewritten version of the same question all inflate the score.
    The correct approach is deduplication before training (exact match, substring match, n-gram or embedding neighbors) and writing the method and results into the report —
    that is both research honesty and the precondition for anyone trusting your score.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 5 · Attention and architecture · Calculation</div>
  <p class="q">A 32-layer model with \(d_{\text{model}} = 4096\) generates autoregressively in bf16, batch size 8, context 8192. Counting only the KV cache, about how much VRAM is used (MHA, ignoring other overhead)?</p>
  <ul class="opts">
    <li>about 0.5 GiB</li>
    <li>about 4 GiB</li>
    <li data-ok>about 32 GiB</li>
    <li>about 256 GiB</li>
  </ul>
  <p class="why">
    Calculation: per token per layer you store K and V, each \(d_{\text{model}}\) elements,
    so bytes \(= 2 \times d_{\text{model}} \times L \times 2 \times S \times B
    = 2 \times 4096 \times 32 \times 2 \times 8192 \times 8 \approx 3.4\times10^{10}\) B \(\approx 32\) GiB.
    Option 1 forgot sequence length and batch size; option 2 forgot batch size;
    option 4 generally multiplied a coefficient or byte count twice (say computing in fp32 and also multiplying an extra 2).
    Two key points: GQA / MQA divide by the number of KV-head groups — the main VRAM-saving trick;
    PagedAttention only cuts fragmentation, not the order of magnitude of the total.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 6 · Attention and architecture · Calculation</div>
  <p class="q">Vocabulary 50000, \(d_{\text{model}} = 512\), 6 layers; each layer has \(4d^2\) attention projections and \(8d^2\) MLP (ignore biases and LayerNorm; output layer tied to embedding). Total parameters are closest to?</p>
  <ul class="opts">
    <li>about \(4.5\times10^{6}\)</li>
    <li data-ok>about \(4.5\times10^{7}\)</li>
    <li>about \(4.5\times10^{8}\)</li>
    <li>about \(4.5\times10^{9}\)</li>
  </ul>
  <p class="why">
    Calculation: embedding \(= 50000 \times 512 = 2.56\times10^{7} \approx 26\)M;
    per layer \(= 4d^2 + 8d^2 = 12d^2 = 12 \times 512^2 \approx 3.1\)M, so 6 layers \(\approx 19\)M;
    total \(\approx 45\)M (add 26M if the output layer is not tied to embedding).
    Option 1 is an order of magnitude short; options 3 and 4 effectively treated \(d^2\) as \(d^3\), or mis-scaled the vocabulary.
    Key point: in small models embedding often accounts for over half of total parameters — do not count only Transformer layers.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 7 · Attention and architecture · Complexity</div>
  <p class="q">Regarding standard attention and FlashAttention, which statement is correct?</p>
  <ul class="opts">
    <li data-ok>Compute stays \(O(S^2 d)\), but blocking and online softmax avoid materializing the \(S \times S\) matrix, VRAM drops to \(O(S)\), and it is faster in practice</li>
    <li>It reduces attention time complexity from \(O(S^2)\) to \(O(S)\)</li>
    <li>It replaces exact attention with a low-rank approximation, so results are biased</li>
    <li>It shows that the causal mask makes training necessarily token-by-token serial</li>
  </ul>
  <p class="why">
    FlashAttention is <strong>IO-aware exact attention</strong>: it moves Q, K, V in blocks into on-chip SRAM,
    computes softmax within each block and accumulates, so the \(S \times S\) attention matrix never needs writing back to VRAM.
    What is saved is VRAM and memory traffic; the FLOP order is unchanged, so option 2 is wrong;
    option 3 describes approximate methods like Linformer / Performer (no longer exact);
    option 4 is the opposite of the mask's effect: the mask lets training be parallel, only generation must be serial.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 8 · Pretraining and optimization · Calculation</div>
  <p class="q">A \(7\times10^{9}\)-parameter model trains on \(10^{12}\) tokens. Total training compute is about? If one card peaks at \(3.1\times10^{14}\) bf16 FLOP/s with 40% actual utilization, how long does one card need?</p>
  <ul class="opts">
    <li>about \(4.2\times10^{19}\) FLOPs, about 1 hour on one card</li>
    <li>about \(7\times10^{21}\) FLOPs, about 1 year on one card</li>
    <li>about \(4.2\times10^{22}\) FLOPs, about \(3.4\times10^{5}\) seconds on one card (about 4 days)</li>
    <li data-ok>about \(4.2\times10^{22}\) FLOPs, about \(3.4\times10^{8}\) seconds on one card (about 11 years), so real pretraining must be parallel</li>
  </ul>
  <p class="why">
    Calculation: \(C \approx 6ND = 6 \times 7\times10^{9} \times 10^{12} = 4.2\times10^{22}\) FLOPs
    (factor 6 = forward 2 + backward 4).
    Effective compute per card \(= 0.4 \times 3.1\times10^{14} = 1.24\times10^{14}\) FLOP/s,
    so \(t = 4.2\times10^{22} / 1.24\times10^{14} \approx 3.4\times10^{8}\) seconds \(\approx 11\) years.
    In card-days: \(3.4\times10^{8} / 86400 \approx 3900\) card-days, so 1000 cards still need about 4 days —
    consistent with the tens of thousands of GPU-hours reported for 7B / 1T-scale models.
    Option 3 is the classic trap: treating \(10^{14}\) as something like \(10^{17}\) loses three orders of magnitude.
    Options 1 and 2 respectively missed a \(10^{3}\) factor and used the rough form \(C \approx ND\).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 9 · Pretraining and optimization · Calculation</div>
  <p class="q">Training with "micro-batch 4 | gradient accumulation 8 | data parallelism 8 cards" — what is the global batch? Also, from one card's view, if each layer per token needs about 10 \(d\)-dimensional activation values saved, in bf16, with per-card micro-batch 8, sequence 1024, 12 layers, \(d = 768\), what is per-card activation VRAM?</p>
  <ul class="opts">
    <li>Global batch 20, activations about 1.4 GiB</li>
    <li>Global batch 32, activations about 14 GiB</li>
    <li data-ok>Global batch 256, activations about 1.4 GiB</li>
    <li>Global batch 256, activations about 140 MiB</li>
  </ul>
  <p class="why">
    Calc 1: global batch \(= \text{micro-batch} \times \text{accum steps} \times \text{DP degree} = 4 \times 8 \times 8 = 256\).
    Calc 2: \(8 \times 1024 \times 12 \times 10 \times 768 \times 2\) B \(\approx 1.5\times10^{9}\) B \(\approx 1.4\) GiB.
    Option 1 treated accumulation as multiplication; option 2 forgot DP degree; option 4 is an order of magnitude short.
    Two key points: <strong>gradient accumulation pulls peak activations back to micro-batch scale</strong> (at the cost of more serial forward-backward steps for the same data),
    and to go lower you need activation recomputation; on mixed precision, bf16's wide range usually needs no loss scaling,
    while fp16 does — that is the most common difference to trip over.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 10 · Parallel training · Strategy choice</div>
  <p class="q">A 70B model must train on 8 cards; one layer still fits on a single card, and you want minimal code changes. The first choice is?</p>
  <ul class="opts">
    <li>Plain data parallelism (DDP); each card keeps a full model copy</li>
    <li data-ok>First shard parameters, gradients, and optimizer state with FSDP / ZeRO; introduce tensor parallelism only if one layer still will not fit on a card</li>
    <li>Only pipeline parallelism is possible, because tensor parallelism communicates the least and is easiest to write</li>
    <li>Use gradient accumulation instead of parallelism: shrink the batch and you do not need multiple cards</li>
  </ul>
  <p class="why">
    70B's bf16 weights are about 140 GB, plus Adam's optimizer state (first and second moments and fp32 master weights); no single card can hold it,
    so option 1 is impossible. FSDP / ZeRO-3 shards parameters, gradients, and optimizer state, all-gathering them when needed,
    with small code changes and good scalability — the first choice. Only when <strong>one layer itself</strong> will not fit does tensor parallelism come in —
    it slices computation inside a layer and communicates every layer, making it most sensitive to bandwidth. Pipeline parallelism suits cross-node cases with many layers
    but has bubbles and scheduling complexity, so option 3 is wrong; option 4 is unrelated to VRAM — gradient accumulation addresses batch size, not model size.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 11 · Parallel training · Communication volume</div>
  <p class="q">Regarding the communication characteristics of the three parallelism strategies, which description is correct?</p>
  <ul class="opts">
    <li>Tensor parallelism communicates the least, because after splitting the matrix multiply each card works independently</li>
    <li>Pipeline parallelism communicates the most, and it has no bubble problem</li>
    <li>All three have the same order of communication volume; the choice depends only on code-change size</li>
    <li data-ok>Data parallelism synchronizes gradients once per step; tensor parallelism communicates inside every layer and is most sensitive to inter-card bandwidth; pipeline parallelism transfers activations only at stage boundaries but must handle bubbles</li>
  </ul>
  <p class="why">
    Data parallelism does one gradient all-reduce per step, can overlap with compute, and gradient accumulation thins its frequency;
    tensor parallelism splits each layer's GEMM and needs all-reduce or all-gather in both forward and backward — frequent, latency-sensitive communication,
    so it is usually confined to an NVLink domain; pipeline parallelism transfers activations only at stage boundaries, not many bytes,
    but needs enough micro-batches and interleaved scheduling to fill bubbles.
    Option 1 has it backwards (splitting does not mean no communication); option 2's second half is wrong; option 3 ignores that communication <strong>frequency and latency sensitivity</strong> matter far more than total bytes.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 12 · Fine-tuning and alignment · Calculation</div>
  <p class="q">Add rank \(r = 8\) LoRA to the q and v projections of a \(d = 4096\) model. About how many trainable parameters, and what fraction of the replaced full parameters?</p>
  <ul class="opts">
    <li data-ok>about \(1.3\times10^{5}\), about 0.4%</li>
    <li>about \(6.5\times10^{4}\), about 0.2%</li>
    <li>about \(3.4\times10^{7}\), about 100%</li>
    <li>about \(1.0\times10^{6}\), about 3%</li>
  </ul>
  <p class="why">
    Calculation: each LoRA module has \(d \times r + r \times d = 2dr = 2 \times 4096 \times 8 = 65536\) parameters;
    two modules, q and v, total about \(1.3\times10^{5}\).
    The replaced full parameters are \(2d^2 = 2 \times 4096^2 \approx 3.4\times10^{7}\), so the ratio is about \(0.4\%\).
    Option 2 counted one module; option 3 is full fine-tuning; option 4 inflated rank or module count.
    Key point: LoRA freezes original weights and learns only a low-rank increment, so trainable parameters, gradients, and optimizer state all shrink together —
    that is why it can fine-tune large models on a single card.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 13 · Fine-tuning and alignment · DPO vs PPO</div>
  <p class="q">Regarding the comparison of DPO and PPO, which statement is correct?</p>
  <ul class="opts">
    <li>DPO requires separately training a reward model, while PPO does not</li>
    <li>DPO needs no reference model, so there is no distribution shift</li>
    <li data-ok>DPO optimizes the policy directly on preference pairs with a relative loss, eliminating the reward model and online sampling; PPO needs online rollouts but can take verifiable or process rewards</li>
    <li>PPO only works with human preference data and cannot be used for tasks with automatically checkable answers</li>
  </ul>
  <p class="why">
    DPO rewrites "reward maximization with a KL constraint" into a contrastive loss depending only on preference pairs and a reference policy,
    so it needs no explicit reward model and no online sampling — simpler and steadier in engineering;
    the price is that it only learns relative preferences and is sensitive to the coverage and quality of preference data.
    PPO keeps online sampling and can connect a reward model, verifiable rewards (RLVR), or process rewards,
    so it is more common on tasks like math and code where correctness can be checked automatically.
    Option 1 has it backwards; option 2 is wrong because DPO's loss still contains a ratio to the reference policy (implicit KL), so distribution shift still exists;
    option 4 is the exact opposite.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 14 · Fine-tuning and alignment · GRPO and RLVR</div>
  <p class="q">Regarding GRPO and "verifiable rewards" (RLVR), which description is correct?</p>
  <ul class="opts">
    <li>GRPO uses a value network to estimate advantages, so it has one more model than PPO</li>
    <li data-ok>GRPO drops the value network and estimates advantage from the relative quality of a group sampled under the same prompt; if rewards come from automatically checkable rules (RLVR, e.g. answer correctness, unit tests passing), the signal is cheap and hard to game</li>
    <li>RLVR rewards come from human annotation, so it is the most expensive family of methods</li>
    <li>GRPO and DPO are essentially equivalent, differing only in implementation details</li>
  </ul>
  <p class="why">
    GRPO uses group-normalized rewards as advantage estimates, dropping the critic (value network), lowering VRAM and engineering complexity.
    RLVR means rewards can be decided automatically by rules — answer matches the reference, code passes unit tests —
    so no reward model needs training, and it is hard for fake solutions that "please the reward model" to slip through; this is popular on math and code tasks.
    Option 1 is the opposite of the facts; option 3 confuses it with RLHF; option 4 is wrong because DPO is an offline preference method with no online sampling and no within-group relative comparison.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 15 · Inference and deployment · Calculation</div>
  <p class="q">A 7B model has bf16 weights about 14 GB. If you apply only INT4 grouped quantization to the weights, what is the VRAM situation at deployment?</p>
  <ul class="opts">
    <li>Weights drop to about 7 GiB; KV cache need not be considered</li>
    <li>Weights drop to about 0.4 GiB, because 4 bits is one sixteenth of 16 bits</li>
    <li>Weights are unchanged; quantization speeds up compute but saves no VRAM</li>
    <li data-ok>Weights drop to about 3.5 GB (plus a small scale / zero overhead); but total VRAM must also include KV cache growing linearly with concurrency and context</li>
  </ul>
  <p class="why">
    Calculation: \(7\times10^{9}\) parameters \(\times\) 4 bits \(= 28\times10^{9}\) bits \(= 3.5\) GB,
    exactly 4× smaller than bf16's 14 GB (16 bits → 4 bits), plus grouped quantization's scale and zero-point overhead.
    Option 1 is half right; option 2 treated 4× as 16×; option 3 is wrong because weight-only quantization does save VRAM,
    and also lowers memory bandwidth pressure.
    Key point: quantization saves weight VRAM and bandwidth; under high concurrency and long contexts <strong>KV cache often eats more VRAM than weights</strong>,
    and the bottleneck there is usually scheduling and cache management, not weight precision.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 16 · Inference and deployment · Scheduling</div>
  <p class="q">Regarding continuous batching and the throughput / latency relationship, which statement is correct?</p>
  <ul class="opts">
    <li data-ok>Let finished sequences exit immediately and new requests enter immediately, raising throughput at the same VRAM, at the cost of less stable tail latency, mitigable with chunked prefill and scheduling strategies</li>
    <li>It truncates all sequences to the same length, raising throughput</li>
    <li>It lowers throughput but markedly improves latency</li>
    <li>Its benefit is independent of sequence-length and output-length distributions</li>
  </ul>
  <p class="why">
    Static batching must wait for the longest sequence, leaving the GPU largely idle;
    continuous batching keeps regrouping the batch during execution (with paged KV management), raising throughput severalfold.
    The price is more complex scheduling and more variable P95 latency; long-prompt prefill also preempts decode.
    Mitigations are chunked prefill, priority scheduling, and splitting prefill from decode.
    Option 2 describes truncation or padding, not continuous batching; option 3 has the direction backwards;
    option 4 is wrong because the benefit strongly depends on how spread out the length distribution is — the more uneven output lengths, the bigger the gain.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 17 · Evaluation and statistics · Generalization estimation</div>
  <p class="q">Your audio transition data has 12 artists with 20 segments each. Regarding "how to estimate generalization ability," which statement is correct?</p>
  <ul class="opts">
    <li>Random K-fold is enough; with small samples, more randomness is fairer</li>
    <li data-ok>Same-source samples must be split as whole groups (GroupKFold, leave-one-artist-out), or test scores get inflated by same-source features; capacity bounds like VC are barely a qualitative hint at around 250 samples</li>
    <li>VC bounds give precise test-error predictions, so cross-validation is redundant</li>
    <li>As long as the test set has 50 samples, cross-validation is unnecessary</li>
  </ul>
  <p class="why">
    Multiple segments from the same artist are highly correlated. Random splitting puts same-source samples into both training and test,
    so the model can score by learning "this artist's production signature," systematically overestimating cross-artist generalization —
    that is data leakage. Grouped cross-validation keeps whole groups together, and leave-one-artist-out is closest to the application scenario.
    Option 1 is exactly the source of leakage; option 3 treats a worst-case upper bound as a prediction:
    a VC bound has the form error \(\le\) empirical error \(+ O(\sqrt{h/n})\),
    and at \(n \approx 250\) its value is usually far above actual error — its value is explaining "why capacity must be small";
    option 4 is wrong because 50 samples cannot even support a decent confidence interval (95% interval width for a binomial proportion is about \(\pm 14\) percentage points).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 18 · Evaluation and statistics · Calculation</div>
  <p class="q">You run 1000 permutations for a test, and 210 of them give a statistic at least as large as the observed value. The p-value is about?</p>
  <ul class="opts">
    <li>about 0.021</li>
    <li>about 0.79</li>
    <li data-ok>about 0.21</li>
    <li>about 2.1</li>
  </ul>
  <p class="why">
    Calculation: \(p \approx (b+1)/(m+1) = 211/1001 \approx 0.211\) (the plus-one correction avoids estimating p as 0).
    Option 1 is an order of magnitude short (read 210 as 21); option 2 is \(1-p\); option 4 forgot normalization.
    Interpretation: \(p \approx 0.21\) means "under the null hypothesis of no effect, about 21% of random permutations give a result at least as strong as observed,"
    so the data does not support the effect.
    Two additions: permutation count sets p's resolution (1000 gives roughly \(10^{-3}\)), so report the count and the statistic definition;
    p is neither effect size nor "probability the hypothesis is true," so also report effect size and confidence interval.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 19 · Architecture &amp; systems · MoE calculation</div>
  <p class="q">In a sparse MoE model, the non-expert parameters (attention + embeddings) total \(2\text{ B}\). There are \(E = 8\) experts across the network, each totaling \(6\text{ B}\) parameters, and the router activates top-\(k = 2\) experts per token. What are the total parameters and active parameters per token?</p>
  <ul class="opts">
    <li>\(14\text{ B}\) total, \(14\text{ B}\) active</li>
    <li data-ok>\(50\text{ B}\) total (all must fit in VRAM), \(14\text{ B}\) active per token (per-token compute scales only with \(14\text{ B}\))</li>
    <li>\(50\text{ B}\) total, \(50\text{ B}\) active because every expert must run on every token</li>
    <li>\(16\text{ B}\) total, \(4\text{ B}\) active</li>
  </ul>
  <p class="why">
    Calculation: \(N_{\text{total}} = N_{\text{shared}} + E \cdot N_{\text{expert}} = 2 + 8 \times 6 = 50\text{ B}\);
    each token only activates \(k=2\) experts, so \(N_{\text{active}} = 2 + 2 \times 6 = 14\text{ B}\).
    Takeaway (Lectures 12 &amp; 21): <strong>MoE trades VRAM capacity for compute</strong> — every expert weight must sit in memory (setting the GPU footprint), while each token only computes through the active slice (setting FLOPs). That is how models like DeepSeek-V3 (671B total / 37B active) combine frontier quality with low per-token cost.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Question 20 · Frontier &amp; safety · Agents and security boundaries</div>
  <p class="q">You are building an AI agent that searches web documents and calls tools. To cut hallucinations, guarantee valid JSON tool arguments, and defend against indirect prompt injection hidden inside web pages, which design holds up best?</p>
  <ul class="opts">
    <li>Write a 5,000-word system prompt repeatedly warning the model to ignore instructions on web pages and output valid JSON</li>
    <li>Switch to a larger model and set temperature to 0 so the failure modes vanish</li>
    <li data-ok>Use RAG for verifiable facts + constrained decoding (JSON Schema masking) for 100% valid tool arguments + external permission allowlists and human confirmation (HITL) for irreversible actions</li>
    <li>Turn off retrieval, rely purely on pretrained weights, and treat the model's chain-of-thought (CoT) as a trustworthy security audit log</li>
  </ul>
  <p class="why">
    This pulls together three core lessons from Part IV (Lectures 18–20):
    (1) ground factual answers with <strong>RAG</strong> rather than trusting weight memorization;
    (2) enforce tool schemas mechanically with <strong>constrained decoding</strong> (masking illegal token logits to \(-\infty\) before softmax);
    (3) indirect prompt injection cannot be cured by longer prompts or bigger models (data and instructions share one token stream), so real boundaries live outside the model via <strong>least privilege, allowlists, and human approval</strong> — and CoT is never a reliable audit log (Lecture 20).
  </p>
</div>

<h3>3. Part two · Open problems (3 questions)</h3>
<p>
  Open problems have no single answer. Self-score on three layers: "mechanism — evidence — criterion":
  first explain the mechanism, then state what evidence you would use to test it, and finally write the criterion you fixed in advance.
  Write your version first, then expand the reference points.
</p>

<h4>Open problem 1 · Ridge regression vs deep networks on 250 samples</h4>
<section class="blk blk-q">
  <h4><span class="ic">◆</span>Question</h4>
  <p>
    Your audio transition dataset has only about <strong>250 labeled samples</strong>, and the goal is to predict low-dimensional parameters like transition duration.
    Argue why, on this task, a deep network is likely <strong>worse than</strong> ridge regression.
    Give mechanism-level reasons and say how you would verify the judgment. (Reference points within 300 words)
  </p>
</section>
<div class="acc" data-t="Open problem 1 · Reference points and grading rubric" data-badge="Read after writing">
  <div class="acc-body">
    <p>
      <strong>Reference points.</strong> Sample size determines what model capacity you can afford. With \(n \approx 250\) and a low-dimensional target,
      ridge regression's \(L_2\) regularization is a strong prior, with a closed-form solution and low variance.
      Deep networks casually have over \(10^{6}\) parameters; bias-variance decomposition and capacity bounds like VC both point to the same thing:
      when capacity far exceeds sample size, generalization error is dominated by <strong>variance</strong>; to learn the invariances of "the transition mechanism,"
      you need coverage of enough artists, recording conditions, and technique combinations, and 250 usually covers only a few.
      Random splitting also puts same-source segments into both training and test, inflating scores further.
      So the right stance is to treat a deep model as a <strong>hypothesis to be tested</strong>,
      comparing it with ridge regression using grouped cross-validation and permutation tests, rather than assuming it is stronger.
    </p>
    <table class="tbl small">
      <thead><tr><th>Score</th><th>Standard</th></tr></thead>
      <tbody>
        <tr><td><strong>3 points</strong></td><td>Clearly connects sample size / capacity to variance dominance, contrasts ridge regularization with its closed-form solution, and proposes a verification scheme such as grouped cross-validation or a permutation test</td></tr>
        <tr><td><strong>2 points</strong></td><td>Says "too few samples easily overfit" and mentions regularization, but does not distinguish bias from variance, or gives no executable verification plan</td></tr>
        <tr><td><strong>1 point</strong></td><td>Only repeats the conclusion "deep networks are stronger / weaker," with no mechanism explanation and no test plan</td></tr>
      </tbody>
    </table>
  </div>
</div>

<h4>Open problem 2 · Distinguishing "learned the mechanism" from "learned artist features"</h4>
<section class="blk blk-q">
  <h4><span class="ic">◆</span>Question</h4>
  <p>
    Your model predicts transition parameters well. Design an experiment that distinguishes
    <strong>"the model genuinely learned the transition mechanism"</strong> from <strong>"the model learned the artist's production features."</strong>
    Give the experimental design, criterion, and how you would do the statistics. (Reference points within 300 words)
  </p>
</section>
<div class="acc" data-t="Open problem 2 · Reference points and grading rubric" data-badge="Read after writing">
  <div class="acc-body">
    <p>
      <strong>Reference points.</strong> The core is to completely separate "artist" between training and test, then construct counterfactuals that change only the mechanism.
      (1) Group by artist / album / recording batch with GroupKFold, and separately report leave-one-artist-out results:
      if cross-artist gains vanish, what was learned was mainly artist features.
      (2) Probe or adversarially validate with artist labels: if internal representations predict artist with high accuracy, mixing has crept in.
      (3) Synthetic-data control: generate audio yourself with known crossfade parameters and see whether the model recovers them —
      if the mechanism is learnable, it should hold on synthetic data too.
      (4) Counterfactual edits: keep transition parameters fixed while swapping vocals, mastering, and encoding format, and watch whether predictions drift.
      (5) Use a permutation test for significance, with statistic and threshold written down in advance.
      Criterion: only if predictions stay stable <strong>across artists and production conditions</strong> and recover known parameters from synthetic data
      does the claim "learned the mechanism" hold up.
    </p>
    <table class="tbl small">
      <thead><tr><th>Score</th><th>Standard</th></tr></thead>
      <tbody>
        <tr><td><strong>3 points</strong></td><td>Gives a grouped or leave-one-artist-out protocol and at least one counterfactual or synthetic-data control, plus criterion and statistical test</td></tr>
        <tr><td><strong>2 points</strong></td><td>Mentions grouping by artist and cross-validation, but no counterfactual or synthetic control, and a vague criterion</td></tr>
        <tr><td><strong>1 point</strong></td><td>Only suggests "collect more data" or "look at test accuracy" — approaches that cannot distinguish the two explanations</td></tr>
      </tbody>
    </table>
  </div>
</div>

<h4>Open problem 3 · Explaining AI's place in your project to an admissions officer</h4>
<section class="blk blk-q">
  <h4><span class="ic">◆</span>Question</h4>
  <p>
    In <strong>no more than 400 words</strong>, suppose you later did a crossfade-style project; explain to an admissions officer what place AI occupied in it (a practice exercise — you need not actually have the project now).
    Requirements: clear boundaries, verifiable, restrained tone. (Reference points within 300 words)
  </p>
</section>
<div class="acc" data-t="Open problem 3 · Reference points and grading rubric" data-badge="Read after writing">
  <div class="acc-body">
    <p>
      <strong>Reference points.</strong> Use three paragraphs; do not write a defence brief.
      Paragraph 1 says what AI <strong>did</strong>: code scaffolding, literature search, language polishing, checking arithmetic errors in derivations.
      Paragraph 2 says what AI <strong>did not do</strong>: the research question, analytic derivation, experiment design, data analysis and conclusions, main-text writing —
      and this statement must be verifiable, with repo address and key commits attached.
      Paragraph 3 gives a concrete example: which step was hardest, how you solved it, and where you rejected the AI
      (say it produced a derivation that looked reasonable but had wrong boundary conditions, and you overturned it with a numerical experiment).
      The last line says you are willing to explain any line of code or any formula in an interview.
      A common failure is a blanket "AI was only used for assistance" with no boundaries, no evidence, and no concrete example.
    </p>
    <table class="tbl small">
      <thead><tr><th>Score</th><th>Standard</th></tr></thead>
      <tbody>
        <tr><td><strong>3 points</strong></td><td>Clear boundaries (where used, where not), verifiable evidence attached, and a genuine "I rejected the AI" example</td></tr>
        <tr><td><strong>2 points</strong></td><td>Explains uses but boundaries are vague, or lacks verifiable evidence and a concrete example</td></tr>
        <tr><td><strong>1 point</strong></td><td>Only a blanket statement (e.g. "AI was only for assistance"), or muddles AI's contribution as one's own</td></tr>
      </tbody>
    </table>
  </div>
</div>

<div class="acc" data-t="Quick answer key" data-badge="Check answers">
  <div class="acc-body">
    <p>Self-score with the rubric above first, then check with this table. The third column is the one sentence each question really wanted to test.</p>
    <table class="tbl small">
      <thead><tr><th>Question</th><th>Correct option</th><th>One-line point</th></tr></thead>
      <tbody>
        <tr><td>1</td><td>B</td><td>\(\text{PPL} = \exp(2.0) \approx 7.4\); cross-tokenizer comparison uses bits/byte</td></tr>
        <tr><td>2</td><td>C</td><td>Temperature only changes sampling distribution: \(T > 1\) flatter, higher entropy</td></tr>
        <tr><td>3</td><td>A</td><td>Bigger vocabulary means fewer tokens, higher per-token loss, must normalize</td></tr>
        <tr><td>4</td><td>D</td><td>Contamination is a data problem: dedupe and disclose; regularization and multiple seeds do nothing</td></tr>
        <tr><td>5</td><td>C</td><td>\(KV = 2 \times d \times L \times 2\,\text{B} \times S \times B \approx 32\) GiB</td></tr>
        <tr><td>6</td><td>B</td><td>Vocabulary \(\times d \approx 26\)M, plus \(12d^2 \times 6 \approx 19\)M per layers</td></tr>
        <tr><td>7</td><td>A</td><td>FlashAttention saves VRAM and traffic; compute is still \(O(S^2)\)</td></tr>
        <tr><td>8</td><td>D</td><td>\(C \approx 6ND = 4.2\times10^{22}\); about 11 years on one card, must parallelize</td></tr>
        <tr><td>9</td><td>C</td><td>Global batch \(= 4\times8\times8 = 256\); activations about 1.4 GiB</td></tr>
        <tr><td>10</td><td>B</td><td>Prefer FSDP sharding; tensor parallelism only when one layer will not fit</td></tr>
        <tr><td>11</td><td>D</td><td>DP syncs gradients per step; TP communicates per layer; PP has bubbles</td></tr>
        <tr><td>12</td><td>A</td><td>\(2 \times 2dr \approx 1.3\times10^{5}\), about 0.4% of \(2d^2\)</td></tr>
        <tr><td>13</td><td>C</td><td>DPO offline preference, no reward model; PPO online, can take verifiable rewards</td></tr>
        <tr><td>14</td><td>B</td><td>GRPO drops critic for within-group relative; RLVR rewards are automatically checkable</td></tr>
        <tr><td>15</td><td>D</td><td>7B INT4 weights about 3.5 GiB, plus KV cache growing with context</td></tr>
        <tr><td>16</td><td>A</td><td>Continuous batching raises throughput at the cost of more tail-latency variance</td></tr>
        <tr><td>17</td><td>B</td><td>Split same-source samples as whole groups; VC bound is only a qualitative hint at \(n \approx 250\)</td></tr>
        <tr><td>18</td><td>C</td><td>\(p \approx (210+1)/(1000+1) \approx 0.21\)</td></tr>
        <tr><td>19</td><td>D</td><td>Monthly \(2200 \times 4.3 \approx 9500\) (ten-thousand tokens) \(\approx 950\) dollars, about 4.75× monthly fee</td></tr>
        <tr><td>20</td><td>A</td><td>Account, cache, and session affinity must all be fixed</td></tr>
      </tbody>
    </table>
    <p>
      If wrong answers cluster on questions 1, 5, 6, 8, 9, 12, 15, 18, 19, then <strong>units and orders of magnitude</strong> are the main problem —
      go back to the matching modules and re-derive each formula in the order "element count × bytes × quantity"; that beats doing ten more questions.
    </p>
  </div>
</div>
`

});
