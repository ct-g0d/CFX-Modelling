/* content-en/92-appendix-c-cheatsheet.js — Appendix C: Quick reference */

COURSE.registerEn({

  id: "appC",

  title: "Appendix C · Cheat Sheet",

  tags: ["Quick reference", "Reference", "Tool"],

  body: String.raw`
<p class="lead">
  The 22 chapters before this are <strong>meant to be read thoroughly once</strong>; this appendix is <strong>meant to be opened again and again</strong>.
  Everything in the book that gets rechecked most often is gathered here in 11 compact sections: core formulas, rules of thumb, Llama-3-8B sizing, TRL trainers, hyperparameter starting points, selection trees, GPU hardware specs, shell commands, troubleshooting, an end-to-end LLM project checklist, an Appendix A term index, and a Part III–IV frontier quick sheet.
  You do not need to memorize every constant — just remember "there is a verified table for that here."
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Three ways to use this reference</h4>
  <ol>
    <li><strong>Browse by job</strong>: tables are grouped into formulas, numbers, tooling, troubleshooting, and frontier decisions — jump straight to the table matching your task.</li>
    <li><strong>Verify units first</strong>: whenever a back-of-the-envelope estimate looks off by 10×, check the Formula and Number tables for byte width, GQA head count, and MFU.</li>
    <li><strong>Look up exact definitions</strong>: Appendix A holds <strong>303 rows</strong> (295 glossary terms plus 8 commonly confused pairs) across 15 sections; Section 10 below tells you which section to open.</li>
  </ol>
</section>

<h3>1. Core formula quick reference (Chapters 01–09)</h3>
<table class="tbl small">
  <thead><tr><th>Formula</th><th>Meaning &amp; symbols</th><th>Ch</th><th>Common misuse</th></tr></thead>
  <tbody>
    <tr><td>\(P(x_{1:T}) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{\lt t})\)</td><td>Autoregressive chain rule over token sequence \(x_{1:T}\)</td><td>01</td><td>Assuming the model plans a full reply in one parallel pass</td></tr>
    <tr><td>\(\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t\mid x_{\lt t})\)</td><td>Mean cross-entropy (nats/tok); \(H(P,Q) = H(P) + D_{\mathrm{KL}}(P\,\|\,Q)\)</td><td>01</td><td>Equating loss directly with downstream accuracy</td></tr>
    <tr><td>\(\mathrm{PPL} = e^{\mathcal{L}},\quad \mathrm{BPB} = \frac{\mathcal{L}}{\ln 2}\cdot\frac{N_{\text{tok}}}{N_{\text{bytes}}}\)</td><td>Perplexity and tokenizer-independent bits per byte</td><td>01–02</td><td>Comparing PPL across different tokenizers or datasets</td></tr>
    <tr><td>\(\mathrm{softmax}(z)_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}},\; \frac{\partial \mathcal{L}}{\partial z} = p - y\)</td><td>Logits \(z\) to probabilities (temp \(T\)) &amp; CE-softmax gradient</td><td>01 / 08</td><td>Forgetting \(\max(z)\) subtraction (exp overflow)</td></tr>
    <tr><td>\(\mathrm{Attn} = \mathrm{softmax}\!\big(\tfrac{QK^\top}{\sqrt{d_k}} + M\big)V\)</td><td>Scaled dot-product attention (head dim \(d_k\), causal mask \(M\))</td><td>03</td><td>Dropping \(1/\sqrt{d_k}\) and saturating softmax</td></tr>
    <tr><td>\(\langle R_m q, R_n k\rangle = \langle q, R_{n-m}k\rangle\)</td><td>RoPE inner product depends only on relative offset \(n-m\)</td><td>03</td><td>Assuming RoPE alters token embeddings permanently</td></tr>
    <tr><td>\(\text{KV bytes} = 2\,L\,h_{kv}\,d_{\text{head}}\,T\,b\)</td><td>Single-sequence KV cache (layers \(L\), KV heads \(h_{kv}\), seq \(T\), bytes \(b\))</td><td>03 / 08</td><td>Dropping factor 2 (K &amp; V) or concurrency \(B\)</td></tr>
    <tr><td>\(\mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\frac{1}{d}\sum x_i^2+\epsilon}}\odot \gamma\)</td><td>RMS normalization (scale vector \(\gamma\), floor \(\epsilon\), elementwise \(\odot\))</td><td>04</td><td>Adding mean subtraction or bias like LayerNorm</td></tr>
    <tr><td>\(\mathrm{SwiGLU}(x)=W_{\text{down}}(\mathrm{SiLU}(W_{\text{gate}}x)\odot W_{\text{up}}x)\)</td><td>Gated 3-matrix FFN (row-vector \((\mathrm{SiLU}(x W_1)\odot x W_3)W_2\); width \(\approx \frac{8}{3}d\))</td><td>04</td><td>Counting FFN weights as 2 matrices instead of 3</td></tr>
    <tr><td>\(N \approx 12\,L\,d^2 + |\mathcal{V}|\,d\)</td><td>Dense parameter estimate (layers \(L\), width \(d\), vocab \(|\mathcal{V}|\), tied head)</td><td>04</td><td>Forgetting untied output heads or GQA K/V savings</td></tr>
    <tr><td>\(M_{\text{train}} \approx 16N\text{ B} + \text{activations}\)</td><td>bf16 + AdamW VRAM floor (\(2N\) weights + \(2N\) grads + \(12N\) fp32 states)</td><td>04 / 05 / 06</td><td>Thinking a 7B model trains in 14 GB</td></tr>
    <tr><td>\(C \approx 6ND,\quad \text{GPU-hrs} = \frac{C}{\text{peak}\cdot\text{MFU}\cdot 3600}\)</td><td>Dense training FLOPs (params \(N\), tokens \(D\)) &amp; wall-clock budget</td><td>05</td><td>Dividing by peak FLOP/s while ignoring 35%–50% MFU</td></tr>
    <tr><td>\(D_{\text{opt}} \approx 20N\)</td><td>Chinchilla training-compute-optimal token count</td><td>05</td><td>Treating \(20N\) as optimal for inference-heavy models</td></tr>
    <tr><td>\(W = W_0 + \tfrac{\alpha}{r}BA\)</td><td>LoRA update: down-proj \(A \in \mathbb{R}^{r \times d_{\text{in}}}\), zero-init up-proj \(B \in \mathbb{R}^{d_{\text{out}} \times r}\)</td><td>07</td><td>Writing \(AB\) (wrong shape) or thinking \(\alpha/r\) changes param count</td></tr>
    <tr><td>\(\hat r(x,y)=\beta\log\frac{p_\theta(y\mid x)}{p_{\text{ref}}(y\mid x)}\)</td><td>DPO implicit reward (KL scale \(\beta\), reference policy \(p_{\text{ref}}\))</td><td>07</td><td>Assuming DPO drops the reference model</td></tr>
    <tr><td>\(\mathcal{L}_{\text{DPO}} = -\log\sigma\!\big(\hat r(x,y_w) - \hat r(x,y_l)\big)\)</td><td>Offline pairwise preference loss (winner \(y_w\), loser \(y_l\), sigmoid \(\sigma\))</td><td>07</td><td>Running DPO on a raw base model before SFT</td></tr>
    <tr><td>\(\hat A_i = \dfrac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r)}\)</td><td>GRPO group-relative advantage over \(G\) sampled rewards \(r_i\)</td><td>07</td><td>Using too small a group \(G\), making advantages noisy</td></tr>
    <tr><td>\(t_{\text{step}} \approx \dfrac{\text{active model bytes}}{\text{HBM bandwidth}}\)</td><td>Single-stream decode step floor (memory-bandwidth-bound)</td><td>08 / 10</td><td>Buying peak FLOPs instead of HBM bandwidth or batching</td></tr>
    <tr><td>\(s = \dfrac{w_{\max}-w_{\min}}{2^b-1}\)</td><td>Affine \(b\)-bit quantization step size (max rounding error \(s/2\))</td><td>08 / 14</td><td>Assuming quantization error falls linearly with bits \(b\)</td></tr>
    <tr><td>\(\mathrm{SE}(\hat p) = \sqrt{\frac{\hat p(1-\hat p)}{n}},\quad \text{pass@}k = 1-\frac{\binom{n-c}{k}}{\binom{n}{k}}\)</td><td>Binomial standard error &amp; unbiased pass@\(k\) (\(c\) passes in \(n\) tries)</td><td>09 / 17</td><td>Claiming sub-1-SE wins or ignoring paired/grouped tests</td></tr>
  </tbody>
</table>

<h3>2. Number quick reference</h3>
<table class="tbl small">
  <thead><tr><th>What to estimate</th><th>Rule of thumb</th><th>Concrete anchor</th></tr></thead>
  <tbody>
    <tr><td>Weight VRAM</td><td>Parameter count \(N \times\) bytes/param</td><td>7B @ bf16 \(\approx 14\text{ GB}\); @ int4 \(\approx 3.5\text{ GB}\) (+ ~3%–6% group scales)</td></tr>
    <tr><td>Full training VRAM floor</td><td>\(16\text{ B/param} + \text{activations}\) (bf16 + AdamW)</td><td>7B \(\approx 112\text{ GB}\) \(\to\) overflows a single 80 GB GPU without sharding</td></tr>
    <tr><td>Activation VRAM</td><td>\(c \cdot B \cdot S \cdot L \cdot d \cdot 2\text{ B}\) (\(c \approx 10\text{–}20\); batch \(B\), seq \(S\))</td><td>7B at \(BS = 16\text{k}\) \(\approx\) tens of GB without checkpointing</td></tr>
    <tr><td>Dense parameter count</td><td>\(12Ld^2 + |\mathcal{V}|d\)</td><td>\(L=32, d=4096 \to 6.44\text{ B}\) body (+ vocab \(\approx 7\text{ B}\))</td></tr>
    <tr><td>Pretraining compute</td><td>\(C \approx 6ND\) FLOPs</td><td>\(7\text{ B} \times 1\text{ T}\) tokens \(= 4.2 \times 10^{22}\text{ FLOPs}\)</td></tr>
    <tr><td>Training duration</td><td>\(C \div (\text{GPUs} \times \text{peak} \times \text{MFU})\)</td><td>7B/1T on A100 @ 40% MFU \(\approx 10.7\text{ GPU-years}\) (1,000 GPUs \(\approx 4\text{ days}\))</td></tr>
    <tr><td>KV cache (GQA 8B class)</td><td>\(2 L h_{kv} d_{\text{head}} T b\)</td><td>\(L=32, h_{kv}=8, d_{\text{head}}=128, T=8192\), fp16 \(= \mathbf{1\text{ GiB/seq}}\)</td></tr>
    <tr><td>Decode throughput</td><td>Batch size \(\div\) per-step time</td><td>Batch \(1 \to 32\): throughput climbs near-linearly while latency stays nearly flat below the ridge point</td></tr>
    <tr><td>Inference FLOPs/token</td><td>\(\approx 2N_{\text{active}}\) FLOPs/token</td><td>Base formula for prefill latency and serving FLOP budgets</td></tr>
    <tr><td>Over-training multiple</td><td>SFT: \(10^2\text{–}10^5\) pairs; Pretrain: \(\ge 20N\) tokens</td><td>Inference-optimized models train far past \(20N\) (Llama-3-8B: \(15\text{T}/8\text{B} = 1{,}875\times\))</td></tr>
  </tbody>
</table>

<h4>2.1 Llama-3-8B item-by-item check (verified against public config)</h4>
<table class="tbl small">
  <thead><tr><th>Item</th><th>Verified value</th><th>Note</th></tr></thead>
  <tbody>
    <tr><td>Architecture config</td><td>\(L=32,\ d=4096,\ h=32,\ h_{kv}=8,\ d_{ff}=14336,\ |\mathcal{V}|=128{,}256,\ \theta_{\text{RoPE}}=5\times10^{5}\)</td><td>GQA (4:1 group size); <code>tie_word_embeddings=false</code></td></tr>
    <tr><td>One-layer attention (GQA)</td><td>\(41.94\text{ M}\)</td><td>Standard MHA \(4d^2\) would overestimate to \(67.11\text{ M}\)</td></tr>
    <tr><td>One-layer SwiGLU FFN</td><td>\(176.16\text{ M}\)</td><td>Higher than \(8d^2\) because \(d_{ff}=14{,}336 \gt \frac{8}{3}d\)</td></tr>
    <tr><td>32-layer body total</td><td>\(218.11\text{ M} \times 32 = 6.980\text{ B}\)</td><td>Matches exact sum of GQA + SwiGLU + norms</td></tr>
    <tr><td>Embedding + untied head</td><td>\(0.525\text{ B} \times 2 = 1.051\text{ B}\)</td><td>Untied head adds \(0.525\text{ B}\) over the tied rule</td></tr>
    <tr><td><strong>Total parameters</strong></td><td><strong>\(\approx 8.03\text{ B}\)</strong></td><td>Quick rule \(12Ld^2 + |\mathcal{V}|d\) gives \(6.97\text{ B}\) (off by \(1.06\text{ B}\))</td></tr>
    <tr><td>KV cache (fp16)</td><td>\(4\text{ KiB/tok/layer};\ 128\text{ KiB/tok};\ 8\text{K ctx} = 1\text{ GiB};\ \text{batch } 16 = 16\text{ GiB}\)</td><td>Exact binary units (\(2^{30}\text{ B} = 1\text{ GiB}\))</td></tr>
    <tr><td>Full training VRAM floor</td><td>\(\approx 16\text{ B/param} \approx 128.5\text{ GB}\) + activations</td><td>bf16 weights/grads + fp32 AdamW master weights &amp; moments</td></tr>
    <tr><td>LoRA (\(r=16\))</td><td>Attention \(13.63\text{ M}\) (\(0.17\%\)); + MLP \(28.31\text{ M}\) = \(41.94\text{ M}\) total (\(0.52\%\))</td><td>Merges back into \(W_0\) with zero inference overhead</td></tr>
  </tbody>
</table>

<h3>3. TRL trainer quick map</h3>
<table class="tbl small">
  <thead><tr><th>Stage</th><th>Trainer</th><th>Expected dataset columns</th><th>When to use it</th></tr></thead>
  <tbody>
    <tr><td>Supervised fine-tuning</td><td><code>SFTTrainer</code></td><td><code>messages</code> (loss masked to assistant turns)</td><td>Instruction following, output format, tone, and style</td></tr>
    <tr><td>Offline preference tuning</td><td><code>DPOTrainer</code></td><td><code>prompt</code>, <code>chosen</code>, <code>rejected</code></td><td>Paired preference data available; want no reward model</td></tr>
    <tr><td>Binary feedback</td><td><code>KTOTrainer</code></td><td><code>prompt</code>, <code>completion</code>, binary label</td><td>Unpaired thumbs-up/down labels are cheap to collect</td></tr>
    <tr><td>Reward model</td><td><code>RewardTrainer</code></td><td>Preference pairs</td><td>Training a scalar scorer for PPO or Best-of-\(N\)</td></tr>
    <tr><td>Online RL (critic-free)</td><td><code>GRPOTrainer</code> / <code>RLOOTrainer</code></td><td><code>prompt</code> + reward / verifier function</td><td>Verifiable math, code, or structured-extraction tasks</td></tr>
    <tr><td>Classic RLHF</td><td>PPO (Chapter 07)</td><td><code>prompt</code> + trained reward model</td><td>Online RL against nuanced subjective preference models</td></tr>
    <tr><td>On-policy distillation</td><td><code>GKDTrainer</code></td><td><code>messages</code> + teacher logits/completions</td><td>Compressing a large teacher while fixing exposure bias</td></tr>
    <tr><td>CLI runner</td><td><code>trl sft / dpo / grpo</code></td><td>YAML config</td><td>Fast, reproducible runs without boilerplate Python</td></tr>
  </tbody>
</table>
<p class="cm">Reference: Hugging Face TRL documentation covers <code>SFTTrainer</code>, <code>DPOTrainer</code>, <code>GRPOTrainer</code>, <code>GKDTrainer</code>, and standard chat dataset formats.</p>

<h3>4. Hyperparameter starting points (copy and adjust)</h3>
<table class="tbl small">
  <thead><tr><th>Regime</th><th>Learning rate</th><th>Duration</th><th>Batch &amp; accumulation</th><th>Key guardrails</th></tr></thead>
  <tbody>
    <tr><td>Small-model pretraining</td><td>\(3\times 10^{-4}\), 1%–2% warmup + cosine</td><td>1–3 epochs (or token budget)</td><td>Accumulate to large global token batch</td><td>bf16; global grad clip \(1.0\)</td></tr>
    <tr><td>Full-parameter SFT</td><td>\(1\times 10^{-5}\text{–}2\times 10^{-5}\)</td><td>1–3 epochs</td><td>Global batch \(\ge 32\) sequences</td><td>Mask prompt loss; mix 10%–20% general replay</td></tr>
    <tr><td>LoRA / QLoRA</td><td>\(1\times 10^{-4}\text{–}2\times 10^{-4}\)</td><td>1–3 epochs</td><td>Micro-batch 1–4 + accum 8</td><td>\(r = 8\text{–}32\), \(\alpha \approx 2r\), target attention + MLP</td></tr>
    <tr><td>DPO</td><td>\(5\times 10^{-7}\text{–}5\times 10^{-6}\)</td><td>1–2 epochs</td><td>Micro-batch 1–2 + accum 8</td><td>\(\beta = 0.1\); always run SFT first</td></tr>
    <tr><td>GRPO / RLVR</td><td>\(\sim 1\times 10^{-6}\)</td><td>Track held-out reward</td><td>\(G = 4\text{–}16\) rollouts per prompt</td><td>Hold out independent evals to spot reward hacking</td></tr>
  </tbody>
</table>

<h3>5. Model and method selection tree</h3>
<pre><code>What is the core gap?
├─ Missing or changing facts (need citations)      → Hybrid RAG + context budget (do not fine-tune)
├─ Missing behavior, format, or domain style       → SFT (start with LoRA; full fine-tune if needed)
├─ Have paired "chosen vs. rejected" preferences   → DPO (offline, no reward model)
├─ Have programmatic verifier (tests / math check) → GRPO / RLVR (online, critic-free)
├─ Need smaller/faster copy of a strong teacher    → Knowledge distillation (or on-policy GKD)
└─ Need low-cost local or edge inference           → 4-bit quantization (AWQ/GGUF) + vLLM / llama.cpp

Working backward from single-GPU VRAM
├─ 8 GB   → inference ≤ 3B (int4); QLoRA ≤ 1.5B; from-scratch toy model ≤ 100M
├─ 16 GB  → inference ≤ 7B (int4); QLoRA ≤ 7B (short seq); from-scratch ≤ 300M
├─ 24 GB  → inference ≤ 13B (int4); QLoRA ≤ 13B; full-param AdamW ≤ 1B (with checkpointing)
└─ 80 GB  → QLoRA ≤ 70B; bf16 LoRA ≤ 32B; full-param AdamW ≤ 3B (7B+ needs multi-GPU FSDP)</code></pre>

<h3>6. GPU hardware reference and sizing (Chapters 06 &amp; 10)</h3>
<table class="tbl small">
  <thead><tr><th>GPU</th><th>VRAM</th><th>HBM / Mem BW</th><th>Dense bf16 / fp16 peak</th><th>bf16 ridge point</th><th>Typical role</th></tr></thead>
  <tbody>
    <tr><td><strong>RTX 4060 / 4090</strong></td><td>8–24 GB</td><td>0.27–1.0 TB/s</td><td>~30–165 TFLOP/s</td><td>~110–165 ops/B</td><td>Local 4-bit serving, 0.5B–13B QLoRA, toy pretraining</td></tr>
    <tr><td><strong>NVIDIA T4</strong></td><td>16 GB</td><td>0.32 TB/s</td><td>65 TFLOP/s (fp16)</td><td>~203 ops/B</td><td>Budget cloud teaching (15M–45M miniGPT, 1B–7B QLoRA)</td></tr>
    <tr><td><strong>NVIDIA A100 SXM4</strong></td><td>80 GB</td><td>2.04 TB/s</td><td>312 TFLOP/s (bf16)</td><td>~153 ops/B</td><td>Mid-scale SFT/RL, 7B–70B multi-GPU serving</td></tr>
    <tr><td><strong>NVIDIA H100 SXM5</strong></td><td>80 GB</td><td>3.35 TB/s</td><td>989 TFLOP/s (bf16)</td><td>~295 ops/B</td><td>Frontier training &amp; FP8 serving (~1,979 TFLOP/s dense FP8)</td></tr>
    <tr><td><strong>H200 / B200 / MI355X</strong></td><td>141–288 GB</td><td>4.8–8.0 TB/s</td><td>989–2,500 TFLOP/s</td><td>~206–312 ops/B</td><td>2025–2026 frontier clusters, FP8/FP4 serving &amp; giant MoEs</td></tr>
  </tbody>
</table>
<p class="cm">
  <strong>Cloud hygiene:</strong> Always persist checkpoints, tokenizer configs, and evaluation logs to durable external storage (object storage or Hugging Face Hub) so spot-instance preemption never wipes a multi-hour run.
</p>

<h3>7. Command quick reference</h3>
<pre><code><span class="cm"># Git experiment tracking</span>
git switch -c exp/lora-r16               <span class="cm"># isolate a new training run</span>
git commit -am "exp: r=16, val 1.83"     <span class="cm"># record config + metric</span>
git tag v0.2-lora-r16                    <span class="cm"># mark reproducible milestone</span>
git revert &lt;sha&gt;                         <span class="cm"># clean rollback</span>
git worktree add ../wt-lora -b exp/r32   <span class="cm"># parallel checkout without stashing</span>

<span class="cm"># Hugging Face ecosystem</span>
pip install -U transformers datasets trl peft accelerate bitsandbytes
huggingface-cli login
huggingface-cli upload &lt;repo&gt; ./out-sft/final .

<span class="cm"># Hardware &amp; checkpoint directory checks</span>
nvidia-smi                               <span class="cm"># verify GPU model, VRAM, utilization</span>
python -c "import jax; print(jax.devices())"
mkdir -p ./checkpoints                   <span class="cm"># local or mounted persistent checkpoint path</span>

<span class="cm"># Minimal PyTorch training step</span>
opt.zero_grad(); loss = model(x, labels=y).loss
loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()</code></pre>

<h3>8. Troubleshooting decision table</h3>
<table class="tbl small">
  <thead><tr><th>Symptom</th><th>Check these three things first</th><th>Next step</th><th>Ch</th></tr></thead>
  <tbody>
    <tr><td>Loss not dropping</td><td>Shift-by-one labels aligned? Learning rate off by 10×? Loss mask zeroing targets?</td><td>Decode one training batch and overfit 16 samples with shuffle off</td><td>01 / 05</td></tr>
    <tr><td>Loss spike / NaN</td><td>Rewind to prior checkpoint; skip bad batch; trim LR &amp; verify grad clip 1.0</td><td>Inspect outlier sequence lengths; switch fp16 \(\to\) bf16</td><td>05</td></tr>
    <tr><td>CUDA OOM</td><td>Lower micro-batch \(\times\) seq length; turn on activation checkpointing; add grad accum</td><td>Use FSDP/ZeRO-3, paged 8-bit Adam, or QLoRA</td><td>04 / 06</td></tr>
    <tr><td>Garbled format after SFT</td><td>Chat template identical between train and inference? EOS token unmasked?</td><td>Print raw tokenized string from <code>apply_chat_template</code></td><td>02 / 07</td></tr>
    <tr><td>Suspiciously high eval score</td><td>Train/test grouped by document, repo, or user? Near-duplicates? Leakage?</td><td>Run \(n\)-gram/MinHash dedup audit and paired permutation test</td><td>09 / 11</td></tr>
    <tr><td>Slow / costly inference</td><td>Batch size stuck at 1? Long prefills stalling decode? Missing prefix-cache hits?</td><td>Enable continuous batching, chunked prefill, FP8/INT4, or GQA/MLA</td><td>08 / 15</td></tr>
    <tr><td>Unsupported citations or missed IDs in RAG</td><td>Using dense-only search on exact codes? Chunks split mid-table? No reranker?</td><td>Switch to hybrid BM25 + dense + RRF (\(\kappa=60\)), parent-child chunks, and faithfulness eval</td><td>18</td></tr>
    <tr><td>Agent loops or bad tool args</td><td>Schema-constrained decoding active? Step/budget cap set? Idempotency keys used?</td><td>Inspect raw tool payloads and add host-side allowlists + HITL</td><td>19</td></tr>
  </tbody>
</table>

<h3>9. End-to-end LLM project checklist (Chapters 01–22)</h3>
<table class="tbl small">
  <thead><tr><th>Stage</th><th>Core question to settle before writing code</th><th>Chapters to consult</th></tr></thead>
  <tbody>
    <tr><td>1. Framing &amp; eval harness</td><td>What exact metric defines success, what strong baseline must we beat, and how is leakage blocked?</td><td>00, 01, 09</td></tr>
    <tr><td>2. Data &amp; tokenization</td><td>Are splits grouped cleanly, near-duplicates removed, chat templates locked, and loss masks verified?</td><td>02, 11</td></tr>
    <tr><td>3. Architecture &amp; context</td><td>Do attention/GQA/MLA/MoE/hybrid dimensions and RoPE/YaRN scaling match our context and VRAM ceiling?</td><td>03, 04, 12, 13, 21</td></tr>
    <tr><td>4. Compute &amp; parallelism</td><td>Does \(6ND\), roofline intensity, and FSDP/TP/PP layout fit our GPU count, interconnect, and budget?</td><td>05, 06, 10</td></tr>
    <tr><td>5. Post-training &amp; reasoning</td><td>Should we use SFT, DPO, GRPO/RLVR, or distillation — and how do we guard against overthinking and hacking?</td><td>07, 16, 17</td></tr>
    <tr><td>6. Compression &amp; serving</td><td>What weight/KV precision, PagedAttention, continuous batching, and disaggregation satisfy TTFT/TPOT SLAs?</td><td>08, 14, 15</td></tr>
    <tr><td>7. RAG &amp; agent boundaries</td><td>Are chunking, hybrid BM25+dense+RRF, citation checks, schema validation, retries, and sandboxes wired?</td><td>18, 19</td></tr>
    <tr><td>8. Safety &amp; evidence discipline</td><td>Are threat models, host allowlists, Rule-of-Three (\(3/n\)) gates, and operationalized evals documented?</td><td>20, 22</td></tr>
  </tbody>
</table>

<h3>10. Where to look up a term in Appendix A</h3>
<table class="tbl small">
  <thead><tr><th>Topic / sample terms</th><th>Appendix A section</th></tr></thead>
  <tbody>
    <tr><td>Cross-entropy, perplexity, bits per byte, temperature, KL divergence</td><td>Section 1 · Probability and objectives</td></tr>
    <tr><td>Token, BPE, chat template, sequence packing, deduplication, contamination</td><td>Section 2 · Tokenization and data engineering</td></tr>
    <tr><td>Attention, RoPE, KV cache, GQA, FlashAttention, SwiGLU, MoE, DeepSeekMoE</td><td>Section 3 · Architecture, attention, and MoE</td></tr>
    <tr><td>AdamW, Muon, warmup, decoupled weight decay, Chinchilla, over-training</td><td>Section 4 · Pretraining and optimization</td></tr>
    <tr><td>FSDP, TP, PP, CP, EP, Roofline, ridge point, HBM/SRAM, FP8, H100, JAX/XLA</td><td>Section 5 · Parallelism, hardware, and compute</td></tr>
    <tr><td>SFT, LoRA, QLoRA, DPO, KTO, ORPO, GRPO, RLVR, reward hacking</td><td>Section 6 · Post-training, fine-tuning, and alignment</td></tr>
    <tr><td>Prefill/decode, TTFT/TPOT, PagedAttention, vLLM, GPTQ, AWQ, SmoothQuant, TIES/DARE</td><td>Section 7 · Inference, compression, and serving engines</td></tr>
    <tr><td>Grouped CV, bootstrap CI, permutation test, evaluation awareness, LLM-as-a-judge</td><td>Section 8 · Evaluation and research methods</td></tr>
    <tr><td>YaRN, Ring Attention, MLA, NSA/DSA/MoBA, Mamba-2/SSD, Gated DeltaNet, TTT/Titans, JEPA</td><td>Section 9 · Long context and post-attention architectures</td></tr>
    <tr><td>Dark knowledge, GKD, fingerprinting, subliminal learning, RL-ese/Neuralese, pass@k, monitorability tax</td><td>Section 10 · Distillation and test-time reasoning</td></tr>
    <tr><td>RAG, parent-child chunks, BM25, HNSW, RRF, Contextual Retrieval, HyDE, GraphRAG, ColPali, faithfulness</td><td>Section 11 · Retrieval augmentation (RAG) and context engineering</td></tr>
    <tr><td>Tool schema validation, ReAct, MCP, A2A, HITL, traces, lethal trifecta, context compaction, \(\text{pass}^k\)</td><td>Section 12 · Agents and tool use</td></tr>
    <tr><td>Threat model, prompt injection, mesa-optimization, Deliberative Alignment, Assistant Axis, SAE, C2PA</td><td>Section 13 · Safety, alignment, and interpretability</td></tr>
    <tr><td>Access/phenomenal consciousness, GWT/IIT/HOT/RPT, indicator properties, model biology, concept injection</td><td>Section 14 · Machine consciousness and model biology</td></tr>
    <tr><td>Pretraining vs. fine-tuning, DPO vs. PPO, PPL vs. accuracy, prefill vs. decode, RAG vs. fine-tuning</td><td>Section 15 · Eight commonly confused pairs</td></tr>
  </tbody>
</table>

<h3>11. Scale and frontier quick reference (Chapters 10–22)</h3>
<table class="tbl small">
  <thead><tr><th>Topic</th><th>Key formula / quantity</th><th>One-line engineering rule</th><th>Ch</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Roofline &amp; FP8</strong></td>
      <td>\(I^* = \frac{\text{Peak FLOP/s}}{\text{HBM BW}}\) (~295 ops/B on H100 bf16); E4M3 scale \(S = \frac{448}{\max|x|}\)</td>
      <td>Batch decode until intensity nears \(I^*\); keep FP8 scaling factors per block/tensor</td>
      <td>10 / 14</td>
    </tr>
    <tr>
      <td><strong>Data engineering</strong></td>
      <td>MinHash/LSH dedup, quality filtering, domain mix, contamination audit</td>
      <td>Clean, deduplicated domain mixtures beat raw token volume; audit eval overlap early</td>
      <td>11</td>
    </tr>
    <tr>
      <td><strong>MoE scaling</strong></td>
      <td>\(N_{\text{total}} = N_{\text{sh}} + E N_{\text{exp}}\),\; \(N_{\text{act}} = N_{\text{sh}} + k N_{\text{exp}}\);\; \(\mathcal{L}_{\text{aux}} = \alpha E \sum_i f_i P_i\)</td>
      <td>VRAM scales with \(N_{\text{total}}\), FLOPs with \(N_{\text{act}}\); monitor expert load balance</td>
      <td>12</td>
    </tr>
    <tr>
      <td><strong>Long context (YaRN)</strong></td>
      <td>Wave ratio \(r_i = T_{\text{train}}/\lambda_i\) (linear ramp); logit scale \(1/t = (0.1\ln s + 1)^2\)</td>
      <td>Preserve high-frequency RoPE bands; verify extended windows with NIAH, RULER &amp; NoLiMa</td>
      <td>13</td>
    </tr>
    <tr>
      <td><strong>Compression &amp; merging</strong></td>
      <td>Group-wise INT4 overhead \(\approx 2/g\text{–}4/g\) B/param (~3%–6% at \(g=128\))</td>
      <td>Quantize first for easy wins; nominal sparsity speeds up only with matching kernels (2:4)</td>
      <td>14</td>
    </tr>
    <tr>
      <td><strong>MLA &amp; serving</strong></td>
      <td>MLA KV bytes \(= L(d_c + d_R)b\) (shared latent \(d_c\) + decoupled RoPE \(d_R\))</td>
      <td>Separate prefill and decode bottlenecks via chunked prefill, paging, or disaggregation</td>
      <td>13 / 15 / 21</td>
    </tr>
    <tr>
      <td><strong>Distillation</strong></td>
      <td>\(\mathcal{L} = \alpha\,\mathrm{CE}(y,p_S) + (1-\alpha)\tau^2 D_{\mathrm{KL}}(p_T^{(\tau)}\,\|\,p_S^{(\tau)})\) (\(\tau \gt 1\))</td>
      <td>Use KD to cross scale/architecture boundaries; use on-policy GKD to fix exposure bias</td>
      <td>16</td>
    </tr>
    <tr>
      <td><strong>Reasoning compute</strong></td>
      <td>Coverage \(1-(1-p)^k\);\; unbiased \(\text{pass@}k = 1-\binom{n-c}{k}/\binom{n}{k}\);\; cap \(\le q\)</td>
      <td>Invest in RLVR only when answers verify automatically; verifier accuracy \(q\) caps sampling</td>
      <td>17</td>
    </tr>
    <tr>
      <td><strong>RAG &amp; fusion</strong></td>
      <td>\(\mathrm{RRF}(d) = \sum_r \frac{1}{\kappa + \mathrm{rank}_r(d)}\) (\(\kappa=60\)); Recall@\(k\), MRR, nDCG, faithfulness</td>
      <td>Missing knowledge \(\to\) hybrid RAG; strong retrieval never guarantees faithful citations</td>
      <td>18</td>
    </tr>
    <tr>
      <td><strong>Agents</strong></td>
      <td>Serial \(k\)-step \(p^k\), \(\text{pass}^k\) reliability, \(B\) retries \(1-(1-p)^B\); MCP/A2A + compaction</td>
      <td>Enforce host schemas, sandboxes, idempotency keys, and HITL outside the model</td>
      <td>19</td>
    </tr>
    <tr>
      <td><strong>Safety &amp; oversight</strong></td>
      <td>Rule of Three 95% bound \(p_{\max} \approx 3/n\) (0 fails); \(\mathrm{PGR} = \frac{S_{\text{w2s}}-S_{\text{weak}}}{S_{\text{strong}}-S_{\text{weak}}}\)</td>
      <td>Prompts are never security boundaries; probes show readability, patching tests causality</td>
      <td>20</td>
    </tr>
    <tr>
      <td><strong>Post-attention &amp; VLM</strong></td>
      <td>SSM: \(h_t = \bar{A}h_{t-1} + \bar{B}x_t,\; y_t = Ch_t\); InfoNCE temperature \(\tau\)</td>
      <td>Pair linear SSMs with periodic global attention for sharp verbatim recall</td>
      <td>21</td>
    </tr>
    <tr>
      <td><strong>Consciousness &amp; welfare</strong></td>
      <td>Precautionary break-even \(P^* = \frac{c_A}{c_A + c_B}\); functionalist indicator checklist</td>
      <td>Never count model self-reports as evidence; always attach scoring recipes and bounds</td>
      <td>22</td>
    </tr>
  </tbody>
</table>
<p class="cm">
  All matching definitions sit in Appendix A (Sections 9–14); full derivations, experiments, and self-checks live in Chapters 10–22.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>How to turn this appendix into your own field handbook</h4>
  <ol>
    <li><strong>Annotate measured numbers in the margins</strong>: after each training or serving run, jot down one real observation beside Section 2 or Section 6 (e.g., "Qwen-3B QLoRA r=16, 22 min on T4, peak 9.4 GB").</li>
    <li><strong>Log real pitfalls beside Section 8</strong>: record every silent failure you debug (symptom \(\to\) root cause \(\to\) one-line check) so you never pay for the same bug twice.</li>
  </ol>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1 (lookup using Sections 2 &amp; 5)</div>
  <p class="q">Llama-3-8B has ~16 GB bf16 weights (~128 GB full AdamW static floor) and ~4.8 GB static footprint under 4-bit QLoRA (~4.1 GB quantized base with group scales + 0.67 GB for 41.9M LoRA weights/grads/states; ~6.0 GB with runtime overhead). On a single 16 GB T4 GPU, what fits?</p>
  <ul class="opts">
    <li>Full-parameter bf16 fine-tuning fits comfortably once you lower the learning rate below \(10^{-5}\)</li>
    <li>Standard bf16 LoRA fits easily because freezing base weights drops them from 16 GB down to 4 GB</li>
    <li>Full-parameter bf16 fine-tuning fits as soon as you shrink sequence length to 256 tokens</li>
    <li data-ok>Only 4-bit QLoRA fits, leaving ~10–11 GB headroom for activations and short-sequence KV cache</li>
  </ul>
  <p class="why">
    Full-parameter bf16 AdamW needs ~\(16 \times 8\text{B} \approx 128\text{ GB}\) of static weights, gradients, and optimizer states — 8× larger than a 16 GB T4 regardless of learning rate or sequence length.
    Even bf16 LoRA must keep the 16 GB frozen base model in VRAM, leaving zero room for adapters and activations. Only 4-bit QLoRA (~4.8 GB static, ~6.0 GB with overhead) fits on a 16 GB T4.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2 (lookup using Sections 1 &amp; 6)</div>
  <p class="q">Using Section 1 and Section 6, what is the correct LoRA update matrix order for down-projection \(A \in \mathbb{R}^{r \times d_{\text{in}}}\) and up-projection \(B \in \mathbb{R}^{d_{\text{out}} \times r}\), and what is an H100 SXM5's bf16 roofline ridge point?</p>
  <ul class="opts">
    <li>Update \(W_0 + \frac{\alpha}{r}AB\); H100 bf16 ridge point is ~153 FLOPs/byte</li>
    <li data-ok>Update \(W_0 + \frac{\alpha}{r}BA\); H100 bf16 ridge point is ~295 FLOPs/byte</li>
    <li>Update \(W_0 + \frac{\alpha}{r}BA\); H100 bf16 ridge point is ~153 FLOPs/byte</li>
    <li>Update \(W_0 + \frac{\alpha}{r}AB\); H100 bf16 ridge point is ~295 FLOPs/byte</li>
  </ul>
  <p class="why">
    To match \(W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}\), you must multiply \(B \in \mathbb{R}^{d_{\text{out}} \times r}\) by \(A \in \mathbb{R}^{r \times d_{\text{in}}}\), giving \(W_0 + \frac{\alpha}{r}BA\).
    On an H100 SXM5, \(989\text{ TFLOP/s} \div 3.35\text{ TB/s} \approx 295.2 \approx 295\text{ FLOPs/byte}\) (~153 FLOPs/byte is the A100 SXM4 ridge point).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3 (lookup using Section 11)</div>
  <p class="q">A safety evaluation passes all \(n = 60\) adversarial tests with 0 failures, and a hybrid RAG pipeline fuses rank #1 (dense) and rank #4 (BM25) using RRF with \(\kappa = 60\). What are the 95% Rule-of-Three failure upper bound and the document's RRF score?</p>
  <ul class="opts">
    <li data-ok>Failure upper bound \(\approx 5.0\%\); RRF score \(= \frac{1}{61} + \frac{1}{64} \approx 0.0320\)</li>
    <li>Failure upper bound \(\approx 0.0\%\); RRF score \(= \frac{1}{61} + \frac{1}{64} \approx 0.0320\)</li>
    <li>Failure upper bound \(\approx 5.0\%\); RRF score \(= \frac{1}{1} + \frac{1}{4} = 1.2500\)</li>
    <li>Failure upper bound \(\approx 1.7\%\); RRF score \(= \frac{1}{60} + \frac{1}{60} \approx 0.0333\)</li>
  </ul>
  <p class="why">
    Rule of Three gives \(p_{\max} \approx 3/60 = 0.05 = \mathbf{5.0\%}\) (never 0% from 60 trials).
    RRF with \(\kappa = 60\) adds \(\frac{1}{60+1} + \frac{1}{60+4} = \frac{1}{61} + \frac{1}{64} \approx 0.01639 + 0.01563 = \mathbf{0.0320}\).
  </p>
</div>
`

});
