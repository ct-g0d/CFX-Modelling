/* content-en/95-appendix-f-cheatsheet.js — Appendix F: Quick reference */

COURSE.registerEn({

  id: "appF",

  title: "Appendix F · Cheat Sheet",

  tags: ["Quick reference", "Reference", "Tool"],

  body: String.raw`
<p class="lead">
  The dozen-plus lectures before this are <strong>meant to be read once</strong>; this page is <strong>meant to be looked up again and again</strong>.
  Everything in the course that gets rechecked most often is collected here in 11 sections: formulas, numbers, TRL mapping, hyperparameters, selection decisions, hardware VRAM, commands, troubleshooting, project checkpoints, a term index, and advanced topics.
  You do not need to memorize it — just remember "there is a table for that here."
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Three ways to look things up</h4>
  <ol>
    <li><strong>Search by keyword</strong>: the search box at the top (shortcut <code>/</code>) searches titles, body text, and formulas — faster than paging through.</li>
    <li><strong>Browse by topic</strong>: the tables below are grouped into "formulas / numbers / tools / decisions"; find the group, then find the row.</li>
    <li><strong>Look up a term</strong>: <a href="#appA">Appendix A glossary</a> has 366 rows (358 terms + 8 groups of comparisons) in 16 sections; every lecture also has an expandable "Quick reference for this lecture" at the top.</li>
  </ol>
</section>

<h3>1. Formula quick reference</h3>
<table class="tbl small">
  <thead><tr><th>Formula</th><th>Meaning / when to use it</th><th>Source</th><th>Common misuse</th></tr></thead>
  <tbody>
    <tr><td>\(P(x_{1:T}) = \prod_t p_\theta(x_t \mid x_{&lt; t})\)</td><td>Chain decomposition of a language model; the starting point for inference and training</td><td>01</td><td>Thinking the model emits a whole sentence at once</td></tr>
    <tr><td>\(\mathcal{L} = -\frac{1}{T}\sum_t \log p_\theta(x_t\mid x_{&lt; t})\)</td><td>Cross-entropy loss (= average negative log probability)</td><td>01</td><td>Confusing loss with accuracy</td></tr>
    <tr><td>\(\text{PPL} = e^{\mathcal{L}}\)</td><td>Perplexity; <strong>not directly comparable</strong> across datasets</td><td>01</td><td>Comparing models with PPL from different tokenizers</td></tr>
    <tr><td>\(\text{softmax}(z)_i = e^{z_i}/\sum_j e^{z_j}\)</td><td>Turn logits into probabilities; temperature is \(z/T\)</td><td>01 / 08</td><td>Forgetting to subtract the max first (numeric overflow)</td></tr>
    <tr><td>\(\mathrm{Attn} = \mathrm{softmax}\!\big(\tfrac{QK^\top}{\sqrt{d_k}} + M\big)V\)</td><td>Attention; \(M\) is the causal mask</td><td>03</td><td>Dropping \(1/\sqrt{d_k}\) and saturating softmax</td></tr>
    <tr><td>\(\text{KV bytes} = 2\,L\,h_{kv}\,d_{\text{head}}\,T\,b\)</td><td>KV cache VRAM for one sequence (\(b\) is bytes per element)</td><td>03</td><td>Forgetting the factor 2 (K and V) or forgetting concurrency</td></tr>
    <tr><td>\(N \approx 12\,L\,d^2 + |\mathcal{V}|\,d\)</td><td>Parameter count by hand (SwiGLU, tied word embeddings)</td><td>04</td><td>Still counting GQA's K/V as \(d^2\)</td></tr>
    <tr><td>\(M_{\text{train}} \approx 16N\) bytes + activations</td><td>VRAM floor for AdamW + bf16 full-parameter training</td><td>04</td><td>Thinking "7B only needs 14 GB"</td></tr>
    <tr><td>\(C \approx 6ND\)</td><td>Total training compute (FLOPs)</td><td>01 / 05</td><td>Forgetting backward is twice forward</td></tr>
    <tr><td>\(\text{GPU-hours} = \dfrac{C}{\text{peak}\times\text{MFU}\times3600}\)</td><td>Budget conversion; MFU is usually 35%–48%</td><td>05</td><td>Dividing by peak compute directly and ignoring MFU</td></tr>
    <tr><td>\(D_{\text{opt}} \approx 20N\)</td><td>Chinchilla compute-optimal ratio (not quality-optimal)</td><td>05</td><td>Assuming every model must obey this ratio</td></tr>
    <tr><td>\(W = W_0 + \tfrac{\alpha}{r}AB\)</td><td>LoRA low-rank increment; \(A\) down-projection with Gaussian init, \(B\) up-projection initialized to 0</td><td>07</td><td>Thinking \(\alpha/r\) changes parameter count</td></tr>
    <tr><td>\(\mathcal{L}_{\text{DPO}} = -\log\sigma\!\big(\beta[\log\tfrac{p_\theta(y_w)}{p_{\text{ref}}(y_w)} - \log\tfrac{p_\theta(y_l)}{p_{\text{ref}}(y_l)}]\big)\)</td><td>Preference optimization (no reward model needed)</td><td>07</td><td>Skipping SFT and going straight to DPO</td></tr>
    <tr><td>\(\hat A_i = \dfrac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r)}\)</td><td>GRPO's within-group relative advantage (replaces the critic)</td><td>07</td><td>Too small a group makes advantage estimates noisy</td></tr>
    <tr><td>\(\hat w = (X^\top X + \lambda I)^{-1}X^\top y\)</td><td>Closed-form ridge regression; the first choice when \(N\) is small</td><td>09</td><td>Forgetting to fit standardization after splitting</td></tr>
    <tr><td>\(\text{RMSE}_{\text{LOOCV}}^2 = \frac1N\sum_i\big(\tfrac{y_i-\hat y_i}{1-h_{ii}}\big)^2\)</td><td>An \(O(Nd^2)\) shortcut for leave-one-out cross-validation</td><td>09</td><td>Actually running N retrains</td></tr>
    <tr><td>\(R(f) \le R_{\text{emp}} + \sqrt{\tfrac{h(\ln(2N/h)+1)-\ln(\eta/4)}{N}}\)</td><td>VC generalization bound; at \(N=250\) only a qualitative hint</td><td>09</td><td>Treating it as an exact error estimate</td></tr>
    <tr><td>\(t_{\text{step}} \approx \dfrac{\text{model bytes}}{\text{memory bandwidth}}\)</td><td>Decode speed ceiling (bandwidth-bound)</td><td>03 / 08</td><td>Thinking speedup needs more compute</td></tr>
    <tr><td>\(\mathrm{SE} = \sigma/\sqrt{N}\)</td><td>Uncertainty of a mean; compute it before an experiment to judge "how big a difference is measurable"</td><td>09</td><td>Treating an improvement under 1 SE as a conclusion</td></tr>
    <tr><td>\(\mathrm{df}(\lambda) = \sum_j \frac{\sigma_j^2}{\sigma_j^2+\lambda}\)</td><td>Effective degrees of freedom of ridge regression (\(\sigma_j\) are singular values of \(X\))</td><td>09</td><td>Thinking "adding features" means "adding effective capacity"</td></tr>
    <tr><td>\(\mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\frac1d\sum x_i^2+\epsilon}}\odot g\)</td><td>Llama-series normalization: no mean subtraction, no bias</td><td>04</td><td>Mixing it up with LayerNorm</td></tr>
    <tr><td>\(\mathrm{SwiGLU}(x)=W_{\text{down}}(\mathrm{SiLU}(W_{\text{gate}}x)\odot W_{\text{up}}x)\)</td><td>Gated FFN; where the 3 matrices come from</td><td>04</td><td>Counting parameters as if there were 2 matrices</td></tr>
    <tr><td>\(\langle R_m q, R_n k\rangle = \langle q, R_{n-m}k\rangle\)</td><td>RoPE depends only on relative position</td><td>03</td><td>Thinking position encoding changes the token vector itself</td></tr>
    <tr><td>\(\hat r(x,y)=\beta\log\frac{p_\theta(y|x)}{p_{\text{ref}}(y|x)}\)</td><td>DPO's implicit reward (rewards/chosen in logs)</td><td>07</td><td>Thinking DPO has no notion of reward at all</td></tr>
    <tr><td>\(s=\frac{w_{\max}-w_{\min}}{2^b-1}\)</td><td>Step size for grouped affine quantization; error bound \(s/2\)</td><td>08</td><td>Thinking error scales linearly with bit width</td></tr>
  </tbody>
</table>

<h3>2. Number quick reference</h3>
<table class="tbl small">
  <thead><tr><th>What to estimate</th><th>Rule of thumb</th><th>Example</th></tr></thead>
  <tbody>
    <tr><td>Weight VRAM</td><td>Parameter count × bytes per parameter</td><td>7B @ bf16 ≈ 14 GB; @ int4 ≈ 3.85 GB</td></tr>
    <tr><td>Training VRAM (single-card floor)</td><td>16 bytes/parameter + activations (AdamW + bf16)</td><td>7B ≈ 112 GB → impossible on one card</td></tr>
    <tr><td>Activation VRAM</td><td>\(c\cdot B S L d\), \(c\approx10\text{–}20\)</td><td>7B, \(BS=16\text{k}\) ≈ tens of GB</td></tr>
    <tr><td>Parameter count</td><td>\(12Ld^2\)</td><td>\(L=32,d=4096\) → 6.4B (+ vocab ≈ 7B)</td></tr>
    <tr><td>Training compute</td><td>\(6ND\)</td><td>7B × 1T tokens ≈ \(4.2\times10^{22}\) FLOPs</td></tr>
    <tr><td>Single-card duration</td><td>Compute ÷ (peak × MFU)</td><td>A100@40% → about 11 years (1000 cards ≈ 4 days)</td></tr>
    <tr><td>KV cache</td><td>\(2Lh_{kv}d_{\text{head}}Tb\)</td><td>\(L{=}32,h_{kv}{=}8,d_{\text{head}}{=}128,T{=}8192\), fp16 ≈ 1 GB/sequence</td></tr>
    <tr><td>Decode throughput</td><td>Batch size ÷ per-step time</td><td>Batch 1→32, throughput rises near-linearly, per-request latency unchanged</td></tr>
    <tr><td>Inference compute</td><td>About \(2N\) FLOPs per token</td><td>Used to estimate serving cost</td></tr>
    <tr><td>Data size rule of thumb</td><td>Fine-tuning: hundreds to tens of thousands; pretraining: tokens ≈ 20× parameters at minimum</td><td>Overtraining is the norm (Llama-3-8B ≈ 1875×)</td></tr>
  </tbody>
</table>

<h4>2.1 Llama-3-8B item-by-item check (verified against public config, safe to quote)</h4>
<table class="tbl small">
  <thead><tr><th>Item</th><th>Value</th><th>Note</th></tr></thead>
  <tbody>
    <tr><td>config</td><td>\(L=32,\ d=4096,\ h=32,\ h_{kv}=8,\ d_{ff}=14336,\ |\mathcal{V}|=128256,\ \text{rope\_theta}=5\times10^{5}\)</td><td>GQA; <code>tie_word_embeddings=false</code></td></tr>
    <tr><td>One-layer attention (GQA)</td><td>41.9 M</td><td>\(4d^2\) would overestimate to 67.1 M</td></tr>
    <tr><td>One-layer SwiGLU</td><td>176.2 M</td><td>because \(d_{ff}=14336 &gt; 8d/3\)</td></tr>
    <tr><td>One-layer total</td><td>218.1 M</td><td>×32 = 6.979 B</td></tr>
    <tr><td>Word embedding + output head</td><td>0.525 B × 2</td><td>Not tied, so 0.525 B more than the rule</td></tr>
    <tr><td><strong>Total</strong></td><td><strong>≈ 8.03 B</strong></td><td>Rule \(12Ld^2+|\mathcal{V}|d\) gives 6.97 B, off by 1.06 B</td></tr>
    <tr><td>KV cache</td><td>4 KB/token/layer; 128 KB/token; 8k context ≈ 1 GiB; batch 16 ≈ 16 GiB</td><td>fp16</td></tr>
    <tr><td>Training VRAM floor</td><td>≈ 16 bytes/parameter + activations</td><td>bf16 weights/gradients + fp32 optimizer states and master weights</td></tr>
    <tr><td>LoRA (r=16)</td><td>Attention only 13.6 M (0.17%); including MLP 41.9 M total (0.52%, MLP is 28.3 M of it)</td><td>Zero extra overhead after merging for inference</td></tr>
  </tbody>
</table>

<h3>3. TRL one-page mapping</h3>
<table class="tbl small">
  <thead><tr><th>Stage</th><th>Trainer</th><th>Data shape</th><th>When to use it</th></tr></thead>
  <tbody>
    <tr><td>Supervised fine-tuning</td><td><code>SFTTrainer</code></td><td><code>messages</code> (loss on assistant turns only)</td><td>Format alignment, style, instruction following</td></tr>
    <tr><td>Preference optimization</td><td><code>DPOTrainer</code></td><td><code>prompt + chosen + rejected</code></td><td>You have pairwise preferences and do not want a reward model</td></tr>
    <tr><td>Binary feedback</td><td><code>KTOTrainer</code></td><td>Only good/bad labels</td><td>Lowest labeling cost</td></tr>
    <tr><td>Reward model</td><td><code>RewardTrainer</code></td><td>Preference pairs</td><td>You need a scorer for PPO/GRPO</td></tr>
    <tr><td>Online RL</td><td><code>GRPOTrainer</code> / <code>RLOOTrainer</code></td><td>Only prompt + reward function</td><td>Answers can be verified programmatically (math, code)</td></tr>
    <tr><td>Classic RLHF</td><td>PPO (see paper_index)</td><td>Reward model + prompt</td><td>You need the finest-grained human preferences</td></tr>
    <tr><td>Distillation</td><td><code>GKDTrainer</code></td><td>Teacher outputs</td><td>Move large-model capability into a small model</td></tr>
    <tr><td>Command line</td><td><code>trl sft / dpo / grpo</code></td><td>YAML config</td><td>You do not want to write Python — just run a script</td></tr>
  </tbody>
</table>
<p class="cm">Docs entry points: <a href="https://huggingface.co/docs/trl/sft_trainer" target="_blank" rel="noopener">sft</a>,
<a href="https://huggingface.co/docs/trl/dpo_trainer" target="_blank" rel="noopener">dpo</a>,
<a href="https://huggingface.co/docs/trl/grpo_trainer" target="_blank" rel="noopener">grpo</a>,
<a href="https://huggingface.co/docs/trl/dataset_formats" target="_blank" rel="noopener">dataset formats</a>.</p>

<h3>4. Hyperparameter starting points (copy and adjust; do not guess from zero)</h3>
<table class="tbl small">
  <thead><tr><th>Scenario</th><th>Learning rate</th><th>Epochs</th><th>Batch / accumulation</th><th>Note</th></tr></thead>
  <tbody>
    <tr><td>Small-model pretraining (teaching)</td><td>3e-4, warmup 1%–2% + cosine</td><td>1–3 epochs</td><td>Use gradient accumulation to reach a large global batch</td><td>bf16; gradient clipping 1.0</td></tr>
    <tr><td>Full-parameter SFT</td><td>1e-5 – 2e-5</td><td>1–3</td><td>Global batch preferably ≥ 32</td><td>Loss on assistant turns only</td></tr>
    <tr><td>LoRA / QLoRA</td><td>1e-4 – 2e-4</td><td>1–3</td><td>Micro-batch 1–4 + accumulation 8</td><td>r=8–32, \(\alpha\approx 2r\), cover q/k/v/o</td></tr>
    <tr><td>DPO</td><td>5e-7 – 5e-6</td><td>1–2</td><td>Micro-batch 1 + accumulation 8</td><td>\(\beta=0.1\); SFT first, then DPO</td></tr>
    <tr><td>GRPO</td><td>Order of 1e-6</td><td>Watch the reward curve</td><td>Sample 4–16 answers per question</td><td>Keep a separate eval set to prevent over-optimization</td></tr>
  </tbody>
</table>

<h3>5. Model and tool selection decision tree</h3>
<pre><code>What is the task?
├─ Need "knowledge" and it changes often        → retrieval (RAG) + prompt engineering, do not fine-tune
├─ Need "behavior" (format, style, following)    → SFT (LoRA first, full parameters if not enough)
├─ Have pairwise "better / worse" data           → DPO (skip the reward model)
├─ Answers can be verified by a program (math/code) → GRPO / RLVR
├─ Just want "the training pipeline to run"      → tiny model (10M scale) + TinyStories, a T4 is enough
└─ Need "long-term local running"                → 4-bit quantization + vLLM/llama.cpp

How to pick model size (work backwards from VRAM)
├─ 8 GB   → inference ≤3B (int4); QLoRA ≤1.5B; from scratch ≤100M
├─ 16 GB  → inference ≤7B (int4); QLoRA ≤7B (short sequences); from scratch ≤300M
├─ 24 GB  → inference ≤13B (int4); QLoRA ≤13B; full parameters ≤1B (with recomputation)
└─ 80 GB  → LoRA ≤70B; full parameters ≤7B (with FSDP across cards)</code></pre>

<h3>6. Hardware VRAM and typical self-training tasks</h3>
<table class="tbl small">
  <thead><tr><th>VRAM</th><th>Hardware platform</th><th>Pretraining from scratch</th><th>Fine-tuning an open base model (QLoRA)</th></tr></thead>
  <tbody>
    <tr><td><strong>16 GB</strong></td><td>cloud (single T4 16GB / dual 32GB)</td><td>15M – 45M miniGPT (converges fast, &lt;15 minutes)</td><td>0.5B – 1.5B (4-bit QLoRA, VRAM &lt;4 GB)</td></tr>
    <tr><td><strong>2 × 16 GB</strong></td><td>cloud (T4 ×2)</td><td>45M – 125M miniGPT (small-scale corpus exploration)</td><td>3B – 7B (QLoRA, with gradient checkpointing)</td></tr>
    <tr><td><strong>8 – 12 GB</strong></td><td>Local GPU (RTX 3060/4060)</td><td>5M – 15M miniGPT (local step debugging and verification)</td><td>0.5B (4-bit QLoRA, quick local training)</td></tr>
  </tbody>
</table>
<p class="cm">
  <strong>Core principle</strong>: when training in the cloud, always save checkpoints to external storage such as Google Drive or the Hugging Face Hub — do not leave them only on the instance; see Appendix F.
</p>
<h3>7. Command quick reference</h3>
<pre><code><span class="cm"># git (experiment management)</span>
git switch -c exp/lora-r16          <span class="cm"># start an experiment branch</span>
git commit -am "exp: r=16, val 1.83"  <span class="cm"># one reproducible record</span>
git tag v0.2-lora-r16                <span class="cm"># a milestone</span>
git revert &lt;sha&gt;                     <span class="cm"># roll back in 15 seconds</span>
git worktree add ../wt-e7 -b e7/ladder  <span class="cm"># isolate parallel experiments</span>

<span class="cm"># Hugging Face</span>
pip install -U transformers datasets trl peft accelerate bitsandbytes
huggingface-cli login
huggingface-cli upload &lt;repo&gt; ./out-sft/final .

<span class="cm"># cloud / environment check</span>
!nvidia-smi                          <span class="cm"># what card did you get</span>
import jax; print(jax.devices())     <span class="cm"># TPU/multi-device availability</span>
import os; os.makedirs('/working/ckpts', exist_ok=True)  # cloud persistent output dir  <span class="cm"># checkpoints land here</span>

<span class="cm"># Minimal training skeleton (PyTorch)</span>
opt.zero_grad(); loss = model(x, labels=y).loss
loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()</code></pre>

<h3>8. Troubleshooting decision table</h3>
<table class="tbl small">
  <thead><tr><th>Symptom</th><th>Check these three things first</th><th>Then check</th><th>Source</th></tr></thead>
  <tbody>
    <tr><td>Loss not dropping</td><td>Are labels off by one? Is the learning rate too big or too small? Is data actually being read?</td><td>Decode one sample and look at it; turn off shuffle and overfit a small dataset</td><td>01 / 05</td></tr>
    <tr><td>Loss spike</td><td>Roll back the checkpoint; skip that batch; lower the learning rate and strengthen clipping</td><td>Check for abnormally long samples; switch to bf16</td><td>05</td></tr>
    <tr><td>CUDA OOM</td><td>Reduce batch × sequence; enable activation recomputation; enable gradient accumulation</td><td>Switch to an 8-bit optimizer; move to LoRA/QLoRA; use a smaller model</td><td>04 / 06</td></tr>
    <tr><td>Output format breaks after fine-tuning</td><td>Is the chat template consistent with training? Is EOS missing?</td><td>Print the result of <code>apply_chat_template</code> and compare</td><td>02 / 07</td></tr>
    <tr><td>Evaluation score abnormally high</td><td>Were train/test grouped by artist? Any duplicate samples? Any feature leakage?</td><td>Run a permutation test; check whether standardization was fit on all data</td><td>09</td></tr>
    <tr><td>Inference slow and expensive</td><td>Is the context too long? Is prefix caching hit? Is the model too big?</td><td>Quantize; continuous batching; route by difficulty to different model tiers</td><td>08 / 11</td></tr>
    <tr><td>Search / page will not open</td><td>Double-click <code>index.html</code> directly; confirm the <code>assets/katex</code> directory was not moved</td><td>Start a local server with <code>python -m http.server</code></td><td>README</td></tr>
  </tbody>
</table>

<h3>9. Crossfade-style task cross-reference (use this when you meet similar projects later)</h3>
<table class="tbl small">
  <thead><tr><th>Checkpoint</th><th>One-sentence task</th><th>Sections to look at first</th></tr></thead>
  <tbody>
    <tr><td>CP1 problem + listenable baseline</td><td>Define "better" and get something listenable as early as possible</td><td><a href="#mP">Primer</a>, <a href="#m1">01</a>, <a href="#m10">10</a></td></tr>
    <tr><td>CP2 defensible model</td><td>Write the gain envelope as a variational / geometric problem</td><td><a href="#m4">04</a> (where do degrees of freedom come from)</td></tr>
    <tr><td>CP3 competing methods</td><td>Three structurally different methods and their predicted failure modes</td><td><a href="#m9">09</a> (the model ladder idea)</td></tr>
    <tr><td>CP4 predictions against audio</td><td>Objective metrics + listening-test comparison</td><td><a href="#m9">09</a></td></tr>
    <tr><td>CP5 pairwise adaptation</td><td>Feature extraction (your "tokenizer")</td><td><a href="#m2">02</a></td></tr>
    <tr><td>CP6 evidence and limitations</td><td>Grouped CV, effect size, blind tests</td><td><a href="#m9">09</a></td></tr>
    <tr><td>CP7 learning experiment</td><td>Learn one low-dimensional parameter and compare strictly</td><td><a href="#m9">09</a>, Appendix F</td></tr>
    <tr><td>CP8 finished product and defence</td><td>One-click reproducibility + a defence script</td><td>Appendix F, Appendix F</td></tr>
  </tbody>
</table>

<h3>10. Where to look up a term</h3>
<table class="tbl small">
  <thead><tr><th>The term belongs to</th><th>Which category in Appendix A</th></tr></thead>
  <tbody>
    <tr><td>Cross-entropy, perplexity, temperature, logits</td><td>1 Probability and objectives</td></tr>
    <tr><td>token, BPE, chat template, contamination</td><td>2 Tokenizer and data</td></tr>
    <tr><td>Attention, KV cache, RoPE, MoE</td><td>3 Architecture and attention</td></tr>
    <tr><td>AdamW, warmup, bf16, scaling laws</td><td>4 Pretraining and optimization</td></tr>
    <tr><td>FSDP, TP, PP, Mesh, SPMD</td><td>5 Parallelism and systems</td></tr>
    <tr><td>SFT, LoRA, DPO, GRPO, RLVR</td><td>6 Fine-tuning and alignment</td></tr>
    <tr><td>Quantization, vLLM, continuous batching, speculative decoding</td><td>7 Inference and deployment</td></tr>
    <tr><td>Grouped cross-validation, permutation test, VC dimension</td><td>8 Evaluation and research methods</td></tr>
    <tr><td>Compute unit, GPU-hours, MFU</td><td>9 Compute and cost</td></tr>
    <tr><td>Window, reset, sunk token</td><td>10 Subscription economics</td></tr>
    <tr><td>Residential IP, Tailscale, account affinity</td><td>11 Networking and anti-ban</td></tr>
    <tr><td>worktree, settle, 85/15</td><td>12 Workflow and agents</td></tr>
    <tr><td>APFS, thermal throttling, CI offload</td><td>13 Hardware and operating systems</td></tr>
    <tr><td>ToS, licensing, academic integrity</td><td>14 Risk and compliance</td></tr>
    <tr><td>Distillation, RAG, agents, consciousness, compression, architectures</td><td>15 Advanced and frontier (chapters 14, 16–22)</td></tr>
  </tbody>
</table>

<h3>11. Advanced topics quick reference (chapters 14, 16–22)</h3>
<table class="tbl small">
  <thead><tr><th>Topic</th><th>Key formula / quantity</th><th>One-line decision</th><th>Chapter</th></tr></thead>
  <tbody>
    <tr>
      <td>Distillation</td>
      <td>\( \mathcal{L} = \alpha\,\mathrm{CE}(y,p_S) + (1-\alpha)T^2 D_{\mathrm{KL}}(p_T^{(T)}\|p_S^{(T)}) \)</td>
      <td>Only use it to move capability <strong>across scales / architectures</strong>; to change behavior, use SFT</td>
      <td>16</td>
    </tr>
    <tr>
      <td>Reasoning models</td>
      <td>\( 1-(1-p)^n \) (ideal coverage; for unbiased pass@k see Module 17)</td>
      <td>Only worth RL if answers can be verified programmatically (math/code); otherwise try sampling and voting first</td>
      <td>17</td>
    </tr>
    <tr>
      <td>RAG</td>
      <td>recall@k, nDCG, faithfulness</td>
      <td><strong>Missing knowledge → retrieval; missing behavior → fine-tuning</strong>; good retrieval metrics ≠ good answers</td>
      <td>18</td>
    </tr>
    <tr>
      <td>Agents</td>
      <td>loop = model + tools + memory + <strong>termination condition</strong></td>
      <td>Automate only with a clear automatically checkable success criterion; otherwise a human finishes the job</td>
      <td>19</td>
    </tr>
    <tr>
      <td>Safety and interpretability</td>
      <td>System prompt is not a safety boundary; a probe ≠ causal evidence</td>
      <td>Treat "passed the evaluation" as <em>one</em> piece of evidence, not a conclusion</td>
      <td>20</td>
    </tr>
    <tr>
      <td>Machine consciousness</td>
      <td>Access vs phenomenal consciousness; indicator property checklist</td>
      <td><strong>Self-reports cannot count as evidence</strong> (run prompt-perturbation experiments first)</td>
      <td>22</td>
    </tr>
    <tr>
      <td>Compression and merging</td>
      <td>Sparsity, retention rate, merged weights</td>
      <td>Sparsity <strong>does not necessarily</strong> speed things up; quantization is easiest, distillation most expensive, merging most opportunistic</td>
      <td>14</td>
    </tr>
    <tr>
      <td>Frontier architectures</td>
      <td>\( h_t = A h_{t-1} + B x_t \) (SSM); InfoNCE (multimodal alignment)</td>
      <td>Attention is not the only option, but "cheaper" usually comes with a capability trade-off — you must measure it</td>
      <td>21</td>
    </tr>
  </tbody>
</table>
<p class="cm">
  The matching terms (about 126) are in <a href="#appA">Appendix A section 15</a>;
  the full derivations, hands-on experiments, and self-tests are in each chapter's main text.
</p>

<div class="quiz">
  <div class="qlabel">Self-test · answer using this table</div>
  <p class="q">7B model: bf16 weights 14 GB, int4 weights 3.85 GB, QLoRA static total about 4.4 GB. Fine-tuning on a 16 GB cloud T4 — what is the conclusion?</p>
  <ul class="opts">
    <li>All three work; just lower the learning rate and it fits</li>
    <li data-ok>Only QLoRA fits: full-parameter static 112 GB is 7× the 16 GB, and int4 inference does not mean you can train</li>
    <li>Train with int8 weight quantization for both accuracy and speed</li>
    <li>Shrink the context window and full fine-tuning will fit too</li>
  </ul>
  <p class="why">
    Full-parameter AdamW static is \(16 \times 7\times10^9 = 112\) GB; QLoRA base 3.85 GB plus the LoRA part (41.9M parameters' weights + gradients + optimizer ≈ 0.67 GB) plus activations totals single-digit GB.
    Learning rate changes step size, not byte count; int8 training still needs full-precision gradients and optimizer states; the window only affects KV and activations, while the 112 GB weight portion does not move at all.
  </p>
</div>

<div class="acc" data-t="Deep dive: how to turn this page into your own handbook" data-badge="Suggestion">
  <div class="acc-body">
    <ol>
      <li><strong>After every experiment, add one row to "Number quick reference" with a number you actually measured</strong> (e.g. "0.5B + LoRA r=16, 24 minutes on a T4, peak 9.8 GB"). Three months from now this page will fit you better than any tutorial.</li>
      <li><strong>Write the pits you fell into into the "Troubleshooting decision table"</strong>, noting symptom → cause → fix; your error logs are your most unique asset.</li>
      <li><strong>Print it to PDF from your browser</strong> (the "Print" button at the top right auto-expands collapsible content) and keep it on your phone for quick lookup.</li>
      <li>If you need to share it, just zip up this <code>ai-course</code> folder and send it — it does not depend on the network.</li>
    </ol>
  </div>
</div>
`

});
