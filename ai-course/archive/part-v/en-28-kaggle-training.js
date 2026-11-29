/* content-en/28-kaggle-training.js — Adapt a Real Open-Source Model: Load and Fine-Tune Qwen-2.5 with LoRA on Kaggle's Free T4 */

COURSE.registerEn({

  id: "m28",

  title: "Adapt a Real Open-Source Model: Load and Fine-Tune Qwen-2.5 with LoRA on Kaggle's Free T4",

  tags: ["Qwen-2.5", "LoRA fine-tuning", "PEFT", "Hands-on large models", "Kaggle"],

  body: String.raw`
<p class="lead">
  The small models you trained in earlier chapters had only a few million parameters. They were enough to get the process working, but nowhere near enough to answer real questions.
  In practice, the usual approach is to start with an existing open-source foundation model and train just a small part of it so it picks up your domain's language and patterns.
  In this chapter, you'll use <strong>Alibaba's Tongyi Qianwen Qwen-2.5-1.5B</strong> as the base and fine-tune it with <strong>LoRA (low-rank adaptation)</strong>
  on Kaggle's free 16GB T4, ending up with an adapter you can plug into your project.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Why use Qwen-2.5-1.5B as the base model?</h4>
  <p>There are plenty of open-source models, but in the 1.5B size class, this is the easiest one to work with:</p>
  <ul>
    <li><strong>Capable enough</strong>: It already beats the previous generation of 7B / 13B models on coding (HumanEval), math (MATH), and Chinese instruction following.</li>
    <li><strong>Uses little VRAM</strong>: It takes about 3.2 GB in 16-bit and about 1.5 GB with 4-bit quantization. A 16GB T4 still has plenty of room for batches and context.</li>
    <li><strong>Good tooling</strong>: Hugging Face, vLLM, Ollama, and llama.cpp all support it directly, so exporting is straightforward.</li>
  </ul>
</section>

<h3>1. Why use LoRA instead of full fine-tuning?</h3>
<p>
  If you fine-tune all 1.5B parameters, backpropagation has to store a gradient plus AdamW's first and second moments for each parameter. At 16 bytes per parameter, that alone needs at least \(1.5 \times 16 = 24 \text{ GB}\), more than a single T4 can hold.
  <strong>LoRA (low-rank adaptation)</strong> takes a different approach. <strong>It freezes 99.8% of the base model's pretrained weights and attaches two tiny low-rank matrices alongside them</strong>. You update only those matrices during training.
</p>

<section class="blk blk-m">
  <h4><span class="ic">∑</span>Notation Bridge: Which matrix does LoRA change?</h4>
  <p>Let \(\mathbf{W}_0 \in \mathbb{R}^{d \times k}\) be the frozen weight matrix in the base model. Leave it alone during fine-tuning and express the weight update \(\Delta \mathbf{W}\) as the product of two small matrices:</p>
  \[ \mathbf{h} = \mathbf{W}_0 \mathbf{x} + \Delta \mathbf{W} \mathbf{x} = \mathbf{W}_0 \mathbf{x} + \frac{\alpha}{r} (\mathbf{B} \cdot \mathbf{A}) \mathbf{x} \]
  <ul>
    <li>\(\mathbf{W}_0\): The pretrained large model's original dense weight matrix. It <strong>stays fully frozen (requires_grad=False) during fine-tuning and adds no optimizer momentum overhead</strong>.</li>
    <li>\(\mathbf{A} \in \mathbb{R}^{r \times k}\): The low-rank down-projection matrix, initialized with random values from a Gaussian (normal) distribution.</li>
    <li>\(\mathbf{B} \in \mathbb{R}^{d \times r}\): The low-rank up-projection matrix, initialized to all zeros. <strong>At step 0, \(\mathbf{B} \cdot \mathbf{A} = \mathbf{0}\), so the model behaves exactly like the original base model. Random weights don't throw it off at the start.</strong></li>
    <li>\(r\) (rank): The internal low-rank dimension (usually 8 or 16).</li>
    <li>\(\alpha\) (LoRA alpha): A fixed scaling factor (usually \(2 \times r\), such as 16 or 32) that keeps the learning rate step size stable across ranks.</li>
  </ul>
</section>

<h3>2. Load and fine-tune the model with LoRA, step by step</h3>
<p>
  We'll go one or two lines of code at a time, with an explanation after each. You can run each step on its own.
</p>

<h4>Step 1. Install the dependencies</h4>

<pre><code>!pip install -q transformers peft trl accelerate bitsandbytes datasets
</code></pre>
<p><strong>How it works</strong>: Install the Hugging Face stack in one go: <code>transformers</code> (the model), <code>peft</code> (parameter-efficient fine-tuning methods like LoRA), <code>trl</code> (the trainer), and <code>accelerate</code> (automatic device placement).</p>

<h4>Step 2. Load the tokenizer</h4>

<pre><code>from transformers import AutoTokenizer
model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
</code></pre>
<p><strong>How it works</strong>: Enter the Hugging Face repository name and it automatically downloads the weights and sets up the tokenizer. Qwen2.5 uses byte-level BPE with a vocabulary of about 150,000 tokens.</p>

<pre><code>tokenizer.pad_token = tokenizer.eos_token
print("Vocabulary size:", len(tokenizer), "| Pad Token:", tokenizer.pad_token)
</code></pre>
<p><strong>How it works</strong>: Autoregressive models have no dedicated padding token. Here, the end-of-sequence marker <code>eos_token</code> (<code>&lt;|im_end|&gt;</code>) doubles as the <code>pad_token</code>, so sentences of different lengths can line up in a batch.</p>

<h4>Step 3. Load the Qwen-2.5 base model (half precision)</h4>

<pre><code>import torch
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto")
</code></pre>
<p><strong>How it works</strong>: The T4 uses the Turing architecture, which can't run <code>bfloat16</code> natively, so you need <code>float16</code> here. <code>device_map="auto"</code> lets it pick the device. The 1.5B model uses about 3.2 GB of VRAM.</p>

<h4>Step 4. Attach the LoRA adapter (PEFT)</h4>

<pre><code>from peft import LoraConfig, get_peft_model
peft_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
</code></pre>
<p><strong>How it works</strong>: Use rank \(r=8\) and scaling factor \(\alpha=16\). Attach LoRA only to self-attention's query (<code>q_proj</code>) and value (<code>v_proj</code>) projections.</p>

<pre><code>model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
</code></pre>
<p><strong>How it works</strong>: <code>get_peft_model</code> attaches the LoRA layers to the base model. <code>print_trainable_parameters()</code> prints how many parameters actually get trained. <strong>It drops from 1.54 billion to about 1.09 million, or just 0.07%</strong>.</p>

<h4>Step 5. Prepare the fine-tuning data (using Crossfade as an example)</h4>

<pre><code>from datasets import Dataset
train_data = [
    {"instruction": "Recommend transition curve parameters for an audio Crossfade between two tracks.", "output": "Use an equal-power logarithmic transition curve (Equal Power Crossfade). Set track A to cos(t*pi/2) and track B to sin(t*pi/2). This keeps the sum of squared gains constant in the overlap and removes the dip in sound pressure."},
    {"instruction": "How should you handle mismatched sample rates in a mathematical model of Crossfade?", "output": "Before performing Overlap-Add, use Polyphase Resampling to bring the secondary audio track to the same sample rate as the main track (such as 44.1kHz). This prevents phase shifts and high-frequency aliasing."}
] * 50
dataset = Dataset.from_list(train_data)
</code></pre>
<p><strong>How it works</strong>: Write two or three question-answer examples and repeat them 50 times to make a tiny dataset you can run through the pipeline. Then wrap it in a Hugging Face <code>Dataset</code>. A real project needs hundreds to thousands of examples. Here, just get the process working first.</p>

<h4>Step 6. Apply the conversation template (ChatML)</h4>

<pre><code>def format_chat(sample):
    messages = [{"role": "user", "content": sample["instruction"]}, {"role": "assistant", "content": sample["output"]}]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}
formatted_dataset = dataset.map(format_chat)
</code></pre>
<p><strong>How it works</strong>: <code>apply_chat_template</code> combines each question and answer in the format Qwen saw during training, using markers like <code>&lt;|im_start|&gt;user ... &lt;|im_end|&gt;</code>. Fine-tuning works noticeably worse if the template doesn't match.</p>

<h4>Step 7. Run SFT and save the weights</h4>

<pre><code>from transformers import TrainingArguments
from trl import SFTTrainer
training_args = TrainingArguments(output_dir="/kaggle/working/qwen_lora_out", per_device_train_batch_size=4, gradient_accumulation_steps=2, learning_rate=2e-4, num_train_epochs=3, fp16=True, logging_steps=10, save_strategy="no")
</code></pre>
<p><strong>How it works</strong>: Set the per-GPU batch size to 4 and accumulate gradients over 2 steps (effective batch size 8). Use a learning rate of \(2 \times 10^{-4}\) and turn on FP16.</p>

<pre><code>trainer = SFTTrainer(model=model, train_dataset=formatted_dataset, dataset_text_field="text", max_seq_length=512, args=training_args)
trainer.train()
model.save_pretrained("/kaggle/working/qwen-crossfade-lora")
</code></pre>
<p><strong>How it works</strong>: <code>SFTTrainer</code> wraps the training loop, so three lines are enough to get going. The T4 takes two or three minutes for this much data. At the end, you save only the LoRA updates, so the file is just a few megabytes.</p>

<h3>3. 🧪 Complete script (paste the whole block)</h3>
<p>
  Here's the full script. Create a cell in your Kaggle notebook and paste in the whole block to run it:
</p>

<pre><code># =====================================================================
# Qwen-2.5-1.5B-Instruct LoRA Fine-Tuning on Kaggle Free T4 GPU
# End-to-End Pipeline for Crossfade & Domain-Specific Adaptation
# =====================================================================

import os
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

# 1. Check hardware acceleration
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Current device: {device.upper()} (GPU model: {torch.cuda.get_device_name(0) if device=='cuda' else 'None'})")

# 2. Load the official Qwen-2.5-1.5B base model
model_id = "Qwen/Qwen2.5-1.5B-Instruct"
print(f"⏳ Loading open-source base model: {model_id} ...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)

# 3. Attach the LoRA adapter layers (freeze 99.8% of the base weights)
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, peft_config)
print("📊 Share of parameters being fine-tuned:")
model.print_trainable_parameters()

# 4. Build the Crossfade fine-tuning corpus and apply the ChatML template
raw_samples = [
    {"q": "How do I fix a midrange volume dip during an audio Crossfade?", "a": "The volume dip comes from using a Linear Fade. Switch to an Equal-Power Fade that satisfies Gain_A^2 + Gain_B^2 = 1, so the energy stays flat at the midpoint."},
    {"q": "How do you define a smooth transition window for Crossfade mathematically?", "a": "Define normalized time t in [0, 1], a decreasing weight window w1(t) = sqrt(1 - t), and an increasing window w2(t) = sqrt(t). The output signal s(t) = w1(t)*s1(t) + w2(t)*s2(t) then satisfies the constant-energy identity."}
] * 40

dataset = Dataset.from_list([{"instruction": s["q"], "output": s["a"]} for s in raw_samples])

def apply_template(item):
    msgs = [{"role": "user", "content": item["instruction"]}, {"role": "assistant", "content": item["output"]}]
    return {"text": tokenizer.apply_chat_template(msgs, tokenize=False)}

formatted_ds = dataset.map(apply_template)

# 5. Start the lightweight fine-tuning run
output_dir = "/kaggle/working/qwen-crossfade-lora"
train_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    num_train_epochs=3,
    fp16=True,
    logging_steps=10,
    save_strategy="no",
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=formatted_ds,
    dataset_text_field="text",
    max_seq_length=512,
    args=train_args
)

print("🚀 Starting the LoRA fine-tuning loop...")
trainer.train()

# 6. Save the fine-tuned weights
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"🎉 Success! The Crossfade-specific Qwen LoRA adapter was saved to: {output_dir}")
</code></pre>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">In LoRA fine-tuning, why must you initialize the low-rank up-projection matrix \(\mathbf{B}\) to all zeros?</p>
  <ul class="opts">
    <li>Because setting it to 0 saves GPU compute time</li>
    <li data-ok>At step 0, \(\Delta \mathbf{W} = \frac{\alpha}{r} (\mathbf{B} \cdot \mathbf{A}) = \mathbf{0}\), so the model outputs match the original base model exactly and random weights can't disrupt what it already knows</li>
    <li>Because this means the optimizer doesn't need to calculate gradients</li>
    <li>Because PyTorch's static VRAM mechanism requires it</li>
  </ul>
  <p class="why">
    If you also initialized \(\mathbf{B}\) randomly, noise would scramble the model's outputs right as training starts and damage the skills it learned during pretraining.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">On Qwen2.5-1.5B (\(L=28\), \(d=1536\), \(kv\_heads=2\), \(head\_dim=128\)), you apply LoRA with \(r=8\) to the q/v projections only. How many LoRA parameters does v_proj have per layer?</p>
  <ul class="opts">
    <li>24576 (treating v_proj as 1536×1536)</li>
    <li data-ok>14336 (12288 for down-projection + 2048 for up-projection)</li>
    <li>2048 (counting only the up-projection matrix)</li>
    <li>12288 (counting only the down-projection matrix)</li>
  </ul>
  <p class="why">
    With GQA, v_proj measures 1536×256 (\(kv\_heads \times head\_dim = 2 \times 128\)) instead of 1536×1536. The down-projection has \(A = 1536 \times 8 = 12288\) and the up-projection has \(B = 8 \times 256 = 2048\), for 14336 total. Across 28 layers there are about 1.09 million, or 0.071% of 1.54 billion. The narrower v is the payoff from GQA. q_proj still has 24576 per layer.
  </p>
</div>
`

});
