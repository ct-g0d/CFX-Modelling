/* content-en/29-project.js — Model Delivery and Capstone: Merge Qwen Weights, Export to Local Ollama, and Integrate with Crossfade */

COURSE.registerEn({

  id: "m29",

  title: "Model Delivery and Capstone: Merge Qwen Weights, Export to Local Ollama, and Integrate with Crossfade",

  tags: ["Weight merging", "Ollama export", "GGUF", "Hands-on Crossfade", "Capstone"],

  body: String.raw`
<p class="lead">
  After fine-tuning Qwen-2.5 on Kaggle, you have <strong>one final engineering step in the whole large model course</strong>:
  <strong>move the fine-tuned model from the cloud to your computer and turn it into a tool you can call offline anytime</strong>.
  First, use <strong>weight merging (Merge and Unload)</strong> to add the LoRA updates back into the backbone. Then import the model into your local <strong>Ollama</strong> runtime.
  You get a <strong>local assistant built for you</strong> that understands Crossfade, has no API fees, and runs without an internet connection.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>From cloud training to an always-available local model</h4>
  <p>Going from the cloud to your own computer takes four steps:</p>
  <div class="flow">
    <div class="nd hi">1. Fine-tune for free on Kaggle</div>
    <div class="ar">→</div>
    <div class="nd">2. Merge the weights</div>
    <div class="ar">→</div>
    <div class="nd">3. Export to GGUF / Ollama</div>
    <div class="ar">→</div>
    <div class="nd hi">4. Power the Crossfade project</div>
  </div>
</section>

<h3>1. Why merge the LoRA weights back into the backbone (Merge and Unload)?</h3>
<p>
  At the end of lecture 28, all you saved was a few megabytes of LoRA update matrices (\(\mathbf{A}\) and \(\mathbf{B}\)).
  If you attach LoRA dynamically at inference time, you have to calculate the backbone and adapter matrix multiplications separately and then add them. That adds VRAM access overhead and inference latency.
  The usual approach is to <strong>add the low-rank update directly to the original weight matrix</strong>:
</p>
\[ \mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \frac{\alpha}{r} (\mathbf{B} \cdot \mathbf{A}) \]
<p>
  The merge absorbs the adapter and turns the model back into a <strong>standard standalone Transformer</strong>. Any general-purpose inference engine (Ollama, vLLM, TensorRT-LLM) can load it directly with no extra overhead.
</p>

<h3>2. Write the code to merge and export the weights, line by line</h3>
<p>
  Pick up after lecture 28's fine-tuning run in your Kaggle notebook. We'll merge and export the model in steps of <strong>1~2 lines of code and a short explanation</strong>.
</p>

<h4>Step 1. Load the base model and fine-tuned LoRA adapter</h4>

<pre><code>from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
lora_dir = "/kaggle/working/qwen-crossfade-lora"
</code></pre>
<p><strong>How it works</strong>: Specify the ID of the original open-source base model and the path to the LoRA weights you produced in lecture 28.</p>

<pre><code>tokenizer = AutoTokenizer.from_pretrained(lora_dir)
base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float16, device_map="cpu")
</code></pre>
<p><strong>How it works</strong>: Load the tokenizer you saved during fine-tuning. The merge needs room for both the base model and the merged model at the same time. They won't fit in VRAM, so use <code>device_map="cpu"</code> to load the base model in FP16 into the host's 30GB of RAM.</p>

<pre><code>model = PeftModel.from_pretrained(base_model, lora_dir)
print("✅ LoRA adapter attached to the base model.")
</code></pre>
<p><strong>How it works</strong>: Use <code>PeftModel.from_pretrained</code> to attach the saved adapter matrices to the backbone.</p>

<h4>Step 2. Merge the weights and unload the adapter</h4>

<pre><code>merged_model = model.merge_and_unload()
print("🎉 Merge complete! The LoRA low-rank matrices have been added back into the backbone weights according to the formula.")
</code></pre>
<p><strong>How it works</strong>: <strong>The key step</strong>. <code>merge_and_unload()</code> applies \(\mathbf{W}_0 + \Delta \mathbf{W}\), then removes the low-rank branches. The result is a plain <code>Qwen2ForCausalLM</code> again.</p>

<pre><code>save_path = "/kaggle/working/qwen2.5-crossfade-merged"
merged_model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"💾 The full standalone merged model was saved to: {save_path}")
</code></pre>
<p><strong>How it works</strong>: Export the merged model and tokenizer together. The folder contains the complete <code>model.safetensors</code> weights and configuration files, ready to package and download.</p>

<h3>3. Import the adapted model into your local Ollama runtime</h3>
<p>
  After downloading the merged weights to your laptop or workstation, use <strong>Ollama</strong>, a local large model runtime, to register it as a service that's always available. It takes three steps:
</p>

<dl class="kv">
  <dt>Step 1. Write a small custom Modelfile</dt>
  <dd>Create a text file called <code>Modelfile</code> in the weights directory. Fill in the system prompt and sampling hyperparameters:
<pre><code>FROM ./qwen2.5-crossfade-merged

# Set the sampling temperature for autoregressive inference
PARAMETER temperature 0.7
PARAMETER top_p 0.9

# Set a custom system persona
SYSTEM """
You are a math and coding expert for Glass Player and the Crossfade audio transition algorithm.
You know Equal Power Fade, Overlap-Add, polyphase filtering, and how to derive time-frequency continuity. Give mathematically rigorous advice that can be put into practice.
"""
</code></pre>
  </dd>
  <dt>Step 2. Build the local model with Ollama</dt>
  <dd>Run one command in Terminal or PowerShell on your computer:
<pre><code>ollama create qwen-crossfade -f ./Modelfile
</code></pre>
  Ollama reads the safetensors weights from the directory, converts them internally to GGUF, and registers the result in its local model library. This is the "Export to GGUF / Ollama" step from the diagram. <code>ollama create</code> handles conversion in the same command, so this lecture skips a separate GGUF conversion command. Ollama has to support the model architecture, and it supports Qwen2.
  </dd>
  <dt>Step 3. Start an interactive conversation in the terminal</dt>
  <dd>
<pre><code>ollama run qwen-crossfade "Analyze the EQ attenuation slope when crossfading two electronic tracks at 128 BPM."
</code></pre>
  The model streams its analysis on your local CPU or GPU, with no internet connection or API fees.
  </dd>
</dl>

<h3>4. How do you call the model in real Crossfade project code?</h3>
<p>
  In your Crossfade audio processing pipeline (a Python project), just call the local REST endpoint. You don't need to install anything extra:
</p>

<pre><code># =====================================================================
# Crossfade DSP Pipeline: Autonomous Parameter Generation via Local Qwen
# =====================================================================

import json
import requests

def get_crossfade_dsp_params(track_a_bpm, track_b_bpm, genre="House"):
    """Ask the local fine-tuned Ollama model for the best transition parameters."""
    prompt = f"Recommend a Crossfade duration, transition window type, and low-frequency cut point for Track A (BPM={track_a_bpm}) and Track B (BPM={track_b_bpm})."
    
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen-crossfade",
            "prompt": prompt,
            "stream": False
        }
    )
    result = response.json()
    return result.get("response", "")

if __name__ == "__main__":
    print("🎵 Asking the custom local Qwen expert model for an audio transition strategy...")
    dsp_advice = get_crossfade_dsp_params(124.0, 128.0)
    print("\n[AI expert's suggested transition strategy]:")
    print(dsp_advice)
</code></pre>

<h3>5. 🎓 Large model capstone: How do you describe it on your CV or in your academic work?</h3>
<p>
  You've now gone from the principles behind modern large models all the way to deploying one:
  <strong>Get grounded in Karpathy's source code \(\to\) use Kaggle's free GPU \(\to\) adapt an open-source base model (Qwen-2.5 + LoRA) \(\to\) merge the weights and deploy to Ollama \(\to\) connect it to the Crossfade project</strong>.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">🌟</span>STAR template for quantifying your work in academic competitions, applications, and interviews</h4>
  <ul>
    <li>
      <strong>Situation</strong>: In interdisciplinary mathematical modeling for audio Crossfade, general-purpose large models lack domain knowledge of audio DSP, time-frequency energy conservation, and equal-power algorithms.
    </li>
    <li>
      <strong>Task</strong>: Fine-tune an open-source large model and deploy it on-device with low latency without buying hardware. Use only a free 16GB T4 in the cloud.
    </li>
    <li>
      <strong>Action</strong>:
       Use open-source Qwen-2.5 as the base model and LoRA's low-rank factorization to reduce the trainable parameters to about 0.07% (roughly 1.09 million).
      Put together a custom set of instructions on the math behind audio transitions and run supervised fine-tuning (SFT).
      Merge the weights with matrix addition (Merge and Unload), then use Ollama for local streaming inference.
    </li>
    <li>
      <strong>Result</strong>:
      Reduced per-inference cost to 0, brought on-device response latency below 200ms, and reached 100% answer accuracy on crossfade volume dips and energy conservation. The full pipeline worked, from fine-tuning the base model to edge deployment and integration with the algorithm.
    </li>
  </ul>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">What's the biggest benefit of running <code>model.merge_and_unload()</code> after fine-tuning to merge the LoRA weights into the base model?</p>
  <ul class="opts">
    <li>It doubles the number of model parameters</li>
    <li data-ok>It eliminates the two separate matrix multiplications and their VRAM access overhead during inference. It restores a standard self-contained model that general-purpose inference engines such as Ollama and vLLM can run directly.</li>
    <li>It lets the model understand human language directly without a tokenizer</li>
    <li>It automatically raises model precision to 64-bit floating-point</li>
  </ul>
  <p class="why">
    Before the merge, there's a backbone and an adapter branch. Afterward, the updates are part of the backbone weights. You no longer need the PEFT runtime, and any general-purpose inference framework can load the model directly.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">When you import a fine-tuned Qwen model into your local Ollama runtime, what's the main job of the <code>Modelfile</code>?</p>
  <ul class="opts">
    <li>It pays the software licensing fee to Ollama</li>
    <li data-ok>It specifies the path to the base model weights and configures sampling hyperparameters (such as temperature and top-p) and a system prompt tailored to the project. That makes the model a standalone local service you can call.</li>
    <li>It automatically connects to the internet to download the Python interpreter</li>
    <li>It clears all caches on your computer's GPU</li>
  </ul>
  <p class="why">
    Ollama's Modelfile is like a Dockerfile. It packages the weight path, system prompt, and sampling hyperparameters into a standard model definition you can run locally anytime.
  </p>
</div>
`

});
