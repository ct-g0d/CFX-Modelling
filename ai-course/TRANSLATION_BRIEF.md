# Translation brief — Chinese LLM course → English (`content-en/`)

Translate one part of a Chinese-language LLM course into English. The reader is the same audience as the original: ambitious high-school students and self-taught engineers who want real technical depth.

## The user's current instruction (overrides any older style note)

> "Use casual, yet professional and simple language to explain everything. It's meant to be a 1:1 with the original text."

So: **plain, conversational but professional English** — short sentences, everyday words, active voice, no filler and no stiff academic register. Explain things the way a knowledgeable friend would at a whiteboard. Do **not** summarize, shorten, editorialize, or "improve" the author's structure. A 1:1 translation means every paragraph, list item, table cell, accordion, quiz, worked calculation, aside and joke is present, in the same order, with the same meaning. Fidelity beats elegance.

## Paths

- Source (read-only): `D:\CFX Modelling\ai-course\content\<file>.js`
- Target (write here): `D:\CFX Modelling\ai-course\content-en\<same-filename>`
- NEVER modify anything in `content/`, `index.html`, `tools/`, or the checker.

## Exact output shape

```js
/* content-en/<file>.js — <English module label> */

COURSE.registerEn({

  id: "<EXACT same id string as the source>",

  title: "<Natural, precise English title>",

  tags: ["<English tag>", "..."],

  body: String.raw`
...translated HTML body...
`

});
```

Only these four keys: `id`, `title`, `tags`, `body`. Drop `part`, `num`, `en`, `minutes` from the source object. Keep the `id` byte-identical to the source.

## Non-negotiable rules

1. **Translate the FULL body.** Never summarize, shorten, merge, or drop a section, table, accordion, quiz, worked calculation, or "Aha!" block. Every paragraph, list item, table row, and quiz option must be present, in the same order.
2. **Preserve every HTML tag and attribute exactly**: same tag names, same nesting, same `class="..."` strings, same `id="..."`, same `href="#..."`, same `data-ok`, `data-ans`, `data-tol`, `data-calc`, `data-tterm`. Do not add or remove tags. `<br />` stays `<br />`.
3. Translate the *text* of `data-t="..."`, `data-d="..."`, `data-badge="..."`. Keep attribute names and quoting style.
4. **KaTeX math is untouched**: every `\( ... \)` and `\[ ... \]` must remain byte-identical (same symbols, same subscripts, same spacing). Translate any Chinese words *around* formulas, never inside them. Keep `\lt` where the source uses it. Never introduce `<` or `>` inside math.
5. **Never use a backtick or `${` inside the body.** Inline code goes in `<code>...</code>`. If the source shows a backtick inside `<code>`, render the word without backticks or use `&#96;`.
6. **Preserve `<pre><code>` blocks** and all indentation. Translate Chinese comments inside code to English; never translate identifiers, keywords, or string literals that are code.
7. Keep `&lt;`, `&gt;`, `&amp;` entities as-is (required for literal `<`/`>` in text).
8. **No Chinese characters** anywhere in the output body, except the Chinese term column of `90-appendix-a-glossary.js`. Also remove full-width punctuation (，。、；：！？（）「」) — use ASCII punctuation.
9. Numbers, units, model names, benchmark names, paper titles, URLs, and code identifiers stay as-is.
10. Keep the blank-line rhythm of the source (blank line between blocks) — it keeps diffs readable.

## Style

- Casual, professional, simple. Short sentences, plain words, active voice. Think "senior engineer explaining it at a whiteboard to a smart 16-year-old."
- No filler ("In this section, we will…"), no marketing tone, no stiff academic hedging. Keep the author's blunt, practical, occasionally wry voice. Do not sanitize strong claims.
- Technical terms: use the standard English term on first use; if the source gives a Chinese gloss, keep the concept but not the Chinese.
- Tables: keep header cells short and parallel.
- Quizzes: options should be plausible and the same length/register as the source; the `data-ok` option must stay on the same option number. `<p class="why">` must stay.

## Standard terminology (use consistently)

| Chinese | English |
|---|---|
| 大模型 / 大语言模型 | large model / large language model (LLM) |
| 底座 / 基座模型 | foundation / base model |
| 预训练 | pretraining |
| 微调 | fine-tuning |
| 对齐 | alignment |
| 注意力 / 自注意力 | attention / self-attention |
| 多头注意力 | multi-head attention |
| 因果掩码 | causal mask |
| 位置编码 | positional encoding |
| 残差流 | residual stream |
| 层归一化 | layer normalization |
| 前馈网络 | feed-forward network (FFN) |
| 词表 / 分词器 | vocabulary / tokenizer |
| 词元 | token |
| 嵌入 | embedding |
| 交叉熵 | cross-entropy |
| 困惑度 | perplexity |
| 梯度 / 反向传播 | gradient / backpropagation |
| 学习率 | learning rate |
| 批大小 | batch size |
| 序列长度 | sequence length |
| 显存 | VRAM (GPU memory) |
| 算力 | compute |
| 吞吐 / 延迟 | throughput / latency |
| 推理 | inference |
| 预填充 / 解码 | prefill / decode |
| 键值缓存 | KV cache |
| 量化 | quantization |
| 蒸馏 | distillation |
| 稀疏专家 / 混合专家 | sparse experts / mixture of experts (MoE) |
| 门控 | gating |
| 长上下文 | long context |
| 外推 | extrapolation |
| 缩放律 | scaling law |
| 数据并行 / 张量并行 / 流水并行 | data / tensor / pipeline parallelism |
| 激活值重计算 | activation recomputation (gradient checkpointing) |
| 检查点 | checkpoint |
| 断点续训 | resumable training |
| 智能体 | agent |
| 工具调用 | tool calling |
| 检索增强生成 | retrieval-augmented generation (RAG) |
| 上下文工程 | context engineering |
| 思维链 | chain of thought |
| 测试时计算 | test-time compute |
| 可解释性 | interpretability |
| 越狱 | jailbreak |
| 红队测试 | red-teaming |
| 幻觉 | hallucination |
| 灾难性遗忘 | catastrophic forgetting |
| 灾难性 | catastrophic |
| 过拟合 / 欠拟合 | overfitting / underfitting |
| 正则化 | regularization |
| 消融实验 | ablation study |
| 交叉验证 | cross-validation |
| 置换检验 | permutation test |
| 基线 | baseline |
| 超参数 | hyperparameter |
| 梯度累积 | gradient accumulation |
| 混合精度 | mixed precision |
| 参数高效微调 | parameter-efficient fine-tuning (PEFT) |
| 低秩适配 | low-rank adaptation (LoRA) |
| 直接偏好优化 | direct preference optimization (DPO) |
| 群组相对策略优化 | group relative policy optimization (GRPO) |
| 监督微调 | supervised fine-tuning (SFT) |
| 奖励模型 | reward model |
| 策略 / 参考策略 | policy / reference policy |
| 采样 | sampling |
| 贪心解码 | greedy decoding |
| 温度 | temperature |
| 束搜索 | beam search |
| 投机解码 | speculative decoding |
| 连续批处理 | continuous batching |
| 分页注意力 | PagedAttention |
| 首 token 延迟 | time to first token (TTFT) |
| 每 token 延迟 | inter-token latency |
| 每 token 成本 | cost per token |
| 订阅套利 | subscription arbitrage |
| 免费额度 | free quota |
| 代理 | proxy |
| 多线程舰队 | multithreaded fleet |
| 端到端 | end-to-end |
| 第一性原理 | first principles |
| 手算 | hand calculation / work it out by hand |
| 速查 | quick reference |
| 自测 | self-test |
| 深入 | Deep dive (collapsible block label) |
| 术语表 | glossary |
| 附录 | appendix |
| 本讲 | this lecture |
| 模块 | module |

## Glossary file special case (`90-appendix-a-glossary.js`)

Table rows look like `<tr><td>交叉熵</td><td>Cross-entropy</td><td>definition...</td></tr>`.

- **Keep the first `<td>` (the Chinese term) exactly as in the source** — bilingual reference column.
- Translate the second `<td>` only if it is Chinese; usually it is already English — keep it.
- Translate the definition `<td>` fully into English.
- Translate all prose, headings, and `data-d` tooltips around the tables. No other Chinese may remain.

## Large files (over ~40 KB)

Write the file in **sequential chunks** to avoid truncation:

1. `write` the header + first portion, ending with a sentinel line `__CONTINUE__` inside the raw string (on its own line).
2. `edit` replacing `__CONTINUE__` with the next portion + `__CONTINUE__` again.
3. Repeat; on the final chunk replace `__CONTINUE__` with the closing `\n\`\n\n});`.

Always finish with exactly:

```
`

});
```

## Self-check before reporting

Run from `D:\CFX Modelling\ai-course` (PowerShell):

```
node --check content-en/<file>.js
node "C:\Users\charl.CT\.t3\scratch\2026-11-28-look-at-my-study-plan-12db88b9\check_en.mjs" content-en/<file>.js
```

The checker compares tag counts, class strings, data-attribute counts, math delimiter counts, text-length ratio, id equality, backticks, `${`, and leftover Chinese. **It must print `OK` for every file.** If it reports a mismatch, fix the translation — do not edit the checker and do not "fix" the source.

Do NOT run `python tools/bundle_content.py`; the parent handles bundling.

## Report back

One short message: files produced, checker result per file, any deliberate deviations (there should be none).
