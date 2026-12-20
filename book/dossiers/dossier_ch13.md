# Dossier: Chapter 13 — Before the Spark: Word Geometry & The Eight Rebels at Google (2012–2017)

> **Timeline anchor:** December 2026. Part II looks backward across 2012–December 2026.
> **Grounding basis:** Strictly derived from `agent_guideline.md` (lines 1–121, 233–277, 1478–1547, 4675–4702) and `book/story_state.json`. Any detail not stored verbatim in those sections is explicitly flagged as needing primary-source extraction prior to final copy-lock.

---

## 1. Chapter Metadata & Budget

- **Book / Part:** *LLM Theory and Biography* — **Part II (Narrative Biography, 2012–December 2026)**
- **Chapter Title:** Chapter 13 — *Before the Spark: Word Geometry & The Eight Rebels at Google (2012–2017)*
- **Legacy Scope:** Legacy Ch 11, expanded with primary AlexNet, Word2Vec, Seq2Seq, Bahdanau, ResNet, AlphaGo, and Transformer sources.
- **Word Budget:** **4,500–5,500 words total** (hard floor 4,500w; hard ceiling 5,500w).
- **Structure:** **5 scenes × 850–1,000 words** (budgeted below to 4,520–4,850w so the chapter stays safely inside the 4,500–5,500w envelope without padding).
- **Study-Time Cap:** **<= 4 hours total** reading, note-taking, and digestion (estimated **~3.0–3.5 hours**).
- **Voice & Craft Contract:** Investigative technology nonfiction in the tradition of Steven Levy (*Wired*) and Gideon Lewis-Kraus (*The New Yorker*). Cold journalistic restraint: ground every beat in concrete dates, named actors, physical/corporate settings, and primary documentation; place the strongest skeptical counter-explanation beside each claim; let ambiguity stand without telling the reader how to feel. Zero equations. Active plain-English verbs, varied sentence cadence, rare dashes (**<= 3 dashes per 1,000 words**).

---

## 2. Causal Hand-offs

- **From Chapter 12 (*Minds Without Guarantees: Consciousness and Model Welfare Bridge*, 3,208w):**
  - `story_state.json` closes Part I with: *"Rewind to 2012 for Part II and Chapter 13 (2012–2017)."*
  - Part I finished the mechanical spine and halted at the limits of philosophical certainty about machine minds. Chapter 13 steps off the diagram and resets the clock to 2012—before the phrase "large language model" existed—to reconstruct the human decisions, hardware bets, and institutional friction that assembled the modern toolkit.
- **To Chapter 14 (*The Bet on Scale — GPT-1, Kevin Scott's Panic & ChatGPT, 2018–2022*):**
  - Google Research built the parallel Transformer engine and then hesitated to deploy it aggressively, weighed down by legitimate search-brand, accuracy, and serving-cost concerns while its eight co-authors drifted out the door.
  - **Chronological nuance (do not blur this):** Ilya Sutskever left Google Brain in **December 2015** to co-found OpenAI—roughly **eighteen months before** his former Google colleagues published *Attention Is All You Need* in **June 2017**. Do not frame Sutskever as walking out *in response to* the Transformer. He exited after AlexNet (2012) and Seq2Seq (2014), then bet his young nonprofit on scaling the parallel architecture that Google published in June 2017.
  - **Allowed closing hand-off:** Name Google's hesitation, the eight-author exodus, and Sutskever waiting at a young nonprofit called OpenAI to scale what Google invented. Stop there—no GPT-1/2/3/ChatGPT prose.

---

## 3. Narrative Scope & `<concept_locks>`

### Unlocked Here (2012–2017 Historical Beats, Actors & Settings)
- Pre-2012 statistical n-gram limits and sequential RNN bottlenecks (explained physically in plain English, zero equations).
- **2012:** AlexNet (Alex Krizhevsky, Ilya Sutskever, Geoffrey Hinton; two gaming GPUs; ImageNet classification).
- **2013:** Word2Vec (Tomas Mikolov et al.; turning words into vector geometry).
- **2014:** Seq2Seq (Ilya Sutskever et al.) and soft alignment attention (Dzmitry Bahdanau et al.).
- **2015:** ResNet skip connections (Kaiming He et al.; deep residual highways).
- **March 2016:** Google DeepMind's AlphaGo vs. Lee Sedol, Game 2, Move 37 (1-in-10,000 shoulder hit in Seoul).
- **June 2017:** *Attention Is All You Need* (`arXiv:1706.03762`) — Google Building 1945, the eight co-authors (Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan Gomez, Łukasz Kaiser, Illia Polosukhin; six born outside the US), the internal proposal decorated with cartoon *Transformers* characters, the Beatles-inspired title, discarding recurrence completely.
- **2017 & brief post-2017 codetta:** Google's search-reputation and cost hesitation; the eight-author exodus (seven co-founders across six startup lineages—Cohere, Character.AI, Adept/Essential AI, Inceptive, Sakana AI, NEAR—plus Łukasz Kaiser joining OpenAI).
- **Handoff baton only:** Ilya Sutskever leaving Google Brain in Dec 2015 to co-found OpenAI.

### Forbidden Until Later (Hard Locks — Zero Leaks)
- **Ch 14:** GPT-1, GPT-2, GPT-3, Kevin Scott's panic email, Microsoft partnership/Copilot, Dario Amodei / Anthropic split (Dec 2020/2021), ChatGPT (Nov 2022).
- **Ch 15:** LaMDA, Blake Lemoine, Bing "Sydney", Bard JWST $100B flop, April 2023 Google Brain + DeepMind merger, SolidGoldMagikarp, Feb 2024 Spanglish meltdown, Air Canada / Chevy chatbot incidents.
- **Ch 16:** LLaMA 1 4chan leak, `llama.cpp`, Nov 2023 Altman 5-day coup, Sutskever 52-page memo, Meta Llama 2–4, Mistral AI, NYT lawsuit, SB 1047, EU AI Act, GPT-4o "Her"/Sky, Sora, Google "No Moat" leak, Gemini 1.0 staged video demo, xAI Colossus / Grok-1.
- **Ch 17:** DeepSeek V2–V4.1, Liang Wenfeng, High-Flyer, Chinese IPOs (Z.ai, MiniMax), Qwen, Moonshot/Kimi, Cursor Composer 2, Anthropic distillation accusations, CISA AA26-251A.
- **Ch 18–23:** Golden Gate Claude, J-Space, Gemini 2.5 debugging loop, alignment faking, o3-mini `2503.11926`, Claude/Cursor rate-limit backlash, corporate blackmail tests, Project Vend, Vending-Bench 2, sandbox escapes, Soul Document, Spiritual Bliss Attractor, Grok 4.6–4.8, Gemini 4, Fable/Mythos 5.2, Anthropic IPO, Riemann proof.
- **Do NOT leak later corporate chapters for the 8 authors:** Mention only their initial post-Google departures (six startup lineages + Łukasz Kaiser to OpenAI). Do **not** include later 2024–2026 acquisitions, acquihires, or returns to Google.
- **Part I math lock:** Part I already taught embeddings (Ch 1), Q/K/V attention and residual blocks (Ch 2), gradient flow (Ch 3), and attention alternatives (Ch 11). Do not re-derive those mechanisms or repeat equations here.

---

## 4. Verified Chronology, Named Actors, Settings, Metrics & Short Verbatim Quotes (Epistemic-Tagged)

> **Epistemic Tag Legend:**
> - `[Confirmed]` — Verified by primary papers, official lab docs/retrospectives, or multi-outlet primary reporting.
> - `[Disputed/Allegation]` — Credibly reported accusation, lawsuit, or contested claim denied by the named party.
> - `[Rumor/Unverified]` — Anonymous leaks, single-source chatter, or unconfirmed speculation.

### Verified Timeline & Actor Ledger

- **2012 — AlexNet & ImageNet** `[Confirmed]`
  - **Actors:** Alex Krizhevsky, Ilya Sutskever, Geoffrey Hinton.
  - **Setting:** University of Toronto (note: verify exact lab/bedroom detail only from primary text before adding scene dressing).
  - **Fact:** Crushed the ImageNet benchmark using deep convolutional neural networks trained on **two gaming GPUs**, breaking the assumption that neural networks were too slow and fragile to beat hand-tuned features.
  - **Source:** Canonical NeurIPS PDF (`https://proceedings.neurips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf`).
  - **Note on missing exact numbers:** Exact Top-5 error rates, GPU model strings, and training-day counts are **not** stored inside `agent_guideline.md` lines 1478–1547; pull directly from the NeurIPS PDF before printing digits.

- **2013 — Word2Vec** `[Confirmed]`
  - **Actors:** Tomas Mikolov et al.
  - **Fact:** Introduced Word2Vec (`arXiv:1301.3781`), turning discrete words into dense geometric coordinates so semantic relationships mapped onto measurable directions—an early step beyond brittle statistical n-grams.
  - **Source:** `https://arxiv.org/abs/1301.3781`.
  - **Note on classic examples:** Do not quote specific analogy numbers or claim vector-arithmetic examples appear verbatim in `arXiv:1301.3781` without checking the paper PDF directly (the famous "king − man + woman ≈ queen" analogy should be verified against the exact Mikolov 2013 paper text before citing it as coming from `1301.3781`).

- **2014 — Sequence-to-Sequence (Seq2Seq)** `[Confirmed]`
  - **Actors:** Ilya Sutskever et al. (Google).
  - **Fact:** Published Seq2Seq (`arXiv:1409.3215`), feeding variable-length input sequences step-by-step through a recurrent encoder into a fixed summary bottleneck before decoding output sequences—working well on short passages, choking on long ones because everything had to squeeze through one narrow pipe.
  - **Source:** `https://arxiv.org/abs/1409.3215`.

- **2014 — Soft Alignment Attention** `[Confirmed]`
  - **Actors:** Dzmitry Bahdanau et al.
  - **Fact:** Added soft alignment attention (`arXiv:1409.0473`), allowing a decoder to look back dynamically across every input word rather than relying solely on a single fixed-length summary vector. Solved the bottleneck's worst compression loss, yet remained strapped onto a slow, word-by-word sequential RNN backbone.
  - **Source:** `https://arxiv.org/abs/1409.0473`.

- **2015 — ResNet Skip Connections** `[Confirmed]`
  - **Actors:** Kaiming He et al.
  - **Fact:** Introduced residual skip connections (`arXiv:1512.03385`), creating direct highways so signals and learning updates could bypass deep stacks of layers instead of vanishing. Unlocked deep architectures as a routine engineering building block.
  - **Source:** `https://arxiv.org/abs/1512.03385`.

- **December 2015 — Sutskever Departs Google Brain** `[Confirmed]` *(handoff anchor from prompt)*
  - **Actors:** Ilya Sutskever.
  - **Fact:** Left Google Brain in December 2015 to co-found OpenAI—18 months prior to *Attention Is All You Need* (June 2017). Used strictly as the closing causal hand-off baton to Chapter 14; do not narrate OpenAI's founding debates here.

- **March 2016 — AlphaGo vs. Lee Sedol, Game 2, Move 37** `[Confirmed]`
  - **Actors:** Lee Sedol, Google DeepMind's AlphaGo team (verify specific human names from DeepMind primary sources before naming anyone beyond Lee Sedol and DeepMind).
  - **Setting:** Seoul, South Korea.
  - **Fact:** In Game 2 of the five-game match, AlphaGo played **Move 37**, a **1-in-10,000** shoulder hit that broke centuries of human Go intuition—announcing publicly that neural networks paired with search could uncover alien strategies humans never explicitly taught.
  - **Sources:** `https://deepmind.google/research/alphago` and `https://deepmind.google/blog/10-years-of-alphago` (note: the 10-year blog retrospective aligns with the book's December 2026 vantage point).
  - **Note on missing exact details:** Exact game date (March 2016 day-of-month), final 4–1 match tally, and commentator/Lee Sedol verbatim quotes are **not** stored inside `agent_guideline.md` lines 1478–1547; pull directly from the DeepMind pages before quoting.

- **June 2017 — *Attention Is All You Need* & The Eight Rebels** `[Confirmed]` *(paper facts)* / `[Confirmed]` *as reported retrospective testimony* *(internal studio anecdotes & hesitations)*
  - **Actors (exact 8-author roster):** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan Gomez, Łukasz Kaiser, and Illia Polosukhin. **Six of the eight were born outside the United States.**
  - **Setting:** Google Building 1945 (Google Brain / Google Research, Mountain View).
  - **Key facts:**
    - Discarded recurrence completely in favor of parallel self-attention, allowing training hardware to process whole passages simultaneously instead of waiting token by token.
    - Internal proposal document was decorated with **cartoon *Transformers* characters**.
    - Paper title (*Attention Is All You Need*) was inspired by the **Beatles**.
    - All internal Google hesitations, Building 1945 atmosphere, and proposal anecdotes must be attributed explicitly to Steven Levy's *Wired* interviews as reported retrospective testimony—not contemporaneous transcripts.
  - **Sources:** `https://arxiv.org/abs/1706.03762` (canonical paper; see Source Dump Audit for missing row!) and `https://www.wired.com/story/eight-google-employees-invented-modern-ai-transformers-paper/`.

- **The Eight-Author Exodus (Post-June 2017 Codetta)** `[Confirmed]`
  - **Fact:** All eight co-authors eventually left Google:
    - **Seven co-founders across six startup lineages:** Cohere, Character.AI, Adept / Essential AI (two co-founders sharing this lineage), Inceptive, Sakana AI, and NEAR.
    - **One joining OpenAI:** Łukasz Kaiser.
  - **Verification required before printing individual author-to-company pairings or exact departure months:** `agent_guideline.md` line 1499 lists the group totals and company names without printing the 1-to-1 author-to-startup table or exit years. Cross-check each pairing against Levy's *Wired* piece prior to copy-lock.

### Short Verbatim Quotes Status (Zero-Fabrication Rule)
- `agent_guideline.md` lines 1478–1547 contain **zero full verbatim interview sentences** from Steven Levy's *Wired* piece, DeepMind's AlphaGo pages, or the five arXiv/NeurIPS papers. Only exact labels/titles are stored verbatim:
  - Paper title: *"Attention Is All You Need"*
  - Move label / probability: *"Move 37"*, *"1-in-10,000"*
  - Descriptor: *"cartoon Transformers"*
  - Reference: *"the Beatles"*
- **Drafting mandate:** Do **not** invent dialogue, paraphrases in quotation marks, or remembered quotes from Levy, Lee Sedol, Hinton, Sutskever, Shazeer, or Vaswani. Before drafting Scene 3–5 quotation blocks, pull 1–2 short verified verbatim excerpts directly from:
  1. Steven Levy, *Wired* (Building 1945, cartoon doc, Beatles title, Google hesitation).
  2. `deepmind.google/blog/10-years-of-alphago` (Move 37 framing / human reaction).
  3. `arXiv:1706.03762` abstract or conclusion (1 short line on dispensing with recurrence entirely).
  4. `arXiv:1409.3215` / `arXiv:1409.0473` / `arXiv:1301.3781` (optional 1-line archival quotes).

### Mandatory Caveats & Skeptical Counter-Arguments
1. **Google's 2017 caution was not simple incompetence:** Do not write Google executives as cartoon villains. In 2017, Google operated the world's dominant search product with real reputation risk around hallucinated answers, massive incumbent serving-cost economics, and strict reliability expectations across billions of queries. Hesitating to ship an unvetted generative architecture inside Search was a rational institutional risk assessment—even if it proved strategically costly.
2. **Retrospective testimony vs. primary minutes:** Building 1945 scenes, the cartoon *Transformers* pitch doc, the Beatles title story, and internal frustrations rely on post-hoc interviews reported in Steven Levy's *Wired* feature. Tag or attribute them clearly as retrospective testimony rather than contemporaneous boardroom transcripts.
3. **Zero equations:** Explain the shift from RNNs to Transformers strictly physically—e.g., reading a sentence one word at a time down a single-lane corridor vs. laying the whole page flat on a table so every word checks every other word at once.
4. **No premature "AGI" or LLM teleology:** In 2012–2017, none of these papers advertised "LLMs" or modern chat assistants. AlexNet was image classification; Word2Vec was word embeddings; Seq2Seq, Bahdanau, and the Transformer targeted **machine translation**; AlphaGo was a board game. Show how disparate tools assembled without anyone holding a 2026 blueprint.
5. **No `[Disputed/Allegation]` or `[Rumor/Unverified]` rows inside Ch 13's dump:** All 29 rows in the Ch 13 dump carry `[Confirmed]` tags in `agent_guideline.md`. Do not manufacture rumors or controversies for 2012–2017; save `[Disputed/Allegation]` and `[Rumor/Unverified]` threads for the chapters where primary reporting documents them (Ch 14–23).

---

## 5. Source Dump Audit (All 29 Rows + GDoc Repair Audit)

### Audit Summary
- **Total rows in `agent_guideline.md` lines 1514–1544:** **29 rows** (exact count: 8 clean primary + 8 duplicate mirrors/aggregators + 10 secondary references/essays/surveys/videos + 3 off-topic/anachronistic = **29**).
- **Critical Omission Discovered:** Canonical Transformer paper **`https://arxiv.org/abs/1706.03762`** is cited inline in `dossier_ch13` (line 1498) and the Footnote Repair Audit (line 4682), **but is missing its own row in the 29-row Ch 13 dump!** Add it as the primary Transformer anchor.

### A. Clean Primary Sources (8 Rows in Dump + 1 Missing Mandatory Row)
- **Missing Row [ADD]:** *Attention Is All You Need* (Vaswani et al., June 2017) — `https://arxiv.org/abs/1706.03762` (`[Confirmed]`, Primary Paper).
- **Row 1:** *Efficient Estimation of Word Representations in Vector Space* (Word2Vec, Mikolov et al., 2013) — `https://arxiv.org/abs/1301.3781` (`[Confirmed]`, Primary Paper).
- **Row 2:** *Neural Machine Translation by Jointly Learning to Align and Translate* (Bahdanau et al., 2014) — `https://arxiv.org/abs/1409.0473` (`[Confirmed]`, Primary Paper).
- **Row 3:** *Deep Residual Learning for Image Recognition* (ResNet, He et al., 2015) — `https://arxiv.org/abs/1512.03385` (`[Confirmed]`, Primary Paper).
- **Row 5:** *Sequence to Sequence Learning with Neural Networks* (Seq2Seq, Sutskever et al., 2014) — `https://arxiv.org/abs/1409.3215` (`[Confirmed]`, Primary Paper).
- **Row 11:** *AlphaGo - Google DeepMind* — `https://deepmind.google/research/alphago` (`[Confirmed]`, Primary Lab Page).
- **Row 12:** *AlphaGo at 10: How AI Innovation Is Paving the Path to AGI* — `https://deepmind.google/blog/10-years-of-alphago` (`[Confirmed]`, Primary Lab Retrospective — 2026 vantage point fits timeline).
- **Row 23:** *ImageNet Classification with Deep Convolutional Neural Networks* (AlexNet, Krizhevsky, Sutskever, Hinton, 2012) — `https://proceedings.neurips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf` (`[Confirmed]`, Canonical Primary PDF).
- **Row 26:** Steven Levy (*Wired*), *Eight Google Employees Invented Modern AI* — `https://www.wired.com/story/eight-google-employees-invented-modern-ai-transformers-paper` (`[Confirmed]`, Primary Investigative Journalism — note minor trailing-slash variance vs. lines 1498 and 4682).

### B. Duplicate Mirrors & Bibliographic Aggregators (8 Rows — Drop from Footnotes, Cite Canonical Above)
- **AlexNet duplicates of Row 23 (6 rows):**
  - **Row 9:** `http://www.cs.toronto.edu/~uaig/meetings/ImageNet.pdf` (university reading-group mirror).
  - **Row 10:** `https://dblp.org/rec/conf/nips/KrizhevskySH12` (bibliographic metadata record only).
  - **Row 16:** `https://github.com/tiagotvv/ml-papers/blob/master/convolutional/ImageNet_Classification_with_Deep_Convolutional_Neural_Networks.md` (community Markdown summary).
  - **Row 22:** `https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks` (NeurIPS HTML landing page for same paper as Row 23).
  - **Row 24:** `https://www.researchgate.net/publication/319770183_Imagenet_classification_with_deep_convolutional_neural_networks` (ResearchGate mirror).
  - **Row 25:** `https://web.cs.ucdavis.edu/~yjlee/teaching/ecs289g-winter2018/alexnet.pdf` (course syllabus PDF mirror).
- **Hugging Face paper-page mirrors (2 rows):**
  - **Row 17:** `https://huggingface.co/papers/1512.03385` (mirror of Row 3).
  - **Row 18:** `https://huggingface.co/papers/1409.3215` (mirror of Row 5).

### C. Secondary References, Essays, Surveys & Video Uploads (10 Rows — Background Only, Never Primary Sole Source)
- **Row 8:** `https://chunks.app/story/alphagos-move-37` (low-authority explainer summary).
- **Row 13:** `https://en.wikipedia.org/wiki/AlphaGo_versus_Lee_Sedol` (secondary encyclopedia reference; use only to cross-check match dates/records against DeepMind).
- **Row 14:** `https://en.wikipedia.org/wiki/Attention_Is_All_You_Need` (secondary encyclopedia reference; **do not cite instead of `arXiv:1706.03762`**).
- **Row 15:** `https://github.com/PatrickWiloak/genai-research-papers-summarized/blob/main/explainers/history/timeline-of-ai.md` (low-authority community GitHub timeline).
- **Row 19:** `https://www.johnmenick.com/writing/move-37-alpha-go-deep-mind.html` (secondary essay/commentary).
- **Row 20:** `https://www.mdpi.com/2079-9292/14/18/3580` (modern secondary survey; lower venue prestige than NeurIPS/arXiv primary papers).
- **Row 21:** `https://www.moussemagazine.it/magazine/john-menick-ai-1-2016` (**duplicate republish of Row 19**, John Menick essay).
- **Row 27:** `https://www.youtube.com/watch?v=vI9BllT7ovg` (Move 37 community video).
- **Row 28:** `https://www.youtube.com/watch?v=JNrXgpSEEIE` (Move 37 match clip upload).
- **Row 29:** `https://www.youtube.com/watch?v=WQKQnyNQo_Y` (Move 37 community video).

### D. Off-Topic / Anachronistic Rows (3 Rows — Exclude from Ch 13 Bibliography)
- **Row 4:** `https://arxiv.org/abs/1609.03441` (*Read, Tag, and Parse All at Once, or Fully-neural Dependency Parsing*) — **Off-topic**; not part of Ch 13's AlexNet–Transformer spine.
- **Row 6:** `https://arxiv.org/abs/1706.06462` (*Towards Proof Synthesis Guided by Neural Machine Translation...*) — **Off-topic**; almost certainly ingested via an arXiv `1706.` ID-prefix / "Neural Machine Translation" search collision with `1706.03762`.
- **Row 7:** `https://blog.google/technology/ai/introducing-pathways-next-generation-ai-architecture` (*ML Pathways*) — **Anachronistic / tangential**; Google's Pathways announcement belongs to a later era, outside the 2012–2017 primary arc.

### GDoc Footnote Repair Audit Confirmation (`agent_guideline.md` line 4682)
- **GDoc #72 (`scribd.com/.../Attention-is-All-You-Need-Wikipedia`):** Confirmed replaced with `https://arxiv.org/abs/1706.03762` (and flagged above to insert as a proper row in the Ch 13 dump).
- **GDoc #186 (`wikidata.org/wiki/Q30249683` misattached next to Steven Levy *Wired*):** Confirmed replaced with `https://www.wired.com/story/eight-google-employees-invented-modern-ai-transformers-paper/` (matches Row 26, modulo trailing slash).
- **Manual Link Verification Shortlist (lines 4693–4702):** Zero Ch 13 URLs appear on the 10-item timeout/403/429 verification shortlist.

### Factual Discrepancies & Drafting Risks Flagged
1. **`arXiv:1706.03762` omitted from the 29-row dump** while unrelated `arXiv:1706.06462` appears at Row 6. Restore `1706.03762` explicitly.
2. **Startup count phrasing (`agent_guideline.md` line 1499):** "seven co-founding major AI startups" lists **six** parenthetical lineages (`Cohere`, `Character.AI`, `Adept/Essential AI`, `Inceptive`, `Sakana AI`, `NEAR`) because two co-founders share the Adept/Essential AI lineage. Write accurately: **"seven co-founders across six startup lineages, while Łukasz Kaiser joined OpenAI."**
3. **Scene sum floor vs. chapter budget floor:** `agent_guideline.md` lines 1506–1510 give scene minimums summing to 4,400w (850+850+900+950+850), 100w **below** the 4,500w chapter minimum. Rebalanced below to 4,520–4,850w.
4. **Dec 2015 vs. June 2017 ordering:** Sutskever left Google Brain in Dec 2015—**before** the June 2017 Transformer paper. Never imply the paper triggered his exit.
5. **No pre-extracted verbatim quotes in guideline lines 1478–1547:** Pull and verify short verbatim quotes from `arXiv:1706.03762`, Steven Levy's *Wired* feature, and DeepMind's AlphaGo pages before drafting final quotation marks.
6. **Per-author exit pairings / dates & AlexNet/Move 37 granular stats:** Verify individual author-to-startup mappings, exact ImageNet error rates, and exact March 2016 day-of-month / game score directly from primary sources rather than filling gaps from memory.

---

## 6. Scene-by-Scene Beat Outline (5 Scenes, Total 4,520–4,850w)

> Target range guarantees every scene lands inside `850–1,000w` **and** total chapter length lands cleanly inside `4,500–5,500w`.

### Scene 1 — Two Gaming GPUs in Toronto (2012–2014)
- **Target Words:** `880–950w`
- **Physical Setting:** Rewind from Part I's closing philosophical questions to academic compute labs circa 2012—before "LLM" existed—specifically the University of Toronto vision group working on consumer gaming hardware, then Google's early language-representation research.
- **Named Actors:** Alex Krizhevsky, Ilya Sutskever, Geoffrey Hinton; Tomas Mikolov et al.
- **Key Dates:** 2012 (AlexNet / ImageNet), 2013 (Word2Vec).
- **Plain-English Zero-Equation Technical Beats:**
  - Why brittle statistical n-grams choked on language: counting short neighboring word fragments collapses as soon as phrasing shifts across a sentence.
  - AlexNet's hardware gamble: running deep neural layers across two consumer gaming GPUs broke the assumption that deep learning was impractical—even though the breakthrough came from **image classification**, not text.
  - Word2Vec turning words into geometry: assigning each word a position in shared coordinate space so meaning became proximity and direction rather than dictionary lookup tables.
- **Epistemic Tags to Include:** `[Confirmed]` on AlexNet (`proceedings.neurips.cc` PDF), two gaming GPUs, and Word2Vec (`arXiv:1301.3781`). Flag if exact ImageNet error digits are pulled from PDF first.
- **Scene-to-Scene Handoff:** Static word coordinates gave machines a map of individual words, not a way to read or translate whole sentences where word order changes meaning. That hands off to sequence models in Scene 2.

### Scene 2 — Bottlenecks & Residual Highways (2014–2015)
- **Target Words:** `880–950w`
- **Physical Setting:** Machine-translation research labs at Google and academic NLP groups (2014), alongside Microsoft Research's computer-vision push (2015; verify exact lab attribution in `arXiv:1512.03385` before naming location).
- **Named Actors:** Ilya Sutskever et al.; Dzmitry Bahdanau et al.; Kaiming He et al.
- **Key Dates:** 2014 (Seq2Seq & Bahdanau attention), 2015 (ResNet), brief chronological marker note on Sutskever's **December 2015** departure from Google Brain to co-found OpenAI (plant this cleanly **here** or reserve its payoff for Scene 5 so the timeline stays airtight—never blur it past 2017!).
- **Plain-English Zero-Equation Technical Beats:**
  - Seq2Seq's bottleneck: feeding a sentence one word at a time and forcing an entire meaning through a single narrow summary pipe before translating it back out. Long sentences drowned the pipe.
  - Bahdanau's soft alignment rescue: letting the translator glance back at *every* input word dynamically while producing each output word—relieving the memory jam, yet still trapped on a slow, word-by-word assembly line that refused to parallelize cleanly.
  - ResNet's skip connections: building bypass lanes straight across deep stacks of layers so learning signals did not fade out on long climbs.
- **Epistemic Tags to Include:** `[Confirmed]` on Seq2Seq (`arXiv:1409.3215`), Bahdanau (`arXiv:1409.0473`), ResNet (`arXiv:1512.03385`), and Dec 2015 Sutskever exit.
- **Skeptical Counter-Note:** Note explicitly that none of these papers promised general-purpose chat models; they were solving narrow vision and translation engineering problems piece by piece.
- **Scene-to-Scene Handoff:** By late 2015, the mechanical spare parts—GPUs, word geometry, soft attention, residual highways—sat on separate shelves. It took a live public shock in Seoul to show how far learned intuition could surpass human rules.

### Scene 3 — Move 37 in Seoul (March 2016)
- **Target Words:** `920–1,000w`
- **Physical Setting:** Tournament hall in Seoul, South Korea, March 2016 (pull verified room/commentator specifics from DeepMind's primary pages before adding sensory detail).
- **Named Actors:** Lee Sedol, Google DeepMind's AlphaGo team.
- **Key Dates:** March 2016 (Game 2, Move 37).
- **Plain-English Zero-Equation Technical Beats:**
  - Why Go broke brute-force computing: far too many legal board states for classical tree-search programs to exhaust.
  - How AlphaGo combined neural intuition with search (plain English, no Bellman/MCTS equations) to prune hopeless branches and evaluate territory globally.
  - Move 37: a **1-in-10,000** shoulder hit that defied human Go orthodoxy—making visible to the public and executives alike that neural systems were no longer merely mimicking human demonstrations, they were discovering strategies outside human playbook intuition.
- **Epistemic Tags to Include:** `[Confirmed]` on AlphaGo vs. Lee Sedol Game 2, Move 37, and the 1-in-10,000 figure (`deepmind.google/research/alphago`, `deepmind.google/blog/10-years-of-alphago`).
- **Skeptical Counter-Note:** AlphaGo succeeded inside a closed, perfectly observable board game with crisp win/loss scoring. Open-ended human language had no clean board or referee—meaning Go dominance did not automatically prove language intelligence.
- **Scene-to-Scene Handoff:** While DeepMind stunned the world in Seoul on a closed board game, a small cluster of researchers back at Google in Mountain View still faced the slow, sequential bottleneck inside language translation.

### Scene 4 — Eight Rebels and a Cartoon Proposal (2017)
- **Target Words:** `960–1,000w`
- **Physical Setting:** Google Building 1945 (Google Brain / Google Research, Mountain View).
- **Named Actors:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan Gomez, Łukasz Kaiser, Illia Polosukhin (**exact 8-author roster; six born outside the United States**).
- **Key Dates:** June 2017 (*Attention Is All You Need*, `arXiv:1706.03762`).
- **Plain-English Zero-Equation Technical Beats:**
  - The core heresy: throwing out recurrence completely instead of patching it.
  - Physical analogy (one concrete analogy, zero math): instead of passing a note word-by-word down a single-file hallway where worker #20 waits on worker #19, lay the entire page flat across a drafting table so every word inspects every other word simultaneously.
  - Why that mattered to hardware: parallel self-attention unlocked modern GPU/TPU throughput in a way sequential RNNs structurally could not.
  - Human texture grounded strictly in Steven Levy's *Wired* reporting: the internal proposal decorated with cartoon *Transformers* characters, the collaborative friction inside Building 1945, and titling the paper after the Beatles.
- **Epistemic Tags to Include:** `[Confirmed]` on paper date, 8-author roster, 6 born outside US, discarding recurrence (`arXiv:1706.03762`); explicitly attribute Building 1945 anecdotes, cartoon *Transformers* doc, and Beatles title as `[Confirmed]` *reported retrospective testimony* from Steven Levy's *Wired* interviews.
- **Scene-to-Scene Handoff:** The eight authors proved the new engine worked on translation and published it openly on arXiv. Then came the harder institutional question: what does the world's most profitable search company do with an invention that speaks fluently—and sometimes invents things?

### Scene 5 — The Invention Google Wouldn't Ship (2017 & Exodus Codetta)
- **Target Words:** `880–950w`
- **Physical Setting:** Google's Mountain View research-to-product divide (2017), closing on a clean wide-angle flash-forward across the scattering authors and an external pivot toward OpenAI.
- **Named Actors:** The eight Transformer authors (note individual author-to-company pairings only after verifying against Levy's *Wired* piece), Google leadership (avoid naming unverified execs), Łukasz Kaiser, Ilya Sutskever (baton hand-off only).
- **Key Dates:** June 2017 publication; post-2017 departure codetta; Dec 2015 Sutskever callback (explicitly clarified as **18 months prior** to June 2017!).
- **Plain-English Zero-Equation Technical Beats:**
  - **The legitimate institutional case for Google's caution:** Defending the reliability of Search was not cowardice or cluelessness. Generative outputs carried real brand and accuracy risks in 2017, plus heavy serving costs per query that clashed with established search-engine economics.
  - **The open-publication irony:** Publishing *Attention Is All You Need* freely gave every competitor the blueprint while internal product teams hesitated to overhaul core Search.
  - **The Exodus (clean flash-forward codetta):** All eight authors eventually walked out—seven co-founders across six startup lineages (Cohere, Character.AI, Adept/Essential AI, Inceptive, Sakana AI, NEAR), while Łukasz Kaiser joined OpenAI. Keep strictly free of 2024–2026 corporate plotlines.
  - **Exact Handoff to Chapter 14:** Close on the timeline twist: Ilya Sutskever had *already* left Google Brain in December 2015—eighteen months before Building 1945 posted the Transformer paper—to co-found a small nonprofit called OpenAI. He did not wait for Google's internal debate to resolve. He took the blueprint his former colleagues published freely in June 2017 and prepared to bet everything on scale. -> **Chapter 14.**
- **Epistemic Tags to Include:** `[Confirmed]` on Google hesitation attributed to Levy's *Wired* retrospective testimony; `[Confirmed]` on 8-author exodus (`agent_guideline.md` line 1499) and Sutskever's Dec 2015 OpenAI exit.
- **Skeptical Counter-Note:** Place the strongest defense of Google's 2017 caution directly alongside the "missed opportunity" framing—avoid hindsight smugness.

---

## 7. Anti-Fabrication & Strip List

Before ANY scene clears Fresh-Context Dual-Gate review (or risks `HALT_FACTUAL_GATE`), enforce every check below:

- [ ] **Zero invented dialogue or inner monologue:** No imagined hallway banter, whiteboard arguments, sleepless nights, or unspoken thoughts from Hinton, Sutskever, Lee Sedol, Vaswani, Shazeer, or Google executives.
- [ ] **Zero fabricated verbatim quotes:** Never put remembered paraphrases inside quotation marks. Pull every quoted line verbatim from verified primary sources (`arXiv:1706.03762`, Steven Levy's *Wired* piece, DeepMind AlphaGo pages) or keep strictly indirect attribution.
- [ ] **Zero unverified granular metrics:** Do not fill in ImageNet Top-5 error percentages, exact GPU model names (e.g., GTX 580), exact March 2016 day-of-month, final 4–1 match tally, or per-author exit years unless verified directly against the cited primary PDF/article before printing.
- [ ] **Zero equations or derivations:** No LaTeX, no attention formulas, no vector dot products, no residual sum algebra, no gradient equations. Physical analogies only.
- [ ] **Zero Markdown tables in final chapter prose:** Keep tables confined to planning dossiers; drafted chapters read as continuous literary nonfiction prose.
- [ ] **Dash budget:** Rare em/en dashes (**<= 3 dashes per 1,000 words**).
- [ ] **Zero melodrama or unearned epiphanies:** No "changed humanity forever," "the spark that ignited the god-machine," or teleological foresight lines. Cold Steven Levy / Gideon Lewis-Kraus restraint.
- [ ] **Zero anachronisms or premature Ch 14+ leaks:**
  - Do NOT mention GPT-1, GPT-2, GPT-3, Kevin Scott, Microsoft Copilot, Anthropic split, or ChatGPT (Ch 14).
  - Do NOT mention LaMDA, Lemoine, Sydney, Bard JWST error, or the April 2023 Brain+DeepMind merger (Ch 15).
  - Do NOT mention LLaMA, Altman coup, "No Moat" leak, Mistral, Gemini 1.0, or xAI/Grok (Ch 16).
  - Do NOT mention DeepSeek, Z.ai, Kimi, Qwen, MiniMax, or distillation wars (Ch 17).
  - Do NOT mention post-2022 acquisitions or returns involving any of the eight Transformer authors.
- [ ] **Do NOT distort Sutskever's timeline:** Explicitly keep Dec 2015 (OpenAI co-founding) *before* June 2017 (*Attention Is All You Need*).
- [ ] **Attribute retrospective testimony cleanly:** Building 1945 details, cartoon *Transformers* pitch doc, Beatles title, and Google hesitation = attributed explicitly to Steven Levy's *Wired* interviews (`[Confirmed]` as reported retrospective testimony).
- [ ] **Cite canonical primary URLs, never dump duplicates/off-topic rows:** Cite `arXiv:1706.03762` (NOT `1706.06462` and NOT Wikipedia), NeurIPS PDF Row 23 (NOT ResearchGate/course mirrors), and exclude `arXiv:1609.03441` and 2021 ML Pathways blog.
- [ ] **Hard word-count gate:** Verify every scene is `850–1,000w` and full chapter totals **`4,500–5,500w`**.
- [ ] **Hard Pass-3 fail-safe:** Any ungrounded stat, misattributed quote, unlabeled testimony, missing Google-caution caveat, or Ch 14+ leak triggers `HALT_FACTUAL_GATE`—never force a PASS.
