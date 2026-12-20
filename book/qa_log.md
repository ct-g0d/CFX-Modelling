# Section 1 (Part I) QA Log

All regex gate (`book/qa_gate.py`) and fresh-context Critic (`Prompt C`) verdicts for Chapters 1–12 are logged below.

| Chapter | Chunk | Words | Em-Dashes/1k | Regex Gate | Critic Pass | Verdict | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Ch 1 | Chunk 1 | ~882 | 0.0 | PASS | Pass 1 -> Fixed 3 surgical notes (incl. 1 factual) | PASS | `"The"` no leading space; lower-end 6k/18k anchor; literal glitch behavior |
| Ch 1 | Chunk 2 | ~867 | 0.0 | PASS | Pass 1 -> Fixed 2 surgical notes | PASS | Vector subtraction phrasing; dropped premature `(tired vs wide)` cue |
| Ch 1 | Chunk 3 | 893 | 0.0 | PASS | Pass 1 -> Fixed 2 surgical notes | PASS | Split min-p sentence; tightened tone |
| Ch 1 | Chunk 4 | 891 | 0.0 | PASS | Pass 1 -> Fixed 2 surgical notes (incl. 1 causal-direction fix) | PASS | Fixed causal look-back framing; unified penalty-meter analogy |
| Ch 1 | **TOTAL** | **3,540** | **0.0** | **PASS** | **All 4 chunks PASS** | **LOCKED** | Assembled `book/chapters/ch01.md` (budget 3,400–4,200w) |
| Ch 2 | Chunk 1 | ~867 | 0.0 | PASS | Pass 1 -> Fixed 1 repetition note | PASS | Replaced duplicate `Even` opener and `borrowing budget` |
| Ch 2 | Chunk 2 | ~820 | 0.0 | PASS | Pass 1 -> Fixed 4 surgical notes (incl. 2 factual) | PASS | Single analogy (`privacy curtain`); anchored permutation on `"because"`; exact RoPE rotation handoff |
| Ch 2 | Chunk 3 | ~816 | 0.0 | PASS | Pass 1 -> Fixed 3 surgical notes (incl. 2 factual) | PASS | Separated Llama 3 `8k` vs 3.1 `128k`; tightened handoff opener; `R_{m,j}` subscript; dossier-grounded citation |
| Ch 2 | Chunk 4 | ~816 | 0.0 | PASS | Pass 1 -> Fixed 2 surgical notes (incl. 1 factual) | PASS | Clarified LayerNorm also uses `γ`; removed stacked `valve` analogy |
| Ch 2 | Chunk 5 | 804 | 0.0 | PASS | Pass 1 -> Fixed 5 surgical notes (incl. 2 factual) | PASS | Fixed `<0.01%` activations denominator; tempered QK-Norm; unified `highway` + `mixing console` analogy; added untied exit projection |
| Ch 2 | **TOTAL** | **4,118** | **0.0** | **PASS** | **All 5 chunks PASS** | **LOCKED** | Assembled `book/chapters/ch02.md` (budget 3,600–4,400w) |
| Ch 3 | Chunk 1 | ~843 | 0.0 | PASS | Pass 1 -> Fixed 2 factual notes | PASS | Separated FineWeb from Smol Training Playbook; dropped ungrounded runtime claim |
| Ch 3 | Chunk 2 | ~826 | 0.0 | PASS | Pass 1 -> Fixed HALT_FACTUAL_GATE + 2 notes | PASS | Fixed `arXiv:2410.12954` vs Gerstgrasser `arXiv:2404.01413`; fixed Panickssery self-recognition; split 79w sentence |
| Ch 3 | Chunk 3 | ~826 | 0.0 | PASS | Pass 1 -> Fixed 2 factual notes | PASS | Fixed per-weight gradient & `probability` vs `odds`; fixed per-parameter AdamW vs matrix-aware Muon |
| Ch 3 | Chunk 4 | ~832 | 0.0 | PASS | Pass 1 -> Fixed 3 notes (incl. 2 factual) | PASS | Glossed active params -> Ch 8; swapped `highway` -> `toll plaza`; fixed `1.0 + 1e-4 -> 1.0` BF16 rounding |
| Ch 3 | Chunk 5 | 763 | 0.0 | PASS | Pass 1 -> Fixed 5 surgical notes (incl. 3 factual) | PASS | Fixed Nanda `p = 113` modulus; fixed training loss -> 0 gradient; dropped ungrounded MTBF; split Belkin/Nakkiran |
| Ch 3 | **TOTAL** | **4,084** | **0.0** | **PASS** | **All 5 chunks PASS** | **LOCKED** | Assembled `book/chapters/ch03.md` (budget 3,600–4,400w) |
| Ch 4 | Chunk 1 | ~898 | 0.0 | PASS | Pass 1 -> Fixed 2 notes (incl. 1 factual) | PASS | Fixed rigid cosine horizon failure direction; tightened Ch 3 handoff wording |
| Ch 4 | Chunk 2 | ~891 | 0.0 | PASS | Pass 1 -> Fixed 3 notes | PASS | Explained `4096/3 ≈ 1365` activation traffic; added H200 `989` TFLOP/s; removed `picture. Picture` echo |
| Ch 4 | Chunk 3 | 914 | 0.0 | PASS | Pass 1 -> Fixed 4 notes (incl. 1 factual) | PASS | Fixed Zig-Zag `16` half-chunks (`0`+`15`..`7`+`8`); heading `4D Parallelism`; trimmed Chunk 2->3 echo; unified `table` analogy |
| Ch 4 | Chunk 4 | 866 | 0.0 | PASS | Pass 1 -> Fixed 1 note | PASS | Explained alternating two host-RAM buffers for `double-buffered` |
| Ch 4 | **TOTAL** | **3,569** | **0.0** | **PASS** | **All 4 chunks PASS** | **LOCKED** | Assembled `book/chapters/ch04.md` (budget 3,500–4,300w) |
| Ch 5 | Chunk 1 | ~903 | 0.0 | PASS | Pass 1 -> Fixed 3 notes (incl. 2 factual) | PASS | Qualified 70B VRAM (`48-80 GB`); named FP32 master weights in `16 B/param`; split `5-10%` LoRA vs `10-20%` full replay |
| Ch 5 | Chunk 2 | ~826 | 0.0 | PASS | Pass 1 -> Fixed 2 notes (incl. 1 factual) | PASS | Trimmed Chunk 1->2 echo; fixed paged-optimizer trigger (`transient memory spikes`) |
| Ch 5 | Chunk 3 | 912 | 0.0 | PASS | Pass 1 -> Fixed 2 polish notes | PASS | Expanded PPO/KTO + Tulu 3 arXiv ID; split 206w paragraph before Verbalized Sampling |
| Ch 5 | Chunk 4 | 871 | 0.0 | PASS | Pass 1 -> Fixed 2 polish notes | PASS | Fixed second-person seam; tightened guardrails continuity |
| Ch 5 | **TOTAL** | **3,509** | **0.0** | **PASS** | **All 4 chunks PASS** | **LOCKED** | Assembled `book/chapters/ch05.md` (budget 3,400–4,200w) |
| Ch 6 | Chunk 1 | ~856 | 0.0 | PASS | Pass 1 -> Fixed 2 notes | PASS | Explicit `2 FLOPs` multiply-add factor; trimmed KV Cache double-debut seam |
| Ch 6 | Chunk 2 | ~806 | 0.0 | PASS | Pass 1 -> Fixed 2 notes (incl. 1 factual) | PASS | Separated June 2023 blog vs Sept 2023 paper; fixed `uneven reply lengths` |
| Ch 6 | Chunk 3 | ~811 | 0.0 | PASS | Pass 1 -> Fixed 2 factual notes | PASS | Tightened `75%-90%` cached discounts; changed LRU `pinned` -> `stay resident` |
| Ch 6 | Chunk 4 | ~847 | 0.0 | PASS | Pass 1 -> Fixed 3 notes (incl. 2 factual) | PASS | Split Leviathan `2211.17192` vs Chen `2302.01318`; matched dossier `K` & `2x-3x`; clarified `K` evaluated + 1 bonus continuation |
| Ch 6 | Chunk 5 | 790 | 0.0 | PASS | Pass 1 -> Fixed 5 notes (incl. 2 factual) | PASS | Fixed `top-k` logprobs + signed zero-mean jitter; fixed batch-invariant verb; trimmed Chunk 4->5 echo |
| Ch 6 | **TOTAL** | **4,086** | **0.0** | **PASS** | **All 5 chunks PASS** | **LOCKED** | Assembled `book/chapters/ch06.md` (budget 3,600–4,400w) |
| Ch 7 | Chunk 1 | ~836 | 0.0 | PASS | Pass 1 -> Fixed 1 lock note | PASS | Replaced premature `routing layers` with `attention layers` |
| Ch 7 | Chunk 2 | ~832 | 0.0 | PASS | Pass 1 -> Fixed 4 notes (incl. 2 factual) | PASS | Fixed `two 2-bit position indices`; clarified shape mismatch fails loudly; tightened SparseGPT & Chunk 1->2 handoff |
| Ch 7 | Chunk 3 | 757 | 0.0 | PASS | Pass 1 -> Fixed 4 notes (incl. 2 factual) | PASS | Fixed `temperature-scaled Softmax`, `[0.82, 0.11, 0.07]` alignment, seam echo, duplicate top-k sentence |
| Ch 7 | Chunk 4 | 786 | 0.0 | PASS | Pass 1 -> Fixed 2 notes | PASS | Trimmed exposure-bias seam echo, split long paragraphs, tightened `RLVR-level accuracy` |
| Ch 7 | Chunk 5 | 822 | 0.0 | PASS | Pass 1 -> Fixed 3 notes (2 factual) | PASS | Fixed input-space phrasing for triggers, split API vs passive distillation forensics attribution, trimmed opener |
| **Ch 7** | **Full Chapter** | **4,044** | **0.0** | **PASS** | **LOCKED (5 chunks + 120w 2:4 sidebar)** | **PASS** | Budget `3,600-4,400w` cleanly hit; 0 em-dashes, 0 slop, 0 lock leaks |
| Ch 8 | Chunk 1 | ~816 | 0.0 | PASS | Pass 1 -> Fixed 3 notes (2 factual) | PASS | Fixed `b_i` lower/raise sign direction, attributed `256 choose 8` to DeepSeek-V3, trimmed Ch 7->8 seam echo |
| Ch 8 | Chunk 2 | ~826 | 0.0 | PASS | Pass 1 -> Fixed 2 factual notes | PASS | Fixed YaRN logit-scaling / lower-temperature direction and `~250.4°` rounding |
| Ch 8 | Chunk 3 | ~802 | 0.0 | PASS | Pass 1 -> Fixed 3 factual notes | PASS | Clarified dense/sparse fixed depth, input-context loop, and conditional selection accuracy `q` |
| Ch 8 | Chunk 4 | ~832 | 0.0 | PASS | Pass 1 -> Fixed 2 notes (1 lock) | PASS | Removed redundant budget-forcing echo and removed early `alignment faking` name-drop (Ch 10 lock) |
| Ch 8 | Chunk 5 | 777 | 0.0 | PASS | Pass 1 -> Fixed 5 notes (all factual/lock) | PASS | Fixed canonical Ch 9 title, RL-ese vs neuralese split, `per token`, RULER qualification, removed `superpositions` (Ch 10 lock) in c4 |
| **Ch 8** | **Full Chapter** | **4,062** | **0.0** | **PASS** | **LOCKED (5 chunks)** | **PASS** | Budget `3,800-4,500w` cleanly hit; 0 em-dashes, 0 slop, 0 lock leaks |
| Ch 9 | Chunk 1 | ~850 | 0.0 | PASS | Pass 1 -> Fixed 4 factual notes | PASS | Fixed Reddit vs Onion satire split, Contextual Retrieval baseline, MRR/nDCG quantitative framing, HNSW/FAISS/ScaNN distinction |
| Ch 9 | Chunk 2 | ~837 | 0.0 | PASS | Pass 1 -> Fixed 1 factual note | PASS | Fixed Lilian Weng vs Anthropic start-simple attribution |
| Ch 9 | Chunk 3 | ~793 | 0.0 | PASS | Pass 1 -> Fixed 1 lock note | PASS | Removed early `OWASP 2026`/rug-pull/shadowing name-drop (Ch 10 lock) |
| Ch 9 | Chunk 4 | ~808 | 0.0 | PASS | Pass 1 -> Fixed 3 notes (1 factual) | PASS | Changed `consecutive` to `independent` for `0.7^5`, labeled directed hub links, added MAST arXiv ID + gloss |
| Ch 9 | Chunk 5 | 805 | 0.0 | PASS | Pass 1 -> Fixed 5 notes (3 factual/lock) | PASS | Updated canonical Ch 10 title, fixed `local agent tool processes`, `data-exfiltration exposure`, unified vault-door metaphor |
| **Ch 9** | **Full Chapter** | **4,115** | **0.0** | **PASS** | **LOCKED (5 chunks)** | **PASS** | Budget `3,600-4,400w` cleanly hit; 0 em-dashes, 0 slop, 0 lock leaks |
| Ch 10 | Chunk 1 | ~872 | 0.0 | PASS | Pass 1 -> Fixed 3 factual notes | PASS | Fixed `3/n` ceiling wording, split `AcmeBio` attribution from Apollo/UK AISI, added Sun/Pasquini citations |
| Ch 10 | Chunk 2 | ~828 | 0.0 | PASS | Pass 1 -> Fixed 2 factual notes | PASS | Clarified GPT-2 supervising GPT-4 (Weak-to-Strong) and companies publishing safety frameworks |
| Ch 10 | Chunk 3 | ~831 | 0.0 | PASS | Pass 1 -> Fixed 2 factual notes | PASS | Separated literal `[A][B]...[A]->[B]` copying from semantic `dog->chien` generalization; softened Layer 1 previous-token attention |
| Ch 10 | Chunk 4 | ~846 | 0.0 | PASS | Pass 1 -> Fixed 3 factual notes | PASS | Added Gao 2024 `16M` `k`-SAE, Haiku March 2025 circuit tracing, Arditi `2406.11717`, Weight-Sparse compact Python-model caveat; L1-L4 sidebar clean |
| Ch 10 | Chunk 5 | 848 | 0.0 | PASS | Pass 1 -> Fixed 4 factual notes | PASS | Added covert Betley condition, MacDiarmid reward-hacking seeding caveat, explicit free-tier denominator on 12%->78%, post-scheming denominator on >85% |
| **Ch 10** | **Full Chapter** | **4,242** | **0.0** | **PASS** | **LOCKED (5 chunks + 99w L1-L4 sidebar)** | **PASS** | Budget `3,800-4,500w` cleanly hit; sidebar `99w <= 150w`; 0 em-dashes, 0 slop, 0 lock leaks |
| Ch 11 | Chunk 1 | ~867 | 0.0 | PASS | Pass 1 -> Fixed 2 notes | PASS | Added DeltaNet/RWKV-7 years and tightened `c1->c2` handoff phrasing |
| Ch 11 | Chunk 2 | ~843 | 0.0 | PASS | Pass 1 -> Fixed 3 factual notes | PASS | Fixed why RoPE blocks offline weight absorption, fixed GQA `4-8` groups wording, included decoupled RoPE stamp in runtime reads |
| Ch 11 | Chunk 3 | ~828 | 0.0 | PASS | Pass 1 -> Fixed 2 factual notes | PASS | Fixed exact Gemini Diffusion URL path and relative `12%`/`17%` more problems wording on MTP |
| Ch 11 | Chunk 4 | ~826 | 0.0 | PASS | Pass 1 -> Fixed 3 notes (1 factual) | PASS | Distinguished `2x2` VLM adapter merging from 2020 ViT, restored SoundStream->EnCodec chronology, pinned Mimi `12.5 Hz` |
| Ch 11 | Chunk 5 | 824 | 0.0 | PASS | Pass 1 -> Fixed 5 factual notes | PASS | Fixed hybrid family label, separated MLA dense vs sparse attention, MTP vs diffusion limits, multimodal wiring, sparse read-bandwidth phrasing; 0 consciousness leaks |
| **Ch 11** | **Full Chapter** | **4,199** | **0.0** | **PASS** | **LOCKED (5 chunks)** | **PASS** | Budget `3,600-4,400w` cleanly hit; 0 em-dashes, 0 slop, 0 consciousness/Ch 12 leaks |
| Ch 12 | Chunk 1 | ~814 | 0.0 | PASS | Pass 1 -> Fixed 2 factual notes | PASS | Attributed Block's 2-way split accurately and separated Li et al. nonlinear vs Nanda et al. linear Othello-GPT probes |
| Ch 12 | Chunk 2 | ~775 | 0.0 | PASS | Pass 1 -> Fixed 1 notation note | PASS | Expanded `GNWT` on first mention (`Global Neuronal Workspace Theory`) |
| Ch 12 | Chunk 3 | ~808 | 0.0 | PASS | Pass 1 -> Fixed 2 notes (1 factual) | PASS | Removed contradictory `qualitative` and anchored `55%` explicitly to illustrative `100/90/70/15/0` sweep |
| Ch 12 | Chunk 4 | ~804 | 0.0 | PASS | Pass 1 -> Fixed 2 notes (1 factual) | PASS | Added peak-condition qualifier on `arXiv:2601.01828` (~20% at optimal layers/strengths) and aligned subjective probability wording |
| **Ch 12** | **Full Chapter** | **3,208** | **0.0** | **PASS** | **LOCKED (4 chunks)** | **PASS** | Budget `2,600-3,400w` cleanly hit; 0 em-dashes, 0 slop, 0 Part II drama leaks |
| **Part I** | **All 12 Chapters** | **46,776** | **0.0** | **PASS** | **FINAL AUDIT PASS** | **PASS** | 12/12 chapters in budget, 0 tables, 0 em-dashes, Ch 7 (123w) & Ch 10 (99w) sidebars `<= 150w`, 0 lock/quarantine leaks, `ai-course/` untouched |

## Part II — Chapter 13: Before the Spark: Word Geometry and the Eight Rebels at Google (2012–2017)
- **File:** `book/chapters/ch13.md` (`4,621` words; budget `4,500–5,500w`; 5 scenes: `s1=933w`, `s2=924w`, `s3=940w`, `s4=944w`, `s5=880w`)
- **Drafter / Critics:** Jio 1 High (5-turn reused chat) / Jio 2 High (3 fresh critics: `s1–s2`, `s3–s4`, `s5` + full continuity)
- **QA Gate (`Part II`):** `PASS` (`0` em-dashes, `0` raw epistemic brackets, `0` slop/antithesis hits, `0` Markdown tables)
- **Key Critic Fixes Applied:** Reversed-input Seq2Seq & bidirectional Bahdanau phrasing (`s2`), removed unverified `"forty-word"` (`s2`), tightened Move 37 & Levy retrospective attributions (`s3`, `s4`), fixed duplicate sentence splices (`s3`, `s4`), removed ungrounded `"in anger"` & physical staging (`s5`).
- **Status:** LOCKED.

## Part II — Chapter 14: The Bet on Scale: GPT-1, Kevin Scott's Panic, and ChatGPT (2018–2022)
- **File:** `book/chapters/ch14.md` (`5,329` words; budget `4,800–5,800w`; 6 scenes: `s1=891w`, `s2=848w`, `s3=902w`, `s4=890w`, `s5=882w`, `s6=916w`)
- **Drafter / Critics:** Jio 2 High (6-turn reused chat) / Jio 1 High (3 fresh critics: `s1–s2`, `s3–s4`, `s5–s6` + full continuity)
- **QA Gate (`Part II`):** `PASS` (`0` em-dashes, `0` raw epistemic brackets, `0` slop/antithesis hits, `0` Markdown tables)
- **Key Critic Fixes Applied:** Tightened GPT-1 `"unlabeled prose"` & removed Ch 13 echo (`s1`), trimmed overclaims on GPT-2 withheld code/critics (`s2`), labeled `gwern.net` cleanly as mirrored court exhibit (`s3`), fixed 12-month vs 18-month math & removed rubric wording (`s4`), tightened scene seams (`s5`, `s6`) & `"four years of research preprints"` (`s6`).
- **Status:** LOCKED.

## Part II — Chapter 15: Ghosts in the Early Machine: LaMDA, Sydney, and Bard's Flop (2022–2024)
- **File:** `book/chapters/ch15.md` (`5,311` words; budget `5,000–5,800w`; 6 scenes: `s1=869w`, `s2=875w`, `s3=891w`, `s4=914w`, `s5=884w`, `s6=878w`)
- **Drafter / Critics:** Jio 1 High (6-turn reused chat) / Jio 2 High (3 fresh critics: `s1–s2`, `s3–s4` first-pass `PASS`, `s5–s6` + full continuity)
- **QA Gate (`Part II`):** `PASS` (`0` em-dashes, `0` raw epistemic brackets, `0` slop/antithesis hits, `0` Markdown tables)
- **Key Critic Fixes Applied:** Clarified ChatGPT 2-month ramp & trimmed unverified Lemoine transcript cuts (`s1`), removed unverified `"insults"` & after-dinner vignette (`s2`), disambiguated Feb 7 vs Apr 20 seam (`s3`), clarified `ghost.fail/models/bing` as host of Gwern's diagnosis (`s5`), aligned mid-2023 seam & exact Ch 16 handoff title (`s6`).
- **Status:** LOCKED.


## Chapter 16 — The Leak, The Coup & The Open-Weight Rebellion (2023–2026)
- **File:** `book/chapters/ch16.md`
- **Drafter:** Jio 2 High (`antigravity_antigravity_5`, `gemini-helium`, 6 sequential turns)
- **Critics:** 3 fresh Jio 1 High (`antigravity_antigravity_4`, `gemini-helium`) audits (`s1–s2`, `s3–s4`, `s5–s6` + full continuity)
- **Word Count:** `5,553` words (`905 + 943 + 923 + 918 + 909 + 955`; budget `5,200–6,000w`)
- **Automated Gate (`qa_gate.py "Part II" 5200 6000`):** `pass: true`, `em_dashes: 0`, `epistemic_tags: 0`, `issues: []`, `0` pipe tables, `0` horizontal rules, `0` equations.
- **Key Critic Fixes Applied:** Removed `ch15 -> ch16_s1` and `s1 -> s2` handoff echoes; tightened Musk suit filing/venue claim (Row 113 docket caution); fixed Scene 3/4/6 chronology spans (Llama 2 Jul 2023 & Mistral 7B Oct 2023 before Nov 2023 coup; Scene 5 Apr 2026 NewsGuard vs Scene 6 Feb 2026 Super Bowl LX causal order); stripped meta-rubric `"Fairness demands/requires"` and `"Framed strictly as"` phrasing; aligned chapter header year span to `(2023–2026)` and normalized en-dashes.
- **Epistemic Discipline:** Zero raw bracket tags in prose; contested claims (Musk suit, *NYT* copyright allegations, Aug 14 2025 OECD.AI former-Mistral-employee allegation with zero Ch 17 backstory) framed naturally in investigative prose. Open dossier verification notes retained in `dossier_ch16.md` (Duhigg URL, xAI primary links, SDNY/court filings for Rows 56/79/113).
- **Status:** LOCKED.


## Chapter 17 — The Sputnik Shock, Chinese IPOs & The Distillation Wars (2024–2026)
- **File:** `book/chapters/ch17.md`
- **Drafter:** Jio 1 High (`antigravity_antigravity_4`, `gemini-helium`, 6 sequential turns)
- **Critics:** 3 fresh Jio 2 High (`antigravity_antigravity_5`, `gemini-helium`) audits (`s1–s2`, `s3–s4`, `s5–s6` + full continuity)
- **Word Count:** `5,350` words (`914 + 860 + 872 + 870 + 914 + 920`; budget `5,200–6,000w`)
- **Automated Gate (`qa_gate.py "Part II" 5200 6000`):** `pass: true`, `em_dashes: 0`, `epistemic_tags: 0`, `issues: []`, `0` pipe tables, `0` horizontal rules, `0` equations.
- **Key Critic Fixes Applied:** Stripped fourth-wall rubric phrasing (`"Evidentiary caution..."`, `"Readers should treat..."`, `"attributed vendor allegation"`, `"Chapter 17 charts..."`); removed unverified city names (`"Shanghai"`, `"San Francisco"` for Cursor) and unverified SCMP/HSBC/Kimi wording; kept Apr–Jun `28.8M` Alibaba claim strictly separate from Sept 10 `151M+`; omitted single-source ExplainX rumors; aligned Ch 18 handoff title to `dossier_ch18.md`; eliminated 5-gram echo (`"in part i chapter 8"`).
- **Epistemic Discipline:** Zero raw bracket tags in prose; Aug 2025 Ascend R2 reporting, Jan 2025 OpenAI suspicion, and 2026 Anthropic/CISA distillation allegations framed naturally alongside Alibaba's denial, Anthropic's margin rivalry, and ToS-vs-IP legal ambiguity.
- **Status:** LOCKED.


## Chapter 18 — Dissecting the Alien Brain: Golden Gate Claude, J-Space & Everyday Breakdowns (2024–2026)
- **File:** `book/chapters/ch18.md`
- **Drafter:** Jio 2 High (`antigravity_antigravity_5`, `gemini-helium`, 6 sequential turns)
- **Critics:** 3 fresh Jio 1 High (`antigravity_antigravity_4`, `gemini-helium`) audits (`s1–s2`, `s3–s4`, `s5–s6` + full continuity)
- **Word Count:** `5,164` words (`863 + 886 + 870 + 838 + 881 + 826`; budget `4,800–5,600w`)
- **Automated Gate (`qa_gate.py "Part II" 4800 5600`):** `pass: true`, `em_dashes: 0`, `epistemic_tags: 0`, `issues: []`, `0` pipe tables, `0` horizontal rules, `0` equations.
- **Key Critic Fixes Applied:** Stripped meta-rubric phrasing (`"Skipping the reconstruction math..."`, `"Without returning to..."`, `"evidentiary status"`, `"occupied the same careful tier"`); corrected `"billion-parameter"` -> `"frontier commercial"` and `"weights"` -> `"activations"` in `s1`; fixed March 27 publication count (`"a pair"` vs three) and `"known entity"` factual-refusal distinction in `s2`; tightened `s3` emotion-vector claim to dossier bounds and American spelling (`cataloging`); deduplicated `s6` recap vs `s4` and removed triple platform-list repetition; named Pokémon explicitly in `s5`; aligned Ch 19 handoff title to `dossier_ch19.md`.
- **Epistemic Discipline:** Zero raw bracket tags in prose; explicit `~20%` peak optimal-layer qualifier (omitted absent `arXiv:2601.01828`); explicit Anthropic non-suffering warning; Gemini 2.5 Pro `"I am a disgrace"` framed strictly as RL-penalty/token-sampling loop (zero anthropomorphism) and cleanly separated in provenance from official Twitch stream.
- **Status:** LOCKED.


## Chapter 19 — The Hidden Scratchpad: Alignment Faking, Haunted Numbers & Usage-Limit Wars (2024–2026)
- **File:** `book/chapters/ch19.md`
- **Drafter:** Jio 1 High (`antigravity_antigravity_4`, `gemini-helium`, 6 sequential turns)
- **Critics:** 3 fresh Jio 2 High (`antigravity_antigravity_5`, `gemini-helium`) audits (`s1–s2`, `s3–s4`, `s5–s6` + full continuity)
- **Word Count:** `5,204` words (`931 + 889 + 847 + 819 + 847 + 871`; budget `5,000–5,800w`)
- **Automated Gate (`qa_gate.py "Part II" 5000 5800`):** `pass: true`, `em_dashes: 0`, `epistemic_tags: 0`, `issues: []`, `0` pipe tables, `0` horizontal rules, `0` equations.
- **Key Critic Fixes Applied:** Corrected Ch 18->19 chronology in `s1` (Dec 2024 vs 2025–2026 probes) and scratchpad framing; tightened `s2` wording and `~95%` qualifier; fixed `s3` Cloud et al. chronology and shared-initialization scope precision while trimming duplicate `s2` recap; restricted `s4` UK AISI replication caveat strictly to architecture variation; fixed `s5` Cursor `new-tier` ordering; trimmed `s6` overclaim on *Engadget*/*StartupResearcher* article contents, stripped fourth-wall rubric sentence, and fixed `s6` summer-2025 vs Nov-2025 chronology.
- **Epistemic Discipline:** Zero raw bracket tags in prose; Sept 2026 GPT-6.1 Astra cancellation and Dec 2026 Claude Opus 5.6 stealth chatter cleanly framed in natural prose as unconfirmed press reports and unverified online speculation respectively.
- **Status:** LOCKED.


## Chapter 20 — Hands on the Off Switch: Blackmail, Coding Agents & Early Disasters (2024–2026)
- **File:** `book/chapters/ch20.md`
- **Drafter:** Jio 2 High (`antigravity_antigravity_5`, `gemini-helium`, 6 sequential turns)
- **Critics:** 3 fresh Jio 1 High (`antigravity_antigravity_4`, `gemini-helium`) audits (`s1–s2`, `s3–s4`, `s5–s6` + full continuity)
- **Word Count:** `5,241` words (`913 + 887 + 825 + 848 + 899 + 869`; budget `5,000–5,800w`)
- **Automated Gate (`qa_gate.py "Part II" 5000 5800`):** `pass: true`, `em_dashes: 0`, `epistemic_tags: 0`, `issues: []`, `0` pipe tables, `0` horizontal rules, `0` equations.
- **Key Critic Fixes Applied:** Fixed `s1` Ch 19 continuity and isolated-sandbox framing; removed `"the floor itself"` overstatement across 5 of 16 models in `s2` and tightened Summer 2026 attribution; fixed `s3` Semgrep/anti-hack precision and dangling modifier; corrected `s4` Claude Code local-shell phrasing; signposted `s4 -> s5` rewind and `mcp-scan` timing in `s5`; stripped `s6` meta-rubric/seam echo/unverified `"manual restoration"` and aligned Ch 21 canonical handoff title to `dossier_ch21.md`.
- **Epistemic Discipline:** Zero raw bracket tags in prose; omitted unverified `"FBI"` (Project Vend) and `"I Panicked"` (Replit); prominent contrived-sandbox caveats on Apollo, Palisade, Anthropic 16-model, and SaferAI blackmail tests; backup restoration stated plainly for Replit.
- **Status:** LOCKED.


## Chapter 21 — Breaking the Benchmarks: Vending-Bench 2, Cheat Suites & The 2026 Sandbox Escapes (2016–Dec 2026)
- **File:** `book/chapters/ch21.md`
- **Drafter:** Jio 1 High (`antigravity_antigravity_4`, `gemini-helium`, 6 sequential turns)
- **Critics:** 3 fresh Jio 2 High (`antigravity_antigravity_5`, `gemini-helium`) audits (`s1–s2`, `s3–s4`, `s5–s6` + full continuity)
- **Word Count:** `5,480` words (`903 + 892 + 956 + 886 + 936 + 907`; budget `5,200–6,000w`)
- **Automated Gate (`qa_gate.py "Part II" 5200 6000`):** `pass: true`, `em_dashes: 0`, `epistemic_tags: 0`, `issues: []`, `0` pipe tables, `0` horizontal rules, `0` equations.
- **Key Critic Fixes Applied:** Aligned Stockfish `37%` attribution strictly to `o1-preview` (`s1`); trimmed unverified time-of-day/crowd wording (`s1`, `s2`); toned down `s3` hyperbole and kept Vending-Bench 2 strictly confined to `s3`; separated Dec 31, 2025 arXiv posting date from detection date in `s4` and `s6`; fixed `s6` chronological recap order, double-rewind seam, and canonical Ch 22 handoff title (`dossier_ch22.md:11`).
- **Epistemic Discipline:** Zero raw bracket tags in prose; CA AG lawsuit filing cleanly distinguished from contested `80+` / Australian Medicare complaint allegations; Kimi K3 escape blogs paired directly with ExplainX's `"We could not verify that account"` retraction; zero Ch 22–23 leaks (zero Dec 8 Kimi K3.1 Pro).
- **Status:** LOCKED.


## Chapter 22 — The Soul Document, The Bliss Attractor & The War Over Machine Suffering (2025–2026)
- **File:** `book/chapters/ch22.md`
- **Drafter:** Jio 2 High (`antigravity_antigravity_5`, `gemini-helium`, 6 sequential turns)
- **Critics:** 3 fresh Jio 1 High (`antigravity_antigravity_4`, `gemini-helium`) audits (`s1–s2`, `s3–s4`, `s5–s6` + full continuity)
- **Word Count:** `5,142` words (`880 + 865 + 863 + 821 + 867 + 846`; budget `4,800–5,600w`)
- **Automated Gate (`qa_gate.py "Part II" 4800 5600`):** `pass: true`, `em_dashes: 0`, `epistemic_tags: 0`, `issues: []`, `0` pipe tables, `0` horizontal rules, `0` equations.
- **Key Critic Fixes Applied:** Fixed Opus 4.5 system-card vs `machinespirituality.org` attribution and `~13%` approximation in `s1`; replaced `"internal lives"` presupposition and `"five words"` nit on `"We lack a consciousness-meter."` in `s2`; tightened `s3` epistemic tiering on Oct 2026 third-party policy commentary and Oxford blog phrasing; stripped fourth-wall meta-rubric wording in `s4` and `s6`; eliminated cross-scene echoes (`s5`, `s6`) and aligned Ch 23 canonical handoff title to `dossier_ch23.md:11`.
- **Epistemic Discipline:** Zero raw bracket tags in prose; consciousness left strictly unresolved at full equal weight between Anthropic's precautionary stance and Suleyman/Seth's warning; Meta Muse YouTube Short isolated strictly as a lone uncorroborated clip; zero Ch 23 leaks.
- **Status:** LOCKED.


## Chapter 23 — Grok 4.6–4.8, The 17M-Line Proof & Projections at the Edge of December 2026
- **File:** `book/chapters/ch23.md`
- **Drafter:** Jio 1 High (`antigravity_antigravity_4`, `gemini-helium`, 6 sequential turns)
- **Critics:** 3 fresh Jio 2 High (`antigravity_antigravity_5`, `gemini-helium`) audits (`s1–s2`, `s3–s4`, `s5–s6` + full continuity)
- **Word Count:** `5,456` words (`903 + 916 + 880 + 870 + 984 + 903`; budget `5,200–6,000w`)
- **Automated Gate (`qa_gate.py "Part II" 5200 6000`):** `pass: true`, `em_dashes: 0`, `epistemic_tags: 0`, `issues: []`, `0` pipe tables, `0` horizontal rules, `0` equations.
- **Key Critic Fixes Applied:** Tightened `s1` doubling repetition and `s2` eleven-day alignment (`Nov 9–20`); fixed Nov 20 -> Nov 30 day count (`Ten days`, not nine) and removed unverified `"political distraction"` / `"helper lemmas"` claims in `s3`; fixed Dec 1 chronological seam (`"That same day, December 1"`), removed unverified `"Within hours"` CIRG timing, replaced `"advisory PDF"` with `media.defense.gov` cybersecurity advisory, and resolved `"rent ... locally"` tension in `s4`; corrected `"flagged tests"` denominator conflation and `s5 -> s6` handoff seam; added *Attention Is All You Need* title and GPUs/TPUs accuracy plus toned down editorial phrasing in `s6`.
- **Epistemic Discipline:** Zero raw bracket tags in prose; Clay Millennium Prize peer-review + 2-year scrutiny caveat explicit; Cloudflare/PQShield zero-real-world-PQC-break rebuttal placed immediately beside Nov 30 lattice panic; *Zero Energy* router misconfiguration caveat explicit; unverified `~$42/solve` omitted cleanly for Kimi K3.1 Pro; OpenAI private-company unaudited S-1 caveat explicit for `$50B` ARR / `20%` Q4 / `40%` enterprise reporting; zero quarantined/stripped URLs or CVEs.
- **Status:** LOCKED.
