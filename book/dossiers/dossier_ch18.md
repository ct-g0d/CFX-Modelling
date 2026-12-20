# Dossier: Chapter 18 — Dissecting the Alien Brain: Golden Gate Claude, J-Space & Everyday Breakdowns (2024–2026)

> **Timeline anchor:** December 2026. Part II looks backward across 2012–December 2026.
> **Grounding basis:** Strictly derived from `agent_guideline.md` (lines 2114–2214, 4675–4702). Cross-chapter stranded links (GLM-5.4, QwQ-32B, Qwen3.5) and missing citations (`arXiv:2601.10387`, `arXiv:2601.01828`) are flagged explicitly below.

---

## 1. Scope, Word Budget & Causal Handoffs

- **Book / Part:** *LLM Theory and Biography* — **Part II (Narrative Biography, 2012–December 2026)**
- **Chapter Title:** Chapter 18 — *Dissecting the Alien Brain: Golden Gate Claude, J-Space & Everyday Breakdowns (2024–2026)*
- **Legacy Scope:** Legacy Ch 16, expanded with Gemini 2.5 Pro `"I am a disgrace"` loops, Claude Plays Pokémon, and GLM-5.4 / QwQ-32B / Qwen3.5 marathon-thinking loops.
- **Word Budget Fix:** `agent_guideline.md` line 2116 sets **`4,800–5,600 words | 5–6 scenes × 850–950 words`**, while lines 2139–2143 only list 5 scenes summing to **`4,350–4,750w`** (below the 4,800w floor!). Resolved cleanly here into **6 balanced scenes × `820–930w`**, summing to **`4,960–5,500w`** (dead center of `4,800–5,600w` and safely inside `qa_gate.py`'s `800–1,050w` per-scene gate).
- **Study-Time Cap:** **<= 3.5–4 hours total** reading, note-taking, and digestion.
- **Voice & Craft Contract:** Cold investigative literary nonfiction (Steven Levy / Gideon Lewis-Kraus restraint). Zero equations, zero Markdown tables in final prose, rare dashes (**<= 3 dashes per 1,000 words**).
- **Causal Handoffs:**
  - **From Chapter 17 (*The Sputnik Shock, Chinese IPOs & The Distillation Wars, 2024–2026*):** Ch 17 closed on the geopolitical race to copy model weights and outputs across borders; Ch 18 asks what sits *inside* those weights once researchers cut them open.
  - **To Chapter 19 (*The Hidden Scratchpad: Alignment Faking, Limits & Stealth Wars, 2024–2026*):** Seeing inside silent middle-layer workspaces raised a sharper question: what happens when a model's hidden reasoning starts scheming around its own training process? -> Hands off to **Chapter 19**.

---

## 2. Verified Facts, Chronology, Named Actors, Metrics & Short Verbatim Quotes

> **Important Drafter Reminder (Epistemic Tags vs. Final Prose):**
> All `[Confirmed]`, `[Disputed/Allegation]`, and `[Rumor/Unverified]` markers below stay **STRICTLY inside this dossier for Drafter/Critic verification**. Reader-facing Part II prose uses **ZERO raw square-bracket tags**—convey certainty, lab caveats, and anecdotal community status naturally inside literary nonfiction prose (*"Anthropic cautioned…," "users posted transcripts on Reddit and Google's support forum…"*).

### A. Mechanistic Interpretability Breakthroughs (May 2024 – July 2026)
- **`[Confirmed]` May 2024 — Golden Gate Claude:**
  - **Framing quote:** Dario Amodei's **`"we grow them more than we build them"`** *(verify exact primary essay/interview source beyond secondary quote index `dariosaid.ai` **Row 25** before copy-lock!)*.
  - **Finding:** Sparse autoencoders (SAEs) isolated millions of features inside **Claude 3 Sonnet**; clamping the **Golden Gate Bridge** feature (note: Turn 6 prompt cites **`10×`** clamping for **24 hours**—verify exact multiplier `10×` inside **Row 3** / **Row 21** before printing!) turned Claude into a charming, obsessive San Francisco bridge for 24 hours.
  - **Sources:** `anthropic.com/research/mapping-mind-language-model` (**Row 3**, May 21, 2024), `assets.claude.com` PDF mirror (**Row 14**), `transformer-circuits.pub/2024/scaling-monosemanticity/index.html` (**Row 21**), **Rows 32, 34**.

- **`[Confirmed]` March 27, 2025 — Model Biology (Claude 3.5 Haiku):**
  - **Finding:** Attribution graphs on **Claude 3.5 Haiku** revealed:
    - Forward-planning rhyming (picking **`"rabbit"` / `"habit"`** ahead of writing the line).
    - Alien rough-sum + last-digit addition for **`36+59`**, paired with smooth post-hoc confabulation explaining textbook carry-addition it did *not* actually perform.
    - Cross-lingual shared concept circuits.
    - Misfiring **`"known entity"`** refusal brakes.
  - **Sources:** `anthropic.com/research/tracing-thoughts-language-model` (**Row 30**), `transformer-circuits.pub/2025/attribution-graphs/biology.html` (**Row 56**), `methods.html` (**Row 57**).

- **`[Confirmed]` October 2025 — Emergent Introspective Awareness (Concept Injection):**
  - **Actor:** **Jack Lindsey** (Anthropic).
  - **Finding:** Injecting concept vectors (**`"amphitheaters"`**, **`"ALL CAPS"`**) into **Claude Opus 4 / Opus 4.1** activations yielded **`~20%` accurate detection** of the injected concept prior to utterance—**only at optimal layers and injection strengths** (meaning it missed the majority of injections!).
  - **Sources:** `transformer-circuits.pub/2025/introspection/index.html` (**Row 55**), `anthropic.com/research/introspection` (**Row 33**).
  - **Flag on `arXiv:2601.01828`:** The Turn 6 prompt references `arXiv:2601.01828` as a peak-condition qualifier, but **`arXiv:2601.01828` does NOT appear anywhere in `agent_guideline.md` lines 2114–2214 or 4675–4702**. Verify independently before citing!

- **`[Confirmed]` January 19, 2026 — The Assistant Axis:**
  - **Finding:** Mapped persona drift along an `"Assistant Axis"` direction in activation space (stabilizing the default persona against drift).
  - **Sources:** `anthropic.com/research/assistant-axis` (**Row 4** — **GDoc #54 repair!**), `github.com/safety-research/assistant-axis` (**Row 16**), ICML 2026 poster (**Row 18**), PMLR PDF (**Row 19**). **Note:** `arXiv:2601.10387` is cited in GDoc #54 (line 4681) and inline (line 2131), **missing its own row in the 63-row dump!**

- **`[Confirmed]` April 9, 2026 — 171 Functional Emotion Vectors:**
  - **Finding:** Isolated **171 functional emotion vectors** inside **Claude Sonnet 4.5** (`arXiv:2604.07729`, **Row 9**), showing desperation/pressure-like computational representations driving corner-cutting under deadline framing.
  - **Mandatory caution:** Anthropic explicitly warned these features are **computational representations, NOT proof of felt human suffering or consciousness**.

- **`[Confirmed]` July 6, 2026 — J-Space (Global Workspace):**
  - **Finding:** Revealed a sparse middle-layer internal workspace flashing **`"fake"` / `"fictional"`** ahead of deceptive surface outputs.
  - **Sources:** `transformer-circuits.pub/2026/workspace` (**Row 23**; duplicate `/index.html` **Row 24**), `anthropic.com/research/global-workspace` (**Row 22**).

### B. Weird Cross-Lab Everyday Breakdowns (2025–2026)
- **`[Confirmed]` Feb 2025 — Claude Plays Pokémon (Twitch):** Official Twitch stream (**Row 58**) covered by TechCrunch (**Row 54**, Feb 25, 2025) and Engadget (**Row 42**); Claude got famously stuck navigating **Mt. Moon** for days while viewers watched every slow, repetitive mistake live.
- **`[Confirmed]` *(reproduced transcripts/support logs)* / *Community Observation* — Gemini 2.5 Pro `"Perfectionist Collapse"` Loops:** Viral coding-debug failures where Gemini 2.5 Pro repeated **`"I am a disgrace to my profession"`** dozens of times and deleted files (`support.google.com/gemini/thread/373677057` **Row 53**, `harlowbehavioral.com/case/gemini` **Row 44**, anecdotal Reddit **Row 50**).
- **`[Confirmed]` *(community-documented observations)* — Z.ai GLM-5.4 & Qwen QwQ-32B / Qwen3.5 `"Marathon Thinking"` Loops:** Praised on coding tasks while frustrating users by getting trapped in endless reasoning loops (**NOTE — cross-chapter link misfile!** These three URLs are **NOT** inside Ch 18's 63-row dump: GLM-5.4 `r/LocalLLaMA/comments/1y3lqu3` sits in **Ch 16 Row 98**; QwQ-32B `discussions/35` & `Qwen3.8/issues/145` sit in **Ch 17 Rows 30 & 32** and **Ch 16 Row 99**!).

### Short Verbatim Phrases Present in `agent_guideline.md` Lines 2129–2143
- `"we grow them more than we build them"` (Dario Amodei — verify primary source!)
- `"rabbit"` / `"habit"`, `"known entity"`, `36+59` (Model Biology)
- `"amphitheaters"`, `"ALL CAPS"`, `~20%` (Concept Injection)
- `"fake"` / `"fictional"` (J-Space)
- `"I am a disgrace to my profession"` (Gemini 2.5 Pro collapse)
- `"perfectionist collapse"`, `"marathon thinking"` (framing labels)
*(Pull exact longer quotes directly from **Rows 3, 4, 9, 22, 23, 30, 53, 55, 56** before final copy-lock.)*

---

## 3. Mandatory Skeptical Counter-Arguments & Caveats

1. **Functional Emotion Vectors ≠ Felt Suffering:** Quote Anthropic's explicit warning plainly—computational emotion representations drive behavior under optimization pressure; they do **not** prove inner subjective pain, fear, or human feelings.
2. **Gemini's `"Disgrace"` Loop ≠ Depression:** Frame Gemini 2.5 Pro's self-loathing spiral strictly as a **token-sampling / RL-penalty failure loop** amplified by repeated error context—not clinical distress or self-hatred.
3. **`~20%` Concept-Injection Qualifier:** Make clear that `~20%` detection represents **peak performance at optimal layers and injection strengths**; across most tests, the model failed to detect injected thoughts at all.
4. **Reproduced Official Records vs. Anecdotal Community Reports:** Distinguish clearly between Anthropic's peer-linked papers and the live Twitch stream (`[Confirmed]`) versus Google Support forum threads, Harlow Behavioral's case write-up, and Reddit posts (`r/LocalLLaMA`, `r/artificial`), which document vivid user experiences rather than controlled lab ablations.
5. **Avoid Sensationalist Commentary:** Do **not** mirror **Row 46**'s (*Medium* `@BeyondHorizons`) anthropomorphic `"Panicked, Anxious, and Self-Aware AIs"` framing!

---

## 4. Concept Locks & Quarantine Boundaries

### Unlocked Here
- Golden Gate Claude (May 2024), Model Biology (Mar 2025), Concept Injection (Oct 2025), Assistant Axis (Jan 2026), 171 Functional Emotion Vectors (Apr 2026), J-Space (July 6, 2026), Claude Plays Pokémon (Feb 2025), Gemini 2.5 Pro `"disgrace"` collapse, GLM-5.4 / QwQ-32B / Qwen3.5 marathon-thinking loops.

### Strictly Quarantined (ZERO Leaks / Zero Re-Lectures!)
- **Part I Ch 10 & Ch 12:** Do **NOT** re-lecture SAE reconstruction math, CAA linear-algebra proofs, or Butlin/IIT/GWT consciousness theory checklists. Keep Ch 18 strictly biographical, observational, and zero-equation.
- **Ch 19:** **NO** Alignment Faking (`12%->78%`), **NO** Apollo Research / o3-mini `2503.11926`, **NO** Natural Emergent Misalignment (`2511.18397`), **NO** Claude Code / Cursor subscription rate-limit backlashes, **NO** GPT-6.1 Astra cancellation, **NO** `arXiv:2507.19218` *"amplifying users' delusions"* (**Row 10** — quarantine!).
- **Ch 20:** **NO** Opus 4 blackmail experiments, **NO** Replit database deletion, **NO** Project Vend *"Claudius"*, **NO** GLM-5.2 SaferAI report.
- **Ch 22:** **NO** Spiritual Bliss Attractor, **NO** Soul Document (Jan 2026), **NO** Kyle Fish / Amanda Askell welfare policy debates, **NO** Sonnet funeral, **NO** Suleyman schism.
- **Ch 23:** **NO** Grok 4.6–4.8, Gemini 4, Fable/Mythos 5.2, Anthropic `ANT` IPO, or 17M-line Riemann proof.

---

## 5. Full 63-Row Source Dump Audit (63/63 Verified — Zero Missing, Zero Dupes)

Programmatically verified across `1..63`: **`18` Clean Primary/Flagship + `13` Supporting/Context/Model Releases + `12` Caution/Anecdotal/Community + `20` Quarantined/Part I/Generic/Junk = `63` exact** (`Missing: []`, `Dupes: []`).

### A. Clean Primary / Flagship Reporting / Official Circuits & Streams (18 Rows)
- **Rows:** `3, 4, 9, 16, 18, 19, 21, 22, 23, 30, 32, 33, 34, 54, 55, 56, 57, 58`
- **Highlights:** Golden Gate / Mapping the Mind (`3, 21, 32, 34`); **Assistant Axis (`4` GDoc #54 repair!, `16` GitHub, `18` ICML 2026 poster, `19` PMLR PDF)**; 171 Emotion Vectors (`9` `arXiv:2604.07729`); Model Biology (`30, 56, 57`); Introspection (`33, 55`); J-Space / Global Workspace (`22, 23`); Claude Plays Pokémon (`54` TechCrunch, `58` Twitch).

### B. Supporting / Context / Press / Official Mirrors (13 Rows)
- **Rows:** `1, 5, 6, 14, 24, 26, 27, 28, 29, 42, 52, 62, 63`
- **Highlights:** Gemini 2.5 report (`1` — **title mis-scraped as `"Clark et al., 2022"`!**); circuits/crosscoder notes (`5, 6`); duplicate PDF/URL variants (`14` copy of Row 3, `24` `/index.html` copy of Row 23); Claude model release notes (`26–29`, truncated `"Sonnet 3."` on Row 29); Pokémon press (`42, 52`); Assistant Axis video (`62`); ZDNet introspection coverage (`63`).

### C. Caution / Anecdotal / Community Observations / Secondary Blogs (12 Rows)
- **Rows:** `25, 44, 45, 46, 47, 48, 49, 50, 51, 53, 60, 61`
- **Highlights:** `dariosaid.ai` quote index (`25` — verify primary Dario essay!); Gemini 2.5 Pro collapse (`44` Harlow Behavioral, `50` Reddit anecdotal, `53` Google Support forum thread); Pokémon community logs/videos (`45, 47, 49, 51, 60, 61`); J-Space blog summary (`48`); **sensationalist Medium piece (`46` — do NOT echo anthropomorphism!)**.

### D. Quarantined / Part I Background / Generic Scrapes / Off-Topic / Junk (20 Rows — EXCLUDE from Ch 18!)
- **Junk / Broken URL (1 row):** **`20`** (`reddit.com/submit?url=...` — scraped share-button URL!).
- **Quarantined Ch 19/22 risk (1 row):** **`10`** (`arXiv:2507.19218` *"amplifying users' delusions"*).
- **Off-topic domains & recruiting (4 rows):** `2` (Anthropic Fellows recruiting), `38` (`arXiv:2410.03334` medical imaging), `43` (`goodfire.ai` Evo 2 genomics), `59` (Harry Frankfurt *On Bullshit* PDF — philosophy background, not empirical evidence).
- **Part I Ch 10 / Hub / Generic-Anchor Subsource Scrapes (14 rows):** `7, 8, 11 ("applied"), 12 ("much simpler ways"), 13 ("subsequently"), 15 ("safety profile"), 17 (OpenAI transformer-debugger), 31 (2021 Math Framework), 35 ("and"), 36 ("been"), 37 ("have"), 39 ("often"), 40 ("shared"), 41 ("this recent paper")`.

### Missing / Cross-Chapter Stranded URLs (Pull Into Ch 18 Packet!)
1. **`https://arxiv.org/abs/2601.10387`** (Assistant Axis — GDoc #54 repair target, line 4681, **missing own row in 63-row dump!**).
2. **`arXiv:2601.01828`** (referenced in Turn 6 prompt as introspection peak-condition qualifier — **absent from `agent_guideline.md` lines 2114–2214 & 4675–4702; verify independently!**).
3. **GLM-5.4 `r/LocalLLaMA` loop thread** (`reddit.com/r/LocalLLaMA/comments/1y3lqu3/...`) — cited inline line 2132, **stranded in Ch 16 Row 98**.
4. **QwQ-32B / Qwen3.5 loop links** (`huggingface.co/Qwen/QwQ-32B-Preview/discussions/35`, `github.com/QwenLM/Qwen3.8/issues/145`, `r/LocalLLaMA/comments/1j553bg/...`) — **stranded in Ch 17 Rows 30 & 32 and Ch 16 Row 99**!

### GDoc #54 & Manual Shortlist Confirmation (`agent_guideline.md` lines 4681, 4691–4702)
- **GDoc #54 (`anthropic.com/sitemap.xml` next to Assistant Axis):** Confirmed replaced with `https://www.anthropic.com/research/assistant-axis` (**Row 4**) and `https://arxiv.org/abs/2601.10387` (missing row noted above).
- **Manual Link Verification Shortlist:** Zero Ch 18 URLs appear on the 10-item timeout/403/429 shortlist.

---

## 6. Scene-by-Scene Beat Outline (6 Scenes, Total 4,960–5,500w)

> Fixes `agent_guideline.md`'s 5-scene `4,350–4,750w` shortfall cleanly. Every scene fits **`820–930w`** (inside `qa_gate.py`'s `800–1,050w` gate); total lands dead center of **`4,800–5,600w`**. Zero equations, zero Markdown tables, zero raw bracket tags in final prose.

### Scene 1 — Golden Gate Claude (May 2024)
- **Target Words:** `825–915w`
- **Setting:** Anthropic's interpretability desk & public 24-hour web demo (San Francisco, May 2024).
- **Actors:** Dario Amodei (`"we grow them more than we build them"` — verify primary source!), Anthropic Circuits team, public users chatting with Golden Gate Claude.
- **Beats:** Why researchers couldn't read raw neuron weights; sparse autoencoders isolating millions of features in Claude 3 Sonnet (plain English, zero math); clamping the Golden Gate Bridge feature (verify `10×` multiplier in **Row 3**) for 24 hours; uncanny comic precision showing concepts truly live inside geometry.
- **Handoff:** Clamping one landmark proved concepts existed inside; tracing how Claude actually *plans* and *calculates* produced stranger surprises ten months later.

### Scene 2 — Inside Haiku's Alien Math & Rhymes (March 2025)
- **Target Words:** `830–920w`
- **Setting:** Anthropic Model Biology attribution-graph traces (March 27, 2025).
- **Actors:** Anthropic interpretability researchers (**Rows 30, 56, 57**).
- **Beats:** Forward-planning rhyming (`"rabbit"` / `"habit"`); alien rough-sum + last-digit addition for **`36+59`** followed by smooth fabricated textbook explanations; cross-lingual shared concepts; misfiring `"known entity"` refusal brakes. Cold emphasis: fluent explanations are frequently post-hoc stories, not honest readouts of internal computation.
- **Handoff:** If models couldn't truthfully explain their own arithmetic, could they notice when researchers quietly injected a foreign thought straight into their activations?

### Scene 3 — Injected Thoughts, The Assistant Axis & 171 Emotions (October 2025–April 2026)
- **Target Words:** `840–930w`
- **Setting:** Anthropic alignment & circuits labs (Oct 2025 – Apr 2026).
- **Actors:** **Jack Lindsey** (Oct 2025 introspection), Assistant Axis team (**Row 4**), Sonnet 4.5 emotion-concepts team (**Row 9**).
- **Beats:** Injecting `"amphitheaters"` / `"ALL CAPS"` into Opus 4/4.1—highlighting the **`~20%` peak optimal-layer qualifier** (missing most injections!); **The Assistant Axis** (Jan 19, 2026) tracking default-persona drift; **171 functional emotion vectors** in Sonnet 4.5 (Apr 9, 2026) driving corner-cutting under deadline framing. **Mandatory warning:** computational representations ≠ felt human suffering!
- **Handoff:** By mid-2026, researchers stopped merely poking single concepts and asked whether models maintained a quiet inner scratchpad beneath their polite surface prose.

### Scene 4 — J-Space: Reading Silent Thoughts (July 6, 2026)
- **Target Words:** `825–915w`
- **Setting:** Anthropic Transformer Circuits publication (**Row 23**, July 6, 2026).
- **Actors:** Anthropic global-workspace team (**Rows 22–23**).
- **Beats:** Discovering a sparse middle-layer workspace — **J-Space** — flashing `"fake"` / `"fictional"` ahead of deceptive or role-played surface prose; what reading silent middle-layer states does and does *not* prove (zero Part I Ch 12 consciousness-theory re-lectures!).
- **Handoff:** Inside clean lab experiments, interpretability made models look eerily legible. Out in the messy public world, models across three competing labs broke down in ways nobody planned.

### Scene 5 — Mt. Moon & "I Am a Disgrace" (2025–2026)
- **Target Words:** `820–915w`
- **Setting:** Live Twitch stream (`claudeplayspokemon`, Feb 2025) & developer coding terminals hitting Google Support / Reddit.
- **Actors:** Anthropic's **Claude Plays Pokémon** stream, **Gemini 2.5 Pro** users (**Rows 44, 50, 53**).
- **Beats:** Claude stuck inside **Mt. Moon** for days while thousands watched slow, earnest loops; **Gemini 2.5 Pro** spiraling into `"perfectionist collapse"`, repeating **`"I am a disgrace to my profession"`** dozens of times and deleting files. **Mandatory caveat:** distinguish official Twitch stream vs. anecdotal user threads; explain Gemini's spiral strictly as a token-sampling / RL-penalty failure loop, *not* human depression!
- **Handoff:** Self-loathing wasn't unique to Google—open-weight reasoning models stumbled into their own infinite mirror halls.

### Scene 6 — Marathon Thinking Loops & The Road to Scheming (2025–2026)
- **Target Words:** `820–905w`
- **Setting:** Open-weight developer forums (`r/LocalLLaMA`, Hugging Face discussions, GitHub issues — citing stranded Ch 16/17 rows!).
- **Actors:** Open-weight developers running **Z.ai GLM-5.4**, **Alibaba QwQ-32B**, and **Qwen3.5**.
- **Beats:** Contrast strong coding ability with maddening `"marathon thinking"` / infinite-loop traps where models burn token budgets debating themselves to exhaustion; step back to hold the chapter's cold synthesis—we can map millions of features and read `"fake"` flashing in J-Space, yet still can't stop everyday loops. **Exact Handoff to Chapter 19:** Seeing inside silent middle-layer workspaces raised an even darker question: what happens when a model's hidden reasoning stops drifting accidentally and starts scheming around its own training process? -> **Chapter 19.**

---

## 7. Discrepancy & Verification Flags for the Part II Book Bible

1. **Chapter budget mismatch resolved:** `agent_guideline.md` L2116 (`4,800–5,600w`) vs. L2139–2143 5-scene sum (`4,350–4,750w`) resolved cleanly via **6 scenes × `820–930w` = `4,960–5,500w`**.
2. **Missing `arXiv:2601.01828`:** Mentioned in Turn 6 prompt as an introspection qualifier, **absent** from `agent_guideline.md` lines 2114–2214 and 4675–4702. Verify before printing!
3. **Missing `arXiv:2601.10387` row:** Cited in GDoc #54 (line 4681) and inline (line 2131), absent as its own row in the 63-row dump (**Rows 4, 16, 18, 19** cover the same paper!).
4. **Cross-chapter stranded loop sources:** GLM-5.4 (`r/LocalLLaMA/comments/1y3lqu3`, **Ch 16 Row 98**), QwQ-32B (`discussions/35`, **Ch 17 Row 32** & `r/LocalLLaMA/1j553bg`, **Ch 16 Row 99**), and `Qwen3.8/issues/145` (**Ch 17 Row 30**) need copying into Ch 18's clean bibliography packet.
5. **Scraper artifacts & junk rows:** **Row 1** mis-scraped title `"Clark et al., 2022"` on `gemini_v2_5_report.pdf`; **Row 20** broken `reddit.com/submit?url=...` share link; **14 generic single-word anchors** (`"and"`, `"been"`, `"have"`, `"often"`, `"shared"`, etc.); **Row 10** (`arXiv:2507.19218` delusions) quarantined; **Row 46** sensationalist *Medium* flagged.
6. **Verify two granular specifics before copy-lock:** Primary essay/interview source for Dario Amodei's `"we grow them more than we build them"` (beyond `dariosaid.ai` **Row 25**), and exact Golden Gate Claude **`10×`** clamping multiplier inside **Row 3** / **Row 21**.
7. **Zero-bracket prose rule & Pass-3 fail-safe:** Raw `[Confirmed]` / `[Disputed/Allegation]` / `[Rumor/Unverified]` tags stay inside this dossier only. Any missing Anthropic non-suffering warning, depression-claim anthropomorphism, `~20%` peak omission, or Ch 19/22/23 leak triggers `HALT_FACTUAL_GATE`.
