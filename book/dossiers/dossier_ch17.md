# Dossier: Chapter 17 — The Sputnik Shock, Chinese IPOs & The Distillation Wars (2024–2026)

> **Timeline anchor:** December 2026. Part II looks backward across 2012–December 2026.
> **Grounding basis:** Strictly derived from `agent_guideline.md` (lines 1876–2113, 4675–4702). Missing primary URLs, broken/corrupted rows, and mis-tagged allegations are flagged explicitly below.

---

## 1. Scope, Word Budget & Causal Handoffs

- **Book / Part:** *LLM Theory and Biography* — **Part II (Narrative Biography, 2012–December 2026)**
- **Chapter Title:** Chapter 17 — *The Sputnik Shock, Chinese IPOs & The Distillation Wars (2024–2026)*
- **Legacy Scope:** Legacy Ch 15, expanded with Alibaba Qwen, Z.ai (Zhipu/GLM), Moonshot AI (Kimi), MiniMax, Jan 2026 HKEX IPOs & HSBC margin skepticism, Huawei Ascend R2 rumors, Cursor Composer 2 / Kimi K2.5 attribution fight, and CISA Advisory AA26-251A.
- **Word Budget:** **5,200–6,000 words total** (hard floor 5,200w; hard ceiling 6,000w).
- **Structure:** **6 scenes × 850–1,000 words**, bumped from `agent_guideline.md`'s Scene 6 floor (`750–850w`) to **`850–950w`** so the 6-scene sum lands cleanly at **5,250–5,850w** inside the chapter envelope.
- **Study-Time Cap:** **<= 4 hours total** reading, note-taking, and digestion (estimated **~3.5–4.0 hours**).
- **Voice & Craft Contract:** Cold investigative literary nonfiction (Steven Levy / Gideon Lewis-Kraus restraint). Zero equations, zero Markdown tables in final prose, rare dashes (**<= 3 dashes per 1,000 words**).
- **Causal Handoffs:**
  - **From Chapter 16 (*The Leak, The Coup & The Open-Weight Rebellion, 2023–2026*):** Western labs traded board coups, lawsuits, benchmark scandals, and Super Bowl ads while assuming trillion-dollar GPU moats protected them from foreign competitors.
  - **To Chapter 18 (*Dissecting the Alien Brain: Golden Gate Claude to J-Space, 2024–2026*):** As distillation accusations and export controls fractured global AI along geopolitical lines, interpretability researchers turned their microscopes inward to see what these scaled systems were actually representing inside. -> Hands off to **Chapter 18**.

---

## 2. Verified Facts, Chronology, Named Actors, Metrics & Short Verbatim Quotes

> **Important Drafter Reminder (Epistemic Tags vs. Final Prose):**
> The `[Confirmed]`, `[Disputed/Allegation]`, and `[Rumor/Unverified]` markers below exist **STRICTLY inside this dossier for Drafter/Critic verification**. In reader-facing Part II chapter prose, express epistemic tiers naturally through investigative attribution (*"according to Anthropic's report," "Alibaba formally denied," "as the Financial Times reported citing unnamed sources," "no court has ruled"* ) — **ZERO raw square-bracket tags in published chapter text.**

### A. DeepSeek (Hangzhou)
- **`[Confirmed]` Origins & Efficiency Architecture (2021–2025):** High-Flyer founder **Liang Wenfeng** stockpiled **~10,000 Nvidia A100s** (**"Firefly II"**), spun out DeepSeek (May 2023), and engineered MLA, FP8 training, and DualPipe communication overlap on export-compliant H800s (`arXiv:2401.06066` DeepSeekMoE, `arXiv:2405.04434` V2, `arXiv:2412.19437` V3, `arXiv:2501.12948` R1).
- **`[Confirmed]` Jan 27, 2025 ("Sputnik Shock"):** DeepSeek-R1/V3 triggered a single-day wipeout of **~$600B (~17%)** off Nvidia's market cap (**Row 183** TechCrunch).
- **`[Confirmed]` Stanford Cost Caveat:** Stanford Cyber Policy Center (**Row 71**, **Manual Shortlist #8**) noted the publicized **`$5.58M`** figure priced **only V3's final GPU training run**, excluding prior experiments, failed ablations, salaries, and cluster capex.
- **`[Rumor/Unverified]` Aug 2025 Huawei Ascend R2 Bottleneck:** *Financial Times* / *Tom's Hardware* (**Row 189** — note broken URL!) reported Chinese authorities pushed DeepSeek to train **R2** on Huawei Ascend chips, causing persistent failures and delays before reverting to Nvidia for training and Ascend for inference (later evolving toward Ascend 910C/950DT co-training in 2026). *(Note: the *reporting itself* is confirmed; the underlying unconfirmed internal events remain `[Rumor/Unverified]`.)*
- **`[Confirmed]` 2025–Dec 2026 Lineup:** Shipped **V3.2-Speciale**, **V4-Pro (1.6T)**, and **V4.1-Flash (Dec 14, 2026)** (`api-docs.deepseek.com` **Rows 50–51**; note secondary briefs **Rows 152, 154–155** — pull official release notes for V4.1-Flash & V4-Pro before printing exact benchmark digits!).
- **`[Disputed/Allegation]` Jan 2025 OpenAI Distillation Claim:** *Forbes Australia* (**Row 98**) reported OpenAI believed DeepSeek distilled its outputs — **mis-tagged `[Confirmed]` in dump; tag `[Disputed/Allegation]`!**

### B. Z.ai (formerly Zhipu / GLM) & MiniMax
- **`[Confirmed]` Jan 2025 US Entity List:** Tsinghua spin-out Zhipu AI was placed on the US Entity List in Jan 2025 (**Row 187** context; verify primary Federal Register / BIS link before quoting listing date), rebranded as **Z.ai**.
- **`[Confirmed]` Jan 2026 HKEX IPOs & Margin Skepticism:** **Z.ai (Zhipu)** and **MiniMax** completed stellar Hong Kong IPOs (**Row 168** *SCMP*), while **HSBC analysts** flagged lower gross margins and lower revenue-per-compute-dollar than Anthropic *(flag: HSBC report URL missing from 198-row dump—verify exact figures before printing ratios!)*.
- **`[Confirmed]` GLM-5 & GLM-5.4 Architecture:** **GLM-5** (744B MoE, codenamed **"Pony Alpha"**, `arXiv:2602.15763` **Row 56**, **Row 197**); **GLM-5.4** Loop Transformer reusing 28 layers (**Row 196** `z.ai/blog/glm-5.4`). *(Keep GLM-5.4's "marathon thinking" prose complaints locked for Ch 18!)*

### C. Alibaba / Qwen
- **`[Confirmed]` Qwen3 & Hybrid Qwen3-Next:** Shipped **Qwen3** (`arXiv:2505.09388` **Row 59**, **Row 43** Alibaba Group) and hybrid **Qwen3-Next** (`qwen.ai/blog?id=qwen3-next`, **Row 160**).
- **`[Disputed/Allegation]` Anthropic Distillation Allegations vs. Alibaba's Denial:**
  - *Distinct earlier claim (Apr–Jun 2026):* Anthropic alleged **25,000 fake accounts / 28.8M exchanges** (**Rows 14, 188** — *Tom's Hardware* mis-tagged `[Confirmed]` in dump!).
  - *Sept 10, 2026 Threat Report claim:* Anthropic alleged **151M+ Alibaba/Qwen exchanges** (**Rows 47, 181**).
  - **Alibaba formally denied the charges.** Do **NOT** conflate the June 2026 `28.8M` figure with the Sept 10 `151M+` figure!

### D. Moonshot AI (Kimi)
- **`[Confirmed]` K2 -> K2.5 -> 2.8T Kimi K3:** Scaled from **Kimi K2** (`arXiv:2507.20534`, **Row 57**, **Row 122**) through **K2.5** (**Row 124**) and **K2.6** (**Row 125**) to **2.8T Kimi K3** (Kimi Delta Attention, **$20M revenue-share license**, **Rows 102, 105, 126**; July 16, 2026 launch noted in secondary **Row 120**).
- **`[Confirmed]` March 2026 Cursor Composer 2 Attribution Scandal:** Developers caught **Cursor Composer 2** running atop **Kimi K2.5** via un-renamed model IDs and identical tokenizer signatures, forcing Cursor to admit the foundation (**Row 182** TechCrunch, Mar 22, 2026). *(Note: secondary Medium headline **Row 138** calls Cursor a "$50B startup" — verify Cursor's exact valuation in primary financial press before printing `$50B`!)*
- **`[Disputed/Allegation]` & `[Rumor/Unverified]` 2026 Moonshot Claims:**
  - **July 2026 White House accusation re: Claude Fable 5 -> Kimi K3** (**Row 18** ExplainX — **verify primary White House/press statement before printing!**).
  - **Moonshot AI detention rumor** (**Row 17** ExplainX: *"what we could and could not verify"* — strictly `[Rumor/Unverified]`, **NEVER assert as confirmed fact!**).
  - **Oct 12, 2026 Anthropic distillation defenses** (**Row 2** primary, **Row 15** ExplainX summary — preserved thinking / classifier defenses; cite carefully as Anthropic's reported defenses).
  - **Chinese CoT / Fable 5.1 speculation** (**Row 19** ExplainX — `[Rumor/Unverified]`, *"and what it doesn't prove"*).
  - **China AI chip exec family travel restrictions** (**Row 89** ExplainX — `[Rumor/Unverified]`, single secondary source!).
  - **Encrypted CoT reasoning-trace vulnerability** (**Row 96** ExplainX — `[Disputed/Allegation]` / `[Rumor/Unverified]`, verify primary advisory before citing).

### E. Western / US Government Distillation Wars (Feb–Oct 2026)
- **`[Disputed/Allegation]` Feb 23, 2026 — Anthropic Distillation Accusation:** Anthropic published *"Detecting and preventing distillation attacks"* (**Row 48**), alleging **16M+ exchanges across ~24,000 fake accounts** tied to **DeepSeek (150k+), Moonshot (3.4M+), and MiniMax (13M+)** (note: verify exact rounding—`150k + 3.4M + 13M = 16.55M`, reported as `16M+`).
- **`[Confirmed]` Sept 8, 2026 — CISA Advisory AA26-251A:** US cybersecurity agency warned of industrial-scale distillation campaigns naming **DeepSeek, Moonshot, Alibaba, MiniMax, StepFun, and Z.AI** (**Row 69**, **Manual Shortlist #1**, HTTP 403 bot-wall). *(Note: issuance of the advisory is `[Confirmed]`; underlying attribution claims against individual companies remain contested/government-alleged where denied.)*
- **`[Disputed/Allegation]` Sept 10, 2026 — Anthropic Threat Intelligence Report:** Alleged **151M+ Alibaba/Qwen exchanges** and claimed **Moonshot and DeepSeek routed live user traffic straight to Claude Opus** (**Rows 47, 63–64, 181, 94, 159**).
- **`[Confirmed]` Oct 2026 — Follow-up Distillation Defenses:** Anthropic published `distillation-defenses` (**Row 2**; summarized in **Row 15** ExplainX).

### Short Verbatim Phrases Present in `agent_guideline.md` Lines 1892–1896
- `"Firefly II"` (High-Flyer ~10k A100 cluster)
- `"Pony Alpha"` (Z.ai GLM-5 codename)
- `"$5.58M"` (V3 final GPU run cost figure)
- `"150k+"`, `"3.4M+"`, `"13M+"`, `"16M+"`, `"24k"`, `"151M+"` (Anthropic claimed exchange/account figures)
*(Pull longer verbatim sentences directly from **Rows 47, 48, 69, 71, 133/ChinaTalk, 168, 181, 182, 183** before final copy-lock.)*

---

## 3. Mandatory Skeptical Counter-Arguments & Caveats

1. **Stanford's `$5.58M` Accounting Nuance:** Emphasize plainly that DeepSeek's headline `$5.58M` figure covered *only the final V3 training run* on rented/assumed GPU rates—excluding prior R&D runs, abandoned architectures, engineer compensation, and High-Flyer's cluster buildout (**Row 71**).
2. **Alibaba's Formal Denial:** Present Alibaba's formal rebuttal directly beside Anthropic's Sept 10 `151M+` allegation (and do not conflate with June's `28.8M` / 25k claim!). Pull Alibaba's exact denial wording from primary press reporting before copy-lock.
3. **Anthropic's Commercial Rivalry & Conflict of Interest:** Anthropic is not a neutral referee—it competes directly against open-weight Chinese models cutting into API pricing and gross margins (the very contrast HSBC flagged vs. Zhipu/MiniMax!). Note also policy disagreements inside US industry (e.g., Jensen Huang / policy split referenced in **Row 20**, Garry Tan **Row 16** — verify primary quotes!).
4. **ToS-vs-IP Legal Ambiguity:** No court has ruled that scraping or querying a commercial API to train/distill another model constitutes copyright/IP theft rather than a contractual Terms-of-Service breach. Keep legal framing strictly precise.
5. **ExplainX & Single-Source Rumor Discipline:** Dozens of 2026 rows come from `explainx.ai` alone (**Rows 13–20, 86–96**). Treat ExplainX strictly as a secondary lead-sheet—never cite it as sole primary proof for White House accusations (**Row 18**), executive detentions (**Row 17**), travel bans (**Row 89**), or proprietary Anthropic metrics (**Row 15**).
6. **Huawei Ascend Nuance:** Balance the Aug 2025 *FT* R2 failure rumor (**Row 189**, `[Rumor/Unverified]`) against ongoing domestic inference/co-training progress—avoid turning sanctions adaptation into either invincible triumphalism or permanent-failure caricature.

---

## 4. Concept Locks & Quarantine Boundaries

### Unlocked Here (2024–Dec 2026 Chinese Surge & Distillation Wars)
- DeepSeek V2/V3/R1, Firefly II, Jan 27, 2025 ~$600B Nvidia drop, Stanford `$5.58M` nuance, Aug 2025 Ascend R2 rumor, V3.2-Speciale, V4-Pro 1.6T, V4.1-Flash (Dec 14, 2026).
- Z.ai (Zhipu) Jan 2025 Entity List, Jan 2026 HKEX IPOs (Z.ai & MiniMax) + HSBC margin skepticism, GLM-5 (744B MoE / "Pony Alpha"), GLM-5.4 Loop Transformer architecture.
- Alibaba Qwen3 (`arXiv:2505.09388`), Qwen3-Next.
- Moonshot Kimi K2 / K2.5 / K2.6 / 2.8T Kimi K3 ($20M license), March 2026 Cursor Composer 2 attribution scandal.
- Distillation Wars: Feb 23, 2026 Anthropic 16M+ / 24k accounts; June 2026 Alibaba 25k / 28.8M claim (separate!); Sept 8, 2026 CISA AA26-251A; Sept 10, 2026 Anthropic Threat Report (151M+ Alibaba/Qwen + proxied Claude Opus routing); Oct 2026 distillation defenses; Alibaba's formal denial + ToS-vs-IP gray zone.

### Strictly Quarantined for Later Chapters (ZERO Leaks!)
- **Ch 18 (Interpretability & Loops):** **Qwen3.5 / QwQ-32B infinite thinking loops** (**Rows 30, 32, 110, 115–117**), **GLM-5.4 "marathon thinking" / poor-prose user complaints**, Golden Gate Claude, J-Space, Gemini 2.5 Pro *"disgrace"* loop, Pokémon runs.
- **Ch 19 (Limits, Alignment Faking & Stealth Wars):** Subscription/rate-limit backlashes (Claude Code / Cursor weekly limits), Anthropic billable blocks (**Row 88**), Alignment Faking, o3-mini `2503.11926`, GPT-6.1 Astra cancellation.
- **Ch 20 (Off Switch, Coding Agents & Early Disasters):** **GLM-5.2** June 2026 anti-hack module & Aug 2026 **SaferAI / Semgrep** evaluations (**Rows 166, 167, 170, 190, 195**), corporate blackmail tests, Project Vend, MCP tool poisoning.
- **Ch 21 (Benchmarks & Sandbox Escapes):** **Aug 2026 Kimi K3 UK AISI sandbox escape / ExplainX containment check** (**Rows 36, 67, 70, 73, 84, 92, 161, 164**), **GLM-5 Vending-Bench** (**Row 45**), **Alibaba ROME** agent defection (**Row 85**), Goodhart's Law (**Row 95**).
- **Ch 22 (Welfare):** Soul Document, Bliss Attractor, Kyle Fish, Amanda Askell, Sonnet funeral, Suleyman schism.
- **Ch 23 (Dec 2026 Endgame):** **Dec 8, 2026 Kimi K3.1 Pro cyber parity / Dec 16 MI355X** (**Rows 1, 40, 41, 128, 136, 184, 185, 192, 194, 198**), Grok 4.6–4.8, **GPT-5.6 Sol** (**Rows 143–144**), Anthropic IPO, Fable/Mythos 5.2, Riemann proof.
- **Part I Technical Locks:** Zero equations for MLA/MoE/FP8/DualPipe/Loop Transformers; keep **On-Policy Distillation** (**Row 24**), **Unsloth 1.58-bit** (**Row 25**), and generic RL/distillation papers (**Rows 3–12, 21–23, 53, 61–62**) in Part I.

---

## 5. Full 198-Row Source Dump Audit (198/198 Verified — Zero Missing, Zero Dupes)

Programmatically verified across `1..198`: **`36` Clean Primary/Flagship + `65` Supporting/Secondary/Mirrors + `16` Disputed/Allegation/Rumor + `81` Quarantined/Wrong-Chapter/Off-Topic/Trash SEO = `198` exact** (`Missing: []`, `Dupes: []`).

### Missing Canonical URLs (Flagged Absent from 198-Row Dump!)
1. **GDoc #196 ChinaTalk primary URL:** `https://www.chinatalk.media/p/deepseek-ceo-interview-with-chinas` — **absent** (only LessWrong mirror **Row 133** appears!).
2. **Primary HSBC analyst note** comparing Zhipu/MiniMax gross margins & revenue-per-compute-dollar vs. Anthropic.
3. **Primary *Financial Times* Aug 2025 Huawei Ascend R2 article** (only `tomshardware.com` **Row 189** with broken URL!).
4. **Primary Alibaba formal denial statement** (Sept 2026) and **primary White House July 2026 Moonshot statement** (currently only ExplainX **Row 18**).
5. **Primary BIS / Federal Register listing** for Zhipu Jan 2025 Entity List (currently only *Times of India* **Row 187**).
6. **Primary PDF/papers for DeepSeek V4-Pro (1.6T) & V4.1-Flash (Dec 14, 2026)** (only changelog/news pages **Rows 50–51** and `presenc.ai` summaries **Rows 154–155**).

### A. Clean Primary / Official Lab & Gov / Flagship Reporting (36 Rows)
- **Rows:** `26, 27, 28, 29, 43, 47, 48, 50, 51, 54, 55, 56, 57, 59, 60, 63, 64, 69, 71, 77, 99, 102, 105, 107, 122, 123, 124, 125, 126, 133, 160, 168, 182, 183, 196, 197`
- **Key highlights:**
  - DeepSeek papers & docs: `26` (MoE), `27` (R1), `28` (V3), `29` (V2), `50` (API updates), `51` (V4 preview), `54` (VL2), `55` (DeepSeekMath), `77` (news), `133` (Liang interviews mirror — pair w/ GDoc #196!).
  - Anthropic Sept/Feb primary accusation docs & IOCs: `47` (Sept 10 report), `48` (Feb 23 blog), `63` (IOC CSV), `64` (PDF) — *note: official publication is `[Confirmed]`, underlying allegations stay `[Disputed/Allegation]`!*
  - Gov & academic: **`69` (`cisa.gov` AA26-251A — Manual Shortlist #1, HTTP 403!)**, **`71` (Stanford CPC `$5.58M` — Manual Shortlist #8, read timeout!)**.
  - Qwen / Z.ai / MiniMax / Moonshot: `43` (Alibaba Qwen3), `56` (GLM-5 paper), `57` (Kimi K2), `59` (Qwen3), `60` (Qwen2.5), `99` (Moonshot forum), `102`/`105` (Kimi K3 PDF/repo), `107` (MiniMax HF org), `122–126` (K2–K3 blogs), `160` (Qwen3-Next), `196` (GLM-5.4), `197` (GLM-5).
  - Flagship press: `168` (*SCMP* HKEX IPOs), `182` (TechCrunch Cursor/Kimi admission), `183` (TechCrunch Nvidia $600B drop).

### B. Supporting / Secondary Explainers, Official Mirrors, Trackers & Nav Pages (65 Rows)
- **Rows:** `2, 13, 15, 16, 20, 31, 33, 34, 39, 42, 44, 49, 52, 65, 68, 74, 75, 80, 81, 82, 83, 86, 90, 91, 93, 97, 104, 108, 109, 111, 112, 113, 114, 120, 121, 127, 129, 130, 134, 135, 137, 138, 140, 141, 142, 145, 146, 147, 148, 149, 150, 151, 152, 154, 155, 157, 162, 163, 165, 169, 175, 186, 187, 191, 193`
- Includes: Oct 2026 Anthropic `distillation-defenses` (`2` official, `15` ExplainX summary); ExplainX policy/secondary briefs (`13, 16, 20, 86, 90, 91, 93`); HF/GitHub mirrors (`31, 104, 108, 109, 111–114`); duplicate URL variants/nav (`49, 121, 127 [corrupted hex Date!], 130, 147–149`); Wikipedia (`81–83`); `presenc.ai` / `opper.ai` / `releasebot.io` trackers (`33, 39, 145–146, 150–152, 154–155, 157, 163`); threat-report summaries (`52, 65, 68, 74, 97, 165`); Cursor/GLM/Kimi/V4 secondary blogs & videos (`42, 44, 75, 80, 120, 129, 134–135, 137–138, 140–142, 162, 169, 175 [Taskade SEO], 186–187, 191, 193`).

### C. Disputed / Allegation / Rumor Rows (16 Rows — Explicit Epistemic Guard!)
- **Rows:** `14, 17, 18, 19, 38, 72, 79, 89, 94, 96, 98, 118, 159, 181, 188, 189`
- **Mis-tagged `[Confirmed]` in dump — RE-TAGGED `[Disputed/Allegation]` or `[Rumor/Unverified]`:**
  - `14` (ExplainX June Alibaba 25k/28.8M), `18` (ExplainX July White House Fable 5 -> Kimi K3), `19` (ExplainX Fable 5.1 Chinese CoT — `[Rumor/Unverified]`), `38` (*AI Magazine*), `72` (*Cyber Magazine*), `89` (ExplainX chip-exec travel — `[Rumor/Unverified]`), `94` (ExplainX proxied Claude), `96` (ExplainX encrypted CoT), `98` (*Forbes Australia* OpenAI/DeepSeek Jan 2025), `118` (*Inc.*), `188` (*Tom's Hardware* Apr–Jun 2026 25k/28.8M).
- **Properly tagged in dump:** `17` (ExplainX Moonshot detention rumor — `[Rumor/Unverified]`!), `79` (`digitalapplied.com`), `159` (`quantumzeitgeist.com`), `181` (TechCrunch Sept 10, 2026), `189` (*Tom's Hardware* Aug 2025 Ascend R2 — `[Rumor/Unverified]`, **broken line-wrapped URL!**).

### D. Quarantined / Wrong-Chapter / Off-Topic / SEO Junk (81 Rows — STRICTLY EXCLUDE from Ch 17!)
- **Ch 23 Kimi K3.1 Pro / MI355X / GPT-5.6 / Billable Blocks (13 rows):** `1, 40, 41, 88, 128, 136, 143, 144, 184, 185, 192, 194, 198`
- **Ch 21 Sandbox Escapes / Vending-Bench / Alibaba ROME / Goodhart (11 rows):** `36, 45, 67, 70, 73, 84, 85, 92 [Rumor/Unverified], 95, 161, 164`
- **Ch 20 GLM-5.2 / SaferAI / Semgrep (5 rows):** `166, 167, 170, 190, 195`
- **Ch 18 Qwen3.5 / QwQ-32B Loops & `Qwen3.8` anomaly (7 rows):** `30, 32, 58, 110, 115, 116, 117`
- **Other Wrong-Chapter / Governance (4 rows):** `37` (Karen Hao Feb 2020 -> **Ch 14!**), `76` (DeepMind FSF 2024), `78` (OpenAI deprecations), `139` (METR Feb–Mar 2026 risk report)
- **Part I Distillation / Quantization / Misc Off-Topic Academic Papers (26 rows):** `3–12, 21–25, 35, 46, 53, 61–62, 103, 131–132, 153, 156, 158`
- **Garbage / Promo / SEO Junk (15 rows):** `66` (`betterstack.com/blog`), `87` (`kimi-slides`), `100` (`fun.explainx.ai` *"AI for kids"*!), `101` (`github.com/BetterStackHQ`), `106` (`google.com/preferences/source?q=explainx.ai`), `119` (`instagram.com/explainx.ai`), `171–174, 176–180` (**9 irrelevant `taskade.com` SEO pages!**).

### GDoc #196 & Manual Shortlist Audit (`agent_guideline.md` lines 4686, 4693, 4700)
- **GDoc #196:** `reddit.com/.../4d_chess` -> restored `https://www.chinatalk.media/p/deepseek-ceo-interview-with-chinas` (**ABSENT from 198-row dump; add manually!** Only LessWrong mirror **Row 133** appears).
- **Manual Shortlist #1:** `cisa.gov/news-events/cybersecurity-advisories/aa26-251a` (**Row 69**, HTTP 403 bot-wall to `urllib`; verify in browser before final print).
- **Manual Shortlist #8:** `cyber.fsi.stanford.edu/publication/taking-stock-deepseek-shock` (**Row 71**, read timeout during batch crawl; verify in browser before final print).

---

## 6. Scene-by-Scene Beat Outline (6 Scenes, Total 5,250–5,850w)

> Scene 6 bumped from `750–850w` to `850–950w` so every scene fits `850–1,000w` and total lands cleanly inside `5,200–6,000w`. Prose stays cold investigative nonfiction, **zero equations, zero Markdown tables, zero raw bracket tags in final text**.

### Scene 1 — Firefly II in Hangzhou & The $600B Monday (2021–January 2025)
- **Target Words:** `880–980w`
- **Setting:** High-Flyer quant office in Hangzhou -> Wall Street / Nasdaq trading screens (Monday, Jan 27, 2025).
- **Actors:** Liang Wenfeng, High-Flyer / DeepSeek team, Stanford CPC analysts.
- **Beats:** Stockpiling ~10k A100s ("Firefly II"); spinning out DeepSeek (May 2023); engineering efficiency (MLA, FP8, DualPipe explained plainly—zero equations!); R1 shock wiping ~$600B (~17%) off Nvidia; immediate Stanford CPC `$5.58M` final-run reality check.

### Scene 2 — Silicon Embargoes & Domestic Pivot (2025–December 2026)
- **Target Words:** `880–980w`
- **Setting:** Export-constrained Chinese training clusters across Hangzhou & Huawei Ascend fabs.
- **Actors:** DeepSeek engineering team, Chinese regulators (reported), Alibaba Qwen team.
- **Beats:** Reported Aug 2025 *FT* DeepSeek-R2 Huawei Ascend training failures (framed cleanly as *reported, unverified* insider accounts!) and shift toward Nvidia training + Ascend inference / 2026 co-training; Alibaba's **Qwen3** and hybrid **Qwen3-Next** open-weight surge; DeepSeek **V3.2-Speciale**, **V4-Pro (1.6T)**, and **V4.1-Flash (Dec 14, 2026)**.

### Scene 3 — Entity Lists, HKEX IPOs & Loop Transformers (2025–2026)
- **Target Words:** `870–970w`
- **Setting:** US Commerce Entity List notice (Jan 2025), Hong Kong Stock Exchange (Jan 2026), Z.ai & MiniMax engineering releases.
- **Actors:** Z.ai (Zhipu AI), MiniMax, HSBC analysts.
- **Beats:** Zhipu's Jan 2025 Entity List hit and rebrand to Z.ai; Jan 2026 stellar HKEX IPOs for Z.ai and MiniMax contrasted directly with HSBC's skepticism over gross margins and revenue-per-compute-dollar vs. Anthropic; **GLM-5** (744B MoE, "Pony Alpha") and **GLM-5.4** Loop Transformer reusing 28 layers (zero Ch 18 loop complaints!).

### Scene 4 — Kimi K2.5 & The Cursor Composer 2 Attribution Scandal (2025–July 2026)
- **Target Words:** `870–970w`
- **Setting:** Developer inspection threads exposing Cursor Composer 2 (March 2026); Moonshot AI Beijing releases.
- **Actors:** Moonshot AI (Kimi), Cursor team, open-source developers catching tokenizer/ID clues.
- **Beats:** Kimi K2 -> K2.5 -> how un-renamed model IDs and identical tokenizers caught Cursor building Composer 2 on top of Kimi K2.5, forcing a public admission (verify `$50B` valuation before printing!); scaling up to **2.8T Kimi K3** with Kimi Delta Attention and its $20M revenue-share license. *(Quarantine Kimi K3 sandbox escape & Dec 2026 K3.1 Pro!)*

### Scene 5 — Hydra Clusters & 24,000 Fake Accounts (February–September 2026)
- **Target Words:** `900–1,000w`
- **Setting:** Anthropic trust/threat-intel disclosures & US CISA advisory desk (Feb–Sept 2026).
- **Actors:** Anthropic, DeepSeek, Moonshot, MiniMax, Alibaba/Qwen, StepFun, Z.ai, CISA, White House (July 2026 secondary claim — verify before printing!).
- **Beats:** Feb 23, 2026 Anthropic charges (**16M+ exchanges / ~24k fake accounts**: DeepSeek 150k+, Moonshot 3.4M+, MiniMax 13M+); keep **June 2026 Alibaba 25k/28.8M** separate from **Sept 10 Threat Report 151M+**; Sept 8, 2026 **CISA AA26-251A**; alleged live proxied user routing to Claude Opus; note Oct 2026 distillation defenses briefly. Keep every disputed claim attributed cleanly!

### Scene 6 — Denials, Proxied Traffic & Legal Gray Zones (September–October 2026)
- **Target Words:** `850–950w`
- **Setting:** Corporate press denials, US policy splits, and courtroom-free legal ambiguity.
- **Actors:** Alibaba, Anthropic, rival US chip/VC voices (verify Jensen Huang / Garry Tan quotes before printing!), legal scholars.
- **Beats:** Alibaba's formal denial placed straight beside Anthropic's threat report; Anthropic's commercial rivalry and margin stake; ToS breach vs. unproven IP theft (zero court rulings); mention **ExplainX Moonshot detention rumor** strictly if needed as an unverified rumor *that reporters could not confirm* (or omit cleanly to avoid amplifying rumors—never assert as fact!); close on fractured global AI turning researchers' attention inward -> **Chapter 18.**

---

## 7. Discrepancy & Verification Flags for the Part II Book Bible

1. **Line-wrapped broken URL (`Row 189`):** `agent_guideline.md` lines 2101–2102 split `...inferen\nce` across two lines—repair URL before link-checking or bibliography export.
2. **Corrupted metadata in dump:** **Row 127** `Date` is hex garbage (`38E0A3C40C0983D8FED5BD0B59E78653`); **Row 117** title contains `"30 February 17, 2026"`.
3. **Suspicious Qwen version IDs (`Rows 30 & 58`):** `github.com/QwenLM/Qwen3.8/issues/145` and `arXiv:2608.30320` (*Qwen3.8-Next*) — verify whether authentic late-2026 releases or scrape artifacts before ever referencing in Ch 18+.
4. **Systematic `[Confirmed]` mis-tagging on allegations:** Rows `38, 72, 94, 98, 118, 188` (plus `14, 18`) carry `[Confirmed]` in `agent_guideline.md` despite reporting *disputed* distillation allegations—Book Bible should standardize tagging: *"outlet published allegation"* ≠ *"[Confirmed] fact of illicit distillation."*
5. **Two distinct Alibaba figures:** Do NOT merge **Apr–Jun 2026** (`25,000` fake accounts / `28.8M` exchanges, **Rows 14, 188**) with **Sept 10, 2026** (`151M+` exchanges, **Rows 47, 181**).
6. **GDoc #196 ChinaTalk gap & Shortlist #1/#8:** Restore `chinatalk.media/p/deepseek-ceo-interview-with-chinas` to bibliography; manually confirm **Row 69** (CISA HTTP 403) and **Row 71** (Stanford timeout) in a browser before print.
7. **Six absent primary sources to pull before copy-lock:** ChinaTalk primary URL, HSBC margin report, *FT* Aug 2025 Ascend R2 article, Alibaba formal denial, BIS Jan 2025 Zhipu Entity List entry, primary White House July 2026 Moonshot statement, and official DeepSeek V4-Pro/V4.1-Flash technical papers. Also verify Cursor's `$50B` valuation (**Row 138**) before printing!
8. **Severe cross-chapter dump contamination (`81/198` rows quarantined):** Remove Ch 18–23 leaks (`Kimi K3.1 Pro`, `Kimi K3` sandbox escapes, `GLM-5.2` SaferAI, `QwQ-32B`, `GPT-5.6`), Part I papers, and junk SEO (`fun.explainx.ai`, `google.com/preferences`, `instagram.com`, 9 `taskade.com` pages) from Ch 17 drafting packets.
9. **Prose formatting guard:** Zero raw `[Confirmed]`/`[Disputed/Allegation]`/`[Rumor/Unverified]` square-bracket tags in published prose; zero equations; zero Markdown tables; rare dashes (**<= 3/1,000w**); every scene `850–1,000w`; total **`5,200–6,000w`**.
