# Dossier: Chapter 14 — The Bet on Scale: GPT-1, Kevin Scott's Panic & ChatGPT (2018–2022)

> **Timeline anchor:** December 2026. Part II looks backward across 2012–December 2026.
> **Grounding basis:** Strictly derived from `agent_guideline.md` (lines 1–121, 233–277, 1548–1638, 4675–4702). Any detail not stored verbatim in those sections is flagged explicitly for primary-source extraction prior to copy-lock.

---

## 1. Chapter Metadata & Budget

- **Book / Part:** *LLM Theory and Biography* — **Part II (Narrative Biography, 2012–December 2026)**
- **Chapter Title:** Chapter 14 — *The Bet on Scale: GPT-1, Kevin Scott's Panic & ChatGPT (2018–2022)*
- **Legacy Scope:** Legacy Ch 12, expanded with GPT-1/GPT-3 primary sources, unsealed Kevin Scott email, the Anthropic split, and GitHub Copilot.
- **Word Budget:** **4,800–5,800 words total** (hard floor 4,800w; hard ceiling 5,800w).
- **Structure:** **6 scenes × 850–950 words** (budgeted below to **5,180–5,600w** so the chapter lands cleanly inside `4,800–5,800w` and every scene stays inside `800–1,000w`; note that `agent_guideline.md`'s 5-scene minimums summed to only 4,350w, 450w short of the floor—splitting into 6 scenes resolves that cleanly).
- **Study-Time Cap:** **<= 4 hours total** reading, note-taking, and digestion (estimated **~3.5 hours**).
- **Voice & Craft Contract:** Investigative technology nonfiction in the tradition of Steven Levy (*Wired*) and Gideon Lewis-Kraus (*The New Yorker*). Cold journalistic restraint: ground scenes in dates, named human actors, corporate/physical settings, and verified records; place strongest skeptical counter-explanations directly beside each claim; zero equations; active plain-English verbs; rare dashes (**<= 3 dashes per 1,000 words**).

---

## 2. Causal Hand-offs

- **From Chapter 13 (*Before the Spark: Word Geometry & The Eight Rebels at Google, 2012–2017*):**
  - Google Research published *Attention Is All You Need* in June 2017 and hesitated to ship it inside Search while its eight authors drifted away.
  - Ilya Sutskever had *already* left Google Brain in **December 2015**—18 months before the Transformer paper—to co-found a nonprofit called OpenAI, positioning him to bet aggressively on scaling the architecture Google published openly.
- **To Chapter 15 (*Ghosts in the Early Machine: LaMDA, Sydney & Bard's Flop, 2022–2023*):**
  - ChatGPT crossed ~100 million monthly active users in two months after a hurried November 30, 2022 launch, pushing lightly tuned language models onto the open internet—immediately forcing Microsoft and Google onto the defensive where LaMDA, Bing Sydney, and Bard's launch stumbled publicly.
- **Open Narrative Threads Planted (DO NOT resolve here):**
  - Board member **Helen Toner** later saying she learned about ChatGPT's launch on Twitter -> plants governance blind-spot seed for **Chapter 16** (Nov 2023 Altman coup).
  - **Dario & Daniela Amodei's** Dec 2020–early 2021 walkout to found Anthropic -> plants the OpenAI–Anthropic rivalry spanning **Chapters 17–23**.

---

## 3. Narrative Scope & `<concept_locks>`

### Unlocked Here (2015–2022 Arc)
- OpenAI's messy 2015 nonprofit origins, Elon Musk's departure context (2018 — dispute-framed only; no 2024 lawsuit!), and Karen Hao's Feb 2020 *MIT Technology Review* secrecy profile (including Greg Brockman's office wedding officiated by Sutskever with a robotic hand).
- **June 2018:** GPT-1 (Radford et al. — unsupervised generative pretraining on Transformers).
- **Feb 2019:** GPT-2 staged release (1.5B weights withheld over synthetic-disinformation fears, "too dangerous to release" headlines, researcher mockery, and real-world incoherence caveat).
- **June 12, 2019:** Microsoft CTO Kevin Scott's unsealed DOJ antitrust trial email to Satya Nadella & Bill Gates warning Microsoft was "multiple years behind" Google, catalyzing Microsoft's **$1B** investment.
- **2020:** Kaplan scaling laws (`arXiv:2001.08361`) and **June 2020** GPT-3 (175B parameters, `arXiv:2005.14165`, in-context few-shot learning).
- **Dec 2020–early 2021:** Dario Amodei, Daniela Amodei, and five colleagues (7-person founding team) splitting from OpenAI over safety governance and commercialization/strategic tensions to found **Anthropic**.
- **June 29, 2021 (preview) / June 21, 2022 (individual GA):** GitHub Copilot (Codex-powered autocomplete) + high-level copyright controversy caveat.
- **March 2022 (`arXiv:2203.02155`) [note Jan vs. Mar 2022 discrepancy below]:** InstructGPT / RLHF making smaller models far more helpful and conversational.
- **Nov 30, 2022:** ChatGPT's accidental "low-key research preview" launch -> 1M users in 5 days -> ~100M MAUs in 2 months; Helen Toner Twitter anecdote.

### Forbidden Until Later (Hard Locks — Zero Leaks)
- **Ch 15:** LaMDA, Blake Lemoine, Bing "Sydney", Bard JWST $100B error, April 2023 Google Brain + DeepMind merger, SolidGoldMagikarp, Feb 2024 Spanglish meltdown, Air Canada / Chevy incidents.
- **Ch 16:** LLaMA 1 4chan leak, `llama.cpp`, Nov 2023 Altman 5-day coup, Sutskever 52-page memo, Nov 2023 Kevin Scott Altman-firing email (**Row 49 contaminant!**), 2024 Musk lawsuit, NYT lawsuit, SB 1047, EU AI Act, GPT-4o/Sora, "No Moat" leak, Gemini 1.0 demo, xAI/Colossus/Grok-1.
- **Ch 17:** DeepSeek V2–V4.1, Chinese IPOs (Z.ai, MiniMax), Qwen, Kimi, Cursor Composer 2, Anthropic distillation accusations, CISA AA26-251A.
- **Ch 18–23:** Golden Gate Claude, J-Space, o3/o4-mini evaluations (**Row 31/32 contaminants!**), RubyGems (**Row 48!**), CA AG Nov 2026 lawsuit (**Row 16/30!**), UK AISI Dec 2026 test (**Row 3/42!**), OpenAI H1 2027 IPO report (**Row 9!**), Anthropic Mythos (**Row 50!**), Grok 4.6–4.8, Riemann proof.
- **Zero Part I math re-derivation:** Part I already taught scaling-law derivations (Ch 4) and RLHF/PPO math (Ch 5). Explain both in plain English inside human action.

---

## 4. Verified Chronology, Named Actors, Settings, Metrics & Short Verbatim Quotes (Epistemic-Tagged)

> **Epistemic Tag Legend:**
> - `[Confirmed]` — Verified by primary papers, court exhibits, official lab announcements, or multi-outlet investigative reporting.
> - `[Disputed/Allegation]` — Credibly reported dispute, contested motive, lawsuit claim, or allegation denied/contested by the named party.
> - `[Rumor/Unverified]` — Anonymous leaks, single-source chatter, or unconfirmed speculation.

### Verified Timeline & Actor Ledger

- **December 2015 – 2018 — OpenAI's Messy Nonprofit Origins & Elon Musk's Departure** `[Confirmed]` *(founding & Hao reporting)* / `[Disputed/Allegation]` *(exit motives)*
  - **Actors:** Ilya Sutskever, Sam Altman, Greg Brockman, Elon Musk (verify additional co-founders directly from primary reporting before listing a full roster).
  - **Setting:** OpenAI's San Francisco office.
  - **Key facts:** Transition from open nonprofit ideals toward secrecy, compute hunger, and corporate restructuring documented in Karen Hao's Feb 17, 2020 *MIT Technology Review* investigation (**Row 44**), including the vivid detail of Greg Brockman's office wedding officiated by Sutskever with a robotic hand.
  - **Musk departure caveat:** Frame any friction around Elon Musk's departure strictly as disputed/contested institutional history (`[Disputed/Allegation]` on competing accounts of mission drift vs. control/funding)—**do NOT reference Musk's later 2024 lawsuit** (locked for Ch 16!).

- **June 2018 — GPT-1** `[Confirmed]`
  - **Actors:** Alec Radford et al. (OpenAI).
  - **Fact:** Showed that unsupervised generative pretraining on a Transformer transfers broadly across downstream language tasks.
  - **Source:** OpenAI primary PDF (`https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf`, **Row 10**).

- **February 2019 — GPT-2 ("Too Dangerous to Release")** `[Confirmed]`
  - **Actors:** OpenAI researchers/leadership; external AI research community (verify specific critics' names from primary 2019 articles before quoting anyone!).
  - **Metrics:** **1.5 billion parameters** (full weights initially withheld).
  - **Fact:** OpenAI withheld full 1.5B weights citing synthetic-disinformation risks, sparking *"too dangerous to release"* media headlines alongside open researcher mockery and criticism.
  - **Source:** `https://openai.com/index/better-language-models` (**Row 35**).
  - **Mandatory caveat:** Note plainly that GPT-2's actual output quality in 2019 was **genuinely incoherent** over long passages compared to later hype—skeptics had technical grounds to mock apocalyptic framing, even as staged-release norms later matured.

- **June 12, 2019 — Kevin Scott's Panic Email & Microsoft's $1B Deal** `[Confirmed]`
  - **Actors:** Kevin Scott (Microsoft CTO), Satya Nadella (Microsoft CEO), Bill Gates (Microsoft co-founder).
  - **Setting:** Microsoft internal executive email chain, later **unsealed in the DOJ antitrust trial**.
  - **Key quote fragment:** Scott warned Nadella and Gates that Microsoft was ***"multiple years behind"*** Google on machine-learning scale.
  - **Outcome:** Catalyzed Microsoft's **$1B** investment in OpenAI (note: verify exact July 2019 deal-announcement date from Row 34 *New Yorker* before printing the day-of-month).
  - **Sources:** Unsealed PDF exhibit (`https://gwern.net/doc/reinforcement-learning/openai/2019-scott-2.pdf`, **Row 26**), Charles Duhigg *The New Yorker* (**Row 34**), secondary coverage (**Row 46** TechSpot).

- **February 17, 2020 — Karen Hao's *MIT Technology Review* Investigation** `[Confirmed]`
  - **Actors:** Karen Hao (reporter), Sam Altman, Greg Brockman, Ilya Sutskever, Elon Musk.
  - **Fact:** Exposed the gap between OpenAI's open-research rhetoric and its increasingly secretive, compute-hungry culture, capturing Brockman's office wedding officiated by Sutskever with a robotic hand.
  - **Source:** **Row 44** (`technologyreview.com`).

- **January & June 2020 — Kaplan Scaling Laws & GPT-3 (175B)** `[Confirmed]`
  - **Actors:** Jared Kaplan et al. (scaling laws); OpenAI GPT-3 team (verify exact lead author Tom Brown et al. against `arXiv:2005.14165` PDF before naming).
  - **Metrics:** **175 billion parameters** (GPT-3).
  - **Fact:** Kaplan scaling laws (`arXiv:2001.08361`, **MISSING from 50-row dump—add!**) mapped predictable gains from parameters, data, and compute; GPT-3 (`arXiv:2005.14165`, **Row 4** / **Row 39**) demonstrated **in-context few-shot learning**—solving new tasks purely from examples typed into the prompt without retraining weights.

- **December 2020 – Early 2021 — The Anthropic Split** `[Confirmed]` *(departure & founding)* / `[Disputed/Allegation]` *(contested motives)*
  - **Actors:** Dario Amodei, Daniela Amodei, and five other OpenAI colleagues (**7-person founding team**; verify the other five names from primary reporting before naming them).
  - **Fact:** Split from OpenAI to found **Anthropic**, citing tensions around safety governance and commercialization.
  - **Mandatory balanced caveat:** Do **not** cast the split as saintly safety monks versus greedy commercializers. `agent_guideline.md` line 1572 requires balance: note **both** genuine safety/governance concerns **and** strategic/commercial ambition on the departing side, and attribute motives explicitly to reported accounts rather than inventing private thoughts.
  - **Source caution:** Guideline line 1567 cites `pickthatai.com` (**Row 38**, secondary blog). Treat motives carefully and corroborate against primary reporting/public statements before final copy-lock.

- **June 29, 2021 (Preview) & June 21, 2022 (Individual GA) — GitHub Copilot** `[Confirmed]` *(release)* / `[Disputed/Allegation]` *(copyright debate)*
  - **Actors:** GitHub / Microsoft, OpenAI (Codex-powered autocomplete).
  - **Fact:** Previewed June 29, 2021 as an AI pair programmer (**Row 8**); rolled out broadly to individual developers June 21, 2022 (**Row 6** / **Row 5**).
  - **Mandatory caveat (copyright controversy):** Note publicly raised concerns over training code models on public open-source repositories (`[Disputed/Allegation]`). **Flag:** No primary Copilot copyright-lawsuit URLs exist in Ch 14's 50-row dump—keep this strictly high-level unless a primary filing or press source is added before final copy-lock.

- **Early 2022 (Blog Jan 2022 / Paper March 2022) — InstructGPT & RLHF** `[Confirmed]`
  - **Actors:** OpenAI InstructGPT team (verify exact lead authors from `arXiv:2203.02155` before naming).
  - **Fact:** Proved that Reinforcement Learning from Human Feedback (**RLHF**) made much smaller models markedly more helpful, truthful-feeling, and aligned with user intent than raw, much larger base text-completers.
  - **Date discrepancy flag:** The Turn 2 prompt references **Jan 2022** while `agent_guideline.md` line 1568 states **Mar 2022** with `arXiv:2203.02155`. Date `arXiv:2203.02155` strictly as **March 2022**; only print "January 2022" if verified against OpenAI's separate release blog URL before copy-lock. **Note:** `arXiv:2203.02155` is **missing from the 50-row dump—add!**

- **November 30, 2022 — ChatGPT's Accidental Explosion** `[Confirmed]`
  - **Actors:** OpenAI team; **Helen Toner** (OpenAI board member — retrospective testimony).
  - **Metrics:** **1 million users in 5 days**; **~100 million monthly active users (MAUs) in 2 months**.
  - **Key quote fragment:** Launched casually as a ***"low-key research preview"***; Toner later said she learned about ChatGPT's launch on Twitter.
  - **Sources:** `https://openai.com/index/chatgpt` (**Row 36**), Will Douglas Heaven *MIT Technology Review* oral history (**Row 45**).
  - **Mandatory caveat:** Frame ChatGPT accurately as an *unexpectedly viral productization of an existing InstructGPT-line checkpoint*, not a sudden overnight leap in raw base-model science.

### Short Verbatim Quotes Status
Only three short quote fragments appear verbatim inside `agent_guideline.md` lines 1548–1580:
- `"too dangerous to release"` (headline summary of GPT-2 rollout debate)
- `"multiple years behind"` (Kevin Scott, June 12, 2019 email)
- `"low-key research preview"` (ChatGPT Nov 30, 2022 release framing)
*(Secondary headline Row 27 also contains `'very worried'` — verify directly inside the primary `gwern.net` PDF **Row 26** before using quotation marks!)*
**Drafting mandate:** Never invent dialogue or quoted sentences from memory. Pull exact verbatim lines directly from **Rows 26, 34, 35, 36, 44, and 45** before final copy-lock.

### Mandatory Skeptical Counter-Arguments
1. **GPT-2 incoherence:** In 2019, GPT-2 rambled and broke coherence quickly compared to later models; researcher pushback was grounded in reality, not denial.
2. **Staged-release debate:** Withholding GPT-2 weights was criticized both as responsible caution *and* as clever PR hype—present both views plainly without declaring one absolute.
3. **Musk exit disputes:** Present differing accounts of OpenAI's nonprofit-to-capped-profit drift with cool neutrality; zero 2024 lawsuit leakage.
4. **OpenAI–Anthropic split balance:** Safety governance fears *and* commercial/strategic ambition both operated in Dec 2020–early 2021; avoid hagiography.
5. **Copilot copyright tension:** Acknowledge developer/open-source licensing backlash alongside Copilot's productivity shock (`[Disputed/Allegation]`), without inventing lawsuit specifics absent primary docs.
6. **ChatGPT's accidental nature:** OpenAI's own leadership did not anticipate 100M MAUs in two months—nor did parts of its board know launch day was arriving.

---

## 5. Source Dump Audit (All 50 Rows Accounted For + GDoc Repair Audit)

### Audit Summary
- **Total rows in `agent_guideline.md` lines 1584–1635:** **50 rows** exact (`11` Clean Primary + `10` Duplicates/Mirrors/Syndications + `11` Secondary Explainers/Blogs/Wikipedia/Policy + `18` Off-Topic / 2023–2026 Leak Contaminants = **50**).
- **Critical Omissions Discovered (2 inline primary papers missing from the 50-row dump!):**
  1. **`https://arxiv.org/abs/2001.08361`** — Kaplan et al. (2020) scaling laws (cited inline line 1567, **absent from dump**).
  2. **`https://arxiv.org/abs/2203.02155`** — Ouyang et al. (March 2022) InstructGPT (cited inline line 1568, **absent from dump**).

### A. Clean Primary Sources & Primary Investigative Journalism (11 Rows + 2 Missing Mandatory Rows)
- **Missing [ADD]:** `https://arxiv.org/abs/2001.08361` (Kaplan scaling laws, 2020).
- **Missing [ADD]:** `https://arxiv.org/abs/2203.02155` (InstructGPT, March 2022).
- **Row 4:** `https://arxiv.org/abs/2005.14165` — GPT-3 primary preprint (June 2020).
- **Row 5:** `https://blog.github.com/news-insights/product-news/github-copilot-is-generally-available-to-all-developers` — Official GitHub Copilot GA blog.
- **Row 6:** `https://blog.github.com/changelog/2022-06-21-github-copilot-is-now-available-to-individual-developers` — Official GitHub changelog (June 21, 2022).
- **Row 8:** `https://blog.github.com/news-insights/product-news/introducing-github-copilot-ai-pair-programmer` — Official GitHub Copilot preview (June 29, 2021).
- **Row 10:** `https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf` — OpenAI GPT-1 primary PDF (June 2018).
- **Row 26:** `https://gwern.net/doc/reinforcement-learning/openai/2019-scott-2.pdf` — Unsealed DOJ trial PDF of Kevin Scott's June 12, 2019 email (mirror of primary court exhibit).
- **Row 34:** `https://www.newyorker.com/magazine/2023/12/11/the-inside-story-of-microsofts-partnership-with-openai` — Charles Duhigg, *The New Yorker* (Dec 1 online / Dec 11, 2023 print issue; **GDoc #190 repair!**).
- **Row 35:** `https://openai.com/index/better-language-models` — OpenAI GPT-2 announcement (Feb 2019).
- **Row 36:** `https://openai.com/index/chatgpt` — OpenAI *Introducing ChatGPT* (Nov 30, 2022).
- **Row 44:** `https://www.technologyreview.com/2020/02/17/844721/ai-openai-moonshot-elon-musk-sam-altman-greg-brockman-messy-secretive-reality` — Karen Hao, *MIT Technology Review* (Feb 17, 2020).
- **Row 45:** `https://www.technologyreview.com/2023/03/03/1069311/inside-story-oral-history-how-chatgpt-built-openai` — Will Douglas Heaven, *MIT Technology Review* (March 3, 2023 oral history).

### B. Duplicate Mirrors, Canonical Pairs & Secondary Rewrites of Primary Items (10 Rows)
- **Row 1:** `3quarksdaily.com` — syndication pointer to Duhigg *New Yorker* (Row 34).
- **Row 11:** `charlesduhigg.com/writing-podcasts` — author index page (duplicate pointer to Row 34).
- **Row 20:** `generalistlab.com/.../OpenAI-GPT-3-whitepaper.pdf` — third-party PDF mirror of GPT-3 (Row 4).
- **Row 22:** `github.com/guyulongcs/...GPT-1...pdf` — third-party GitHub PDF mirror of GPT-1 (Row 10).
- **Row 27:** `hindustantimes.com/.../when-satya-nadella-and-bill-gates-were-very-worried...` — secondary rewrite of Kevin Scott's 2019 email (Row 26).
- **Row 33:** `mk.co.kr/en/it/11006237` — secondary Korean news rewrite of 2019 email/Microsoft deal (Row 26).
- **Row 39:** `proceedings.neurips.cc/paper/2020/file/1457c0d6bfcb4967418bfb8ac142f64a-Paper.pdf` — **canonical NeurIPS PDF pair** for GPT-3 (same paper as Row 4; cite one, don't double-count).
- **Row 40:** `realclearmarkets.com/.../the_story_of_microsofts_partnership_with_openai...` — aggregator link summarizing Duhigg (Row 34).
- **Row 41:** `reddit.com/r/technology/comments/1chkce4/...` — Reddit thread on Kevin Scott's 2019 email (Row 26).
- **Row 46:** `techspot.com/news/102844-unsealed-emails-show-microsoft-multibillion-dollar-partnership-openai.html` — secondary rewrite of Row 26 (cited inline line 1565; keep subordinate to Row 26 primary PDF).

### C. Secondary Explainers, Blogs, Wikipedia & Background Policy (11 Rows — Never Sole Primary Source)
- **Row 12:** `content.fromthepage.com/chatgpt-microsoft-and-the-development-of-guardrails` (low-authority explainer).
- **Row 13:** `contextjamming.com/gpt3-in-context-learning` (secondary explainer blog).
- **Row 17:** `en.wikipedia.org/wiki/Dario_Amodei` (secondary encyclopedia).
- **Row 18:** `en.wikipedia.org/wiki/Generative_pre-trained_transformer` (secondary encyclopedia).
- **Row 19:** `freecodecamp.org/news/ai-paper-review-language-models-are-few-shot-learners-gpt-3` (tutorial summary).
- **Row 25:** `gotinylabs.com/aister/2021/github-copilot` (low-authority summary of June 2021 preview).
- **Row 29:** `itif.org/publications/2023/12/14/comments-to-uks-competition-markets-authority...` (Dec 2023 CMA commentary — post-2022 background only).
- **Row 37:** `penchan.co/en/market/ai/anthropic/dario-amodei-and-team` (low-authority secondary blog on 7-person founding team).
- **Row 38:** `pickthatai.com/blog/anthropic-origin-story-openai-split` (secondary blog cited inline line 1567 — **flag low-authority solo-source risk**; corroborate against primary statements!).
- **Row 43:** `smarterx.ai/smarterxblog/openai-anthropic-feud` (secondary commentary blog).
- **Row 47:** `thehackernews.com/2021/06/github-launches-copilot-ai-powered-code.html` (secondary news coverage behind Row 8).

### D. Off-Topic, Mislabeled, Low-Authority & 2023–2026 Leak Contaminants (18 Rows — STRICTLY EXCLUDE from Ch 14!)
- **Row 2:** `aa.com.tr/.../openai-confirms-ai-agents-disrupted-software-service-during-testing...` (later agent disruption -> Ch 20/21).
- **Row 3:** `aljazeera.com/economy/2026/12/2/openai-models-beat-uks-toughest-ever-cybersecurity-test` (Dec 2026 UK AISI -> **Ch 23 leak**).
- **Row 7:** `blog.github.com/.../github-copilot-the-agent-awakens` (later agentic Copilot era, out of 2021–2022 scope).
- **Row 9:** `businessinsider.com/openai-to-aim-for-a-first-half-of-2027-2026-12` (Dec 2026 OpenAI IPO delay -> **Ch 23 leak**).
- **Row 14:** `darioamodei.com/essay/the-adolescence-of-technology` (later Dario essay; GDoc #204 repair landed here—belongs in later chapters, NOT 2020–2021 split).
- **Row 15:** `dariosaid.ai` (secondary archive index of Dario Amodei writing, mostly post-2022).
- **Row 16:** `docontrol.io/blog/californias-openai-lawsuit` (Nov 2026 CA AG lawsuit -> **Ch 21 leak**).
- **Row 21:** `github.com/WecoAI/aideml` (off-topic AIDE ML repo).
- **Row 23:** `github.com/rasbt/LLMs-from-scratch/.../converting-llama2-to-llama3.ipynb` (off-topic Llama 2/3 notebook -> Ch 16+).
- **Row 24:** `github.com/rasbt/LLMs-from-scratch/.../converting-gpt-to-llama2.ipynb` (off-topic GPT-2->Llama 2 notebook -> Ch 16+).
- **Row 28:** `historypoliticstheory.org/gates1` (**low-authority / dubious "GatesGate" dump — strictly exclude!**).
- **Row 30:** `mashable.com/tech/openai-california-lawsuit-public-nuisance` (Nov 2026 CA AG lawsuit -> **Ch 21 leak**).
- **Row 31:** `metr.org/evaluations/openai-o3-report` (April 2025 o3/o4-mini eval -> **Ch 19–21 leak**).
- **Row 32:** `metr.org/hcast.pdf` (2025 HCAST benchmark -> **Ch 20/21 leak**).
- **Row 42:** `reddit.com/r/OpenAI/comments/1ybbs2l/the_uk_spent_5_months_building_their_hardest` (Reddit thread on Dec 2026 UK AISI -> **Ch 23 leak**).
- **Row 48:** `thehackernews.com/2026/09/openai-agents-linked-to-rubygems.html` (Sept 2026 RubyGems incident -> **Ch 21 leak**).
- **Row 49:** `timesofindia.indiatimes.com/.../openai-board-firing-ceo-sam-altman-in-2023...` (**MISLABELED / WRONG-YEAR KEVIN SCOTT EMAIL!** This is the Nov **2023** Altman-firing email, NOT the June **2019** Nadella/Gates email -> **Ch 16 leak!**).
- **Row 50:** `youtube.com/shorts/Zo6dB6QppoU` (*Dario Amodei Says Mythos Could Have Crushed Anthropic's Rivals* -> 2026 Mythos **Ch 23 leak!**).

### GDoc Footnote Repair Audit Confirmation (`agent_guideline.md` lines 4683, 4688)
- **GDoc #190 (`EPIC-FTC-OpenAI-complaint.pdf` next to Charles Duhigg *The New Yorker*):** Confirmed replaced with `https://www.newyorker.com/magazine/2023/12/11/the-inside-story-of-microsofts-partnership-with-openai` (present at **Row 34**; note online publication Dec 1, 2023 vs. print issue Dec 11, 2023).
- **GDoc #204 (`thomassie.me/...` -> `darioamodei.com/essay/the-adolescence-of-technology`):** Present at **Row 14**, but flagged above as post-2022 and excluded from Ch 14's 2018–2022 chronology.
- **Manual Link Verification Shortlist (lines 4693–4702):** Zero Ch 14 2018–2022 primary URLs appear on the 10-item timeout/403/429 shortlist.

---

## 6. Scene-by-Scene Beat Outline (6 Scenes, Total 5,180–5,600w)

> Guarantees every scene lands inside `850–950w` (`800–1,000w` hard rule) **and** total length lands squarely inside `4,800–5,800w` (fixing the 4,350w shortfall in the guideline's raw 5-scene minimums).

### Scene 1 — The Messy Nonprofit & The First Bet (2015–2018)
- **Target Words:** `860–930w`
- **Physical Setting:** OpenAI's early San Francisco office (post-Dec 2015 founding through mid-2018).
- **Named Actors:** Ilya Sutskever, Sam Altman, Greg Brockman, Elon Musk, Alec Radford et al.
- **Key Dates:** Dec 2015 founding; 2018 Musk exit; June 2018 GPT-1.
- **Plain-English Zero-Equation Technical Context:** Why pretraining one Transformer to predict the next token across raw web text—then lightly adapting it—worked across multiple tasks (GPT-1) without building bespoke architectures per benchmark.
- **Epistemic Tags:** `[Confirmed]` on Karen Hao's Feb 2020 *MIT Tech Review* reporting (Brockman's office wedding officiated by Sutskever with a robotic hand; secrecy drift) and GPT-1 (`cdn.openai.com` PDF); `[Disputed/Allegation]` on contested accounts of Musk's 2018 departure (no 2024 lawsuit references!).
- **Scene-to-Scene Handoff:** GPT-1 proved the recipe worked on modest scale—forcing the obvious next gamble: what happens when you pour orders of magnitude more text and compute into the same engine?

### Scene 2 — "Too Dangerous to Release" (February 2019)
- **Target Words:** `850–920w`
- **Physical Setting:** OpenAI press rollout & academic AI Twitter / conference reaction circles (Feb 2019).
- **Named Actors:** OpenAI leadership/researchers; external AI skeptics (name individuals only after verifying primary 2019 sources).
- **Key Dates:** Feb 2019 (GPT-2 withheld 1.5B weights).
- **Plain-English Zero-Equation Technical Context:** Scaling parameters to 1.5B produced paragraphs convincing enough at a glance to scare OpenAI into staged release over synthetic disinformation—even while long-form coherence still broke down regularly.
- **Epistemic Tags:** `[Confirmed]` on withheld 1.5B weights and OpenAI's blog (`Row 35`), plus researcher criticism.
- **Mandatory Caveat:** Explicitly note GPT-2's 2019 outputs were **genuinely incoherent** compared to later hype; weigh safety caution alongside PR-hype accusations.
- **Scene-to-Scene Handoff:** Headlines about danger did something quieter behind closed doors in Redmond: they made Microsoft's leadership check its own scorecard against Google—and panic.

### Scene 3 — Kevin Scott's Panic Email (June 2019)
- **Target Words:** `860–940w`
- **Physical Setting:** Microsoft executive email thread (Redmond, WA), later read in public via unsealed DOJ antitrust court exhibits.
- **Named Actors:** Kevin Scott (Microsoft CTO), Satya Nadella (CEO), Bill Gates (co-founder), Sam Altman / OpenAI leadership (context from Duhigg *New Yorker*).
- **Key Dates:** June 12, 2019 (Kevin Scott email); 2019 Microsoft **$1B** investment (verify exact announcement date in Row 34 before printing day-of-month).
- **Plain-English Zero-Equation Technical Context:** Why building frontier language models required capital, custom supercomputing clusters, and cloud plumbing that no standalone nonprofit could sustain—and why Microsoft saw itself falling behind Google's internal infrastructure.
- **Epistemic Tags:** `[Confirmed]` on unsealed DOJ email exhibit (`gwern.net` PDF, Row 26) including *"multiple years behind"*, and Microsoft's $1B investment (Row 34 Charles Duhigg *New Yorker*).
- **Strip Check:** Do **NOT** touch Row 49 (Kevin Scott's Nov **2023** email about Altman's firing!).
- **Scene-to-Scene Handoff:** With Microsoft's cloud checkbook secured, OpenAI stopped asking whether the Transformer scaled and set out to measure exactly how far the scaling curve would climb.

### Scene 4 — GPT-3 & The Anthropic Schism (2020–2021)
- **Target Words:** `870–950w`
- **Physical Setting:** OpenAI's San Francisco compute-scaling push (2020) transitioning into the executive/research fracture that launched Anthropic (Dec 2020–early 2021).
- **Named Actors:** Jared Kaplan et al. (scaling laws), GPT-3 authors, Dario Amodei, Daniela Amodei, and five departing colleagues (7-person founding team; verify the other five names before printing).
- **Key Dates:** Jan 2020 (`arXiv:2001.08361`), June 2020 (GPT-3, 175B, `arXiv:2005.14165`), Dec 2020–early 2021 (Anthropic split).
- **Plain-English Zero-Equation Technical Context:** What scaling laws actually revealed (predictable loss gains with bigger compute/data/model size, zero equations) and why GPT-3's 175B parameters unlocked **in-context few-shot learning**—adapting to tasks from examples typed right into the prompt without retraining.
- **Epistemic Tags:** `[Confirmed]` on Kaplan (`arXiv:2001.08361`), GPT-3 (`arXiv:2005.14165` / Row 39), and the 7-person exit founding Anthropic; `[Disputed/Allegation]` / attributed reporting on internal motives and leadership friction (flag Row 38 solo-blog risk!).
- **Mandatory Balance Caveat:** Credit **both** safety/governance concerns **and** commercial/strategic ambition in the OpenAI–Anthropic split.
- **Scene-to-Scene Handoff:** Even after the split, GPT-3 remained a raw, hard-to-steer text completer. Two experiments in 2021–2022 showed how to turn raw prediction into products people refused to close.

### Scene 5 — Autocomplete for Code & Teaching Models to Listen (2021–2022)
- **Target Words:** `860–920w`
- **Physical Setting:** GitHub's developer rollout (June 2021–June 2022) and OpenAI's post-training/RLHF research floor (early 2022).
- **Named Actors:** GitHub / Microsoft engineering & product teams; OpenAI Codex & InstructGPT teams.
- **Key Dates:** June 29, 2021 (Copilot technical preview), March 2022 (`arXiv:2203.02155` InstructGPT; verify Jan 2022 blog date separately before printing), June 21, 2022 (Copilot individual GA).
- **Plain-English Zero-Equation Technical Context:** Copilot embedded Codex straight inside programmers' editors—the first mass glimpse of generative AI writing real work. InstructGPT used human-preference rankings (RLHF, plain English, zero PPO formulas) so a much smaller model felt dramatically more helpful and obedient than a far larger raw text-completer.
- **Epistemic Tags:** `[Confirmed]` on GitHub official launch posts (Rows 8, 6, 5) and InstructGPT (`arXiv:2203.02155`); `[Disputed/Allegation]` on public copyright/licensing pushback against Copilot training on open-source code (high-level only—no unverified lawsuit names!).
- **Scene-to-Scene Handoff:** By late 2022, OpenAI had a polite, helpful InstructGPT-family sibling waiting in the wings. Almost nobody inside the company—or on its board—expected what happened when they wrapped a chat box around it.

### Scene 6 — The November 30 Accident (2022)
- **Target Words:** `880–940w`
- **Physical Setting:** OpenAI's San Francisco launch desk and global consumer internet (late Nov 2022 – Jan 2023 user-growth surge).
- **Named Actors:** OpenAI launch team (verify names strictly inside Heaven's Row 45 oral history before quoting), **Helen Toner** (OpenAI board member).
- **Key Dates:** Nov 30, 2022 (ChatGPT launch); +5 days (**1M users**); +2 months (**~100M MAUs**).
- **Plain-English Zero-Equation Technical Context:** Why wrapping a simple conversational web interface around an RLHF-tuned model broke the usability wall that raw prompt boxes had never crossed—turning an internal *"low-key research preview"* into the fastest consumer software adoption surge on record.
- **Epistemic Tags:** `[Confirmed]` on launch post (Row 36), Will Douglas Heaven's oral history (Row 45), 1M/5-day and ~100M/2-month milestones, and Toner's reported statement that she learned about the launch on Twitter.
- **Open Threads & Exact Handoff to Chapter 15:** Plant Helen Toner's Twitter surprise quietly (Ch 16 coup seed) and Anthropic waiting quietly across town (Ch 17–23 rivalry). Close on the shockwave: shoving lightly tuned language models onto the open internet forced Microsoft and Google onto live public stages where Bing Sydney and LaMDA immediately started creeping out reporters and engineers. -> **Chapter 15.**

---

## 7. Anti-Fabrication & Strip List

- [ ] **Zero invented dialogue or private thoughts:** No imagined Slack messages, Nadella–Gates hallway chatter, Altman–Amodei shouting matches, or Toner reaction scenes.
- [ ] **Zero fabricated verbatim quotes:** Only use `"too dangerous to release"`, `"multiple years behind"`, and `"low-key research preview"` unless additional verbatim lines are pulled directly from **Rows 26, 34, 35, 36, 44, 45** or primary PDFs.
- [ ] **Zero unverified granular details:** Do not name the five non-Amodei Anthropic co-founders, exact July 2019 Microsoft deal day, Jan 2022 InstructGPT blog day, GPT-2 critic names, or Copilot lawsuit titles without verifying them in primary sources first.
- [ ] **Zero equations or derivations:** No Kaplan power-law formulas, cross-entropy terms, PPO clipping ratios, or parameter-counting spreadsheets.
- [ ] **Zero Markdown tables in final chapter prose.** Rare dashes (**<= 3 per 1,000 words**).
- [ ] **Strict 18-row contamination purge:** Never cite **Rows 2, 3, 7, 9, 14, 15, 16, 21, 23, 24, 28, 30, 31, 32, 42, 48, 49, or 50** inside Ch 14! Double-check **Row 49** is NOT confused with June 2019 Kevin Scott email (**Row 26**).
- [ ] **Zero premature Ch 15+ leaks:** NO Blake Lemoine/LaMDA, SolidGoldMagikarp, Bing Sydney, Bard JWST error, LLaMA leak, Nov 2023 Altman coup, 2024 Musk lawsuit, DeepSeek, or 2025–2026 events.
- [ ] **Mandatory balance checks included:** GPT-2 incoherence + staged-release debate, Musk departure disputes, balanced OpenAI–Anthropic split motives (safety + ambition), Copilot copyright tension caveat, and ChatGPT accidental-launch framing.
- [ ] **Restore missing primary citations:** Explicitly cite `arXiv:2001.08361` (Kaplan) and `arXiv:2203.02155` (InstructGPT) even though omitted from the 50-row dump.
- [ ] **Hard word-count gate:** Verify every scene is `850–950w` (`800–1,000w` hard ceiling) and full chapter totals **`4,800–5,800w`**.
- [ ] **Hard Pass-3 fail-safe:** Any ungrounded stat, misattributed quote, Row 49/contaminant leak, missing balance caveat, or Ch 15+ leak triggers `HALT_FACTUAL_GATE`.
