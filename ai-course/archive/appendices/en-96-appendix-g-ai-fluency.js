/* content-en/96-appendix-g-ai-fluency.js — Appendix G: AI Fluency Course Map (Vendor-Neutral Edition) */

COURSE.registerEn({

  id: "appG",

  title: "Appendix G · AI Fluency Map",

  tags: ["Appendix", "Resources", "AI Fluency"],

  body: String.raw`
<p class="lead">
  Anthropic's official learning portal <code>academy.claude.com</code> hosts a series of "AI Fluency" courses
  spanning everything from first-day chat basics to K-12 teacher training. This appendix organizes <strong>22 of them</strong> into a single searchable map.
  Its goal is not to be a vendor fan page — it is a <strong>vendor-neutral AI fluency map</strong>:
  showing which courses are worth your hours, how to carry every skill over to other model providers and open standards,
  and how to use this course's own protocols (especially Module 09) to prove you actually learned a transferable skill —
  rather than just memorizing where one product hides its buttons.
</p>
<section class="blk blk-warn">

  <h4><span class="ic">⚠</span>Source disclosure: All 22 links below point to one vendor on purpose — read why first</h4>

  <p>
    As of verification date <strong>2026-10-05</strong>, the course links in this appendix point <strong>100% to Anthropic's academy.claude.com</strong>.
    There is only one reason we cataloged this single set: it is the only structured, free first-party AI fluency catalog the author opened and verified course by course.
    This is <strong>not</strong> an endorsement of one vendor, nor a claim that nobody else offers good material —
    we simply refuse to paste unverified third-party course tables into a reference appendix.
  </p>

  <p>
    De-vendorizing what you learn happens across three layers (from surface to deep):
    first check Section 8's Table 5 to translate product jargon into general engineering concepts and open/open-source equivalents;
    second, score yourself against Section 4's vendor-neutral checklist;
    third, cross-verify the exact same skills through vendor-independent entry points —
    <a href="https://huggingface.co/learn" target="_blank" rel="noopener">Hugging Face Learn</a> (hands-on open-weight models),
    <a href="https://modelcontextprotocol.io" target="_blank" rel="noopener">MCP Open Specification</a> (agent tool wiring independent of any single vendor SDK), and
    <a href="https://platform.openai.com/docs" target="_blank" rel="noopener">OpenAI Platform Docs</a> (side-by-side API semantics from another provider).
    Whenever another lab publishes a structured free fluency catalog, extend Section 8's three-column translation table by one row.
  </p>

</section>

<section class="blk blk-q">

  <h4><span class="ic">◆</span>Bottom line first: The courses are worth taking — just don't get locked into one product</h4>
  <p>
    These first-party courses are genuinely <strong>free, structured, and exercise-driven</strong>, making them far more reliable than random second-hand prompt tutorials:
    written by teams close to the models, their coverage of tool schemas, context management, and evaluation mindset beats community telephone games by a mile.
    So on "are they worth taking?" the answer is <strong>yes</strong>.
  </p>
  <p>
    Just watch out for one obvious trap: <strong>almost every walkthrough inside them happens inside a single vendor's UI and API</strong>.
    If your definition of "I learned this" is "I know which button to click," then next month's UI redesign — or switching to another model family —
    wipes your skill back to zero. What actually transfers across tools and years are four collaboration habits:
    <em>drawing hard delegation boundaries (what never goes to the model), writing verifiable task specs, checking outputs with reproducible methods, and naming the human who signs off</em>.
    Interfaces change every month; those four habits don't.
  </p>
  <p>
    So this appendix hands you three tools: a searchable <strong>22-course master table</strong> (links, target audience, expected concrete takeaway,
    and matching modules in this course), a translation table mapping the official <span class="t" data-tterm="AI Fluency 4D framework" data-d="Breaks human-AI collaboration into four gates: Delegation, Description, Discernment, and Diligence; skip any one and workflows feel smooth right up until nobody can vouch for the output.">4D framework</span>
    into our course's engineering vocabulary, and a <strong>vendor-neutral self-check</strong> —
    run yourself through it right after finishing any course.
  </p>
  <p>
    Catalog links and page facts verified on: <strong>2026-10-05</strong>.
    Course pages evolve, so for hours and exact titles <strong>always defer to what the live course page displays</strong>.
  </p>
</section>

<h3>1. How to read this map: Four course groups, one class of problem each</h3>
<p>
  Don't treat 22 courses like a 22-episode show you have to binge from Episode 1. They cluster into four distinct problem buckets.
  <strong>Pin down which bucket you are stuck on today, then cherry-pick inside that group</strong> — saving yourself at least ten days of passive video-watching.
</p>
<div class="grid2">
  <div class="card">
    <h5>Group 1 · Foundations &amp; Workflow Collaboration (01–04)</h5>
    <p><strong>Solves "how a human and a model split day-to-day work."</strong> Built for newcomers or people still stuck in single-turn Q&amp;A chat.
      Output: a two-column division-of-labor sheet — what I own vs. what the model drafts.</p>
    <p>Course links: <a href="#m0">00 Orientation</a>, Appendix B lab manual.</p>
  </div>
  <div class="card">
    <h5>Group 2 · Wiring AI into Real Systems (05–12)</h5>
    <p><strong>Solves "how to connect models to codebases, external tools, and cloud platforms."</strong> Built for developers shipping working software.
      Output: a reproducible API/tool call logging inputs, tool schemas, retries, and token cost.</p>
    <p>Course links: <a href="#m8">08 Inference &amp; Serving</a>, <a href="#m10">10 Compute &amp; Toolchains</a>,
      <a href="#m19">19 Agent Systems</a>.</p>
  </div>
  <div class="card">
    <h5>Group 3 · Fluency Framework &amp; Capability Boundaries (13–16)</h5>
    <p><strong>Solves "what to hand off vs. what must never be outsourced."</strong> The bedrock of the entire map,
      and the one group everyone should take even without writing a line of code. Output: a boundary checklist plus an acceptance protocol.</p>
    <p>Course links: <a href="#m9">09 Evaluation &amp; Research Methods</a>, <a href="#m1">01 What Language Models Compute</a>.</p>
  </div>
  <div class="card">
    <h5>Group 4 · Role-Specific &amp; Classroom Rollout (17–22)</h5>
    <p><strong>Solves "how my specific institution, team, or classroom adopts AI."</strong> Applies Group 3's principles under real role constraints:
      students, small businesses, nonprofits, university faculty, K-12 teachers, and trainers.</p>
    <p>Course links: Appendix B lab manual, Appendix D Compliance &amp; Academic Integrity.</p>
  </div>
</div>

<h4>1.1 Not sure where to start? Ask yourself in this exact order</h4>
<div class="flow">
  <div class="nd hi">What am I stuck on right now?</div><div class="ar">→</div>
  <div class="nd">Clumsy day-to-day usage</div><div class="ar">→</div>
  <div class="nd">Group 1 (01–04)</div><div class="ar">→</div>
  <div class="nd">Integrating into code/cloud</div><div class="ar">→</div>
  <div class="nd">Group 2 (05–12)</div><div class="ar">→</div>
  <div class="nd">Unsure when to trust outputs</div><div class="ar">→</div>
  <div class="nd">Group 3 (13–16)</div>
</div>
<p>
  Group 4 is not "Stage 4 of technical difficulty" — it packages Groups 1–3 into organizational policies for specific roles.
  If you aren't submitting school coursework, managing a nonprofit/small team, or teaching classes, <strong>skip Group 4 guilt-free</strong> —
  it adds governance templates rather than new technical mechanics.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Three ground rules before reading Table 1 (so you know what is fact vs. editorial guidance)</h4>
  <ol>
    <li><strong>Course titles &amp; URLs</strong>: English titles below are reconstructed cleanly from each official URL slug
      and may differ slightly from marketing titles on the live landing page — <strong>always defer to the live page</strong>. Links point straight to official course URLs.</li>
    <li><strong>"Who it's for" and "What you should be able to do after" are the author's editorial bar, not vendor promises</strong>,
      nor a guarantee that watching passively gets you there. Read that column as "the concrete check you should hold yourself to upon finishing."</li>
    <li><strong>Duration says "See live course page" everywhere except Course 13</strong>, whose exact numbers appear consistently across multiple official notes
      (listed on the official page as 14 lessons / 4 hr / 1 quiz). Lesson counts and hour estimates go stale faster than anything else on the web,
      so we deliberately avoid hardcoding the other 21.</li>
  </ol>
</section>

<h3>2. Table 1 · Master Directory of All 22 Courses (by Group)</h3>
<p>
  Each row lists six items: course title, direct link, target reader, duration note, concrete post-course bar, and matching modules in this course.
  Use the rightmost column by <strong>reading our matching module first, then taking the vendor course</strong>:
  our module gives you the verifiable math, eval protocol, and ledger; the vendor course shows concrete product wiring.
  Flip that order and you risk walking away with button-clicking habits alone.
</p>

<h4>Group 1 · Foundations &amp; Workflow Collaboration (01–04): How humans and models split work</h4>
<table class="tbl small">
  <thead><tr><th>Course</th><th>Link</th><th>Who it's for</th><th>Duration</th><th>What you should be able to do after</th><th>Matching modules</th></tr></thead>
  <tbody>
    <tr><td><strong>01</strong> Claude 101</td><td><a href="https://academy.claude.com/courses/claude-101" target="_blank" rel="noopener">claude-101</a></td><td>First-time chat-model users turning "I heard it's useful" into hands-on habit</td>
      <td>See live course page</td><td>Finish a small real task end to end in plain language, and articulate which decisions you made vs. which ones the model made for you</td><td>00, 08</td></tr>
    <tr><td><strong>02</strong> Introduction to Claude Cowork</td><td><a href="https://academy.claude.com/courses/introduction-to-claude-cowork" target="_blank" rel="noopener">introduction-to-claude-cowork</a></td><td>People comfortable with one-off Q&amp;A who haven't woven AI into repeatable workflows yet</td>
      <td>See live course page</td><td>Split a real task into a two-column "My job + Model's job" sheet and write down the exact handoff inputs required</td><td>25, 00</td></tr>
    <tr><td><strong>03</strong> Claude Code 101</td><td><a href="https://academy.claude.com/courses/claude-code-101" target="_blank" rel="noopener">claude-code-101</a></td><td>Developers starting to use terminal or IDE coding agents</td>
      <td>See live course page</td><td>Complete one full "read codebase → edit one behavior → run tests → inspect git diff" loop inside your own repo</td><td>25, 29</td></tr>
    <tr><td><strong>04</strong> Claude Code in Action</td><td><a href="https://academy.claude.com/courses/claude-code-in-action" target="_blank" rel="noopener">claude-code-in-action</a></td><td>Developers who ran basic coding-agent edits and want repeatable engineering workflows</td>
      <td>See live course page</td><td>Break testing, code review, and commits into reusable workflow steps instead of re-explaining repo rules from scratch every prompt</td><td>25, 29</td></tr>
  </tbody>
</table>

<h4>Group 2 · Wiring AI into Real Systems (05–12): Codebases, tools, and cloud platforms</h4>
<table class="tbl small">
  <thead><tr><th>Course</th><th>Link</th><th>Who it's for</th><th>Duration</th><th>What you should be able to do after</th><th>Matching modules</th></tr></thead>
  <tbody>
    <tr><td><strong>05</strong> Introduction to Agent Skills</td><td><a href="https://academy.claude.com/courses/introduction-to-agent-skills" target="_blank" rel="noopener">introduction-to-agent-skills</a></td><td>Builders tired of pasting giant recurring prompts who want packaged, reusable skill specs</td>
      <td>See live course page</td><td>Write a self-contained skill file with explicit input/output contracts so recurring jobs trigger cleanly in one call</td><td>19</td></tr>
    <tr><td><strong>06</strong> Introduction to Subagents</td><td><a href="https://academy.claude.com/courses/introduction-to-subagents" target="_blank" rel="noopener">introduction-to-subagents</a></td><td>Builders hitting context pollution across multi-part tasks who need parallel or isolated workers</td>
      <td>See live course page</td><td>Shard a larger job across sub-workers while explicitly scoping what each worker may read and must never touch</td><td>19, 25</td></tr>
    <tr><td><strong>07</strong> Claude Platform 101</td><td><a href="https://academy.claude.com/courses/claude-platform-101" target="_blank" rel="noopener">claude-platform-101</a></td><td>Users stepping from consumer chat windows into developer consoles, API keys, and quotas</td>
      <td>See live course page</td><td>Diagram every hop an API request crosses (model endpoint, rate limits, tools, logs) and spot likely failure points</td><td>10, 08</td></tr>
    <tr><td><strong>08</strong> Building with the Claude API</td><td><a href="https://academy.claude.com/courses/building-with-the-claude-api" target="_blank" rel="noopener">building-with-the-claude-api</a></td><td>Developers writing application code against LLM HTTP/SDK endpoints</td>
      <td>See live course page</td><td>Send a structured API call with system prompt, tool definitions, and retry handling while logging exact input/output tokens and latency</td><td>08, 23</td></tr>
    <tr><td><strong>09</strong> Introduction to Model Context Protocol</td><td><a href="https://academy.claude.com/courses/introduction-to-model-context-protocol" target="_blank" rel="noopener">introduction-to-model-context-protocol</a></td><td>Engineers tired of bespoke per-tool glue code, or anyone exposing local data safely to models</td>
      <td>See live course page</td><td>Expose a local read-only data source via the open MCP spec and explain cleanly how MCP relates to model-level tool calling</td><td>19, 18</td></tr>
    <tr><td><strong>10</strong> Model Context Protocol: Advanced Topics</td><td><a href="https://academy.claude.com/courses/model-context-protocol-advanced-topics" target="_blank" rel="noopener">model-context-protocol-advanced-topics</a></td><td>Engineers past "hello world" MCP servers who care about auth, transport, scoping, and security</td>
      <td>See live course page</td><td>Specify transport modes, permission boundaries, and "should the model hold this tool at all?" inside a minimal threat model</td><td>19, 20</td></tr>
    <tr><td><strong>11</strong> Claude with Amazon Bedrock</td><td><a href="https://academy.claude.com/courses/claude-with-amazon-bedrock" target="_blank" rel="noopener">claude-with-amazon-bedrock</a></td><td>Teams already standardized on AWS IAM, VPCs, and enterprise compliance boundaries</td>
      <td>See live course page</td><td>Separate what the cloud host governs vs. what the model creator governs, including billing, logging, and data retention</td><td>10, 23</td></tr>
    <tr><td><strong>12</strong> Claude with Google Cloud's Vertex AI</td><td><a href="https://academy.claude.com/courses/claude-with-google-cloud-s-vertex-ai" target="_blank" rel="noopener">claude-with-google-cloud-s-vertex-ai</a></td><td>Teams running on GCP pipelines integrating managed foundation models</td>
      <td>See live course page</td><td>Compare managed cloud endpoints against self-hosted serving on rough unit economics and operational ownership</td><td>10, 23</td></tr>
  </tbody>
</table>

<h4>Group 3 · Fluency Framework &amp; Capability Boundaries (13–16): What to delegate vs. keep</h4>
<table class="tbl small">
  <thead><tr><th>Course</th><th>Link</th><th>Who it's for</th><th>Duration</th><th>What you should be able to do after</th><th>Matching modules</th></tr></thead>
  <tbody>
    <tr><td><strong>13</strong> AI Fluency: Framework and foundations</td><td><a href="https://academy.claude.com/courses/ai-fluency-framework-foundations" target="_blank" rel="noopener">ai-fluency-framework-foundations</a></td><td>Everyone. <strong>If you take only one course on this entire map, make it this one</strong></td>
      <td>Official page lists <strong>14 lessons / 4 hr / 1 quiz</strong>, with completion badge</td><td>Apply 4D to state who decides, how specs are written, how outputs get verified, and who signs off — plus spot your own blind-spot D</td><td>09, 00, 29</td></tr>
    <tr><td><strong>14</strong> AI Capabilities and Limitations</td><td><a href="https://academy.claude.com/courses/ai-capabilities-and-limitations" target="_blank" rel="noopener">ai-capabilities-and-limitations</a></td><td>Anyone deciding whether a real task belongs near an LLM at all</td>
      <td>See live course page</td><td>Classify concrete tasks into "automate / human-verified assist / off-limits" and design a tiny test to prove it</td><td>01, 17, 22</td></tr>
    <tr><td><strong>15</strong> AI Fluency for Builders</td><td><a href="https://academy.claude.com/courses/ai-fluency-for-builders" target="_blank" rel="noopener">ai-fluency-for-builders</a></td><td>Engineers shipping runnable software and pipelines</td>
      <td>See live course page</td><td>Translate 4D directly into code review, automated tests, and runtime assertions so every AI-assisted path has a clear failure check</td><td>09, 20, 25</td></tr>
    <tr><td><strong>16</strong> AI Fluency for Small Businesses</td><td><a href="https://academy.claude.com/courses/ai-fluency-for-small-businesses" target="_blank" rel="noopener">ai-fluency-for-small-businesses</a></td><td>Small teams and solo operators watching ROI and customer trust</td>
      <td>See live course page</td><td>Draft a one-page "delegate vs. never delegate" policy for a workflow alongside monthly cost caps and a vendor exit plan</td><td>23, 29</td></tr>
  </tbody>
</table>

<h4>Group 4 · Role-Specific &amp; Classroom Rollout (17–22): Adopting AI in schools and organizations</h4>
<table class="tbl small">
  <thead><tr><th>Course</th><th>Link</th><th>Who it's for</th><th>Duration</th><th>What you should be able to do after</th><th>Matching modules</th></tr></thead>
  <tbody>
    <tr><td><strong>17</strong> AI Fluency for Students</td><td><a href="https://academy.claude.com/courses/ai-fluency-for-students" target="_blank" rel="noopener">ai-fluency-for-students</a></td><td>Students writing papers, lab reports, or university applications</td>
      <td>See live course page</td><td>Use AI to accelerate study without crossing academic-integrity lines, keeping a clean audit trail of your own reasoning</td><td>09, 29, App. D</td></tr>
    <tr><td><strong>18</strong> AI Fluency for Nonprofits</td><td><a href="https://academy.claude.com/courses/ai-fluency-for-nonprofits" target="_blank" rel="noopener">ai-fluency-for-nonprofits</a></td><td>Nonprofit teams juggling tight budgets and sensitive beneficiary data</td>
      <td>See live course page</td><td>Write a one-page operational AI policy respecting both near-zero budget and strict client-privacy red lines</td><td>23, 29</td></tr>
    <tr><td><strong>19</strong> AI Fluency for Educators</td><td><a href="https://academy.claude.com/courses/ai-fluency-for-educators" target="_blank" rel="noopener">ai-fluency-for-educators</a></td><td>University instructors and instructional designers rethinking assignments</td>
      <td>See live course page</td><td>Design process-audited coursework requiring students to submit intermediate artifacts and verification logs alongside final prose</td><td>09, App. D</td></tr>
    <tr><td><strong>20</strong> AI Fluency for K-12 Educators</td><td><a href="https://academy.claude.com/courses/ai-fluency-for-k-12-educators" target="_blank" rel="noopener">ai-fluency-for-k-12-educators</a></td><td>Primary and secondary school teachers &amp; academic leads</td>
      <td>See live course page</td><td>Build age-appropriateness, student data privacy, and parent communication straight into classroom rules instead of copying adult setups</td><td>App. D, 09</td></tr>
    <tr><td><strong>21</strong> AI Fluency for PK-12: Train the Trainer</td><td><a href="https://academy.claude.com/courses/ai-fluency-for-pk-12-train-the-trainer" target="_blank" rel="noopener">ai-fluency-for-pk-12-train-the-trainer</a></td><td>Department leads and district teacher trainers</td>
      <td>See live course page</td><td>Structure staff workshops around hands-on exercises and pass/fail checks rather than flashy live demos</td><td>25, App. B</td></tr>
    <tr><td><strong>22</strong> Teaching AI Fluency</td><td><a href="https://academy.claude.com/courses/teaching-ai-fluency" target="_blank" rel="noopener">teaching-ai-fluency</a></td><td>Instructors building their own standalone AI literacy syllabus</td>
      <td>See live course page</td><td>Author a syllabus, lab rubric, and assessment suite while explicitly marking which components stay 100% vendor-agnostic</td><td>09, App. E</td></tr>
  </tbody>
</table>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Three known limits of Table 1 (never confuse editorial guidance with ground truth)</h4>
  <p>
    <strong>First, exact hours are cited only for Course 13</strong>, where multiple sources corroborate the same listing;
    all other 21 rows say "See live course page." That is deliberate discipline: lesson counts, titles, and durations drift constantly,
    and copying undated numbers into study notes misleads future readers within months.
  </p>
  <p>
    <strong>Second, "Who it's for / What you should be able to do" sets our bar for you</strong>. Don't judge completion by a green checkmark on a video player —
    judge it by whether you can execute <strong>Section 6's 30-minute paired experiment</strong> cleanly.
  </p>
  <p>
    <strong>Third, course titles were reconstructed from URL slugs</strong> and may vary slightly from live banner headings.
    Follow the direct links rather than searching paraphrased titles.
  </p>
</section>

<h3>3. Table 2 · Translating the 4D Framework into This Course's Engineering Language</h3>
<p>
  Course 13 ("AI Fluency: Framework and foundations") was co-developed by Anthropic alongside
  <strong>Rick Dakan (Ringling College of Art and Design)</strong> and
  <strong>Joseph Feller (University College Cork)</strong>.
  The official landing page lists 14 lessons / 4 hr / 1 quiz with a completion badge,
  plus an explicit "AI diligence statement" <strong>disclosing how large language models assisted in creating the course itself</strong>.
  That disclosure is the single best habit you can steal from this entire appendix: <em>whenever AI helps build an artifact, state plainly where and how</em>.
</p>
<p>
  The framework's name is <strong>4D</strong>: Delegation, Description, Discernment, and Diligence.
  Below is our own mapping turning each D into <strong>concrete, auditable actions backed by earlier modules in this course</strong>.
</p>
<table class="tbl small">
  <thead><tr><th>4D Gate</th><th>One-line version in our vocabulary</th><th>Concrete artifact produced</th><th>Classic way people fake it</th><th>Modules</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Delegation</strong><br />What to hand off</td>
      <td>Decide <strong>which tasks must never go to the model</strong> before deciding how much to offload</td>
      <td>Two-column task split + a hard "never leaves local disk" red-line list</td>
      <td>"Let AI draft the whole thing first and I'll skim it" — outsourcing judgment right alongside typing</td>
      <td>19, App. D</td>
    </tr>
    <tr>
      <td><strong>Description</strong><br />How to specify</td>
      <td>State requirements until they are <strong>independently testable</strong>: inputs, output schema, pass bar, counterexamples</td>
      <td>A 5-point acceptance spec a third party could grade without asking you</td>
      <td>"Optimize this code for me" — so vague you can't even tell whether it succeeded</td>
      <td>25, 19</td>
    </tr>
    <tr>
      <td><strong>Discernment</strong><br />How to verify</td>
      <td>Verify outputs using <strong>Module 09's evaluation protocol</strong> rather than "reads smoothly to me"</td>
      <td>Level-0 baseline, grouped split, mean ± std, permutation p-value</td>
      <td>Mistaking confident tone and tidy Markdown bullets for factual or statistical truth</td>
      <td>09</td>
    </tr>
    <tr>
      <td><strong>Diligence</strong><br />Who signs off</td>
      <td>State explicitly <strong>which human signs off</strong>, what audit trail stays behind, and how bad runs roll back</td>
      <td>4-field experiment ledger: date, exact command, numbers, verification status</td>
      <td>"The model gave me that number" — leaving zero accountable owner and zero reproducibility</td>
      <td>25, App. C</td>
    </tr>
  </tbody>
</table>

<h4>3.1 Delegation: What must never be handed off</h4>
<p>
  In plain words: <strong>draw your boundary line before touching the keyboard</strong>.
  Don't draw that line by "what feels hard for me" — draw it by "if the model gets this subtly wrong, will my checks catch it?"
  Copy the checklist below straight into future project notes once you start building:
</p>
<table class="tbl small">
  <thead><tr><th>Type of work</th><th>Hand off to model?</th><th>Why</th></tr></thead>
  <tbody>
    <tr><td>Refactoring working code into a cleaner idiom</td><td>Yes, gated by tests</td><td>Compiler + test suite catch regressions immediately</td></tr>
    <tr><td>Generating boilerplate or rough doc outlines</td><td>Yes</td><td>Low blast radius, and you read/edit every line anyway</td></tr>
    <tr><td>Designing how train/validation splits are grouped</td><td><strong>Do not hand off</strong></td><td>Core experimental design — one artist leak across splits invalidates every downstream number</td></tr>
    <tr><td>Choosing what metric/gain counts as "success"</td><td><strong>Do not hand off</strong></td><td>Criteria must be pre-committed; shopping metrics post hoc with an LLM is textbook p-hacking</td></tr>
    <tr><td>Final listening-test verdicts &amp; published claims</td><td><strong>Do not hand off</strong></td><td>Requires human accountability; a model cannot sign its name to a paper</td></tr>
    <tr><td>Flagging duplicate/featured artist aliases in metadata</td><td>Assist only; human-verified</td><td>Feeds your grouping key — silent errors corrupt the split</td></tr>
  </tbody>
</table>
<p>
  Notice what unites those three "Do not hand off" rows: they are <strong>evaluation criteria</strong> and <strong>accountability</strong>, not <strong>legwork</strong>.
  Models are great at absorbing legwork and terrible at holding accountability. <strong>Keep every criterion and every signature in your own hands</strong> — that is Delegation in one sentence.
</p>

<h4>3.2 Description: Writing specs that are genuinely verifiable</h4>
<p>
  "Verifiable" has a dead-simple acid test: <strong>if you handed this spec to another person without talking to them, could they grade pass/fail identically to you?</strong>
  Every solid task description contains five pieces — drop even one and you slide back into vibes-based grading:
</p>
<ol>
  <li><strong>Input</strong>: exact source, row count, and schema (e.g., 250 labeled transitions with columns artist_id, bpm_delta, duration).</li>
  <li><strong>Output format</strong>: filename, columns, units, decimal places (e.g., <code>cv_report.md</code> with RMSE rounded to 2 decimal places).</li>
  <li><strong>Pass criterion</strong>: exact bar for acceptance (e.g., 5-fold artist-grouped CV with mean error ≤ 90% of Level-0 rule baseline).</li>
  <li><strong>Counterexamples (explicit bans)</strong>: mistakes that trigger instant rejection (e.g., never fit StandardScaler before splitting folds; never tune hyperparameters on validation folds without a holdout).</li>
  <li><strong>Abstention rule</strong>: when required info is missing, stop and ask rather than hallucinating defaults (e.g., "if artist_id is missing, halt and raise ValueError").</li>
</ol>
<table class="tbl small">
  <thead><tr><th>Style</th><th>Prompt / Spec</th><th>What happens</th></tr></thead>
  <tbody>
    <tr>
      <td>Weak (unverifiable)</td>
      <td>"Write me a cross-validation script that gets the best accuracy possible."</td>
      <td>You get runnable code whose leakage bugs you haven't spotted, and "best" means whatever happened to print out</td>
    </tr>
    <tr>
      <td>Strong (verifiable)</td>
      <td>"Read 250 rows from <code>data.csv</code>, run 5-fold GroupKFold keyed on <code>artist_id</code>; print per-fold RMSE to 2 decimals plus overall mean ± std; fit feature scaling strictly inside each training fold; raise an error immediately if any required column is missing."</td>
      <td>Output drops straight into your lab log, and any violation of the five rules is caught on sight</td>
    </tr>
  </tbody>
</table>

<h4>3.3 Discernment: Verifying outputs with Module 09's toolkit</h4>
<p>
  Discernment is where 4D overlaps deepest with this course — and where vendor tutorials leave the biggest gap:
  product courses teach you <strong>how to get models to produce artifacts</strong>, whereas Module 09 teaches you <strong>how to tell whether an artifact actually improved anything</strong>.
  Lift Module 09's four-step gate straight over:
</p>
<ol>
  <li><strong>Lock a Level-0 baseline first</strong>: one heuristic rule or dead-simple linear fit. Any "AI-improved pipeline" must beat this floor first.</li>
  <li><strong>Grouped splitting</strong>: GroupKFold by artist (or album) so zero artists straddle train and validation; fit scalers strictly inside training folds.</li>
  <li><strong>Compute the noise floor up front</strong>: \(\mathrm{SE} = \sigma/\sqrt{N}\). With \(\sigma \approx 1.9\) s (matching the RMSE scale below) and \(N = 250\),
      \(\mathrm{SE} \approx 0.12\) s. Never trumpet gains smaller than 1 SE.</li>
  <li><strong>Permutation test</strong>: shuffle labels and rerun the exact grouped CV pipeline \(B = 500\) times, computing
      \(p = \dfrac{\#\{E_{\text{perm}} \le E_{\text{real}}\} + 1}{B+1}\).
      Remember the minimum nonzero \(p\) is \(1/(B+1) \approx 0.002\) —
      always write "p &lt; 0.002" rather than the impossible "p = 0.000."</li>
</ol>
<p>
  Now "the model says its new feature cut error by 15%" turns into a real report sentence:
  <em>"Across N=250 artist-grouped transitions, 5-fold RMSE is 1.92 ± 0.31 s (15% below Level 0),
  with permutation p = ___ (B=500); given a ~0.24 s (2-SE) minimum detectable threshold, this ___ s reduction falls (above / inside) the noise floor."</em>
  That sentence is Discernment made concrete.
</p>

<h4>3.4 Diligence: Naming who signs off</h4>
<p>
  The easiest gate to skip in solo work — and the very first thing reviewers probe in an interview or defense. It asks for just two habits:
</p>
<ol>
  <li><strong>Name a human signer on every claim</strong> — on solo projects that signer is you, written explicitly:
      "All metrics in Section X were executed and verified by the author on [date]; reproduction command in Appendix."</li>
  <li><strong>Keep a 4-field ledger</strong> (matching Appendix C): URL/script / date / one-line takeaway / verification status.
      Under verification status, draw a sharp line between <strong>"claimed on course/docs page" vs. "reproduced by me"</strong> — reviewers weigh those two worlds apart.</li>
</ol>
<p>
  Course 13's own AI diligence statement models this cleanly:
  AI assisted during development, and the authors say so right on the tin. Add one matching line to your own deliverables:
  "Plotting boilerplate was drafted with LLM assistance; all experiment runs, splits, and reported figures were executed and audited by the author under <code>scripts/</code>."
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Walking all 4Ds end to end on a Crossfade-style task (reusable blueprint)</h4>
  <p>Task: use an LLM coding assistant to help build an artist-grouped cross-validation script comparing transition-duration predictors.</p>
  <table class="tbl small">
    <thead><tr><th>Gate</th><th>What you do</th><th>Artifact produced</th><th>Numbers / Pass bar</th></tr></thead>
    <tbody>
      <tr>
        <td>Delegation</td>
        <td>List 6 subtasks and circle 3 off-limits: group-key definition, success bar, final sign-off</td>
        <td>Two-column task split + local-only data rule</td>
        <td>3 of 6 delegated; raw audio files never uploaded</td>
      </tr>
      <tr>
        <td>Description</td>
        <td>Write 5 testable requirements (250 rows, GroupKFold(5), 2-decimal fold RMSE, in-fold scaling, fail-fast on missing cols)</td>
        <td>One-page spec another person could grade</td>
        <td>5 binary pass/fail checks + explicit bans</td>
      </tr>
      <tr>
        <td>Discernment</td>
        <td>Run Level-0 heuristic first, then candidate script, then SE &amp; 500-shuffle permutation test</td>
        <td>"RMSE 1.92 ± 0.31 s (5-fold artist-grouped), p = ___"</td>
        <td>\(N=250\), \(\mathrm{SE}\approx0.12\) s, ~0.24 s detection floor, \(B=500\)</td>
      </tr>
      <tr>
        <td>Diligence</td>
        <td>Log 4 ledger fields and add a one-line AI-assistance footnote in the report</td>
        <td>Audit trail: date + exact CLI command + metrics + status</td>
        <td>Re-verify spec portability on a 2nd model (Section 6)</td>
      </tr>
    </tbody>
  </table>
  <p>
    Total elapsed time across all four gates: ~90 minutes, of which waiting on model tokens takes under 20 —
    <strong>that ratio is the whole secret of 4D: spend most of your budget drawing boundaries, sharpening specs, and verifying outputs rather than chatting back and forth.</strong>
  </p>
</section>
<h3>4. Table 3 · Vendor-Neutral Self-Check</h3>
<p>
  Right after finishing <strong>any</strong> vendor course (not just the 22 listed here), take 10 minutes to run through these 8 questions.
  Score 1 point for each one you can answer with concrete evidence, 0 if you have to hand-wave. <strong>Scores don't grade the course — they pinpoint your own blind spots.</strong>
</p>
<table class="tbl small">
  <thead><tr><th>#</th><th>Question to ask yourself</th><th>What a real "Pass" looks like</th><th>What a "0" warns you about</th><th>Modules</th></tr></thead>
  <tbody>
    <tr>
      <td>1</td>
      <td>Did I learn a <strong>capability</strong> or just <strong>buttons</strong>?</td>
      <td>You can describe the mechanism in one UI-free sentence: exact inputs, transformation, and outputs</td>
      <td>You memorized click paths that will break on the next UI refresh</td>
      <td>25</td>
    </tr>
    <tr>
      <td>2</td>
      <td>If I switch model providers tomorrow, can I still run this?</td>
      <td>You ran a cross-model check and logged a concrete <strong>transfer rate</strong> (share of tasks passing unchanged)</td>
      <td>Your workflow leans on hidden vendor quirks; transfer below 0.6 means rewrite the spec</td>
      <td>09, Sec. 6</td>
    </tr>
    <tr>
      <td>3</td>
      <td>What is this feature called in <strong>open standards or papers</strong>?</td>
      <td>You know the neutral technical name and lineage (e.g., tool calling, RAG, context window, prompt caching)</td>
      <td>You mistook a marketing brand name for a fundamental CS concept</td>
      <td>App. A</td>
    </tr>
    <tr>
      <td>4</td>
      <td>Where does my data <strong>actually flow</strong> — who sees it and for how long?</td>
      <td>You maintain a three-tier data rule: public OK / scrubbed OK / strictly local</td>
      <td>You risk leaking private user, student, or unreleased dataset records</td>
      <td>20, 24, App. D</td>
    </tr>
    <tr>
      <td>5</td>
      <td>What is the underlying unit-cost model?</td>
      <td>You know the billing unit (per million tokens / per seat / per GPU-hour) and ballpark monthly spend</td>
      <td>You can't tell whether an automation saves money or burns a hole in your budget</td>
      <td>23, 08</td>
    </tr>
    <tr>
      <td>6</td>
      <td>When an output goes wrong, which layer broke?</td>
      <td>You isolate faults layer by layer: input → prompt spec → tool output → model reasoning → source data, with logs at each hop</td>
      <td>All you can do when things break is hit "Regenerate" and pray</td>
      <td>08, 19</td>
    </tr>
    <tr>
      <td>7</td>
      <td>Can I prove it helped using <strong>reproducible methods</strong>?</td>
      <td>You have a baseline, leak-free split, mean ± std, and a p-value (or an honest "not statistically significant")</td>
      <td>"It feels way better" is still just an unverified hunch</td>
      <td>09</td>
    </tr>
    <tr>
      <td>8</td>
      <td>If this service shut down tomorrow, what durable assets remain on my disk?</td>
      <td>Clean datasets, evaluation scripts, Neutral Markdown specs, test suites, and lab ledgers stay 100% yours</td>
      <td>Your workflow was rented rather than owned</td>
      <td>29, 23</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>How to read your score</strong>: 8/8 = you genuinely turned vendor training into durable personal engineering skill;
  5–7 = halfway neutral (most people miss #2, #3, and #8);
  4 or below = right now you only know how to operate one app — review Group 3 (13–16) and run Section 6's experiment before taking more courses.
</p>
<p>
  <strong>Quick example</strong>: a student finishes two courses, scores 5/8, and blanks on #3 (neutral terminology) and #8 (exit portability).
  The fix isn't watching a third video course — it takes two focused hours: 40 minutes looking up vendor-neutral terms in Appendix A,
  followed by 60 minutes running Section 6's cross-model transfer test and logging the transfer ratio. Both gaps now have hard evidence.
</p>

<h3>5. Table 4 · Minimal 3-Course Tracks by Role</h3>
<p>
  There are 22 courses in the directory, and nobody needs all 22. <strong>Every hour spent in a course should buy a concrete artifact inside your repo, portfolio, or classroom</strong> —
  otherwise it's just tech entertainment. Pick the track matching your role below: 3 courses max, paired directly with one hands-on lab from this course.
</p>
<table class="tbl small">
  <thead><tr><th>Your role</th><th>Take these 3 in order</th><th>Safe to skip for now</th><th>Pair with this course lab</th><th>Tangible 30-day deliverable</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>Student building an independent research project</strong></td>
      <td>13 (4D foundations) → 14 (Capabilities &amp; limits) → 17 (Fluency for students)</td>
      <td>05–12 developer cloud plumbing; 20–21 K-12 teacher tracks</td>
      <td>Appendix B · <strong>E7</strong> (grouped CV + permutation test)</td>
      <td>One-page defensible eval report: Level-0 baseline, grouped CV RMSE ± std, p-value, plus an explicit AI-diligence footnote</td>
    </tr>
    <tr>
      <td><strong>Developer shipping software</strong></td>
      <td>03 or 04 (Coding agent workflow) → 09 (MCP intro) → 15 (Fluency for builders)</td>
      <td>17–22 role/educator tracks; 01 chat tour</td>
      <td><strong>E8</strong> (quantization &amp; serving cost benchmark) + Section 6's pre-ship check</td>
      <td>A clean repo: one-command README repro, <code>tests/</code> catching bad agent edits, and a minimal local read-only MCP server</td>
    </tr>
    <tr>
      <td><strong>Team lead or educator</strong></td>
      <td>13 (4D) → 19 or 20 (Educator track) → 22 (Teaching AI fluency)</td>
      <td>05–12 cloud-specific courses unrelated to your stack; 07 Platform 101</td>
      <td>Section 6's 30-minute paired check — <strong>have trainees run it themselves</strong></td>
      <td>One-page usage &amp; data-red-line policy + a hands-on workshop graded by verifiable artifacts</td>
    </tr>
  </tbody>
</table>
<h4>5.1 An executable 4-week schedule (Student research track example)</h4>
<table class="tbl small">
  <thead><tr><th>Week</th><th>Focus</th><th>Hours</th><th>End-of-week artifact</th></tr></thead>
  <tbody>
    <tr><td>1</td><td>Module 09 of this course + Course 13</td><td>6–8 hr</td><td>4D division-of-labor sheet + honest note on which D you usually skip</td></tr>
    <tr><td>2</td><td>Module 01 of this course + Course 14</td><td>4–6 hr</td><td>One-page "automate / verify / off-limits" task matrix with 1 concrete example each</td></tr>
    <tr><td>3</td><td>First full pass through Appendix B · E7</td><td>6 hr</td><td>Level-0 baseline + artist-grouped 5-fold CV table with every fold's score</td></tr>
    <tr><td>4</td><td>Course 17 + E7 pass 2 + Section 6 transfer check</td><td>6 hr</td><td>Locked eval report reporting p-value, effect size, and cross-model transfer rate</td></tr>
  </tbody>
</table>
<p>
  Four weeks, ~24 hours total. Contrast that with binging all 22 courses start to finish:
  Course 13 alone lists 4 hours, and stacking the rest easily burns 40+ hours while leaving you with zero auditable output beyond "watched."
  <strong>A good learning path isn't measured by courses completed — it is measured by shipping one inspectable artifact every single week.</strong>
</p>

<h3>6. 30-Minute Minimal Paired Experiment: Zero Vendor Lock-In</h3>
<section class="blk blk-lab">
  <h4><span class="ic">🧪</span>Hands-on: Use Module 09's toolkit to test "did my specs actually get better?"</h4>
  <p>
    Goal: pick <strong>any chat model you like</strong> (cloud or local open-weight),
    run two prompt versions across the same small set of tasks, and score them blind. Zero proprietary features required —
    all you need is <strong>two outputs side by side and a coin</strong>.
  </p>
  <p><strong>Setup</strong>: pick a small concrete practice task (say, "draft 3 blind-listening checklist rules for an 8-second audio crossfade," swapping in real tasks from your own domain),
    holding the input passage fixed. Fill in the two templates below:</p>
  <pre><code><span class="cm"># v1: One-line prompt (low description quality)</span>
  Process [input] for [task] and make it as good as possible.

<span class="cm"># v2: Verifiable spec (high description quality)</span>
  Task: [task]
  Input: [input]
  Output format: 3 numbered items (1-3), at most 20 words each
  Pass criteria: every item must cite a concrete timestamp window; ban vague filler like "listen carefully to audio quality"
  Counterexamples: no generic platitudes, no repeating the same check twice
  When info is missing: stop and ask me — never guess</code></pre>
  <p><strong>Minute-by-minute schedule (30 minutes)</strong>:</p>
  <ol>
    <li><strong>0–5 min</strong>: Write down 3 binary pass/fail rules and 3 scoring dimensions (recommended: correctness / completeness / auditability).</li>
    <li><strong>5–12 min</strong>: Using the exact same model and input across several test items, run v1 then v2 (in a <strong>fresh chat session</strong> each time so v1 never leaks into v2's context).</li>
    <li><strong>12–20 min</strong>: Blind and <strong>randomize</strong> A/B order per item (flip a coin to label A vs. B), score 0/1 on your rubric, and tally wins.</li>
    <li><strong>20–27 min</strong>: Compute the three numbers in the table below.</li>
    <li><strong>27–30 min</strong>: Log a dated three-line verdict in your experiment ledger.</li>
  </ol>
  <p><strong>Three numbers to compute and log</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>#</th><th>Metric</th><th>How to compute it</th><th>How to interpret it</th></tr></thead>
    <tbody>
      <tr>
        <td>1</td>
        <td>Effective comparisons &amp; win split</td>
        <td>Per comparison: v2 win = +1, v1 win = −1, tie = 0; drop ties to get \(n_{\text{eff}}\) and v2 win count \(k\)</td>
        <td>Whenever \(n_{\text{eff}}\) is under 5, treat results purely as a rough hunch</td>
      </tr>
      <tr>
        <td>2</td>
        <td>Exact sign-test p-value</td>
        <td>Two-sided binomial tail probability of seeing \(k\) or more wins (or losses) under a 50/50 coin flip</td>
        <td>At \(n_{\text{eff}}=7\), \(k=6\) gives \(p = 0.125\) — <strong>not significant</strong>; sample is still too small to brag</td>
      </tr>
      <tr>
        <td>3</td>
        <td>Cross-model transfer rate</td>
        <td>Paste your exact v2 spec unchanged into <strong>a second model</strong> (another provider or local open-weight LLM): tasks passing all checks ÷ total tasks</td>
        <td>Below 0.6 warns that your prompt relies on one model's quirks — tighten the spec</td>
      </tr>
    </tbody>
  </table>
  <p>Compute the exact sign test in five lines of Python (plug your own <code>n_eff</code> and <code>k</code> in):</p>
  <pre><code><span class="cm"># [Line-by-line breakdown] Paired Sign Test exact two-sided binomial p-value</span>
from math import comb
<span class="cm"># 1. Effective non-tied paired comparisons n_eff</span>
n_eff = 7
<span class="cm"># 2. Observed wins k for the structured v2 spec</span>
k = 6
<span class="cm"># 3. Two-sided p-value: 2 * sum_{i=k}^{n} C(n, i) * (0.5)^n (use majority side for k; if k&lt;n/2 swap in n-k first so p never exceeds 1)</span>
p = 2 * sum(comb(n_eff, i) for i in range(k, n_eff + 1)) / (2 ** n_eff)
print(f"Two-sided sign-test p-value = {round(p, 3):.3f}")  <span class="cm"># Test statistical significance at alpha=0.05</span></code></pre>
  <p><strong>Sample ledger entry (copy straight into your lab log)</strong>:</p>
  <table class="tbl small">
    <thead><tr><th>Date</th><th>Task</th><th>n_eff</th><th>v2 wins k</th><th>p-value</th><th>Transfer rate</th><th>One-sentence verdict</th></tr></thead>
    <tbody>
      <tr><td>2026-10-05</td><td>Crossfade listening checklist</td><td>7</td><td>6</td><td>0.125</td><td>3/6 = 0.50</td><td>Structured spec trends better, but 7 non-tied pairs cannot reject noise yet, and 0.50 transfer (&lt; 0.6) shows hidden prompt assumptions — rewrite spec and scale to 20+ items</td></tr>
    </tbody>
  </table>
  <p>
    <strong>Why this tiny lab punches way above its weight</strong>: in 30 minutes it turns "I finished an online course" into three numbers anyone can audit.
    And it stays <strong>100% independent of any vendor UI</strong> — swap models, swap courses, or come back three years from now, and this exact protocol still works.
    That is transferable AI fluency in action.
  </p>
</section>

<h3>7. Judging ROI on Real Projects Later: Crossfade Case Study</h3>
<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Verdict: Skip 19 of the 22 — on a research/portfolio project like crossfade, just 3 earn their keep</h4>
  <p>
    On a domain modelling + portfolio writeup project like audio crossfading, your real bottlenecks are never "which chat button do I press?" —
    they are <strong>statistical credibility of your evaluation</strong> and <strong>keeping raw dataset files strictly local</strong>. Filter all 22 courses against those two bars:
  </p>
  <table class="tbl small">
    <thead><tr><th>Course</th><th>Value for a crossfade-style project</th><th>When to take it</th><th>Artifact produced</th></tr></thead>
    <tbody>
      <tr>
        <td><strong>13</strong> AI Fluency (4D)</td>
        <td><strong>High</strong>. Gives clean vocabulary for boundaries and human sign-off that strengthens Module 29 defense/portfolio narratives</td>
        <td>Right now, alongside Module 09</td>
        <td>4D division sheet + AI-diligence disclosure line</td>
      </tr>
      <tr>
        <td><strong>09 / 10</strong> MCP Intro &amp; Advanced</td>
        <td><strong>High</strong>. Exposing local artist/track metadata via a read-only local MCP server keeps raw audio off third-party clouds while using an open spec</td>
        <td>Right after Modules 19–20</td>
        <td>Minimal read-only local MCP server + permission list</td>
      </tr>
      <tr>
        <td><strong>14</strong> Capabilities &amp; Limitations</td>
        <td><strong>Medium-high</strong>. Sharpens your justification for which research judgments were never delegated — a favorite reviewer question</td>
        <td>Two weeks before drafting final report</td>
        <td>One-page "automate / verify / off-limits" table</td>
      </tr>
      <tr>
        <td>01–04, 16–22</td>
        <td><strong>Low</strong> (unless teaching or leading a team later). Product tours and org templates add zero statistical credibility to your study</td>
        <td>Defer until an actual role requires them</td>
        <td>—</td>
      </tr>
    </tbody>
  </table>
  <p>
    <strong>ROI check</strong>: those three picks take roughly half a day to a day total,
    buying you a tighter defense narrative and clean local-only tool wiring —
    an easy win for any serious project or application portfolio.
  </p>
  <p>
    <strong>Tight on time with only 10 hours left? Prioritize strictly in this order</strong>:
    finish Module 09's Lab E7 first (6 hours), then take Course 13 (~4 hours).
    <strong>Build your verification gate before adding power tools</strong> — reverse that order and you just generate indefensible numbers faster.
  </p>
  <p>
    One plain reminder: <strong>nobody grading a research or engineering portfolio cares whether you mastered one vendor's chat UI</strong>;
    they care how rigorously you proved your claims.
  </p>
</section>

<h3>8. Table 5 · Course Product Terms ↔ Neutral Concepts ↔ Open / Self-Hosted Alternatives</h3>
<p>
  Think of Table 5 as this appendix's translation layer. Vendor courses naturally teach through product names,
  which gets awkward fast when writing neutral papers, collaborating across stacks, or switching providers. Translate every feature into its general concept first, then note its open alternative:
</p>
<table class="tbl small">
  <thead><tr><th>Phrase in vendor courses</th><th>Vendor-neutral concept (use this in reports)</th><th>Open standard / Open-source equivalent</th><th>Modules</th></tr></thead>
  <tbody>
    <tr>
      <td>MCP tools / connectors</td>
      <td>Exposing external data &amp; actions behind a uniform schema so the model requests calls on demand</td>
      <td><strong>MCP itself is an open protocol with a public spec</strong>; alongside standard JSON-Schema tool/function calling across open servers</td>
      <td>19, 18</td>
    </tr>
    <tr>
      <td>Coding agent read-edit-test loop</td>
      <td>Tool-augmented coding agent iterating across file reads, patches, test runs, and git diffs</td>
      <td>Open-source coding agents (Aider, OpenHands, Cline, etc.) or a custom 30-line tool-call loop</td>
      <td>25, 29</td>
    </tr>
    <tr>
      <td>Agent Skills / skill libraries</td>
      <td>Packaging recurring task schemas, rules, and examples into versioned reusable specs</td>
      <td>Version-controlled Markdown/YAML prompt &amp; schema templates in git — 100% framework-agnostic</td>
      <td>19</td>
    </tr>
    <tr>
      <td>Subagents / parallel workers</td>
      <td>Task decomposition + isolated per-worker context windows + structured result aggregation</td>
      <td>Open orchestration graphs (e.g., LangGraph) or plain parallel async API calls merged by a deterministic script</td>
      <td>19, 25</td>
    </tr>
    <tr>
      <td>Models on Bedrock / Vertex AI</td>
      <td>Managed cloud inference: cloud host owns IAM/VPC/billing wrapper while model lab supplies weights</td>
      <td>Self-hosted open-weight serving via vLLM, SGLang, TGI, or llama.cpp on your own GPUs</td>
      <td>10, 23</td>
    </tr>
    <tr>
      <td>Project context / memory toggles</td>
      <td>Explicit context-window assembly and retrieval-augmented generation (RAG)</td>
      <td>Your own transparent BM25 / vector index (FAISS, etc.) + explicit prompt assembly with zero black-box memory state</td>
      <td>18</td>
    </tr>
    <tr>
      <td>Usage tiers, rate limits &amp; plans</td>
      <td>Throughput quotas, token-bucket rate limiting, unit token pricing, and fallback routing</td>
      <td>Self-hosted request queues, concurrency caps, and explicit cost-per-million-token accounting</td>
      <td>23, 24</td>
    </tr>
  </tbody>
</table>
<p>
  Rule of thumb: every time you catch yourself saying "I learned Feature X," find its row above
  and restate what it does using <strong>the middle column</strong>. <strong>Once you can explain it without naming a product, you actually own the concept.</strong>
</p>

<h3>9. Nature, Boundaries, and Real Proof of Fluency</h3>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Six reminders worth pinning to page one of your notes</h4>
  <ol>
    <li><strong>Free does not mean vendor-neutral.</strong> First-party courses exist to onboard users onto a platform,
      so screenshots, defaults, and workflows naturally favor their own stack. Extract the concepts, then filter through Section 4's checklist.</li>
    <li><strong>Content updates over time.</strong> Titles, module counts, and hours shift without notice — <strong>always defer to the live course page</strong>.
      Our catalog snapshot was verified on <strong>2026-10-05</strong>; avoid quoting second-hand course stats without dates.</li>
    <li><strong>Some lessons require account sign-in</strong> or active API/product access for interactive sandboxes.
      Even without an account, syllabi and conceptual frameworks transfer cleanly to local open-weight models.</li>
    <li><strong>Completion badges do not prove skill.</strong> A badge proves you clicked through a syllabus;
      it never proves you can deliver a verified result <strong>outside that course's product UI</strong>.</li>
    <li><strong>Vendor authors disclosed their AI usage — so should you.</strong>
      Course 13 carries a public AI diligence statement crediting LLM assistance during course creation.
      Match that professionalism in every report you ship: one clear line stating what AI drafted vs. what you verified.</li>
    <li><strong>Never treat finishing a course as the finish line.</strong> The real output of any course is <strong>the experiment you run next</strong>,
      not another line under "Certifications" on a resume.</li>
  </ol>
</section>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>So what actually proves AI fluency? Three artifacts — accept no substitutes</h4>
  <table class="tbl small">
    <thead><tr><th>Proof artifact</th><th>What it looks like on disk</th><th>Why it beats a completion badge</th></tr></thead>
    <tbody>
      <tr>
        <td><strong>Reproducible repo</strong></td>
        <td>Clean repository whose README runs end to end in one command, with <code>tests/</code> blocking broken commits</td>
        <td>Anyone can run and verify it in two minutes; a badge is just a PNG</td>
      </tr>
      <tr>
        <td><strong>Experiment ledger</strong></td>
        <td>Date + exact command + raw numbers + status ("claimed in docs" vs. "reproduced by me")</td>
        <td>Documents real engineering process, which is vastly harder to fake than watching videos</td>
      </tr>
      <tr>
        <td><strong>Cross-model transfer log</strong></td>
        <td>Pass/fail results and transfer rate when running your exact spec on a second provider or open-weight model</td>
        <td>Proves directly that you mastered task specification rather than one vendor's UI</td>
      </tr>
    </tbody>
  </table>
  <p>
    Put all three together and you simply have Section 6's 30-minute experiment scaled into a daily engineering habit.
    Next time a reviewer asks "how much of this did you actually understand vs. the AI?",
    you won't point to a course badge — you'll hand over a dated ledger and a reproducible test script.
  </p>
</section>

<h3>10. Self-test · 5 Questions</h3>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">You practiced a workflow smoothly inside one vendor's official course, yet switching to another model family leaves you unable to reproduce the task. What is the real gap to fix?</p>
  <ul class="opts">
    <li>Take an advanced course from that same first vendor to learn even more product features</li>
    <li data-ok>Decouple capability from UI: rewrite the task as a neutral, verifiable spec (inputs, schema, pass bar, bans) and measure its transfer rate on a second model</li>
    <li>Conclude the second model is broken and lock your project permanently to vendor #1</li>
    <li>Memorize the first product's menu layout more carefully</li>
  </ul>
  <p class="why">
    Failing the moment you switch models proves you learned UI choreography rather than task specification. Writing model-agnostic specs with explicit inputs, output schemas, pass criteria, and counterexamples —
    then testing transfer rate (&ge; 0.6 target) on a second model — is exact proof of portable skill (Section 4 #2 and Section 6).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Which statement accurately describes the Model Context Protocol (MCP) covered in Courses 09 and 10?</p>
  <ul class="opts">
    <li>It is a closed proprietary plugin API locked exclusively to one vendor's chat client</li>
    <li data-ok>It is an open protocol with a public specification for exposing external data/tools uniformly, distinct from RAG and usable across ecosystems</li>
    <li>It is just a rebranded marketing name for standard vector-database RAG</li>
    <li>It works only over public cloud endpoints and can never wrap local files</li>
  </ul>
  <p class="why">
    MCP is an open protocol with a public specification — the exact reason Section 7 recommends investing time in it:
    a minimal local read-only MCP server you build today stays portable across clients and models.
    It standardizes how tools and context sources expose schemas, whereas RAG retrieves text chunks and model-level function calling governs token generation.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">Inside Course 13's 4D framework, <strong>Discernment</strong> maps most directly to which practice in this course?</p>
  <ul class="opts">
    <li>Writing crisp formatting instructions so the model knows what file to output</li>
    <li>Deciding upfront which private audio files never leave local disk</li>
    <li data-ok>Verifying outputs with Module 09's protocol: Level-0 baseline, leak-free grouped splits, noise-floor SE check, and permutation testing</li>
    <li>Adding an authorship and AI-assistance disclosure line at the bottom of the report</li>
  </ul>
  <p class="why">
    Discernment means refusing to grade outputs by "reads convincingly": at \(N=250\) with \(\mathrm{SE}\approx0.12\) s
    and a ~0.24 s detection threshold, tiny sub-SE shifts cannot be claimed as real wins without statistical verification.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">You have a 24-hour budget over four weeks, whereas watching all 22 courses start to finish takes 40+ hours. Following this appendix's advice, what should you do?</p>
  <ul class="opts">
    <li>Cram an extra 2 hours every night to finish all 22 videos — breadth of completion badges comes first</li>
    <li data-ok>Take Course 13 (~4 hr) + run Section 6's 30-minute paired experiment to log three auditable numbers, and spend the remaining ~19 hours building and verifying your own project</li>
    <li>Skim the first 10 minutes of all 22 courses so you can say you touched every topic</li>
    <li>Spend all 24 hours watching courses now and postpone your own project to next semester</li>
  </ul>
  <p class="why">
    Burning 40 hours on passive courses crowds out actual verification work. Section 6 produces three inspectable numbers
    (win split / two-sided sign-test p-value / cross-model transfer rate), while Course 13 gives you the 4D framework;
    twenty-two completion badges with zero reproducible repo or ledger carry zero weight in a real review.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">During a project review, a candidate presents: a git commit timeline, a runnable repo, an AI disclosure note, and a transfer-test log showing a 0.20 cross-model transfer rate. Under our rubric, what is the right assessment?</p>
  <ul class="opts">
    <li>Full pass — 0.20 just proves the second model was weak, so stick to model #1</li>
    <li>Ignore the transfer log; course completion badges and logged hours are enough</li>
    <li data-ok>The runnable repo, dated ledger commands, and transfer log are the right three proof types — AND that 0.20 (&lt; 0.6) exposes a prompt/spec overly coupled to one model that needs rewriting before claiming portable fluency</li>
    <li>More documents automatically mean higher credibility — no need to inspect individual numbers</li>
  </ul>
  <p class="why">
    Only three artifacts are directly verifiable on the spot: a one-command runnable repo, a dated command/metric ledger, and a cross-model transfer log.
    A 0.20 transfer rate sits well below our 0.6 bar, pointing straight to hidden vendor-specific assumptions inside the prompt spec rather than "bad luck."
    Badges measure attendance, and pile size never substitutes for passing your own numbers.
  </p>
</div>
`

});
