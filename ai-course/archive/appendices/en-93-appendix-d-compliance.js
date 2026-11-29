/* content-en/93-appendix-d-compliance.js — Appendix D: Compliance and risk */

COURSE.registerEn({

  id: "appD",

  title: "Appendix D · Compliance",

  tags: ["Appendix", "Risk", "Compliance"],

  body: String.raw`
<p class="lead">
  The dozen-plus modules before this were about <strong>how to use resources to the full</strong>; this appendix is about <strong>not using them up</strong>.
  The two are different in kind: efficiency can be optimized slowly, but compliance usually gives you one chance —
  one publicly exposed endpoint, one token pasted into a public repo, one finding of academic misconduct, and the cost is usually irreversible.
  Every item below is written in three tiers: "you can / you cannot / how to do it safely."
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Read this first: this is experience, not terms of service</h4>
  <p>
    This appendix is a <strong>summary of experience</strong> from engineering practice and conversation, meant to build judgment intuition. It is <strong>not legal advice</strong>,
    nor a verbatim copy of any platform's rules. Terms change, enforcement changes, and regional laws change.
    For any decision involving payment, account exposure, data uploads, or providing a service to others, open the <strong>latest</strong>
    terms of service and usage policies of the relevant platform and check them item by item before you act, and record the check date in your lab log.
  </p>
</section>

<h3>1. One ruler: three questions</h3>
<p>When you hit a moment of "is this use okay?", write down three things before asking anyone — it is faster:</p>
<ol>
  <li><strong>Who is the traffic for?</strong> Only you → your own internal automation → partners and team → the unspecified public. The further right, the riskier.</li>
  <li><strong>Whose account is it?</strong> Your personal subscription, or an organizational account. If a personal account is judged in violation, you bear the loss alone.</li>
  <li><strong>Where does the output go?</strong> Your own project's product, someone else's product, or used to <strong>train another model</strong>. The last one is a completely different matter.</li>
</ol>
<div class="flow">
  <div class="nd hi">You yourself</div><div class="ar">→</div>
  <div class="nd">Your internal automation</div><div class="ar">→</div>
  <div class="nd">Others using your credentials</div><div class="ar">→</div>
  <div class="nd">Unspecified public / resale</div><div class="ar">⇢</div>
  <div class="nd">Ban and liability</div>
</div>
<p>
  This line has the same shape on almost every platform: <strong>a personal subscription is priced on the premise of "one person using a human-machine interface"</strong>.
  Once you turn it into "one machine calling the model for many unspecified people," you have gone from user to service provider,
  and a service provider signs a different contract (usage-based billing, with compliance obligations attached).
</p>

<h3>2. The boundary of subscription quotas: personal use vs providing a service</h3>
<p>
  First, what you can do: <strong>using a personal subscription for personal coding and internal automation is the most common and most stable pattern on record.</strong>
  You write code, debug, do code reviews, batch-organize your own documents, analyze your own data in a notebook —
  all of that fits the frame of "one person using a tool to finish their own work."
  A different class of behavior triggers bans: <strong>connecting personal-subscription quota to public-facing production traffic</strong>,
  such as offering an API service, acting as a website or app backend, calling on behalf of third parties, reselling quota or topping up accounts for others.
</p>
<table class="tbl small">
  <thead><tr><th>Scenario</th><th>Actual caller</th><th>Judgment</th><th>Risk</th></tr></thead>
  <tbody>
    <tr><td>Writing code, refactoring, generating tests in your local IDE</td><td>You yourself</td><td>Personal use, common practice</td><td>Low</td></tr>
    <tr><td>CI in a private repo auto-reviews PRs and generates changelogs</td><td>Your internal automation</td><td>Internal automation, common practice</td><td>Low</td></tr>
    <tr><td>Local script batch-organizing notes, renaming files, generating weekly reports</td><td>Your internal automation</td><td>Internal automation, common practice</td><td>Low</td></tr>
    <tr><td>Your own data analysis in Colab / a notebook</td><td>You yourself</td><td>Personal use, common practice</td><td>Low</td></tr>
    <tr><td>A shared bot for classmates that anyone can join and ask questions</td><td>Third parties</td><td>Already over the line: you are providing a model service to others</td><td>Medium–high</td></tr>
    <tr><td>Website / app backend, anonymous visitors call it</td><td>Unspecified public</td><td>Over the line: personal quota carrying public traffic</td><td>High</td></tr>
    <tr><td>Packaging quota and selling it as an API, reselling, topping up others</td><td>Customers</td><td>Over the line: commercial resale</td><td>Extremely high</td></tr>
    <tr><td>Using model outputs in bulk to generate data and train your own model</td><td>Your training pipeline</td><td>Over the line: distillation, with separate legal risk</td><td>Extremely high</td></tr>
  </tbody>
</table>
<p>There are three criteria; ask yourself in order:</p>
<ol>
  <li><strong>Is the traffic aimed at the unspecified public?</strong> There is no middle ground between "anyone can use it" and "only I can use it."</li>
  <li><strong>Is it commercial resale, or providing a model service to others?</strong> Being free still counts: you consume the platform's marginal cost in exchange for your own reputation or traffic.</li>
  <li><strong>Is it related to model distillation?</strong> Using outputs to train a competing model is separately prohibited in almost all mainstream terms, and platforms specifically detect it.</li>
</ol>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>What the platform sees</h4>
  <p>
    The platform judges "are you a service provider" not by your self-declaration but by <strong>credential and traffic patterns</strong>:
    the same credential with concurrent requests from many different endpoints and geographies in a short window, a flat 7×24 call curve, machine-like fixed intervals —
    these features are far from "one person writing code in an IDE during the day."
    In other words, <strong>"I didn't charge anyone" is not a defence</strong>: the criterion is the shape of usage, not whether there was revenue.
  </p>
</section>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Check the official documents yourself</h4>
  <p>
    The table above is experience from the record; the final authority is <strong>each platform's latest terms of service</strong>. Check at least these places:
  </p>
  <ul>
    <li><a href="https://openai.com/policies/terms-of-use" target="_blank" rel="noopener">OpenAI Terms of Use</a> and
        <a href="https://openai.com/policies/usage-policies" target="_blank" rel="noopener">Usage Policies</a></li>
    <li><a href="https://www.anthropic.com/legal/consumer-terms" target="_blank" rel="noopener">Anthropic Consumer Terms</a> and
        <a href="https://www.anthropic.com/legal/aup" target="_blank" rel="noopener">Usage Policy</a></li>
    <li><a href="https://policies.google.com/terms" target="_blank" rel="noopener">Google Terms of Service</a> and
        <a href="https://policies.google.com/terms/generative-ai/use-policy" target="_blank" rel="noopener">Generative AI Prohibited Use Policy</a></li>
  </ul>
  <p>When reading, look for three kinds of words: <em>resell</em>, <em>automated access</em>, and <em>competing model</em>.</p>
</section>

<h3>3. Datacenter IPs: why your exit can make you guilty by association</h3>
<p>
  Many automation setups start on cloud hosts: AWS, Hetzner, DigitalOcean, Vultr. Their IP ranges share one feature —
  <strong>they are heavily occupied by proxy-resale services and distillation-scraping scripts</strong>. As a result these ranges get an overall low score in platform abuse detection.
  The reason you get blocked is often not "you did something wrong" but <strong>you share the same network fingerprint as abusers</strong>:
  the same <span class="t" data-tterm="ASN" data-d="Autonomous System Number. The same ASN usually corresponds to one operator or cloud vendor, so it can identify what kind of entity an IP belongs to.">ASN</span>, neighboring IPs, similar request cadence.
</p>
<div class="flow">
  <div class="nd hi">Your request</div><div class="ar">→</div>
  <div class="nd">Exit IP ownership (cloud vendor ASN)</div><div class="ar">→</div>
  <div class="nd">Clustered with proxy / scraping traffic</div><div class="ar">→</div>
  <div class="nd">Score drop: 403 / 429 / CAPTCHA</div>
</div>
<p>
  This is a classic <strong>negative externality</strong>: however clean your own behavior, you cannot fully shake off the association.
  Dropping concurrency from 8 to 2 and lengthening intervals usually only slows it — because the downgrade happens at the <strong>network layer</strong>, not in your request parameters.
</p>
<p>
  A <span class="t" data-tterm="Residential IP gateway" data-d="A gateway that routes requests out through addresses assigned by real ISPs to home broadband, so the exit IP looks like a residential network rather than a cloud datacenter.">residential IP gateway</span>
  changes the <strong>ownership type</strong> of the exit IP, lowering the chance of "guilt by association" with abusers in the same range.
  It is not an invisibility cloak: account identity, device fingerprint, and behavior patterns are still cross-checked.
  What usually decides the outcome is <strong>consistency between account and exit</strong>, not how clean the exit itself is.
</p>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Multi-country concurrent authentication: the easiest to misjudge</h4>
  <p>
    One account completing authentication concurrently from multiple countries and IPs in a short window is the most typical <strong>account-compromise signature</strong>
    in risk control (one person cannot be on three continents at once). Typical consequences: forced re-authentication, sessions revoked, quota temporarily frozen, manual appeal required.
    If your automation happens to sit on machines in several regions, have them <strong>all go through one fixed exit</strong> before accessing the service,
    rather than completing authentication separately in each region.
  </p>
</section>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>How to do it safely</h4>
  <ul>
    <li><strong>One account maps to one clear geographic location and exit.</strong> When you genuinely need to change regions, first log in normally once and see whether verification is triggered.</li>
    <li><strong>Keep the exit fixed; do not change IP on every request.</strong> Random rotation looks more like abuse than a fixed exit, and is harder to explain when something goes wrong.</li>
    <li><strong>Spread requests out</strong>, avoiding machine-like curves such as "batch on the hour."</li>
    <li>Give automation its own device and browser profile, isolated from daily use, so problems can be located and contained immediately.</li>
    <li>When you see 403 / 429 / CAPTCHA, <strong>stop first</strong> and check account–exit consistency; do not "work around" it by rotating accounts —
        that ties several accounts to one suspicious pattern, escalating a false positive into a real violation.</li>
  </ul>
</section>

<h3>4. OAuth sessions and proxies: a token is a password</h3>
<p>
  An <span class="t" data-tterm="OAuth token" data-d="An access credential issued by an OAuth flow, usually a short-lived access token plus a long-lived refresh token. Holding it lets you call APIs as your account without entering the password again.">OAuth token</span>
  is an <strong>account credential</strong> with the security level of a password, and often more dangerous: a leaked password still has a second factor in the way,
  while a leaked refresh token can directly mint fresh access tokens, and <strong>changing your password may not immediately invalidate already-issued tokens</strong>
  — you must explicitly revoke sessions on the platform side.
</p>
<div class="grid2">
  <div class="card">
    <h5>Cannot do</h5>
    <p>Commit tokens to public repos, paste them into chat groups or issues, write them into frontend code, let them appear in screenshots or screen recordings, or put them in auto-synced cloud folders.</p>
  </div>
  <div class="card">
    <h5>Can do</h5>
    <p>Keep them only in environment variables or a system keychain; keep <code>.env.example</code> in the repo; run secret scanning and pre-commit hooks before committing; rotate them regularly.</p>
  </div>
  <div class="card">
    <h5>First thing after a leak</h5>
    <p>Go to the platform and <strong>revoke all sessions</strong>, then change the password and second factor. <em>Reverse that order and the attacker's refresh token may still be valid.</em></p>
  </div>
  <div class="card">
    <h5>Already committed?</h5>
    <p>Deleting the file is not a fix: it is still in history. Rotate the credential, rewrite history and force-push if needed, and assume from the start that it leaked.</p>
  </div>
</div>
<h4>The proxy's network exposure surface</h4>
<p>
  "Use a local proxy to manage quota and auth in one place" is a natural engineering design, but its security depends only on <strong>who can reach it</strong>.
  The right approach is to make the proxy reachable only on a private network: bind it to a
  <span class="t" data-tterm="Tailscale" data-d="A WireGuard-based mesh VPN that forms a private network (tailnet) where only joined devices can reach each other.">Tailscale</span>
  interface address and use tailnet ACLs to limit which devices can access it. <strong>Do not set up public port forwarding</strong>,
  do not bind to <code>0.0.0.0</code>, and do not share the tunnel as a public link.
</p>
<table class="tbl small">
  <thead><tr><th>Practice</th><th>Exposure</th><th>Verdict</th></tr></thead>
  <tbody>
    <tr><td>Proxy listens only on <code>127.0.0.1</code></td><td>Local processes only</td><td>Safest, but single-machine only</td></tr>
    <tr><td>Bind to Tailscale interface + ACL-restricted devices</td><td>Authorized devices inside the tailnet</td><td><strong>Recommended</strong>: usable across devices, unreachable from the public internet</td></tr>
    <tr><td>Port-forward a home machine to the internet</td><td>Every scanner on the internet</td><td>Dangerous: typically discovered within hours</td></tr>
    <tr><td>Public tunnel link (anyone with the URL can use it)</td><td>Everyone who has the link</td><td>Equivalent to giving away your quota</td></tr>
    <tr><td>Hardcode a self-made API key in the proxy</td><td>Depends on how the key is distributed</td><td>Convenient, but introduces a copyable static secret</td></tr>
  </tbody>
</table>
<h4>Authenticating only with network identity: pros and cons</h4>
<p>
  "Only devices in my tailnet can reach the proxy" is a clean model: there is no static secret to copy,
  and revoking access just means removing the device in device management. The cost is that the entire security boundary rests on the network layer:
</p>
<table class="tbl small">
  <thead><tr><th>Dimension</th><th>Network identity auth only</th><th>Plus a self-made API key</th></tr></thead>
  <tbody>
    <tr><td>Credential copyability</td><td>No static secret to copy</td><td>Once leaked, a key can be copied without limit</td></tr>
    <tr><td>Revocation granularity</td><td>Per device, coarse</td><td>Can revoke, rate-limit, and quota per key</td></tr>
    <tr><td>Audit capability</td><td>See "which device," not "which app or who"</td><td>Can bill and audit per caller</td></tr>
    <tr><td>Main failure mode</td><td><strong>A compromised device means the credential leaks with it</strong></td><td>Smaller key exposure, but easy to commit to a repo</td></tr>
    <tr><td>Availability dependency</td><td>Depends on tailnet and control plane being online</td><td>Depends only on the proxy itself</td></tr>
  </tbody>
</table>
<p>
  The engineering compromise is clear: <strong>make the network layer the first gate (default deny), then give each caller its own small-quota key at the application layer</strong>.
  Keep both. That is far more useful than arguing about which one is safer.
</p>
<p>
  Relevant docs:
  <a href="https://tailscale.com/docs/features/access-control/acls" target="_blank" rel="noopener">Tailscale ACLs</a>,
  <a href="https://docs.github.com/en/code-security/secret-scanning/introduction/about-secret-scanning" target="_blank" rel="noopener">GitHub Secret Scanning</a>.
</p>

<h3>5. Data privacy settings: switches to turn off before uploading</h3>
<p>
  Subscription products usually default to using your conversations to improve models, while enterprise and API plans default to not training on them.
  A personal account can move the terms <strong>closer to an enterprise account</strong> through settings:
  one client, for example, once offered a switch like "Improve the model for everyone" under Settings → Data Controls
  (the UI changes at any time — go by what your account's current page actually shows; treat this as an example, not a path to memorize).
  The criterion is UI-independent; all three answers must be found on the official terms page, with the date recorded: <strong>will my conversations be used for training, how long retained, and can I export and delete them</strong>.
  Other platforms place and name the switches differently; you need to find and confirm them yourself in account settings —
  settings are <strong>account-level</strong>, so check each account separately.
</p>
<section class="blk blk-lab">
  <h4><span class="ic">🧪</span>Checklist before training on sensitive data</h4>
  <ol>
    <li><strong>Does the data contain other people's personal information?</strong> Names, voices, contact details, locations, identifiable work excerpts all count.</li>
    <li><strong>Do I have the right to train on it?</strong> At least one of license, informed consent, or institutional review (ethics approval) must be clear.</li>
    <li><strong>Are the relevant switches off?</strong> Screenshot it, or record the setting state and date in the lab log.</li>
    <li><strong>Can it be de-identified first?</strong> Delete metadata you can, downsample what you can, and keep local what you can.</li>
    <li><strong>Can I delete it after uploading?</strong> Find the deletion entry and retention period before deciding to upload.</li>
    <li><strong>Is uploading really necessary?</strong> A small model or local inference is often enough; "it was convenient" is not a reason.</li>
    <li><strong>How do I wind down after the project?</strong> Delete remote copies, caches, and checkpoints, and record the destruction time.</li>
  </ol>
  <p>
    Organizational and personal accounts have different terms: before experimenting on a school or company account, first find out who is responsible for compliance.
  </p>
</section>

<h3>6. Account security: the real risk of multiple accounts</h3>
<p>
  To run tasks in parallel, managing 5 to 10 accounts on one machine is the most "convenient" and most fragile arrangement in this course.
  The risk is not the number itself, but that <strong>they are tied together by the same machine, the same credential cache, and the same network exit</strong>:
</p>
<div class="grid2">
  <div class="card">
    <h5>Credential cache concentration</h5>
    <p>OAuth cache under the same user directory, browser profile, keychain entries: one malicious script, one accidental packaging upload, one sync-drive leak takes all accounts at once.</p>
  </div>
  <div class="card">
    <h5>Device and location consistency</h5>
    <p>Multiple accounts under the same device fingerprint and exit are mutually linkable. Once one account is penalized for crossing a line, the others join the watchlist together.</p>
  </div>
  <div class="card">
    <h5>Sharing and lending</h5>
    <p>Lending an account to a classmate or sharing one subscription violates most terms and puts the other person's behavior on your record — responsibility and risk are not symmetrical.</p>
  </div>
  <div class="card">
    <h5>Relatively safer practice</h5>
    <p>One independent profile and credential store per account; never put multiple accounts' tokens in one sync folder; use a "low-value" account for automation and keep the main account for manual work only.</p>
  </div>
</div>
<h4>After a compromise: order of response</h4>
<ol>
  <li><strong>First revoke all sessions / sign out all devices on the platform side.</strong> This must come before changing the password — already-issued refresh tokens usually are not invalidated by a password change.</li>
  <li><strong>Change the password and rotate the second factor.</strong> Replace old TOTP secrets with a hardware key or passkey, and void old recovery codes.</li>
  <li><strong>Revoke third-party authorizations and other credentials.</strong> Check and rotate OAuth app grants, API keys, deploy keys, and CI secrets one by one.</li>
  <li><strong>Check bills and usage.</strong> Confirm whether the account was used for external service or bulk scraping; freeze payment or downgrade the plan if needed.</li>
  <li><strong>Work outward from the email account.</strong> Attackers usually reset other accounts via email: check forwarding rules, recovery email, and logged-in devices.</li>
  <li><strong>Preserve evidence before appealing.</strong> Organize login logs, IPs, and times into a timeline — far more useful than an emotional description.</li>
  <li><strong>Review the exposure surface.</strong> Clean local credential caches, tighten proxy and ports, and check whether repo history also leaked credentials.</li>
</ol>

<h3>7. Academic integrity: the most dangerous place in application season</h3>
<p>
  There is one rule, and it is easy to remember: <strong>any output used to evaluate "your ability" must be completed by you.</strong>
  In other words, AI may appear in parts where you are not being evaluated (toolchain, language, retrieval),
  and must not appear in parts where you are being evaluated (ideas, derivations, conclusions, written expression).
</p>
<table class="tbl small">
  <thead><tr><th>Behavior</th><th>Judgment</th><th>Reason</th></tr></thead>
  <tbody>
    <tr><td>Using AI to find literature, locate original papers, explain unfamiliar terms</td><td>Legitimate assistance</td><td>Retrieval and learning; judgment stays with you</td></tr>
    <tr><td>Using AI for code scaffolding, debugging errors, refactoring experiment scripts</td><td>Legitimate assistance</td><td>Engineering tool; what is evaluated is experiment design and conclusions</td></tr>
    <tr><td>Using AI to check your own derivation (find counterexamples, check boundary conditions)</td><td>Legitimate assistance</td><td>Like asking someone to poke holes; the derivation is still yours</td></tr>
    <tr><td>Using AI to polish an English paragraph you wrote (without changing technical content)</td><td>Legitimate assistance</td><td>Language service; must not change your judgments or facts</td></tr>
    <tr><td>Having AI write your personal statement or application essays</td><td><strong>Academic misconduct</strong></td><td>The essay itself is what is evaluated, and you sign your name to it</td></tr>
    <tr><td>Submitting STEP / MAT / competition problems solved by AI as your own reasoning</td><td><strong>Academic misconduct</strong></td><td>Under timed assessment and an "independent work" declaration, the process is what is evaluated</td></tr>
    <tr><td>Writing AI-generated experimental data or figures as real measurements</td><td><strong>Academic misconduct (fabrication)</strong></td><td>Data truthfulness is a bottom line, regardless of AI use</td></tr>
    <tr><td>Using AI in an assignment or exam that explicitly forbids it</td><td><strong>Violation</strong></td><td>What is violated is the exam and course rules, not AI itself</td></tr>
    <tr><td>Using generated content without disclosure and presenting it as your conclusion</td><td>Grey area, leaning violation</td><td>The problem is not the tool but the hidden attribution</td></tr>
  </tbody>
</table>
<h4>AI-assistance disclosure: a template you can adapt directly</h4>
<p>
  Many schools and programs do not ban AI but require <strong>disclosure</strong>. The disclosure must be specific enough to be checked — "I used AI assistance" in one sentence says nothing:
</p>
<pre><code>AI assistance disclosure
 Tool and version: &lt;tool / model name&gt;, dates used &lt;YYYY-MM-DD to YYYY-MM-DD&gt;
 Scope of use: only for &lt;literature search / code debugging / language polishing / checking arithmetic in derivations&gt;
 Not used for: &lt;research question, experiment design, data analysis, conclusions, main-text writing&gt; — completed by me independently
 Verifiable records: code repo &lt;URL&gt;, key commits &lt;commit hash&gt;, lab log &lt;relative path&gt;
 Share of generated content: &lt;e.g. about 30% of code generated by the tool, the rest written by me and understood line by line&gt;
 I confirm the above is true and am willing to explain any step of it in an interview.</code></pre>
<h4>How to prove the work is yours</h4>
<p>Interviewers cannot read minds; they only look at evidence. This evidence chain is persuasive in application materials:</p>
<ul>
  <li><strong>Small, frequent, meaningful commits.</strong> Write commit messages that say "why this change," not "update";
      the timeline should line up with your experiment rhythm.</li>
  <li><strong>Keep the failure records too.</strong> Overturned hypotheses, errors, tuning history, abandoned approaches.
      Real research is messy — that is exactly the strongest evidence of authenticity.</li>
  <li><strong>Handwritten derivations and notebooks.</strong> Photos or scans of key formula drafts, matched item by item to the code.</li>
  <li><strong>Mark AI-generated parts separately.</strong> Put them in their own directory or commit; do not mix them into main-branch history as if you wrote them.</li>
  <li><strong>Be able to explain on the spot.</strong> Pick three random lines of code or one formula and you can say why it is written that way and what its boundary conditions are.</li>
</ul>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>A constraint more realistic than any detection tool</h4>
  <p>
    An interview needs only three consecutive "why" questions to tell whether the material is yours. So the rule that really matters is not "will I be caught" but:
    <strong>do not write sentences you cannot explain on the spot, and do not submit conclusions you cannot derive on the spot.</strong>
    This rule also protects you — staying calm under questioning is itself part of being capable.
  </p>
</section>

<h3>8. Data and licensing: whether you can use it matters more than whether it is good</h3>
<p>
  A model's performance ceiling is set by data, and data's <strong>usable scope</strong> is set by its license. Do not reverse the order: check usability first, then quality.
</p>
<table class="tbl small">
  <thead><tr><th>License type</th><th>Core obligation</th><th>What it means for a future crossfade-style project (check this when you start one)</th></tr></thead>
  <tbody>
    <tr><td>Public Domain / CC0</td><td>None</td><td>Most free, but still record the source</td></tr>
    <tr><td>CC-BY</td><td>Attribution</td><td>Paper and README need an attribution section and license list</td></tr>
    <tr><td>CC-BY-SA</td><td>Attribution + share-alike</td><td>Your derived dataset may be required to open under the same terms</td></tr>
    <tr><td>CC-BY-NC</td><td>Attribution + no commercial use</td><td>Cannot be used in commercial products; public release also needs care</td></tr>
    <tr><td>Research-only / application required (DUA)</td><td>Restricted purpose and users</td><td>Usually cannot redistribute, and is unsuitable for public benchmark comparison</td></tr>
    <tr><td>Undeclared (all rights reserved)</td><td>All rights reserved by default</td><td>Cannot train on it and cannot redistribute it</td></tr>
  </tbody>
</table>
<p>A few traps that keep coming up:</p>
<ul>
  <li><strong>"Publicly visible" does not mean "trainable."</strong> Forum posts, GitHub code, and streaming music are all public, but their rights statuses differ.</li>
  <li><strong>Audio and music rights stack.</strong> Composition copyright, performer's rights, and recording producer's rights often belong to different parties, plus collective management organizations;
      that is why audio dataset terms are generally stricter.</li>
  <li><strong>Licenses can differ file by file in a repo.</strong> A repo labelled MIT does not mean every file is MIT.</li>
  <li><strong>Attribution is an obligation, not courtesy.</strong> CC-BY requires you to name the original author, source, and license version.</li>
</ul>
<h4>Dataset contamination: the easiest thing to invalidate</h4>
<p>
  If the training corpus contains test-set samples (or near copies), test scores inflate,
  and <strong>changing random seeds will never fix it</strong> — the problem is not optimization, it is data.
  Check by exact, substring, and near-neighbor (n-gram or embedding) matching between training corpus and test set;
  confirm the benchmark questions themselves were not scraped wholesale into the corpus; and write the deduplication steps you performed into the report.
</p>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Treating public benchmark scores as your own achievement</h4>
  <p>
    Leaderboard scores are jointly affected by contamination, prompt format, number of few-shot examples, evaluation script version, and decoding parameters.
    "I reproduced a score" and "I improved by X on this benchmark" are two completely different claims:
    the first is reproduction, the second requires controlled variables, a fixed evaluation protocol, and statistical testing.
    Writing the first as the second in application materials is the most common exaggeration and the easiest for an interviewer to dismantle.
  </p>
</section>

<h3>9. Research honesty: hallucinated citations and negative results</h3>
<p>
  Language models generate <strong>references that pass every format check but do not exist</strong>: plausible titles, real authors, journal-like venues,
  even fabricated DOIs and page numbers. This is not an occasional glitch but the inevitable result of the mechanism "fluently generate text that looks like a citation."
  So every citation must be <strong>verified item by item</strong>, with this process:
</p>
<ol>
  <li><strong>Every citation must open and be confirmed.</strong> Resolve the DOI to a publisher or arXiv page and check title, authors, year, and venue.</li>
  <li><strong>Prefer the DOI over searching the title.</strong> Hallucinations often give near-variant titles of real papers; searching the title finds a "similar" real paper and you cite the wrong object.</li>
  <li><strong>Confirm you are citing the original, not a second-hand retelling.</strong> Many citation errors come from "citations of citations."</li>
  <li><strong>Never load LLM-generated references straight into your library.</strong> Every DOI in BibTeX must be resolved and verified — skip none.</li>
  <li><strong>Use your manager's import function</strong> (fetch metadata by DOI or arXiv ID) rather than typing or pasting generated entries.</li>
  <li><strong>Final check twice:</strong> every in-text citation has a matching entry and every entry is cited in text; delete decorative citations "left there for looks."</li>
</ol>
<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Record negative results too</h4>
  <p>
    Overturned hypotheses, non-significant tests, and failed replications all belong in logs and reports.
    This is not self-negation but <strong>the most honest estimate of how strong your conclusion is</strong>;
    reporting only significant results directly creates wrong conclusions and is a classic form of research misconduct.
    In practice two things are enough: <strong>write the analysis plan before running the test</strong> (what quantity, what threshold, how grouped),
    and <strong>record every experiment</strong>, including the ones that did not work.
  </p>
  <p>
    Keep the wording restrained too: "the result does not support X" is not "X is proven false," especially with only a few hundred samples.
    Reports should give effect sizes and confidence intervals, not just p-values.
  </p>
</section>

<h3>10. Risk register</h3>
<p>
  Compress everything above into a table you can put on the first page of your project document. The last column is for you to fill in:
  the official source you checked, and the date you checked it.
</p>
<table class="tbl small">
  <thead><tr><th>Risk</th><th>Trigger</th><th>Consequence</th><th>Mitigation</th><th>Official source to verify</th></tr></thead>
  <tbody>
    <tr>
      <td>Subscription quota over the line</td>
      <td>Connecting personal credentials to external use: external API, website backend, calls for third parties</td>
      <td>Account ban, loss of paid fees and quota, automation chain breaks</td>
      <td>Use only locally and for internal automation; use a usage-billed commercial API with separate billing for external services</td>
      <td>Each platform's terms and usage policies (automated access, resale clauses)</td>
    </tr>
    <tr>
      <td>Model distillation</td>
      <td>Bulk-generating data from a subscription model's outputs to train your own model</td>
      <td>Ban, and possible legal dispute (competing-model clauses)</td>
      <td>Do not use subscription outputs as training data; use openly licensed datasets instead</td>
      <td>Terms clause on "developing a competing model from outputs"</td>
    </tr>
    <tr>
      <td>Datacenter IP flagged by risk control</td>
      <td>Multi-account or high-frequency requests from AWS / Hetzner / DigitalOcean ranges</td>
      <td>403 / 429 / CAPTCHA, forced re-auth, temporary ban</td>
      <td>Fix the exit to a trusted residential gateway; one account per exit; spread concurrency</td>
      <td>Platform policies on automated access and abnormal traffic</td>
    </tr>
    <tr>
      <td>Multi-country concurrent authentication</td>
      <td>One account logging in from multiple countries in a short window</td>
      <td>Risk flag, sessions revoked, quota frozen, manual appeal</td>
      <td>One account, one region; log in normally once before changing region and watch for verification</td>
      <td>Account security help pages on abnormal logins and device management</td>
    </tr>
    <tr>
      <td>OAuth token leak</td>
      <td>Token enters a public repo, chat history, screenshot, or frontend code</td>
      <td>Full account takeover, quota burned, linked accounts dragged in</td>
      <td>Store only in env vars or a keychain; scan before commit; revoke all sessions immediately after a leak</td>
      <td>Platform token-revocation flow and credential-management recommendations</td>
    </tr>
    <tr>
      <td>Proxy exposed to the internet</td>
      <td>Port forwarding, binding <code>0.0.0.0</code>, sharing a tunnel as a public link</td>
      <td>Anyone can burn your quota and attribute abusive traffic to your account</td>
      <td>Bind only the tailnet interface and restrict devices with ACLs; disable port mapping and UPnP</td>
      <td>Tailscale ACL and device-management docs</td>
    </tr>
    <tr>
      <td>Training data touches privacy</td>
      <td>Uploading audio or text containing personal information to a cloud service</td>
      <td>Breach of terms, compliance and ethics liability, possible withdrawal of results</td>
      <td>Turn off training switches and keep evidence; de-identify; get consent; keep local where possible</td>
      <td>Platform privacy and retention policies, your institution's ethics review requirements</td>
    </tr>
    <tr>
      <td>Account compromise</td>
      <td>Phishing, malicious extension, password reuse, local credential cache read</td>
      <td>Project and application materials destroyed, identity impersonated, knock-on losses</td>
      <td>Hardware second factor, separate profiles, least privilege; revoke all sessions before changing password</td>
      <td>Platform account recovery and security settings docs</td>
    </tr>
    <tr>
      <td>Dataset license over the line</td>
      <td>Using research-only or NC datasets and producing publicly distributable results</td>
      <td>Forced withdrawal or takedown, legal risk</td>
      <td>Check each dataset's license; write attribution in README; swap data for commercial use</td>
      <td>The dataset page's license text (official Creative Commons text)</td>
    </tr>
    <tr>
      <td>Dataset contamination</td>
      <td>Training corpus contains test samples or original benchmark questions</td>
      <td>Inflated scores, invalid conclusions, questioned integrity</td>
      <td>Dedupe exact / substring / near-neighbor before training; disclose contamination checks in the report</td>
      <td>Benchmark's official notes on splitting and deduplication</td>
    </tr>
    <tr>
      <td>Hallucinated citations</td>
      <td>LLM-generated references loaded into your library without checking</td>
      <td>Accusation of misconduct, credibility collapse</td>
      <td>Open and verify every citation (DOI / publisher page); never bulk-import generated entries</td>
      <td>DOI resolver pages, publisher or arXiv abstract pages</td>
    </tr>
    <tr>
      <td>Academic misconduct (essays / timed problems / data)</td>
      <td>AI writing essays, solving timed problems, generated data reported as measured</td>
      <td>Application cancelled, admission revoked</td>
      <td>Do evaluated parts yourself; use AI only for retrieval, language, and scaffolding; keep logs and commits</td>
      <td>School and exam boards' academic integrity policies, application system's AI statement</td>
    </tr>
    <tr>
      <td>Selective reporting</td>
      <td>Reporting only significant tests and hiding negative results and failed experiments</td>
      <td>Conclusions not reproducible, research misconduct</td>
      <td>Write the analysis plan in advance; record every experiment and failure</td>
      <td>Journal and conference research-integrity policies</td>
    </tr>
  </tbody>
</table>

<h3>11. Self-test: did this line cross the line?</h3>
<div class="quiz">
  <div class="qlabel">Self-test · 1 · Subscription quota</div>
  <p class="q">Of the four uses below, which is closest to "over the line"?</p>
  <ul class="opts">
    <li>Using subscription quota in your local IDE to refactor your own experiment code</li>
    <li>CI in a private repo auto-reviewing your own PRs</li>
    <li data-ok>Connecting subscription credentials to a public web page where any visitor can ask for free</li>
    <li>Using subscription quota to polish your Chinese abstract into English</li>
  </ul>
  <p class="why">
    The other three are all "you using a tool to finish your own work": local coding and internal automation are common practice on record,
    provided the account and outputs are yours and there are no external users.
    Option 3 turns a personal credential into a <strong>service backend for the unspecified public</strong>: the judgment is about the shape of use, not whether you charged,
    and once abusive traffic mixes in, risk control books it to your account — it hits both the first and second of the three questions.
  </p>
</div>
<div class="quiz">
  <div class="qlabel">Self-test · 2 · Tokens and proxies</div>
  <p class="q">Regarding tokens and local proxies, which judgment is correct?</p>
  <ul class="opts">
    <li>A read-only token does not matter and can go in a public repo</li>
    <li>As long as the proxy has a long enough password, public port forwarding is safe</li>
    <li data-ok>An OAuth token equals an account password: the first thing after a leak is to revoke all sessions on the platform side; bind the proxy only to the tailnet, with no public mapping</li>
    <li>Put the token in frontend code and add a layer of obfuscation so outsiders cannot recover it</li>
  </ul>
  <p class="why">
    Option 1 is wrong because "read-only" still reads your data and metadata, and a token's permissions are often broader than labelled;
    option 2 is wrong because exposure is not about password strength — public ports are continuously probed by scanners, and any flaw in the auth implementation means quota gets drained;
    option 4 is wrong because obfuscation is not encryption; everything in the frontend eventually reaches the user's machine.
    In option 3 the order "revoke sessions first, then change password" matters because long-lived refresh tokens may not expire with a password change.
  </p>
</div>
<div class="quiz">
  <div class="qlabel">Self-test · 3 · Academic integrity</div>
  <p class="q">In a personal statement, which way of writing about AI assistance is both compliant and able to survive interview questioning without falling apart?</p>
  <ul class="opts">
    <li>Do not mention AI at all and present all outputs as independently completed</li>
    <li data-ok>State clearly: code and figures were drafted with AI assistance, I ran and checked every number myself, scripts are in scripts/, experiment design and conclusions are mine</li>
    <li>AI completed experiment design, execution, and conclusions; I only steered the direction</li>
    <li>Just write "used AI tools," without saying where or how to verify</li>
  </ul>
  <p class="why">
    There is only one criterion: <strong>is this output used to evaluate your ability, and can you reproduce and derive it on the spot</strong>.
    Option 1 is active concealment and falls apart as soon as details are asked; in option 3 the evaluated design and conclusions are not yours;
    option 4's disclosure has no scope or evidence, equivalent to saying nothing. Only option 3 here (the second option) satisfies "verifiable scope + reproducible numbers + clear attribution."
  </p>
</div>

<div class="acc" data-t="Deep dive: a ten-minute compliance check before starting a project" data-badge="Optional">
  <div class="acc-body">
    <p>Before each new experiment, answer these seven questions in order and write the answers into the project's README or lab log:</p>
    <ol>
      <li>Which paid or subscription services will this experiment call? Which accounts do they belong to, and do the terms allow this use?</li>
      <li>Will it generate externally visible traffic? If not, write one line "local and internal automation only" with the date.</li>
      <li>Where does the data come from? What is the license? Is commercial use allowed? Is attribution required?</li>
      <li>Does the data contain personal information? Are training switches off before upload? Where is the evidence?</li>
      <li>Where are credentials stored? Could they enter version control? Is secret scanning enabled on the repo?</li>
      <li>What is the proxy and port exposure surface? Is it open only to the tailnet? Has any port forwarding been set up?</li>
      <li>Which parts of this experiment go into application materials? Which of those conclusions can I derive on the spot in an interview?</li>
    </ol>
    <p>
      These seven questions usually take ten minutes to answer, yet they cover almost every irreversible risk in this appendix.
    </p>
  </div>
</div>
`

});
