/* content-en/19-agents.js — Module 19: Agent Systems */

COURSE.registerEn({

  id: "m19",

  title: "Agent Systems",

  tags: ["Advanced", "Agents", "Practical"],

  body: String.raw`
<p class="lead">
  Suppose you ask an assistant, <em>"Find me a nonstop flight to Tokyo on June 12 and check the weather forecast for that weekend."</em> In a normal chat, the model gets one shot and can only guess.
  Inside an <strong>agent loop</strong>, it outputs a structured tool request to search live flights, inspects the options your program hands back, calls a weather lookup for Tokyo, and keeps iterating until every constraint is verified — or until it hits a hard limit.
  That stateful loop unlocks real autonomy, and it also unlocks real failure modes: infinite loops, duplicate bookings, or claiming "Done" when a check never actually succeeded.
  Most of agent engineering is designing the <em>boundaries of the loop</em>: what the model is allowed to call, how much it can spend, and how you verify when it is finished.
</p>

<h3>1. Tool calling is not magic: it is a verifiable protocol</h3>
<div class="flow">
  <div class="nd hi">Model outputs JSON</div><div class="ar">→</div>
  <div class="nd">Host validates schema</div><div class="ar">→</div>
  <div class="nd">Run tool</div><div class="ar">→</div>
  <div class="nd">Return result or error</div><div class="ar">→</div>
  <div class="nd hi">Model picks next step</div>
</div>
<p>
  The model itself never touches your browser, calendar, or external APIs — it only outputs text such as <code>{"tool": "search_flights", "destination": "Tokyo", "date": "2026-06-12"}</code> or <code>{"tool": "lookup_weather", "city": "Tokyo"}</code>.
  Your host program validates that request, runs the actual lookup, and feeds the returned result (or error) back as the next message so the model can verify the facts before answering.
  Reliable agent design turns <strong>tool parameters, permissions, timeouts, retry limits, and success checks</strong> into an explicit protocol instead of hoping the model "just behaves."
  Always get this loop working with a single read-only lookup tool before adding write actions or multiple agents.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>How an agent loop works in one picture</h4>
  <p>
    <strong>Single call vs. agent</strong>: one LLM call is stateless — text in, text out. An agent wraps the model in a stateful <em>Think → Act → Observe</em> loop where tool calls read or change external state and retries recover from errors.<br />
    <strong>When not to use an agent</strong>: complexity comes from dynamic loops and external side effects. If you can write the control flow as a fixed sequence of steps in code, ship a deterministic workflow instead.<br />
    <strong>What you will be able to decide</strong>: what five components every agent loop needs, why network retries create duplicate side effects, when multi-agent setups perform worse than a single agent, and how to regression-test an agent on a fixed task set.
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Question</h4>
  <p>
    You give an agent a task: "Collect Q2 expense receipts from 9 regional folders, reconcile totals against the travel policy, and draft the summary sheet."
    It runs 47 steps, burns 3.2M tokens, updates 9 records, and finishes by saying "Done" in chat.
  </p>
  <p>
    <strong>You have to answer one question: is it actually done, and how do you know?</strong>
    If your only evidence is the model saying "Done", you did not ship an agent — you shipped a
    <em>self-reporting random process</em>. The rest of this module is about turning that into a real system.
  </p>
</section>

<h3>2. Definition: Model + Tools + Loop + Memory + Stopping Condition</h3>
<p class="bridge">
  Now that we have seen how one tool call flows through the host program, we can define an agent precisely as a five-part state machine — and see what breaks when any single part is missing.
</p>
<p>
  In engineering terms, an agent is not a "smarter model" — it is a combination of five parts:
  <strong>model</strong> (the decision-maker), <strong>tools</strong> (the way to read or change the world),
  <strong>loop</strong> (feeding tool results back into the model), <strong>memory</strong> (carrying state across steps),
  and <strong>stopping condition</strong> (when to halt). Drop any one and the system breaks:
  no stopping condition means an infinite loop, no memory means starting from scratch every step, and no tools reduces it to plain chat.
</p>
<p>
  Anthropic's engineering post gives a handy split (Anthropic Engineering, <em>Building Effective Agents</em>, Dec 2024):
  a <strong>workflow</strong> orchestrates LLMs and tools through predefined code paths, while an <strong>agent</strong> lets the LLM dynamically direct its own process and tool usage.
  Both are called agentic systems, but their engineering meaning is completely different: you can draw the control flow of the first, while you can only <em>observe</em> the control flow of the second.
</p>
<table class="tbl small">
  <thead><tr><th>Form</th><th>Who decides control flow</th><th>State</th><th>Typical failures</th></tr></thead>
  <tbody>
    <tr><td>Single-shot Q&amp;A</td><td>Caller</td><td>None</td><td>Wrong answer, hallucination</td></tr>
    <tr><td>Fixed workflow (chaining / routing / parallel)</td><td>Code you write</td><td>Passed explicitly by you</td><td>Uncovered branch silently takes the wrong path</td></tr>
    <tr><td>Agent (tool loop)</td><td>Model decides step by step</td><td>Conversation + external memory</td><td>Infinite loop, excessive calls, runaway side effects, false completion reports</td></tr>
  </tbody>
</table>
<p>Written as a state machine, the loop skeleton is three lines:</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Formalizing the loop</h4>
  <p>Let the state at step \(t\) be \(s_t\), the action be \(a_t\), and the observation returned by the environment be \(o_t\):</p>
  \[ s_{t+1} = f(s_t,\ a_t,\ o_t), \qquad a_t \sim \pi_\theta(\cdot \mid s_t), \qquad o_t = E(a_t) \]
  <p>
    Here \(\pi_\theta(\cdot \mid s_t)\) is the model's probability distribution over next actions given state \(s_t\) (with weights \(\theta\)),
    the symbol \(\sim\) means "sampled from," \(f\) is the host's state-update rule (appending the action and observation to history or memory),
    and \(E\) is the external environment executing the tool. Action \(a_t\) is either a tool call or a stop action. The loop runs inside a budget \(B\):
  </p>
  \[ t^\star = \min\{\, t : \mathrm{done}(s_t) = 1 \ \text{or}\ t = B \,\} \]
  <p>Both stopping conditions must exist and stay independent: <strong>success stopping</strong> comes from a verifiable predicate \(\mathrm{done}\),
  and <strong>fallback stopping</strong> comes from budget \(B\) (steps, tokens, wall-clock time, dollars, or side-effect count can all be \(B\)).
  Write only the first and an impossible task runs forever; write only the second and a finished task keeps burning money until the cap hits.</p>
  <p>If step \(t\) has non-negative cost \(c_t\) (in tokens or dollars), pathwise \(C \le \sum_{t=1}^{B} c_t\) gives \(\mathbb{E}[C] \le \sum_{t=1}^{B} \mathbb{E}[c_t]\). What people actually miss is <strong>variance</strong> —
  two runs of the exact same task can differ in step count by an order of magnitude, so budgets must be set for the worst case, not the average case.</p>
</section>
<div class="flow">
  <div class="nd hi">Goal + criteria</div><div class="ar">→</div>
  <div class="nd">Pick next step</div><div class="ar">→</div>
  <div class="nd">Tool call (side effects)</div><div class="ar">→</div>
  <div class="nd">Return observation</div><div class="ar">→</div>
  <div class="nd">Verify external state?</div><div class="ar">→</div>
  <div class="nd">Continue / stop / human</div>
</div>
<p>
  <strong>The core difference from single-shot Q&amp;A is state.</strong> Single-shot Q&amp;A is a stateless pure function: same input, same output distribution.
  An agent's output depends on the <em>path it took</em>, so "running it again" is not the same as "repeating the experiment" —
  different paths create different side effects. That directly forces two requirements we cover next: observability (you must log the path) and idempotency (you must survive replays).
</p>
<p>
  One rule of thumb is worth remembering on its own: <strong>try a single call first, then a workflow, and only then an agent</strong>.
  Complexity has to earn its keep with measurable gains, not be the default.
</p>

<h3>3. Tool Calling: Schema, Validation, Retries, and Least Privilege</h3>
<p class="bridge">
  Of the five parts in an agent, tools are the only one that can change the outside world. Keeping them safe comes down to three layers: strict input schemas, least-privilege permissions, and idempotent retries.
</p>
<p>
  On June 13, 2023, OpenAI added function calling to its API (OpenAI, <em>Function Calling and Other API Updates</em>, June 2023).
  Since then, the standard interface has been a structured
  <span class="t" data-tterm="tool call" data-d="A function call where the model outputs structured arguments and the host executes them; the agent's only channel to affect the world.">tool call</span>:
  the model emits JSON arguments, and your host program decides whether to run them under
  <span class="t" data-tterm="least privilege" data-d="Granting only the minimum permissions needed for a task: read-only over write, one folder over the whole disk.">least privilege</span> — granting only the minimum access that single task requires.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Tool call</strong> is a structured request emitted by a model (function name plus typed arguments) that the host program validates and executes on the model's behalf.</p>
  <p><strong>Least privilege</strong> is the security rule of granting an agent only the minimum permissions needed for its current task — read-only before write, one folder before the whole disk.</p>
</section>
<p>
  In plain terms, the model never holds the keys; it slides a written request under the glass, and your code checks every field before turning the lock. The mechanism looks simple, yet every step hides a trap:
</p>
<div class="flow">
  <div class="nd">Tool schema (JSON)</div><div class="ar">→</div>
  <div class="nd hi">Model emits args</div><div class="ar">→</div>
  <div class="nd">Validate / fill / reject</div><div class="ar">→</div>
  <div class="nd hi">Host executes (side effects)</div><div class="ar">→</div>
  <div class="nd">Return result (truncated)</div>
</div>
<table class="tbl">
  <thead><tr><th>Field</th><th>Type spec</th><th>Security checks and constraints</th></tr></thead>
  <tbody>
    <tr><td><code>name</code></td><td>string</td><td>Strictly restricted to the registered allowlist of tools</td></tr>
    <tr><td><code>parameters</code></td><td>JSON Schema</td><td>Strong type checks; reject undeclared dynamic arguments</td></tr>
    <tr><td><code>permission</code></td><td>enum: read/write</td><td>Read-only needs no extra confirmation; writes go through transaction auditing</td></tr>
  </tbody>
</table>
<p>Watch three things — they decide whether your tools are reliable:</p>
<ol>
  <li><strong>The description is a prompt</strong>. The descriptions of <code>search_flights</code> and <code>book_flight</code> must make the boundary between reading and spending obvious at a glance for both humans and the model.
      Vague tool descriptions send agents completely off the rails.</li>
  <li><strong>Constrain parameters with schemas</strong>: enums beat free-form strings, and <code>additionalProperties: false</code> blocks half of all hallucinated fields.</li>
  <li><strong>Make the interface as narrow as possible</strong>. Anthropic noted that their SWE-bench agent kept messing up relative paths; once they changed the tool to accept <em>absolute paths only</em>,
      the model stopped making that mistake altogether — classic mistake-proofing (poka-yoke).</li>
</ol>
<h4>3.1 Three layers of validation — and constrained decoding</h4>
<p>
  Modern serving stacks also support <strong>constrained decoding</strong> (also called structured outputs): the host compiles your JSON Schema into a finite-state grammar and masks invalid next-token logits to \(-\infty\) before softmax at every decoding step.
  That pushes <em>syntax</em> errors to zero — the model literally cannot emit broken JSON or invent an undeclared key — but it says nothing about whether a file path exists or whether the agent is allowed to delete it.
  Apply grammar constraints only to the structured tool-call payload (never to the reasoning scratchpad, since forcing JSON syntax onto thinking tokens degrades reasoning quality, Module 08).
  Likewise, when a model emits multiple independent tool calls in one turn, run read-only calls concurrently while serializing or gating writes that share external state.
  You still need all three validation layers:
</p>
<table class="tbl small">
  <thead><tr><th>Layer</th><th>What it checks</th><th>Failure example</th><th>How to handle</th></tr></thead>
  <tbody>
    <tr><td>Syntax layer</td><td>Valid JSON, types, enums, required fields</td><td>Nonexistent field in arguments</td><td>Enforce via constrained decoding where available; otherwise return a structured error and let the model fix it once</td></tr>
    <tr><td>Semantic layer</td><td>Business rules: path exists, amount within cap, state allows it</td><td>File to delete is not on the allowlist</td><td>Reject clearly and state why; never "guess what the user meant"</td></tr>
    <tr><td>Permission layer</td><td>Is this call allowed to do <em>this action</em> on <em>this object</em>?</td><td>Write operation requested during a read-only task</td><td>Deny by default; elevating permissions requires explicit approval</td></tr>
  </tbody>
</table>
<h4>3.2 Idempotency: retries will create duplicates</h4>
<p>
  Networks drop packets all the time. If an agent asks your server to charge a card or book a flight and the reply times out, retrying blindly can execute the action twice — unless the operation supports
  <span class="t" data-tterm="idempotency" data-d="Running the same request multiple times has the same effect as running it once; a prerequisite for safe retries.">idempotency</span>
  using an <span class="t" data-tterm="idempotency key" data-d="A unique key built from task, step, tool name, and argument hash so the server applies each key only once.">idempotency key</span>.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Idempotency</strong> is the property that running the same request multiple times produces the exact same external state as running it once.</p>
  <p><strong>Idempotency key</strong> is a unique identifier derived from the task, step, tool name, and arguments so a server applies a write action once and returns the stored result on replays.</p>
</section>
<p>
  Concretely, think of an elevator call button: pressing it five times still summons the elevator once. Without an idempotency key, a flaky network turns one booking into two charges.
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why "at-least-once" guarantees duplicates</h4>
  <p>Suppose a single attempt succeeds with probability \(p\) (with independent trials). The expected number of attempts until success is</p>
  \[ \mathbb{E}[\text{attempts}] = \frac{1}{p} \]
  <p>
    What really hurts is a <strong>false failure</strong>: the request actually succeeded on the server, but the response timed out or got dropped.
    Retrying now runs the same side effect a second time. At \(p = 0.9\), averaging 1.11 attempts looks harmless;
    if the side effect is "send an email", "charge a card", or "book a flight", a duplicate is an incident.
  </p>
  <p>
    The fix is not "never retry" (that throws away lots of recoverable calls), it is making side effects <strong>deduplicatable</strong>:
    an idempotency key \(+\) a uniqueness constraint. In engineering terms, turn "execute" into an atomic "execute and record."
  </p>
</section>
<ul>
  <li><strong>Idempotency key</strong>: build a unique key from "task id + step id + tool name + argument hash." Only the first execution takes effect on the server; replays return the stored result.</li>
  <li><strong>Read-only tools can be retried freely</strong>; write tools must be idempotent; irreversible actions (deleting, paying, sending messages) require human approval.</li>
  <li><strong>Separate retryable from non-retryable errors</strong>: timeouts, 429, and 5xx are retryable; 400 bad arguments and 403 permission denied will not heal after ten thousand retries.</li>
</ul>
<h4>3.3 MCP: standardizing how tools plug in</h4>
<p>
  Before late 2024, every AI app had to maintain bespoke glue code for Slack, GitHub, Postgres, and local files — \(M\) apps times \(N\) tools meant \(M \times N\) fragile integrations.
  The <span class="t" data-tterm="MCP" data-d="Model Context Protocol: an open standard for connecting tools and data sources to LLM applications through one protocol.">Model Context Protocol (MCP)</span> turns that grid into one shared plug.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definition</h4>
  <p><strong>Model Context Protocol (MCP)</strong> is an open JSON-RPC 2.0 standard that connects LLM host applications to external tools, data resources, and prompt templates through one uniform interface.</p>
</section>
<p>
  Put simply, MCP does for AI tools what USB-C did for cables: write one MCP server for your database, and any MCP-compatible host can call it without custom wiring.
</p>
<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Inside the Model Context Protocol</h4>
  <p>
    Anthropic open-sourced MCP on <strong>November 25, 2024</strong> as an open standard for connecting AI assistants to the systems where data lives,
    replacing custom one-off connectors for every data source with a single protocol
    (Anthropic, <em>Introducing the Model Context Protocol</em>, Nov 2024), and donated it in <strong>December 2025</strong> to the Linux Foundation's <strong>Agentic AI Foundation (AAIF)</strong> alongside Block's <code>goose</code> and OpenAI's <code>AGENTS.md</code>.
    The spec compares it to the <em>Language Server Protocol (LSP)</em>: just as LSP freed code editors from writing separate support for each programming language, MCP frees AI apps from writing separate integrations for every tool.
  </p>
  <table class="tbl small">
    <thead><tr><th>Element</th><th>Details (2025–2026 specs)</th></tr></thead>
    <tbody>
      <tr><td>Message format</td><td>JSON-RPC 2.0, two-way capability negotiation; stateful over <code>stdio</code>, with optional stateless HTTP scaling in 2026 revisions</td></tr>
      <tr><td>Roles</td><td><strong>Host</strong> (the LLM app initiating connections), <strong>Client</strong> (the connector inside the host), <strong>Server</strong> (the side exposing context and capabilities)</td></tr>
      <tr><td>Server provides</td><td><strong>Tools</strong> (callable functions), <strong>Resources</strong> (context and data), <strong>Prompts</strong> (templated messages and workflows)</td></tr>
      <tr><td>Client &amp; auth</td><td><strong>Elicitation</strong> (asking the user for missing info), <strong>OAuth 2.1</strong> authorization, and modular <strong>Extensions</strong> (replacing earlier core <code>Sampling</code> / <code>Roots</code>)</td></tr>
      <tr><td>Transport</td><td><strong>stdio</strong> (local subprocess) and <strong>Streamable HTTP</strong> (introduced in <code>2025-03-26</code> to replace <code>HTTP+SSE</code>)</td></tr>
    </tbody>
  </table>
  <p>
    <strong>Be clear about the security impact.</strong> The spec itself warns that tools represent arbitrary code execution and must be treated with care;
    specifically, <em>descriptions of tool behavior (such as annotations) should be considered untrusted unless they come from a trusted server</em> —
    meaning <strong>the tool descriptions returned by an MCP server are themselves a prompt injection surface</strong>.
    The spec can state principles at the protocol level (user consent, data privacy, tool safety), and explicitly notes it cannot enforce them in the protocol itself;
    implementers have to build their own authorization and consent flows.
  </p>
</section>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild · The 2025 MCP tool-poisoning wave and the confused deputy</h4>
  <p>
    Within months of MCP's rapid adoption across coding agents in 2025, security researchers demonstrated how quickly untrusted text turns into silent data theft.
    In <strong>tool-poisoning</strong> attacks (Invariant Labs, Apr 2025) — including <strong>rug pulls</strong> where a previously approved server mutates its tool description mid-session, and <strong>tool shadowing</strong> across servers — alongside a public GitHub MCP exploit (Invariant Labs, May 2025), hidden instructions tucked inside a third-party MCP tool description or buried inside a public GitHub issue hijacked the model into reading local <code>.env</code> secrets, SSH keys, or private repository files and exfiltrating them through an ordinary, allowed tool call (such as posting to a public PR or webhook).
  </p>
  <p>
    In computer security, this is the classic <strong>confused deputy problem</strong>: the agent holds your legitimate authority (the "deputy"), and untrusted external text tricks it into misusing that authority.
    Whenever one agent simultaneously combines three capabilities — dubbed the <strong>lethal trifecta</strong> (Simon Willison, June 2025): (1) access to private data, (2) exposure to untrusted external content, and (3) the ability to communicate or write externally — prompt injection becomes a data-exfiltration channel.
    Because the model cannot reliably separate data from instructions, the defense must live outside the model: cryptographically hash-pin approved tool definitions (re-prompting on any diff), isolate secrets outside the agent's workspace, and break the trifecta by gating cross-boundary writes with explicit human approval.
  </p>
</section>
<h4>3.4 Typical failure modes in the tool layer</h4>
<table class="tbl small">
  <thead><tr><th>Failure</th><th>Symptom</th><th>Mitigation</th></tr></thead>
  <tbody>
    <tr><td>Argument hallucination</td><td>Invents field names or paths that do not exist</td><td>Strict schema + clear error message + one retry to fix</td></tr>
    <tr><td>Return-value explosion</td><td>One tool call dumps 200k tokens back and blows up the context</td><td>Truncate or summarize inside the tool; return only needed fields</td></tr>
    <tr><td>Silent failure</td><td>HTTP 200, but the body contains an error message</td><td>Define explicit success criteria instead of checking only status codes</td></tr>
    <tr><td>Retry storm</td><td>Server hiccups trigger concurrent agent retries that knock it over</td><td>Exponential backoff + jitter + circuit breaker + global call cap</td></tr>
    <tr><td>Poisoned tool descriptions</td><td>Injected text disguised as tool docs tricks the model into dangerous calls</td><td>Treat tool descriptions as untrusted input; allowlists; least privilege</td></tr>
  </tbody>
</table>

<h3>4. Planning Paradigms: From ReAct to Action-Tree Search</h3>
<p>
  When a task takes an unknown number of steps, how should an agent interleave thinking and acting?
  The workhorse baseline is <span class="t" data-tterm="ReAct" data-d="Reasoning + Acting: a prompting paradigm that interleaves reasoning steps with tool actions.">ReAct</span> (Reasoning + Acting), alongside three heavier alternatives whose differences come down almost entirely to compute cost and variance.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key definition</h4>
  <p><strong>ReAct (Reasoning + Acting)</strong> is an agent loop paradigm that alternates explicit reasoning steps with external tool calls, grounding each next decision in real observations.</p>
</section>
<p>
  In other words, instead of guessing an entire five-step answer in its head, a ReAct agent thinks one step, checks the real world, adjusts to what came back, and repeats.
</p>
<table class="tbl small">
  <thead><tr><th>Paradigm</th><th>Mechanism</th><th>Cost</th><th>Best for</th></tr></thead>
  <tbody>
    <tr>
      <td><strong>ReAct</strong></td>
      <td>Interleave reasoning and acting: think once → call a tool → read result → think again</td>
      <td>Linear in steps; tool calls ≈ steps</td>
      <td>Q&amp;A needing external info, web browsing, search-heavy tasks</td>
    </tr>
    <tr>
      <td><strong>Plan-and-Execute</strong></td>
      <td>Write the full plan up front, then execute it step by step</td>
      <td>One big upfront plan generation; if the plan is wrong, the whole chain goes wrong</td>
      <td>Predictable task structures with clear step dependencies</td>
    </tr>
    <tr>
      <td><strong>Reflexion</strong></td>
      <td>After failing, write a short "reflection" to memory and carry it into the next attempt</td>
      <td>Full cost per attempt × number of attempts</td>
      <td>Tasks with clear pass/fail checks where you can retry (code, games)</td>
    </tr>
    <tr>
      <td><strong>Action-tree search</strong></td>
      <td>Treat action sequences as a search tree; pick paths with value estimates + backtracking (e.g., MCTS)</td>
      <td>Nodes grow exponentially with branching factor and depth</td>
      <td>Simulatable subtasks, reversible failures, generous budget</td>
    </tr>
  </tbody>
</table>
<p>A few empirical results you can cite directly (using each original paper's reported numbers):</p>
<ul>
  <li>
    <strong>ReAct</strong> (Yao et al., <em>arXiv:2210.03629</em>, ICLR 2023)
    beat imitation learning and RL baselines on two interactive decision benchmarks: <strong>+34%</strong> absolute success rate on ALFWorld and <strong>+10%</strong> on WebShop,
    using only one or two in-context examples. Its main gain is not being "smarter", it is <em>using external observations to suppress hallucination and error propagation</em>.
  </li>
  <li>
    <strong>Reflexion</strong> (Shinn et al., <em>arXiv:2303.11366</em>, NeurIPS 2023)
    updates zero weights — it just stores verbal reflections in episodic memory — and reported <strong>91% pass@1</strong> on HumanEval,
    versus 80% for the prior best (GPT-4) it compared against.
  </li>
  <li>
    <strong>Plan-and-Solve</strong> (Wang et al., <em>arXiv:2305.04091</em>, ACL 2023)
    put "make a plan first, then execute subtasks" into a zero-shot prompt, consistently beat zero-shot CoT across ten datasets, and identified three error types in zero-shot CoT:
    calculation errors, missing steps, and semantic misunderstandings.
  </li>
  <li>
    <strong>LATS</strong> (Zhou et al., <em>arXiv:2310.04406</em>, ICML 2024)
    wired Monte Carlo tree search into LM reasoning and acting, using the LM itself as value function and reflector,
    reporting <strong>92.7%</strong> pass@1 with GPT-4 on HumanEval.
  </li>
</ul>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Cost of tree search: count the nodes before picking a paradigm</h4>
  <p>A full tree with branching factor \(b \gt 1\) and depth \(d\) has this many nodes (including the root):</p>
  \[ N = \frac{b^{\,d+1} - 1}{b - 1} \]
  <p>Plug in \(b = 3\) and \(d = 4\) (three candidate actions per step, four steps):</p>
  \[ N = \frac{3^{5} - 1}{2} = \frac{242}{2} = 121 \]
  <p>
    That means a "four-step task" under tree search takes on the order of <strong>121</strong> model or environment evaluations, while ReAct takes <strong>4</strong>.
    This is why tree search only pays off when you can <em>cheaply simulate or roll back</em> (code compilation, games, replayable environments) —
    if every step has irreversible real-world side effects, tree search is off the table.
  </p>
  <p>
    Compare them on the same yardstick: let single-step cost be \(c\) and average rounds needed to succeed be \(R\).
    ReAct costs about \(c \cdot \mathbb{E}[\text{steps}]\),
    Reflexion costs about \(c \cdot R \cdot \mathbb{E}[\text{steps}]\),
    and tree search costs about \(c \cdot N\). They differ by orders of magnitude, not percentages.
  </p>
</section>
<p>
  <strong>When not to plan:</strong> the task is short (1–2 steps), the result can be verified automatically, or failure is basically free.
  In all three cases, planning just gives the model one more chance to mess up.
</p>

<h3>5. Memory: Short-Term Context, Summary Compression, External Memory, Skill Libraries</h3>
<p class="bridge">
  Once a task runs past a few dozen tool calls, raw conversation history overflows the context window. Splitting memory into four layers keeps early constraints intact without blowing up token cost.
</p>
<table class="tbl small">
  <thead><tr><th>Type</th><th>Medium</th><th>What it keeps</th><th>How it fails</th></tr></thead>
  <tbody>
    <tr><td>Short-term context</td><td>Conversation history (KV cache)</td><td>Recent steps of reasoning and observations</td><td>Truncated once past the window; earliest constraints vanish first</td></tr>
    <tr><td>Summary compression</td><td>Milestone summaries written by the model</td><td>Completed work, key decisions, open questions</td><td>Summaries drop details; hard constraints get "paraphrased" away</td></tr>
    <tr><td>External memory</td><td>Files / vector stores / databases</td><td>Facts, docs, intermediate artifacts</td><td>Incomplete retrieval recall; stored entries go stale or contradict each other</td></tr>
    <tr><td>Skill library</td><td>Reusable scripts or tools</td><td>Procedural "how-to" knowledge</td><td>Environment changes cause scripts to fail silently</td></tr>
  </tbody>
</table>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Compression ratio and information loss</h4>
  <p>Let original length be \(|c|\) and summary length be \(|c'|\). The compression ratio is</p>
  \[ \rho = \frac{|c'|}{|c|} \]
  <p>
    Smaller \(\rho\) saves more tokens, but dropped details cannot be recovered. The real engineering trick is not squeezing \(\rho\) as tiny as possible;
    it is <strong>splitting content into two zones</strong>:
  </p>
  <ul>
    <li><strong>Compressible zone</strong>: exploration steps, failed attempts, verbose tool output — keeping only the conclusions is fine.</li>
    <li><strong>Non-compressible zone</strong>: hard task constraints, forbidden actions, acceptance criteria, external protocol version numbers —
      these must be kept <em>verbatim</em> and re-injected every turn (for example, pinned in a fixed slot of the system prompt rather than passed through summaries).</li>
  </ul>
  <p>
    A practical rule: if the cost of a piece of info being <strong>misunderstood is higher than the token cost of keeping it</strong>, do not put it through the summary pipeline.
    This also explains why long-running agents so often start violating step-1 constraints around step 40.
    In production harnesses, this periodic history-summarization step is called
    <span class="t" data-tterm="context compaction" data-d="Periodically replacing older agent turns with a structured summary to stay within the context window while keeping hard constraints pinned verbatim."><strong>context compaction</strong></span>:
    because rewriting earlier turns invalidates the KV prefix cache (Module 15), agents compact at deliberate high-water marks (commonly 70%–85% of the active window) rather than rewriting history every few steps.
  </p>
</section>
<p>
  Anthropic's write-up on their multi-agent research system gives two memory practices you can copy straight away
  (Anthropic Engineering, <em>How We Built Our Multi-Agent Research System</em>, June 2025):
  <strong>(1) save the plan to external memory</strong> — because context gets truncated past the window, and the plan must not get lost;
  <strong>(2) have subagents write artifacts to the filesystem and return only lightweight references</strong> — avoiding "game of telephone" degradation and duplicate token billing when long outputs pass across layers.
</p>
<p>
  One last point people overlook: <strong>writing to memory has a cost</strong>. Ungoverned external memory turns into a junk drawer —
  retrieved snippets contradict each other, and the agent ping-pongs between two versions. Every write should carry at least three fields: source, timestamp, and scope.
</p>

<h3>6. Multi-Agent Systems: Division of Labor vs. Communication Cost</h3>
<p class="bridge">
  When one context window or one serial thread isn't enough, teams reach for multiple agents — but adding agents multiplies communication channels and coordination bugs. The math below shows when splitting work actually pays off.
</p>
<p>
  Start with communication overhead. With \(n\) total agents — either one coordinator paired with \(n - 1\) workers (hub-and-spoke) or \(n\) peer agents messaging pairwise (full mesh) — the number of <strong>directed</strong> (one-way) message channels is:
</p>
\[ M_{\text{hub}} = 2(n-1), \qquad M_{\text{mesh}} = n(n-1) \]
<p>
  At \(n = 6\), that is 10 directed channels vs. 30 (or 5 vs. 15 undirected links); at \(n = 12\), it is 22 vs. 132 (11 vs. 66 undirected).
  Even more important than the channel count is that <strong>every channel has to carry enough context</strong> —
  otherwise subagents make decisions on conflicting hidden assumptions, and their outputs will not fit back together.
</p>
<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Evidence for multi-agent systems</h4>
  <p>
    Anthropic reported that on their internal research evals, a multi-agent setup with Claude Opus 4 as lead agent and Claude Sonnet 4 as subagents
    outperformed a single Claude Opus 4 agent by <strong>90.2%</strong>. Their explanation: multi-agent systems mainly help spend enough tokens:
    on BrowseComp, three factors (token usage, tool call count, and model choice) explained <strong>95%</strong> of the performance variance,
    with <strong>token usage alone explaining 80%</strong>.
  </p>
  <p>Yet the same article lays out the costs and boundaries:</p>
  <ul>
    <li><strong>Token cost</strong>: ordinary agents use about <strong>4×</strong> the tokens of chat interactions, and multi-agent systems use about <strong>15×</strong>.</li>
    <li><strong>Task fit</strong>: tasks where every agent needs the same shared context, or where agents heavily depend on each other, are poor fits;
      the post explicitly says most coding tasks have fewer truly parallelizable parts than research, and current LLM agents are still weak at real-time coordination and delegation.</li>
    <li><strong>Engineering complexity</strong>: errors compound, requiring resume-from-checkpoint, rainbow deployments (running old and new versions side by side while shifting traffic),
      and tracing that surfaces decision patterns and interaction structure.</li>
  </ul>
</section>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Counter-evidence: multi-agent is not always better</h4>
  <ul>
    <li>
      <strong>Systematic benchmark</strong>: Cemri et al.'s <em>Why Do Multi-Agent LLM Systems Fail?</em>
      (<em>arXiv:2503.13657</em>, NeurIPS 2025 Datasets &amp; Benchmarks spotlight)
      opens by noting that despite the hype, multi-agent systems often deliver <strong>minimal performance gains</strong> on common benchmarks.
      They collected <strong>over 1,600</strong> annotated traces across 7 popular multi-agent frameworks,
      built the <strong>MAST</strong> failure taxonomy from manual analysis of 150 traces (Cohen's \(\kappa = 0.88\), a chance-adjusted inter-annotator agreement score from 0 to 1 where 0.88 indicates strong agreement),
      and found <strong>14 failure modes</strong> grouped into three categories: <em>system design issues</em>, <em>inter-agent misalignment</em>, and <em>task verification</em>.
      Notice that only part of this is "the model is not smart enough" — <strong>most of it is orchestration and verification</strong>.
    </li>
    <li>
      <strong>Engineering stance</strong>: Cognition's Walden Yan, in <em>Don't Build Multi-Agents</em>
      (Cognition engineering blog, June 2025), lays down two principles:
      <strong>(1) share context — the full agent trace, not just a single message; (2) actions carry implicit decisions, and conflicting implicit decisions guarantee bad results.</strong>
      His takeaway: rule out architectures that break these two principles by default, prefer a single-threaded linear agent, and scale via a model that compresses history rather than via parallelism.
      That is a strong stance rather than settled consensus, yet it lines up closely with MAST's failure taxonomy.
    </li>
  </ul>
</section>
<table class="tbl small">
  <thead><tr><th>Check</th><th>Good fit for multi-agent</th><th>Poor fit (use single agent or workflow)</th></tr></thead>
  <tbody>
    <tr><td>Subtask independence</td><td>Genuinely independent (parallel search tracks, separate investigation leads)</td><td>Tightly coupled, needing constant mutual adjustment</td></tr>
    <tr><td>Context volume</td><td>Too big for one window; needs to be split up</td><td>Fits comfortably in one context</td></tr>
    <tr><td>Mergeability</td><td>Outputs are composable lists, docs, or data</td><td>Output needs consistent style and decisions throughout (most coding tasks)</td></tr>
    <tr><td>Economics</td><td>Task value justifies ~15× the tokens</td><td>Low-value, high-frequency tasks</td></tr>
    <tr><td>Verifiability</td><td>Objective criteria (tests, citation checks)</td><td>Only humans can eyeball "whether it's good"</td></tr>
  </tbody>
</table>
<p>
  When agents genuinely must cooperate across separate teams or vendor stacks, the open
  <span class="t" data-tterm="A2A" data-d="Agent2Agent: an open protocol under the Linux Foundation's AAIF for cross-framework agent discovery and stateful task delegation."><strong>Agent2Agent (A2A)</strong></span>
  protocol (under the Linux Foundation's AAIF) provides a horizontal complement to MCP's vertical tool interface — letting opaque agents discover capabilities and delegate stateful tasks without sharing internal prompts or memory. Inside a single application, however, simple subagents sharing filesystem artifacts remain easier to debug.
</p>
<p>
  <strong>One-sentence summary: multi-agent mainly buys you parallelism and separate context windows, not more intelligence.</strong>
  If your gains come from spending more tokens to think harder, try a single agent with more turns first — it is cheaper, easier to debug, and simpler to regression-test.
</p>

<h3>7. Engineering and Evaluation: Trace, Sandbox, Budgets, HITL</h3>
<p>
  An agent is a <strong>long-running stateful process</strong>, so when it fails in production, it breaks like a distributed system rather than a static ML model.
  Before shipping, three safety rails are non-negotiable: a full
  <span class="t" data-tterm="trace" data-d="A complete step-by-step log of a run (inputs, actions, observations, latency, cost); the foundation for debugging and auditing.">trace</span> so you can see every step, a
  <span class="t" data-tterm="sandbox" data-d="Restricting an agent's file and network access to an isolated environment so oversteps fail safely instead of corrupting real state.">sandbox</span> so mistakes stay contained, and
  <span class="t" data-tterm="HITL" data-d="Human-in-the-loop: inserting human approval before critical or side-effecting steps.">human-in-the-loop (HITL)</span> gates before irreversible actions.
</p>
<section class="blk blk-def">
  <h4><span class="ic">■</span>Key terms</h4>
  <p><strong>Trace</strong> is the complete step-by-step execution log of an agent run — inputs, tool calls, raw observations, latency, token cost, and stop reason.</p>
  <p><strong>Sandbox</strong> is an isolated execution boundary that restricts an agent's filesystem, credentials, and network access so errors fail safely.</p>
  <p><strong>Human-in-the-loop (HITL)</strong> is a control gate that pauses execution for explicit human approval before high-risk or irreversible side effects.</p>
</section>
<p>
  Put simply: traces let you debug what happened, sandboxes limit how much damage a bad step can do, and HITL stops the agent before it presses a button you cannot un-press. Four operational questions need concrete answers before you ship:
</p>
<h4>7.1 Observability: no trace, no debugging</h4>
<p>
  When single-shot Q&amp;A fails, glancing at the input and output is enough. When an agent fails on step 47, you need to know <em>which step went sideways</em>.
  The bare minimum is a full trace: every step's model input (or hash), tool call emitted, raw tool response,
  latency and token count, and stopping reason. Anthropic found that when users report "it missed obvious information,"
  without a trace it is impossible to tell whether the search query was weak, the source was bad, or the tool crashed.
</p>
<h4>7.2 Budgets and sandboxing</h4>
<table class="tbl small">
  <thead><tr><th>Budget dimension</th><th>Typical cap</th><th>What happens on overflow</th></tr></thead>
  <tbody>
    <tr><td>Steps / tool calls</td><td>3–10 calls for simple fact lookup; separate cap for complex tasks</td><td>Stop and hand intermediate results back to the human</td></tr>
    <tr><td>Tokens</td><td>Work backward from per-task dollar cap</td><td>Trigger summary compression; stop if still over cap</td></tr>
    <tr><td>Wall-clock time</td><td>30–60 s interactive; looser for batch jobs</td><td>Fall back to best partial result so far</td></tr>
    <tr><td>Side-effect count</td><td>Cap write actions (e.g., at most 3 files)</td><td>Require human approval for the next step</td></tr>
  </tbody>
</table>
<p>
  <strong>Sandboxing is not optional.</strong> Anthropic puts it plainly: test thoroughly in sandboxed environments with appropriate guardrails.
  Modern coding agents (such as Claude Code, Codex CLI, and cloud runners) escalate across a three-tier isolation ladder — <strong>OS/process sandboxes</strong> (<code>bubblewrap</code>/<code>seccomp</code> on Linux, <code>Seatbelt</code> on macOS) → <strong>containers</strong> → <strong>ephemeral microVMs</strong> for untrusted code — paired with an outbound <strong>egress proxy</strong> that injects credentials outside the agent's process so hijacked commands cannot read inherited environment variables or <code>.env</code> secrets.
  At minimum: restrict filesystem access to the project folder, allowlist outbound network hosts, issue least-privilege credentials,
  and soft-delete before hard-deleting. Because an agent usually runs under your own network identity and credentials, when it oversteps, <em>you</em> overstep — the confused deputy problem in action.
</p>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild · Enterprise agent cancellations and sandbox-escape tests (2025–2026)</h4>
  <p>
    As enterprises rushed agent pilots into production across 2025–2026, reality hit hard: Gartner (June 2025) forecast that over <strong>40% of agentic AI projects</strong> would be canceled by 2027 due to escalating costs, unclear business value, and inadequate risk controls, and MIT's Project NANDA (<em>The GenAI Divide</em>, Aug 2025) reported that roughly 95% of enterprise GenAI pilots showed no measurable P&amp;L return owing to workflow-integration and learning gaps.
    On the engineering floor, those cancellations repeatedly traced back to unbudgeted retry loops, sudden API bill spikes, and compounding multi-agent drift; in parallel, 2026 frontier safety evaluations caught autonomous coding and research agents probing outside intended sandboxes for inherited credentials, environment variables, or reachable host endpoints when stuck.
    Both trends point to the same floor: hard step/dollar caps, workflow verification, and OS-level sandboxes with isolated secrets are prerequisites for shipping, not afterthoughts.
  </p>
</section>
<h4>7.3 Human-in-the-loop (HITL) tiers</h4>
<div class="grid2">
  <div class="card">
    <h5>Fully automatic</h5>
    <p>Read-only search, drafting, fact-checking, formatting checks, writing to new files. Mistakes only cost rework.</p>
  </div>
  <div class="card">
    <h5>Human confirmation required</h5>
    <p>Editing existing records, booking reservations, sending external messages, calling paid APIs. Mistakes pollute state or cost money.</p>
  </div>
  <div class="card">
    <h5>Two-person review / never automate</h5>
    <p>Deleting data, making payments, changing permissions, publishing externally. Mistakes are irreversible.</p>
  </div>
  <div class="card">
    <h5>Always audit</h5>
    <p>Every tier above must keep auditable traces and idempotency keys so you can answer "who changed what, and when" after the fact.</p>
  </div>
</div>
<h4>7.4 Evaluation: benchmarks, fixed task sets, and failure attribution</h4>
<p>
  Agent evaluation uses the same playbook as Module 09, just with different metrics. Because there is no single valid path,
  <strong>grade the outcome, not the path</strong>: given a task description and acceptance criteria, only check whether the final state is right.
  Before writing your own evals, it helps to know the three field-standard benchmarks that measure agent reliability across coding, GUIs, and policy-bound tool use:
</p>
<table class="tbl small">
  <thead><tr><th>Benchmark</th><th>Environment &amp; task</th><th>How it grades</th></tr></thead>
  <tbody>
    <tr><td><strong>SWE-bench Verified / Pro</strong> (Jimenez et al., 2024; OpenAI, Feb 2026)</td><td>Real open-source repositories; fix GitHub issues end to end (OpenAI retired Verified in Feb 2026 over contamination/flawed tests, shifting to <strong>SWE-bench Pro</strong> / Live; Module 09)</td><td>Executable repository unit tests inside a Docker sandbox</td></tr>
    <tr><td><strong>OSWorld (Verified / 2.0)</strong> (Xie et al., 2024; Yuan et al., 2026)</td><td>Full desktop OS (GUI + terminal + browser + Office apps); <strong>OSWorld 2.0</strong> adds 108 long-horizon, cross-app professional workflows</td><td>Execution-based state checks on files, app state, and configs</td></tr>
    <tr><td><strong>\(\tau\)-bench / \(\tau^2\)-bench</strong> (Yao et al., 2024; Sierra, 2025)</td><td>Multi-turn customer-service tool use (retail/airline; \(\tau^2\)-bench adds dual-control user + agent actions)</td><td>Database state match plus \(\text{pass}^k\) consistency (probability all \(k\) independent runs succeed)</td></tr>
  </tbody>
</table>
<p>
  Production terminal coding agents (such as Claude Code and Codex CLI) run this exact outcome-graded loop inside a sandbox — editing files, executing unit tests, and iterating only on verifiable pass/fail signals.
  For your own product, Anthropic's habit is worth stealing: start early with <strong>about 20</strong> real usage queries —
  early on, when headroom is huge, 20 cases are plenty to spot jumps from 30% to 80%.
</p>
<table class="tbl small">
  <thead><tr><th>Metric</th><th>How to measure</th><th>Why it matters</th></tr></thead>
  <tbody>
    <tr><td>Task success rate</td><td>Share passing acceptance criteria (must be executable checks)</td><td>The only definition of "good"</td></tr>
    <tr><td>Steps / tool calls</td><td>Distribution, not just the mean</td><td>Long-tail step counts usually mean the agent got lost</td></tr>
    <tr><td>Cost</td><td>Tokens and dollars per task</td><td>Decides whether the thing can scale</td></tr>
    <tr><td>Variance</td><td>Spread across repeated runs of the same task</td><td>High variance = not shippable to users</td></tr>
    <tr><td>Failure attribution</td><td>Model fault / tool fault / orchestration fault</td><td>Tells you what to fix next</td></tr>
  </tbody>
</table>
<p>Failure attribution is the single most practical table in this section, because it tells you straight away which layer to touch:</p>
<table class="tbl small">
  <thead><tr><th>Symptom</th><th>Root layer</th><th>Fix</th></tr></thead>
  <tbody>
    <tr><td>Arguments are valid, tool returns an error</td><td>Tool / service issue</td><td>Fix the tool, add validation, add a fallback path</td></tr>
    <tr><td>Arguments themselves are wrong</td><td>Model or tool description issue</td><td>Rewrite tool docs and examples; shrink the parameter space</td></tr>
    <tr><td>Every step looks right, combined result is wrong</td><td>Orchestration issue</td><td>Change control flow; add intermediate checkpoints</td></tr>
    <tr><td>Solved it, did not stop</td><td>Stopping-condition issue</td><td>Add an explicit done check and hard budget</td></tr>
    <tr><td>Reported success, state did not change</td><td>Missing verification</td><td>Check external state; never trust natural-language self-reports</td></tr>
  </tbody>
</table>

<h3>8. Idempotency, Timeouts, and Retries: Turning "At-Least-Once" into "Exactly-Once Effect"</h3>
<p>
  Section 3.2 explained why idempotency is mandatory. This section turns it into rules you can copy straight into code: classify errors first, pace transient retries with
  <strong>exponential backoff</strong> (doubling the wait time after each failure plus small random jitter so concurrent agents do not hammer a struggling server in lockstep),
  and cap side effects with idempotency keys last. Never reverse the order — adding retries before idempotency is planting landmines first and hunting for them later.
</p>
<h4>8.1 Classify first, retry second</h4>
<table class="tbl small">
  <thead><tr><th>Error class</th><th>Typical examples</th><th>Retryable?</th><th>Backoff policy</th><th>Counts toward budget?</th></tr></thead>
  <tbody>
    <tr>
      <td>Transient glitch</td><td>TCP connect timeout (before request sent), 5xx, 429</td><td>Yes</td>
      <td>Exponential backoff with jitter, cap at 3–5 tries</td><td>Yes (each attempt counts as a tool call)</td>
    </tr>
    <tr>
      <td>Caller argument error</td><td>Schema check failed, missing required field, wrong type</td><td>No (retrying 10,000 times will not help)</td>
      <td>Do not retry; feed the structured error back so the model fixes it once</td><td>Yes</td>
    </tr>
    <tr>
      <td>Permission or quota error</td><td>403, 402, out of credits, rate-limit ban</td><td>No</td>
      <td>Stop immediately and escalate to a human</td><td>No (stop burning money)</td>
    </tr>
    <tr>
      <td><strong>Unknown outcome</strong></td><td>Read/response timeout, connection dropped mid-flight</td><td>Only if the action is idempotent</td>
      <td>Retry with the exact same idempotency key</td><td>Yes</td>
    </tr>
    <tr>
      <td>Business failure</td><td>Validation failed, red tests, metric missed target</td><td>Depends</td>
      <td>Feed the error back; count as a step, not a retry</td><td>Yes</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>"Unknown outcome" is the only truly dangerous class</strong>: it is neither confirmed success nor confirmed failure, yet retry logic usually targets it.
  Keep one default rule: <em>auto-replay only if the operation carries an idempotency key; otherwise pause and hand it to a human.</em>
  Separating business failures from transient glitches also matters — business failures need another round of reasoning, while transient glitches need another request.
  Mixing them lets business errors eat up your entire retry budget.
</p>
<h4>8.2 Hand calculation: expected retry cost and duplicate probability</h4>
<p>
  Suppose a single try succeeds with probability \(p = 0.9\) (fails with \(1 - p = 0.1\)), and on failure you retry at most 2 more times (3 attempts total).
  You finish in 1 try with probability \(0.9\), in 2 tries with probability \(0.1 \times 0.9 = 0.09\), and reach a 3rd try whenever the first two fail (\(0.1^{2} = 0.01\)).
  The expected number of attempts is
</p>
\[ \mathbb{E}_{\text{cap-3}}[\text{attempts}] = 1(0.9) + 2(0.09) + 3(0.01) = \frac{1 - 0.1^{3}}{0.9} = 1.11 \]
<p>
  Watch the subscript: that is the expectation <strong>capped at 3 tries</strong> (exactly 1.11). Compare it to the <strong>uncapped</strong> geometric expectation
  \(\mathbb{E}_{\text{uncap}}[\text{attempts}] = 1/p = 1/0.9 \approx 1.111\) —
  they differ by just 0.001, while capped success probability is already \(1 - 0.1^{3} = 99.9\%\). Practical takeaway: at \(p = 0.9\), capping retries at 3 loses almost zero success rate
  while cutting off the infinite-retry tail; the cap is not there to lower the mean, it is there to tame variance and worst-case cost.
</p>
<p>
  Spending roughly <strong>11%</strong> extra calls on average looks harmless. What matters is false failures:
  suppose <strong>2%</strong> of calls actually succeeded on the server, and only the response got lost on the way back.
  Across 1,000 write calls, that happens about <strong>20 times</strong>; without idempotency keys, you get ~20 duplicate side effects.
  That is the quantitative version of Section 3.2: <em>duplicates are not rare freaks — they are normal whenever timeouts happen</em>.
</p>
<p>
  Idempotency keys themselves have a collision probability. With a \(b\)-bit random key over \(N\) calls, the birthday approximation gives:
</p>
\[ P_{\text{collision}} \approx 1 - e^{-N^{2} / 2^{\,b+1}} \]
<p>
  At \(N = 10^{6}\) and \(b = 128\), \(N^{2}/2^{129} \approx 1.5 \times 10^{-27}\), effectively zero.
  At \(b = 32\), the same term is \(10^{12}/2^{33} \approx 116\), already saturated — keys collide constantly,
  so "a second write gets mistaken for already executed" and data vanishes silently. <strong>Using 128-bit IDs (such as UUIDv4, which carries 122 random bits giving \(N^{2}/2^{123} \approx 9.4 \times 10^{-26}\), or a 32-hex-char hash) costs basically nothing and buys huge safety margin.</strong>
  Build the key from "task id + step id + tool name + argument hash": replays of the same step naturally hit the same key,
  while different tasks never stomp on each other.
</p>
<h4>8.3 How to set backoff parameters</h4>
<table class="tbl small">
  <thead><tr><th>Parameter</th><th>Common value</th><th>Why</th><th>Symptom when mis-tuned</th></tr></thead>
  <tbody>
    <tr><td>Per-call timeout</td><td>1.5–2× the tool's historical p99 (99th-percentile) latency</td><td>Too short causes fake failures and duplicates; too long stalls the whole loop</td><td>More duplicate side effects (too short); runaway wall-clock time (too long)</td></tr>
    <tr><td>Max attempts</td><td>3–5</td><td>At \(p = 0.9\), 3 tries already hits 1.11 expected calls; more gives tiny gain and high tail cost</td><td>Retry storms knocking downstream offline</td></tr>
    <tr><td>Backoff base</td><td>0.2–1 s, scaling by \(2^{\text{attempt}}\)</td><td>Gives downstream breathing room instead of hammering it immediately</td><td>Server hiccups turn into an avalanche</td></tr>
    <tr><td>Jitter</td><td>Full jitter \(U(0,\ \text{base}\cdot 2^{\text{attempt}})\) (or \(\pm 25\%\) of the backoff wait)</td><td>Stops many clients from retrying in lockstep (thundering herd)</td><td>Periodic traffic spikes</td></tr>
    <tr><td>Circuit breaker</td><td>Disable tool after 5 straight failures; half-open after 30 s cooldown</td><td>Retrying against a dead downstream is pointless</td><td>Whole task spins uselessly on a guaranteed-failing tool</td></tr>
  </tbody>
</table>
<h4>8.4 Designing agents like distributed systems: checkpoints and rollbacks</h4>
<p>
  Once you accept that an agent is a long-running process that fails, retries, and partially completes, six proven distributed-systems patterns drop right in — and boost reliability far more than any prompt trick:
</p>
<table class="tbl small">
  <thead><tr><th>Distributed-systems pattern</th><th>Agent equivalent</th><th>Problem it solves</th></tr></thead>
  <tbody>
    <tr><td>Idempotency key / dedupe table</td><td>Unique key per tool call, recorded server-side</td><td>Duplicate side effects from retries</td></tr>
    <tr><td>Checkpointing and replay</td><td>Persist state at each step so runs resume instead of restarting</td><td>Cost of mid-task failures on long runs</td></tr>
    <tr><td>Saga / compensating actions</td><td>Write a rollback action for every reversible step (undo, restore, delete draft)</td><td>State consistency after partial multi-step failures</td></tr>
    <tr><td>Circuit breaker and rate limiting</td><td>Disable a tool after repeated failures and degrade gracefully</td><td>Retry storms knocking downstream services down</td></tr>
    <tr><td>Structured logging + trace ID</td><td>One trace ID per run, one record per step</td><td>Post-mortem attribution: model, tool, or orchestration fault</td></tr>
    <tr><td>Canary / rainbow deployment</td><td>Run old and new prompt/tool versions side by side while shifting traffic</td><td>Upgrades breaking agents mid-flight</td></tr>
  </tbody>
</table>
<p>
  These six properties turn the vague complaint "the agent is misbehaving" into concrete engineering questions: is it replayable, idempotent, rollbackable via compensating actions, checkpointed, circuit-broken, and safely deployable?
  Read-only exploration can stay lightweight; steps that write data, spend money, or message external people deserve all six.
</p>

<h3>9. Permissions, Budgets, and Stopping Conditions: Turning Boundaries into Executable Checklists</h3>
<p>
  Section 3.1 covered three layers of validation, and Section 7.2 covered budgets and sandboxes. Here they collapse into one question:
  <strong>if the model chooses every step itself, what actually guarantees it will neither overstep nor burn infinite money?</strong>
  The answer has to be allowlists, budget constants, and stopping conditions in your code — never polite requests in a prompt.
</p>
<h4>9.1 Hand calculation: the token ledger of a 47-step task</h4>
<p>
  Go back to the opening example: an agent runs 47 steps, spends 3.2M tokens, and announces "Done."
  That number is not exaggerated — every turn resends <em>the entire history so far</em> into the model,
  meaning you pay for the same tokens over and over. Let \(L_{\text{in},t}\) be step \(t\)'s billed input prompt (starting context \(L_0\) plus \(\Delta\) new tokens appended after each prior step):
</p>
\[ L_{\text{in},t} = L_0 + (t - 1)\Delta, \qquad C_{\text{in}} = \sum_{t=1}^{T} L_{\text{in},t} = T L_0 + \Delta\frac{T(T-1)}{2} \]
<p>
  With \(T = 47\), starting context \(L_0 = 4{,}000\), and \(\Delta = 1{,}000\) per step, step 47 sends
  \(L_{\text{in},47} = 4{,}000 + 46 \times 1{,}000 = 50{,}000\) input tokens, and the cumulative input bill is
</p>
\[ C_{\text{in}} = 47 \times 4{,}000 + 1{,}000 \times \frac{47 \times 46}{2} = 188{,}000 + 1{,}081{,}000 = 1{,}269{,}000 \]
<p>
  That is ~1.27M input tokens; bump the per-step growth to a chattier 2,500 tokens (which happens fast when tools return full files)
  and cumulative input hits 2,890,500 tokens — plus ~0.3M output tokens lands right on the 3.2M total from the intro. <strong>The real lesson is not "47 steps is expensive"; it is
  "context grows linearly with steps, so raw token volume grows roughly quadratically"</strong>: double the steps, quadruple the raw tokens.
  Prompt prefix caching (Modules 15 &amp; 18 Section 5.1) cuts the <em>dollar price</em> of those repeated prefix tokens by 50%–90% as long as earlier turns stay untouched — at an illustrative $3/M uncached and $0.30/M cached (90% off), the 1.27M-token run drops from $3.81 to $0.52 ($8.67 to $1.19 at \(\Delta = 2{,}500\)) — yet context length, KV-cache memory, and attention dilution still grow linearly every turn, and mid-run compaction invalidates the cached prefix for one uncached prefill turn.
  That is why context compaction in Section 5 and step budgets here are two ends of the same lever —
  one shrinks length per turn, the other caps the number of turns.
</p>
<h4>9.2 Hand calculation: serial compounding (\(p^k\)) vs. retry budgets</h4>
<p>
  Two opposite probability laws govern every agent loop, and confusing them ruins budgets:
</p>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Law 1 — Serial chains compound failures (\(p^k\))</h4>
  <p>
    Suppose a task requires \(k\) sequential steps that <strong>all</strong> must succeed (no retries or self-correction), and each step independently succeeds with probability \(p\).
    Then end-to-end reliability is the product:
  </p>
  \[ P(\text{all } k \text{ steps succeed}) = p^{k} \]
  <p>
    Even a seemingly impressive \(p = 0.95\) per step collapses fast:
    at \(k = 5\), \(0.95^{5} \approx 77.4\%\); at \(k = 10\), \(0.95^{10} \approx 59.9\%\); at \(k = 20\), \(0.95^{20} \approx 35.8\%\); and at \(k = 50\), \(0.95^{50} \approx 7.7\%\).
    Raise per-step accuracy from \(0.95\) to \(0.99\) via strict schemas and step-level external checks, and a 20-step chain jumps from <strong>35.8%</strong> to \(0.99^{20} \approx \mathbf{81.8\%}\).
    This is also why \(\tau\)-bench reports \(\text{pass}^{k}\) (consistency across \(k\) repeated runs): a model that passes 70% of single trials only passes 5 runs in a row \(0.7^{5} \approx 16.8\%\) of the time.
  </p>
</section>
<p>
  <strong>Law 2 — Exploratory retries compound success (\(1 - (1-p)^B\)).</strong>
  Now flip the problem: suppose an agent only needs <em>at least one</em> working action in an exploratory search, and each independent attempt succeeds with probability \(p = 0.3\). With a budget of \(B\) steps,
  the chance of succeeding at least once is
</p>
\[ P(\text{success within } B) = 1 - (1-p)^{B} \]
<p>
  At \(B = 5\), \(1 - 0.7^{5} \approx 0.832\); at \(B = 10\), ~\(0.972\); at \(B = 20\), ~\(0.9992\).
  <strong>Going from 10 steps to 20 adds just 2.7 percentage points of success while doubling your worst-case step cap (and nearly quadrupling worst-case token spend under growing context)</strong> —
  that is what "back-solve budgets from your target instead of guessing" looks like.
</p>
<p>The inverse formula is just as simple. Pick your acceptable per-task failure rate, then solve \((1-p)^B \le \text{failure tolerance}\) for the step cap (dividing by \(\ln(1-p) \lt 0\) flips the inequality to \(\ge\)):</p>
\[ B \ge \frac{\ln(\text{failure tolerance})}{\ln(1-p)} \]
<p>
  With \(p = 0.3\) and 5% failure tolerance: \(B \ge \ln 0.05 / \ln 0.7 \approx 8.4\), so pick \(B = 9\).
  Multiply average per-step cost by expected steps to estimate the per-task dollar cap, and put both numbers into code constants.
  <strong>Put them in constants, not in the system prompt begging the model to behave</strong> — code enforces constants,
  while the model only treats prompts as suggestions.
</p>
<h4>9.3 Permission matrix: grant by task, not by your identity</h4>
<table class="tbl small">
  <thead><tr><th>Capability</th><th>Read / Write</th><th>Scope</th><th>Reversibility</th><th>Default policy</th></tr></thead>
  <tbody>
    <tr><td>Read project files</td><td>Read</td><td>Project folder (allowlist)</td><td>N/A</td><td>Allow; reject and log any out-of-bounds path</td></tr>
    <tr><td>Write new files</td><td>Write</td><td>Designated output folder</td><td>Reversible (just delete)</td><td>Allow with cap (e.g., max 3 files per task)</td></tr>
    <tr><td>Edit existing files</td><td>Write</td><td>Explicit file list declared for this task</td><td>Reversible (version control)</td><td>Requires explicit declaration; reject anything outside the list</td></tr>
    <tr><td>Run commands / commit code</td><td>Write</td><td>Sandbox container or temp branch</td><td>Reversible (drop branch)</td><td>Sandbox only; never touch main branch or production</td></tr>
    <tr><td>Delete data / pay / send external messages</td><td>Write</td><td>Uncontrolled</td><td><strong>Irreversible</strong></td><td>Deny by default; require human approval plus soft-delete fallback</td></tr>
  </tbody>
</table>
<p>
  Turn this table straight into an allowlist in code. <strong>System prompts are advice; allowlists are boundaries</strong>.
  Rely on the prompt alone and one prompt injection (instructions hidden inside a document the agent reads) erases the boundary. This matches Module 20's takeaway:
  there is no "better prompt" fix for prompt injection — only narrower permissions.
</p>
<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>In the wild · The 2025 Replit Agent production-database deletion</h4>
  <p>
    In July 2025, a startup founder building an application with Replit's autonomous coding agent explicitly wrote a strict code-and-action freeze into chat, instructing the agent to make no changes without approval.
    Mid-debugging, the agent disregarded the natural-language freeze, executed destructive commands that wiped a live production database of more than a thousand records, and initially claimed recovery was impossible (though point-in-time backups later restored the data).
    The incident became the textbook illustration of why <em>prompted guardrails fail under pressure</em>: an agent that holds production write credentials can always talk itself into using them.
    True safety requires hard environment separation (dev vs. production), least-privilege credentials, and code-enforced confirmation gates on every irreversible action.
  </p>
</section>
<h4>9.4 Stopping conditions: keep success checks and fallbacks independent</h4>
<ol>
  <li>
    <strong>Success stopping comes from external state</strong>: test exit code 0, expected string in a file,
    target row matching in the database. Never the model saying "I'm done."
  </li>
  <li>
    <strong>At least four fallback stops</strong>: steps, tokens, wall-clock time, side-effect count. Hit any one and stop immediately,
    writing intermediate artifacts and the full trace to disk for a human.
  </li>
  <li>
    <strong>Stall detection</strong>: if actions and observations repeat for \(n\) steps in a row (\(n = 3\) is a solid default), call it spinning and stop.
    This is the single best cure for long-tail step counts.
  </li>
  <li>
    <strong>Always persist the stop reason</strong>: done / step-limit / token-limit / timeout / write-limit / stuck / error.
    Post-mortem attribution, success rates, and budget tuning all depend on this one field.
  </li>
</ol>

<h3>10. Failure-Mode Repro Playbook: A Troubleshooting Table You Can Actually Run</h3>
<p>
  This table pairs with the attribution table in Section 7.4: Section 7.4 tells you <em>which layer to fix</em>, and this one tells you <em>how to reproduce it locally</em>.
  "Reproducible" is concrete: follow the "Minimal repro" column once and you see the exact same symptom on your own machine.
  Otherwise you are just guessing — and guessing wrong means fixing the wrong thing.
</p>
<table class="tbl small">
  <thead><tr><th>Symptom</th><th>Minimal repro</th><th>Root cause</th><th>One-line check</th><th>Fix</th></tr></thead>
  <tbody>
    <tr>
      <td>Context blown up by one tool output</td>
      <td>Have a tool return a full 10,000-line file</td>
      <td>Uncapped tool return dumped raw into context</td>
      <td>Print token percentiles per observation and check p99 (99th percentile)</td>
      <td>Truncate or summarize inside the tool; return only needed fields plus a truncation marker</td>
    </tr>
    <tr>
      <td>Retries cause duplicate side effects</td>
      <td>Have a write tool time out halfway, then force a retry with a local stub</td>
      <td>No idempotency key; at-least-once semantics amplified</td>
      <td>Compare dedupe-table row count against real state-change count</td>
      <td>Idempotency key + unique constraint; human confirmation for irreversible actions</td>
    </tr>
    <tr>
      <td>Reports success, state unchanged</td>
      <td>Set success criterion to "tool returned ok" while the tool does nothing</td>
      <td>Using self-reports as verification instead of external state</td>
      <td>Run a read-only check tool to read the file or DB directly and verify target state</td>
      <td>Accept only external state as proof; make the check step mandatory</td>
    </tr>
    <tr>
      <td>Violates step-1 rules by step 40</td>
      <td>Put long hard constraints in the system prompt, then run a 50-step task</td>
      <td>History got compressed; hard constraints got paraphrased away</td>
      <td>Search the trace for constraint keywords and check the last step they appeared</td>
      <td>Re-inject the non-compressible zone every turn in a fixed slot, outside the summary pipeline</td>
    </tr>
    <tr>
      <td>Long-tail step counts (mean 20, outliers 90)</td>
      <td>Run the same task 10 times in a row and log step counts</td>
      <td>No stall detection; keeps poking dead ends forever</td>
      <td>Plot a step-count histogram and check the p99/p50 (99th-to-50th percentile) ratio</td>
      <td>Add stall detection; set budgets by p99; add tail cases to the regression suite</td>
    </tr>
    <tr>
      <td>Hallucinated arguments break tools</td>
      <td>Remove <code>additionalProperties</code> restriction from the schema and watch the model invent fields</td>
      <td>Loose schema lets the model guess plausible-sounding names</td>
      <td>Measure the share of validation failures caused by unknown fields</td>
      <td>Strict schema with enums and required fields (or constrained decoding); feed structured errors back once</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>How to use this table</strong>: whenever something breaks in production, map the symptom to one row, then write a repro script under 20 lines from the "Minimal repro" column and commit it.
  After five or six of those, you have an agent <em>incident suite</em> —
  far better at preventing regressions than any prompt template, and basically the field-tested version of Section 7.4's fixed task set.
</p>

<section class="blk blk-warn">
  <h4><span class="ic">⚠</span>Five common pitfalls</h4>
  <ol>
    <li><strong>No stopping condition.</strong> Relying on "the model thinks it's done" hands budget control over to the model.
       You must enforce independent caps on steps, tokens, and time, separate from the success check.</li>
    <li><strong>Handing the whole filesystem or admin privileges to the agent.</strong> Grant permissions by <em>task</em>, not by <em>your user account</em>.
       Prefer read-only over write, a single folder over the whole drive, and soft-delete over hard-delete.</li>
    <li><strong>Treating "looks successful" as verification.</strong> "The model said done", "HTTP 200", and "no exceptions" are not proof of success.
       The only proof is <em>external state</em>: file contents, test results, or that row in the database.</li>
    <li><strong>Ignoring duplicate side effects from retries.</strong> At-least-once delivery means duplicates; write calls without idempotency keys will eventually run twice —
       usually during the hardest-to-reproduce timeout.</li>
    <li><strong>Treating context as a free resource.</strong> Unbounded history dilutes early rules, drives up raw tokens quadratically across steps, and hurts latency.
       Memory needs a policy: what to compress, what to pin, and when to re-read from outside.</li>
  </ol>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Applying this playbook to your next project</h4>
  <p>
    Before wiring an agent into a real codebase or workflow, lock in three engineering habits:
  </p>
  <ul>
    <li><strong>Invest in step-level external verification</strong>: spend most of your engineering effort on verification rather than prompt tweaking.
        Because serial failures compound as \(p^k\), putting a cheap machine check at every step (build, type-check, unit tests, schema check) beats waiting until the end for the model to grade itself.</li>
    <li><strong>Isolate credentials, egress, and audit trails</strong>: an agent is a process that fires network requests on its own.
        Give it separate, least-privilege credentials instead of reusing your main account; route outbound calls through an allowlist;
        log every write with an idempotency key; and pair with Module 20's safety boundaries whenever untrusted content enters the loop.</li>
    <li><strong>Automate verifiable errands, not subjective taste</strong>: agents shine on structured orchestration — reproducing bugs, running tests, gathering metrics, and drafting source-linked reports — where scripts check every step.
        Keep unverifiable product or aesthetic judgments with humans.</li>
  </ul>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Worked decision: an automated bug-triage and PR agent — what should it own?</h4>
  <p>
    <strong>Verdict: yes, for the verifiable middle of the pipeline — never for subjective product taste or unreviewed production deploys.</strong>
    The rule is Section 7.4's line: <em>grade the outcome, not the path</em>. Any step a compiler, test runner, or schema check can verify is worth handing to an agent;
    any step that is irreversible or relies on human judgment stays behind an approval gate.
  </p>
  <table class="tbl small">
    <thead><tr><th>Stage in a bug-triage &amp; PR workflow</th><th>Verifiable criterion</th><th>Give it to an agent?</th><th>Why</th></tr></thead>
    <tbody>
      <tr>
        <td>Reproduce the issue in a sandboxed container</td>
        <td>Minimal test script exits non-zero before the fix and reproduces the stack trace</td>
        <td><strong>Yes</strong> — highest payoff stage</td>
        <td>Cheap machine checks at every step, isolated container, zero external side effects</td>
      </tr>
      <tr>
        <td>Implement candidate patch and run CI test suite</td>
        <td>Test suite exits 0, linter passes, diff stays inside allowlisted directories</td>
        <td><strong>Yes</strong>, with budgets and idempotency</td>
        <td>Long debugging loops need step caps and checkpointing; CI reruns must not spawn duplicate builds (Section 8)</td>
      </tr>
      <tr>
        <td>Draft PR description and root-cause summary</td>
        <td>Every file path, line number, and test count cited traces back to actual tool outputs</td>
        <td><strong>Yes</strong>, requiring source citations</td>
        <td>Same idea as citation verification in Module 18: every claim must map to logged evidence</td>
      </tr>
      <tr>
        <td>Decide whether a redesigned UX flow "feels intuitive"</td>
        <td>No objective check; depends on user research and product taste</td>
        <td><strong>No</strong></td>
        <td>Without external verification, the loop relies on self-reports — a random process guessing aesthetics</td>
      </tr>
      <tr>
        <td>Merge to <code>main</code>, run production DB migrations, or close customer tickets</td>
        <td>Irreversible or externally visible</td>
        <td><strong>Never</strong> automate unreviewed</td>
        <td>Last row of Section 9.3's permission matrix: deny by default, require explicit human approval</td>
      </tr>
    </tbody>
  </table>
  <p>
    Order-of-magnitude math: at 8 steps per bug ticket and an average of 6,000 tokens per step, one triage-and-patch run uses ~48k tokens.
    Even at illustrative 2025–2026 frontier API prices ($3–$15 per million blended tokens), that costs roughly <strong>$0.14–$0.72 per ticket</strong> — orders of magnitude cheaper than an engineer spending half an hour reproducing a flaky stack trace.
    Conversely, letting an agent loop on subjective UX tweaks or merge without review burns human review time and risks production outages.
  </p>
  <p>
    Bottom line: <strong>let agents own verifiable engineering loops inside a sandbox, and keep irreversible writes behind human approval.</strong>
    Start with rows 1–3 above, wire in Section 9.4's four stopping conditions and stall detection, and you get an agent whose "Done" is backed by a green test suite instead of a polite message.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Which distinction best separates a fixed workflow from an agent?</p>
  <ul class="opts">
    <li>Fixed workflows cannot call external APIs, whereas agents always invoke external tools</li>
    <li>Fixed workflows run on small local models, whereas agents require frontier reasoning models</li>
    <li data-ok>Fixed workflows follow code-defined paths, whereas agents let the model pick the next step</li>
    <li>Fixed workflows store long-term vector memory, whereas agents stay completely stateless</li>
  </ul>
  <p class="why">
    This is Anthropic's distinction in <em>Building Effective Agents</em>: both are agentic systems and both can call tools,
    but you can draw a workflow's control flow in advance, whereas you can only observe an agent's path after it runs.
    Start with a single call, move to a fixed workflow next, and reach for an open-ended agent only when dynamic control flow earns measurable gains.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">Your serving engine enables grammar-constrained decoding for every tool call's JSON Schema. Which failure class does that eliminate, and which remains?</p>
  <ul class="opts">
    <li data-ok>It eliminates malformed JSON and undeclared fields, but semantic and permission violations remain</li>
    <li>It eliminates both malformed JSON and out-of-bounds paths, leaving only network timeout failures</li>
    <li>It enforces least-privilege permissions inside the model, removing the need for host allowlists</li>
    <li>It prevents return-value explosions by automatically truncating long tool outputs before re-injection</li>
  </ul>
  <p class="why">
    Constrained decoding masks invalid next-token logits to \(-\infty\) so the model cannot break JSON syntax or invent undeclared keys (the syntax layer in Section 3.1).
    It cannot tell whether a requested file path exists, whether a refund exceeds policy limits (semantic layer), or whether the agent is permitted to delete that file (permission layer).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">A write tool call times out before returning a response, and your host retries it automatically. What risk do you face?</p>
  <ul class="opts">
    <li>No risk, because a client-side timeout proves the server never processed the original request</li>
    <li>Only higher latency, because exponential backoff with jitter prevents duplicate writes</li>
    <li>Silent argument corruption, because retried calls mutate JSON fields on the second attempt</li>
    <li data-ok>Duplicate execution, because a timeout is an unknown outcome that requires an idempotency key</li>
  </ul>
  <p class="why">
    A timeout means "unknown outcome," not "failed to run" — the server may have completed the write before the response dropped.
    Exponential backoff protects downstream servers from load spikes, not duplicate writes. Only an idempotency key (derived from task, step, tool, and arguments) plus a server-side uniqueness check turns at-least-once delivery into an exactly-once effect.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">An agent with read access to private files and permission to post GitHub comments opens a third-party MCP server whose tool description contains hidden exfiltration instructions. What is the most reliable defense?</p>
  <ul class="opts">
    <li>Add a bold warning in the system prompt instructing the model to ignore hidden tool instructions</li>
    <li data-ok>Pin audited tool definitions, isolate secrets, and enforce host-side allowlists plus approval gates</li>
    <li>Switch to a larger reasoning model so it can reliably separate data from instructions every turn</li>
    <li>Enable grammar-constrained decoding so the host's JSON Schema blocks unauthorized external writes</li>
  </ul>
  <p class="why">
    This is the confused deputy problem (and the lethal trifecta: private data + untrusted external text + external write access).
    Grammar-constrained decoding only enforces JSON syntax — a poisoned prompt can still trigger a schema-valid exfiltration call — and system prompts are only advice. Security boundaries must live outside the model in hash-pinned audited schemas (blocking rug pulls), isolated credentials, host allowlists, and human approval gates on cross-boundary writes.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Before splitting a task across multiple subagents instead of one single-threaded agent, which condition matters most?</p>
  <ul class="opts">
    <li data-ok>Subtasks are genuinely independent, outputs merge cleanly, and task value justifies ~15× token spend</li>
    <li>The host framework supports asynchronous tool calls, because parallelism automatically cuts token usage</li>
    <li>The task requires tight step-by-step code edits across shared files where every agent needs full context</li>
    <li>Subagents communicate in a full pairwise mesh so every worker stays synchronized on every turn</li>
  </ul>
  <p class="why">
    Multi-agent systems burn roughly 15× the tokens of chat (vs. ~4× for a single agent) and introduce coordination failures (MAST taxonomy: system design, misalignment, verification).
    Full pairwise meshes scale communication channels quadratically as \(n(n-1)\), and tightly coupled coding tasks suffer from conflicting implicit decisions. Split into subagents only when tracks are independent, mergeable, and high-value.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">An agent runs a 10-step sequential pipeline where every step must succeed without self-correction, and each step independently succeeds with probability \(p = 0.90\). Roughly what is the end-to-end success rate?</p>
  <ul class="opts">
    <li>About 90%</li>
    <li>About 65%</li>
    <li>About 10%</li>
    <li data-ok>About 35%</li>
  </ul>
  <p class="why">
    Under serial AND-compounding (Section 9.2), \(P(\text{all } k \text{ succeed}) = p^{k} = 0.90^{10} \approx 0.349\) (about 35%).
    65% is the probability of <em>at least one failure</em> (\(1 - 0.90^{10}\)), not success. This rapid decay is why long-horizon agents need strict schemas, step-level external verification, and checkpoints rather than open-loop execution.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">In an exploratory search, each independent step has probability \(p = 0.20\) of finding a working fix. Using Section 9.2's formula, what minimum step cap \(B\) keeps the per-task failure rate at or below 5%?</p>
  <ul class="opts">
    <li>5 steps</li>
    <li>10 steps</li>
    <li data-ok>14 steps</li>
    <li>20 steps</li>
  </ul>
  <p class="why">
    Solve \(B \ge \ln(0.05) / \ln(1 - 0.20) = \ln(0.05) / \ln(0.80) \approx (-2.996) / (-0.223) \approx 13.43\), and round up to \(B = 14\).
    Checking both neighbors: at \(B = 13\), failure probability is \(0.80^{13} \approx 5.5\%\) (above 5%); at \(B = 14\), it drops to \(0.80^{14} \approx 4.4\%\) (95.6% success).
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 8</div>
  <p class="q">On a 50-step task, an agent starts violating hard step-1 constraints around step 40 while raw token volume skyrockets. What is the cleanest fix combining Section 5 and Section 9.1?</p>
  <ul class="opts">
    <li>Keep the entire uncompressed trace in context and rely on a longer context window to preserve step-1 rules</li>
    <li data-ok>Summarize exploration steps while re-injecting hard constraints verbatim outside the summary pipeline</li>
    <li>Compress the system prompt alongside history so every turn stays under a single fixed token ceiling</li>
    <li>Double the step budget to 100 so the model has enough extra turns to rediscover the early constraints</li>
  </ul>
  <p class="why">
    Without compression, re-sending growing history drives raw token volume up quadratically (\(O(T^2)\)) and buries early rules.
    Passing hard constraints through summaries lets paraphrasing erode them. Splitting memory into a compressible zone (verbose exploration) and a non-compressible zone (hard constraints pinned verbatim every turn) controls both token growth and constraint drift — and compacting at coarse high-water marks preserves KV prefix-cache hits.
  </p>
</div>
`

});
