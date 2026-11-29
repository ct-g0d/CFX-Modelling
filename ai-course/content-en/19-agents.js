/* content-en/19-agents.js — Module 19: Agent Systems */

COURSE.registerEn({

  id: "m19",

  title: "Agent Systems",

  tags: ["Advanced", "Agents", "Practical"],

  body: String.raw`
<p class="lead">
  In the first nineteen modules, the model was always "called once, returns one answer." This module is about what happens when you put a model inside a <strong>stateful loop</strong>:
  it can read files, call APIs, run tests, retry on failure, and reflect on its own mistakes — and it can also loop forever, delete the wrong file, or mistake "looks done" for actually done.
  Most of agent engineering is not writing prompts. It is designing the <em>boundaries of the loop</em>: what it is allowed to do, how much it can spend, and when it must stop and ask a human.
</p>

<h3>1. 5 Tool calling is not magic: it is a verifiable protocol</h3>
<div class="flow">
  <div class="nd hi">Model outputs JSON</div><div class="ar">→</div>
  <div class="nd">Host validates schema</div><div class="ar">→</div>
  <div class="nd">Run tool</div><div class="ar">→</div>
  <div class="nd">Return result or error</div><div class="ar">→</div>
  <div class="nd hi">Model picks next step</div>
</div>
<p>
  The model itself only generates text; reading files, calling APIs, and running tests are all done by the host program. So practical agent design turns <strong>tool parameters, permissions, timeouts, retry counts, and success criteria</strong> into an explicit protocol instead of hoping the model "just understands."
  Get this loop working with a single read-only tool first, before touching file writes or multi-agent setups.
</p>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>Zero-prerequisite entry</h4>
  <p>
    <strong>One-sentence analogy</strong>: a single Q&amp;A call is like <em>a consultant who answers one question</em>; an agent is like <em>an intern with a keycard</em> —
    they look things up, call endpoints, edit files, and retry when something breaks. As capability scales up, <strong>the room for mistakes scales up right alongside it</strong>.<br />
    <strong>Intuition to build in this lecture</strong>: an agent's complexity does not come from the model; it comes from the <em>loop</em> and <em>side effects</em>.
    Anything you can write as a fixed workflow should not be an agent — even the teams pushing agents hardest give that exact advice.<br />
    <strong>After reading, you can answer</strong>: what five parts must an agent loop have? Why do retries create duplicate side effects?
    When does a multi-agent setup perform <em>worse</em> than a single agent? Why do you need a fixed task set for regression testing?
  </p>
</section>

<section class="blk blk-q">
  <h4><span class="ic">◆</span>Question</h4>
  <p>
    You give an agent a task: "Fill in missing glossary terms across all modules in ai-course, run <code>node --check</code>, and commit."
    It runs 47 steps, burns 3.2 M tokens, edits 9 files, and finishes by saying "Done" in chat.
  </p>
  <p>
    <strong>You have to answer one question: is it actually done, and how do you know?</strong>
    If your only evidence is the model saying "Done", you did not ship an agent — you shipped a
    <em>self-reporting random process</em>. The rest of this module is about turning that into a real system.
  </p>
</section>

<h3>2. Definition: Model + Tools + Loop + Memory + Stopping Condition</h3>
<p class="bridge">
  <strong>From the last section</strong>: we framed tool calling as a verifiable protocol.
  <strong>One thing added here</strong>: a workable engineering definition of an "agent" — a combination of five parts.
  <strong>How to read it</strong>: memorize those five parts (model / tools / loop / memory / stopping condition); every section after this zooms in on one of them.
</p>
<p>
  In engineering terms, an agent is not a "smarter model" — it is a combination of five parts:
  <strong>model</strong> (the decision-maker), <strong>tools</strong> (the way to read or change the world),
  <strong>loop</strong> (feeding tool results back into the model), <strong>memory</strong> (carrying state across steps),
  and <strong>stopping condition</strong> (when to halt). Drop any one and the system breaks:
  no stopping condition means an infinite loop, no memory means starting from scratch every step, and no tools reduces it to plain chat.
</p>
<p>
  Anthropic's engineering post gives a handy split (<a href="https://www.anthropic.com/engineering/building-effective-agents" target="_blank" rel="noopener">Building effective agents</a>, 2024-12-19):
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
  <p>Action \(a_t\) is either a tool call or a stop action. The loop runs inside a budget \(B\):</p>
  \[ t^\star = \min\{\, t : \mathrm{done}(s_t) = 1 \ \text{or}\ t = B \,\} \]
  <p>Both stopping conditions must exist and stay independent: <strong>success stopping</strong> comes from a verifiable predicate \(\mathrm{done}\),
  and <strong>fallback stopping</strong> comes from budget \(B\) (steps, tokens, wall-clock time, dollars, or side-effect count can all be \(B\)).
  Write only the first and an impossible task runs forever; write only the second and a finished task keeps burning money until the cap hits.</p>
  <p>The upper bound on cost is straightforward: \(\mathbb{E}[C] \le \sum_{t=1}^{B} c_t\). What people actually miss is <strong>variance</strong> —
  two runs of the exact same task can differ in step count by an order of magnitude, so budgets must be set for the worst case, not the average case.</p>
</section>
<div class="flow">
  <div class="nd hi">Goal + acceptance criteria</div><div class="ar">→</div>
  <div class="nd">Model picks next step</div><div class="ar">→</div>
  <div class="nd">Tool call (has side effects)</div><div class="ar">→</div>
  <div class="nd">Feed observation back</div><div class="ar">→</div>
  <div class="nd">Reachability check: can this be verified?</div><div class="ar">→</div>
  <div class="nd">Continue / stop / hand to human</div>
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
  <strong>From the last section</strong>: we defined an agent as five parts — model + tools + loop + memory + stopping condition.
  <strong>One thing added here</strong>: the only one of those five that can change the world — tool calling — and how to keep it safe.
  <strong>How to read it</strong>: follow the order "schema validation → least privilege → retries and idempotency"; those three are the foundation for every engineering detail that follows.
</p>
<p>
  On June 13, 2023, OpenAI added function calling to its API
  (<a href="https://openai.com/index/function-calling-and-other-api-updates/" target="_blank" rel="noopener">Function calling and other API updates</a>).
  Since then, "the model outputs structured arguments and the host runs them" has been the standard interface. The mechanism is simple, yet every step has a trap:
</p>
<div class="flow">
  <div class="nd">Tool definition (JSON Schema)</div><div class="ar">→</div>
  <div class="nd hi">Model outputs arguments</div><div class="ar">→</div>
  <div class="nd">Validate / fill / reject</div><div class="ar">→</div>
  <div class="nd hi">Host executes (real side effects)</div><div class="ar">→</div>
  <div class="nd">Feed result back (truncate / summarize)</div>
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
  <li><strong>The description is a prompt</strong>. The descriptions of <code>read_module</code> and <code>write_module</code> must make the boundary obvious at a glance for both humans and the model.
      Vague tool descriptions send agents completely off the rails.</li>
  <li><strong>Constrain parameters with schemas</strong>: enums beat free-form strings, and <code>additionalProperties: false</code> blocks half of all hallucinated fields.</li>
  <li><strong>Make the interface as narrow as possible</strong>. Anthropic noted that their SWE-bench agent kept messing up relative paths; once they changed the tool to accept <em>absolute paths only</em>,
      the model stopped making that mistake altogether — classic mistake-proofing (poka-yoke).</li>
</ol>
<h4>2.1 Three layers of validation — skip one and things break</h4>
<table class="tbl small">
  <thead><tr><th>Layer</th><th>What it checks</th><th>Failure example</th><th>How to handle</th></tr></thead>
  <tbody>
    <tr><td>Syntax layer</td><td>Valid JSON, types, enums, required fields</td><td>Nonexistent field in arguments</td><td>Return a structured error and let the model fix it once; stop after two failures in a row</td></tr>
    <tr><td>Semantic layer</td><td>Business rules: path exists, amount within cap, state allows it</td><td>File to delete is not on the allowlist</td><td>Reject clearly and state why; never "guess what the user meant"</td></tr>
    <tr><td>Permission layer</td><td>Is this call allowed to do <em>this action</em> on <em>this object</em>?</td><td>Write operation requested during a read-only task</td><td>Deny by default; elevating permissions requires explicit approval</td></tr>
  </tbody>
</table>
<h4>2.2 Idempotency: retries will create duplicates</h4>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Why "at-least-once" guarantees duplicates</h4>
  <p>Suppose a single attempt succeeds with probability \(p\) (with independent trials). The expected number of attempts until success is</p>
  \[ \mathbb{E}[\text{attempts}] = \frac{1}{p} \]
  <p>
    What really hurts is a <strong>false failure</strong>: the request actually succeeded on the server, but the response timed out or got dropped.
    Retrying now runs the same side effect a second time. At \(p = 0.9\), averaging 1.11 attempts looks harmless;
    if the side effect is "send an email", "charge a card", or "open a PR", a duplicate is an incident.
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
<h4>2.3 MCP: standardizing how tools plug in</h4>
<section class="blk blk-eco">
  <h4><span class="ic">◈</span>What is the Model Context Protocol?</h4>
  <p>
    Anthropic open-sourced MCP on <strong>November 25, 2024</strong> as an open standard for connecting AI assistants to the systems where data lives,
    replacing custom one-off connectors for every data source with a single protocol
    (<a href="https://www.anthropic.com/news/model-context-protocol" target="_blank" rel="noopener">Introducing the Model Context Protocol</a>).
    The spec compares it to the <em>Language Server Protocol</em>: just as LSP freed editors from writing separate support for each language, MCP aims to free AI apps from writing separate integrations for every tool.
  </p>
  <table class="tbl small">
    <thead><tr><th>Element</th><th>Details (per the 2025-06-18 spec)</th></tr></thead>
    <tbody>
      <tr><td>Message format</td><td>JSON-RPC 2.0, stateful connections, two-way capability negotiation</td></tr>
      <tr><td>Roles</td><td><strong>Host</strong> (the LLM app initiating connections), <strong>Client</strong> (the connector inside the host), <strong>Server</strong> (the side exposing context and capabilities)</td></tr>
      <tr><td>Server provides</td><td><strong>Tools</strong> (callable functions), <strong>Resources</strong> (context and data), <strong>Prompts</strong> (templated messages and workflows)</td></tr>
      <tr><td>Client provides</td><td><strong>Sampling</strong> (server-initiated LLM calls), <strong>Roots</strong> (filesystem/URI boundaries), <strong>Elicitation</strong> (asking the user for missing info)</td></tr>
      <tr><td>Transport</td><td><strong>stdio</strong> (local subprocess) and <strong>Streamable HTTP</strong> (replaces HTTP+SSE from the 2024-11-05 spec)</td></tr>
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
<h4>2.4 Typical failure modes in the tool layer</h4>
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
  Planning solves one problem: <em>when you do not know how many steps a task will take, how do you interleave "thinking" and "doing"?</em>
  Four main patterns have emerged, and their differences come down almost entirely to cost and variance.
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
      <td>Simulatable subtasks, rollbackable failures, generous budget</td>
    </tr>
  </tbody>
</table>
<p>A few empirical results you can cite directly (using each original paper's reported numbers):</p>
<ul>
  <li>
    <strong>ReAct</strong> (Yao et al., <a href="https://arxiv.org/abs/2210.03629" target="_blank" rel="noopener">arXiv:2210.03629</a>, 2022)
    beat imitation learning and RL baselines on two interactive decision benchmarks: <strong>+34%</strong> absolute success rate on ALFWorld and <strong>+10%</strong> on WebShop,
    using only one or two in-context examples. Its main gain is not being "smarter", it is <em>using external observations to suppress hallucination and error propagation</em>.
  </li>
  <li>
    <strong>Reflexion</strong> (Shinn et al., <a href="https://arxiv.org/abs/2303.11366" target="_blank" rel="noopener">arXiv:2303.11366</a>, 2023)
    updates zero weights — it just stores verbal reflections in episodic memory — and reported <strong>91% pass@1</strong> on HumanEval,
    versus 80% for the prior best (GPT-4) it compared against.
  </li>
  <li>
    <strong>Plan-and-Solve</strong> (Wang et al., <a href="https://arxiv.org/abs/2305.04091" target="_blank" rel="noopener">arXiv:2305.04091</a>, ACL 2023)
    put "make a plan first, then execute subtasks" into a zero-shot prompt, consistently beat zero-shot CoT across ten datasets, and identified three error types in zero-shot CoT:
    calculation errors, missing steps, and semantic misunderstandings.
  </li>
  <li>
    <strong>LATS</strong> (Zhou et al., <a href="https://arxiv.org/abs/2310.04406" target="_blank" rel="noopener">arXiv:2310.04406</a>, 2023)
    wired Monte Carlo tree search into LM reasoning and acting, using the LM itself as value function and reflector,
    reporting <strong>92.7%</strong> pass@1 with GPT-4 on HumanEval.
  </li>
</ul>
<section class="blk blk-m">
  <h4><span class="ic">∑</span>Cost of tree search: count the nodes before picking a paradigm</h4>
  <p>A full tree with branching factor \(b\) and depth \(d\) has this many nodes:</p>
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
  <strong>From the last section</strong>: you know the main planning paradigms and what each one costs.
  <strong>One thing added here</strong>: when a task runs long and the history no longer fits — how to store memory in layers.
  <strong>How to read it</strong>: map out the four layers ("short-term context / summary compression / external retrieval / skill library") and check which kind of forgetting each one solves.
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
  </p>
</section>
<p>
  Anthropic's write-up on their multi-agent research system gives two memory practices you can copy straight away
  (<a href="https://www.anthropic.com/engineering/multi-agent-research-system" target="_blank" rel="noopener">How we built our multi-agent research system</a>, 2025-06-13):
  <strong>(1) save the plan to external memory</strong> — because context gets truncated past the window, and the plan must not get lost;
  <strong>(2) have subagents write artifacts to the filesystem and return only lightweight references</strong> — avoiding "game of telephone" degradation and duplicate token billing when long outputs pass across layers.
</p>
<p>
  One last point people overlook: <strong>writing to memory has a cost</strong>. Ungoverned external memory turns into a junk drawer —
  retrieved snippets contradict each other, and the agent ping-pongs between two versions. Every write should carry at least three fields: source, timestamp, and scope.
</p>

<h3>6. Multi-Agent Systems: Division of Labor vs. Communication Cost</h3>
<p class="bridge">
  <strong>From the last section</strong>: you know how to layer a single agent's memory.
  <strong>One thing added here</strong>: splitting work across multiple agents — where the gains come from, and where the costs come from.
  <strong>How to read it</strong>: start with the two communication formulas (star \(2(n-1)\) vs. mesh \(n(n-1)\)), then decide if your task is worth splitting — most tasks are not.
</p>
<p>
  Start with communication overhead. With \(n\) subagents sharing one coordinator versus talking pairwise, the number of message channels is:
</p>
\[ M_{\text{hub}} = 2(n-1), \qquad M_{\text{mesh}} = n(n-1) \]
<p>
  At \(n = 6\), that is 10 channels vs. 30; at \(n = 12\), it is 22 vs. 132.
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
    <li><strong>Token cost</strong>: ordinary agents use about <strong>4x</strong> the tokens of chat interactions, and multi-agent systems use about <strong>15x</strong>.</li>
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
      (<a href="https://arxiv.org/abs/2503.13657" target="_blank" rel="noopener">arXiv:2503.13657</a>, 2025)
      opens by noting that despite the hype, multi-agent systems often deliver <strong>minimal performance gains</strong> on common benchmarks.
      They collected <strong>over 1,600</strong> annotated traces across 7 popular multi-agent frameworks,
      built the <strong>MAST</strong> failure taxonomy from manual analysis of 150 traces (inter-annotator kappa = 0.88),
      and found <strong>14 failure modes</strong> grouped into three categories: <em>system design issues</em>, <em>inter-agent misalignment</em>, and <em>task verification</em>.
      Notice that only part of this is "the model is not smart enough" — <strong>most of it is orchestration and verification</strong>.
    </li>
    <li>
      <strong>Engineering stance</strong>: Cognition's Walden Yan, in <em>Don't Build Multi-Agents</em>
      (<a href="https://cognition.com/blog/dont-build-multi-agents" target="_blank" rel="noopener">2025-06-12</a>), lays down two principles:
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
    <tr><td>Economics</td><td>Task value justifies ~15x the tokens</td><td>Low-value, high-frequency tasks</td></tr>
    <tr><td>Verifiability</td><td>Objective criteria (tests, citation checks)</td><td>Only humans can eyeball "whether it's good"</td></tr>
  </tbody>
</table>
<p>
  <strong>One-sentence summary: multi-agent mainly buys you "parallelism" and "separate context windows", not "more intelligence."</strong>
  If your gains come from spending more tokens to think harder, try a single agent with more turns first — it is cheaper, easier to debug, and simpler to regression-test.
</p>

<h3>7. Engineering and Evaluation: Trace, Sandbox, Budgets, HITL</h3>
<p>
  An agent is a <strong>long-running stateful process</strong>, so its failure modes look much more like distributed systems problems than ML problems.
  Four things need answers before you ship:
</p>
<h4>6.1 Observability: no trace, no debugging</h4>
<p>
  When single-shot Q&amp;A fails, glancing at the input and output is enough. When an agent fails on step 47, you need to know <em>which step went sideways</em>.
  The bare minimum is a full trace: every step's model input (or hash), tool call emitted, raw tool response,
  latency and token count, and stopping reason. Anthropic found that when users report "it missed obvious information,"
  without a trace it is impossible to tell whether the search query was weak, the source was bad, or the tool crashed.
</p>
<h4>6.2 Budgets and sandboxing</h4>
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
  In practice, at minimum: restrict filesystem access to the project folder, allowlist outbound network hosts, issue least-privilege credentials,
  and soft-delete before hard-deleting. This ties directly into Module 24 (Networking, Proxies, and Credentials) —
  an agent usually runs under your own network identity, so when it oversteps, you overstep.
</p>
<h4>6.3 Human-in-the-loop (HITL) tiers</h4>
<div class="grid2">
  <div class="card">
    <h5>Fully automatic</h5>
    <p>Read-only search, drafting, running tests, formatting checks, writing to new files. Mistakes only cost rework.</p>
  </div>
  <div class="card">
    <h5>Human confirmation required</h5>
    <p>Editing existing files, opening PRs, sending external messages, calling paid APIs. Mistakes pollute state or cost money.</p>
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
<h4>6.4 Evaluation: fixed task set + failure attribution</h4>
<p>
  Agent evaluation uses the same playbook as Module 09, just with different metrics. Because there is no single valid path,
  <strong>grade the outcome, not the path</strong>: given a task description and acceptance criteria, only check whether the final state is right.
  Anthropic's habit is worth stealing: start early with <strong>about 20</strong> real usage queries —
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
  Section 2.2 explained why idempotency is mandatory. This section turns it into rules you can copy straight into code: classify errors first, pick backoff second,
  and cap side effects with idempotency keys last. Never reverse the order — adding retries before idempotency is planting landmines first and hunting for them later.
</p>
<h4>7.1 Classify first, retry second</h4>
<table class="tbl small">
  <thead><tr><th>Error class</th><th>Typical examples</th><th>Retryable?</th><th>Backoff policy</th><th>Counts toward budget?</th></tr></thead>
  <tbody>
    <tr>
      <td>Transient glitch</td><td>Connection timeout, 5xx, 429</td><td>Yes</td>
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
      <td><strong>Unknown outcome</strong></td><td>Timeout, connection dropped before response</td><td>Only if the action is idempotent</td>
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
<h4>7.2 Hand calculation: expected retry cost and duplicate probability</h4>
<p>Suppose a single try succeeds with probability \(p = 0.9\), and on failure you retry at most 2 more times (3 attempts total). The expected number of attempts is</p>
\[ \mathbb{E}_{\text{cap-3}}[\text{attempts}] = 0.9 + 2\times0.09 + 3\times0.01 = \frac{1 - 0.1^{3}}{0.9} \approx 1.110 \]
<p>
  Watch the subscript: that is the expectation <strong>capped at 3 tries</strong>. Compare it to the <strong>uncapped</strong> geometric expectation
  \(\mathbb{E}_{\text{uncap}}[\text{attempts}] = 1/p = 1/0.9 \approx 1.111\) —
  they differ by just 0.001. Practical takeaway: at \(p = 0.9\), capping retries at 3 loses almost zero success rate
  while cutting off the infinite-retry tail; the cap is not there to lower the mean, it is there to tame variance and worst-case cost.
</p>
<p>
  Spending roughly <strong>11%</strong> extra calls on average looks harmless. What matters is false failures:
  suppose <strong>2%</strong> of calls actually succeeded on the server, and only the response got lost on the way back.
  Across 1,000 write calls, that happens about <strong>20 times</strong>; without idempotency keys, you get ~20 duplicate side effects.
  That is the quantitative version of Section 2.2: <em>duplicates are not rare freaks — they are normal whenever timeouts happen</em>.
</p>
<p>
  Idempotency keys themselves have a collision probability. With a \(b\)-bit random key over \(N\) calls, the birthday approximation gives:
</p>
\[ P_{\text{collision}} \approx 1 - e^{-N^{2} / 2^{\,b+1}} \]
<p>
  At \(N = 10^{6}\) and \(b = 128\), \(N^{2}/2^{129} \approx 1.5 \times 10^{-27}\), effectively zero.
  At \(b = 32\), the same term is \(10^{12}/2^{33} \approx 116\), already saturated — keys collide constantly,
  so "a second write gets mistaken for already executed" and data vanishes silently. <strong>Using 128 bits (UUIDv4/UUIDv5, or a 32-hex-char hash) costs basically nothing and buys huge safety margin.</strong>
  Build the key from "task id + step id + tool name + argument hash": replays of the same step naturally hit the same key,
  while different tasks never stomp on each other.
</p>
<h4>7.3 How to set backoff parameters</h4>
<table class="tbl small">
  <thead><tr><th>Parameter</th><th>Common value</th><th>Why</th><th>Symptom when mis-tuned</th></tr></thead>
  <tbody>
    <tr><td>Per-call timeout</td><td>1.5–2x the tool's historical p99 latency</td><td>Too short causes fake failures and duplicates; too long stalls the whole loop</td><td>More duplicate side effects (too short); runaway wall-clock time (too long)</td></tr>
    <tr><td>Max attempts</td><td>3–5</td><td>At \(p = 0.9\), 3 tries already hits 1.11 expected calls; more gives tiny gain and high tail cost</td><td>Retry storms knocking downstream offline</td></tr>
    <tr><td>Backoff base</td><td>0.2–1 s, scaling by \(2^{\text{attempt}}\)</td><td>Gives downstream breathing room instead of hammering it immediately</td><td>Server hiccups turn into an avalanche</td></tr>
    <tr><td>Jitter</td><td>Add random noise on the scale of \(U(0, 0.1)\) s</td><td>Stops many clients from retrying in lockstep (thundering herd)</td><td>Periodic traffic spikes</td></tr>
    <tr><td>Circuit breaker</td><td>Disable tool after 5 straight failures; half-open after 30 s cooldown</td><td>Retrying against a dead downstream is pointless</td><td>Whole task spins uselessly on a guaranteed-failing tool</td></tr>
  </tbody>
</table>

<h3>9. Permissions, Budgets, and Stopping Conditions: Turning Boundaries into Executable Checklists</h3>
<p>
  Section 2.1 covered three layers of validation, and Section 6.2 covered budgets and sandboxes. Here they collapse into one question:
  <strong>if the model chooses every step itself, what actually guarantees it will neither overstep nor burn infinite money?</strong>
  The answer has to be allowlists, budget constants, and stopping conditions in your code — never polite requests in a prompt.
</p>
<h4>8.1 Hand calculation: the token ledger of a 47-step task</h4>
<p>
  Go back to the opening example: an agent runs 47 steps, spends 3.2 M tokens, and announces "Done."
  That number is not exaggerated — every turn resends <em>the entire history so far</em> into the model,
  meaning you pay for the same tokens over and over. Let step \(t\)'s context length be \(L_t\), with \(\Delta\) new tokens added per step
  (model output plus tool return):
</p>
\[ L_t = L_{t-1} + \Delta, \qquad C_{\text{tokens}} = \sum_{t=1}^{T} L_t \]
<p>
  With \(T = 47\), starting context \(L_0 = 4000\), and \(\Delta = 1000\) per step, step 47 has context
  \(L_{47} = 4000 + 47 \times 1000 = 51000\) tokens, and the cumulative bill is
</p>
\[ C_{\text{tokens}} = \sum_{t=1}^{47}(4000 + 1000t) = 47 \times 4000 + 1000 \times \frac{47 \times 48}{2} = 188000 + 1128000 = 1316000 \]
<p>
  That is ~1.3 M tokens; bump the per-step growth to a chattier 2,500 tokens (which happens fast when tools return full files)
  and the total hits ~3.0 M, right in line with the 3.2 M from the intro. <strong>The real lesson is not "47 steps is expensive"; it is
  "context grows linearly with steps, so total token cost grows roughly quadratically"</strong>: double the steps, quadruple the bill.
  That is why summary compression in Section 4 and step budgets here are two ends of the same lever —
  one shrinks length per turn, the other caps the number of turns.
</p>
<h4>8.2 Hand calculation: how big should the budget be?</h4>
<p>
  Suppose each step independently has probability \(p = 0.3\) of finding a working action (typical for exploratory tasks). With a budget of \(B\) steps,
  the chance of succeeding at least once is
</p>
\[ P(\text{success within } B) = 1 - (1-p)^{B} \]
<p>
  At \(B = 5\), \(1 - 0.7^{5} \approx 0.832\); at \(B = 10\), ~\(0.972\); at \(B = 20\), ~\(0.9992\).
  <strong>Going from 10 steps to 20 adds just 2.7 percentage points of success while doubling cost</strong> —
  that is what "back-solve budgets from your target instead of guessing" looks like.
</p>
<p>The inverse formula is just as simple. Pick your acceptable per-task failure rate, then solve for the step cap:</p>
\[ B \ge \frac{\ln(\text{failure tolerance})}{\ln(1-p)} \]
<p>
  With \(p = 0.3\) and 5% failure tolerance: \(B \ge \ln 0.05 / \ln 0.7 \approx 8.4\), so pick \(B = 9\).
  Multiply average per-step cost by expected steps to estimate the per-task dollar cap, and put both numbers into code constants.
  <strong>Put them in constants, not in the system prompt begging the model to behave</strong> — code enforces constants,
  while the model only treats prompts as suggestions.
</p>
<h4>8.3 Permission matrix: grant by task, not by your identity</h4>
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
<h4>8.4 Stopping conditions: keep success checks and fallbacks independent</h4>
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
  This table pairs with the attribution table in Section 6.4: 6.4 tells you <em>which layer to fix</em>, and this one tells you <em>how to reproduce it locally</em>.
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
      <td>Print token percentiles per observation and check p99</td>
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
      <td>Plot a step-count histogram and check the p99/p50 ratio</td>
      <td>Add stall detection; set budgets by p99; add tail cases to the regression suite</td>
    </tr>
    <tr>
      <td>Hallucinated arguments break tools</td>
      <td>Remove additionalProperties restriction from the schema and watch the model invent fields</td>
      <td>Loose schema lets the model guess plausible-sounding names</td>
      <td>Measure the share of validation failures caused by unknown fields</td>
      <td>Strict schema with enums and required fields; feed structured errors back once</td>
    </tr>
  </tbody>
</table>
<p>
  <strong>How to use this table</strong>: whenever something breaks in production, map the symptom to one row, then write a repro script under 20 lines from the "Minimal repro" column and commit it.
  After five or six of those, you have an agent <em>incident suite</em> —
  far better at preventing regressions than any prompt template, and basically the field-tested version of Section 6.4's fixed task set.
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
    <li><strong>Treating context as a free resource.</strong> Unbounded history dilutes early rules, drives up cost linearly per turn, and hurts latency.
       Memory needs a policy: what to compress, what to pin, and when to re-read from outside.</li>
  </ol>
</section>

<section class="blk blk-tip">
  <h4><span class="ic">✓</span>How to use this in real projects</h4>
  <p>
    Map this module onto what you already have and it lands fast:
  </p>
  <ul>
    <li><strong>Pair with Module 25's 85/15 rule</strong>: that rule says most tokens should go to verification rather than generation.
        For agents, it becomes a concrete architectural rule — <em>put a cheap external check at every step</em> (build, type-check, tests, diff review)
        instead of waiting until the end for the model to grade itself. Without step-by-step verification, 85/15 never gets off the ground.</li>
    <li><strong>Pair with Module 24's credential management</strong>: an agent is a process that fires network requests on its own.
        Give it separate, least-privilege credentials instead of reusing your main account; route egress through your proxy and allowlist;
        make every write traceable to an idempotency key.</li>
    <li><strong>Pair with Appendix F's compliance section</strong>: an agent calling external services autonomously
        raises the exact same questions as a hand-run script (who is using it, where the data goes, whether it acts on someone else's behalf),
        except its behavior is <em>dynamic</em>, so it leans even harder on logs and rate limits as safety nets.</li>
    <li><strong>For capstone projects like crossfade</strong>: the part worth turning into an agent is not hyperparameter tuning —
        it is "experiment orchestration": generating configs, running training, gathering metrics, and drafting reports, where every step can be checked by scripts.
        Leave unverifiable judgments (like "does this transition sound good?") to humans.</li>
  </ul>
  <p>
    Quick glossary:
    <span class="t" data-tterm="tool call" data-d="A function call where the model outputs structured arguments and the host executes them; the agent's only channel to affect the world.">tool call</span>,
    <span class="t" data-tterm="idempotency" data-d="Running the same request multiple times has the same effect as running it once; a prerequisite for safe retries.">idempotency</span>,
    <span class="t" data-tterm="ReAct" data-d="Reasoning + Acting: a prompting paradigm that interleaves reasoning steps with tool actions.">ReAct</span>,
    <span class="t" data-tterm="trace" data-d="A complete step-by-step log of a run (inputs, actions, observations, latency, cost); the foundation for debugging and auditing.">trace</span>,
    <span class="t" data-tterm="HITL" data-d="Human-in-the-loop: inserting human approval before critical or side-effecting steps.">HITL</span>,
    <span class="t" data-tterm="MCP" data-d="Model Context Protocol: an open standard for connecting tools and data sources to LLM applications through one protocol.">MCP</span>,
    <span class="t" data-tterm="idempotency key" data-d="A unique key built from task, step, tool name, and argument hash so the server applies each key only once.">idempotency key</span>,
    <span class="t" data-tterm="exponential backoff" data-d="Retrying failures at intervals that double from a base delay plus random jitter, avoiding synchronized retry storms.">exponential backoff</span>,
    <span class="t" data-tterm="least privilege" data-d="Granting only the minimum permissions needed for a task: read-only over write, one folder over the whole disk.">least privilege</span>,
    <span class="t" data-tterm="sandbox" data-d="Restricting an agent's file and network access to an isolated environment so oversteps fail safely instead of corrupting real state.">sandbox</span>.
  </p>
</section>

<section class="blk blk-eco">
  <h4><span class="ic">◈</span>Example with a project like crossfade: is it worth it? A clear answer (use this template later)</h4>
  <p>
    <strong>Verdict: yes, but only for an "experiment orchestration" agent — not for letting the model decide how to tune audio tone itself.</strong>
    The rule is Section 6.4's line: <em>grade the outcome, not the path</em>. Any step a script can verify is worth automating with an agent;
    any step that relies on human ears will just have the agent amplify your uncertainty into even more uncertainty.
  </p>
  <table class="tbl small">
    <thead><tr><th>Stage in a crossfade-style project (use this split later)</th><th>Verifiable criterion</th><th>Give it to an agent?</th><th>Why</th></tr></thead>
    <tbody>
      <tr>
        <td>Generate experiment configs, run grid searches</td>
        <td>Config parses, fields stay in valid range, run completes</td>
        <td><strong>Yes</strong> — highest payoff stage</td>
        <td>Cheap machine checks at every step, safe to re-run, almost no irreversible side effects</td>
      </tr>
      <tr>
        <td>Batch-run training and collect metrics</td>
        <td>Process exit code, metrics file exists with all required fields</td>
        <td><strong>Yes</strong>, with budgets and idempotency</td>
        <td>Long jobs need checkpoint recovery; reruns must not create duplicate submissions (Section 7)</td>
      </tr>
      <tr>
        <td>Analyze results and draft reports</td>
        <td>Every number cited in the draft traces back to a metrics file</td>
        <td><strong>Yes</strong>, requiring source IDs</td>
        <td>Same idea as citation verification in Module 18: every claim must be traceable</td>
      </tr>
      <tr>
        <td>Judge "does this transition sound natural?"</td>
        <td>No objective check; requires human listening</td>
        <td><strong>No</strong></td>
        <td>Without verification, success relies on self-reports — you just bought a random process that lies</td>
      </tr>
      <tr>
        <td>Delete old audio data or overwrite model weights</td>
        <td>Irreversible</td>
        <td><strong>Never</strong> automate</td>
        <td>Last row of Section 8.3's permission matrix: deny by default, require human approval</td>
      </tr>
    </tbody>
  </table>
  <p>
    Order-of-magnitude math: at 6 steps per experiment and 8k tokens per step, one orchestration run costs ~50k tokens.
    Using Module 23's pricing yardstick, that is far cheaper than GPU hours and electricity for a single training run, so <strong>automating orchestration pays for itself</strong>.
    Conversely, letting an agent loop on "listening and tweaking parameters" burns your time on unverifiable search for near-zero payoff,
    before even counting the time you spend reviewing it.
  </p>
  <p>
    One-sentence version: <strong>on a crossfade-style task, use agents to run errands inside verifiable loops, not to make aesthetic judgments for you.</strong>
    Start with row 1 of the table above — a loop that generates configs, runs experiments, collects metrics, and drafts reports —
    add Section 8.4's four stopping conditions, and within a week you have a tool whose "Done" you can trust.
  </p>
</section>

<div class="quiz">
  <div class="qlabel">Self-test · 1</div>
  <p class="q">Which statement best captures the difference between an "agent" and a "fixed workflow"?</p>
  <ul class="opts">
    <li>Agents always outperform workflows, so you should use agents by default</li>
    <li data-ok>Who controls the flow: workflows follow predefined code paths, while agents let the model dynamically choose the next step</li>
    <li>Whether tools are used — anything with tools is an agent</li>
    <li>Model size — only large models count as agents</li>
  </ul>
  <p class="why">
    This is Anthropic's distinction in "Building effective agents": both are agentic systems,
    but you can draw a workflow's path, whereas you can only observe an agent's path. Precisely because an agent's path is unpredictable,
    it needs budgets, traces, and sandboxes. Engineering advice goes the opposite way from hype: <em>start with the simplest approach</em> and only add complexity when it buys verifiable gains.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 2</div>
  <p class="q">A write tool call times out, and your retry logic sends it again. What is true about the outcome?</p>
  <ul class="opts">
    <li>A timeout means it did not run, so retrying is always safe</li>
    <li>Adding exponential backoff makes it safe</li>
    <li data-ok>A timeout does not mean it failed to run; without an idempotency key, at-least-once delivery can run the side effect twice</li>
    <li>Capping retries at 1 eliminates duplicates completely</li>
  </ul>
  <p class="why">
    A timeout means "unknown," not "never happened." Exponential backoff handles load, not duplication;
    cutting retries hurts success rate at the same time. The real fix is making side effects deduplicatable:
    build an idempotency key from "task + step + tool + argument hash" so the server applies each key only once.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 3</div>
  <p class="q">You want an agent to investigate five independent tracks in parallel. Before choosing multi-agent, what should you check first?</p>
  <ul class="opts">
    <li>Whether the model supports parallel tool calls</li>
    <li data-ok>Whether the subtasks are truly independent, whether their outputs can be merged cleanly, and whether the task value justifies ~15x token cost</li>
    <li>More subagents is always better</li>
    <li>Whether you are using the newest framework</li>
  </ul>
  <p class="why">
    Right alongside reporting a 90.2% gain, Anthropic noted that single agents burn ~4x the tokens of chat and multi-agent systems burn ~15x,
    and tasks needing shared context or tight dependencies fit multi-agent poorly; Cognition argues from an engineering angle to default to single-threaded agents.
    In MAST's taxonomy, most failures come from system design, inter-agent misalignment, and task verification rather than raw model capability.
    Check independence, mergeability, and economics first before going parallel.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 4</div>
  <p class="q">A write tool returns "Argument validation failed: missing field target." Under Section 7.1's error classes, what is the right response?</p>
  <ul class="opts">
    <li>Retry 3 times immediately with exponential backoff and jitter</li>
    <li data-ok>Do not retry; feed the structured error back so the model fixes the arguments, and count that fix as a step rather than a retry</li>
    <li>Switch to a bigger model and call it again</li>
    <li>Raise the retry limit to 10 to make sure it succeeds</li>
  </ul>
  <p class="why">
    Bad arguments are non-retryable: resending identical bad inputs 10,000 times changes nothing, so backoff and jitter are pointless here.
    This needs <em>a new round of reasoning</em> (the model fixing its arguments), whereas transient glitches need <em>a new request</em> —
    mixing them lets business errors drain your retry budget, leaving real network glitches with no retries left.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 5</div>
  <p class="q">Each step of a task has probability \(p = 0.3\) of finding a working action, and the team wants at most a 5% per-task failure rate. Using Section 8.2's formula, roughly what step cap should you set?</p>
  <ul class="opts">
    <li>3 steps</li>
    <li data-ok>9 steps</li>
    <li>20 steps</li>
    <li>50 steps</li>
  </ul>
  <p class="why">
    Solve \(B \ge \ln(0.05)/\ln(0.7) \approx 8.4\) and round up to 9.
    3 steps only gets \(1 - 0.7^{3} \approx 0.657\) success; 20 steps reaches 0.9992, adding only ~4.0 percentage points over 9 steps while more than doubling cost.
    Back-solve budgets from your failure tolerance instead of guessing or inflating them without limit.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 6</div>
  <p class="q">You use a 32-bit random string as an idempotency key for roughly \(10^{6}\) write calls a year. What goes wrong?</p>
  <ul class="opts">
    <li>Nothing — 32 bits is plenty for a million calls</li>
    <li data-ok>Collisions become non-negligible: by the birthday approximation, expected collisions far exceed 1, so a second valid write gets treated as already done and silently drops data</li>
    <li>Collisions only happen under high concurrency; serial calls are completely safe</li>
    <li>Collisions only cause duplicate execution, never data loss</li>
  </ul>
  <p class="why">
    From Section 7.2's hand calculation: at \(b = 128\), \(N^{2}/2^{129} \approx 1.5 \times 10^{-27}\) (negligible);
    at \(b = 32\), \(N^{2}/2^{33} \approx 116\), so the key space is saturated. Serial calls collide just the same because collisions depend on the key distribution, not concurrency.
    And because an idempotency table treats a hit as "already executed," a collision <em>silently drops a legitimate write</em> —
    harder to spot than a duplicate. A 128-bit key costs essentially nothing; there is no reason to skimp.
  </p>
</div>

<div class="quiz">
  <div class="qlabel">Self-test · 7</div>
  <p class="q">During a "read-only analysis" task, the model tries to call a write tool. Per this module, what is the most reliable way to block it?</p>
  <ul class="opts">
    <li>Write "NEVER perform write operations" in the system prompt and rely on the model's discipline</li>
    <li data-ok>Enforce a per-task allowlist in the host program and reject any call not on the list</li>
    <li>Ask the model to double-check itself before making the call</li>
    <li>Edit the write tool's description to say "Dangerous, do not use"</li>
  </ul>
  <p class="why">
    System prompts are advice; allowlists are boundaries. One prompt injection hidden inside a document or tool output can defeat the prompt,
    while the allowlist runs outside the model regardless of what the model says.
    Scarier tool descriptions only nudge the model's prior — they are not a wall. This matches Module 20:
    prompt injection has no "better prompt" fix, only tighter permissions.
  </p>
</div>

<div class="acc" data-t="Deep dive: Designing agents like distributed systems" data-badge="Advanced">
  <div class="acc-body">
    <p>
      Once you accept that an agent is a long-running process that fails, retries, and partially completes, proven distributed-systems patterns drop right in —
      and boost reliability far more than any prompt trick:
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
      <strong>Why is this analogy useful?</strong> It turns the vague complaint "the agent is misbehaving"
      into a checklist of concrete engineering properties: Is it replayable? Does it have idempotency keys? Compensations? Checkpoints? Circuit breakers?
      If you cannot answer three of those five, your system may pass a demo, yet in production it will eventually tell you "Done" when it is not.
    </p>
    <p>
      <em>One honest caveat</em>: these patterns make an agent slower, heavier, and roughly twice as much code.
      So the question is not "should we be this strict everywhere?" — it is "how expensive is a failure on this step?"
      Read-only exploration can stay lightweight; steps that write data, spend money, or message external people deserve all six.
    </p>
  </div>
</div>
`

});
