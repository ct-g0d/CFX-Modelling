# Course Writing & Translation Judgment Notes

All structural, HTML class whitelist, KaTeX balance/CJK, TAB, `String.raw`, quiz, table, and anchor rules are enforced by `node ai-course/tools/validate.mjs`. Only editorial judgment rules remain:

- **Audience & grounding:** Written for a math-literate self-learner. Every advanced section answers: (1) what it is in one concrete analogy, (2) a hand-worked numerical example, (3) when to use or avoid it in a real project.
- **Register follows content:** Formal for math derivations; plain, direct, conversational for intuition, pitfalls, and commands. Strip marketing fluff (`打造/赋能/极致/碾压`), filler connectors (`首先/值得注意的是/综上所述`), and exclamation marks.
- **Vendor neutrality:** Explain concepts and open standards/minimal implementations first; mention specific libraries/vendors only as examples, with dated sources for any pricing/policy figures.
- **English translation (`content-en/`):** Casual, professional, simple 1:1 fidelity with the Chinese original — preserve every paragraph, example, quiz, and joke in order; never summarize or stiffen into academic prose.
