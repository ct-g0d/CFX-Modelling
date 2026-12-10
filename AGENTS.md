# AGENTS.md

Bilingual offline LLM theory course (`ai-course/`) and mathematical crossfade modelling research.

## Verify
- After editing `ai-course/` content: run `python ai-course/tools/bundle_content.py`, `node ai-course/tools/validate.mjs`, and `node ai-course/tools/smoke.mjs`.
- Keep Chinese (`content/`) and English (`content-en/`) modules in 1-to-1 structural sync.

## Repo invariants
- **Offline, zero-dependency delivery:** `ai-course/index.html` must work by opening directly from disk with zero external CDN or network dependencies.
- **UI & reading experience:** Follow [DESIGN.md](DESIGN.md) for layout, typography, contrast, and header alignment in the reader UI.
- **Repo hygiene:** Keep `__pycache__/`, `*.pyc`, local `progress.json`, and scratch exports out of git.
- **Git & PRs:** Branch off `main`, open a PR, verify checks pass, and **always merge your PR** once ready—then sync local `main` and delete the merged branch. Never leave completed PRs sitting open unless asked.
