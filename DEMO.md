# Historian Demo — Author Walkthrough

## What you wrote in your notes → what you'll see today

| Your note | What I'll show |
|-----------|----------------|
| Tag per release | `git tag v0.2.0 && git push origin v0.2.0` → GitHub Actions opens a docs PR |
| Extract commits between t1 and t2 | `historian read --from 6add0fa --to HEAD` → `docs/chapters/changes_6add0fa_to_HEAD.md` |
| Meaning of each code change | Commit table (SHA / type / risk / headline) + `.historian-cache/<sha>.json` |
| Java / JS / JSP grouping | `## Java changes`, `## JS changes`, etc. inside the chapter |
| FDD-based documentation | `docs/FDD.md` — one `##` section per module (the drift-check contract) |
| Cross-verify design vs code | `historian fact-check` → `docs/drift_report.md` with 🟢/🟡/🔴 per FDD section |
| MD per module, created by AI | `docs/modules/src.md` — Purpose, What it does, Key files, Recent changes |
| Doc for review (not auto-merge) | PR titled **📜 Historian: docs for v0.2.0** — human merges after light edit |
| Script, not interface | Terminal: `historian read`, `bootstrap`, `fact-check`, `onboard` |

## Live demo script (5 stops, ~10 min)

1. **`docs/START_HERE.md`** — entry point; module links + newest chapter with one-line summary.
2. **A chapter** — `docs/chapters/changes_6add0fa_to_HEAD.md`: narrative, commit table, Java subsection, "Ask the historian" questions.
3. **Drift report** — `docs/drift_report.md`: FDD sections vs recent commits; green = still accurate.
4. **Module doc** — `docs/modules/src.md`: AI-inferred purpose + Recent changes populated after `read`.
5. **CI trigger** — push tag `v0.2.0` on the test repo → Actions tab → docs PR appears (no manual run).

## Five decisions I need from you

1. **FDD template structure** — `docs/FDD.md` is the strawman. Each `##` heading becomes the drift-check contract. Which sections should a real FDD always have?
2. **What does "esd" mean in your notes?** — I couldn't map it to a feature; need your definition to know if it's in scope.
3. **Organize docs by file-type or by feature?** — Chapters group by java/js/jsp; module docs group by directory. Which matches how your team thinks?
4. **FDD vs BRD as source of truth** — `fact-check` compares against FDD today. Should it target a BRD or both?
5. **LLM provider policy** — Code supports Anthropic, Groq, or any OpenAI-compatible endpoint via `LLM_PROVIDER` + API key in `.env`. Proprietary diffs need an approved destination before running on the company repo.

## What's deliberately not built yet

- **Agentic layer** (Phase 7): PR comments, auto-heal modes, ask-the-author prompts, Slack digest — deferred until doc PRs merge with light edits.
- **Forward direction** (use case → predicted changes): parked from your notes as a later phase.
- **Web UI**: historian is a CLI + CI pipeline only.
