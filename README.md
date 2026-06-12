# Historian (Scribe)

Historian is a **historian for your codebase** — a CLI that reads git history, asks Claude to interpret what each change *meant*, and writes structured markdown you can hand to teammates, auditors, or your future self. Point it at any repo and it produces release chapters, per-module docs, a functional-design draft, drift reports against your FDD, and a `START_HERE.md` onboarding guide.

## Requirements

- Python 3.11+
- Git
- An [Anthropic API key](https://console.anthropic.com/) (`ANTHROPIC_API_KEY`)

## Install

```bash
git clone <this-repo>
cd historian
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env                 # add ANTHROPIC_API_KEY=sk-ant-...
historian --version
```

## Commands

### `historian read`

Extract commits between two refs, summarize each one (with caching), write a release chapter.

```bash
historian read \
  --repo ../my-app \
  --from v1.0.0 \
  --to v1.1.0

# Defaults: --from = latest tag, --to = HEAD, --out = repo root
historian read --repo ../my-app
historian read --repo ../my-app --from HEAD~20 --to HEAD
```

**Output:** `docs/chapters/changes_{from}_to_{to}.md`

---

### `historian fact-check`

Run the read pipeline, then compare your design doc against the release summary and flag drift.

```bash
historian fact-check \
  --repo ../my-app \
  --doc ../my-app/docs/FDD.md \
  --from v1.0.0 \
  --to v1.1.0
```

**Output:** `docs/drift_report.md`  
**Exit code 1** if any FDD section is contradicted (red) — suitable for CI gates.

---

### `historian bootstrap`

Reverse-engineering mode for repos with no docs: discover modules from the file tree, infer purpose from source samples, write module pages and an FDD draft.

```bash
historian bootstrap --repo ../my-app
```

**Output:** `docs/modules/*.md`, `docs/FDD.md`

---

### `historian onboard`

Build a single entry point for new contributors from the FDD overview, module list, and three most recent chapters.

```bash
historian onboard --repo ../my-app
```

**Output:** `docs/START_HERE.md`

---

## Caching

Commit summaries are expensive (API calls). Historian caches them on disk:

```
<repo>/.historian-cache/<full-sha>.json
```

- **First run** — calls Claude for each non-noise commit, writes JSON cache files.
- **Re-runs** — cache hits skip the API entirely (free and fast).
- **fact-check** reuses the same cache as **read** for the same commit range.

Noise commits (lockfiles-only, generated dirs, whitespace-only diffs) are filtered before summarization.

## Typical workflow

```bash
historian bootstrap --repo ../my-app          # once, for undocumented repos
historian read --repo ../my-app --from v1.0.0 --to HEAD
historian fact-check --repo ../my-app --doc ../my-app/docs/FDD.md --from v1.0.0 --to HEAD
historian onboard --repo ../my-app
```

After a full pass, `docs/` contains:

| File | Purpose |
|------|---------|
| `chapters/changes_*.md` | Release story between two refs |
| `modules/*.md` | Per-module purpose and key files |
| `FDD.md` | Functional design draft |
| `drift_report.md` | Design doc vs. reality |
| `START_HERE.md` | Onboarding entry point |

Existing files are backed up to `docs/.backups/` before overwrite. Every generated file ends with an HTML comment recording version, timestamp, and source refs.

## Development

```bash
pip install -e ".[dev]"
pytest -v
```

## How it maps to the original requirements

| Original requirement | How historian delivers it |
|---------------------|---------------------------|
| Extract commits between timeline t1 and t2 | `git_extractor.extract_commits()` + `historian read --from … --to …` |
| Add a tag for every release | `list_tags()` sorted by date; `--from` defaults to latest tag |
| Java / JS / JSP grouping | `group_files()` buckets diffs; chapters include per-group subsections |
| Meaning of the code change | `summarize_commit()` → headline, meaning, change_type, risk |
| Compared with previous file → what was the meaning | Per-commit unified diffs sent to Claude with functional interpretation |
| Summary of what changed between each change | Release chapter narrative + commit table |
| MD file for each release range | `render_chapter()` → `docs/chapters/changes_{from}_to_{to}.md` |
| MD per module (purpose + what it does) | `bootstrap` + `render_module_doc()` → `docs/modules/{name}.md` |
| Create the file using AI itself | `generate_module_purpose()`, `summarize_commit()`, `summarize_release()` |
| Fact-check design doc vs. code | `fact-check` → `check_drift()` + `render_drift_report()` |
| Onboard new contributors | `onboard` → `docs/START_HERE.md` |
| CI can fail on drift | `fact-check` exits 1 when any section is red |

## License

MIT (add your license file as needed).
