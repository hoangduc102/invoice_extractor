# AGENTS.md

Instructions for coding agents (Claude Code, Codex, Cursor) working in this repository.
Read this file before changing anything. If a rule here conflicts with what you would normally do, follow the rule.

## What this project is

A pipeline that turns an invoice (PDF or image) into structured fields with a vision LLM, then stores the result.

```
upload -> core/pdf.py (pages -> PNG) -> core/invoice_pipeline.py (LangGraph: extract -> parse -> validate -> retry?)
       -> api/repository.py (map to a row) -> PostgreSQL / SQLite
```

The LLM output is untrusted input. Most of the code exists to parse, validate and measure it.

## Where things live

| Path | Purpose | Notes |
| :--- | :--- | :--- |
| `core/invoice_pipeline.py` | LangGraph pipeline, prompts, field parsing, `parse_amount` | No Streamlit or FastAPI imports here. |
| `core/llm.py` | Builds the chat model from `LLM_PROVIDER` / `LLM_MODEL` | Ollama, Gemini, OpenAI, Anthropic. |
| `core/pdf.py` | PDF -> page images with `pypdfium2` | Do not reintroduce Poppler / `pdf2image`. |
| `api/` | FastAPI routes, SQLAlchemy models, repository | Routes stay thin; mapping logic goes in `repository.py`. |
| `evaluation/` | Ground truth, scoring, accuracy report | The only accepted evidence that extraction quality changed. |
| `tests/` | pytest, with a fake LLM and in-memory SQLite | Tests never call a real model or need Ollama/PostgreSQL. |
| `frontend/` | Next.js UI | Has its own `frontend/AGENTS.md`. |
| `app.py`, `docling_app.py`, `extractor_app.py`, `general_app_v2.py` | Older Streamlit experiments | Do not extend. Fix only if asked. `invoice_extractor.py` is the maintained Streamlit app. |

## Commands

```bash
pip install -r requirements-ci.txt        # light deps (no docling/torch); enough for lint + tests
ruff check . && ruff format --check .     # lint + format, must pass
pytest -q                                 # unit + API tests, no network
python -m evaluation.evaluate --rescore evaluation/results/*.json   # re-score saved runs, no LLM calls
python -m evaluation.evaluate --runs 3    # real accuracy run, needs a configured LLM backend
```

## Definition of done

A change is done only when all of these hold. Say in the PR which ones you ran.

1. `ruff check .`, `ruff format --check .` and `pytest -q` pass locally.
2. New behaviour has a test that fails without the change. For a bug fix, add the failing input as a test case first.
3. If you touched prompts, parsing, retry logic or scoring: run `--rescore` on the saved results and, when a backend is
   available, a real `evaluate` run. Report before/after numbers. Do not claim accuracy changed without them.
4. If you changed an endpoint, its request/response schema or an error code, update the README endpoint table.
5. No secrets, `.env` files, `*.db` files or new large binaries in the diff.

## Rules learned the hard way

Each rule below comes from a real failure in this repository. Keep them.

- **Never let the model calculate.** Prompts say "copy values as printed". An earlier prompt let the model sum line
  items into a total and derive due dates from payment terms; both were scored as hallucinations.
- **A retry may only fill gaps.** `parse_fields_node` merges retry answers into fields that were `N/A` and never
  overwrites a value the first pass read. Do not "simplify" this merge away: the first evaluation run showed the
  retry loop making accuracy worse (95% first pass vs 94% after retries) until this was added.
- **`N/A` is a valid answer.** Do not add prompt wording that pressures the model to find every field.
- **Stop when a retry makes no progress** (`stalled`). Asking the same question again only invites invention.
- **Send every PDF page** (up to `MAX_PDF_PAGES`). Totals are often on the last page.
- **Money is `Decimal`, never `float`.** `parse_amount` handles thousands/decimal separators, minus signs before the
  currency symbol, accounting negatives `(1,200.00)`, and zero-decimal currencies (`12.500 VND` = 12500).
  Add a parametrized case in `tests/test_pipeline.py` for every new format you support.
- **Backend failures must not be saved.** If the LLM call fails the API returns 502/503 and writes nothing. CI checks
  this against a real PostgreSQL container.

## Style

- Python 3.12, type hints on public functions, `from __future__ import annotations` at the top of modules.
- Keep pure helpers (parsing, scoring) free of I/O so they are easy to test.
- Small functions with clear names; no new abstraction layer unless there are two real callers.
- Line length 120 (see `pyproject.toml`). Let `ruff format` decide formatting.
- Commit messages: `type(scope): summary` (`feat`, `fix`, `test`, `docs`, `chore`, `refactor`).

## Ask before

- Adding a new dependency to `requirements.txt` or `requirements-ci.txt`.
- Changing the database schema (`api/models.py`).
- Editing `evaluation/ground_truth.json`. Labels are hand-checked; never change a label to make a score go up.
