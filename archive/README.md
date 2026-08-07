# Archive

Files rescued from local AI-session working folders on 2026-08-07, immediately
before the working laptop was wiped. None of these were part of the main tree;
they are preserved here so the record is complete and nothing lives only on a
machine that no longer exists.

Nothing here supersedes the main tree. If a file exists both here and outside
`archive/`, the copy outside `archive/` is authoritative.

## `campaign_scripts/` (58 files)

Orchestration used to stage and run the evaluation campaigns, plus the digest
compilers that turned raw result trees into the summary tables:

- `stage_*.py` — job-file builders that enumerated the eval matrix per tier
  (365M anneal, baseline40, memory80, seed fills, 1.2B follow-ups, 3B full).
- `compile_full_eval_digest{,_v2,_v3,_v4}.py`, `compile_scale3b_digest.py` —
  successive digest compilers. The version bumps exist because earlier ones
  silently skipped result cells whose directory layout did not match the
  expected pattern; `_v4` is the last and most tolerant.
- `audit_*.py`, `list_model_eval_coverage.py` — coverage audits used to find
  which (model, context, budget) cells were actually evaluated versus assumed.
- `*.sh` — thin launcher wrappers.

These are *campaign* tooling, not the analysis behind the paper's claims. The
scripts that produce the headline numbers live in `analysis/`.

## `superseded_drafts/` (30 files)

Draft generations v2-v6 of both papers, the section-by-section parts of
`DRAFT_opus_v3`, the cross-review documents the two drafts wrote about each
other, and `paper_repo_draft.tex`.

**These are superseded and contain claims later retracted** - notably the
365M retrieval claims and the ~2.4x efficiency figure measured under
contention. Do not quote from them. `analysis/DRAFT_opus_v9.md` and
`analysis/DRAFT_gpt_v9.md` are the current drafts.

Kept only because the review documents record *why* particular claims were
dropped, which is otherwise undocumented.

## `digests_and_data/` (36 files)

Compiled eval digests, coverage matrices, figure PDFs/PNGs, and
`final_matched_ppl_retrieval.csv`.

Note `PAPER_CONTEXT.txt.pre_errata` — the pre-correction snapshot, retained so
the errata are auditable. The corrected `analysis/PAPER_CONTEXT.txt` is
authoritative; SECTION 10 there holds the clean serial efficiency data.
