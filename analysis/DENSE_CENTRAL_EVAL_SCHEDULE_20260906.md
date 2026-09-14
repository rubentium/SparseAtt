# Dense-central evaluation schedule (2026-09-06)

## Verified existing coverage

- Dense-deployment PPL at 8k, 16k, 24k, and 30k exists for valid endpoints Dense-70, Dense-71, and Mixed-71.
- The 30k dense rows are the first rows inside the P4 multi-deployment TSVs; they must not be confused with the final sparse rows.
- Mixed-71 has the canonical full dense retrieval rows at 8k and 30k.
- Dense-71 has the full 8k passkey row.

## Running now (35 jobs)

- Mixed-72 dense PPL: 4 lengths x 3 corpora = 12 jobs.
- Mixed-72 dense retrieval: passkey, NIAH multi-key, NIAH multi-value, and VT at 8k and 30k = 8 jobs.
- Dense-70 missing dense retrieval: same four tasks at 8k and 30k = 8 jobs.
- Dense-71 missing dense retrieval: three non-passkey tasks at 8k plus all four tasks at 30k = 7 jobs.

All retrieval jobs use dense deployment, five depths (0.1/0.3/0.5/0.7/0.9), and 100 examples per depth.

## Gated on repaired training endpoints

- Mixed-70: its existing post-step-3000 evaluation artifacts are not admissible as matched-seed evidence. Re-run its dense PPL and dense retrieval suite after the repaired checkpoint reaches step 50,462.
- Dense-72: run the identical dense PPL and retrieval suite after the repaired checkpoint reaches step 50,462.

## Excluded from this queue

- Existing 30k dense PPL cells for seeds 70/71 (already complete).
- Content-selected top-k and random sparse-deployment cells (separate secondary protocols).
- LongBench and ordinary downstream batteries (already separate optional/representative claims).
