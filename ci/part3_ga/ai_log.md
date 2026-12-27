# AI Use Log — Part 3: Genetic Algorithm (Appendix A)

Log any AI assistance used while developing Part 3 so it can be summarised in Report §8 / Appendix A.

| Date | Tool / Model | Prompt Summary | Manual Verification & Edits |
| --- | --- | --- | --- |
| 2026-12-27 | Antigravity (Gemini) | Draft `ci/part3_ga/ga.py` (binary GA with tournament selection, one-point crossover, bit-flip mutation, elitism, budget/pick penalties, safe fallback, and exhaustive search) and `Part3_GA_FitSync.ipynb` (W1–W5 runs, 15-item 30-seed benchmark, convergence plots, edge-case checks). | Reviewed fitness formula and fallback provenance flags (`data_source`, `gap_source`); ran notebook end-to-end; verified 30/30 seeds within 2% of exhaustive optimum, 0 budget violations, runtime < 3000 ms, and deterministic seed repeatability. |
| | | | |
