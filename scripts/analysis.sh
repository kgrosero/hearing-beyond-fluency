#!/bin/bash
# Paper tables and figures from the judged / graded rows under results/ (CPU, seconds to minutes).
source "$(dirname "$0")/_common.sh"
mkdir -p results/tables results/figures
python analysis/policy_table_merged.py      > results/tables/policy_table_merged.md     # policies vs fixed / zero-shot rows
python analysis/sig_marks.py                > results/tables/sig_marks.md               # paired significance marks
python analysis/sweep_mcnemar_vs_reference.py > results/tables/sweep_mcnemar.md
python analysis/q3_menu_request_mix.py      > results/tables/q3_menu_request_mix.md
python analysis/lit_compare.py --out results/tables/literature.md --rows-out results/tables/literature_rows.jsonl.gz
python analysis/cost_curve.py --row --no-lit --out results/figures/cost_curve_v4_row_nolit
python analysis/failure_analysis.py --out-dir results/tables/failure_analysis
