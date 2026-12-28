#!/bin/sh
# All figures of the article -> figures/*.pdf
cd "$(dirname "$0")/figures/code" || exit 1
for f in fig_problem fig1_method fig_example fig_comparison fig_sources fig_conditions fig_use; do python3 "$f.py" || exit 1; done
