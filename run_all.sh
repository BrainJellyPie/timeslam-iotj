#!/bin/sh
# All calculations of the article and the supplement in their order. argument: number of processes (default 1).
# Finished cases are kept when a script starts again; the logs are in results_ts/logs.
set -e; cd "$(dirname "$0")"; P=${1:-1}; export OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore; mkdir -p results_ts/logs results_ts/v4
one() { echo "== $*"; python3 -u "$@" > "results_ts/logs/$(echo "$*" | tr -c 'A-Za-z0-9._\n' '_').log" 2>&1; }          # one process
par() { s=$1; shift; echo "== $s ($P) $*"; seq 0 $((P - 1)) | xargs -P "$P" -I{} sh -c 'n=$1; s=$2; k=$3; shift 3; python3 -u "$s" "$n" "$k" "$@" > "results_ts/logs/${s%.py}_$(echo "$*" | tr -c "A-Za-z0-9.\n" "_")_$n.log" 2>&1' sh {} "$s" "$P" "$@"; }     # P processes that share the cases
if [ -n "$TUNE" ]; then                                   # settings of all methods in the development cases; the result is already in results_ts/tuned.json and results_ts/seqrec_tuned.json
  one tune.py 0; one tune.py 1; one tune2.py; one tune3.py 0; one tune3.py 1; for m in ts2vec softclt mantis supervised; do one embeds.py $m dev; done; one tune_emb.py; one pick_tune.py
  par run_sync.py dev; par run_seqrec.py dev; par run_noise.py dev; par run_dev4.py; one run_tune1.py
fi
# simulated reboots, main cases
par run_main4.py; par run_base.py classic; par run_base.py gnn
for m in ts2vec softclt mantis; do one embeds.py $m "range(4)"; done; one embeds.py supervised "range(8)"; par run_base.py emb
par run_sync.py test '[[8,4],[0.99,3]]'; par run_seqrec.py test; one run_iter.py; par run_one.py 1; one run_firstmap.py; one run_ordersim.py
# parts and components
par run_abl4.py; par run_seq2.py; par run_comp.py
# changed conditions
par run_rob4.py; par run_len.py; par run_robust.py; par run_base_robust.py; par run_extra.py struct; par run_pad.py 7; par run_ends.py; par run_wrong.py; par run_station.py; par run_station_ts.py
# further cases and separate periods
par run_fresh.py; par run_freshsev.py; par run_apart.py
# real reboots
for s in Lausanne Brussels; do par run_real2.py $s 0; done; par run_real2.py Lausanne 7; par run_seqrec_real.py; par run_real_pad2.py; par run_real_pad3.py; par run_realfull.py; one run_real3.py 0 1 1 0
# recovered field, series of the figures, tables, figures
one run_field4.py; one run_theory.py; one make_series.py; one verify.py; one verify_base.py; one make_tables.py; sh run_figures.sh > results_ts/logs/figures.log 2>&1
echo "tables/ and figures/*.pdf are complete"
