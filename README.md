# Time-SLAM

Code of the manuscript "Recovering Lost Time in Environmental Sensor Networks With Undated Data as Their Own Reference" by Minhyeok Lee, Chung-Ang University.

Sensor nodes without a lasting clock lose the time at each reboot, and their data fall into ordered, undated segments. Time-SLAM jointly estimates the start of each segment and the environmental field that all nodes share. The repository contains the method, the comparison methods, the preparation of the public data, all calculations of the article and its supplement, and the code of the tables and figures. It does not contain data, results, or trained weights.

## 1. Environment

* Linux with Python 3.13, a C++ compiler (g++ 13 was used), `curl`, `unzip`, `gzip`, and `awk`. A GPU is not needed.
* 16 GB of memory and about 15 GB of disk space, because the Lausanne archive is large.

```sh
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
sh build.sh                       # compiles kern.so, base.so, and seqrec_c.so
```

Time-SLAM itself needs only NumPy. SciPy, pandas, and Matplotlib serve the comparison methods, the data, and the figures. The packages from `torch` on are needed only for GNNSync, TS2Vec, SoftCLT, Mantis, and the contrastive network.

All commands are run in the root folder of the repository.

## 2. Input data

```sh
sh prepare_data.sh                # raw data -> .cache/data, code of three comparison methods -> .cache/repos (about 2.7 GB)
python3 luce_parse.py             # Lausanne: text files of the stations -> .cache/luce_raw.pkl
python3 luce_boots.py             # Lausanne: segments between two reboots -> .cache/luce_boots.csv, .cache/luce_series.pkl, .cache/luce_series.npz
python3 prep_nets.py              # all five networks in one format -> .cache/nets.pkl
```

| Network | Source | File in `.cache/data` | License |
|---|---|---|---|
| Freiburg | [10.5281/zenodo.12732565](https://doi.org/10.5281/zenodo.12732565) | `frei.csv` | CC BY 4.0 |
| Novi Sad | [10.5281/zenodo.7738094](https://doi.org/10.5281/zenodo.7738094) | `novi.zip` | CC BY 4.0 |
| Beijing | [UCI dataset 501](https://archive.ics.uci.edu/dataset/501) | `bj.zip` | CC BY 4.0 |
| Brussels (WOW-BE) | [10.5281/zenodo.24711881](https://doi.org/10.5281/zenodo.24711881) | `wow_2025_10.csv.gz` to `wow_2025_12.csv.gz`, reduced to `wowb_*.csv` | CC BY 4.0 |
| Lausanne (LUCE, SensorScope) | [10.5281/zenodo.2654726](https://doi.org/10.5281/zenodo.2654726) | `sscope.zip`, unpacked to `ss/luce/*.txt` | CC BY 4.0 |

If a download fails, the file can be saved by hand under the name in the table, and `prepare_data.sh` continues with it. The published weights of Mantis (`paris-noah/Mantis-8M`, revision `bc7d5ab` in the article) are downloaded from Hugging Face when `embeds.py mantis` runs for the first time. The other trained features come from the commissioning record of each case and are calculated by `embeds.py`.

`.cache/nets.pkl` holds one dictionary per network with the readings `X` (time, node, variable; missing values are NaN), the times `t` of the rows, the number of steps per day `per_day`, the variables `var`, and the node names `ids`. Freiburg, Novi Sad, and Beijing are hourly. Brussels and Lausanne have steps of 10 min, of which the tests with simulated reboots use one per hour. The concentrations of Beijing are stored after the transformation of the article (logarithm, and square root for ozone).

## 3. Short test

```sh
python3 t_kern.py                 # kernels of Time-SLAM against direct calculations, and one small case
python3 t_pairs.py                # kernels of the comparison methods against NumPy
python3 run_main4.py 0 240        # the first of the 240 main cases (Freiburg, one anchor), one to two minutes
```

## 4. All calculations

```sh
sh run_all.sh 2                   # 2 is the number of processes; about one day on a single core in total
```

`run_all.sh` contains the complete order. The scripts can also be run one by one. Most of them take the number of a part and the number of parts, for example `python3 run_main4.py 0 2` and `python3 run_main4.py 1 2`. When a script starts again with the same number of parts, finished cases are kept.

The settings of all methods are stored in `results_ts/tuned.json` and `results_ts/seqrec_tuned.json`. `TUNE=1 sh run_all.sh 2` repeats their choice in the development cases first (`tune.py`, `tune2.py`, `tune3.py`, `tune_emb.py`, `pick_tune.py`, `run_sync.py ... dev`, `run_seqrec.py ... dev`) and overwrites `tuned.json`. `seqrec_tuned.json` holds the best setting of `run_seqrec.py ... dev`, and the arguments of `run_sync.py ... test` hold that of `run_sync.py ... dev`.

| Item | Scripts that calculate it |
|---|---|
| Table III, Fig. 4 | `run_main4.py`, `run_base.py` (`classic`, `gnn`, `emb` after `embeds.py`), `run_sync.py ... test`, `run_seqrec.py ... test`, `run_one.py ... 1` |
| Fig. 1 | `luce_boots.py`, `run_real3.py 0 1 1 0` |
| Fig. 2 | drawing without data |
| Fig. 3 | `make_series.py` |
| Fig. 5 | `run_main4.py`, `run_abl4.py`, `run_seq2.py`, `run_theory.py` |
| Table IV, Table S12 | `run_real2.py`, `run_seqrec_real.py`, `run_real_pad2.py`, `run_real_pad3.py` |
| Fig. 6, Table S9 | `run_rob4.py`, `run_len.py`, `run_base_robust.py`, `run_extra.py`, `run_pad.py` |
| Fig. 7, Table S15 | `run_main4.py`, `run_one.py`, `run_firstmap.py`, `make_series.py`, `run_field4.py` |
| Tables S2, S4, S7 | as Table III |
| Table S5 | `run_fresh.py`, `run_freshsev.py`, `run_apart.py`, `run_ends.py`, `run_rob4.py` (`pad`, `pad1`), `run_pad.py` |
| Table S6 | as Table III, with `run_iter.py` and `run_ordersim.py` |
| Table S8 | `run_comp.py` |
| Table S10 | `run_wrong.py` |
| Table S11 | `run_rob4.py` (`noise`), `run_robust.py`, `run_base_robust.py` |
| Table S13 | `run_real3.py 0 1 1 0` |
| Table S14 | `run_station.py`, `run_station_ts.py`, `run_main4.py`, `run_rob4.py` (`pad1`) |
| Values in the text of the supplement | `run_dev4.py` (S-V), `run_noise.py ... dev` (S-VII), `run_tune1.py` (S-IX), `run_realfull.py` (S-X-I), `verify.py` (S-III) |

Tables I, II, S1, and S3 describe the setup, which is defined in `exp.py`, `core.py`, `ts4.py`, and `prep_nets.py`.

## 5. Data splits and averages

The splits are fixed in the code, with fixed random seeds. Each test period directly follows its commissioning record.

| Network | Nodes per case | Test period | Record | First days of the eight test periods |
|---|---|---|---|---|
| Freiburg | 16 of 26 | 45 days | 28 days | 2022-09-29 to 2023-07-13, steps of 41 days |
| Novi Sad | 12 | 45 days | 28 days | 2017-01-31 to 2017-11-07, steps of 40 days |
| Beijing | 12 | 45 days | 28 days | 2015-04-01 to 2016-11-16, steps of 85 days |
| Brussels | 16 of 40 | 30 days | 21 days | 2025-10-22 to 2025-11-30, steps of 5 or 6 days |
| Lausanne | 16 of 89 | 28 days | 28 days | 2007-01-02 to 2007-04-10, steps of 14 days |

* **Settings** are chosen only in eight development cases of 2016 (Novi Sad), 2013 and 2014 (Beijing), and November and December 2006 (Lausanne) (`devcases.py`).
* **Nodes** are drawn among those with data in at least 85 % of the test period and 50 % of the record.
* **Simulated reboots** leave a node up for 36 h (at least 6 h) and off for 8 h on average.
* **Anchors** are drawn at random at the levels none, one per network, 1 %, 2 %, 5 %, and 10 % of the segments. The level of one anchor has a second random choice (`run_one.py`).
* **Smaller sets** are the first four test periods for TS2Vec, SoftCLT, Mantis, and Table S8, the first two for Table S10, and the first three of Freiburg, Novi Sad, and Beijing for the changed conditions. The age of the record uses all periods with a record of that age, and the uncertain limits use all networks and periods.
* **Further cases** (`run_fresh.py`, all networks) and **separate periods** (`run_apart.py`, Novi Sad and Beijing) have four periods per network with new reboots and new anchors.
* **Real reboots** cover six periods of 21 days from 2007-01-01 to 2007-05-06 in steps of 10 min with five random anchors each, and segments of at least three steps with three valid temperature averages. The archive in one piece covers 126 days in steps of 20 min.

The accuracy of a case is the share of the segments without a known start that are placed within 1 h (`acc` in the result files), or within 15 min after the real reboots. `make_tables.py` averages the cases per network and then the five networks. After the real reboots, it averages the five anchors per period and then the six periods, and the lowest value is that of the 30 single cases. The intervals of Table III come from 10 000 bootstrap samples, which draw the networks and then the test periods within them.

## 6. Where the results are

| Folder | Content |
|---|---|
| `results_ts/*.jsonl`, `results_ts/v4/*.jsonl` | one line per case and method with the accuracy (`acc`) and the settings of the case |
| `results_ts/v4/place`, `results_ts/place_base`, `results_ts/real2`, `results_ts/real3` | estimated and true starts, confidences, and fields |
| `results_ts/final`, `results_ts/theory_info.json` | series of Figs. 3, 5(c), and 7(c) |
| `results_ts/logs` | output of the scripts that `run_all.sh` starts |
| `tables/*.tex` | rows of the tables (`python3 make_tables.py`) |
| `figures/*.pdf` | figures of the article (`sh run_figures.sh`) |

## 7. Files

| Files | Content |
|---|---|
| `core.py`, `kern.cpp` | model, parameters from the commissioning record, scores, passes over the segments, field, one candidate map |
| `seq2.py`, `ts4.py` | candidate maps with fixed placements, complete search, check of the common shift |
| `noise_check.py` | noise check without dates |
| `exp.py`, `exp3.py`, `devcases.py`, `conditions.py` | test periods, anchors, development cases, changed conditions |
| `real2.py`, `real3.py` | segments of the tests with real reboots |
| `baselines.py`, `base.cpp`, `seqrec.py`, `seqrec_c.cpp`, `iterdd.py`, `gnnsync.py`, `embeds.py`, `run_sync.py` | comparison methods |
| `run_*.py`, `embeds.py`, `make_series.py` | calculations |
| `make_tables.py`, `figures/code` | tables and figures |
| `t_*.py`, `verify.py`, `verify_base.py` | tests of the kernels and methods, checks of the results |

The files use some shorter names than the article. *Boot* is a segment. `Beijing AQ`, `WOW-BE`, and `LUCE` are Beijing, Brussels, and Lausanne. The anchor levels `a` are 0 (none), 1 (one anchor), or a share of the segments. The methods are `greedy` (sequential matching, also DDTS), `several` (best of eight), `mst` (spanning tree), `ncc` (correlation), `clim` (daily pattern), and `supervised` (contrastive network), and a `+` marks the version with the order of the segments.

`build.sh` compiles with `-march=native`. On another processor, the last digits of the scores can differ, and single segments that fit two starts nearly equally well can be placed differently.
GNNSync begins with an eigenvector whose calculation has a random start, so that single segments can differ between two runs.

The tests with real reboots compare candidate maps 1, 2, and 4 of Table S1, with candidates 1 and 2 also grown without the anchor (`timeslam` in `core.py`). The check of the common shift is not part of `run_real2.py` and `run_real3.py`. With known limits, it does not move any of their placements, and `run_real_pad2.py` applies it to the placements with uncertain limits.

The timestamps of the Lausanne network serve only to prepare the segments and to evaluate the result (`luce_boots.py`, `real2.py`, `real3.py`). The methods receive the readings, the lengths, and the order of the segments.

## 8. Third-party material

| Material | Use | License |
|---|---|---|
| [GNN_Sync](https://github.com/SherylHYX/GNN_Sync), commit `6addb80` | model and loss of GNNSync, loaded by `gnnsync.py` | MIT |
| [ts2vec](https://github.com/yuezhihan/ts2vec), commit `b0088e1` | TS2Vec, loaded by `embeds.py` | MIT |
| [softclt](https://github.com/seunghan96/softclt), commit `14c6389` | SoftCLT, loaded by `embeds.py` | no license file in the repository |
| [mantis](https://github.com/vfeofanov/mantis), package `mantis-tsfm` 1.1.0 | Mantis, loaded by `embeds.py` | Apache 2.0 |
| [Inter](https://github.com/rsms/inter) | font of the figures, converted by `figures/code/mkfont.py` to `figures/code/fonts/InterFig-*.ttf` | SIL Open Font License 1.1, `figures/code/fonts/LICENSE-Inter.txt` |

The third-party code is downloaded by `prepare_data.sh` or `pip` and is not part of this repository. The other comparison methods are implemented from their descriptions, and `baselines.py`, `run_sync.py`, and `embeds.py` name the sources.
