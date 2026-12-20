# Timing audit of tactile slip detection — reproduction package (v6)

This archive contains the manuscript, vector figures, per-frame predictions, episode identifiers, released stage labels, and analysis scripts. It contains no raw HTT/HPT tactile recordings and no ARQ-CRISP HDF5 files. Derived files remain subject to the original dataset terms: HTT/HPT https://huggingface.co/datasets/AllenBi21/HTT-dataset ; ARQ-CRISP https://github.com/ARQ-CRISP/slip_detection_dataset_2021 (BSD-3-Clause).

The CVPR 2026 two-column review-mode manuscript is in `cvpr2026/main.tex` (with its own main.bib, main.bbl, cvpr.sty, ieeenat_fullname.bst and preamble.tex; build by pdflatex, bibtex, pdflatex, pdflatex).
## Replay from the package root
Use Python 3.8, numpy 1.24.3, scipy, matplotlib 3.7.5 and scikit-learn 1.3.2. Set MPLBACKEND=Agg for headless use.

    python controls.py
    python shuffle.py
    python paired.py
    python alarm.py
    python sensitivity.py
    python audit.py
    python bands.py
    python nested.py
    python external.py
    python external_ci.py
    python external_bands.py
    python selection_stats.py
    python within_ci.py
    python selection.py
    python policy.py
    python offset.py
    python verify.py

The CVPR source includes its own figure copies. The main tables use controls.csv and shuffle.csv (2), bounds.txt (3), nested.csv (4), policy.csv and offset.csv (5), selection.csv (6), sensitivity.csv (7), external_metrics.csv (8), selection_ext.csv (9), metrics.csv and controls.csv (10). Figure 3 uses bands.csv, band_ci.csv and changes.csv. The 98.75% intervals cover the four sensor contrasts at radius five. Other intervals are pointwise. All bootstrap analyses hold fitted scores fixed.

## Refits added in v4
Use python offsetfit.py after the nested refit to generate the five counter settings. Use python nested.py --fit after extract.py and fit.py. A key such as 13 means probes 1 and 3 were both excluded from fitting. Predictions follow frame order restricted to excluded groups. The nested experiment uses scikit-learn 1.3.2 for inner and outer models. Restore the replay environment after the original fits below.

For ARQ-CRISP commit a536ee3301af0566218782b00de334b6a6630979, install h5py and run python external.py --refit --data-dir ../crisp/data then external.py and external_ci.py. Set OMP_NUM_THREADS=2. The external model key both denotes retrospective Progress. indexed denotes tactile plus absolute index. Trials start scoring at raw index 19. The estimate column bootstrap_mean is the mean across draws. Use external_metrics.csv for observed points. Use the supplied predictions to reproduce the paper exactly.



## Within-probe replay
Run python verify.py first. It independently recomputes within.csv and within_ci.csv from the four supplied *_within.npz files and checks both tables without rewriting them. Run python within_ci.py to regenerate them. Only compare equal-index pairs within probe and fold. Draw episodes jointly for both models within probe with seed 20261219. Intervals condition on fitted predictions. For optional retraining run python within.py after extraction with scikit-learn 1.3.2.
Run selection_stats.py for HPT selection summaries. For external selection and offsets use selection_ext.py and offset_ext.py with the original files in ../crisp/data.

## HTT/HPT refit from original data (optional)

Use a separate working copy to preserve predictions. Set HTT_ROOT to the dataset directory containing slip/ and DEVICE to an available GPU such as cuda:0 or cpu (default cuda:2). Training used sklearn 1.7.2 and PyTorch 2.5.1+cu118. Install compatible numpy and scipy. Then:

    python extract.py
    python fit.py
    python temporal.py

Sorted label paths determine episode order. The *_scores.npz files use e for episode, p for probe, t for index, y for stage; model columns are 0 static, 1 incipient, 2 gross. TCN arrays use the same ordering. The study is exploratory: threshold rules optimized on evaluation labels are hindsight bounds, not deployment performance.

## Frozen HTT features and timing tolerance (optional)

To refit the frozen baseline after fit.py, set HTT_REPO to a checkout of https://github.com/jxbi1010/HTT (local HEAD 2e5b0b10d9e527c188bd78c66db3c500d1bc8877), install its dependencies, and use the source dataset checkpoint htt_4sensors_best.pth and bg_data. Run python frozen.py. With supplied predictions, python sensitivity.py regenerates sensitivity.csv (including window extensions). Window expansion clips at the recording boundary; strict and extended bounds are each optimized independently.

