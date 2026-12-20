# TACT

**Timing Audit for Contact and Tactile Slip Detection**

触觉滑移检测的时间偏差审计

**Author:** 陈宇恒 (Yuheng Chen) · **Affiliation:** 北京邮电大学 (Beijing University of Posts and Telecommunications)

The project studies recording-time effects in tactile slip detection, model ranking and first-alarm timing. The manuscript title is *How Much Can a Frame Index Predict? A Timing Audit of Tactile Slip Detection*.

[Paper PDF — CVPR 2026 review format](TACT.pdf) · [Clean reading PDF](TACT-preprint.pdf) · [LaTeX source](reproduction/cvpr2026/main.tex) · [Full reproduction guide](reproduction/README.md)

## Run

Use Python 3.8. Install dependencies and verify all supplied results.

    python -m pip install -r requirements.txt
    python run.py

The supplied predictions allow verification without a GPU or original recording downloads. The entry point checks ranking, alarm bounds, nested calibration, external experiments, selection and corrected same-fold concordance. To regenerate the within-probe tables run python within_ci.py from reproduction/.

## Contents

- TACT.pdf is the eight-page manuscript in the CVPR 2026 anonymous review layout. The blue line numbers, masked Paper ID and anonymous author block are the official double-blind format, not a blank template.
- TACT-preprint.pdf is the same manuscript as a clean reading copy without review line numbers.
- reproduction/ contains analysis scripts, predictions, episode IDs, labels and result tables.
- reproduction/cvpr2026/ contains the LaTeX source and vector figures.

## Original data and training

Obtain HPT/HTT recordings and ARQ-CRISP HDF5 files separately. The detailed reproduction guide describes feature extraction, checkpoints and training environments. Original forest and TCN training used scikit-learn 1.7.2 and PyTorch 2.5.1. Replay and nested experiments use scikit-learn 1.3.2.

- HPT/HTT https://huggingface.co/datasets/AllenBi21/HTT-dataset
- HTT code https://github.com/jxbi1010/HTT
- ARQ-CRISP https://github.com/ARQ-CRISP/slip_detection_dataset_2021

## Statistical scope

Version v6 corrects the within-probe analysis. Pairs share the same probe and test fold. Both models share episode bootstrap draws. Prediction files are included and intervals are recomputed during verification. Intervals condition on fitted predictions. The study is exploratory and has no untouched confirmation set. Physical-onset and closed-loop validation remain future work.

## Third-party terms

Derived labels and predictions remain subject to original dataset terms. ARQ-CRISP uses BSD-3-Clause. Template files retain their upstream terms. Consult the sources before redistributing data. No additional license is assigned to third-party material.
