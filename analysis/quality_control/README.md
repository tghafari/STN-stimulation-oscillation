# QC01: posterior alpha statistical sensitivity analysis

Run `QC01_alpha_statistical_comparison.py` from the repository root. This is a separate, **exploratory** statistical quality-control report; it does not replace a predeclared primary analysis.

## Inputs

- Final cleaned cue-locked stim/no-stim epochs for each participant.
- `<PROJECT_ROOT>/derivatives/reports/group/individual_alpha_peaks.csv`, generated using DBS OFF only.
- Verified `<PROJECT_ROOT>/derivatives/reports/group/EEG_posterior_channels_block_mapping/trial_alpha.csv` from B03. This is **required for the block-aware mixed model**; without it the other four tests run and the PDF explicitly reports why the mixed model was not estimated.

## Fixed analysis specification

- Posterior ROI8: PO3, POz, PO4, O1, Oz, O2, PO7, PO8; only shared good sensors per participant.
- Frequency: individual OFF-derived alpha peak +/- **2 Hz**.
- Cue-locked attention interval: **0.1-0.7 seconds**.
- Baseline: **-0.3 to -0.1 seconds**, applied separately within ON and OFF.
- Multitaper: 2-31.5 Hz, 0.5-Hz resolution, n_cycles=f/2, time_bandwidth=2, decim=2.
- Effect: ON minus OFF **baseline-relative percent change**, in percentage points.
- Participant is the independent unit for paired tests.

## Run

```bash
python analysis/group/EEG_posterior_channels/quality_control/QC01_alpha_statistical_comparison.py \
    --subjects 101 102 103 105 106 107 108 112 113 114 115 116 118 120 121 123 \
    --platform mac
```

Options: `--peaks-csv PATH`, `--trial-csv PATH`, `--project-root PATH`, `--output-dir PATH`, `--n-jobs N`, `--permutations N`, `--seed N`.

## Tests

1. Two-sided paired t-test (mean participant difference).
2. Two-sided participant sign-flip permutation (exact for <=16 participants, otherwise Monte Carlo).
3. Two-sided Wilcoxon signed-rank test.
4. Two-sided exact sign test (direction, ignoring magnitude).
5. Block-aware mixed-effects model of four chronological stimulation-period means per participant: fixed ON/OFF and linear period, random participant intercept.

All tests and their limitations, subject-level values, verified block-level means, mixed-model diagnostics, and a manuscript Methods/Results draft are included in **one PDF**. No separate CSV/JSON/text reports are generated.

Output: `<PROJECT_ROOT>/derivatives/reports/group/EEG_posterior_channels_alpha_statistical_QC/QC01_alpha_statistical_comparison.pdf`.

**Scientific caution:** Do not select whichever test gives p < 0.05. These tests have different assumptions, are not independent replications, and cannot retroactively make a post-hoc hypothesis confirmatory. Stimulation period/order confounding and carryover are not eliminated by the mixed model.
