# Posterior-channel EEG analysis

| File | Purpose |
|---|---|
| `G02_peak_of_alpha_calculations_with_TFRs.py` | Individual-participant posterior TFR quality control, fixed 10–12 Hz alpha curves, and OFF-derived individual alpha peaks. No group averaging. |
| `group_utils.py` | Optional legacy helpers for loading derivatives and plotting; not a standalone script. |
| `stimulation_laterality/run_stim_laterality_tfr.py` | Compares left/right STN stimulation using verified stimulation periods and participant-specific alpha peaks. |

## Run G02

**Prerequisite:** final cleaned cue epochs for both `stim` and `no-stim`, produced by the subject EEG pipelines.

```bash
python analysis/group/EEG_posterior_channels/G02_peak_of_alpha_calculations_with_TFRs.py --subjects 115 116 118 120 121 123 --platform mac
```

G02 computes trial-averaged multitaper power for each participant. It identifies the individual alpha peak as the maximum **unbaselined OFF power** between 8 and 12 Hz, averaged over good posterior sensors and 0.3–0.8 s after cue onset. It then plots ON/OFF TFRs and alpha time courses around that peak (default ±1 Hz). The selected frequency is not an aperiodic-corrected oscillatory peak. Other plots show three-/eight-sensor ON/OFF TFRs, raw difference and normalized ratio, and single-trial 10–12 Hz alpha mean ± SEM.

**Outputs:**
- `<PROJECT_ROOT>/derivatives/reports/QC/posterior_TFR_all_subjects/`: PDF and PNG figures.
- `<PROJECT_ROOT>/derivatives/reports/group/EEG_posterior_channels_alpha_changes_stimOn_stimOff/individual_alpha_peaks.csv`: peak frequency and QC counts for each selected participant.

Use `--alpha-peak-half-width 1.0` to change the plotted peak-centred frequency band. The CSV is replaced each run, so include all intended participants before laterality analysis.

## Run stimulation laterality

First run G02 for the peak CSV and `analysis/subject/EEG_posterior_channels/block_preparation/B03_prepare_block_alpha.py` for verified `trial_alpha.csv`. Then:

```bash
python analysis/group/EEG_posterior_channels/stimulation_laterality/run_stim_laterality_tfr.py --subjects 115 116 118 120 121 123 --platform mac
```

Three PDFs are written to `<PROJECT_ROOT>/derivatives/reports/group/EEG_posterior_channels_stim_laterality/`. See [laterality README](stimulation_laterality/README.md) for the three comparisons and optional CSV paths. For group grand averages, see [all-channel README](../EEG_all_channels/README.md).

## G03: Figure 4 - quantifying posterior alpha suppression

`G03_figure4_alpha_suppression.py` generates the three paper panels independently and a combined PDF containing full analysis methods, numerical findings, and an editable manuscript Methods/Results draft. It also saves participant-level values and statistics within the PDF report.

Run G02 first for the OFF-derived individual alpha peaks, then run:

```bash
python analysis/group/EEG_posterior_channels/G03_figure4_alpha_suppression.py \\
    --subjects 101 102 103 105 106 107 108 112 113 114 115 116 118 120 121 123 \\
    --platform mac
```

Defaults: ROI8; participant-specific OFF alpha peak +/-1 Hz; 0.3-0.8 s attention window; -0.3 to -0.1 s condition-wise percent baseline. To use the fixed 10-12 Hz band instead, add `--band fixed`. To use PO3/POz/PO4, add `--roi 3`. Other options include `--attention START END`, `--peaks-csv`, `--project-root`, `--permutations`, `--bootstraps` and `--seed`.

**Panel A**: stimulation ON/OFF alpha time courses from -0.3 to 1.3 s, mean +/- SEM **across participants** (not trials). **Panel B**: participant-paired condition means in the attention window. **Panel C**: signed participant ON-minus-OFF effects, mean effect, 95% participant-bootstrap CI, and two-sided participant sign-flip permutation p-value.

The primary outcome is **baseline-relative alpha change** in percentage points, not absolute power. This is a participant-level exploratory comparison; it does not control for stimulation-block order or carryover. Frequency, ROI and time-window selection must be disclosed if informed by the observed data. No missing/bad channels are interpolated. Each participant contributes equally.

Outputs: `<PROJECT_ROOT>/derivatives/reports/group/EEG_posterior_channels_figure4_alpha/`, containing only `Figure4_alpha_suppression_report.pdf` and standalone 300-dpi PNG and PDF panels in `figures/`. The combined PDF includes methods, three panels, individual participant values, statistical results, and manuscript-ready Methods/Results drafts. No separate CSV, JSON or manuscript text file is written.
