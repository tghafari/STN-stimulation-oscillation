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

### Figure 4 G03: Wilcoxon presentation

G03 saves three separate manuscript figure panels (PNG and PDF) and a single comprehensive PDF report. Panel A shows the group mean +/- SEM of alpha power across participants, from -0.3 to 1.3 s. Panel B shows each participant's paired OFF and ON alpha values, connected by a line. Panel C shows individual signed ON-minus-OFF differences (negative = reduced baseline-relative alpha during stimulation), with the sample median and two-sided Wilcoxon signed-rank W and p-value. The median line is descriptive; it is not a Wilcoxon confidence interval.

The report includes detailed processing and statistical methods, participant audit, Wilcoxon results, a secondary sign-flip test of the mean and bootstrap CI for the mean, and automatically populated manuscript Methods/Results drafts. The default settings are OFF-derived individual alpha peak +/-2 Hz, ROI8 and 0.1-0.7 s after cue onset, with condition-specific baseline -0.3 to -0.1 s. Analyses selected after inspecting the data must be reported as exploratory.

#### Figure 4B median summaries

G03's paired participant plot retains individual ON/OFF values and connecting lines. A larger grey circle marks the descriptive median for each condition; grey error bars show 95% participant-bootstrap percentile confidence intervals for those marginal medians. **Wilcoxon is calculated on the paired ON-minus-OFF differences, not on the two separate condition medians.** Panel C reports the two-sided Wilcoxon p-value to three decimal places.

#### Figure 4 violin plot and p-value display

Panel B uses ON and OFF violin distributions of participant-level alpha values, overlaid with small participant dots and subtle paired lines. Grey circles show each condition's descriptive median, with participant-bootstrap 95% CIs. These marginal medians are **not** the statistic tested by Wilcoxon, which uses paired ON-minus-OFF differences. Panel C truncates the displayed two-sided Wilcoxon p-value to three decimal places without rounding; full-precision values are still used for inference. Values below 0.001 may display as 0.000 and must not be interpreted as literally zero.

#### Figure 4B: publication-style raincloud panel

The previous full violin is replaced by a restrained half-violin/raincloud using SciPy Gaussian KDE and Matplotlib. The left half shows a density estimate truncated to observed values, right-hand points show every participant, and the grey circle with capped error bar shows the descriptive condition median and 95% participant-bootstrap CI. The within-participant Wilcoxon result remains in panel C. For small samples, interpret the density shape cautiously: the participant dots are the observed data.

Figure 4B paired raincloud update: each participant's OFF and ON dots are joined by a thin grey line. The large grey median markers and their 95% participant-bootstrap CIs are positioned on the left half of each violin, away from the individual dots. The paired Wilcoxon test still uses within-participant differences (panel C).
