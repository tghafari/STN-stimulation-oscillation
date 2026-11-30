#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===================================================================
G03: Figure 4 - quantify posterior alpha changes during attention.

Steps
-----
1. Read final cleaned cue-locked stim ON/OFF epochs for each participant.
2. Retain only posterior ROI sensors good in BOTH conditions.
3. Calculate trial-averaged multitaper power (2-31.5 Hz, 0.5-Hz steps).
4. Independently baseline-normalise each condition (-0.3 to -0.1 s).
5. Average each participant's selected alpha frequencies and good ROI sensors.
6. Plot group mean +/- SEM across PARTICIPANTS from -0.3 to 1.3 s.
7. Plot paired participant ON/OFF values in the 0.3-0.8 s attention window.
8. Quantify participant ON-OFF differences with a two-sided Wilcoxon
   signed-rank test; also report the median paired difference.
   Retain mean difference, bootstrap CI and sign-flip p as secondary checks.
9. Save one combined PDF containing methods, all three figures, full
   participant results, statistical summary and manuscript-ready text.
   Save standalone PNG/PDF copies of the three figure panels only.

Default alpha: each participant's OFF-derived peak +/- 1 Hz, loaded
from G02's individual_alpha_peaks.csv. Optional --band fixed uses 10-12 Hz.
The primary estimand is ON minus OFF in percentage POINTS of change from
each condition's own baseline, not an absolute-power difference.
The subject, not the trial, is the independent statistical unit.

The attention window and ROI are configurable. This analysis is
exploratory if these choices were made after looking at the data.
The test does not adjust for DBS block order, carryover or other
period-level confounding; interpret causal claims accordingly.

Run from the repository root:
    python analysis/group/EEG_posterior_channels/G03_figure4_alpha_suppression.py \\
        --subjects 101 102 103 105 106 107 108 112 113 114 115 116 118 120 121 123 \\
        --platform mac
===================================================================
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

HERE = Path(__file__).resolve().parent
SUBJECT_DIR = HERE.parents[1] / "subject" / "EEG_all_channels"
sys.path.insert(0, str(SUBJECT_DIR))

from pipeline_config import resolve_project_root, stage_path  # noqa: E402

ROI3 = ("PO3", "POz", "PO4")
ROI8 = ("PO3", "POz", "PO4", "O1", "Oz", "O2", "PO7", "PO8")
FREQS = np.arange(2.0, 32.0, 0.5)
BASELINE = (-0.3, -0.1)
PLOT_WINDOW = (-0.3, 1.3)


def arguments():
    """Read participant list and fully explicit analysis choices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", required=True)
    parser.add_argument("--platform", choices=("mac", "bluebear"), default="mac")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--session", default="01")
    parser.add_argument("--task", default="SpAtt")
    parser.add_argument("--run", default="01")
    parser.add_argument("--roi", choices=("3", "8"), default="8")
    parser.add_argument("--band", choices=("peak", "fixed"), default="peak")
    parser.add_argument("--peaks-csv", type=Path, default=None)
    parser.add_argument("--half-width", type=float, default=2.0)
    parser.add_argument("--attention", nargs=2, type=float, default=(0.1, 0.7))
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--bootstraps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    args.subjects = [str(s).removeprefix("sub-") for s in args.subjects]
    if len(set(args.subjects)) != len(args.subjects):
        parser.error("Duplicate participant IDs")
    if len(args.subjects) < 2:
        parser.error("At least two participants are needed for group inference")
    if not (0 < args.half_width <= 4):
        parser.error("--half-width must be between 0 and 4 Hz")
    if not (0 <= args.attention[0] < args.attention[1] <= 1.3):
        parser.error("--attention must lie within 0 to 1.3 s")
    if args.permutations < 100 or args.bootstraps < 100:
        parser.error("At least 100 permutations and bootstraps are required")
    return args


def read_peaks(root, args):
    """Read OFF-derived peaks; never estimate peaks from ON-OFF differences."""
    if args.band == "fixed":
        return {}
    path = args.peaks_csv or (
    root / "derivatives" / "reports" / "group"
    / "individual_alpha_peaks.csv"
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing OFF-derived alpha peaks: {path}. Run G02 first "
            "or specify --peaks-csv."
        )
    frame = pd.read_csv(path, dtype={"subject": str})
    if not {"subject", "peak_hz"}.issubset(frame.columns):
        raise ValueError("Peak CSV needs subject and peak_hz columns")
    frame["subject"] = frame.subject.str.removeprefix("sub-")
    if frame.subject.duplicated().any():
        raise ValueError("Duplicate participants in alpha-peak CSV")
    peaks = dict(zip(frame.subject, pd.to_numeric(frame.peak_hz)))
    for subject in args.subjects:
        if subject not in peaks or not 8 <= peaks[subject] <= 12:
            raise ValueError(f"sub-{subject}: missing/invalid 8-12 Hz OFF peak")
    return peaks


def load_epochs(root, subject, args):
    """Read both conditions, selecting left/right cue trials together."""
    result = {}
    for condition in ("no-stim", "stim"):
        filename = stage_path(
            root, subject, args.session, args.task, args.run,
            condition, "clean", "epo"
        )
        epochs = mne.read_epochs(filename, preload=True, verbose=False)
        cues = [
            cue for cue in ("cue_onset_left", "cue_onset_right")
            if cue in epochs.event_id
        ]
        if not cues:
            raise ValueError(f"sub-{subject}: no cue events in {filename}")
        result[condition] = epochs[cues]
    return result


def subject_curves(root, subject, args, peaks):
    """Calculate two baseline-relative alpha curves for one participant.

    Trial-average power first, then independently percent-baseline
    correct each sensor/frequency within each stimulation condition.
    Average sensors and selected frequency bins last.
    """
    epochs = load_epochs(root, subject, args)
    roi = ROI3 if args.roi == "3" else ROI8
    channels = [
        ch for ch in roi
        if all(
            ch in ep.copy().pick("eeg").ch_names
            and ch not in ep.info["bads"]
            for ep in epochs.values()
        )
    ]
    if not channels:
        raise ValueError(f"sub-{subject}: no shared good ROI sensors")

    peak = peaks.get(subject)
    low, high = (
        (10.0, 12.0) if args.band == "fixed"
        else (peak - args.half_width, peak + args.half_width)
    )
    frequency_mask = (FREQS >= low - 1e-9) & (FREQS <= high + 1e-9)
    if not frequency_mask.any():
        raise ValueError(f"sub-{subject}: no alpha frequency bins")

    curves = {}
    times = None
    counts = {}
    for condition, ep in epochs.items():
        tfr = ep.copy().pick(channels).compute_tfr(
            method="multitaper",
            freqs=FREQS,
            n_cycles=FREQS / 2,
            time_bandwidth=2.0,
            use_fft=True,
            zero_mean=True,
            return_itc=False,
            average=True,
            decim=2,
            n_jobs=args.n_jobs,
            verbose=False,
        )
        if times is None:
            times = tfr.times.copy()
        elif not np.array_equal(times, tfr.times):
            raise ValueError(f"sub-{subject}: condition time axes differ")
        tfr.apply_baseline(BASELINE, mode="percent")
        # MNE mode='percent' returns fractional change; multiply by 100.
        curves[condition] = (
            100.0 * tfr.data[:, frequency_mask, :].mean(axis=(0, 1))
        )
        counts[condition] = len(ep)

    if not all(np.isfinite(value).all() for value in curves.values()):
        raise ValueError(f"sub-{subject}: nonfinite alpha values")
    return times, curves, channels, counts, peak, (low, high)


def permutation_p(differences, iterations, seed):
    """Two-sided participant sign-flip test of the signed mean effect."""
    rng = np.random.default_rng(seed)
    observed = abs(float(differences.mean()))
    n = len(differences)
    if n <= 16:
        # Exact sign-flip test, including the observed configuration.
        null = np.empty(1 << n)
        for mask in range(1 << n):
            signs = np.array([
                -1 if (mask >> index) & 1 else 1
                for index in range(n)
            ])
            null[mask] = abs(np.mean(differences * signs))
        return float(np.count_nonzero(null >= observed - 1e-12) / len(null)), "exact"
    signs = rng.choice((-1, 1), size=(iterations, n))
    null = np.abs((signs * differences).mean(axis=1))
    p = (1 + np.count_nonzero(null >= observed - 1e-12)) / (iterations + 1)
    return float(p), "Monte Carlo"


def bootstrap_ci(differences, iterations, seed):
    """Participant-resampling percentile CI for the signed mean difference."""
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(differences), size=(iterations, len(differences))
    )
    means = differences[indices].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def panel_a(times, off, on):
    """Group mean +/- between-participant SEM, never trial SEM."""
    fig, ax = plt.subplots(figsize=(9, 5.4), constrained_layout=True)
    for values, color, label in (
        (off, "tab:blue", "STN stimulation OFF"),
        (on, "tab:orange", "STN stimulation ON"),
    ):
        mean = values.mean(axis=0)
        sem = values.std(axis=0, ddof=1) / np.sqrt(len(values))
        ax.plot(times, mean, color=color, linewidth=2, label=label)
        ax.fill_between(
            times, mean - sem, mean + sem, color=color, alpha=0.22
        )
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.axvline(1.2, color="gray", linestyle="--", linewidth=1)
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.set(
        title=f"A | Posterior alpha (n={len(off)} participants)",
        xlabel="Time relative to cue onset (s)",
        ylabel="Power change from condition baseline (%)",
        xlim=PLOT_WINDOW,
    )
    ax.legend(frameon=False)
    return fig


def bootstrap_median_ci(values, iterations, seed):
    """Participant-bootstrap 95% percentile CI for a descriptive median."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(values), size=(iterations, len(values))
    )
    medians = np.median(values[indices], axis=1)
    return np.percentile(medians, [2.5, 97.5])


def panel_b(frame, bootstraps, seed):
    """Paired raincloud: half-violins, paired dots and median intervals.

    Each subject's OFF and ON observations are joined by a grey line.
    The median and its 95% participant-bootstrap CI sit INSIDE the
    left half-violin, not over the paired dots on the right.
    These marginal summaries are descriptive; Wilcoxon in panel C
    tests the signed within-subject ON-minus-OFF differences.
    """
    from scipy.stats import gaussian_kde

    fig, ax = plt.subplots(figsize=(8.4, 6), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    off = frame.off_percent.to_numpy(dtype=float)
    on = frame.on_percent.to_numpy(dtype=float)

    # A single horizontal offset for each participant preserves pairing.
    rng = np.random.default_rng(seed + 100)
    offsets = rng.uniform(0.07, 0.17, len(frame))
    x_off = offsets
    x_on = 1.0 + offsets

    # Draw the participant connections first, behind all other elements.
    for index in range(len(frame)):
        ax.plot(
            [x_off[index], x_on[index]],
            [off[index], on[index]],
            color="#A5A9AD", alpha=0.55,
            linewidth=0.85, zorder=2,
        )

    for position, values, x, color in (
        (0, off, x_off, "#3274A1"),
        (1, on, x_on, "#D98C42"),
    ):
        # Left half of each violin contains density and summary marker.
        if len(np.unique(values)) > 1:
            grid = np.linspace(values.min(), values.max(), 250)
            density = gaussian_kde(values, bw_method="scott")(grid)
            density /= density.max()
            ax.fill_betweenx(
                grid,
                position - 0.30 * density,
                position,
                facecolor=color,
                edgecolor=color,
                linewidth=1,
                alpha=0.22,
                zorder=1,
            )

        ax.scatter(
            x, values, s=29, facecolor=color,
            edgecolor="white", linewidth=0.6,
            alpha=0.95, zorder=4,
        )

        median = float(np.median(values))
        lower, upper = bootstrap_median_ci(
            values, bootstraps, seed + position
        )
        # The median and CI are placed on the half-violin.
        summary_x = position - 0.14
        ax.errorbar(
            summary_x,
            median,
            yerr=[[median - lower], [upper - median]],
            fmt="o",
            color="#454545",
            markerfacecolor="#777777",
            markeredgecolor="white",
            markeredgewidth=0.9,
            markersize=10,
            elinewidth=2.2,
            capsize=5,
            capthick=2,
            zorder=6,
        )

    ax.axhline(0, color="#9CA3AF", linestyle="--", linewidth=0.9)
    ax.set(
        xticks=[0, 1],
        xticklabels=["Stimulation OFF", "Stimulation ON"],
        xlim=(-0.45, 1.32),
        ylabel="Alpha power change from baseline (%)",
        title=f"B | Posterior alpha power (n={len(frame)})",
    )
    ax.tick_params(axis="both", labelsize=11, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#E6E8EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(
        0.5, -0.13,
        "Grey circles: condition medians; bars: 95% bootstrap CIs",
        transform=ax.transAxes,
        ha="center", va="top", fontsize=9, color="#5D6670",
    )
    return fig


def wilcoxon_results(differences):
    """Compute a two-sided signed-rank test on participant differences.

    Zero differences are omitted from ranking (Wilcox convention).
    SciPy's 'auto' method selects an appropriate calculation; ties
    and zeros can affect whether the p-value is exact.
    """
    differences = np.asarray(differences, dtype=float)
    if not np.isfinite(differences).all():
        raise ValueError("Nonfinite paired alpha differences")

    n_zero = int(np.count_nonzero(differences == 0))
    if n_zero == len(differences):
        return {
            "statistic": 0.0,
            "p": 1.0,
            "median": 0.0,
            "n_zero": n_zero,
            "n_negative": 0,
            "n_positive": 0,
        }

    result = stats.wilcoxon(
        differences,
        alternative="two-sided",
        zero_method="wilcox",
        method="auto",
    )
    return {
        "statistic": float(result.statistic),
        "p": float(result.pvalue),
        "median": float(np.median(differences)),
        "n_zero": n_zero,
        "n_negative": int(np.count_nonzero(differences < 0)),
        "n_positive": int(np.count_nonzero(differences > 0)),
    }


def panel_c(frame, wilcoxon):
    """Show each signed participant effect and the Wilcoxon results.

    The red vertical line indicates the sample median paired difference.
    No confidence interval for the median is implied.
    """
    ordered = frame.sort_values("difference_pp")
    fig, ax = plt.subplots(
        figsize=(9, max(6, len(frame) * 0.33)),
        constrained_layout=True,
    )
    y = np.arange(len(ordered))
    effects = ordered.difference_pp.to_numpy()
    colors = np.where(effects < 0, "tab:blue", "tab:orange")

    ax.scatter(effects, y, c=colors, s=45, zorder=3)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.axvline(
        wilcoxon["median"],
        color="tab:red",
        linewidth=2,
        label=f"Median ON - OFF: {wilcoxon['median']:+.2f} pp",
    )
    ax.set(
        yticks=y,
        yticklabels=["sub-" + s for s in ordered.subject],
        xlabel="Stimulation ON - OFF (percentage points)",
        title=(
            "C | Individual alpha differences\n"
            f"Wilcoxon signed-rank: W = {wilcoxon['statistic']:.3g}, "
            f"two-sided p = {np.floor(wilcoxon['p'] * 1000) / 1000:.3f}"
        ),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", frameon=False)
    return fig


def text_page(title, paragraphs):
    """Create a PDF text page with automatic line wrapping and pagination."""
    lines = []
    for paragraph in paragraphs:
        lines.extend(textwrap.wrap(str(paragraph), width=105))
        lines.append("")
    pages = []
    for start in range(0, len(lines), 28):
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        ax.axis("off")
        ax.text(0.05, 0.95, title, fontsize=16, weight="bold",
                va="top", transform=ax.transAxes)
        ax.text(0.05, 0.87, "\n".join(lines[start:start + 28]),
                fontsize=10, va="top", family="monospace",
                linespacing=1.55, transform=ax.transAxes)
        pages.append(fig)
    return pages


def main():
    """Save the complete PDF report and standalone figure panels only."""
    args = arguments()
    root = resolve_project_root(args.platform, args.project_root)
    peaks = read_peaks(root, args)
    output = args.output_dir or (
        root / "derivatives" / "reports" / "group"
        / "EEG_posterior_channels_figure4_alpha"
    )
    output.mkdir(parents=True, exist_ok=True)
    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)

    rows, off_curves, on_curves = [], [], []
    times_common = None
    for subject in args.subjects:
        times, curves, channels, counts, peak, band = subject_curves(
            root, subject, args, peaks
        )
        if times_common is None:
            times_common = times
        elif not np.array_equal(times_common, times):
            raise ValueError(f"sub-{subject}: inconsistent TFR time axis")
        attention = (
            (times >= args.attention[0]) & (times <= args.attention[1])
        )
        if not attention.any():
            raise ValueError("No TFR samples in attention window")
        off_value = float(curves["no-stim"][attention].mean())
        on_value = float(curves["stim"][attention].mean())
        rows.append({
            "subject": subject,
            "off_percent": off_value,
            "on_percent": on_value,
            "difference_pp": on_value - off_value,
            "n_off_trials": counts["no-stim"],
            "n_on_trials": counts["stim"],
            "channels": ";".join(channels),
            "n_channels": len(channels),
            "off_peak_hz": peak,
            "band_low_hz": band[0],
            "band_high_hz": band[1],
        })
        off_curves.append(curves["no-stim"])
        on_curves.append(curves["stim"])
        print(f"sub-{subject}: ON-OFF = {on_value - off_value:.2f} pp")

    frame = pd.DataFrame(rows)
    mask = (
        (times_common >= PLOT_WINDOW[0])
        & (times_common <= PLOT_WINDOW[1])
    )
    times = times_common[mask]
    off = np.stack(off_curves)[:, mask]
    on = np.stack(on_curves)[:, mask]
    differences = frame.difference_pp.to_numpy()
    mean = float(differences.mean())
    ci = bootstrap_ci(differences, args.bootstraps, args.seed)
    p, method = permutation_p(differences, args.permutations, args.seed)
    wilcoxon = wilcoxon_results(differences)

    band_text = (
        "fixed 10-12 Hz" if args.band == "fixed"
        else f"individual OFF peak +/- {args.half_width:g} Hz"
    )
    methods = [
        "Question: Is STN stimulation associated with a consistent "
        "change in posterior alpha modulation during cue-guided attention?",
        f"Participants: {len(frame)}; " + ", ".join("sub-" + s for s in args.subjects),
        "Input: final cleaned cue-locked EEG epochs; left and right cue "
        "trials pooled separately within stimulation ON and OFF.",
        f"ROI: {args.roi} posterior sensors; only sensors present and "
        "marked good in both conditions retained within each participant. "
        "Missing sensors are not interpolated.",
        "Multitaper TFR: 2-31.5 Hz in 0.5-Hz steps, cycles = frequency/2, "
        "time-bandwidth = 2, FFT, decimation = 2; trials averaged within "
        "condition before baseline normalisation.",
        f"Alpha selection: {band_text}. Individual peaks come from "
        "unbaselined OFF power estimated independently of the ON-OFF contrast.",
        "For each sensor/frequency and condition, power is expressed as "
        "100 * (P / mean baseline P - 1), baseline -0.3 to -0.1 s. "
        "Selected frequencies and channels are then averaged per participant.",
        "Panel A: equal-weight group mean of participant alpha curves, "
        "with SEM = SD across participants / sqrt(n), from -0.3 to 1.3 s.",
        f"Panel B: raincloud distributions of participant condition means from "
        f"{args.attention[0]:g} to {args.attention[1]:g} s. "
        "Grey circles are the descriptive median in each condition; "
        "error bars show separate 95% participant-bootstrap percentile "
        "CIs for those condition medians. Wilcoxon does NOT test "
        "the two marginal condition medians: it ranks paired differences.",
        "Panel C: participant ON-minus-OFF effects in percentage points, "
        "with the sample median and two-sided Wilcoxon signed-rank W/p. "
        "The test ranks absolute nonzero paired differences; a location "
        "interpretation assumes a reasonably symmetric difference distribution.",
        "Secondary summary: mean paired difference and 95% percentile "
        "bootstrap CI obtained by resampling participants with replacement.",
        f"Two-sided participant sign-flip test: {method}; "
        f"seed {args.seed}; requested Monte Carlo draws {args.permutations}.",
        "Limitations: frequency, ROI and attention-window selection may "
        "be exploratory; the sign-flip test assumes exchangeable signs "
        "under the null and does not adjust for stimulation period order, "
        "carryover, clinical state or other time-varying confounds. "
        "This analysis does not test absolute (unbaselined) alpha power.",
    ]
    results = [
        f"Wilcoxon signed-rank W = {wilcoxon['statistic']:.4g}; "
        f"two-sided p = {wilcoxon['p']:.5g}.",
        f"Median paired ON-OFF difference = {wilcoxon['median']:+.3f} pp.",
        f"Negative differences: {wilcoxon['n_negative']}; "
        f"positive: {wilcoxon['n_positive']}; "
        f"exact zeros: {wilcoxon['n_zero']}.",
        "Wilcoxon p-values may use an approximation when there are "
        "ties or zeros; the median is descriptive, not a Wilcoxon CI.",
        "Secondary mean-based sensitivity analysis:",
        f"Mean paired ON-OFF difference: {mean:.3f} percentage points.",
        f"95% participant-bootstrap CI: [{ci[0]:.3f}, {ci[1]:.3f}] pp.",
        f"Two-sided participant sign-flip p = {p:.5g} ({method}).",
        f"Participants with negative ON-OFF difference: "
        f"{int(np.sum(differences < 0))}/{len(differences)}.",
        "The signed effect measures relative cue-associated alpha "
        "modulation, not absolute alpha-power suppression.",
    ]
    manuscript = [
        "METHODS (editable draft; verify before manuscript use): "
        "Cue-locked, cleaned EEG epochs from stimulation ON and OFF "
        "were analysed with multitaper time-frequency decomposition "
        "(2-31.5 Hz, 0.5-Hz steps, cycles = frequency/2, time-bandwidth = 2). "
        "Within each participant, cue-left and cue-right trials were pooled, "
        "and power was averaged across trials separately for each condition. "
        "Power at each sensor and frequency was expressed as percentage "
        "change relative to the condition-specific -0.3 to -0.1 s baseline. "
        f"Alpha was averaged over {band_text} and retained good sensors "
        f"from ROI{args.roi}. Participant alpha curves were averaged with "
        "equal weight; shading indicates SEM across participants. "
        f"The participant-level comparison was alpha change from "
        f"{args.attention[0]:g} to {args.attention[1]:g} s after cue onset. "
        "Paired ON-minus-OFF participant differences were assessed "
        "using a two-sided Wilcoxon signed-rank test. The sample "
        "median paired difference was reported descriptively. "
        "In the raincloud plot, grey circles indicate the median "
        "of each condition and error bars indicate 95% participant-"
        "bootstrap CIs; these are descriptive and are not the "
        "Wilcoxon test statistic. "
        "As a secondary mean-based sensitivity analysis, a "
        "two-sided participant sign-flip permutation test was "
        "performed and a 95% percentile bootstrap confidence interval "
        "for the mean paired difference was calculated.",
        "RESULTS (editable draft; report as exploratory if windows "
        "were chosen after inspecting the data): "
        f"In {len(frame)} participants, the median stimulation "
        f"ON-minus-OFF alpha difference was "
        f"{wilcoxon['median']:+.2f} percentage points "
        f"(Wilcoxon signed-rank W = {wilcoxon['statistic']:.3g}, "
        f"two-sided p = {np.floor(wilcoxon['p'] * 1000) / 1000:.3f}). "
        f"The mean difference was {mean:+.2f} percentage points "
        f"(95% participant-bootstrap CI {ci[0]:.2f} to {ci[1]:.2f}; "
        f"two-sided sign-flip p = {p:.4g}). "
        "These values describe baseline-relative posterior alpha "
        "modulation during the selected cue-attention window. "
        "Do not interpret them as evidence of altered absolute "
        "alpha power without a separate unbaselined analysis.",
    ]

    participant_details = [
        "Subject | OFF (%) | ON (%) | ON-OFF (pp) | "
        "OFF/ON trials | Good sensors | Peak (Hz) | Band (Hz)"
    ]
    for row in frame.itertuples(index=False):
        peak_text = (
            f"{row.off_peak_hz:.1f}" if pd.notna(row.off_peak_hz)
            else "fixed"
        )
        participant_details.append(
            f"sub-{row.subject} | {row.off_percent:.2f} | "
            f"{row.on_percent:.2f} | {row.difference_pp:+.2f} | "
            f"{row.n_off_trials}/{row.n_on_trials} | "
            f"{row.n_channels} | {peak_text} | "
            f"{row.band_low_hz:.1f}-{row.band_high_hz:.1f}"
        )
    participant_details.append(
        "Sensor identities by participant (only sensors good in both "
        "conditions):"
    )
    for row in frame.itertuples(index=False):
        participant_details.append(f"sub-{row.subject}: {row.channels}")

    figures = (
        ("Figure4A_alpha_timecourse", panel_a(times, off, on)),
        ("Figure4B_paired_alpha", panel_b(frame, args.bootstraps, args.seed)),
        ("Figure4C_effect_size", panel_c(frame, wilcoxon)),
    )
    with PdfPages(output / "Figure4_alpha_suppression_report.pdf") as pdf:
        for page in text_page("Figure 4 | Analysis methods", methods):
            pdf.savefig(page)
            plt.close(page)
        for name, fig in figures:
            fig.savefig(figure_dir / f"{name}.png", dpi=300)
            fig.savefig(figure_dir / f"{name}.pdf")
            pdf.savefig(fig)
            plt.close(fig)
        for page in text_page(
            "Figure 4 | Participant-level results", participant_details
        ):
            pdf.savefig(page)
            plt.close(page)
        for page in text_page("Figure 4 | Numerical results", results):
            pdf.savefig(page)
            plt.close(page)
        for page in text_page(
            "Figure 4 | Manuscript-ready editable draft", manuscript
        ):
            pdf.savefig(page)
            plt.close(page)

    print(f"Saved combined report and standalone figures in: {output}")


if __name__ == "__main__":
    main()
