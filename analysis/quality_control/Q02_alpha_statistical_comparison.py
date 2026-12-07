#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==========================================================================
QC02: Compare six statistical approaches to posterior alpha modulation.

Steps
-----
1. Read cleaned cue epochs for DBS ON and OFF, with both cue directions.
2. Select the eight posterior sensors retained in both conditions.
3. Read OFF-derived individual alpha peaks and select peak +/- 2 Hz.
4. Compute multitaper power per trial, 0.5-Hz frequency resolution.
5. Normalize each condition to its OWN -0.3 to -0.1 s baseline.
6. Average alpha from 0.1 to 0.7 s and retained ROI8 sensors.
7. Test paired participant ON-OFF differences using two-sided and one-sided paired t-tests,
   exact/Monte Carlo two-sided sign flips, Wilcoxon and exact sign test.
8. For block-aware modelling, match cleaned trials to VERIFIED
   stimulation periods using B03 trial_alpha.csv, then fit a
   mixed-effects model to four period means per participant with
   stimulation and chronological period as fixed effects and a
   participant random intercept.
9. Save a SINGLE standalone QC PDF with methods, assumptions, diagnostics,
   numerical findings and an editable manuscript interpretation.

IMPORTANT
---------
All tests are two-sided except the additional paired t-test (ON < OFF). Multiple tests on the same dataset are
sensitivity analyses, not independent confirmations. Do not select
the smallest p-value as the primary result.

The mixed model is observational with respect to period order and
cannot eliminate unmeasured carryover effects or identify a causal
stimulation effect when order and condition are confounded.
The participant-paired tests use condition-wise normalized alpha.
The block model uses block means of the SAME normalized trial values.

Run from repository root:
python analysis/quality_control/Q02_alpha_statistical_comparison.py \
    --subjects 101 102 103 105 106 107 108 112 113 114 115 116 118 120 121 123
==========================================================================
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import warnings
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
ANALYSIS = HERE.parent
CONFIG = ANALYSIS / "subject" / "EEG_all_channels"
if str(CONFIG) not in sys.path:
    sys.path.insert(0, str(CONFIG))

from pipeline_config import resolve_project_root, stage_path

ROI8 = ("PO3", "POz", "PO4", "O1", "Oz", "O2", "PO7", "PO8")
FREQS = np.arange(2.0, 32.0, 0.5)
BASELINE = (-0.3, -0.1)
ATTENTION = (0.1, 0.7)
HALF_WIDTH = 2.0


def arguments():
    """Parse subject list, validated mapping, and random seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", required=True)
    parser.add_argument("--platform", choices=("mac", "bluebear"), default="mac")
    parser.add_argument("--project-root")
    parser.add_argument("--session", default="01")
    parser.add_argument("--task", default="SpAtt")
    parser.add_argument("--run", default="01")
    parser.add_argument("--peaks-csv", type=Path)
    parser.add_argument("--trial-csv", type=Path)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    args.subjects = [str(s).removeprefix("sub-") for s in args.subjects]
    if len(args.subjects) != len(set(args.subjects)):
        parser.error("Duplicate participant IDs")
    if len(args.subjects) < 3:
        parser.error("At least three participants are required")
    if args.permutations < 100:
        parser.error("--permutations must be >= 100")
    return args


def peaks_for_subjects(root, args):
    """Read alpha peaks selected from DBS OFF independently of ON-OFF."""
    path = args.peaks_csv or (
        root / "derivatives" / "reports" / "group"
        / "individual_alpha_peaks.csv"
    )
    frame = pd.read_csv(path, dtype={"subject": str})
    if not {"subject", "peak_hz"}.issubset(frame.columns):
        raise ValueError("Peak CSV needs subject and peak_hz")
    frame.subject = frame.subject.str.removeprefix("sub-")
    if frame.subject.duplicated().any():
        raise ValueError("Duplicate peak subjects")
    peaks = dict(zip(frame.subject, pd.to_numeric(frame.peak_hz)))
    for subject in args.subjects:
        if subject not in peaks or not 8 <= peaks[subject] <= 12:
            raise ValueError(f"sub-{subject}: missing/invalid OFF alpha peak")
    return peaks, path


def load_epochs(root, subject, args):
    """Load both cleaned cue conditions, keeping only valid cue events."""
    result = {}
    for condition in ("no-stim", "stim"):
        path = stage_path(
            root, subject, args.session, args.task, args.run,
            condition, "clean", "epo"
        )
        epochs = mne.read_epochs(path, preload=True, verbose=False)
        cues = [
            name for name in ("cue_onset_left", "cue_onset_right")
            if name in epochs.event_id
        ]
        if not cues:
            raise ValueError(f"sub-{subject}: missing cue events")
        result[condition] = epochs[cues]
    return result


def trial_alpha(ep, channels, peak, n_jobs):
    """Single-trial alpha using a common condition-specific baseline.

    The denominator is the average BASELINE power across trials and
    baseline samples, for each sensor and frequency. This preserves
    equivalence with condition-trial-averaged percent-baselined TFRs
    while retaining individual trial values for block modelling.
    """
    tfr = ep.copy().pick(channels).compute_tfr(
        method="multitaper",
        freqs=FREQS,
        n_cycles=FREQS / 2,
        time_bandwidth=2.0,
        use_fft=True,
        zero_mean=True,
        return_itc=False,
        average=False,
        decim=2,
        n_jobs=n_jobs,
        verbose=False,
    )
    base = (tfr.times >= BASELINE[0]) & (tfr.times <= BASELINE[1])
    window = (tfr.times >= ATTENTION[0]) & (tfr.times <= ATTENTION[1])
    band = (
        (tfr.freqs >= peak - HALF_WIDTH - 1e-9)
        & (tfr.freqs <= peak + HALF_WIDTH + 1e-9)
    )
    if not (base.any() and window.any() and band.any()):
        raise ValueError("Missing baseline, attention, or alpha TFR bins")
    denominator = tfr.data[..., base].mean(axis=(0, 3))
    if not np.isfinite(denominator).all() or np.any(denominator <= 0):
        raise ValueError("Nonpositive/nonfinite baseline power")
    relative = 100.0 * (
        tfr.data / denominator[None, :, :, None] - 1.0
    )
    values = relative[:, :, band, :][:, :, :, window].mean(axis=(1, 2, 3))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite alpha power")
    return values


def extract(root, args, peaks):
    """Return subject means and per-trial values, same alpha definition."""
    participants = []
    by_condition = {}
    for subject in args.subjects:
        epochs = load_epochs(root, subject, args)
        channels = [
            ch for ch in ROI8
            if all(
                ch in ep.copy().pick("eeg").ch_names
                and ch not in ep.info["bads"]
                for ep in epochs.values()
            )
        ]
        if not channels:
            raise ValueError(f"sub-{subject}: no good common ROI8 sensors")
        values = {
            condition: trial_alpha(
                epochs[condition], channels, peaks[subject], args.n_jobs
            )
            for condition in ("no-stim", "stim")
        }
        by_condition[subject] = values
        off, on = values["no-stim"].mean(), values["stim"].mean()
        participants.append({
            "subject": subject,
            "off": float(off),
            "on": float(on),
            "difference": float(on - off),
            "n_off": len(values["no-stim"]),
            "n_on": len(values["stim"]),
            "peak_hz": peaks[subject],
            "n_channels": len(channels),
            "channels": ", ".join(channels),
        })
        print(f"sub-{subject}: ON-OFF {on - off:+.3f} percentage points")
    return pd.DataFrame(participants), by_condition


def sign_flip(differences, permutations, seed):
    """Exact for <=16 subjects, otherwise reproducible Monte Carlo."""
    observed = abs(float(differences.mean()))
    n = len(differences)
    if n <= 16:
        count = 0
        for mask in range(1 << n):
            signs = np.array([
                -1 if mask & (1 << i) else 1 for i in range(n)
            ])
            count += abs(np.mean(differences * signs)) >= observed - 1e-12
        return count / (1 << n), f"exact ({1 << n} sign patterns)"
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(permutations):
        signs = rng.choice((-1, 1), size=n)
        count += abs(np.mean(differences * signs)) >= observed - 1e-12
    return (count + 1) / (permutations + 1), f"Monte Carlo ({permutations})"


def paired_tests(frame, args):
    """Compute paired tests on the SAME subject effects, including ON < OFF."""
    differences = frame.difference.to_numpy(dtype=float)
    t = stats.ttest_rel(frame["on"], frame["off"], alternative="two-sided")
    t_less = stats.ttest_rel(frame["on"], frame["off"], alternative="less")
    perm_p, perm_type = sign_flip(
        differences, args.permutations, args.seed
    )
    if np.allclose(differences, 0):
        w_stat, w_p = 0.0, 1.0
    else:
        w = stats.wilcoxon(
            differences, alternative="two-sided", zero_method="wilcox",
            method="auto",
        )
        w_stat, w_p = float(w.statistic), float(w.pvalue)
    positive = int(np.sum(differences > 0))
    negative = int(np.sum(differences < 0))
    nonzero = positive + negative
    sign_p = (
        stats.binomtest(positive, nonzero, 0.5, "two-sided").pvalue
        if nonzero else 1.0
    )
    sem = stats.sem(differences)
    t_ci = stats.t.interval(
        0.95, len(differences) - 1, loc=differences.mean(), scale=sem
    )
    results = [
        ("Paired t-test", float(t.statistic), float(t.pvalue),
         "t statistic; mean difference assumes approximately normal subject differences"),
        ("Paired t-test (one-sided: ON < OFF)", float(t_less.statistic), float(t_less.pvalue),
         "Directional alternative: mean ON-OFF < 0; exploratory unless prespecified"),
        ("Two-sided sign-flip", float(differences.mean()), float(perm_p),
         f"mean signed difference; {perm_type}; null sign symmetry"),
        ("Wilcoxon signed-rank", w_stat, w_p,
         "signed ranks; assumes symmetric differences for location interpretation"),
        ("Exact sign test", float(positive), float(sign_p),
         f"{positive} positive, {negative} negative, {len(differences)-nonzero} zero; direction only"),
    ]
    return results, t_ci


def verified_block_means(frame, by_condition, root, args):
    """Join per-trial alpha to verified B03 mapping and aggregate per period.

    Fails rather than silently running a misleading block model when
    trial-to-period mapping is absent, unverified or incomplete.
    """
    path = args.trial_csv or (
        root / "derivatives" / "reports" / "group"
        / "trials_assigning_to_blocks_report" / "trial_alpha.csv"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Verified B03 trial mapping not found: {path}. "
            "Run B03 on the complete participant set first."
        )
    mapping = pd.read_csv(path, dtype={"subject": str})
    needed = {
        "subject", "source_condition", "trial_index_in_condition",
        "stimulation_period", "dbs_on", "label_verified",
    }
    if needed - set(mapping.columns):
        raise ValueError(f"B03 mapping missing: {sorted(needed-set(mapping.columns))}")
    mapping.subject = mapping.subject.str.removeprefix("sub-")
    records = []
    for subject in args.subjects:
        rows = mapping[mapping.subject == subject].copy()
        if rows.empty or not rows.label_verified.astype(str).str.lower().eq("true").all():
            raise ValueError(f"sub-{subject}: missing/unverified B03 mapping")
        for condition in ("no-stim", "stim"):
            selected = rows[rows.source_condition == condition].copy()
            values = by_condition[subject][condition]
            indices = selected.trial_index_in_condition.to_numpy(dtype=int)
            if len(indices) != len(values) or not np.array_equal(
                np.sort(indices), np.arange(len(values))
            ):
                raise ValueError(f"sub-{subject} {condition}: mapping/epoch mismatch")
            for item in selected.itertuples(index=False):
                is_on = condition == "stim"
                if (str(item.dbs_on).lower() == "true") != is_on:
                    raise ValueError(f"sub-{subject}: B03 ON/OFF label mismatch")
                period = int(item.stimulation_period)
                if period not in (1, 2, 3, 4):
                    raise ValueError(f"sub-{subject}: invalid period {period}")
                records.append({
                    "subject": subject,
                    "period": period,
                    "stim": int(is_on),
                    "alpha": float(values[int(item.trial_index_in_condition)]),
                })
    trials = pd.DataFrame(records)
    blocks = trials.groupby(["subject", "period"], as_index=False).agg(
        stim=("stim", "first"),
        alpha=("alpha", "mean"),
        n_trials=("alpha", "size"),
        label_consistency=("stim", "nunique"),
    )
    if (blocks.label_consistency != 1).any():
        raise ValueError("Mixed stimulation labels within a period")
    for subject in args.subjects:
        group = blocks[blocks.subject == subject]
        if (
            len(group) != 4
            or group.period.nunique() != 4
            or group.stim.sum() != 2
        ):
            raise ValueError(f"sub-{subject}: expected 4 periods, 2 ON and 2 OFF")
    return blocks, path


def mixed_model(blocks):
    """Random-intercept mixed model, stimulation + linear period order.

    Models four period means per participant (not pseudoreplicated
    individual trials). Period is centered to improve conditioning.
    """
    import statsmodels.formula.api as smf

    data = blocks.copy()
    data["period_centered"] = data.period - 2.5
    design = np.column_stack((
        np.ones(len(data)),
        data.stim.to_numpy(),
        data.period_centered.to_numpy(),
    ))
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError(
            "Stimulation and chronological period are linearly confounded; "
            "the model cannot identify a stimulation coefficient."
        )
    model = smf.mixedlm(
        "alpha ~ stim + period_centered",
        data=data,
        groups=data["subject"],
        re_formula="1",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = model.fit(reml=False, method="lbfgs", maxiter=200)
    if not fitted.converged:
        raise RuntimeError("Mixed model did not converge")
    interval = fitted.conf_int().loc["stim"]
    return {
        "estimate": float(fitted.params["stim"]),
        "se": float(fitted.bse["stim"]),
        "p": float(fitted.pvalues["stim"]),
        "ci": (float(interval.iloc[0]), float(interval.iloc[1])),
        "period_coefficient": float(fitted.params["period_centered"]),
        "period_p": float(fitted.pvalues["period_centered"]),
        "warnings": [str(w.message) for w in caught],
        "summary": str(fitted.summary()),
    }


def text_pages(title, paragraphs):
    """Paginate wrapped text into readable landscape PDF pages."""
    lines = []
    for paragraph in paragraphs:
        lines.extend(textwrap.wrap(str(paragraph), width=104))
        lines.append("")
    for start in range(0, len(lines), 30):
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        ax.axis("off")
        ax.text(0.045, 0.95, title, transform=ax.transAxes,
                fontsize=16, fontweight="bold", va="top")
        ax.text(0.045, 0.87, "\n".join(lines[start:start + 30]),
                transform=ax.transAxes, fontsize=10,
                family="monospace", va="top", linespacing=1.5)
        yield fig


def save_page(pdf, figure):
    """Add figure to the single PDF and release plotting memory."""
    pdf.savefig(figure)
    plt.close(figure)


def publication_figure(frame, t_ci):
    """Paired participant means and unadjusted mean paired effect with 95% CI."""
    with plt.rc_context({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "ps.fonttype": 42}):
        fig, (ax, effect) = plt.subplots(1, 2, figsize=(7.2, 3.6),
                                         layout="constrained")
        off = frame["off"].to_numpy(dtype=float)
        on = frame["on"].to_numpy(dtype=float)
        d = frame["difference"].to_numpy(dtype=float)
        for a, b in zip(off, on):
            ax.plot([0, 1], [a, b], color="0.65", lw=.8, zorder=1)
        ax.scatter(np.zeros(len(off)), off, color="#526579", s=24, zorder=2)
        ax.scatter(np.ones(len(on)), on, color="#007C83", s=24, zorder=2)
        ax.set(xticks=[0, 1], xticklabels=["DBS OFF", "DBS ON"],
               xlim=(-.35, 1.35), ylabel="Baseline-relative alpha power (%)")
        ax.axhline(0, color="0.7", lw=.7, ls=":")
        ax.set_title("A   Paired participant means", loc="left", fontweight="bold")
        effect.axhline(0, color="0.45", ls="--", lw=.8)
        jitter = np.random.default_rng(42).uniform(-.13, .13, len(d))
        effect.scatter(jitter, d, color="#007C83", s=24, alpha=.8)
        mean = float(d.mean())
        lo, hi = map(float, t_ci)
        if np.isfinite([lo, hi]).all():
            effect.errorbar(.65, mean, yerr=[[max(0, mean-lo)], [max(0, hi-mean)]],
                            fmt="D", color="black", capsize=4, markersize=5, lw=1.4)
        else:
            effect.plot(.65, mean, "D", color="black")
        effect.set(xticks=[0, .65], xticklabels=["Participants", "Mean\n95% CI"],
                   xlim=(-.32, .98), ylabel="ON - OFF (percentage points)")
        effect.set_title("B   Paired stimulation effect", loc="left", fontweight="bold")
        fig.suptitle(f"Posterior alpha during attention (N = {len(d)})", fontsize=11)
        return fig


def main():
    """Create one QC PDF containing every test and manuscript guidance."""
    args = arguments()
    root = resolve_project_root(args.platform, args.project_root)
    peaks, peaks_path = peaks_for_subjects(root, args)
    frame, by_condition = extract(root, args, peaks)
    paired, t_ci = paired_tests(frame, args)
    differences = frame.difference.to_numpy()
    output = args.output_dir or (
        root / "derivatives" / "reports" / "group"
        / "EEG_posterior_channels_alpha_statistical_QC"
    )
    output.mkdir(parents=True, exist_ok=True)
    pdf_path = output / "QC01_alpha_statistical_comparison.pdf"

    block_error = None
    block_model = None
    block_means = None
    mapping_path = args.trial_csv or (
        root / "derivatives" / "reports" / "group"
        / "trials_assigning_to_blocks_report" / "trial_alpha.csv"
    )
    try:
        block_means, mapping_path = verified_block_means(
            frame, by_condition, root, args
        )
        block_model = mixed_model(block_means)
    except Exception as exc:
        block_error = f"{type(exc).__name__}: {exc}"
        print("BLOCK MODEL NOT ESTIMATED:", block_error)

    methods = [
        f"Participants: {', '.join('sub-'+s for s in args.subjects)}",
        "Primary quantity: baseline-relative alpha change (%) during "
        "0.1-0.7 s after cue onset, separately for DBS ON and OFF.",
        "Frequency: individual alpha peak +/-2 Hz. Peaks were estimated "
        f"from OFF condition only. Peak file: {peaks_path}",
        "ROI8: PO3, POz, PO4, O1, Oz, O2, PO7, PO8. "
        "Use only sensors retained and marked good in BOTH conditions "
        "within each participant; no interpolation.",
        "Multitaper: frequencies 2-31.5 Hz in 0.5-Hz steps, "
        "n_cycles=frequency/2, time_bandwidth=2, use_fft=True, "
        "zero_mean=True, decim=2.",
        "Baseline: -0.3 to -0.1 s. For each condition, channel and "
        "frequency, the reference is mean baseline power over ALL "
        "retained trials and baseline samples. Each trial is expressed "
        "as 100*(power/reference-1), then averaged across sensors, "
        "alpha bins and 0.1-0.7 s. This reproduces baseline correction "
        "after condition trial averaging while retaining trial values.",
        "Subject estimand: mean ON minus mean OFF, in percentage points. "
        "Each subject receives equal weight in paired tests.",
        "Paired t-test: two-sided test of mean subject difference; "
        "normality of differences relevant for small-sample inference.",
        "Additional one-sided paired t-test: alternative mean ON-OFF < 0 "
        "(lower baseline-relative alpha during ON). Same paired participants; "
        "directional inference is exploratory unless specified before inspecting data.",
        "Sign-flip: two-sided test of mean subject difference; exact "
        "enumeration for <=16 participants and seeded Monte Carlo "
        "otherwise; assumes sign-symmetric null distribution.",
        "Wilcoxon signed-rank: two-sided signed-rank test; interpretation "
        "as a location shift requires symmetric difference distribution.",
        "Exact sign test: two-sided binomial test of positive vs negative "
        "nonzero differences; tests direction, not mean magnitude.",
        "Block-aware model: four VERIFIED chronological period means "
        "per participant from B03 trial mapping. Fixed stimulation ON "
        "indicator and linear chronological period (1-4); random "
        "participant intercept; ML fit. This tests an adjusted "
        "association under strong modelling assumptions.",
        f"Block mapping: {mapping_path}",
        "Caveats: exploratory comparison of multiple tests; no "
        "multiple-testing correction; no test should be selected "
        "post hoc by p-value. Order/carryover may remain confounded "
        "with stimulation. Condition-specific baselines mean this "
        "does not test unbaselined absolute alpha power.",
    ]

    with PdfPages(pdf_path) as pdf:
        for fig in text_pages("QC01 | Methods and estimands", methods):
            save_page(pdf, fig)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                                 constrained_layout=True)
        for row in frame.itertuples(index=False):
            axes[0].plot([0, 1], [row.off, row.on],
                         color="0.65", alpha=0.7)
            axes[0].scatter([0, 1], [row.off, row.on],
                            c=["tab:blue", "tab:orange"], s=25)
        axes[0].set(
            xticks=[0, 1], xticklabels=["OFF", "ON"],
            ylabel="Baseline-relative alpha (%)",
            title="Paired subject means",
        )
        axes[1].hist(differences, bins=min(10, len(frame)),
                     color="lightsteelblue", edgecolor="black")
        axes[1].axvline(0, color="black", linestyle="--")
        axes[1].axvline(differences.mean(), color="tab:red")
        axes[1].set(
            xlabel="ON-OFF (percentage points)",
            ylabel="Participants",
            title="Distribution of paired differences",
        )
        save_page(pdf, fig)

        publication = publication_figure(frame, t_ci)
        figure_stem = output / "Q02_posterior_alpha_paired_effect"
        publication.savefig(figure_stem.with_suffix(".png"), dpi=600,
                            bbox_inches="tight", facecolor="white")
        publication.savefig(figure_stem.with_suffix(".pdf"),
                            bbox_inches="tight", facecolor="white")
        save_page(pdf, publication)
        for fig in text_pages("Publication figure | Caption", [
            "Posterior alpha modulation during DBS. (A) Participant-level "
            "baseline-relative alpha power during OFF and ON; lines connect "
            "the same participant. (B) Individual ON minus OFF differences "
            "and their equally weighted mean (diamond) with two-sided "
            "t-based 95% confidence interval. Negative differences indicate "
            "lower baseline-relative alpha during ON. Alpha was defined as "
            "the OFF-derived individual peak +/-2 Hz, averaged across "
            "available common good ROI8 sensors and 0.1-0.7 s after cue onset. "
            "Each condition was normalized to its own -0.3 to -0.1 s baseline. "
            "The effect is unadjusted for block order; all statistical tests "
            "are reported separately."
        ]):
            save_page(pdf, fig)

        results = [
            f"N={len(frame)}; mean ON-OFF={differences.mean():.4f} pp; "
            f"SD={differences.std(ddof=1):.4f} pp; "
            f"t-based 95% CI=[{t_ci[0]:.4f}, {t_ci[1]:.4f}] pp.",
            f"Shapiro-Wilk diagnostic of participant differences: "
            f"p={stats.shapiro(differences).pvalue:.5g} "
            "(diagnostic only; does not validate a test by itself).",
        ]
        for name, statistic, p, note in paired:
            sidedness = "one-sided" if "one-sided" in name else "two-sided"
            results.append(
                f"{name}: statistic={statistic:.5g}; {sidedness} p={p:.5g}. "
                + note
            )
        if block_model is None:
            results.append(
                "BLOCK MODEL NOT ESTIMATED. " + str(block_error)
            )
        else:
            results.extend([
                "Block-aware random-intercept mixed model:",
                f"Adjusted ON-OFF estimate={block_model['estimate']:.4f} pp; "
                f"SE={block_model['se']:.4f}; "
                f"95% CI={block_model['ci']}; "
                f"two-sided p={block_model['p']:.5g}.",
                f"Linear period coefficient={block_model['period_coefficient']:.4f} "
                f"pp per period; p={block_model['period_p']:.5g}.",
                "Fit warnings: " + (
                    " | ".join(block_model["warnings"]) or "none"
                ),
            ])
        for fig in text_pages("QC01 | Numerical test results", results):
            save_page(pdf, fig)

        detail = ["Participant | OFF (%) | ON (%) | ON-OFF (pp) | "
                  "peak Hz | OFF/ON trials | good sensors"]
        for row in frame.itertuples(index=False):
            detail.append(
                f"sub-{row.subject} | {row.off:.2f} | {row.on:.2f} | "
                f"{row.difference:+.2f} | {row.peak_hz:.1f} | "
                f"{row.n_off}/{row.n_on} | {row.n_channels}"
            )
        detail.append("Good ROI8 channels by participant:")
        for row in frame.itertuples(index=False):
            detail.append(f"sub-{row.subject}: {row.channels}")
        for fig in text_pages("QC01 | Participant audit", detail):
            save_page(pdf, fig)

        if block_means is not None:
            block_lines = [
                "sub | period | ON(1)/OFF(0) | n trials | alpha (%)"
            ]
            for row in block_means.itertuples(index=False):
                block_lines.append(
                    f"sub-{row.subject} | {row.period} | {row.stim} | "
                    f"{row.n_trials} | {row.alpha:.3f}"
                )
            for fig in text_pages("QC01 | Verified period-level data",
                                  block_lines):
                save_page(pdf, fig)
        if block_model is not None:
            for fig in text_pages(
                "QC01 | Mixed-effects model summary",
                block_model["summary"].splitlines(),
            ):
                save_page(pdf, fig)

        manuscript = [
            "METHODS - draft for manuscript (verify all decisions): "
            "Posterior EEG alpha was extracted from the eight-channel "
            "ROI (PO3, POz, PO4, O1, Oz, O2, PO7, PO8), using only "
            "sensors good in both stimulation conditions. "
            "Multitaper power was computed from cleaned cue-locked "
            "epochs. For each participant, alpha was defined as the "
            "OFF-derived individual peak +/-2 Hz. "
            "Stimulation ON and OFF power were separately expressed "
            "as percentage change from the -0.3 to -0.1 s baseline, "
            "and averaged over 0.1-0.7 s after cue onset. "
            "Participant ON-OFF differences were compared using "
            "two-sided paired t, sign-flip permutation, Wilcoxon "
             "signed-rank, and exact sign tests as sensitivity analyses. "
            "An additional one-sided paired t-test assessed whether ON was lower "
            "than OFF (exploratory unless prespecified). "
            "A supplementary random-intercept mixed model used verified "
            "period means and adjusted for linear chronological period.",
            "RESULTS - draft; do not select a test by its p-value: "
            f"Across {len(frame)} participants, the mean ON-OFF "
            f"alpha change was {differences.mean():+.2f} percentage "
            f"points (t-based 95% CI {t_ci[0]:.2f} to {t_ci[1]:.2f}). "
            + " ".join(
                f"{name}: p={p:.4g}."
                for name, _, p, _ in paired
            ),
            "BLOCK MODEL RESULT: " + (
                f"Adjusted ON-OFF coefficient "
                f"{block_model['estimate']:+.2f} pp "
                f"(95% CI {block_model['ci'][0]:.2f} to "
                f"{block_model['ci'][1]:.2f}; "
                f"p={block_model['p']:.4g})."
                if block_model else
                f"Not estimable: {block_error}"
            ),
            "INTERPRETATION: These tests are complementary and "
            "not independent replications. Since multiple analysis "
            "choices may have followed inspection of the data, "
            "report all results transparently as exploratory. "
            "The mixed model does not remove potential order/carryover "
            "confounding. No single p-value should be chosen "
            "after viewing the results.",
        ]
        for fig in text_pages(
            "QC01 | Manuscript Methods and Results draft", manuscript
        ):
            save_page(pdf, fig)

    print(f"Complete QC report: {pdf_path}")


if __name__ == "__main__":
    main()
