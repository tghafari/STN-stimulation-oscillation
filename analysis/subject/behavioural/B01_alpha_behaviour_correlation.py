#!/usr/bin/env python3
"""Behavioural and EEG association analysis for the STN attention study.

Read MATLAB logs, verify completed blocks and confirmed stimulation order,
pool ON/OFF trials, reuse G03 alpha, and generate one PDF plus paper figures.
All inference is exploratory and participant-level.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parents[1]
sys.path.insert(0, str(ANALYSIS / "group" / "EEG_posterior_channels"))
import G03_figure4_alpha_suppression as eeg

OFF, ON, INK = "#315D78", "#A65B76", "#30363D"
METRICS = ("accuracy", "rt", "ies")
LABELS = {"accuracy": "Accuracy (%)", "rt": "RT (ms)", "ies": "IES (ms)"}
IMPROVEMENT = {"accuracy": "Accuracy improvement (pp)",
               "rt": "RT improvement (ms)", "ies": "IES improvement (ms)"}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", required=True)
    parser.add_argument("--platform", choices=["mac", "bluebear"], default="mac")
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--beh-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--peaks-csv", type=Path)
    parser.add_argument("--sequence-json", type=Path,
                        default=ANALYSIS / "subject" / "stimulation_sequence_confirmed.json")
    parser.add_argument("--session", default="01")
    parser.add_argument("--task", default="SpAtt")
    parser.add_argument("--run", default="01")
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--bootstraps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()
    a.subjects = [s.removeprefix("sub-") for s in a.subjects]
    if len(set(a.subjects)) != len(a.subjects):
        parser.error("Duplicate subjects")
    if min(a.permutations, a.bootstraps) < 100:
        parser.error("Use at least 100 resamples")
    a.roi, a.band, a.half_width = "8", "peak", 2.0
    return a


def vector(struct, name):
    """Read MATLAB arrays in MATLAB column-major order."""
    return np.asarray(struct[name], dtype=float).ravel(order="F")


def behaviour_file(root, subject, a):
    folder = root / f"sub-{subject}" / f"ses-{a.session}" / "beh"
    names = [
        f"sub-{prefix}{subject}_ses-{a.session}_task-{a.task.lower()}_run-{a.run}_logfile.mat"
        for prefix in ("", "S")
    ]
    matches = [p for p in folder.glob("*.mat")
               if p.name.lower() in {n.lower() for n in names}]
    if len(matches) != 1:
        raise ValueError(f"Expected one logfile in {folder}; found {matches}")
    return matches[0]


def behaviour(root, subject, a, sequences):
    """Validate eight completed task blocks before assigning DBS labels."""
    path = behaviour_file(root, subject, a)
    mat = loadmat(path, simplify_cells=True)
    exp, out = mat["cfgExp"], mat["cfgOutput"]
    blocks, trials = int(exp["numBlock"]), int(exp["numTrial"])
    n = blocks * trials
    sequence = sequences[f"sub-{subject}"]
    if blocks != 8 or sorted(sequence) != ["off", "off", "stim_left", "stim_right"]:
        raise ValueError("Expected eight task blocks and four confirmed periods")
    # The task writes blkEnd at the final trial index of each completed block.
    ends = vector(out, "blkEnd")
    if len(ends) < n or not np.all(np.isfinite(ends[trials-1:n:trials])
                                    & (ends[trials-1:n:trials] > 0)):
        raise ValueError("Cannot verify all eight completed task blocks")
    expected, pressed = vector(exp, "corrResp"), vector(out, "presd")
    if len(expected) != n or len(pressed) != n:
        raise ValueError("Unexpected trial count")
    if not np.isin(expected, [0, 1]).all() or not np.isin(pressed, [0, 2]).all():
        raise ValueError("Unexpected response coding")
    rt = vector(out, "RT_KbQueue")
    if len(rt) > n:
        raise ValueError("Unexpected RT array length")
    rt = np.pad(rt, (0, n-len(rt)), constant_values=np.nan)
    target, response = expected == 1, pressed == 2
    hit = target & response
    correct = target == response
    # GetSecs / keyboard timestamps are in seconds; timeout is in ms.
    timeout = float(exp["respTimOut"]) / 1000
    valid_rt = hit & np.isfinite(rt) & (rt > 0) & (rt <= timeout)
    labels = np.repeat(sequence, 2 * trials)
    result = {"file": str(path), "sequence": ", ".join(sequence)}
    for condition, mask in (("off", labels == "off"), ("on", labels != "off")):
        accuracy = float(correct[mask].mean())
        valid = mask & valid_rt
        if not valid.any() or accuracy <= 0:
            raise ValueError(f"No valid RT or accuracy for {condition}")
        mean_rt = float(rt[valid].mean() * 1000)
        result.update({
            f"accuracy_{condition}": 100 * accuracy,
            f"rt_{condition}": mean_rt,
            f"ies_{condition}": mean_rt / accuracy,
            f"hit_{condition}": 100 * hit[mask].sum() / target[mask].sum(),
            f"fa_{condition}": 100 * (response & ~target & mask).sum() / (~target & mask).sum(),
            f"n_{condition}": int(mask.sum()),
            f"valid_rt_{condition}": int(valid.sum()),
            f"excluded_hit_rt_{condition}": int((hit & mask).sum() - valid.sum()),
        })
    return result


def holm(pvalues):
    """Holm adjustment, retaining the original test order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def correlation(x, y, a):
    """Spearman permutation p, bootstrap CI, Pearson and leave-one-out."""
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(rho=np.nan, p=np.nan, lo=np.nan, hi=np.nan,
                    pearson=np.nan, pearson_p=np.nan, loo=[])
    rng = np.random.default_rng(a.seed)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rx, ry = rx-rx.mean(), ry-ry.mean()
    denom = np.linalg.norm(rx)*np.linalg.norm(ry)
    rho = float(rx @ ry / denom)
    exceed = sum(abs(rx @ rng.permutation(ry) / denom) >= abs(rho)-1e-12
                 for _ in range(a.permutations))
    boot = []
    for _ in range(a.bootstraps):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) and np.ptp(y[i]):
            boot.append(stats.spearmanr(x[i], y[i]).statistic)
    lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
    pearson = stats.pearsonr(x, y)
    loo = []
    for i in range(len(x)):
        xx, yy = np.delete(x, i), np.delete(y, i)
        loo.append(float(stats.spearmanr(xx, yy).statistic)
                   if len(xx) >= 3 and np.ptp(xx) and np.ptp(yy) else np.nan)
    return dict(rho=rho, p=(exceed+1)/(a.permutations+1), lo=lo, hi=hi,
                pearson=pearson.statistic, pearson_p=pearson.pvalue,
                loo=loo, valid_boot=len(boot))


def paired_p(off, on):
    d = on-off
    if np.all(d == 0):
        return 0., 1.
    result = stats.wilcoxon(d, alternative="two-sided", method="auto")
    return float(result.statistic), float(result.pvalue)


def save_figure(pdf, fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(folder / (name + ".pdf"), bbox_inches="tight")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    a = arguments()
    root = eeg.resolve_project_root(a.platform, a.project_root)
    beh_root = a.beh_root or (
        Path("/Volumes/jenseno-avtemporal-attention/Projects/subcortical-structures/STN-in-PD/data/data-organised")
        if a.platform == "mac" else root / "data" / "data-organised")
    sequences = json.loads(a.sequence_json.read_text())
    peaks = eeg.read_peaks(root, a)
    output = a.output_dir or root / "derivatives/reports/group/EEG_behaviour"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for subject in a.subjects:
        try:
            row = behaviour(beh_root, subject, a, sequences)
            times, curves, channels, counts, peak, band = eeg.subject_curves(
                root, subject, a, peaks)
            window = (times >= .1) & (times <= .7)
            if not window.any():
                raise ValueError("Missing attention window")
            row["alpha_off"] = float(curves["no-stim"][window].mean())
            row["alpha_on"] = float(curves["stim"][window].mean())
            row["suppression"] = row["alpha_off"] - row["alpha_on"]
            row["subject"] = subject
            row["channels"] = ", ".join(channels)
            row["peak"] = peak
            row["eeg_counts"] = str(counts)
            for metric in METRICS:
                d = row[f"{metric}_on"] - row[f"{metric}_off"]
                row[metric] = d if metric == "accuracy" else -d
            rows.append(row)
            print(f"sub-{subject}: complete")
        except (ValueError, KeyError, OSError, RuntimeError, NotImplementedError) as exc:
            skipped.append(f"sub-{subject}: {type(exc).__name__}: {exc}")
            print(skipped[-1])
    frame = pd.DataFrame(rows)
    methods = [
        "Behaviour and posterior alpha: exploratory participant-level analysis.",
        f"Behaviour root: {beh_root}; confirmed sequence: {a.sequence_json}",
        "MATLAB corrResp 1 = target, presd 2 = response. Accuracy is hits plus correct rejections divided by all completed trials. Hit and false alarm rates use target and catch denominators respectively.",
        "Eight completed blocks are verified using blkEnd timestamps. Two consecutive task blocks per confirmed stimulation period. Pool both ON periods and both OFF periods. Behaviour includes all completed trials, not just EEG-retained trials.",
        "RT: keyboard RT_KbQueue in seconds converted to ms; correct target responses only, finite positive RT within configured response timeout. IES = mean valid hit RT / overall accuracy proportion. IES is interpreted with its components; motor speed may affect RT.",
        "EEG: reuse G03 subject_curves; ROI8 shared good sensors, individual OFF-derived peak +/-2 Hz, condition-wise baseline -0.3 to -0.1 s, mean 0.1-0.7 s. Trial-averaged multitaper power, 2-31.5 Hz, 0.5-Hz bins, cycles=f/2, bandwidth=2, decim=2.",
        "Alpha suppression = OFF minus ON (percentage points). Improvement = ON minus OFF accuracy, OFF minus ON RT and IES. Positive correlations indicate greater suppression associated with greater improvement.",
        "Two-sided Wilcoxon paired tests and Spearman correlations on the same complete-case participants. Spearman p from shuffled participant ranks; percentile participant-bootstrap CI; Pearson and leave-one-out as sensitivity analyses. Holm correction separately across three behavioural tests and three Spearman tests; Pearson p unadjusted exploratory.",
        f"Seed={a.seed}; permutations={a.permutations}; bootstrap draws={a.bootstraps}. No causal mediation inference or adjustment for period order.",
        "Excluded participants: " + ("; ".join(skipped) or "none"),
    ]
    with PdfPages(output / "alpha_behaviour_report.pdf") as pdf:
        for fig in eeg.text_page("Analysis methods and exclusions", methods):
            pdf.savefig(fig)
            plt.close(fig)
        if len(frame) < 3:
            for fig in eeg.text_page("Insufficient complete cases", [f"N={len(frame)}; at least three required."]):
                pdf.savefig(fig)
                plt.close(fig)
            return
        x = frame.suppression.to_numpy()
        results = [correlation(x, frame[m].to_numpy(), a) for m in METRICS]
        adjusted = holm([r["p"] if np.isfinite(r["p"]) else 1 for r in results])
        paired = [paired_p(frame[m+"_off"].to_numpy(), frame[m+"_on"].to_numpy()) for m in METRICS]
        paired_adj = holm([p for _, p in paired])
        summary = []
        for i, metric in enumerate(METRICS):
            r = results[i]
            y = frame[metric].to_numpy()
            fig, ax = plt.subplots(figsize=(5.5, 4.5), constrained_layout=True)
            ax.scatter(x, y, color=OFF, edgecolor="white", s=48)
            ax.axhline(0, color=".7", ls="--", lw=.8)
            ax.axvline(0, color=".7", ls="--", lw=.8)
            ax.set(xlabel="Alpha suppression: OFF - ON (pp)", ylabel=IMPROVEMENT[metric],
                   title=f"Spearman rho={r['rho']:.3f}; Holm p={adjusted[i]:.4g}; n={len(x)}"
                   if np.isfinite(r["p"]) else "Correlation not estimable")
            ax.spines[["top", "right"]].set_visible(False)
            save_figure(pdf, fig, figures, f"alpha_vs_{metric}")
            fig, ax = plt.subplots(figsize=(4.5, 4.5), constrained_layout=True)
            for off, on in zip(frame[metric+"_off"], frame[metric+"_on"]):
                ax.plot([0, 1], [off, on], color=".65", lw=.8)
            ax.scatter(np.zeros(len(x)), frame[metric+"_off"], color=OFF)
            ax.scatter(np.ones(len(x)), frame[metric+"_on"], color=ON)
            ax.set(xticks=[0,1], xticklabels=["OFF","ON"], ylabel=LABELS[metric],
                   title=f"Wilcoxon W={paired[i][0]:g}; Holm p={paired_adj[i]:.4g}")
            ax.spines[["top", "right"]].set_visible(False)
            save_figure(pdf, fig, figures, f"paired_{metric}")
            summary.append(f"{metric}: median improvement={np.median(y):.3f}; W={paired[i][0]:g}, raw p={paired[i][1]:.6g}, Holm p={paired_adj[i]:.6g}. Spearman rho={r['rho']:.4f}, bootstrap 95% CI [{r['lo']:.4f}, {r['hi']:.4f}], raw permutation p={r['p']:.6g}, Holm p={adjusted[i]:.6g}; Pearson r={r['pearson']:.4f}, p={r['pearson_p']:.6g}." if np.isfinite(r["p"]) else f"{metric}: correlation not estimable; paired W={paired[i][0]:g}, p={paired[i][1]:.6g}, Holm p={paired_adj[i]:.6g}.")
            summary.append("Leave-one-out Spearman: " + ", ".join(f"omit {s}: {v:.3f}" for s,v in zip(frame.subject,r["loo"])))
        audit = []
        for row in rows:
            audit.append("; ".join(f"{k}={v:.4g}" if isinstance(v,float) else f"{k}={v}" for k,v in row.items()))
        manuscript = [
            "METHODS: Behavioural accuracy, correct-target reaction time and inverse efficiency were calculated separately for stimulation ON and OFF using confirmed period assignments. Individual posterior alpha suppression was quantified using the Figure 4 analysis (ROI8, OFF-derived peak +/-2 Hz, 0.1-0.7 s, condition-specific baseline). Two-sided paired Wilcoxon tests assessed behavioural changes. Spearman rank correlations related participant-level alpha suppression to behavioural improvement, with permutation p-values and participant-bootstrap intervals. Holm correction was applied separately to each family of three tests.",
            f"RESULTS: {len(frame)} participants had complete behavioural and EEG data. " + " ".join(summary[::2]),
            "INTERPRETATION: Associations are exploratory and do not establish mediation or causality. RT may reflect motor as well as attentional effects. Report exclusions and all three outcomes.",
        ]
        for title, content in (("Statistical results", summary), ("Participant audit", audit), ("Manuscript draft", manuscript)):
            for fig in eeg.text_page(title, content):
                pdf.savefig(fig)
                plt.close(fig)
    print(f"Report: {output / 'alpha_behaviour_report.pdf'}")


if __name__ == "__main__":
    main()
