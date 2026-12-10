#!/usr/bin/env python3
"""Two-sided exploratory time-frequency cluster tests in two EEG ROIs.

Steps:
1. Load final cleaned cue epochs and existing individual alpha peaks.
2. Select good sensors shared by ON and OFF, pooling cue directions.
3. Compute trial-average multitaper power using S01 settings (2-31.5 Hz,
   0.5-Hz steps, cycles=f/2, bandwidth=2, decimation=2).
4. Percent-baseline correct each condition/sensor/frequency separately
   over -0.3 to -0.1 s, then subtract OFF from ON.
5. Average available good sensors within each ROI and participant.
6. Interpolate each participant's contrast to -6 to +18 Hz relative
   to their CSV alpha peak, without rounding or extrapolation.
7. Test the entire 0-1.5 s post-cue region by two-sided one-sample
   frequency-time cluster-mass sign-flip permutations. Participants
   receive equal weight. Correct across the two ROIs by Bonferroni.
8. Save one PDF with methods, ROI grand averages, significant cluster
   contours, participant membership and cluster results; save JSON too.

The frontal ROI and search were chosen after viewing data: exploratory.
Cluster significance does not establish significance of individual bins.
The two ROI tests do not test a difference between ROIs.
"""
from __future__ import annotations

import argparse
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

import S01_alpha_theta_targeted_clusters as s01

ROIS = {
    "Posterior ROI8": ("PO3", "POz", "PO4", "O1", "Oz", "O2", "PO7", "PO8"),
    "Frontal ROI16" : ("F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
                    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6")
}
RELATIVE_FREQS = np.arange(-6.0, 18.01, 0.5)


def arguments():
    """Read dataset and statistical settings."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subjects", "--subject", nargs="+", required=True)
    p.add_argument("--platform", choices=("mac", "bluebear"), default="mac")
    p.add_argument("--project-root", type=s01.Path)
    p.add_argument("--peaks-csv", type=s01.Path)
    p.add_argument("--output-dir", type=s01.Path)
    p.add_argument("--session", default="01")
    p.add_argument("--task", default="SpAtt")
    p.add_argument("--run", default="01")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--n-permutations", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-channels", type=int, default=1)
    p.add_argument("--time-window", nargs=2, type=float, default=(0, 1.5))
    a = p.parse_args()
    a.subjects = [x.removeprefix("sub-") for x in a.subjects]
    if len(set(a.subjects)) != len(a.subjects) or len(a.subjects) < 3:
        p.error("At least three unique subjects required.")
    if not 1 <= a.min_channels <= 8 or a.n_permutations < 2 or a.n_jobs < 1:
        p.error("Invalid channel minimum, permutations or jobs.")
    if not 0 <= a.time_window[0] < a.time_window[1]:
        p.error("Specify an increasing post-cue time window.")
    return a


def align(values, peak):
    """Interpolate frequency columns without extrapolation."""
    target = peak + RELATIVE_FREQS
    if target.min() < s01.FREQS.min() - 1e-8 or target.max() > s01.FREQS.max() + 1e-8:
        raise ValueError(f"Peak {peak:g} Hz lacks full frequency coverage.")
    return np.stack([
        np.interp(target, s01.FREQS, column) for column in values.T
    ], axis=1)


def text_pages(pdf, title, lines):
    """Write readable, paginated methods and results."""
    wrapped = [part for line in lines for part in
               (textwrap.wrap(line, 105) or [""])]
    for start in range(0, len(wrapped), 32):
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.text(0.05, 0.95, title, fontsize=15, weight="bold")
        fig.text(0.05, 0.89, "\n".join(wrapped[start:start + 32]),
                 va="top", fontsize=10, linespacing=1.4)
        pdf.savefig(fig)
        plt.close(fig)


def main():
    """Compute two ROI maps and test each against zero."""
    a = arguments()
    root = s01.resolve_project_root(a.platform, a.project_root)
    group = root / "derivatives" / "reports" / "group"
    peak_path = a.peaks_csv or group / "individual_alpha_peaks.csv"
    frame = pd.read_csv(peak_path, dtype={"subject": str})
    frame["subject"] = frame["subject"].str.removeprefix("sub-")
    if frame.subject.duplicated().any():
        raise ValueError("Duplicate subjects in alpha peak CSV.")
    peaks = dict(zip(frame.subject, pd.to_numeric(frame.peak_hz, errors="coerce")))
    for subject in a.subjects:
        if not np.isfinite(peaks.get(subject, np.nan)):
            raise ValueError(f"Missing/invalid peak for sub-{subject}")
    maps = {name: [] for name in ROIS}
    members = {name: {} for name in ROIS}
    times = None
    for subject in a.subjects:
        epochs, good = s01.read_subject(root, subject, a)
        chosen = {name: [ch for ch in channels if ch in good]
                  for name, channels in ROIS.items()}
        chosen = {name: chs for name, chs in chosen.items()
                  if len(chs) >= a.min_channels}
        picks = sorted({ch for chs in chosen.values() for ch in chs})
        if not picks:
            print(f"sub-{subject}: no eligible ROI")
            continue
        on, t = s01.power(epochs["stim"], picks, a.n_jobs)
        off, t_off = s01.power(epochs["no-stim"], picks, a.n_jobs)
        if not np.array_equal(t, t_off):
            raise ValueError(f"sub-{subject}: condition time grids differ")
        diff = s01.contrast(s01.baseline_percent(on, t),
                            s01.baseline_percent(off, t))
        if t[0] > a.time_window[0] or t[-1] < a.time_window[1] - 1e-8:
            raise ValueError(f"sub-{subject}: requested time window unavailable")
        mask = (t >= a.time_window[0]) & (t <= a.time_window[1])
        if times is None:
            times = t[mask]
        elif not np.array_equal(times, t[mask]):
            raise ValueError("Participant time grids differ.")
        for name, chs in chosen.items():
            roi = diff[[picks.index(ch) for ch in chs]].mean(axis=0)
            maps[name].append(align(roi, float(peaks[subject]))[:, mask])
            members[name][subject] = chs
        print(f"sub-{subject}: {chosen}", flush=True)

    out = a.output_dir or group / "posterior_frontal_cluster_permutation"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    tested = {}
    for name in ROIS:
        if len(maps[name]) < 3:
            results[name] = {"status": "fewer than three participants",
                             "members": members[name]}
            continue
        data = np.stack(maps[name])
        clusters = s01.cluster_test(data, a.n_permutations, a.seed)
        records = []
        for c in clusters:
            mask = c["mask"]
            f, t = np.where(mask)
            records.append({
                "p_within_roi": c["p"],
                "p_two_roi": min(1.0, 2 * c["p"]),
                "mass": c["mass"],
                "n_bins": c["n_bins"],
                "frequency_bounds_hz": [float(RELATIVE_FREQS[f.min()]),
                                        float(RELATIVE_FREQS[f.max()])],
                "time_bounds_s": [float(times[t.min()]), float(times[t.max()])],
                "direction": "negative" if data.mean(axis=0)[mask].mean() < 0 else "positive",
            })
        results[name] = {"members": members[name], "clusters": records}
        tested[name] = (data, clusters)
    if not tested:
        raise RuntimeError("Neither ROI has three eligible participants.")

    limit = max(float(np.max(np.abs(data.mean(axis=0))))
                for data, _ in tested.values())
    limit = max(limit, 1e-8)
    path = out / "S02_cluster_permutation_in_posterior_frontal.pdf"
    with PdfPages(path) as pdf:
        text_pages(pdf, "Posterior and frontal ROI cluster tests", [
            "Exploratory two-sided ON minus OFF, separately percent-baselined "
            "(-0.3 to -0.1 s). Units: percentage points.",
            "Trial-averaged multitaper: 2-31.5 Hz, step 0.5 Hz, cycles=f/2, "
            "bandwidth=2, decim=2. Both cue directions pooled.",
            "Available good sensors shared by ON and OFF averaged within "
            f"participant; minimum {a.min_channels} per ROI. Equal subject weight.",
            f"Search: {a.time_window[0]:g}-{a.time_window[1]:g} s; "
            "-6 to +18 Hz relative to individual alpha peak.",
            f"Two-sided cluster-mass sign flips; {a.n_permutations} requested "
            "permutations; cluster-forming p=0.05; adjacent time/frequency bins.",
            "Within-ROI cluster correction plus Bonferroni across two ROIs. "
            "Black outlines indicate adjusted p < 0.05.",
            "Peak source: " + str(peak_path),
            "Exploratory; cluster bounds are descriptive, not precise onset "
            "or frequency significance. No direct between-ROI test.",
        ])
        for name in ROIS:
            entry = results[name]
            if name in tested:
                data, clusters = tested[name]
                fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
                image = ax.pcolormesh(times, RELATIVE_FREQS, data.mean(axis=0),
                                      shading="auto", cmap="RdBu_r",
                                      vmin=-limit, vmax=limit)
                for c in clusters:
                    if min(1.0, 2 * c["p"]) < 0.05:
                        f, t = np.where(c["mask"])
                        ax.scatter(times[t], RELATIVE_FREQS[f], s=2,
                                   c="black", alpha=0.45)
                        if not c["mask"].all():
                            ax.contour(times, RELATIVE_FREQS,
                                       c["mask"].astype(float), levels=[0.5],
                                       colors="black", linewidths=1)
                ax.axhline(0, color="gray", linestyle="--")
                ax.set(title=f"{name}: ON - OFF (n={len(data)})",
                       xlabel="Time after cue (s)",
                       ylabel="Frequency relative to individual alpha peak (Hz)")
                fig.colorbar(image, ax=ax, label="Percentage points")
                pdf.savefig(fig)
                plt.close(fig)
            lines = ["Requested sensors: " + ", ".join(ROIS[name])]
            lines += [f"sub-{sub}: peak={peaks[sub]:g} Hz; " + ", ".join(chs)
                      for sub, chs in members[name].items()]
            lines += ["", "Cluster results:"]
            lines += [str(c) for c in entry.get("clusters", [])] or [
                entry.get("status", "No suprathreshold clusters.")]
            text_pages(pdf, name, lines)
    (out / "S02_cluster_results.json").write_text(
        json.dumps({"results": results, "peak_csv": str(peak_path),
                    "time_window": list(a.time_window),
                    "relative_frequency_hz": RELATIVE_FREQS.tolist(),
                    "requested_subjects": a.subjects,
                    "n_permutations": a.n_permutations, "seed": a.seed,
                    "min_channels": a.min_channels}, indent=2),
        encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
