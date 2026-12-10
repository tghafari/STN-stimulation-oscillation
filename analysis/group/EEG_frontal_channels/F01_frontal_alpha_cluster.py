"""Exploratory frontal spatial cluster permutation test, matching G01.

Analysis steps
--------------
1. Read requested subject IDs and project settings. Require at least three
   unique participants. Load their existing individual alpha peaks from CSV
   using G01; do not estimate or round peaks in this script.
2. Load cleaned stimulation ON and OFF epochs using G01. Retain frontal
   channels present and good in both conditions for each participant.
3. Compute trial-averaged multitaper TFRs separately for each retained
   sensor and condition using G01's frequency and time settings.
4. Apply condition-specific percent baseline correction (-0.3 to -0.1 s)
   and align frequencies to the participant's individual alpha peak.
5. Extract the relative 0-Hz row (the peak itself, NOT peak +/-2 Hz).
   Average all available time samples from 0.1 to 0.7 s inclusive.
   Subtract OFF from ON within each participant and sensor, in percentage
   points. Negative values indicate greater baseline-relative suppression
   during stimulation, not necessarily lower absolute power.
6. Assemble a participant-by-sensor matrix. Keep missing channels as NaN.
   Require paired data from at least 75 percent of requested participants
   (rounded up, minimum three), unless --min-subjects overrides this.
7. Build spatial adjacency from the full standard 10-20 cap and subset
   to eligible frontal sensors, without bridging excluded sensors.
8. Compute sensor-specific one-sample t statistics on paired differences.
   Form connected negative clusters using one-sided p < 0.05 thresholds
   with sensor-specific degrees of freedom. Cluster mass is the sum of
   negative t statistics in magnitude.
9. Randomly flip one sign per participant across all sensors, preserving
   missingness. Repeat 20,000 times by default (seed 42). Compare observed
   cluster masses against the maximum negative cluster mass per draw,
   using the plus-one permutation p-value correction.
10. Save subject values, channel counts, sensor statistics, cluster JSON,
    and a PDF report with methods, cluster results and a sensor t-statistic
    bar plot. Significant clusters use p < 0.05.

Interpretation
--------------
This is a one-sided spatial test of time-averaged peak-frequency power,
not a time-frequency cluster test or a frontal ROI mean test. The frontal
family was selected after inspecting the data, so results are exploratory.
Cluster significance does not establish significance of individual sensors.
The sign-flip test assumes joint sign symmetry conditional on missingness.

Run from the repository root:
    python analysis/group/EEG_frontal_channels/F01_frontal_alpha_cluster.py
        --subjects 101 102 103 --platform mac

Outputs: derivatives/reports/group/EEG_frontal_channels/
"""
import argparse
import sys
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy import stats
import mne

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "EEG_all_channels"))
import G01_complete_grand_average_report as g

FRONTAL = ("Fp1","Fp2","AF7","AF3","AFz","AF4","AF8",
           "F7","F5","F3","F1","Fz","F2","F4","F6","F8",
           "FT7","FC5","FC3","FC1","FCz","FC2","FC4","FC6","FT8")

def spatial_test(X, adjacency, permutations, seed):
    """Fixed missingness; one sign per participant across all sensors."""
    from scipy.sparse.csgraph import connected_components
    n = np.isfinite(X).sum(axis=0)
    threshold = stats.t.ppf(.05, n-1)
    # Zero here is only a masked sum implementation, never an observation.
    Y = np.where(np.isfinite(X), X, 0.)
    ss = (Y**2).sum(axis=0)
    def statistic(sign):
        sums = sign @ Y
        mean = sums/n
        variance = np.maximum((ss-sums**2/n)/(n-1), 0.)
        se = np.sqrt(variance/n)
        t = np.divide(mean, se, out=np.zeros_like(mean), where=se>0)
        t[(se==0)&(mean<0)] = -np.inf
        t[(se==0)&(mean>0)] = np.inf
        return t
    def groups(t):
        ix = np.flatnonzero(t < threshold)
        if not len(ix):
            return []
        count, labels = connected_components(adjacency[ix][:,ix], directed=False)
        return [ix[labels==k] for k in range(count)]
    observed = statistic(np.ones(len(X)))
    clusters = groups(observed)
    rng = np.random.default_rng(seed)
    null = np.empty(permutations)
    for k in range(permutations):
        t = statistic(rng.choice((-1.,1.), size=len(X)))
        null[k] = max((-t[ix].sum() for ix in groups(t)), default=0.)
    pv = [(1+np.count_nonzero(null >= -observed[ix].sum()))/(permutations+1) for ix in clusters]
    return observed, [(ix,) for ix in clusters], pv, null, threshold


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subjects", nargs="+", required=True)
    p.add_argument("--platform", choices=["mac","bluebear"], default="mac")
    p.add_argument("--project-root")
    p.add_argument("--session", default="01")
    p.add_argument("--task", default="SpAtt")
    p.add_argument("--run", default="01")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--permutations", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--min-subjects",
        type=int,
        default=None,
        help=(
            "Minimum paired participants per sensor "
            "(default: 75 percent of requested subjects, at least 3)"
        ),
    )
    a = p.parse_args()
    subs = [s.removeprefix("sub-") for s in a.subjects]
    if len(set(subs)) != len(subs) or len(subs) < 3:
        p.error("Need at least three unique participants")
    root = g.resolve_project_root(a.platform, a.project_root)
    peaks, peak_path = g.load_individual_alpha_peaks(root, subs)
    rows = []
    for sub in subs:
        ep = g.load_epochs(root, sub, a)
        good = set(g.good_channels(ep))
        for ch in FRONTAL:
            if ch not in good:
                continue
            values = {}
            for cond in ("stim","no-stim"):
                tfr = g.make_tfr(ep[cond], ch, a.n_jobs)
                aligned = g.align_tfr_to_individual_peak(g.baseline_percent(tfr), tfr.freqs, peaks[sub])
                tm = (tfr.times >= .1) & (tfr.times <= .7)
                if not tm.any():
                    raise ValueError("Missing attention window")
                values[cond] = float(aligned[np.argmin(abs(g.RELATIVE_FREQS)), tm].mean())
            if not np.isfinite(list(values.values())).all():
                raise ValueError(f"Nonfinite values: {sub} {ch}")
            rows.append(dict(subject=sub, channel=ch, on=values["stim"], off=values["no-stim"], difference=values["stim"]-values["no-stim"]))
        del ep
        print(f"Finished sub-{sub}", flush=True)
    frame = pd.DataFrame(rows)
    wide = frame.pivot(index="subject", columns="channel", values="difference").reindex(index=subs, columns=FRONTAL)
    out = root / "derivatives/reports/group/EEG_frontal_channels"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out/"frontal_alpha_subject_values.csv", index=False)
    counts = wide.notna().sum()
    minimum = a.min_subjects if a.min_subjects is not None else max(3, int(np.ceil(.75*len(subs))))
    if not 3 <= minimum <= len(subs) or a.permutations < 1:
        p.error("Invalid minimum subjects or permutations")
    counts.rename("n_paired").to_csv(out/"frontal_channel_counts.csv")
    print(counts.to_string(), flush=True)
    channels = [ch for ch in FRONTAL if counts[ch] >= minimum]
    if len(channels) < 3:
        raise ValueError("Fewer than three frontal channels meet minimum paired N; see frontal_channel_counts.csv")
    X = wide[channels].to_numpy()
    # Construct adjacency on the full cap, then subset; do not bridge missing sensors.
    montage = mne.channels.make_standard_montage("standard_1020")
    from easycap_report_layout import _PIXELS
    full = [ch for ch in _PIXELS if ch in montage.ch_names]
    info = mne.create_info(full, 1000., "eeg")
    info.set_montage(montage)
    adjacency, names = mne.channels.find_ch_adjacency(info, "eeg")
    idx = [names.index(ch) for ch in channels]
    adjacency = adjacency.tocsr()[idx][:,idx]
    t, clusters, pv, null, threshold = spatial_test(X, adjacency, a.permutations, a.seed)
    out = root / "derivatives/reports/group/EEG_frontal_channels"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out/"frontal_alpha_subject_values.csv", index=False)
    records = []
    significant = np.zeros(len(channels), bool)
    for i,(cluster,pval) in enumerate(zip(clusters,pv),1):
        ix = np.asarray(cluster[0],int)
        records.append(dict(cluster=i, channels=[channels[k] for k in ix],
                            p=float(pval), t_mass=float(t[ix].sum())))
        if pval < .05:
            significant[ix] = True
    summary = dict(subjects=subs, tested_channels=channels,
        omitted_channels=[ch for ch in FRONTAL if ch not in channels],
        clusters=records, threshold=dict(zip(channels,threshold.tolist())), permutations=len(null),
        min_subjects=minimum, channel_counts=counts.to_dict(),
        peak_csv=str(peak_path), tail="negative", time_window=[.1,.7],
        relative_frequency_hz=0, exploratory=True)
    (out/"frontal_alpha_clusters.json").write_text(json.dumps(summary,indent=2))
    pd.DataFrame(dict(channel=channels, mean_difference=np.nanmean(X,axis=0), n_paired=counts[channels].to_numpy(), t=t, threshold=threshold,
                      significant_cluster=significant)).to_csv(out/"frontal_alpha_sensor_statistics.csv",index=False)
    with PdfPages(out/"frontal_alpha_cluster_report.pdf") as pdf:
        lines = ["Exploratory frontal spatial cluster permutation",
                 "ON minus OFF, separately percent-baselined (-0.3 to -0.1 s).",
                 "Individual OFF peak (relative 0 Hz); mean 0.1-0.7 s.",
                 "Same multitaper and alignment functions as G01.",
                 "One-sided negative paired t clusters; threshold p=.05.",
                 "Participant sign flips; maximum cluster mass correction.",
                 "Frontal family chosen after viewing data: exploratory.",
                 f"Minimum paired N per channel: {minimum}; missing values excluded, no imputation.",
                 "Sensor-specific degrees of freedom; fixed missingness across sign flips.",
                 "Assumes joint sign symmetry conditional on missingness.",
                 "Adjacency: standard 10-20 montage, full cap then subset.",
                 f"N requested={len(subs)}; null draws={len(null)}",
                 "Paired N: "+", ".join(f"{ch}={counts[ch]}" for ch in FRONTAL),
                 "Tested: "+", ".join(channels),
                 "Omitted: "+", ".join(summary["omitted_channels"]),
                 "Cluster significance does not establish individual sensor significance."]
        import textwrap
        lines += [f"Cluster {r['cluster']}: p={r['p']:.6g}; "+", ".join(r["channels"]) for r in records] or ["No negative suprathreshold clusters."]
        wrapped = [w for line in lines for w in textwrap.wrap(line, 100)]
        for start in range(0,len(wrapped),32):
            fig = plt.figure(figsize=(11.7,8.3))
            fig.text(.05,.94,"\n".join(wrapped[start:start+32]),va="top",fontsize=11,linespacing=1.5)
            pdf.savefig(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(10,5),layout="constrained")
        x = np.arange(len(channels))
        ax.bar(x,t,color=np.where(significant,"#007C83","#9ca3af"))
        ax.plot(x,threshold,ls="--",color="black",label="Sensor-specific threshold")
        ax.legend()
        ax.axhline(0,color="black",lw=.7)
        ax.set(xticks=x,xticklabels=channels,ylabel="Paired t statistic",title="Frontal sensors: teal = member of significant negative cluster")
        ax.tick_params(axis="x",rotation=60)
        pdf.savefig(fig); fig.savefig(out/"frontal_cluster_sensors.png",dpi=600); fig.savefig(out/"frontal_cluster_sensors.pdf"); plt.close(fig)
    print(out)

if __name__ == "__main__":
    main()
