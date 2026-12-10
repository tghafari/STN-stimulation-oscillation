"""Exploratory spatial cluster test of frontal alpha modulation, matching G01."""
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
    channels = [ch for ch in FRONTAL if wide[ch].notna().all()]
    if len(channels) < 3:
        raise ValueError("Fewer than three frontal channels good in every participant")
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
    threshold = float(stats.t.ppf(.05, len(subs)-1))
    t, clusters, pv, null = mne.stats.permutation_cluster_1samp_test(
        X, threshold=threshold, tail=-1, adjacency=adjacency,
        n_permutations=a.permutations, seed=a.seed, n_jobs=a.n_jobs,
        out_type="indices", verbose=True)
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
        clusters=records, threshold=threshold, permutations=len(null),
        peak_csv=str(peak_path), tail="negative", time_window=[.1,.7],
        relative_frequency_hz=0, exploratory=True)
    (out/"frontal_alpha_clusters.json").write_text(json.dumps(summary,indent=2))
    pd.DataFrame(dict(channel=channels, mean_difference=X.mean(0), t=t,
                      significant_cluster=significant)).to_csv(out/"frontal_alpha_sensor_statistics.csv",index=False)
    with PdfPages(out/"frontal_alpha_cluster_report.pdf") as pdf:
        lines = ["Exploratory frontal spatial cluster permutation",
                 "ON minus OFF, separately percent-baselined (-0.3 to -0.1 s).",
                 "Individual OFF peak (relative 0 Hz); mean 0.1-0.7 s.",
                 "Same multitaper and alignment functions as G01.",
                 "One-sided negative paired t clusters; threshold p=.05.",
                 "Participant sign flips; maximum cluster mass correction.",
                 "Frontal family chosen after viewing data: exploratory.",
                 "Only channels good in every selected participant tested.",
                 "Adjacency: standard 10-20 montage, full cap then subset.",
                 f"N={len(subs)}; null draws={len(null)}; threshold={threshold:.3f}",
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
        ax.axhline(threshold,ls="--",color="black")
        ax.axhline(0,color="black",lw=.7)
        ax.set(xticks=x,xticklabels=channels,ylabel="Paired t statistic",title="Frontal sensors: teal = member of significant negative cluster")
        ax.tick_params(axis="x",rotation=60)
        pdf.savefig(fig); fig.savefig(out/"frontal_cluster_sensors.png",dpi=600); fig.savefig(out/"frontal_cluster_sensors.pdf"); plt.close(fig)
    print(out)

if __name__ == "__main__":
    main()
