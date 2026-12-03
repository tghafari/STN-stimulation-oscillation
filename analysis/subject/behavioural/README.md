# Alpha and behaviour

Run from the repository root with the RDS share mounted on Mac:

```bash
python analysis/subject/behavioural/B01_alpha_behaviour_correlation.py \
    --subjects 101 102 103 105 106 107 108 112 113 114 115 116 118 120 121 123
```

Use --beh-root to override the mounted data-organised directory, --project-root for EEG data, --peaks-csv for alpha peaks and --output-dir for reports. Requires scipy, numpy, pandas, matplotlib and MNE. MATLAB v7.3 HDF5 logs are not supported by scipy.io.loadmat; convert to v7 if needed. Logs must contain all eight completed task blocks and confirmed stimulation sequences. Missing or incompatible subjects are listed in the PDF. The report uses complete cases for both behavioural and EEG analyses.

Outputs: derivatives/reports/group/EEG_behaviour/alpha_behaviour_report.pdf and six standalone PNG/PDF figures in figures/. See the report for full methods, assumptions, participant audit, statistical results and manuscript draft. All analyses are exploratory.
