# Paired exploration launcher

`configs/paired_deployments.json` records all ten paper conditions at the exact precision of the archived primary scenario and manifest records. Its condition numbers, original case IDs, cohorts, and seeds match `data/paired_exploration.csv`. Both morphology scenarios were cross-checked for each pose; rounded LaTeX coordinates are not used. Relative archival source identifiers and SHA-256 fingerprints are included as provenance.

Print the complete plan, or select conditions, without loading IsaacLab or creating output files:

```bash
python scripts/run_paired_exploration.py --output outputs/paired_exploration
python scripts/run_paired_exploration.py --condition 4 10 --output outputs/selected_pairs --gpu 0
```

After configuring the simulator and assets, use the IsaacLab environment's Python executable and add `--run` to execute a new experiment:

```bash
python scripts/preflight.py --simulation
python scripts/run_paired_exploration.py --condition 1 --output outputs/new_pair_01 --gpu 0 --python python --run
```

The `--python` executable must belong to the configured IsaacLab environment; the default is `DDT_ISAAC_PYTHON` when set, otherwise the launcher's current Python. The output directory must be fresh. Omitting `--condition` selects all ten conditions. Each selected condition calls `scripts/run_exploration_comparison.py` with its original numeric case ID, the exact recorded `--start-pose`, its recorded seed, a 120-second simulation duration, and the selected GPU. Output directories `condition_01` through `condition_10` retain the original case mapping in the saved plan.

Conditions 1–4 use the archived 900-second per-episode wall limit. Their manifests omit that setting, so the provenance identifies the 900-second default in each archived runner. Conditions 5–10 use the 1800-second limit recorded in the later cohort's manifest and per-trial commands. Neither wall limit changes the 120-second simulation scoring budget. All pairs start with an empty map at the supplied deployment; A/B centers are offset by ±0.65 m along the recorded heading, with no additional deployment jitter.

The launcher preserves the historical case parity: even case IDs run merged then split; odd case IDs run split then merged. Conditions execute sequentially on the selected GPU. The later historical cohort used three case workers. The launcher retains each deployment, seed, simulation budget, per-episode wall limit and within-pair order. It uses the separately archived paired-exploration runtime installed by the ported comparison runner. Exploration uses rule-based frontier allocation with zero model requests. To reproduce the published aggregate values directly from archived measurements, use the offline command in `RESULTS.md`.
