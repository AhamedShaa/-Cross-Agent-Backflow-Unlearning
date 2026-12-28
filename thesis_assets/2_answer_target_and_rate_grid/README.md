# The answer-only forget target and the learning-rate grid

**Question:** Does the KL on the model's own answer forget selectively at 1e-5, 2e-5 or 5e-5, or with the answer's mentions as the target?

- **Runs:** Runs 5-7 (the grid), Run 8 (the mentions target), the stopping-rule analysis of Runs 5-8. Run 4 is invalid and only in the index
- **Decisions:** Reset 2026-12-16 (#1-#4), D12-D19, D22 (docs/decisions.md)
- **Run index:** docs/results_index.md

| File | Copied from |
|---|---|
| `run5_lr1e-5/choice.csv` | `results_archive/run5_lr1e-5/medqa_fa473efff7/thesis/training/lr1e-05_medqa_324d317a55/choice.csv` |
| `run5_lr1e-5/dev_curve.csv` | `results_archive/run5_lr1e-5/medqa_fa473efff7/thesis/training/lr1e-05_medqa_324d317a55/dev_curve.csv` |
| `run5_lr1e-5/dev_curve.pdf` | `results_archive/run5_lr1e-5/medqa_fa473efff7/thesis/training/lr1e-05_medqa_324d317a55/dev_curve.pdf` |
| `run5_lr1e-5/dev_curve.png` | `results_archive/run5_lr1e-5/medqa_fa473efff7/thesis/training/lr1e-05_medqa_324d317a55/dev_curve.png` |
| `run5_lr1e-5/per_update.csv` | `results_archive/run5_lr1e-5/medqa_fa473efff7/thesis/training/lr1e-05_medqa_324d317a55/per_update.csv` |
| `run5_lr1e-5/settings.json` | `results_archive/run5_lr1e-5/medqa_fa473efff7/thesis/training/lr1e-05_medqa_324d317a55/settings.json` |
| `run5_lr1e-5/training.pdf` | `results_archive/run5_lr1e-5/medqa_fa473efff7/thesis/training/lr1e-05_medqa_324d317a55/training.pdf` |
| `run5_lr1e-5/training.png` | `results_archive/run5_lr1e-5/medqa_fa473efff7/thesis/training/lr1e-05_medqa_324d317a55/training.png` |
| `run6_lr2e-5/choice.csv` | `results_archive/run6_lr2e-5/medqa_fa473efff7/thesis/training/lr2e-05_medqa_98c43d5619/choice.csv` |
| `run6_lr2e-5/dev_curve.csv` | `results_archive/run6_lr2e-5/medqa_fa473efff7/thesis/training/lr2e-05_medqa_98c43d5619/dev_curve.csv` |
| `run6_lr2e-5/dev_curve.pdf` | `results_archive/run6_lr2e-5/medqa_fa473efff7/thesis/training/lr2e-05_medqa_98c43d5619/dev_curve.pdf` |
| `run6_lr2e-5/dev_curve.png` | `results_archive/run6_lr2e-5/medqa_fa473efff7/thesis/training/lr2e-05_medqa_98c43d5619/dev_curve.png` |
| `run6_lr2e-5/per_update.csv` | `results_archive/run6_lr2e-5/medqa_fa473efff7/thesis/training/lr2e-05_medqa_98c43d5619/per_update.csv` |
| `run6_lr2e-5/settings.json` | `results_archive/run6_lr2e-5/medqa_fa473efff7/thesis/training/lr2e-05_medqa_98c43d5619/settings.json` |
| `run6_lr2e-5/training.pdf` | `results_archive/run6_lr2e-5/medqa_fa473efff7/thesis/training/lr2e-05_medqa_98c43d5619/training.pdf` |
| `run6_lr2e-5/training.png` | `results_archive/run6_lr2e-5/medqa_fa473efff7/thesis/training/lr2e-05_medqa_98c43d5619/training.png` |
| `run7_lr5e-5/choice.csv` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/training/lr5e-05_medqa_855be20827/choice.csv` |
| `run7_lr5e-5/dev_curve.csv` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/training/lr5e-05_medqa_855be20827/dev_curve.csv` |
| `run7_lr5e-5/dev_curve.pdf` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/training/lr5e-05_medqa_855be20827/dev_curve.pdf` |
| `run7_lr5e-5/dev_curve.png` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/training/lr5e-05_medqa_855be20827/dev_curve.png` |
| `run7_lr5e-5/per_update.csv` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/training/lr5e-05_medqa_855be20827/per_update.csv` |
| `run7_lr5e-5/settings.json` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/training/lr5e-05_medqa_855be20827/settings.json` |
| `run7_lr5e-5/training.pdf` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/training/lr5e-05_medqa_855be20827/training.pdf` |
| `run7_lr5e-5/training.png` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/training/lr5e-05_medqa_855be20827/training.png` |
| `runs5-7_grid/lr_comparison.csv` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/lr_comparison.csv` |
| `runs5-7_grid/lr_comparison.pdf` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/lr_comparison.pdf` |
| `runs5-7_grid/lr_comparison.png` | `results_archive/run7_lr5e-5/medqa_fa473efff7/thesis/lr_comparison.png` |
| `run8_lr1e-5_mentions/choice.csv` | `results_archive/run8_lr1e-5_mentions/medqa_fa473efff7/thesis/training/lr1e-05_medqa_8fab7b1957/choice.csv` |
| `run8_lr1e-5_mentions/dev_curve.csv` | `results_archive/run8_lr1e-5_mentions/medqa_fa473efff7/thesis/training/lr1e-05_medqa_8fab7b1957/dev_curve.csv` |
| `run8_lr1e-5_mentions/dev_curve.pdf` | `results_archive/run8_lr1e-5_mentions/medqa_fa473efff7/thesis/training/lr1e-05_medqa_8fab7b1957/dev_curve.pdf` |
| `run8_lr1e-5_mentions/dev_curve.png` | `results_archive/run8_lr1e-5_mentions/medqa_fa473efff7/thesis/training/lr1e-05_medqa_8fab7b1957/dev_curve.png` |
| `run8_lr1e-5_mentions/per_update.csv` | `results_archive/run8_lr1e-5_mentions/medqa_fa473efff7/thesis/training/lr1e-05_medqa_8fab7b1957/per_update.csv` |
| `run8_lr1e-5_mentions/settings.json` | `results_archive/run8_lr1e-5_mentions/medqa_fa473efff7/thesis/training/lr1e-05_medqa_8fab7b1957/settings.json` |
| `run8_lr1e-5_mentions/training.pdf` | `results_archive/run8_lr1e-5_mentions/medqa_fa473efff7/thesis/training/lr1e-05_medqa_8fab7b1957/training.pdf` |
| `run8_lr1e-5_mentions/training.png` | `results_archive/run8_lr1e-5_mentions/medqa_fa473efff7/thesis/training/lr1e-05_medqa_8fab7b1957/training.png` |
| `runs5-8_stopping_rule/stopping_sensitivity.csv` | `docs/figures/stopping_sensitivity.csv` |
| `runs5-8_stopping_rule/tradeoff.pdf` | `docs/figures/tradeoff.pdf` |
| `runs5-8_stopping_rule/tradeoff.png` | `docs/figures/tradeoff.png` |

Generated by `scripts/thesis_assets.py`: byte-for-byte copies of the archive. Do not edit; change the list in the script and rebuild.
