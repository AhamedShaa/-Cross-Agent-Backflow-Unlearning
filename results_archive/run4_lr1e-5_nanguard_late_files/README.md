# Run 4: files that arrived after its archive was frozen

Run 4 (lr 1e-5, **INVALID: the NaN-guard bug**) is archived in
[../run4_lr1e-5_nanguard/](../run4_lr1e-5_nanguard/), a frozen folder that is
never edited. These files of the same run arrived later, so they live here:

- `logs/kaggle_v1.log`: the full Kaggle log of version "v1 real lr 1e-5 part 1"
  (slug `v1-real-lr-1e-5-part-1`, read from Run 5's `RESUME_FROM` path).
- `medqa_fa473efff7/thesis/training/lr1e-05_medqa_2d5807ba59/`: its training
  files, carried by Runs 5–7's `thesis_export.zip` (identical in all three).

Its numbers are not used to judge the learning rate (docs/decisions.md, D13).

This folder is a frozen copy. Do not edit it, and no run writes here.
