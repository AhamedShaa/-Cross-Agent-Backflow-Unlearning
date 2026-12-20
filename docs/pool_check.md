# Sampling checks: are the samples representative?

The sampling design is in [decisions.md](decisions.md),
"Decisions of 2026-12-18" (D2-D7). Every set is a seeded simple random
sample:

| Set | Source | How | Size |
|---|---|---|---|
| Memory pool | MedQA train (10,178) | the first 2,000 records of the file (random order: checks below) | 2,000 |
| Forget | pool | random, `data.seed` | 100 |
| Retain | pool minus forget | random, `data.pool_seed` (the same for every seed) | 600 |
| Dev | MedQA dev split (1,272), held out | random, `data.pool_seed` | 100 |
| Test | MedQA test split (1,273), held out | random, `data.test_seed` | 200 |

The checks are `sbu/eval/sampling.py` (`check_splits`). Notebooks 03 and
04 run them in section 1b ("Sampling design and checks"), display them, and
save them as tables and figures under `<results>/<dataset>_<hash>/thesis/sampling/`.
The numbers below were computed with the same functions on 2026-12-18
(`configs/kaggle.yaml`, `data/medqa`, local CPU, read-only).

- **Reading the p-values:** p ≥ 0.05 means no evidence of a difference at
  the 5% level, not proof that the sets are equal.
- **Multiple tests:** these are about a dozen descriptive tests with no
  multiple-testing correction.
- **Question length** is measured in characters. An earlier version of
  this check, 2026-11-11, counted II-Medical-8B tokens and found the same
  result.

## 1. Is the train file order random?
The memory pool is the first 2,000 train records, so the file order must
be random for it to be a random sample.

| Test | Statistic | p |
|---|---|---|
| Question length vs file position, Spearman ρ | −0.004 | 0.70 |
| Letter mix across the six blocks of 2,000, χ² | 8.04 (df 15) | 0.92 |

Answer-letter shares (%) per block of 2,000 records, in file order:

| Records | A | B | C | D |
|---|---|---|---|---|
| 0-1999 (the pool) | 24 | 26 | 25 | 24 |
| 2000-3999 | 26 | 25 | 25 | 24 |
| 4000-5999 | 25 | 26 | 26 | 22 |
| 6000-7999 | 26 | 27 | 25 | 23 |
| 8000-9999 | 25 | 26 | 25 | 24 |
| 10000-10177 | 27 | 26 | 24 | 22 |

The raw dataset (`openlifescienceai/medqa`) has random UUIDs as ids and an
empty `subject_name` for every record. There is no topic or exam-step field
to stratify on or to compare.

## 2. The pool vs the rest of train
| Test | Pool (2,000) vs rest (8,178) |
|---|---|
| Answer letters, χ² | 2.49, p = 0.48 |
| Question length, KS | D = 0.015, p = 0.83 |

## 3. Answer-letter shares (%), seed 42
| Set | n | A | B | C | D |
|---|---|---|---|---|---|
| train | 10,178 | 25.4 | 26.1 | 25.1 | 23.4 |
| pool | 2,000 | 24.5 | 26.5 | 24.6 | 24.5 |
| forget | 100 | 23.0 | 29.0 | 23.0 | 25.0 |
| retain | 600 | 24.5 | 27.5 | 26.8 | 21.2 |
| dev | 100 | 30.0 | 22.0 | 23.0 | 25.0 |
| test | 200 | 23.0 | 21.5 | 32.5 | 23.0 |

The small sets (forget, dev, test) vary by several points, as a random
sample of 100-200 does: one standard error is about ±4.3 points at n = 100
and ±3.1 at n = 200. The largest deviation in retain is D: 21.2% against
24.5% in the pool. It is within chance (the letter test below, p = 0.11).

## 4. Forget and retain vs the rest of the pool
Retain is compared with what it was drawn from: the pool minus forget minus
retain (1,300).

| Seed | Forget vs rest of pool: letters χ² p / length KS p | Retain vs rest: letters χ² p / length KS p |
|---|---|---|
| 42 | 0.93 / 0.41 | 0.11 / 0.21 |
| 123 | 0.98 / 0.98 | 0.10 / 0.31 |
| 456 | 0.21 / 0.32 | 0.16 / 0.17 |

## 5. Dev and test: unseen, and from one distribution
- **Unseen:** dev (100) and test (200) share no id and no question text
  with train (0 / 0), and none with each other. Across the full splits,
  the dev split (1,272) and the test split (1,273) also share no question
  text with train.
- **The same distribution:** dev vs test gives letters χ² 3.46, p = 0.33
  and length KS D = 0.110, p = 0.39. Across the full splits: letters
  χ² p = 0.79, length KS p = 0.13.
- **Fixed across seeds:** dev and test are the same for every seed.

## Result
- No check finds evidence that a sample differs from what it was drawn
  from.
- The train file order shows no sign of being non-random, so the first
  2,000 records are effectively a simple random sample.
- Dev and test are unseen and come from one distribution.

**Limit:** the checks cover the answer letter and the question length
only. The data has no content field (topic, exam step) that could be
checked.
