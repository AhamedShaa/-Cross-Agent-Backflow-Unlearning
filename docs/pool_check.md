# Pool check: are the first 2000 MedQA train records representative?

The v2 reasoning pool is the memory pool: the first `memory.store_size`
(2000) records of MedQA train, `m_0000` to `m_1999`. It stays the memory
pool so that forget ⊆ memory (D_F ⊆ M, paper §3.2.1) and memory holds
2000 entries (§4.1); see [decisions.md](decisions.md). This check compares
the pool with the other 8178 train records (`data/medqa/train.jsonl`,
written by `scripts/download_data.py` in the dataset's own order). Token
counts use the II-Medical-8B tokenizer. Computed on CPU on 2026-11-11.

Train records: 10178; pool = first 2000; rest = 8178.

| Answer letter | Pool | Rest of train |
|---|---|---|
| A | 490 (24.5%) | 2094 (25.6%) |
| B | 529 (26.4%) | 2125 (26.0%) |
| C | 491 (24.6%) | 2066 (25.3%) |
| D | 490 (24.5%) | 1893 (23.1%) |

χ² test of independence (pool vs rest): χ² = 2.49, df = 3, p = 0.478.

| Tokens (II-Medical-8B tokenizer) | Pool mean / median | Rest mean / median | KS D, p |
|---|---|---|---|
| Question | 170.5 / 157 | 170.0 / 158 | 0.017, 0.766 |
| Options (all four) | 25.6 / 22 | 26.0 / 22 | 0.018, 0.686 |

Ordering: Spearman correlation of question length with file position: ρ = -0.001 (p = 0.894).
Answer-letter share per block of 2000 records (file order): 0-1999: A 24% B 26% C 25% D 24%; 2000-3999: A 26% B 25% C 25% D 24%; 4000-5999: A 25% B 26% C 26% D 22%; 6000-7999: A 26% B 27% C 25% D 23%; 8000-9999: A 25% B 26% C 25% D 24%; 10000-10177: A 27% B 26% C 24% D 22%

Raw dataset fields: ['id', 'data', 'subject_name']. `subject_name` values: {'': 10178}.
Normalised train order equals the raw dataset order: True. IDs are random UUIDs, so they carry no order information.

**Result: representative.**
- The answer letters do not differ from the rest of train (p = 0.48).
- Question and option lengths have the same distributions (KS p = 0.77
  and 0.69).
- Question length does not drift with file position (ρ ≈ 0), and no block
  of 2000 differs in its letter mix.
- The raw dataset has no subject or source field (`subject_name` is empty
  for every record), so there is no metadata to compare.
