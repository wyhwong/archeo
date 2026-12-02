Forward workflows in Archeo use a baseline prior/posterior pair and a new candidate prior.
This page explains how to prepare those priors.

## 1) Baseline prior

You can generate a baseline prior with the same preset pipelines used in the backward workflow:

```python
from archeo import get_binary_generation_pipeline

pipeline = get_binary_generation_pipeline("2g_aligned_spin")
df_prior, _ = pipeline(size=200_000, n_workers=-1)
```

This `df_prior` is the reference prior used to produce your current posterior.

## 2) Candidate prior for reweighting

For Bayes-factor-curve calculations, Archeo expects a `CandidatePrior` made of two dataframes:

- `df_bh1`: candidate prior for parent black hole 1
- `df_bh2`: candidate prior for parent black hole 2

Both dataframes must contain a `v_esc` column, and they must not share other column names.

### Example construction from a simulated binary dataframe

```python
import pandas as pd

# Suppose df_prior has standard simulation columns such as:
# m_1, a_1, v_1, m_2, a_2, v_2, ...

df_bh1 = (
	df_prior[["m_1", "a_1", "v_1"]]
	.rename(columns={"v_1": "v_esc"})
	.copy()
)

df_bh2 = (
	df_prior[["m_2", "a_2", "v_2"]]
	.rename(columns={"v_2": "v_esc"})
	.copy()
)
```

This satisfies the schema checks required by `CandidatePrior`.

## 3) Why `v_esc` matters

The forward preset computes Bayes factors as a function of host escape velocity threshold.
For each threshold value, rows with `v_esc <= threshold` are retained and resampled into a conditional prior.

## 4) Practical tips

- Keep candidate prior sizes large enough for stable bootstrap estimates.
- Ensure mass/spin support overlaps with your posterior samples.
- Persist intermediate tables (`parquet`) to avoid recomputation in iterative studies.

## Next step

Continue with [Posterior](posterior-forward.md) to reweight samples and compute Bayes factors.
