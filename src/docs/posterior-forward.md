Forward posterior analysis in Archeo is done by importance sampling: reuse an existing posterior and reweight it under a new prior.

## Option A: direct importance-sampling API

Use `ImportanceSamplingData` when you want explicit control over assumptions and outputs.

```python
from archeo.bayesian.importance_sampling import ImportanceSamplingData

# df_prior: baseline prior used to obtain df_posterior
# df_posterior: posterior samples from baseline analysis
# df_new_prior: candidate prior samples under a new model

is_data = ImportanceSamplingData(
	prior_samples=df_prior,
	posterior_samples=df_posterior,
	new_prior_samples=df_new_prior,
	assume_parameter_independence=False,
	binsize_mass=1.0,
	binsize_spin=0.1,
)

bf = is_data.get_bayes_factor()
bf_samples = is_data.sample_bayes_factor(n=100, is_parallel=True)
df_reweighted = is_data.get_reweighted_samples(random_state=2026)
```

Outputs:

- `bf`: point estimate of Bayes factor.
- `bf_samples`: bootstrap distribution (`median()` and `confidence_interval()`).
- `df_reweighted`: posterior resampled under the new prior.

## Option B: Bayes-factor curve over escape velocity

Use the forward preset helper when comparing candidate priors as a function of host escape velocity.

```python
from archeo.preset.forward.compute_bayes_factor_curve import compute_bayes_factor_curve_over_escape_velocity

df_curve = compute_bayes_factor_curve_over_escape_velocity(
	df_prior=df_prior,
	df_posterior=df_posterior,
	df_bh1_binaries=df_bh1,
	df_bh2_binaries=df_bh2,
	n_workers=-1,
)
```

The resulting dataframe includes:

- `v_esc`
- `bayes_factor_median`
- `bayes_factor_low`
- `bayes_factor_high`
- `bayes_factor_samples`

plus metadata columns (reference normalization and bin sizes).

## Data compatibility rules

Importance sampling uses the intersection of columns across prior/posterior/new-prior tables.
Only columns starting with `m` or `a` are currently supported for bin-size inference.

Practical implications:

- Keep relevant mass/spin columns consistently named across all three tables.
- Drop unrelated columns if they cause accidental overlap or unsupported prefixes.

## Diagnostics checklist

- Compare Bayes-factor confidence intervals, not only medians.
- Inspect whether `df_reweighted` remains within physically expected parameter ranges.
- Check sensitivity to `binsize_mass`, `binsize_spin`, and bootstrap count.

## Suggested workflow

1. Generate baseline prior and backward posterior once.
2. Build candidate prior variants.
3. Run direct Bayes-factor estimation and/or velocity curves.
4. Report robustness across bin sizes and bootstrap seeds.
