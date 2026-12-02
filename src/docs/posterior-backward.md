The backward posterior step maps observed remnant PE samples onto simulated prior catalogs to infer ancestral binary properties.

## Required inputs

You need:

1. A prior dataframe from the previous page.
2. Event-level PE samples for remnant mass and spin.

The API expects two equal-length lists:

- `mass_posterior_samples`
- `spin_posterior_samples`

## Minimal end-to-end example

```python
import pandas as pd
from archeo import infer_ancestral_posterior_distribution

# 1) Load PE samples
pe = pd.read_json("path/to/pe_samples.json")

# Replace with the columns used by your PE product
mass_posterior = pe["mass_1_source"].tolist()
spin_posterior = pe["a_1"].tolist()

# 2) Infer ancestral posterior by matching against a simulated prior
df_posterior = infer_ancestral_posterior_distribution(
    df_binaries=df_prior,
    mass_posterior_samples=mass_posterior,
    spin_posterior_samples=spin_posterior,
    n_workers=-1,
)
```

## Control matching tolerance

Matching is done by searching prior rows near each remnant sample in `(m_f, a_f)` space.
Because prior samples are discrete, tolerance matters.

You can tune bin sizes explicitly:

```python
df_posterior = infer_ancestral_posterior_distribution(
    df_binaries=df_prior,
    mass_posterior_samples=mass_posterior,
    spin_posterior_samples=spin_posterior,
    binsize_mass=1.0,
    binsize_spin=0.1,
    n_workers=-1,
)
```

Larger bin sizes generally increase match rate but smooth structure. Smaller bin sizes increase resolution but can produce more unmatched points.

## Reproducibility and scaling

- Set `random_state` for deterministic resampling.
- Use `n_workers=-1` on multicore machines for large PE sets.
- Use `n_threads_per_worker` to tune thread-level parallelism inside each process.

## Sanity checks after inference

A good post-run checklist:

- Verify output size is close to input PE sample count.
- Inspect `logL` for extreme values that may indicate sparse prior support.
- Plot posterior diagnostics with `visualize_posterior_estimation`.

## Common pitfalls

- Mass and spin arrays must have the same length, otherwise the function raises `ValueError`.
- Prior dataframe must include remnant columns `m_f` and `a_f`.
- If many samples fail to match, increase prior size and/or relax bin sizes.

For implementation details, see the practical discussion in [Araújo Álvarez et al., 2024](https://iopscience.iop.org/article/10.3847/1538-4357/ad90a9).
