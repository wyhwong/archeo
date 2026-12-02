Priors define how ancestral binary parameters are sampled before conditioning on observed-event PE samples.

## Quick start (Python API)

The recommended entry point is the preset pipeline factory.

```python
from archeo import get_binary_generation_pipeline

pipeline = get_binary_generation_pipeline("2g_aligned_spin")
df_prior, binary_generator = pipeline(size=200_000, n_workers=-1)
```

Parameters:

- `size`: number of simulated binaries.
- `n_workers`: number of worker processes (`-1` uses all available cores).

On first run, generation can be slower because surrogate-fit data may be downloaded and cached.

## Save and reuse generated priors

```python
import json

df_prior.to_parquet("simulated_binaries.parquet")

with open("binary_generator_config.json", "w", encoding="utf-8") as fp:
    json.dump(binary_generator.model_dump(), fp, indent=2)
```

These two files are typically enough to reproduce a prior run:

- `simulated_binaries.parquet`: simulated binary/remnant table.
- `binary_generator_config.json`: generator configuration snapshot.

## Available preset names

Archeo currently provides these named pipelines:

- `agnostic_precession_spin`
- `agnostic_aligned_spin`
- `2g_precession_spin`
- `2g_aligned_spin`
- `ng_precession_spin`
- `ng_aligned_spin`

Use them with `get_binary_generation_pipeline(name)`.

## Multi-generation presets (`ng_*`)

The `ng_*` pipelines let you build higher-generation scenarios by feeding remnant populations from earlier simulations.

```python
from archeo import get_binary_generation_pipeline

# Step 1: build a seed population
seed_pipeline = get_binary_generation_pipeline("2g_aligned_spin")
df_seed, _ = seed_pipeline(size=100_000, n_workers=-1)

# Step 2: use remnant population as one parent channel
ng_pipeline = get_binary_generation_pipeline("ng_precession_spin")
df_ng, _ = ng_pipeline(size=100_000, n_workers=-1, df_bh1_binaries=df_seed)
```

To model a 2g-2g channel, you can pass both `df_bh1_binaries` and `df_bh2_binaries`.

## CLI alternative

If you prefer command-line execution:

```bash
python -m archeo simulate-second-generation-black-hole-population --aligned-spin --size 200000 --n-workers -1
```

or

```bash
python -m archeo simulate-agnostic-black-hole-population --aligned-spin --size 200000 --n-workers -1
```

## What columns should you expect?

The resulting prior dataframe includes ancestral and remnant properties used later by inference/visualization workflows.
For backward posterior inference, the remnant columns `m_f` (mass) and `a_f` (spin) are essential.

## Next step

After creating a prior, continue with [Posterior](posterior-backward.md) to infer ancestral distributions from PE samples.
