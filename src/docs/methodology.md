Archeo studies the ancestral binaries of observed gravitational-wave events under the hypothesis that one or both component black holes can be higher-generation remnants.

In practice, there are two complementary inference strategies.

## Backward modeling (default workflow)

Backward modeling conditions on existing parameter-estimation (PE) samples of an observed event. The workflow is:

1. Simulate a prior population of binaries and remnant properties.
2. Match PE remnant samples (mass, spin) to nearby prior samples.
3. Resample compatible ancestral binaries to build an inferred ancestral posterior.

This is the core strategy used in Archeo and is computationally efficient for event-level studies.
See [Araújo Álvarez et al., 2024](https://iopscience.iop.org/article/10.3847/1538-4357/ad90a9).

## Forward modeling via importance sampling

Full forward hierarchical inference is expensive. Archeo provides a practical alternative:

1. Start from an existing prior/posterior pair.
2. Define a new candidate prior (for example, conditioned on host escape velocity).
3. Reweight samples and compute Bayes factors with importance sampling.

This lets you explore model variants without rerunning the full PE workflow from scratch.
See [Mahapatra et al., 2024](https://iopscience.iop.org/article/10.3847/1538-4357/ad781b).
We note that this paper does not use Archeo, but rather a similar approach.

## When to use which

- Use backward pages in this documentation if you have PE samples and want ancestral posteriors quickly.
- Use forward pages if you already have prior/posterior samples and want model comparison under alternative priors.

For a detailed comparison, see Appendix E of [The LIGO Scientific Collaboration, the Virgo Collaboration, and the KAGRA Collaboration et al., 2025](https://iopscience.iop.org/article/10.3847/2041-8213/ae0d54).
