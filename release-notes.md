# PG-SUI v1.8.8 — Documentation-only update

The [stable guides](https://pg-sui.readthedocs.io/en/stable/) now cover installation, model architectures, tuning, configuration through Python, YAML and the CLI, and development. The macOS desktop GUI and the supervised iterative imputers are labeled experimental.

The [validation page](https://pg-sui.readthedocs.io/en/stable/validation.html) reports the v1.8.7 benchmark on 30 diploid datasets. It groups nine imputers by method family and compares genotype-class F1 for four neural models and three external methods under the same masking designs.

## Dependency update

The pip and Conda packages now require **SNPio 1.7.7 or newer**. This picks up upstream fixes to the allele counts used in minor allele frequency, minor allele count and singleton filtering. [SNPio v1.7.7 release notes](https://github.com/btmartin721/SNPio/releases/tag/v1.7.7)
