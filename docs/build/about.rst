About PG-SUI
============

PG-SUI was developed for population genomic studies in which a reference
panel, chromosome assignments, or a dense genetic map may be unavailable.
The rows of the input matrix represent individuals and the columns represent
loci. PG-SUI estimates missing calls from the observed genotypes. For a
tree-based masking experiment, users also supply a sample phylogeny.

A missing call has no observed truth. :doc:`Simulated masking <simulate>`
lets researchers measure recovery of known genotypes under a specified pattern
of missingness. Compare a neural model with a simple :doc:`baseline
<non_ml_imputers>` on the same held-out cells and inspect REF, HET and ALT
recovery separately. The :doc:`validation study <validation>` illustrates
how a change in masking pattern can change the ranking of models.

Project information
-------------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Resource
     - Details
   * - Software
     - `PG-SUI v1.8.8 <https://github.com/btmartin721/PG-SUI/releases/tag/v1.8.8>`__,
       released 29 November 2026. See :doc:`changelog` for the documentation update and SNPio requirement.
   * - Authors
     - Bradley T. Martin (`GitHub <https://github.com/btmartin721>`__,
       `ORCID <https://orcid.org/0000-0002-3014-4692>`__) and Tyler K. Chafin
       (`GitHub <https://github.com/tkchafin>`__,
       `ORCID <https://orcid.org/0000-0001-8687-5905>`__).
   * - License and support
     - `GNU GPL v3 <https://github.com/btmartin721/PG-SUI/blob/v1.8.8/LICENSE>`__,
       `source code <https://github.com/btmartin721/PG-SUI>`__ and
       `issue tracker <https://github.com/btmartin721/PG-SUI/issues>`__.
   * - Distributions
     - `PyPI <https://pypi.org/project/pg-sui/1.8.8/>`__,
       `Conda <https://anaconda.org/btmartin721/pg-sui>`__ and
       `Docker Hub <https://hub.docker.com/r/btmartin721/pg-sui>`__. See :doc:`install` for platforms.
   * - Downloads
     - As of 29 November 2026, the `Conda channel <https://api.anaconda.org/package/btmartin721/pg-sui>`__
       reported 195 package downloads across versions.
       `PyPI Stats <https://pypistats.org/packages/pg-sui>`__ reported 207 PyPI downloads
       in the preceding month. The counters cover different distributions and time windows.
   * - Documentation
     - `Stable release <https://pg-sui.readthedocs.io/en/stable/>`__,
       `latest guides <https://pg-sui.readthedocs.io/en/latest/>`__ and :doc:`changelog`.

Citing PG-SUI and the methods
-----------------------------

For a software citation, use **Martin, B. T. and Chafin, T. K. (2026).
PG-SUI, version 1.8.8** and link the
`archived release on GitHub <https://github.com/btmartin721/PG-SUI/releases/tag/v1.8.8>`__.
Report the imputer, settings, mask strategy, seed and software versions used in
your analysis. The following sources describe the underlying methods.

* **Autoencoder.** Hinton and Salakhutdinov (2006).
  `Reducing the dimensionality of data with neural networks <https://doi.org/10.1126/science.1127647>`__.
* **Variational autoencoder.** Kingma and Welling (2013).
  `Auto-Encoding Variational Bayes <https://arxiv.org/abs/1312.6114>`__.
* **Nonlinear PCA.** Scholz et al. (2005).
  `Non-linear PCA: a missing data approach <https://doi.org/10.1093/bioinformatics/bti634>`__.
* **Unsupervised backpropagation.** Gashler et al.
  `Missing Value Imputation with Unsupervised Backpropagation <https://doi.org/10.1111/coin.12048>`__.
* **Hyperparameter optimization.** Akiba et al. (2019).
  `Optuna: A Next-generation Hyperparameter Optimization Framework <https://doi.org/10.1145/3292500.3330701>`__.
* **Genotype I/O and encoding.** Martin et al. (2026).
  `SNPio: a Python interface for population genomic data processing <https://doi.org/10.1186/s12859-026-06546-5>`__.
