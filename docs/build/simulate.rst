.. _simulated_missingness:
.. _simulate_missingness_eval:

Simulated missingness and evaluation
====================================

A genotype already missing in the input has no truth label. PG-SUI tests
recovery by temporarily hiding observed calls, predicting them and comparing
the predictions with the original labels. This distinction matters both when
fitting models and when interpreting their reports.

Masking strategies
------------------

.. list-table:: How observed cells are selected
   :header-rows: 1
   :widths: 32 68

   * - ``sim.sim_strategy``
     - Selection rule
   * - ``random``
     - Sample eligible calls at random within each locus's allocation.
   * - ``random_weighted``
     - Give calls from common genotype classes at that locus higher selection weights.
   * - ``random_weighted_inv``
     - Give calls from rare genotype classes at that locus higher selection weights.
   * - ``nonrandom``
     - Sample tree nodes to mask groups of related individuals at a locus.
   * - ``nonrandom_weighted``
     - Weight node selection by branch length when sampling clades.

The transformer targets a rounded fraction of eligible observed calls,
limited by the need to retain at least one observation at each nonempty
locus. Weighting changes which calls are hidden. A clade mask creates
dependence among missing calls in related samples. These designs are
controlled experiments and do not identify the biological cause of a gap.

.. figure:: ../../img/simulated_missingness_strategies.gif
   :alt: Five schematic masks on the same matrix, with naturally missing and deliberately hidden calls marked separately.

   The same matrix can present different prediction tasks as the location
   of the hidden calls changes. Amber denotes known genotypes hidden for evaluation.

Sample splits, loss and scoring
-------------------------------

For the neural models and default deterministic evaluation split,
``train.validation_split`` sets the combined holdout fraction. With 0.20,
approximately 80% of samples go into training, 10% into validation and 10%
into testing, subject to integer rounding. The full-matrix simulated mask
is restricted to the appropriate rows. Use validation for parameter
selection and test rows for the reported evaluation.

* **Autoencoder and VAE** receive corrupted inputs and learn to recover
  deliberately hidden, originally observed labels on training rows.
* **NLPCA and UBP** learn their decoder and sample embeddings using visible
  training genotypes. Projection refines held-out sample embeddings against
  their visible calls with the decoder frozen.
* **Deterministic baselines** score simulated-missing calls on test rows
  when ``sim.simulate_missing`` is true. When false, they mask and score
  every originally observed call on those rows. Specify the same evaluation
  settings when comparing with a neural model.
* The :doc:`experimental supervised wrappers <supervised_imputers>` have
  their own train/test split and masking implementation.

The four neural models always simulate missingness in v1.8.7. For a
deterministic model, use YAML or ``--set sim.simulate_missing=false``
to select the all-observed test protocol.

Configure and verify a mask
---------------------------

.. code-block:: yaml

   io:
     seed: 42
   sim:
     simulate_missing: true
     sim_strategy: random_weighted_inv
     sim_prop: 0.30

On the CLI, use ``--seed 42 --sim-strategy random_weighted_inv --sim-prop 0.30``.
For either tree strategy, supply matching IQ-TREE files together:

.. code-block:: bash

   pg-sui --input cohort.phy --models ImputeVAE --preset fast --seed 42 \
     --sim-strategy nonrandom_weighted --sim-prop 0.30 \
     --treefile cohort.treefile --qmatrix cohort.iqtree --siterates cohort.rate

Tree tip names must match the sample identifiers. Use ``io.seed`` or
``--seed`` for neural models. Supplying a second ``seed`` inside
``sim.sim_kwargs`` duplicates the constructor argument.

.. tip::

   For a paired comparison, check ``evaluation_mask_test.npz`` under each
   model's metrics directory. Match sample/locus order, test indices and
   masked coordinates. Counts alone cannot establish that two models were
   evaluated on the same calls. See :doc:`validation` for a worked comparison.
