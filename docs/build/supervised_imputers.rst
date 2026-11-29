Experimental supervised imputers
================================

.. warning::

   ``ImputeRandomForest`` and ``ImputeHistGradientBoosting`` are experimental
   Python APIs in v1.8.7. Both released wrappers read ``cfg.io.ploidy`` in
   ``fit()``, but their standard supervised I/O dataclass does not define
   that field. A fit with a stock configuration can raise ``AttributeError``.
   The CLI and desktop expose the four neural models and two deterministic
   models. The :doc:`30-dataset benchmark <validation>` covers those six.

How the wrappers work
---------------------

Both wrappers use scikit-learn's `IterativeImputer
<https://scikit-learn.org/stable/modules/generated/sklearn.impute.IterativeImputer.html>`__.
At a target locus, a classifier predicts discrete genotypes from other loci.
The imputer cycles through features for up to ``imputer.max_iter`` rounds.
This produces a single completed matrix.

.. list-table::
   :header-rows: 1

   * - Python class
     - Estimator
     - Model controls
   * - ``ImputeRandomForest``
     - Random forest classifier
     - ``model.n_estimators``, ``model.max_features``, ``model.class_weight``
   * - ``ImputeHistGradientBoosting``
     - Histogram gradient boosting classifier
     - ``model.learning_rate``, ``model.max_depth``, ``model.n_estimators``

.. image:: ../../img/impute_random_forest_workflow.gif
   :alt: Schematic of a random forest predicting a genotype from other loci.

.. image:: ../../img/impute_hist_gradient_boosting_workflow.gif
   :alt: Schematic of histogram-based boosted trees predicting a genotype.

Inspect a configuration
-----------------------

.. code-block:: python

   from pgsui import RFConfig

   cfg = RFConfig.from_preset("fast")
   print(cfg.imputer.n_nearest_features, cfg.imputer.max_iter)
   print(cfg.sim.strategy, cfg.sim.prop_missing)

The supervised code has its own sample train/test split and masks observed
test calls with ``SimGenotypeDataTransformer``. Its configuration uses
``sim.prop_missing``, ``sim.strategy`` (``random`` or
``random_inv_genotype``), ``sim.missing_val`` and ``sim.het_boost``.
The two released ``fit()`` methods build their estimators directly. Their
``tune`` configuration fields do not start an Optuna study.

See :doc:`config` for the presets and :doc:`pgsui.impute.supervised.imputers`
for the Python API.
