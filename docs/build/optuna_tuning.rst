.. _optuna_tuning:

Tune and reuse neural model parameters
======================================

All four neural imputers can run an Optuna search. Each trial fits a
candidate configuration on training rows and scores predictions for masked
genotypes with known truth on validation rows. After selection, PG-SUI fits
the selected configuration and evaluates held-out test rows. The deterministic
baselines and experimental supervised wrappers do not run this search.

Run a study
-----------

.. code-block:: bash

   pg-sui --input example.phy --models ImputeVAE --preset fast --prefix tuned \
     --seed 42 --device cpu --tune --tune-n-trials 50 --tune-metrics f1 --n-jobs 1

A corresponding YAML overlay for multi-objective tuning is:

.. code-block:: yaml

   tune:
     enabled: true
     n_trials: 50
     metrics: [f1, mcc]
     save_db: true
   io:
     n_jobs: 1
     seed: 42

Choose the objective before examining the test scores. For example, macro-F1
weights each genotype class equally. The release accepts ``accuracy``, ``f1``,
``precision``, ``recall``, ``pr_macro``, ``roc_auc``, ``average_precision``,
``mcc`` and ``jaccard`` as configured objective names.

What Optuna varies
------------------

Each wrapper defines its own search space. The shared choices include latent
width, hidden-layer count and schedule, activation, dropout, learning rate,
L1 penalty, class weighting and focal-loss controls. The VAE also searches
the KL weight and its schedule. A named preset initializes a run and can be
used with or without a search.

PG-SUI uses a seeded TPE sampler and configures a patient Hyperband pruner.
Single-objective trials can report intermediate values for pruning. For a single
objective, the selected trial maximizes the validation metric. For multiple
objectives, the selector takes the Pareto-optimal trial with the highest
value of the first metric and uses the lowest trial number to break a tie.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Setting
     - Effect
   * - ``tune.n_trials``, ``tune.metrics``
     - Configure trial count and objective selection.
   * - ``io.n_jobs``
     - Number of concurrent trials. Use one for serial trials on a single accelerator.
   * - ``tune.epochs``, ``tune.batch_size``, ``tune.patience``
     - These fields are present in the schema. The released neural loops use the training epoch, batch size and early-stopping settings. Use ``train.max_epochs``, ``train.batch_size`` and ``train.early_stop_gen`` to change them.
   * - ``tune.save_db``, ``tune.resume``
     - Enable SQLite storage with ``save_db``. v1.8.7 generates a fresh UUID-based
       database path on each invocation, so ``resume`` does not discover an earlier run's database.

Artifacts and parameter reuse
-----------------------------

Under ``<prefix>_output/Unsupervised/``, look for:

* ``optimize/<Model>/parameters/best_tuned_parameters.json`` for the selected settings.
* ``optimize/<Model>/study_database/`` for the optional SQLite database and
  ``optimize/<Model>/plots/`` for study plots when generated.
* ``parameters/<Model>/best_parameters.json`` for the parameters saved after the fit.

.. code-block:: bash

   pg-sui --input example.phy --models ImputeVAE --prefix refit --preset fast \
     --load-best-params --best-params-prefix tuned --seed 42 --device cpu

Supply the previous *prefix* (here ``tuned``). The CLI searches for each
model's selected parameters, then its final parameter file. Loading parameters
starts a new fit and forces tuning off. It does not restore model weights
or continue an Optuna study. Match the original mask, input and seed for
paired evaluation. See :doc:`config` for override precedence.
