Configuration reference
=======================

Select a model with ``--models``. For each selected model the CLI starts
with its dataclass defaults, then applies these layers in order:

1. A named ``--preset fast``, ``balanced`` or ``thorough``.
2. A partial YAML file supplied with ``--config``. The CLI ignores a
   top-level ``preset`` key in YAML.
3. Saved model parameters if ``--load-best-params`` is enabled.
4. Explicit CLI flags.
5. Repeated ``--set block.field=value`` overrides.

Loading saved parameters always turns tuning off. The CLI derives the run
prefix from the input filename when ``--prefix`` is omitted. Use ``--prefix``
to keep SNPio artifacts, model reports and the final export under a consistent name.

Inspect or save the effective settings
--------------------------------------

Using the alignment from :doc:`tutorial`, save the following as ``vae.yaml``:

.. code-block:: yaml

   model:
     latent_dim: 8
   train:
     validation_split: 0.2
   sim:
     sim_strategy: random
     sim_prop: 0.2
   plot:
     show: false

.. code-block:: bash

   pg-sui --input example.phy --models ImputeVAE --preset fast \
     --config vae.yaml --seed 42 --set model.latent_dim=12 --print-config

   pg-sui --input example.phy --models ImputeVAE --preset fast \
     --config vae.yaml --seed 42 --set model.latent_dim=12 --dump-config run.yaml

Both commands load the input and exit before fitting. The second writes
``run.ImputeVAE.yaml``. The model suffix is included even for one model.
With multiple models, use YAML fields shared by all selected models or run
them separately.

CLI controls
------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Task
     - Options and behavior
   * - Input and scope
     - ``--input`` (legacy alias ``--vcf``), ``--format``, ``--prefix`` and ``--models``.
       ``--popmap``, ``--force-popmap`` and ``--include-pops`` control sample/population selection.
       :doc:`tutorial` covers STRUCTURE-specific options.
   * - Tree-based masking
     - Supply ``--treefile``, ``--qmatrix`` and ``--siterates`` together.
       ``--sim-strategy`` and ``--sim-prop`` set the mask design. See :doc:`simulate`.
   * - Training and device
     - ``--batch-size`` sets ``train.batch_size``. ``--device`` accepts ``cpu``,
       ``cuda`` or ``mps``. The CLI translates ``cuda`` to the config spelling ``gpu``.
       ``--seed`` accepts an integer, ``deterministic`` (42) or ``random``.
   * - Tuning
     - ``--tune``, ``--tune-n-trials``, ``--tune-metrics`` and ``--n-jobs`` control neural
       optimization. ``--load-best-params`` and ``--best-params-prefix`` reuse fitted
       settings. See :doc:`optuna_tuning`.
   * - Figures and reporting
     - ``--plot-format`` selects PDF, PNG, SVG or JPEG. ``--disable-plotting``
       sets ``plot.show=false``. ``--disable-multiqc`` skips the combined report.
       ``--multiqc-title``, ``--multiqc-output-dir`` and ``--multiqc-overwrite`` control that report.
   * - Diagnostics
     - ``--dry-run`` checks input loading and exits before model configs are built.
       Use ``--print-config`` or ``--dump-config`` to inspect effective settings.
       ``--verbose``, ``--debug`` and ``--log-file`` control logging.
       ``--help`` lists the parser options and ``--version`` reports the installed version.

Model settings
--------------

The tables below are built from the configuration classes used by this
version. **Default** is a bare dataclass before a preset or CLI override.
Values use YAML spelling. Python callers can instantiate a config or call,
for example, ``VAEConfig.from_preset("fast")``.

* **I/O and plots.** ``io.ploidy`` selects haploid or diploid encoding.
  ``io.scoring_averaging`` accepts ``macro`` or ``weighted``.
  ``plot.show`` controls interactive display and some optional plots.
* **Neural architecture.** ``model.latent_dim`` sets embedding width. The hidden
  layers use the selected activation, dropout, schedule and scaling factor.
  NLPCA and UBP use a training-only PCA warm start in v1.8.8.
* **Training.** ``train.validation_split`` is the *combined* validation/test
  fraction for neural and deterministic methods. ``min_epochs`` and
  ``early_stop_gen`` set the earliest stopping epoch and patience.
  ``train.gamma`` focuses loss on difficult examples. The ``weights_*`` fields
  set the strength, normalization, direction and cap of class weighting.
* **Model-specific settings.** ``vae.kl_beta`` weights the latent KL penalty.
  ``nlpca.projection_epochs`` and ``ubp.projection_epochs`` set the number of
  latent refinement steps, with a separate ``projection_lr`` in each block.
* **Deterministic settings.** ``algo.by_populations`` selects population-specific
  modes and ``algo.default`` supplies the empty-locus fallback. ``split.test_indices``
  can override the test rows. ``split.test_size`` is retained for compatibility.
* **Simulation and tuning.** The neural implementations always simulate missing
  calls. Deterministic models honor ``sim.simulate_missing``. Their shared schema
  includes neural training/tuning fields for compatibility. Only the neural
  models perform Optuna searches. The experimental supervised configs use a
  separate simulation schema. See :doc:`supervised_imputers`.

Autoencoder
^^^^^^^^^^^

.. pgsui-config:: AutoencoderConfig

Variational autoencoder
^^^^^^^^^^^^^^^^^^^^^^^

.. pgsui-config:: VAEConfig

Nonlinear PCA
^^^^^^^^^^^^^

.. pgsui-config:: NLPCAConfig

Unsupervised backpropagation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. pgsui-config:: UBPConfig

Most frequent genotype
^^^^^^^^^^^^^^^^^^^^^^

.. pgsui-config:: MostFrequentConfig

Reference allele
^^^^^^^^^^^^^^^^

.. pgsui-config:: RefAlleleConfig

Experimental random forest (Python)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. pgsui-config:: RFConfig

Experimental histogram gradient boosting (Python)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. pgsui-config:: HGBConfig
