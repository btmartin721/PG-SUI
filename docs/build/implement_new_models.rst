Developing an imputation model
==============================

Use the released :doc:`autoencoder <impute_autoencoder>` as a worked example.
Its PyTorch module, configuration and imputer wrapper are separate. This
keeps the scientific behavior testable independently of the CLI.

1. Exercise the network in isolation
------------------------------------

From the development environment in :doc:`install`, run a forward pass on
two synthetic diploid samples with four loci. Each output row contains the
three unnormalized class scores for each locus.

.. code-block:: python

   from pgsui.impute.unsupervised.models.autoencoder_model import AutoencoderModel
   import torch

   model = AutoencoderModel(n_features=4, prefix="smoke", num_classes=3, latent_dim=2)
   model.eval()
   genotypes = torch.tensor([[0, 1, 2, 0], [1, 1, 0, 2]])
   inputs = torch.nn.functional.one_hot(genotypes, num_classes=3).float()
   with torch.inference_mode():
       logits = model(inputs)
   assert logits.shape == (2, 4, 3)

2. Connect a model to the imputation workflow
---------------------------------------------

.. list-table:: Follow these interfaces in the release source
   :header-rows: 1
   :widths: 22 78

   * - Interface
     - Implementation responsibility
   * - `Configuration <https://github.com/btmartin721/PG-SUI/blob/v1.8.7/pgsui/data_processing/containers.py>`__
     - Define model-specific fields in a dataclass. Reuse the shared I/O, training,
       simulation and tuning blocks. Implement the three presets and the public override interface.
   * - `PyTorch module <https://github.com/btmartin721/PG-SUI/blob/v1.8.7/pgsui/impute/unsupervised/models/autoencoder_model.py>`__
     - Define the layers and forward pass. Keep genotype reading, training, evaluation and writing outside the module.
   * - `Imputer wrapper <https://github.com/btmartin721/PG-SUI/blob/v1.8.7/pgsui/impute/unsupervised/imputers/autoencoder.py>`__
     - Accept SNPio data and configuration at construction. In ``fit()``, reuse the sample
       split, masks, scoring and tuning helpers. In ``transform()``, preserve observed calls
       and return decoded calls with the original sample and locus order.
   * - `Tuning <https://github.com/btmartin721/PG-SUI/blob/v1.8.7/pgsui/impute/unsupervised/base.py>`__
     - Define the model's trial search space and validation objective. Keep the held-out test
       data outside parameter selection. Verify that saved parameters recreate the intended model.
   * - `Public API <https://github.com/btmartin721/PG-SUI/blob/v1.8.7/pgsui/__init__.py>`__
     - Export the imputer and its config. For CLI support also update
       ``MODEL_ORDER``, ``MODEL_REGISTRY``, family routing, the builder and output dispatch in
       ``pgsui/cli.py``. Update the Electron model selector for desktop support.

3. Verify the contract
----------------------

Use small CPU fixtures to test missing calls, partially observed loci, shape
and sample order. Check the exact positions included in evaluation and keep
natural missingness out of scoring. Test a configuration round-trip, a
forward pass and a complete fit/transform before extending CLI or GUI coverage.

.. code-block:: bash

   PGSUI_TEST_DISABLE_PLOTS=1 python -m pytest -q tests/test_config.py
   PGSUI_TEST_DISABLE_PLOTS=1 python -m pytest -q tests/test_imputers_unsupervised.py
   python -m sphinx -W -b html docs/build docs/build/_build/html

The `release tests <https://github.com/btmartin721/PG-SUI/tree/v1.8.7/tests>`__
show fixture setup, fitted-state checks and expected output properties.
