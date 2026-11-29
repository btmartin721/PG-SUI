Installation
============

Use Python 3.12 in a fresh environment. The v1.8.8 release declares Python
3.11 or newer. SNPio 1.7.7 supports Python 3.11 and 3.12, both covered by
PG-SUI’s Ubuntu test suite. Conda packages
for this release are available for Linux x86-64 and Apple Silicon macOS.
The experimental desktop GUI targets macOS.

Install with pip
----------------

.. code-block:: bash

   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install "pg-sui==1.8.8"
   pg-sui --version
   pg-sui --help

Install with Conda
------------------

.. code-block:: bash

   conda create -n pgsui --strict-channel-priority --override-channels \
     -c btmartin721 -c conda-forge -c bioconda python=3.12 pg-sui=1.8.8
   conda activate pgsui
   pg-sui --version

Run the release container
-------------------------

.. code-block:: bash

   docker run --rm btmartin721/pg-sui:1.8.8 pg-sui --version
   docker run --rm -v "$PWD:/data" -w /data btmartin721/pg-sui:1.8.8 \
     pg-sui --input cohort.vcf.gz --models ImputeMostFrequent --preset fast

Place your input in the mounted directory. Output written there remains
available on the host.

Dependencies
------------

.. list-table:: Selected requirements declared by v1.8.8
   :header-rows: 1

   * - Component
     - Release requirement
     - Role
   * - `SNPio <https://snpio.readthedocs.io/>`__
     - ≥1.7.7
     - Genotype readers, encoding, export and reporting
   * - `PyTorch <https://pytorch.org/>`__
     - ≥2.12, <3
     - Neural models on CPU or a supported accelerator
   * - `scikit-learn <https://scikit-learn.org/>`__
     - ≥1.4, <2
     - Sample splits, PCA, metrics and experimental iterative imputation
   * - `Optuna <https://optuna.org/>`__
     - ≥4.6, <5
     - Neural hyperparameter tuning
   * - NumPy, pandas and SciPy
     - ≥2.2, <3 (NumPy and pandas) · ≥1.13, <2 (SciPy)
     - Arrays, labeled genotype tables and numerical routines
   * - Matplotlib and seaborn
     - ≥3.8, <4 and ≥0.13.2, <0.14, respectively
     - Figures and evaluation plots

The `release package metadata <https://github.com/btmartin721/PG-SUI/blob/v1.8.8/pyproject.toml>`__
lists the full requirements. For development status and availability of the experimental
macOS desktop GUI, see :doc:`gui`.

Development environment
-----------------------

.. code-block:: bash

   git clone https://github.com/btmartin721/PG-SUI.git
   cd PG-SUI
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -e ".[dev]"

Use a source checkout of tag ``v1.8.8`` to reproduce the released code.
For new development, target Python 3.12+ and scikit-learn 1.6+. See
:doc:`implement_new_models` for the test and documentation commands.
