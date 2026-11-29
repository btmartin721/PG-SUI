Run your first imputation
=========================

This example runs a deterministic baseline on the PHYLIP alignment distributed
with PG-SUI. Start in a writable analysis directory after :doc:`installation <install>`.

1. Copy the example alignment
-----------------------------

Run this command in your terminal to create ``example.phy`` in the current
directory. The alignment contains 117 samples and 2,024 loci.

.. code-block:: bash

   python -c "from importlib.resources import files; from pathlib import Path; Path('example.phy').write_bytes(files('pgsui').joinpath('example_data/phylip_files/test.phy').read_bytes())"

2. Fit the baseline and locate the calls
----------------------------------------

.. code-block:: bash

   pg-sui --input example.phy --models ImputeMostFrequent \
     --prefix baseline --preset fast --seed 42 --disable-plotting --disable-multiqc

The CLI reads the alignment, fits the model, fills missing entries and writes
``baseline_output/Deterministic/imputed/ImputeMostFrequent/imputemostfrequent_imputed.phy``.
The corresponding ``metrics/ImputeMostFrequent/`` directory holds the evaluation
report and the test mask. ``--disable-plotting`` sets ``plot.show=false``.
Saved figures can still be produced. ``--disable-multiqc`` skips the combined report.

3. Try a neural model
---------------------

.. code-block:: bash

   pg-sui --input example.phy --models ImputeAutoencoder --preset fast \
     --prefix neural --seed 42 --device cpu --sim-strategy random --sim-prop 0.2 \
     --disable-plotting --disable-multiqc

Use the same seed, sample order and masking settings for a comparison.
Check the saved test indices and evaluated cells in
``evaluation_mask_test.npz`` before comparing scores. See :doc:`simulate` and
:doc:`validation` for how held-out genotype recovery is measured.

Python workflow
---------------

The Python API accepts a SNPio reader and returns a sample-by-locus array of
IUPAC calls. To write a genotype file, assign the result to a copy of the
reader and use the appropriate SNPio writer.

.. code-block:: python

   from snpio import PhylipReader
   from pgsui import ImputeMostFrequent, MostFrequentConfig

   data = PhylipReader(filename="example.phy", prefix="input")
   cfg = MostFrequentConfig.from_preset("fast")
   cfg.io.prefix = "python_baseline"
   cfg.io.seed = 42
   cfg.plot.show = False

   imputer = ImputeMostFrequent(data, config=cfg)
   imputer.fit()
   calls = imputer.transform()
   assert calls.shape == data.snp_data.shape
   result = data.copy()
   result.snp_data = calls
   result.write_phylip("imputed.phy")

Working with your own inputs
----------------------------

The CLI accepts VCF (including gzip), PHYLIP, GENEPOP and STRUCTURE.
Use ``--format`` to override extension inference. It writes imputed VCF,
PHYLIP or GENEPOP files for the corresponding input formats. With STRUCTURE
input, use the Python API and a SNPio writer to export the returned calls.

* **VCF.** Use ``--input cohort.vcf.gz``. The older ``--vcf`` argument is
  available for compatibility.
* **Population labels.** Supply a SNPio population map with ``--popmap``.
  For a population-specific mode, select ``ImputeMostFrequent`` and set
  ``--set algo.by_populations=true``. Check sample IDs before filtering.
* **STRUCTURE.** Use ``--structure-has-popids``, ``--structure-has-marker-names``,
  ``--structure-allele-start-col`` (zero-based) and
  ``--structure-allele-encoding`` as appropriate for your file.
* **Ploidy.** Neural and deterministic models default to diploid calls.
  For haploid data, set ``--set io.ploidy=1``. SNPio supplies the allele
  encoding. Preserve its sample, locus and allele metadata when exporting.
* **Model selection.** Omitting ``--models`` runs the six registered models.
  The :doc:`experimental supervised models <supervised_imputers>` are Python-only.

See :doc:`config` to inspect the effective settings, :doc:`optuna_tuning` to
search or reuse hyperparameters, and :doc:`gui` for the status of the experimental desktop app.
