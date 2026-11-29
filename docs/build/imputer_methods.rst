Choosing an imputation method
=============================

All six CLI models fill genotypes within the input cohort. The four neural
models learn a representation shared across loci. The deterministic baselines
show how much recovery can be explained by genotype frequencies or by always
calling the reference state.

.. list-table:: Model behavior in v1.8.8
   :header-rows: 1
   :widths: 20 43 37

   * - Method
     - How it learns
     - How it fills a missing call
   * - :doc:`Autoencoder <impute_autoencoder>`
     - An encoder compresses a corrupted sample. A decoder learns to recover its masked genotype labels.
     - A forward pass produces class logits at each locus.
   * - :doc:`VAE <impute_vae>`
     - An encoder learns a Gaussian latent distribution with a KL penalty alongside reconstruction.
     - The decoder maps the latent representation to class logits.
   * - :doc:`NLPCA <impute_nlpca>`
     - A decoder and a latent vector per training sample are optimized jointly using visible genotypes.
     - With the decoder fixed, projection refines a sample's latent vector against its observed calls.
   * - :doc:`UBP <impute_ubp>`
     - After PCA initialization, the decoder trains with fixed embeddings, then both are optimized jointly.
     - Projection uses the observed calls before the decoder predicts missing genotypes.
   * - :doc:`Most frequent <non_ml_imputers>`
     - Counts observed genotypes at each locus, optionally within populations.
     - Assigns the modal genotype, with fallback rules for empty groups or loci.
   * - :doc:`Reference allele <non_ml_imputers>`
     - Uses the reference genotype defined by the SNPio encoding.
     - Assigns genotype code zero.

.. note::

   The Python API also exports two :doc:`experimental supervised wrappers
   <supervised_imputers>`. Both use scikit-learn's iterative imputer and are
   outside the six-model CLI and desktop registry.

The :doc:`validation study <validation>` reports observed recovery on four
masking strategies across 30 diploid datasets. The individual model guides
describe the losses, architecture, training stages and configuration controls.
