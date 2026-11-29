PG-SUI documentation
====================

.. image:: ../../img/pgsui-logo-notfaded.png
   :alt: PG-SUI logo
   :align: right
   :width: 128px

**Population Genomic Supervised and Unsupervised Imputation** fills missing SNP
genotypes using patterns across individuals and loci. It works with unphased
genotype matrices through SNPio. The methods work directly from cohort genotypes, including loci
without physical marker coordinates.

.. rubric:: Start with your data

:doc:`Install PG-SUI <install>`, then :doc:`run a first imputation <tutorial>` on the
bundled alignment. To choose a method, compare :doc:`model architectures
<imputer_methods>` and :doc:`held-out genotype recovery <validation>`.

.. container:: guide-navigation

   .. toctree::
      :maxdepth: 1
      :caption: Getting started

      install
      tutorial
      gui

   .. toctree::
      :maxdepth: 1
      :caption: Running an analysis

      config
      simulate
      optuna_tuning
      validation

   .. toctree::
      :maxdepth: 1
      :caption: Imputation methods

      imputer_methods
      unsupervised_imputers
      impute_autoencoder
      impute_vae
      impute_nlpca
      impute_ubp
      non_ml_imputers
      supervised_imputers

   .. toctree::
      :maxdepth: 1
      :caption: Project and development

      about
      implement_new_models
      modules
      changelog

:ref:`genindex` · :ref:`modindex` · :ref:`search`
