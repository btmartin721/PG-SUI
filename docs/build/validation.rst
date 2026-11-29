Validation on 30 diploid datasets
=================================

Which methods recover genotypes best when different parts of a SNP matrix go
missing? A v1.8.7 benchmark compared four tuned neural models, two PG-SUI
baselines and three external methods on 30 empirical population genomic
datasets. The datasets were selected from 58 diploid candidates to span
variation in size, missingness, genotype composition, diversity and population
structure. The unit of comparison is one dataset.

What was held out
-----------------

For each dataset, the benchmark targeted 30% of eligible observed calls under
four designs: uniform random, inverse genotype-frequency weighted, clade-based
and branch-length-weighted clade masking. Each method was scored at the
same known-truth test coordinates for a given dataset and strategy.
Naturally missing calls have no ground truth. The general-purpose
``random_weighted`` option was outside this four-strategy study.

Performance by masking strategy
-------------------------------

Macro-F1 gives equal weight to the diploid REF, HET and ALT genotype classes.
The table reports means across datasets. The overall column averages the four
strategy scores within each dataset, then weights the 30 datasets equally.
Parentheses give the 95% whole-dataset percentile bootstrap interval
(10,000 resamples) for that overall mean.

.. csv-table:: Held-out macro-F1 (higher is better)
   :header-rows: 1
   :file: _static/validation_macro_f1.csv
   :class: validation-methods

:download:`Download the summarized scores as CSV <_static/validation_macro_f1.csv>`.

UBP had the highest mean under uniform random masking (0.625) and inverse
frequency masking (0.603). The autoencoder had the highest mean under both
clade designs (0.604 and 0.603). Its overall mean was 0.582. The averages
describe this cohort and mask design. They do not identify a single best
model for every dataset.

Genotype-class recovery
-----------------------

.. figure:: _static/validation_class_f1.svg
   :alt: Seven methods compared on REF, HET and ALT. Every method scored highest on REF and lowest on HET. Mean HET F1 ranged from 0.411 to 0.425 for the neural models, and from 0.204 to 0.373 for the external methods.
   :width: 100%

   Mean F1 for homozygous reference (REF), heterozygous (HET) and homozygous
   alternate (ALT) calls. The four PG-SUI deep learning models and three
   external imputers use the same 30 datasets. Each dataset contributes
   equally after averaging its four masking strategies.

:download:`Download the genotype-class scores as CSV <_static/validation_class_f1.csv>`.

Comparison conditions and scope
-------------------------------

* Neural runs used validation-selected hyperparameters. The two deterministic
  PG-SUI baselines required no tuning. The experimental supervised wrappers
  were outside this study.
* Beagle 5.2 was evaluated without an external reference panel or an empirical
  genetic map. Five datasets had no eligible markers. Their 20 dataset–strategy
  records received zero macro-F1, so the Beagle performance mean includes all
  30 datasets. Runtime comparisons restricted to completed Beagle executions
  use 25.
* The 1,080 method-by-dataset-by-strategy scores are repeated measurements on
  30 datasets. The bootstrap resamples whole datasets. An interval around one
  mean is descriptive; testing a difference calls for a paired comparison.
* These results measure recovery of artificially hidden diploid calls. Recovery
  of naturally missing calls, haploid performance and downstream population
  parameter estimates require separate evidence.

The table summarizes the matched benchmark score records and the overall
bootstrap estimates in Supplementary Table S2a of the PG-SUI validation study.
See :doc:`simulate` to reproduce the masking design for your own evaluation
and :doc:`imputer_methods` for how the models use the observed calls.
