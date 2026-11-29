Experimental desktop GUI for macOS
==================================

The desktop GUI is experimental. It collects settings and launches the same CLI
as the terminal. The run log records the command so you can repeat an analysis.
It exposes the four neural models and two deterministic baselines in
:doc:`imputer_methods`. The experimental supervised models are Python-only.

.. important::

   The v1.8.8 source tag and Python distributions omit the Electron
   interface page, ``pgsui/electron/app/ui/index.html``. To run a released
   analysis, use the :doc:`CLI tutorial <tutorial>`. The controls below
   describe the development interface.

Run a development copy on macOS
-------------------------------

From the root of a development checkout that includes the interface page,
install `Node.js and npm <https://nodejs.org/>`__ and run:

.. code-block:: bash

   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -e ".[gui]"
   pgsui-gui-setup
   pgsui-gui

Run an analysis
---------------

1. Choose a writable working directory and an input file. Relative output
   paths are resolved from that directory. Optionally supply a population map.
2. Select one or more models, a preset and a device. Choose **Dry run** to
   check input loading. Clear it for training.
3. Enter any YAML path or final dot-key overrides. Select **Start**. The log
   shows the launched command and progress. **Stop** terminates the process.
4. Open the model's ``imputed`` and ``metrics`` folders beneath
   ``<prefix>_output/<Family>/``. To interpret the reports, see :doc:`simulate`.

How controls reach the CLI
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 27 73

   * - Control
     - CLI behavior
   * - Input and populations
     - Sends ``--input``, ``--format``, and optional ``--popmap``, ``--include-pops`` and ``--force-popmap``.
   * - Models and preset
     - Selected names follow ``--models``. The initial preset is ``fast``.
   * - Batch size and masking
     - Initially supplies ``--batch-size 64`` and ``--sim-strategy random``.
       These flags take precedence over YAML. Tree-based strategies require the CLI
       because the desktop form has no tree, Q-matrix or site-rate file controls.
   * - Device, jobs and seed
     - ``--device`` accepts ``cpu``, ``cuda`` or ``mps``. The desktop's
       **auto** selection omits the flag. Jobs and seed map to ``--n-jobs`` and ``--seed``.
   * - Tuning
     - Enabling tuning supplies ``--tune`` and ``--tune-n-trials``.
       Use a neural model. The form falls back to 50 trials if the count is blank.
   * - YAML and overrides
     - ``--config`` reads YAML. Each ``key=value`` line becomes a separate
       ``--set``. ``--dump-config`` writes the resolved settings and exits.
   * - Output and diagnostics
     - Prefix, plot format, log file, verbose and dry run correspond to
       ``--prefix``, ``--plot-format``, ``--log-file``, ``--verbose`` and ``--dry-run``.

.. tip::

   To reproduce a desktop run in a terminal, use the logged command and
   working directory. For CLI-only options, see :doc:`config`.
