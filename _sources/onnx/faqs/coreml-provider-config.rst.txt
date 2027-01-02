.. _sherpa-onnx-coreml-provider-config:

How do I configure the Core ML execution provider on macOS and iOS?
===================================================================

Use ``provider="coreml"`` to run models with the ONNX Runtime Core ML
execution provider. To pass Core ML options, use
``provider="coreml:/path/to/coreml.config"``. This is the same
``provider:config-file`` syntax used by :ref:`sherpa-onnx-cuda-provider-config`.
Every API that accepts a provider string accepts it.

Forwarding Core ML options from a file requires a build containing
`sherpa-onnx PR #4353 <https://github.com/k2-fsa/sherpa-onnx/pull/4353>`_.
``v2.0.3`` and earlier do not contain it. For a source build, use commit
`a9aaed6 <https://github.com/k2-fsa/sherpa-onnx/commit/a9aaed6b6d42aa79830b83d04ae43f788542af2d>`_
or a later commit. Older builds read the file but register Core ML with its
default options.

Requirements
------------

- Core ML is available only on macOS and iOS.
- On macOS, Core ML is disabled when `sherpa-onnx`_ is linked against a static
  ONNX Runtime, i.e., ``-DBUILD_SHARED_LIBS=OFF``. Build with
  ``-DBUILD_SHARED_LIBS=ON``. The macOS Python wheels are built this way.
- Core ML options require ONNX Runtime 1.21 or newer. The default ONNX Runtime
  used by `sherpa-onnx`_ meets this. If you build against an older ONNX Runtime
  (``SHERPA_ONNX_ONNXRUNTIME_DIR``), the options are logged as ignored and Core
  ML is registered with its default options.

Create a configuration file
---------------------------

Save the following as ``coreml.config``:

.. code-block:: text

   # Let Core ML use the CPU and the Neural Engine, but not the GPU.
   MLComputeUnits=CPUAndNeuralEngine

The file uses one ``key=value`` pair per line. Empty lines and lines starting
with ``#`` are ignored. A relative path is resolved from the application's
working directory. A missing or unreadable file terminates the process.

Use it from Python or the command line
--------------------------------------

For example, download :ref:`sherpa-onnx-moonshine-tiny-en-int8`, then run:

.. code-block:: bash

   ./build/bin/sherpa-onnx-offline \
     --provider="coreml:./coreml.config" \
     --moonshine-preprocessor=./sherpa-onnx-moonshine-tiny-en-int8/preprocess.onnx \
     --moonshine-encoder=./sherpa-onnx-moonshine-tiny-en-int8/encode.int8.onnx \
     --moonshine-uncached-decoder=./sherpa-onnx-moonshine-tiny-en-int8/uncached_decode.int8.onnx \
     --moonshine-cached-decoder=./sherpa-onnx-moonshine-tiny-en-int8/cached_decode.int8.onnx \
     --tokens=./sherpa-onnx-moonshine-tiny-en-int8/tokens.txt \
     ./sherpa-onnx-moonshine-tiny-en-int8/test_wavs/0.wav

The equivalent Python code is:

.. code-block:: python

   import sherpa_onnx

   recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine(
       preprocessor="./sherpa-onnx-moonshine-tiny-en-int8/preprocess.onnx",
       encoder="./sherpa-onnx-moonshine-tiny-en-int8/encode.int8.onnx",
       uncached_decoder="./sherpa-onnx-moonshine-tiny-en-int8/uncached_decode.int8.onnx",
       cached_decoder="./sherpa-onnx-moonshine-tiny-en-int8/cached_decode.int8.onnx",
       tokens="./sherpa-onnx-moonshine-tiny-en-int8/tokens.txt",
       provider="coreml:./coreml.config",
   )

Supported options
-----------------

The following keys are applied by `sherpa-onnx`_ to the ONNX Runtime session
and are not passed to Core ML: ``DEBUG``, ``GraphOptimizationLevel``,
``LogSeverityLevel``, ``ProfilingFilePrefix``, ``EnableMemPattern``,
``EnableCpuMemArena`` and keys prefixed with ``SessionConfig.``.

All other keys are passed to Core ML unchanged. ONNX Runtime accepts:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Key
     - Values (ONNX Runtime default in bold)
   * - ``ModelFormat``
     - **NeuralNetwork**, ``MLProgram``
   * - ``MLComputeUnits``
     - **ALL**, ``CPUOnly``, ``CPUAndGPU``, ``CPUAndNeuralEngine``
   * - ``RequireStaticInputShapes``
     - **0**, ``1``
   * - ``EnableOnSubgraphs``
     - **0**, ``1``
   * - ``SpecializationStrategy``
     - **Default**, ``FastPrediction``
   * - ``ProfileComputePlan``
     - **0**, ``1``
   * - ``AllowLowPrecisionAccumulationOnGPU``
     - **0**, ``1``
   * - ``ModelCacheDirectory``
     - A directory path. Empty (the default) disables the cache.

See the `ONNX Runtime Core ML execution-provider options
<https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html#available-options-new-api>`_
for what each option does and which OS versions it needs. ``provider="coreml"``
without a file, or a file containing only the session keys above, uses these
defaults.

Select CPU, GPU or Neural Engine
--------------------------------

``MLComputeUnits`` restricts the devices Core ML may use:

.. code-block:: text

   # One of: ALL, CPUOnly, CPUAndGPU, CPUAndNeuralEngine
   MLComputeUnits=CPUAndGPU

It does not force operators onto the GPU or the Neural Engine. Core ML decides
where each operator runs and may keep some on the CPU. Only operators that the
Core ML execution provider supports are assigned to Core ML; ONNX Runtime runs
the remaining operators with its CPU execution provider. Whether Core ML is
faster than ``provider="cpu"`` depends on the model and the device, so measure
both.

``MLComputeUnits=CPUAndNeuralEngine`` is rejected on devices without a Neural
Engine. See the next section for what happens then.

Check where operators run
-------------------------

- ONNX Runtime logs how many nodes it assigns to Core ML. It logs this at the
  warning level when the graph is split into more than one Core ML partition.
  Add ``LogSeverityLevel=1`` to the file to also see it otherwise.
- ``ProfileComputePlan=1`` logs the device Core ML selects for each operator
  and its estimated cost. It requires ``ModelFormat=MLProgram`` and
  macOS 14.4 or iOS 17.4 or newer.
- ``ProfilingFilePrefix=prof`` writes ONNX Runtime profiles named
  ``prof_<timestamp>.json``, which show the execution provider of each node.
  Each Core ML partition appears as a single node, without the device Core ML
  uses inside it.

Registration failures and CPU fallback
--------------------------------------

If Core ML cannot be registered, `sherpa-onnx`_ logs an error starting with
``Failed to enable CoreML`` and the model runs on the CPU. This happens, for
example, when ONNX Runtime rejects a key or value in the file, or when Core ML
is not available in the ONNX Runtime build. Check the log: a correct result
alone does not show that Core ML was used.

Errors that Core ML reports later, while it compiles the model, are not
covered by this fallback: creating the recognizer fails with an exception.
For example, with ``ModelFormat=MLProgram`` alone, Core ML fails to compile
:ref:`sherpa-onnx-moonshine-tiny-en-int8` with
``Error compiling model: Failed to parse the model specification``. For this
model, removing ``ModelFormat=MLProgram`` or adding
``RequireStaticInputShapes=1`` avoids the error.

Cache compiled models
---------------------

Without a cache, Core ML converts and compiles the model every time a session
is created. To reuse the result, set:

.. code-block:: text

   MLComputeUnits=CPUAndNeuralEngine
   ModelCacheDirectory=/path/to/coreml-cache

The directory must be writable by the application. Each model file gets its
own entry in it.

.. warning::

   ONNX Runtime does not detect model changes and never deletes cache entries.
   A stale entry silently runs the old model.

The cache entry is keyed by:

- the ``COREML_CACHE_KEY`` entry in the model's ``metadata_props``, if
  present;
- otherwise, the model's file path. Replacing a file at the same path reuses
  the old entry;
- otherwise, for a model loaded from memory instead of a file path, the
  graph's input and node output names. Different models with the same names
  share an entry.

Clear the cache directory whenever you change a model, ONNX Runtime, or the
Core ML options. Use a separate directory for each set of models.
