.. _sherpa-onnx-xnnpack-provider-config:

How do I configure the XNNPACK execution provider?
==================================================

Use ``provider="xnnpack"`` to run models with the ONNX Runtime XNNPACK
execution provider. To pass XNNPACK provider options, use
``provider="xnnpack:/path/to/xnnpack.config"``. This uses the same
``provider:config-file`` syntax as :ref:`sherpa-onnx-cuda-provider-config`,
:ref:`sherpa-onnx-coreml-provider-config`, and
:ref:`sherpa-onnx-nnapi-provider-config`. Every API that accepts a provider
string accepts it.

Passing XNNPACK options from a file requires `sherpa-onnx`_ ``v2.0.4`` or newer
(`sherpa-onnx PR #4439 <https://github.com/k2-fsa/sherpa-onnx/pull/4439>`_,
commit
`2bc838c <https://github.com/k2-fsa/sherpa-onnx/commit/2bc838c19b3fb4d1275b14989a1d22b502d60352>`_).
Earlier releases that support the ``provider:config-file`` syntax read the file
but register XNNPACK without provider options; releases before
``provider:config-file`` support do not recognize ``xnnpack:...`` and fall back
to CPU unless plain ``provider="xnnpack"`` is used.

Requirements
------------

- ONNX Runtime 1.12 or newer (``ORT_API_VERSION >= 12``) built with
  ``XnnpackExecutionProvider`` enabled is required to register XNNPACK.
- ONNX Runtime 1.13.1 or newer is required for ``intra_op_num_threads`` to be
  parsed (ONNX Runtime 1.12 registers XNNPACK but ignores its provider
  options). In ONNX Runtime 1.13.1, values greater than ``1`` create an XNNPACK
  thread pool while ``0`` or ``1`` runs single-threaded; starting in ONNX
  Runtime 1.14, ``0`` falls back to the session's intra-op thread count.
- If ``XnnpackExecutionProvider`` is not included in the ONNX Runtime build,
  `sherpa-onnx`_ logs the available providers and falls back to the CPU
  execution provider.

Create a configuration file
---------------------------

Save the following as ``xnnpack.config``:

.. code-block:: text

   # Number of threads for XNNPACK's internal thread pool.
   intra_op_num_threads=2

The file uses one ``key=value`` pair per line. Empty lines and lines starting
with ``#`` are ignored. Comments must be on their own lines; trailing inline
comments are not supported. A relative path is resolved from the application's
working directory.

.. warning::

   A missing or unreadable configuration file terminates the process instead of
   falling back to CPU. Check the file path and permissions before creating a
   recognizer or synthesizer.

Use it from the command line or Python
--------------------------------------

For example, with :ref:`sherpa-onnx-moonshine-tiny-en-int8`:

.. code-block:: bash

   ./build/bin/sherpa-onnx-offline \
     --provider="xnnpack:./xnnpack.config" \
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
       provider="xnnpack:./xnnpack.config",
   )

Supported options
-----------------

The following session-level keys are consumed by `sherpa-onnx`_ before XNNPACK
option validation: ``DEBUG``, ``GraphOptimizationLevel``,
``LogSeverityLevel``, ``ProfilingFilePrefix``, ``EnableMemPattern``,
``EnableCpuMemArena``, and keys prefixed with ``SessionConfig.``.

The only XNNPACK provider option accepted is:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Key
     - Value
   * - ``intra_op_num_threads``
     - Non-negative integer (ASCII digits ``0`` through ``9``, at most 9 digits).
       ``0`` uses the session's intra-op thread count on ONNX Runtime 1.14 and
       newer (single-threaded on ONNX Runtime 1.13.1).

See the `ONNX Runtime XNNPACK execution provider documentation
<https://onnxruntime.ai/docs/execution-providers/Xnnpack-ExecutionProvider.html>`_
for details on XNNPACK threading and operator support. Calling
``provider="xnnpack"`` without a config file, or with a file containing only
session keys, registers XNNPACK with default options.

Validation errors and CPU fallback
----------------------------------

`sherpa-onnx`_ validates the XNNPACK keys before calling ONNX Runtime:

- Any unknown key logs ``Unknown XNNPACK option: <key>``.
- Any value that is empty, non-numeric, negative, or longer than 9 digits logs
  ``Invalid value '<value>' for XNNPACK option intra_op_num_threads. Use a
  number >= 0``.

In either case, `sherpa-onnx`_ logs ``Invalid XNNPACK options. Fallback to
cpu!`` and creates the session on CPU. If ONNX Runtime rejects the provider
during registration, `sherpa-onnx`_ logs ``Failed to enable XNNPACK: ...
Fallback to cpu``. Check the log to confirm XNNPACK was enabled rather than
falling back to CPU.
