.. _sherpa-onnx-nnapi-provider-config:

How do I configure the NNAPI execution provider on Android?
===========================================================

Use ``provider="nnapi"`` to run models with the ONNX Runtime NNAPI execution
provider on Android. To pass NNAPI flags, use
``provider="nnapi:/path/to/nnapi.config"``. This uses the same
``provider:config-file`` syntax as :ref:`sherpa-onnx-cuda-provider-config` and
:ref:`sherpa-onnx-coreml-provider-config`. Every API that accepts a provider
string accepts it.

Passing NNAPI flags from a file requires `sherpa-onnx`_ ``v2.0.4`` or newer
(`sherpa-onnx PR #4431 <https://github.com/k2-fsa/sherpa-onnx/pull/4431>`_,
commit
`5f2f388 <https://github.com/k2-fsa/sherpa-onnx/commit/5f2f3886b42fe515bb23ccef1f254a7afaff4623>`_).
Earlier releases that support the ``provider:config-file`` syntax read the file
but register NNAPI with default flags (``0``); releases before
``provider:config-file`` support do not recognize ``nnapi:...`` and fall back
to CPU unless plain ``provider="nnapi"`` is used.

Requirements
------------

- NNAPI is available only on Android with API level 27 (Android 8.1) or newer.
  On non-Android platforms or Android devices below API level 27,
  `sherpa-onnx`_ logs an error and falls back to the CPU execution provider.
- The ONNX Runtime library linked into `sherpa-onnx`_ must be built with
  ``NnapiExecutionProvider`` enabled and include ``nnapi_provider_factory.h``.

Create a configuration file
---------------------------

Save the following as ``nnapi.config``:

.. code-block:: text

   # Allow FP32 models to run in FP16 and avoid NNAPI's own CPU fallback.
   NNAPI_FLAG_USE_FP16=1
   NNAPI_FLAG_CPU_DISABLED=1

The file uses one ``key=value`` pair per line. Empty lines and lines starting
with ``#`` are ignored. Comments must be on their own lines; trailing inline
comments are not supported. A relative path is resolved from the application's
working directory.

.. warning::

   A missing or unreadable configuration file terminates the process instead of
   falling back to CPU. On Android, copy the config file to an app-readable
   filesystem path (for example under ``context.filesDir``) and pass that path
   after ``nnapi:``.

Use it from the command line or Android
---------------------------------------

For example, with :ref:`sherpa-onnx-moonshine-tiny-en-int8` on an Android
shell (such as ``adb shell`` or Termux):

.. code-block:: bash

   ./sherpa-onnx-offline \
     --provider="nnapi:./nnapi.config" \
     --moonshine-preprocessor=./sherpa-onnx-moonshine-tiny-en-int8/preprocess.onnx \
     --moonshine-encoder=./sherpa-onnx-moonshine-tiny-en-int8/encode.int8.onnx \
     --moonshine-uncached-decoder=./sherpa-onnx-moonshine-tiny-en-int8/uncached_decode.int8.onnx \
     --moonshine-cached-decoder=./sherpa-onnx-moonshine-tiny-en-int8/cached_decode.int8.onnx \
     --tokens=./sherpa-onnx-moonshine-tiny-en-int8/tokens.txt \
     ./sherpa-onnx-moonshine-tiny-en-int8/test_wavs/0.wav

In Android Kotlin apps, pass the same string to the ``provider`` field of the
model configuration (for example ``OfflineModelConfig`` or
``OnlineModelConfig``):

.. code-block:: kotlin

   val nnapiConfig = File(context.filesDir, "nnapi.config").absolutePath
   val modelConfig = OfflineModelConfig(
       moonshine = OfflineMoonshineModelConfig(
           preprocessor = "$modelDir/preprocess.onnx",
           encoder = "$modelDir/encode.int8.onnx",
           uncachedDecoder = "$modelDir/uncached_decode.int8.onnx",
           cachedDecoder = "$modelDir/cached_decode.int8.onnx",
       ),
       tokens = "$modelDir/tokens.txt",
       provider = "nnapi:$nnapiConfig",
   )

Supported options
-----------------

The following session-level keys are consumed by `sherpa-onnx`_ before NNAPI
option validation: ``DEBUG``, ``GraphOptimizationLevel``,
``LogSeverityLevel``, ``ProfilingFilePrefix``, ``EnableMemPattern``,
``EnableCpuMemArena``, and keys prefixed with ``SessionConfig.``.

All remaining keys must be valid NNAPI flag names (case-sensitive). Each flag
accepts lowercase ``0``, ``1``, ``false``, or ``true``:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Key
     - Effect when set to ``1`` or ``true``
   * - ``NNAPI_FLAG_USE_FP16``
     - Allow FP32 models to run in FP16 to improve performance (may affect
       accuracy).
   * - ``NNAPI_FLAG_USE_NCHW``
     - Use NCHW tensor layout instead of NHWC where supported (requires
       Android API level 29 or newer).
   * - ``NNAPI_FLAG_CPU_DISABLED``
     - Prevent NNAPI from using its own CPU implementation when no hardware
       accelerator handles an operator (requires Android API level 29 or newer;
       ignored on API levels 27 and 28).
   * - ``NNAPI_FLAG_CPU_ONLY``
     - Restrict NNAPI to its CPU implementation, primarily for testing and
       debugging (requires Android API level 29 or newer; ignored on API levels
       27 and 28).

``NNAPI_FLAG_CPU_DISABLED`` and ``NNAPI_FLAG_CPU_ONLY`` are mutually exclusive
and cannot both be enabled.

See the `ONNX Runtime NNAPI execution provider documentation
<https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html>`_
for full details on each flag. Calling ``provider="nnapi"`` without a config
file, or with a file containing only session keys, uses default flags (``0``).

Validation errors and CPU fallback
----------------------------------

`sherpa-onnx`_ validates the NNAPI keys before calling ONNX Runtime:

- An unknown key logs ``Unknown NNAPI option: <key>``.
- A value outside ``0``, ``1``, ``true``, and ``false`` (including uppercase
  ``TRUE`` or an empty value) logs ``Invalid value '<value>' for NNAPI option
  <key>``.
- Enabling both ``NNAPI_FLAG_CPU_DISABLED`` and ``NNAPI_FLAG_CPU_ONLY`` logs
  ``NNAPI_FLAG_CPU_DISABLED and NNAPI_FLAG_CPU_ONLY cannot both be set``.

In all of these cases, `sherpa-onnx`_ logs ``Invalid NNAPI options. Fallback
to cpu!`` and creates the session on CPU. If ONNX Runtime rejects NNAPI during
registration, `sherpa-onnx`_ logs ``Failed to enable NNAPI: ... Fallback to
cpu``. When registration succeeds, `sherpa-onnx`_ logs ``Use nnapi`` before
creating the session. This confirms provider registration only; ONNX Runtime
may still execute unsupported operators on CPU.
