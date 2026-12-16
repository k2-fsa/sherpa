.. _onnx-cohere-transcribe:

Cohere Transcribe
=================

This section describes the v1 and v2 models from `CohereLabs <https://huggingface.co/CohereLabs>`_.

A single model from `Cohere Transcribe`_ supports the following 14 languages.
Use the code in the ``--cohere-transcribe-language`` option when decoding:

.. list-table:: Supported languages
   :header-rows: 1
   :widths: 25 15 60

   * - Region
     - Code
     - Language
   * - European
     - ``en``
     - English
   * - European
     - ``fr``
     - French
   * - European
     - ``de``
     - German
   * - European
     - ``it``
     - Italian
   * - European
     - ``es``
     - Spanish
   * - European
     - ``pt``
     - Portuguese
   * - European
     - ``el``
     - Greek
   * - European
     - ``nl``
     - Dutch
   * - European
     - ``pl``
     - Polish
   * - AIPAC
     - ``zh``
     - Mandarin Chinese
   * - AIPAC
     - ``ja``
     - Japanese
   * - AIPAC
     - ``ko``
     - Korean
   * - AIPAC
     - ``vi``
     - Vietnamese
   * - MENA
     - ``ar``
     - Arabic

.. note::

   Cohere Transcribe v1 requires one of the language codes listed above, such
   as ``en`` or ``zh``. Cohere Transcribe v2 Nano also supports
   ``--cohere-transcribe-language=auto`` to detect the spoken language
   automatically. ``auto`` is supported by v2 only.

The converted `sherpa-onnx`_ models are offline, non-streaming ASR models. The v1
model requires an explicit input language. The v2 Nano model also supports
automatic language detection.

Differences between v1 and v2 Nano
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Property
     - Cohere Transcribe v1
     - Cohere Transcribe v2 Nano
   * - Model size
     - Approximately 2 billion parameters
     - 450 million parameters
   * - Languages
     - 14 languages listed above
     - The same 14 languages
   * - Language selection
     - Must specify the input language, e.g. ``--cohere-transcribe-language=en``.
     - Specify a language or use ``--cohere-transcribe-language=auto``.
   * - Punctuation control
     - ``use_punct`` selects ``<|pnc|>`` or ``<|nopnc|>``.
     - Always uses ``<|pnc|>``; ``use_punct`` has no effect.
   * - Inverse text normalization (ITN)
     - ``use_itn`` selects ``<|itn|>`` or ``<|noitn|>`` in sherpa-onnx.
     - No ITN prompt switch; ``use_itn`` has no effect.
   * - Transcript mode
     - No ``transcript_mode`` option.
     - Per-stream ``transcript_mode``: ``verbatim`` (default) or ``clean``.
       Verbatim preserves fillers and repetitions; clean removes them.
   * - Released INT8 encoder files
     - ``encoder.int8.onnx``: 2.9 MiB; external
       ``encoder.int8.onnx.data``: about 2.5 GiB.
     - ``cohere-encoder.int8.onnx``: about 720 MiB.
   * - Released INT8 decoder file
     - ``decoder.int8.onnx``: about 146 MiB.
     - ``cohere-decoder.int8.onnx``: about 191 MiB.

File sizes above describe the released INT8 packages, not the original checkpoints.

For v2, ``auto`` selects the spoken language; it does not translate the audio
or return a detected-language label. Specify the language when it is known,
especially for very short clips.

The ONNX export script for Cohere Transcribe v2 Nano is available at
`export_onnx.py <https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/cohere_transcribe/v2/export_onnx.py>`_.
See the accompanying
`export README <https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/cohere_transcribe/v2/README.md>`_
for the export procedure and model input/output descriptions.

Programming language examples
-----------------------------

We have provided Cohere Transcribe examples for the following 12 programming
languages:

.. list-table::
   :widths: 25 25 25 25
   :header-rows: 0

   * - `C++ <https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/cohere-transcribe-cxx-api.cc>`_
     - `C <https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/cohere-transcribe-c-api.c>`_
     - `Python <https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-cohere-transcribe-decode-files.py>`_
     - `C# <https://github.com/k2-fsa/sherpa-onnx/blob/master/dotnet-examples/non-streaming-cohere-transcribe-decode-files/Program.cs>`_
   * - `Go <https://github.com/k2-fsa/sherpa-onnx/blob/master/go-api-examples/non-streaming-cohere-transcribe-decode-files/main.go>`_
     - `Kotlin <https://github.com/k2-fsa/sherpa-onnx/blob/master/kotlin-api-examples/test_offline_cohere_transcribe.kt>`_
     - `Java <https://github.com/k2-fsa/sherpa-onnx/blob/master/java-api-examples/NonStreamingDecodeFileCohereTranscribe.java>`_
     - `JavaScript (Node.js and node-addon) <https://github.com/k2-fsa/sherpa-onnx/blob/master/nodejs-addon-examples/test_asr_non_streaming_cohere_transcribe.js>`_
   * - `Swift <https://github.com/k2-fsa/sherpa-onnx/blob/master/swift-api-examples/cohere-transcribe.swift>`_
     - `Dart <https://github.com/k2-fsa/sherpa-onnx/blob/master/dart-api-examples/non-streaming-asr/bin/cohere-transcribe.dart>`_ (supports `Flutter`_)
     - `Rust <https://github.com/k2-fsa/sherpa-onnx/blob/master/rust-api-examples/examples/cohere_transcribe.rs>`_
     - `Object Pascal <https://github.com/k2-fsa/sherpa-onnx/blob/master/pascal-api-examples/non-streaming-asr/cohere_transcribe.pas>`_

In the following, we describe how to download a pre-trained model and where to
find the corresponding examples in `k2-fsa/sherpa-onnx`_.

.. toctree::
   :maxdepth: 5

   ./pretrained.rst
   ./huggingface-space.rst
   ./examples.rst

