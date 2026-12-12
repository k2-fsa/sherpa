.. _onnx-vosk:

Vosk (Kaldi nnet3)
==================

This section describes how to use non-streaming and streaming Kaldi nnet3
speech recognition models exported from `Vosk <https://alphacephei.com/vosk/models>`_
with `sherpa-onnx`_.

Support for exported Kaldi nnet3 / Vosk ONNX models (both non-streaming and
streaming, across C, C++, Python, and all language bindings) was added in
`sherpa-onnx`_ ``v2.0.4`` (``v2.0.3`` and earlier releases do not include
``--kaldi-model-dir``, ``OfflineRecognizer.from_kaldi()``, or
``OnlineRecognizer.from_kaldi()``).

The model implementation in `sherpa-onnx`_ is in:

  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/kaldi-model-config.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/kaldi-model.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/kaldi-decoder.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/kaldi-stream-state.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/offline-recognizer-kaldi-impl.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/online-recognizer-kaldi-impl.h>`_

Pre-trained models
------------------

Pre-trained Vosk ONNX models are hosted in both locations below:

  - GitHub Releases: `<https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>`_
  - Hugging Face Hub (full catalog, including archives larger than 2 GB):
    `<https://huggingface.co/csukuangfj/vosk-models-onnx>`_

Most models are published in two self-contained archives:

  - ``<name>-onnx.zip``: float32 acoustic model (``am/final.onnx``)
  - ``<name>-onnx-int8.zip``: per-channel QInt8 quantized acoustic model
    (``am/final.int8.onnx``, with the input affine kept in float32)

``vosk-model-small-ko-0.22`` is published as float32 only
(``vosk-model-small-ko-0.22-onnx.zip``).

.. list-table:: Available languages and example models
   :header-rows: 1

   * - Language
     - Example compact / lgraph models
     - Example full models
   * - Chinese (``cn``)
     - ``vosk-model-small-cn-0.22``
     - ``vosk-model-cn-0.22``, ``vosk-model-cn-kaldi-multicn-0.15``
   * - German (``de``)
     - ``vosk-model-small-de-0.15``, ``vosk-model-small-de-zamia-0.3``
     - ``vosk-model-de-0.21``, ``vosk-model-de-tuda-0.6-900k`` (HF)
   * - English (``en``)
     - ``vosk-model-small-en-us-0.15``, ``vosk-model-en-us-0.22-lgraph``, ``vosk-model-small-en-in-0.4``
     - ``vosk-model-en-us-0.22``, ``vosk-model-en-us-0.42-gigaspeech`` (HF), ``vosk-model-en-in-0.5``
   * - French (``fr``)
     - ``vosk-model-small-fr-0.22``, ``vosk-model-small-fr-pguyot-0.3``
     - ``vosk-model-fr-0.22``, ``vosk-model-fr-0.6-linto-2.2.0``
   * - Japanese (``ja``)
     - ``vosk-model-small-ja-0.22``
     - ``vosk-model-ja-0.22``
   * - Korean (``ko``)
     - ``vosk-model-small-ko-0.22`` (float32 only)
     -
   * - Ukrainian (``uk``)
     - ``vosk-model-small-uk-v3-nano``, ``vosk-model-small-uk-v3-small``, ``vosk-model-uk-v3-lgraph``
     - ``vosk-model-uk-v3``
   * - Vietnamese (``vn``)
     - ``vosk-model-small-vn-0.4``
     - ``vosk-model-vn-0.4``

Model directory layout and behavior
-----------------------------------

Exported Vosk ONNX models keep the standard Vosk v2 directory layout, so you
only pass the model directory (``--kaldi-model-dir`` / ``model_dir``) and do
not need a separate ``tokens.txt`` file:

.. code-block:: text

   model_dir/
   ├── am/
   │   ├── final.onnx or final.int8.onnx   # required (int8 preferred if both exist)
   │   └── transition_model.mdl            # required (Kaldi TransitionModel)
   ├── conf/
   │   ├── model.conf                      # optional decoder options
   │   └── mfcc.conf                       # optional MFCC options
   ├── ivector/
   │   ├── final.ie                        # required i-vector extractor
   │   ├── final.dubm                      # required UBM (DiagGmm)
   │   ├── final.mat                       # required LDA matrix
   │   ├── global_cmvn.stats               # required global CMVN stats
   │   ├── splice.conf                     # optional (default left/right context: 4/4)
   │   └── online_cmvn.conf                # optional running-CMVN options
   └── graph/
       ├── HCLG.fst                        # large models (takes precedence if present)
       ├── HCLr.fst + Gr.fst + disambig_tid.int  # lgraph / compact models
       └── words.txt                       # optional fallback word symbol table

Key runtime details:

  - **Acoustic model selection**: if both ``am/final.int8.onnx`` and
    ``am/final.onnx`` exist in ``model_dir/am/``, ``am/final.int8.onnx`` is
    loaded automatically. Recurrent acoustic models (``recurrent=1`` in ONNX
    metadata, such as ``vosk-model-en-us-0.42-gigaspeech``) are supported in
    both non-streaming mode (one-shot with zero initial state) and streaming
    mode (carrying recurrent state across chunks).
  - **Features and resampling**: audio at any sample rate is resampled
    automatically to the model's ``sample_rate`` (which must match
    ``conf/mfcc.conf``). MFCC features are extracted with
    ``kaldi-native-fbank`` ``OnlineMfcc`` at int16 scale with ``dither=0.0``
    for deterministic output (``--allow-upsample``, ``--allow-downsample``, and
    ``--dither`` in ``conf/mfcc.conf`` are ignored).
  - **Streaming decoding and endpointing**: ``OnlineRecognizer`` runs chunked
    looped-computation decoding (one chunk per ``DecodeStreams()`` call so
    callers can check ``IsEndpoint()`` between chunks) with online i-vector
    silence weighting using ``--endpoint.silence-phones`` from
    ``conf/model.conf`` (silence weight ``1e-3``). Endpoint detection uses
    ``OnlineRecognizerConfig``'s endpoint rules (``enable_endpoint``,
    ``rule1``, ``rule2``, ``rule3``) together with ``--endpoint.silence-phones``
    to count trailing silence; other ``--endpoint.*`` keys in
    ``conf/model.conf`` are ignored. Streaming Kaldi models flush the final
    chunk on ``InputFinished()`` and do not require trailing silence padding.
  - **Decoding graphs and concurrency**: if ``graph/HCLG.fst`` is present, it
    is loaded as a read-only FST and concurrent ``Decode()`` calls run without
    locking. Otherwise, ``graph/HCLr.fst`` and ``graph/Gr.fst`` are composed
    lazily with lookahead using ``graph/disambig_tid.int``, and graph
    operations serialize on an internal mutex because the lazy FST caches
    expanded states. Different streams may decode concurrently, while a single
    stream should be driven by one thread at a time. Word symbols come from the
    graph's embedded output symbol table when present, with ``graph/words.txt``
    used only as a fallback.
  - **Per-stream decode options**: defaults are loaded from ``conf/model.conf``
    (or Kaldi defaults when unset: ``beam=13.0``, ``max_active=3000``,
    ``min_active=0``, ``lattice_beam=8.0``, ``acoustic_scale=0.1``,
    ``frames_per_chunk=24``), and ``graph_scale`` defaults to ``0.9``. Both
    ``OfflineStream::SetOption`` and ``OnlineStream::SetOption`` (Python
    ``stream.set_option(key, value)``) accept ``"beam"``, ``"max_active"``,
    ``"min_active"``, ``"lattice_beam"``, ``"acoustic_scale"``,
    ``"graph_scale"``, and ``"remove_cjk_space"`` (``"1"`` by default removes
    spaces between CJK characters; ``"0"`` disables it).
    ``OnlineStream::SetOption`` also accepts ``"frames_per_chunk"`` (rounded up
    to a multiple of the network modulus and subsampling factor; set it before
    the first ``IsReady()`` or ``Decode()`` call). Unknown keys are ignored.
  - **Empty inputs and post-processing**: empty audio or audio too short to
    produce any MFCC frames skips inference and returns an empty result.
    Inverse text normalization (``rule_fsts`` / ``rule_fars``) and homophone
    replacement (``hr``) are supported in both non-streaming and streaming
    modes.
  - **Filesystem loading**: models are read directly from a filesystem
    directory and cannot be loaded through an Android ``AAssetManager`` or
    HarmonyOS ``NativeResourceManager``. On Android or HarmonyOS, copy the
    model directory to local storage first and pass its filesystem path without
    an asset manager (see the Android demos under ``scripts/apk/``).

Quick start (CLI)
-----------------

Adjust ``/path/to/sherpa-onnx/build/bin/sherpa-onnx-offline`` and
``/path/to/sherpa-onnx/build/bin/sherpa-onnx`` in the commands below to match
your ``sherpa-onnx >= 2.0.4`` installation or source build.

Streaming English (``vosk-model-small-en-us-0.15-onnx-int8``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download and extract the compact English int8 model:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
   unzip vosk-model-small-en-us-0.15-onnx-int8.zip
   rm vosk-model-small-en-us-0.15-onnx-int8.zip

Run streaming decoding with ``sherpa-onnx``. Pass ``--left-padding=0`` and
``--right-padding=0`` because ``sherpa-onnx`` adds ``0.5 s`` left and ``0.8 s``
right silence padding by default, whereas Vosk models decode raw audio directly
and flush on ``InputFinished()``:

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx \
     --kaldi-model-dir=./vosk-model-small-en-us-0.15-onnx-int8 \
     --num-threads=1 \
     --left-padding=0 \
     --right-padding=0 \
     ./vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav

You should see output similar to the following:

.. literalinclude:: ./code/streaming-vosk-model-small-en-us-0.15-onnx-int8.txt

Non-streaming English (``vosk-model-small-en-us-0.15-onnx-int8``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Decode the same model in one-shot non-streaming mode with
``sherpa-onnx-offline``:

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx-offline \
     --kaldi-model-dir=./vosk-model-small-en-us-0.15-onnx-int8 \
     ./vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav

You should see output similar to the following:

.. literalinclude:: ./code/vosk-model-small-en-us-0.15-onnx-int8.txt

Non-streaming Chinese (``vosk-model-small-cn-0.22-onnx-int8``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download and extract the compact Chinese int8 model:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-cn-0.22-onnx-int8.zip
   unzip vosk-model-small-cn-0.22-onnx-int8.zip
   rm vosk-model-small-cn-0.22-onnx-int8.zip

Decode the bundled test audio:

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx-offline \
     --kaldi-model-dir=./vosk-model-small-cn-0.22-onnx-int8 \
     ./vosk-model-small-cn-0.22-onnx-int8/test_wavs/zh.wav

You should see output similar to the following:

.. literalinclude:: ./code/vosk-model-small-cn-0.22-onnx-int8.txt

Non-streaming Vietnamese (``vosk-model-vn-0.4-onnx-int8``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download and extract the Vietnamese int8 model:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-vn-0.4-onnx-int8.zip
   unzip vosk-model-vn-0.4-onnx-int8.zip
   rm vosk-model-vn-0.4-onnx-int8.zip

Decode the bundled test audio:

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx-offline \
     --kaldi-model-dir=./vosk-model-vn-0.4-onnx-int8 \
     ./vosk-model-vn-0.4-onnx-int8/test_wavs/vi.wav

You should see output similar to the following:

.. literalinclude:: ./code/vosk-model-vn-0.4-onnx-int8.txt

Python API
----------

Install ``sherpa-onnx >= 2.0.4`` and ``soundfile`` (or build from source; see
:ref:`install_sherpa_onnx_python`):

.. code-block:: bash

   pip install "sherpa-onnx>=2.0.4" soundfile

Streaming Python API
~~~~~~~~~~~~~~~~~~~~

After downloading and extracting ``vosk-model-small-en-us-0.15-onnx-int8.zip``,
decode incrementally with ``OnlineRecognizer.from_kaldi()``:

.. code-block:: python

   import numpy as np
   import sherpa_onnx
   import soundfile as sf


   def load_audio(filename: str):
       audio, sample_rate = sf.read(filename, dtype="float32", always_2d=True)
       return np.ascontiguousarray(audio[:, 0]), sample_rate


   model_dir = "./vosk-model-small-en-us-0.15-onnx-int8"
   recognizer = sherpa_onnx.OnlineRecognizer.from_kaldi(
       model_dir=model_dir,
       num_threads=1,
       provider="cpu",
   )

   samples, sample_rate = load_audio(f"{model_dir}/test_wavs/en.wav")
   stream = recognizer.create_stream()
   # Optional per-stream overrides (set frames_per_chunk before the first decode):
   # stream.set_option("frames_per_chunk", "24")
   # stream.set_option("remove_cjk_space", "1")
   stream.accept_waveform(sample_rate=sample_rate, waveform=samples)
   # No silence padding is needed for Kaldi models.
   stream.input_finished()

   while recognizer.is_ready(stream):
       recognizer.decode_stream(stream)

   print(recognizer.get_result(stream))

Non-streaming Python API
~~~~~~~~~~~~~~~~~~~~~~~~

Decode files in one shot with ``OfflineRecognizer.from_kaldi()``:

.. code-block:: python

   import numpy as np
   import sherpa_onnx
   import soundfile as sf


   def load_audio(filename: str):
       audio, sample_rate = sf.read(filename, dtype="float32", always_2d=True)
       return np.ascontiguousarray(audio[:, 0]), sample_rate


   model_dir = "./vosk-model-small-en-us-0.15-onnx-int8"
   recognizer = sherpa_onnx.OfflineRecognizer.from_kaldi(
       model_dir=model_dir,
       num_threads=1,
       provider="cpu",
   )

   samples, sample_rate = load_audio(f"{model_dir}/test_wavs/en.wav")
   stream = recognizer.create_stream()
   # Optional per-stream decoder overrides:
   # stream.set_option("beam", "13.0")
   # stream.set_option("max_active", "3000")
   stream.accept_waveform(sample_rate=sample_rate, waveform=samples)
   recognizer.decode_stream(stream)
   print(stream.result.text)

You can also run the upstream Python examples directly from the directory where
``vosk-model-small-en-us-0.15-onnx-int8`` was extracted. If you already have a
local ``sherpa-onnx`` checkout from ``v2.0.3`` or earlier, update it to
``v2.0.4`` or later so that ``online-kaldi-decode-files.py`` and
``offline-kaldi-decode-files.py`` are present:

.. code-block:: bash

   if [ ! -d sherpa-onnx ]; then
     git clone https://github.com/k2-fsa/sherpa-onnx
   fi
   # If sherpa-onnx already existed from v2.0.3 or earlier, update it to v2.0.4+
   # first (for example, `git -C sherpa-onnx pull` on master).
   # Streaming:
   ls ./sherpa-onnx/python-api-examples/online-kaldi-decode-files.py && \
     python3 ./sherpa-onnx/python-api-examples/online-kaldi-decode-files.py
   # Non-streaming:
   ls ./sherpa-onnx/python-api-examples/offline-kaldi-decode-files.py && \
     python3 ./sherpa-onnx/python-api-examples/offline-kaldi-decode-files.py

C API
-----

In ``sherpa-onnx >= 2.0.4``, set ``recognizer_config.model_config.kaldi.model_dir``
on ``SherpaOnnxOnlineRecognizerConfig`` (streaming) or
``SherpaOnnxOfflineRecognizerConfig`` (non-streaming).

Minimal streaming C API example:

.. code-block:: c

   #include <stdio.h>
   #include <string.h>

   #include "sherpa-onnx/c-api/c-api.h"

   int32_t main(void) {
     const char *model_dir = "vosk-model-small-en-us-0.15-onnx-int8";
     const char *wav_filename =
         "vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav";

     const SherpaOnnxWave *wave = SherpaOnnxReadWave(wav_filename);
     if (wave == NULL) {
       fprintf(stderr, "Failed to read %s\n", wav_filename);
       return -1;
     }

     SherpaOnnxOnlineRecognizerConfig config;
     memset(&config, 0, sizeof(config));
     config.model_config.num_threads = 1;
     config.model_config.provider = "cpu";
     config.model_config.kaldi.model_dir = model_dir;

     const SherpaOnnxOnlineRecognizer *recognizer =
         SherpaOnnxCreateOnlineRecognizer(&config);
     if (recognizer == NULL) {
       fprintf(stderr, "Failed to create online recognizer\n");
       SherpaOnnxFreeWave(wave);
       return -1;
     }

     const SherpaOnnxOnlineStream *stream =
         SherpaOnnxCreateOnlineStream(recognizer);
     if (stream == NULL) {
       fprintf(stderr, "Failed to create online stream\n");
       SherpaOnnxDestroyOnlineRecognizer(recognizer);
       SherpaOnnxFreeWave(wave);
       return -1;
     }

     SherpaOnnxOnlineStreamAcceptWaveform(stream, wave->sample_rate,
                                          wave->samples, wave->num_samples);
     SherpaOnnxOnlineStreamInputFinished(stream);
     while (SherpaOnnxIsOnlineStreamReady(recognizer, stream)) {
       SherpaOnnxDecodeOnlineStream(recognizer, stream);
     }

     const SherpaOnnxOnlineRecognizerResult *result =
         SherpaOnnxGetOnlineStreamResult(recognizer, stream);
     if (result != NULL && result->text != NULL) {
       fprintf(stdout, "%s\n", result->text);
     }

     if (result != NULL) {
       SherpaOnnxDestroyOnlineRecognizerResult(result);
     }
     SherpaOnnxDestroyOnlineStream(stream);
     SherpaOnnxDestroyOnlineRecognizer(recognizer);
     SherpaOnnxFreeWave(wave);
     return 0;
   }

Complete C API examples:

  - Streaming: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/streaming-vosk-c-api.c>`_
  - Non-streaming: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/vosk-c-api.c>`_

Other language bindings
-----------------------

Complete streaming and non-streaming Vosk examples are included in
`sherpa-onnx`_ ``v2.0.4`` and later for all supported bindings:

.. list-table:: Language binding examples for Vosk ASR
   :header-rows: 1

   * - Language / Platform
     - Streaming example
     - Non-streaming example
   * - C++
     - `streaming-vosk-cxx-api.cc <https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/streaming-vosk-cxx-api.cc>`_
     - `vosk-cxx-api.cc <https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/vosk-cxx-api.cc>`_
   * - Java
     - `StreamingDecodeFileVosk.java <https://github.com/k2-fsa/sherpa-onnx/blob/master/java-api-examples/StreamingDecodeFileVosk.java>`_
     - `NonStreamingDecodeFileVosk.java <https://github.com/k2-fsa/sherpa-onnx/blob/master/java-api-examples/NonStreamingDecodeFileVosk.java>`_
   * - Kotlin
     - `test_online_vosk.kt <https://github.com/k2-fsa/sherpa-onnx/blob/master/kotlin-api-examples/test_online_vosk.kt>`_
     - `test_offline_vosk.kt <https://github.com/k2-fsa/sherpa-onnx/blob/master/kotlin-api-examples/test_offline_vosk.kt>`_
   * - JavaScript (Node.js addon)
     - `test_asr_streaming_vosk.js <https://github.com/k2-fsa/sherpa-onnx/blob/master/nodejs-addon-examples/test_asr_streaming_vosk.js>`_
     - `test_asr_non_streaming_vosk.js <https://github.com/k2-fsa/sherpa-onnx/blob/master/nodejs-addon-examples/test_asr_non_streaming_vosk.js>`_
   * - JavaScript (WebAssembly)
     - `test-online-vosk.js <https://github.com/k2-fsa/sherpa-onnx/blob/master/nodejs-examples/test-online-vosk.js>`_
     - `test-offline-vosk.js <https://github.com/k2-fsa/sherpa-onnx/blob/master/nodejs-examples/test-offline-vosk.js>`_
   * - C# (.NET)
     - `dotnet-examples/streaming-vosk-decode-files <https://github.com/k2-fsa/sherpa-onnx/tree/master/dotnet-examples/streaming-vosk-decode-files>`_
     - `dotnet-examples/non-streaming-vosk-decode-files <https://github.com/k2-fsa/sherpa-onnx/tree/master/dotnet-examples/non-streaming-vosk-decode-files>`_
   * - Swift
     - `vosk-online.swift <https://github.com/k2-fsa/sherpa-onnx/blob/master/swift-api-examples/vosk-online.swift>`_
     - `vosk-offline.swift <https://github.com/k2-fsa/sherpa-onnx/blob/master/swift-api-examples/vosk-offline.swift>`_
   * - Go
     - `go-api-examples/streaming-vosk-decode-files <https://github.com/k2-fsa/sherpa-onnx/tree/master/go-api-examples/streaming-vosk-decode-files>`_
     - `go-api-examples/non-streaming-vosk-decode-files <https://github.com/k2-fsa/sherpa-onnx/tree/master/go-api-examples/non-streaming-vosk-decode-files>`_
   * - Dart
     - `streaming-asr/run-vosk.sh <https://github.com/k2-fsa/sherpa-onnx/blob/master/dart-api-examples/streaming-asr/run-vosk.sh>`_
     - `non-streaming-asr/run-vosk.sh <https://github.com/k2-fsa/sherpa-onnx/blob/master/dart-api-examples/non-streaming-asr/run-vosk.sh>`_
   * - Rust
     - `streaming_vosk.rs <https://github.com/k2-fsa/sherpa-onnx/blob/master/rust-api-examples/examples/streaming_vosk.rs>`_
     - `offline_vosk.rs <https://github.com/k2-fsa/sherpa-onnx/blob/master/rust-api-examples/examples/offline_vosk.rs>`_
   * - Pascal
     - `streaming-asr/vosk.pas <https://github.com/k2-fsa/sherpa-onnx/blob/master/pascal-api-examples/streaming-asr/vosk.pas>`_
     - `non-streaming-asr/vosk.pas <https://github.com/k2-fsa/sherpa-onnx/blob/master/pascal-api-examples/non-streaming-asr/vosk.pas>`_
   * - Android APKs
     - `scripts/apk/vosk_models.py <https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/apk/vosk_models.py>`_
     - `scripts/apk/README.md <https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/apk/README.md>`_

Export your own Vosk / Kaldi nnet3 model
----------------------------------------

To export another Vosk model (or your own Kaldi nnet3 acoustic model with a
Vosk directory layout) to ONNX, use the conversion pipeline in
`<https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/vosk>`_:

  1. If the model uses the older flat Vosk v1 directory layout (``final.mdl``
     at the top level with no ``conf/`` directory), run
     ``normalize_model_dir.py`` first to rearrange it into the standard v2
     layout.
  2. Run ``export_torch.py`` to parse ``am/final.mdl`` into PyTorch weights
     (``am/am.pt``) and extract ``am/transition_model.mdl``.
  3. Run ``export_onnx.py`` to export ``am/final.onnx`` and
     ``am/final.int8.onnx`` with embedded metadata and parity checks.

Kaldi binaries (``KALDI_ROOT``) are only required during export and reference
verification, not at runtime in `sherpa-onnx`_. See
`<https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/vosk/README.md>`_
for the complete dependency list and step-by-step instructions.
