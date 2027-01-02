.. _onnx-w2v-bert:

w2v-BERT 2.0 CTC
================

This section describes how to use non-streaming w2v-BERT 2.0 CTC models
(``transformers`` ``Wav2Vec2BertForCTC``) with `sherpa-onnx`_.

At present, `sherpa-onnx`_ provides a pre-trained offline Galician int8 CTC
model exported from `proxectonos/w2v-bert-2.0-gl <https://huggingface.co/proxectonos/w2v-bert-2.0-gl>`_
(a fine-tune of `facebook/w2v-bert-2.0 <https://huggingface.co/facebook/w2v-bert-2.0>`_
under the Apache-2.0 license):

  - ``sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20``

Any other Hugging Face or local ``Wav2Vec2BertForCTC`` checkpoint can be
exported to ONNX using the scripts in
`<https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/w2v-bert>`_.

The model implementation in `sherpa-onnx`_ is in

  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/offline-w2v-bert-ctc-model.h>`_

Model format and behavior
-------------------------

`sherpa-onnx`_ computes 80-dimensional Kaldi filterbank features per 10 ms on
16 kHz audio (inputs at other sample rates are resampled automatically),
normalizes each bin to zero mean and unit variance per utterance, and stacks
pairs of consecutive frames into 160-dimensional rows matching
``SeamlessM4TFeatureExtractor``.

  - **Export version**: models must be exported with
    ``scripts/w2v-bert/export_onnx.py`` (metadata ``model_type = w2v-bert-ctc``
    and ``version >= 2``, which applies log-softmax inside the graph; version 1
    exports with unnormalized logits are rejected at load time).
  - **FP32 vs int8**: ``model.onnx`` (fp32) stores external weights in
    ``model.weights``, which must stay in the same directory as ``model.onnx``;
    batch decoding produces the same output per utterance as decoding each
    stream alone. ``model.int8.onnx`` dynamically quantizes MatMul weights to
    uint8 in a single file; because activations are quantized across the batch,
    batch decoding can differ slightly from single-stream decoding.
  - **Short inputs**: audio shorter than 35 ms produces zero stacked feature
    rows. When every stream in a batch has zero stacked rows (including a
    single short stream), inference is skipped and each stream receives an
    empty recognition result (for audio shorter than one 25 ms frame in
    assertion-enabled builds, use a build containing
    `sherpa-onnx PR #4297 <https://github.com/k2-fsa/sherpa-onnx/pull/4297>`_
    / commit `b648215 <https://github.com/k2-fsa/sherpa-onnx/commit/b6482150a1e91f5ffa589224183188abfe9baeb5>`_
    or later). When a short stream is batched with longer streams,
    ``PadSequence`` pads it with ``-23.025850929940457`` and the model masks
    padded positions using sequence lengths (with ``model.int8.onnx``, dynamic
    activation quantization still sees the padded batch).
  - **Decoding**: ``greedy_search`` is supported (and optional CTC FST
    decoding when ``ctc_fst_decoder_config.graph`` is configured).

Quick start (CLI)
-----------------

Download and extract the pre-trained int8 model:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2
   tar xvf sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2
   rm sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2

Run ``sherpa-onnx-offline`` from the directory where the archive was extracted
(adjust ``/path/to/sherpa-onnx/build/bin/sherpa-onnx-offline`` to match your
build):

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx-offline \
     --w2v-bert-ctc=./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/model.int8.onnx \
     --tokens=./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/tokens.txt \
     ./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/test_wavs/0.wav \
     ./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/test_wavs/1.wav \
     ./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/test_wavs/2.wav \
     ./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/test_wavs/3.wav

You should see output similar to the following:

.. literalinclude:: ./code/2026-11-20-gl-int8.txt

Python API
----------

``OfflineRecognizer.from_w2v_bert_ctc()`` requires a `sherpa-onnx`_ build
containing `sherpa-onnx PR #4263 <https://github.com/k2-fsa/sherpa-onnx/pull/4263>`_
(commit `e791a2e <https://github.com/k2-fsa/sherpa-onnx/commit/e791a2e0f801c88a9eeabc6bcbdec13e1088cda4>`_
or later; ``v2.0.3`` and earlier wheels do not include it). Install a release
newer than ``v2.0.3`` once published, or build and install the Python package
from source (see Method 4 in :ref:`install_sherpa_onnx_python`), along with
``soundfile`` (``pip install soundfile``). After downloading and extracting
``sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20.tar.bz2``, decode files with
``OfflineRecognizer.from_w2v_bert_ctc()``:

.. code-block:: python

   import numpy as np
   import sherpa_onnx
   import soundfile as sf


   def load_audio(filename: str):
       audio, sample_rate = sf.read(filename, dtype="float32", always_2d=True)
       return np.ascontiguousarray(audio[:, 0]), sample_rate


   d = "./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20"
   recognizer = sherpa_onnx.OfflineRecognizer.from_w2v_bert_ctc(
       model=f"{d}/model.int8.onnx",
       tokens=f"{d}/tokens.txt",
       num_threads=2,
       decoding_method="greedy_search",
       provider="cpu",
   )

   samples, sample_rate = load_audio(f"{d}/test_wavs/0.wav")
   stream = recognizer.create_stream()
   stream.accept_waveform(sample_rate=sample_rate, waveform=samples)
   recognizer.decode_stream(stream)
   print(stream.result.text)

You can also run the upstream Python example directly from the directory where
``sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20`` was extracted:

.. code-block:: bash

   [ -d sherpa-onnx ] || git clone https://github.com/k2-fsa/sherpa-onnx
   python3 ./sherpa-onnx/python-api-examples/offline-w2v-bert-ctc-decode-files.py

C API
-----

See :ref:`sherpa-onnx-c-api` for building the C API library. Set
``recognizer_config.model_config.w2v_bert_ctc.model`` and
``recognizer_config.model_config.tokens``:

.. code-block:: c

   #include <stdint.h>
   #include <stdio.h>
   #include <string.h>

   #include "sherpa-onnx/c-api/c-api.h"

   int32_t main() {
     const char *wav_filename =
         "./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/test_wavs/0.wav";

     const SherpaOnnxWave *wave = SherpaOnnxReadWave(wav_filename);
     if (wave == NULL) {
       fprintf(stderr, "Failed to read %s\n", wav_filename);
       return -1;
     }

     SherpaOnnxOfflineRecognizerConfig config;
     memset(&config, 0, sizeof(config));
     config.decoding_method = "greedy_search";
     config.model_config.num_threads = 1;
     config.model_config.provider = "cpu";
     config.model_config.tokens =
         "./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/tokens.txt";
     config.model_config.w2v_bert_ctc.model =
         "./sherpa-onnx-w2v-bert-ctc-gl-int8-2026-11-20/model.int8.onnx";

     const SherpaOnnxOfflineRecognizer *recognizer =
         SherpaOnnxCreateOfflineRecognizer(&config);
     if (recognizer == NULL) {
       fprintf(stderr, "Failed to create offline recognizer\n");
       SherpaOnnxFreeWave(wave);
       return -1;
     }

     const SherpaOnnxOfflineStream *stream =
         SherpaOnnxCreateOfflineStream(recognizer);
     if (stream == NULL) {
       fprintf(stderr, "Failed to create offline stream\n");
       SherpaOnnxDestroyOfflineRecognizer(recognizer);
       SherpaOnnxFreeWave(wave);
       return -1;
     }

     SherpaOnnxAcceptWaveformOffline(stream, wave->sample_rate, wave->samples,
                                     wave->num_samples);
     SherpaOnnxDecodeOfflineStream(recognizer, stream);
     const SherpaOnnxOfflineRecognizerResult *result =
         SherpaOnnxGetOfflineStreamResult(stream);
     if (result == NULL) {
       fprintf(stderr, "Failed to get recognition result\n");
       SherpaOnnxDestroyOfflineStream(stream);
       SherpaOnnxDestroyOfflineRecognizer(recognizer);
       SherpaOnnxFreeWave(wave);
       return -1;
     }

     fprintf(stdout, "Decoded text: %s\n", result->text);

     SherpaOnnxDestroyOfflineRecognizerResult(result);
     SherpaOnnxDestroyOfflineStream(stream);
     SherpaOnnxDestroyOfflineRecognizer(recognizer);
     SherpaOnnxFreeWave(wave);
     return 0;
   }

Exporting custom checkpoints
----------------------------

To export any Hugging Face or local ``Wav2Vec2BertForCTC`` model (use Python
3.11 or 3.12, matching the pinned ``torch==2.6.*`` and ``onnxruntime==1.31.1``
wheels):

.. code-block:: bash

   [ -d sherpa-onnx ] || git clone https://github.com/k2-fsa/sherpa-onnx
   cd sherpa-onnx/scripts/w2v-bert
   pip install \
     --extra-index-url https://download.pytorch.org/whl/cpu \
     "torch==2.6.*" \
     "transformers==4.57.*" \
     onnx==1.23.2 \
     onnxruntime==1.31.1 \
     onnxscript \
     "numpy<2" \
     pyarrow==17.0.0 \
     kaldi-native-fbank \
     soundfile
   python3 ./export_onnx.py --model-id <hf-repo-or-local-dir>

This writes ``model.onnx`` (paired with ``model.weights``),
``model.int8.onnx``, and ``tokens.txt`` to the current directory. See
`<https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/w2v-bert/README.md>`_
for end-to-end export and verification with ``./run.sh``.

Configuration fields
--------------------

The command-line flag is ``--w2v-bert-ctc``. The corresponding model
configuration field under ``OfflineModelConfig`` in each language binding is:

.. list-table::
   :header-rows: 1

   * - API
     - Model config field
   * - C, C++, Python, Rust, Swift (C struct field)
     - ``w2v_bert_ctc``
   * - Dart / Flutter, JavaScript / WebAssembly / HarmonyOS, Kotlin, Swift (helper parameter)
     - ``w2vBertCtc``
   * - .NET, Go, Pascal
     - ``W2vBertCtc``
   * - Java (builder)
     - ``setW2vBertCtc(OfflineW2vBertCtcModelConfig)``

Examples
--------

`sherpa-onnx`_ provides w2v-BERT 2.0 CTC examples across language bindings:

  - C: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/w2v-bert-ctc-c-api.c>`_
  - C++: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/w2v-bert-ctc-cxx-api.cc>`_
  - Python: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-w2v-bert-ctc-decode-files.py>`_
  - Java: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/java-api-examples/NonStreamingDecodeFileW2vBertCtc.java>`_
  - Kotlin: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/kotlin-api-examples/test_offline_w2v_bert_ctc.kt>`_
  - JavaScript (Node.js / WebAssembly): `<https://github.com/k2-fsa/sherpa-onnx/blob/master/nodejs-examples/test-offline-w2v-bert-ctc.js>`_
  - Node.js addon (sync): `<https://github.com/k2-fsa/sherpa-onnx/blob/master/nodejs-addon-examples/test_asr_non_streaming_w2v_bert_ctc.js>`_
  - Node.js addon (async): `<https://github.com/k2-fsa/sherpa-onnx/blob/master/nodejs-addon-examples/test_asr_non_streaming_w2v_bert_ctc_async.js>`_
  - Go: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/go-api-examples/non-streaming-w2v-bert-ctc-decode-files/main.go>`_
  - Rust: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/rust-api-examples/examples/w2v_bert_ctc.rs>`_
  - Swift: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/swift-api-examples/w2v-bert-ctc.swift>`_
  - Dart: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/dart-api-examples/non-streaming-asr/bin/w2v-bert-ctc.dart>`_
  - C#: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/dotnet-examples/offline-decode-files/run-w2v-bert-ctc.sh>`_
  - Pascal: `<https://github.com/k2-fsa/sherpa-onnx/blob/master/pascal-api-examples/non-streaming-asr/w2v_bert_ctc.pas>`_

See also
--------

  - `facebook/w2v-bert-2.0 <https://huggingface.co/facebook/w2v-bert-2.0>`_
  - `proxectonos/w2v-bert-2.0-gl <https://huggingface.co/proxectonos/w2v-bert-2.0-gl>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/w2v-bert/README.md>`_
