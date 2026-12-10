.. _spacemit-provider-examples:

Examples
========

This page collects starter examples for running `sherpa-onnx`_ with the
SpacemiT execution provider.

.. note::

   The first inference run is usually used for initialization, so its timing
   is not representative. In real usage, you can run a first inference with
   empty data and ignore that timing result.

Prepare models
-----------

You can use `xslim` to quantize your ONNX models to `dynamic int8` format or `static int8` format, which is optimized for SpacemiT. For example, you can quantize a VITS TTS model with:

.. code-block:: bash

   # You can install xslim with pip, or build it from source. For building from source, please refer to
   # https://github.com/spacemit-com/xslim
   # pip install xslim

   python3 -m xslim -i ./model.onnx -o ./model.dynq.onnx --dynq


Offline TTS
-----------

.. code-block:: bash

   ${SHERPA_ONNX_INSTALL_DIR}/bin/sherpa-onnx-offline-tts \
      --provider=spacemit \
      --vits-model=./en_US-lessac-medium.dynq.onnx \
      --vits-data-dir=./espeak-ng-data \
      --vits-tokens=./tokens.txt \
      --output-filename=./liliana-piper-en_US-lessac-medium.wav \
      'liliana, the most beautiful and lovely assistant of our team!'


Offline ASR
-----------

The local SpacemiT test directory also contains an offline ASR example based on
SenseVoice:

.. code-block:: bash

   ${SHERPA_ONNX_INSTALL_DIR}/bin/sherpa-onnx-offline \
     --provider=spacemit \
     --tokens=./tokens.txt \
     --sense-voice-model=./model.dynq.onnx \
     --num-threads=4 \
     ./test_wavs/zh.wav \
     ./test_wavs/en.wav \
     ./test_wavs/ja.wav \
     ./test_wavs/ko.wav

You should see the following output::

   Creating recognizer ...
   ........./sherpa-onnx/sherpa-onnx/csrc/session.cc:SpiltProviderAndConfig:63 Provider string: spacemit
   ........./sherpa-onnx/sherpa-onnx/csrc/session.cc:GetSessionOptionsImpl:337 Use SpacemiT Execution Provider
   ........./sherpa-onnx/sherpa-onnx/csrc/session.cc:GetSessionOptionsImpl:347 Set IntraOpNumThreads to 1
   ........./sherpa-onnx/sherpa-onnx/csrc/session.cc:GetSessionOptionsImpl:349 Set InterOpNumThreads to 1
   ........./sherpa-onnx/sherpa-onnx/csrc/session.cc:GetSessionOptionsImpl:354 Set SPACEMIT_EP_INTRA_THREAD_NUM to 4
   recognizer created in 4.014 s
   Started
   Done!

   ./test_wavs/zh.wav
   {"lang": "<|zh|>", "emotion": "<|NEUTRAL|>", "event": "<|Speech|>", "text": "开饭时间早上九点至下午五点", "timestamps": [0.72, 0.96, 1.26, 1.44, 1.92, 2.10, 2.58, 2.82, 3.30, 3.90, 4.20, 4.56, 4.74], "durations": [], "tokens":["开", "饭", "时", "间", "早", "上", "九", "点", "至", "下", "午", "五", "点"], "ys_log_probs": [], "words": []}
   ----
   ./test_wavs/en.wav
   {"lang": "<|en|>", "emotion": "<|NEUTRAL|>", "event": "<|Speech|>", "text": "the tribal chieftain called for the boy and presented him with fifty pieces of gold", "timestamps": [0.90, 1.26, 1.56, 1.80, 2.16, 2.46, 2.76, 2.94, 3.12, 3.60, 3.96, 4.50, 4.74, 5.10, 5.46, 5.88, 6.18], "durations": [], "tokens":["the", " tri", "bal", " chief", "tain", " called", " for", " the", " boy", " and", " presented", " him", " with", " fifty", " pieces", " of", " gold"], "ys_log_probs": [], "words": []}
   ----
   ./test_wavs/ja.wav
   {"lang": "<|ja|>", "emotion": "<|NEUTRAL|>", "event": "<|Speech|>", "text": "うちの中学は弁当制で持っていけない場合は50円の学校販売のパンを買う", "timestamps": [0.42, 0.60, 0.72, 0.90, 1.08, 1.26, 1.44, 1.62, 1.80, 2.04, 2.46, 2.52, 2.64, 2.76, 2.88, 3.00, 3.12, 3.24, 3.36, 3.48, 3.78, 3.96, 4.20, 4.38, 4.56, 4.68, 4.92, 5.10, 5.28, 5.40, 5.52, 5.70, 5.82, 6.00], "durations": [], "tokens":["う", "ち", "の", "中", "学", "は", "弁", "当", "制", "で", "持", "っ", "て", "い", "け", "な", "い", "場", "合", "は", "5", "0", "円", "の", "学", "校", "販", "売", "の", "パ", "ン", "を", "買", "う"], "ys_log_probs": [], "words": []}
   ----
   ./test_wavs/ko.wav
   {"lang": "<|ko|>", "emotion": "<|NEUTRAL|>", "event": "<|Speech|>", "text": "조 금만 생각 을 하 면서 살 면 훨씬 편할 거야", "timestamps": [0.78, 0.96, 1.14, 1.32, 1.56, 1.62, 1.80, 1.86, 1.98, 2.22, 2.40, 2.76, 3.06, 3.30, 3.42, 3.54], "durations": [], "tokens":["조", " 금", "만", " 생각", " ", "을", " 하", " ", "면서", " 살", " 면", " 훨씬", " 편", "할", " 거", "야"], "ys_log_probs": [], "words": []}
   ----
   num threads: 4
   decoding method: greedy_search
   Elapsed seconds: 6.831 s
   Real time factor (RTF): 6.831 / 24.552 = 0.278

NeMo transducer (Parakeet TDT) on a K1
--------------------------------------

The notes below were measured on a Banana Pi BPI-F3 (SpacemiT K1, 4 GB RAM)
with the pre-built ``sherpa-onnx-v2.0.4-linux-riscv64-spacemit-shared`` and
the model ``sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000``. Two
things differ from the SenseVoice example above.

**1. Share the thread pool**

A transducer has three sessions (encoder, decoder, and joiner). On a K1, which
has four AI cores, ``--provider=spacemit --num-threads=4`` aborts while the
model is loaded::

   what():  Not enough available AI cores for the thread pool: required 4, available 0.

Use a provider config file (see :ref:`spacemit-provider-config`) so that all
sessions share one thread pool:

.. code-block:: text

   # provider.config
   SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD=1

**2. Use signed int8 weights**

In the pre-quantized model
``sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8`` the weights of
the ``MatMulInteger`` nodes are ``uint8``. The provider on a K1 (256-bit
vectors) does not accept them::

   what():  operator compile failed at node (/pre_encode/out/MatMul_quant)[MatMul], spine graph SpaceMITExecutionProvider_SpineSubgraph_xxx error message: cannot find kernel config for this vlen 256 and weight type u8.

Quantize the float model instead. For this model, ``xslim --dynq``
(xslim 2.1.3 with onnx 1.21 and onnxruntime 1.24.3) stopped on the encoder and
on the decoder with ``Invalid model with unknown initializers/tensors``.
Dynamic quantization of the ``MatMul`` nodes with signed weights by
onnxruntime works; the decoder, an LSTM, stays in float:

.. code-block:: python

   from onnxruntime.quantization import QuantType, quantize_dynamic

   for name in ("encoder", "decoder", "joiner"):
       quantize_dynamic(
           f"{name}.onnx",
           f"{name}.int8.onnx",
           op_types_to_quantize=["MatMul"],
           per_channel=True,
           weight_type=QuantType.QInt8,
           extra_options={"WeightSymmetric": True, "MatMulConstBOnly": True},
       )

Then run:

.. code-block:: bash

   ${SHERPA_ONNX_INSTALL_DIR}/bin/sherpa-onnx-offline \
     --provider=spacemit:./provider.config \
     --num-threads=4 \
     --model-type=nemo_transducer \
     --tokens=./tokens.txt \
     --encoder=./encoder.int8.onnx \
     --decoder=./decoder.int8.onnx \
     --joiner=./joiner.int8.onnx \
     ./test_wavs/0.wav

The end of the output::

   {"lang": "", "lang_probs": [], "emotion": "", "event": "", "text": "Well, I don't wish to see it any more, observed Phoebe, turning away her eyes. It is certainly very like the old portrait.", ...}
   ----
   num threads: 4
   decoding method: greedy_search
   Elapsed seconds: 6.551 s
   Real time factor (RTF): 6.551 / 7.435 = 0.881

As the note at the top of this page says, the first run includes the
initialization of the provider, about 4 seconds here. The table below gives
the time for ``./test_wavs/0.wav`` (7.4 seconds) on the K1. The last column is
derived: the time of a run with the file given five times, minus the time of a
run with the file given once, divided by four.

.. list-table::
   :header-rows: 1

   * - Provider, threads
     - Model
     - First utterance
     - Each further utterance
   * - ``cpu``, 2
     - pre-quantized int8
     - 2.4 s
     - 2.0 s
   * - ``cpu``, 4
     - pre-quantized int8
     - 2.3 s
     - 1.6 s
   * - ``spacemit``, 4
     - ``MatMul`` only, signed weights
     - 6.6 s
     - 1.8 s
   * - ``spacemit``, 2
     - ``MatMul`` only, signed weights
     - 6.7 s
     - 2.3 s
   * - ``cpu``, 2
     - ``MatMul`` only, signed weights
     - 3.0 s
     - 2.9 s

On six short utterances of 3 seconds on average (C API, after a first run)
the provider needed 0.64 s per utterance with 4 threads and the pre-quantized
model with ``cpu`` and 2 threads 0.94 s. The process used 0.5 to 0.8 GB of
memory with the provider and 0.26 GB with ``cpu``.

So on a K1 the provider pays off for short utterances in a long-running
process. Otherwise the pre-quantized int8 model with ``--provider=cpu`` is the
simple choice.

.. note::

   ``sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27`` works with
   ``--provider=cpu`` on a K1 (0.74 s for 3 seconds of speech with 2 threads).
   With ``--provider=spacemit``, v2.0.4 fails to load it:
   ``Exception during initialization: unordered_map::at``.
