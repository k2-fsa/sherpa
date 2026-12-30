sherpa-onnx
===========

.. hint::

  During speech recognition, it does not need to access the Internet.
  Everything is processed locally on your device.

We support using `onnx`_ with `onnxruntime`_ to replace `PyTorch`_ for neural
network computation. The code is put in a separate repository `sherpa-onnx`_.

`sherpa-onnx`_ is self-contained and everything can be compiled from source.

See
`<https://k2-fsa.github.io/icefall/model-export/export-onnx.html>`_
for how to export models to `onnx`_ format.

In the following, we describe how to build `sherpa-onnx`_ for Linux, macOS,
Windows, embedded systems, Android, and iOS.

Also, we show how to use it for speech recognition with pre-trained models.

.. toctree::
   :maxdepth: 7

   ./tutorials/index
   ./install/index
   ./faqs/index
   ./python/index
   ./c-api/index
   ./java-api/index
   ./javascript-api/index
   ./kotlin-api/index
   ./swift-api/index
   ./go-api/index
   ./rust-api/index
   ./csharp-api/index
   ./pascal-api/index
   ./lazarus/index
   ./wasm/index
   ./android/index
   ./harmony-os/index.rst
   ./ios/index
   ./flutter/index
   ./tauri/index
   ./websocket/index
   ./hotwords/index
   ./kws/index
   ./punctuation/index
   ./diacritization/index
   ./audio-tagging/index
   ./spoken-language-identification/index
   ./vad/index
   ./medasr/index
   ./w2v-bert/index
   ./pretrained_models/index
   ./pretrained_models/whisper/index
   ./moonshine/index
   ./omnilingual-asr/index
   ./sense-voice/index
   ./cohere_transcribe/index
   ./funasr-nano/index
   ./qwen3-asr/index
   ./paraformer/index
   ./nemo/index
   ./FireRedAsr/index
   ./Dolphin/index
   ./vosk/index
   ./tiny-asr/index
   ./homophone-replacer/index.rst

.. toctree::
   :maxdepth: 5
   :caption: Speaker diarization

   ./speaker-diarization/index

.. toctree::
   :maxdepth: 5
   :caption: Speaker Identification

   ./speaker-identification/index

.. toctree::
   :maxdepth: 5
   :caption: Speech enhancement

   ./speech-enhancement/index

.. toctree::
   :maxdepth: 5
   :caption: Source separation

   ./source-separation/index

.. toctree::
   :maxdepth: 5
   :caption: Qualcomm NPU (qnn, HTP)

   ./qnn/index

.. toctree::
   :maxdepth: 5
   :caption: RKNN

   ./rknn/index

.. toctree::
   :maxdepth: 5
   :caption: SpacemiT CPUs

   ./spacemit/index

.. toctree::
   :maxdepth: 5
   :caption: Ascend NPU

   ./ascend/index

.. toctree::
   :maxdepth: 5
   :caption: tts

   ./tts/index

.. toctree::
   :maxdepth: 5
   :caption: Forced alignment

   ./forced-alignment/index
