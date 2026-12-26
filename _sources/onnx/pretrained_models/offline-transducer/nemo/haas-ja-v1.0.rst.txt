sherpa-onnx-nemo-haas-ja-v1.0-int8 (Japanese)
----------------------------------------------

This model is converted from `<https://huggingface.co/third-intelligence/Haas-ja-v1.0>`_
(Apache-2.0).

You can find the conversion script at
`<https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/nemo/haas-ja-v1.0>`_.

``Haas-ja-v1.0`` is an offline Japanese Parakeet-TDT model whose prediction
network uses Kimi Delta Attention instead of an LSTM, producing two decoder
states of shape ``(2, N, 20480)``. ``sherpa-onnx`` reads ``decoder_state_dim``
and ``is_tdt`` from the encoder metadata, so ``sherpa-onnx >= 2.0.4`` is
required to load this model. The archive also includes ``bpe.vocab`` for
modified beam search hotword biasing.

In the following, we describe how to download it and use it with `sherpa-onnx`_.

Download the model
^^^^^^^^^^^^^^^^^^

Please use the following commands to download it.

.. code-block:: bash

   cd /path/to/sherpa-onnx

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-haas-ja-v1.0-int8.tar.bz2
   tar xvf sherpa-onnx-nemo-haas-ja-v1.0-int8.tar.bz2
   rm sherpa-onnx-nemo-haas-ja-v1.0-int8.tar.bz2

You should see something like below after downloading::

   ls -lh sherpa-onnx-nemo-haas-ja-v1.0-int8/

   total 629M
   -rw-r--r-- 1 user group  37K Nov 27 11:06 bpe.vocab
   -rw-r--r-- 1 user group 3.9M Nov 27 11:06 decoder.int8.onnx
   -rw-r--r-- 1 user group 623M Nov 27 11:06 encoder.int8.onnx
   -rw-r--r-- 1 user group 3.0M Nov 27 11:06 joiner.int8.onnx
   -rw-r--r-- 1 user group 4.1K Nov 27 11:06 README.md
   drwxr-xr-x 2 user group 4.0K Nov 27 11:06 test_wavs
   -rw-r--r-- 1 user group  29K Nov 27 11:06 tokens.txt

.. hint::

   The INT8 model is also mirrored on Hugging Face at
   `<https://huggingface.co/csukuangfj/sherpa-onnx-nemo-haas-ja-v1.0-int8>`_.
   For the ``fp32`` export (where ``encoder.onnx`` stores external weights in
   ``encoder.weights``), please visit
   `<https://huggingface.co/csukuangfj/sherpa-onnx-nemo-haas-ja-v1.0>`_.

Decode wave files
^^^^^^^^^^^^^^^^^

.. hint::

   It supports decoding only wave files of a single channel with 16-bit
   encoded samples, while the sampling rate does not need to be 16 kHz.

.. code-block:: bash

   cd /path/to/sherpa-onnx

   ./build/bin/sherpa-onnx-offline \
     --encoder=./sherpa-onnx-nemo-haas-ja-v1.0-int8/encoder.int8.onnx \
     --decoder=./sherpa-onnx-nemo-haas-ja-v1.0-int8/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-haas-ja-v1.0-int8/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-haas-ja-v1.0-int8/tokens.txt \
     --model-type=nemo_transducer \
     ./sherpa-onnx-nemo-haas-ja-v1.0-int8/test_wavs/test_ja_1.wav \
     ./sherpa-onnx-nemo-haas-ja-v1.0-int8/test_wavs/test_ja_2.wav

.. note::

   Please use ``./build/bin/Release/sherpa-onnx-offline.exe`` for Windows.

Python API example
""""""""""""""""""

Install ``sherpa-onnx`` and ``soundfile`` before running the Python example from
``/path/to/sherpa-onnx``:

.. code-block:: bash

   pip install "sherpa-onnx>=2.0.4" soundfile

.. code-block:: python

   import sherpa_onnx
   import soundfile as sf

   d = "sherpa-onnx-nemo-haas-ja-v1.0-int8"
   recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
       encoder=f"{d}/encoder.int8.onnx",
       decoder=f"{d}/decoder.int8.onnx",
       joiner=f"{d}/joiner.int8.onnx",
       tokens=f"{d}/tokens.txt",
       model_type="nemo_transducer",
   )

   for wav in ("test_ja_1.wav", "test_ja_2.wav"):
       audio, sample_rate = sf.read(f"{d}/test_wavs/{wav}", dtype="float32", always_2d=True)
       stream = recognizer.create_stream()
       stream.accept_waveform(sample_rate, audio[:, 0])
       recognizer.decode_stream(stream)
       print(wav, "->", stream.result.text)

You should see the following decoded text for the two sample wave files::

   test_ja_1.wav -> 日本語ちゃんと聞いといてますかちゃんと聞こえてんの?ちゃんと聞こえてんの?でマイクを持ってもらって
   test_ja_2.wav -> これはテスト文です。この機会が日本語をちゃんと聞き取れているかどうかを測ります。

Real-time/Streaming Speech recognition from a microphone with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   cd /path/to/sherpa-onnx

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

   ./build/bin/sherpa-onnx-vad-microphone-simulated-streaming-asr \
     --silero-vad-model=./silero_vad.onnx \
     --encoder=./sherpa-onnx-nemo-haas-ja-v1.0-int8/encoder.int8.onnx \
     --decoder=./sherpa-onnx-nemo-haas-ja-v1.0-int8/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-haas-ja-v1.0-int8/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-haas-ja-v1.0-int8/tokens.txt \
     --model-type=nemo_transducer

Speech recognition from a microphone
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   cd /path/to/sherpa-onnx

   ./build/bin/sherpa-onnx-microphone-offline \
     --encoder=./sherpa-onnx-nemo-haas-ja-v1.0-int8/encoder.int8.onnx \
     --decoder=./sherpa-onnx-nemo-haas-ja-v1.0-int8/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-haas-ja-v1.0-int8/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-haas-ja-v1.0-int8/tokens.txt \
     --model-type=nemo_transducer

Speech recognition from a microphone with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   cd /path/to/sherpa-onnx

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

   ./build/bin/sherpa-onnx-vad-microphone-offline-asr \
     --silero-vad-model=./silero_vad.onnx \
     --encoder=./sherpa-onnx-nemo-haas-ja-v1.0-int8/encoder.int8.onnx \
     --decoder=./sherpa-onnx-nemo-haas-ja-v1.0-int8/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-haas-ja-v1.0-int8/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-haas-ja-v1.0-int8/tokens.txt \
     --model-type=nemo_transducer
