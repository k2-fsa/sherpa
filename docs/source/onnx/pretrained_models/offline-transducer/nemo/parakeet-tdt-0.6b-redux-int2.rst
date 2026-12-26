Parakeet TDT 0.6B Redux INT2
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Download the model
~~~~~~~~~~~~~~~~~~

The archive is published under the `asr-models release tag <https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>`_.

.. code-block:: bash

   cd /path/to/sherpa-onnx
   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2.tar.bz2
   tar xvf sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2.tar.bz2
   rm sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2.tar.bz2

You should see the following model files after extraction::

   $ cd sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2
   $ ls -lh *.onnx *.weights README.md bpe.vocab ort.config tokens.txt
   -rw-r--r--@ 1 fangjun  wheel   7.2K Dec 26 14:22 README.md
   -rw-r--r--@ 1 fangjun  wheel   115K Dec 26 14:22 bpe.vocab
   -rw-r--r--@ 1 fangjun  wheel    11M Dec 26 14:22 decoder.int8.onnx
   -rw-r--r--@ 1 fangjun  wheel    40M Dec 26 14:22 encoder.int2.onnx
   -rw-------@ 1 fangjun  wheel   167M Dec 26 14:22 encoder.int2.weights
   -rw-r--r--@ 1 fangjun  wheel   6.1M Dec 26 14:22 joiner.int8.onnx
   -rw-r--r--@ 1 fangjun  wheel    43B Dec 26 14:22 ort.config
   -rw-r--r--@ 1 fangjun  wheel    92K Dec 26 14:22 tokens.txt

Decode wave files
~~~~~~~~~~~~~~~~~

The package contains English, German, Spanish, and French test WAV files. The input must be a single-channel, 16-bit PCM WAV file. sherpa-onnx resamples it when needed.

.. code-block:: bash

   ./build/bin/sherpa-onnx-offline \
     --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/encoder.int2.onnx \
     --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/tokens.txt \
     --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/ort.config \
     --model-type=nemo_transducer \
     --num-run=3 \
     ./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/test_wavs/en.wav

The following log shows the output from decoding the included English WAV:

.. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2.txt

.. note::

   ``--num-run=3`` makes one recognizer decode the same input three times with fresh streams. Recognizer and ONNX Runtime session creation happen before the decode timer starts, so they are not part of the reported RTF. The first timed run includes reading the WAV and the first inference. It is slower mainly because this is a cold start: the first inference initializes runtime execution state and touches the external encoder weights, which can require reading their pages from disk. Later runs benefit from those pages and runtime state already being in memory, so runs 2 and 3 are a better measure of steady-state decoding speed.

Real-time/Streaming speech recognition from a microphone with VAD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

   ./build/bin/sherpa-onnx-vad-microphone-simulated-streaming-asr \
     --silero-vad-model=./silero_vad.onnx \
     --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/encoder.int2.onnx \
     --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/tokens.txt \
     --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/ort.config \
     --model-type=nemo_transducer

Speech recognition from a microphone
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   ./build/bin/sherpa-onnx-microphone-offline \
     --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/encoder.int2.onnx \
     --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/tokens.txt \
     --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/ort.config \
     --model-type=nemo_transducer

Speech recognition from a microphone with VAD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   ./build/bin/sherpa-onnx-vad-microphone-offline-asr \
     --silero-vad-model=./silero_vad.onnx \
     --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/encoder.int2.onnx \
     --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/tokens.txt \
     --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/ort.config \
     --model-type=nemo_transducer

Decode a long audio file with VAD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/Obama.wav

   ./build/bin/sherpa-onnx-vad-with-offline-asr \
     --silero-vad-model=./silero_vad.onnx \
     --silero-vad-threshold=0.2 \
     --silero-vad-min-speech-duration=0.2 \
     --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/encoder.int2.onnx \
     --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/tokens.txt \
     --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2/ort.config \
     --model-type=nemo_transducer \
     ./Obama.wav

Python API
~~~~~~~~~~

.. code-block:: bash

   pip install sherpa-onnx soundfile

.. code-block:: python

   import sherpa_onnx
   import soundfile as sf

   d = "sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-int2"
   recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
       encoder=f"{d}/encoder.int2.onnx",
       decoder=f"{d}/decoder.int8.onnx",
       joiner=f"{d}/joiner.int8.onnx",
       tokens=f"{d}/tokens.txt",
       model_type="nemo_transducer",
       provider=f"cpu:{d}/ort.config",
   )
   audio, sample_rate = sf.read(f"{d}/test_wavs/en.wav", dtype="float32")
   stream = recognizer.create_stream()
   stream.accept_waveform(sample_rate, audio)
   recognizer.decode_stream(stream)
   print(stream.result.text)
