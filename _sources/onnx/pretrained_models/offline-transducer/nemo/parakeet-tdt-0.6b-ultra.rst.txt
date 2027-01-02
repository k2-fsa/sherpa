.. _sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8:

sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8 (25 European languages)
---------------------------------------------------------------------

This model is converted from `<https://huggingface.co/moondream/parakeet-ultra>`_. It is a TDT offline transducer
with an encoder, decoder, and joiner. The exported package supports 16 kHz
mono audio and is available in INT8 and FP32 variants.

It supports these 25 languages:

* Bulgarian (bg), Croatian (hr), Czech (cs), Danish (da), Dutch (nl)
* English (en), Estonian (et), Finnish (fi), French (fr), German (de)
* Greek (el), Hungarian (hu), Italian (it), Latvian (lv), Lithuanian (lt)
* Maltese (mt), Polish (pl), Portuguese (pt), Romanian (ro), Slovak (sk)
* Slovenian (sl), Spanish (es), Swedish (sv), Russian (ru), Ukrainian (uk)

In the following, we describe how to download it and use it with `sherpa-onnx`_.

Download the model
^^^^^^^^^^^^^^^^^^

Please use the following commands to download it.

.. code-block:: bash

   cd /path/to/sherpa-onnx
   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8.tar.bz2
   tar xvf sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8.tar.bz2
   rm sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8.tar.bz2

The encoder uses ONNX external data. Keep ``encoder.int8.weights`` next to
``encoder.int8.onnx``. The archive contains ``ort.config`` with
``SessionConfig.session.disable_prepacking=1``. Pass this file through the CPU
provider when loading the model from the filesystem:

.. code-block:: bash

   --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/ort.config

You should see something like below after downloading::

   ls -lh sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/

   total 1312080
   -rw-r--r--@ 1 fangjun  wheel  5.3K Dec 25 14:31 README.md
   -rw-r--r--@ 1 fangjun  wheel   115K Dec 25 14:31 bpe.vocab
   -rw-r--r--@ 1 fangjun  wheel    11M Dec 25 14:31 decoder.int8.onnx
   -rw-r--r--@ 1 fangjun  wheel    40M Dec 25 14:31 encoder.int8.onnx
   -rw-------@ 1 fangjun  wheel   583M Dec 25 14:31 encoder.int8.weights
   -rw-r--r--@ 1 fangjun  wheel   6.1M Dec 25 14:31 joiner.int8.onnx
   -rw-r--r--@ 1 fangjun  wheel    43B Dec 25 14:31 ort.config
   drwxr-xr-x@ 6 fangjun  wheel   192B Dec 25 14:31 test_wavs
   -rw-r--r--@ 1 fangjun  wheel    92K Dec 25 14:31 tokens.txt

Decode wave files
^^^^^^^^^^^^^^^^^

.. hint::

   The input must be a single-channel, 16-bit PCM WAV file. The sampling rate
   may be different from 16 kHz; sherpa-onnx resamples it when needed.

.. code-block:: bash

   cd /path/to/sherpa-onnx
   ./build/bin/sherpa-onnx-offline \
     --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/encoder.int8.onnx \
     --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/tokens.txt \
     --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/ort.config \
     --num-run=3 \
     --model-type=nemo_transducer \
     ./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/test_wavs/en.wav

You should see output similar to:

.. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8.txt

.. note::

   ``--num-run=3`` uses one recognizer to decode the same input three times
   with fresh streams. Recognizer and ONNX Runtime session creation happen
   before the decode timer starts, so they are not part of the reported RTF.
   The first timed run includes reading the WAV and the first inference. It is
   slower mainly because this is a cold start: inference initializes runtime
   execution state and first touches the external encoder weights, which can
   require reading their pages from disk. Later runs benefit from runtime state
   and file pages already being in memory, so runs 2 and 3 better represent
   steady-state decoding speed.

Real-time/Streaming Speech recognition from a microphone with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block::

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

  ./build/bin/sherpa-onnx-vad-microphone-simulated-streaming-asr \
    --silero-vad-model=./silero_vad.onnx \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/ort.config \
    --model-type=nemo_transducer

Speech recognition from a microphone
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

  cd /path/to/sherpa-onnx

  ./build/bin/sherpa-onnx-microphone-offline \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/ort.config \
    --model-type=nemo_transducer

Speech recognition from a microphone with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

  cd /path/to/sherpa-onnx

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

  ./build/bin/sherpa-onnx-vad-microphone-offline-asr \
    --silero-vad-model=./silero_vad.onnx \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/ort.config \
    --model-type=nemo_transducer

Decode a long audio file with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following examples show how to decode a very long audio file with the help
of VAD.

.. code-block:: bash

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/Obama.wav

  ./build/bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=./silero_vad.onnx \
    --silero-vad-threshold=0.2 \
    --silero-vad-min-speech-duration=0.2 \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8/ort.config \
    --model-type=nemo_transducer \
    ./Obama.wav

.. raw:: html

  <table>
    <tr>
      <th>Wave filename</th>
      <th>Content</th>
    </tr>
    <tr>
      <td>Obama.wav</td>
      <td>
       <audio title="Obama.wav" controls="controls">
             <source src="/sherpa/_static/sense-voice/Obama.wav" type="audio/wav">
             Your browser does not support the <code>audio</code> element.
       </audio>
      </td>
    </tr>
  </table>

You should see the following output:

.. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/obama-tdt-ultra.txt


Python API
^^^^^^^^^^

.. code-block:: bash

   pip install sherpa-onnx soundfile

.. code-block:: python

   import sherpa_onnx
   import soundfile as sf

   d = "sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8"
   recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
       encoder=f"{d}/encoder.int8.onnx",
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

The release archive is approximately 488 MB compressed. In the local
three-run test, the average steady-state RTF (runs 2 and 3) was 0.039; the
transcript was:

   Ask not what your country can do for you, ask what you can do for your country.
