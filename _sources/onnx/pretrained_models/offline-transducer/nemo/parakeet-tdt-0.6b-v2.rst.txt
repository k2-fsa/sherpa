.. _sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8:

sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 (English, 英语)
------------------------------------------------------------

This model is converted from

  `<https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2>`_

You can find the conversion script at

  `<https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/nemo/parakeet-tdt-0.6b-v2>`_

In the following, we describe how to download it and use it with `sherpa-onnx`_.

.. hint::

   This model supports punctuations and cases.

Android APK for real-time speech recognition
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Please visit `<https://k2-fsa.github.io/sherpa/onnx/android/apk-simulate-streaming-asr.html>`_
and search for ``parakeet_tdt_0.6b_v2``.

.. hint::

   Please always use the latest version. For instance, you can use
   `sherpa-onnx-1.12.40-arm64-v8a-simulated_streaming_asr-en-parakeet_tdt_0.6b_v2.apk <https://huggingface.co/csukuangfj2/sherpa-onnx-apk/resolve/main/vad-asr-simulated-streaming/1.12.40/sherpa-onnx-1.12.40-arm64-v8a-simulated_streaming_asr-en-parakeet_tdt_0.6b_v2.apk>`_
   for ``arm64-v8a``.

Download the model
^^^^^^^^^^^^^^^^^^

Please use the following commands to download it.

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2
   tar xvf sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2
   rm sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2

The encoder uses ONNX external data. Keep ``encoder.int8.weights`` next to
``encoder.int8.onnx``. The archive also contains ``ort.config``; it disables
ONNX Runtime weight prepacking. When you use the model from a filesystem path,
pass it through the CPU provider:

.. code-block:: bash

   --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/ort.config

.. hint::

   If you want to try ``float16`` quantized model, please use  `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp16.tar.bz2 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp16.tar.bz2>`_.

   If you want to try ``non-quantized`` decoder and joiner models, please use `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2.tar.bz2 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2.tar.bz2>`_

You should see something like below after downloading::

  ls -lh sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/
  total 1295752
  -rw-r--r--  1 fangjun  staff    43B May  6 16:24 ort.config
  -rw-r--r--  1 fangjun  staff   6.9M May  6 16:24 decoder.int8.onnx
  -rw-r--r--  1 fangjun  staff    41M May  6 16:24 encoder.int8.onnx
  -rw-------  1 fangjun  staff   582M May  6 16:24 encoder.int8.weights
  -rw-r--r--  1 fangjun  staff   1.7M May  6 16:24 joiner.int8.onnx
  drwxr-xr-x  3 fangjun  staff    96B May  6 16:24 test_wavs
  -rw-r--r--  1 fangjun  staff   9.2K May  6 16:24 tokens.txt

Decode wave files
^^^^^^^^^^^^^^^^^

.. hint::

   It supports decoding only wave files of a single channel with 16-bit
   encoded samples, while the sampling rate does not need to be 16 kHz.

.. code-block:: bash

  cd /path/to/sherpa-onnx

  ./build/bin/sherpa-onnx-offline \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/ort.config \
    --num-run=3 \
    --model-type=nemo_transducer \
    ./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/test_wavs/0.wav

.. note::

   Please use ``./build/bin/Release/sherpa-onnx-offline.exe`` for Windows.

You should see the following output:

.. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.txt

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
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/ort.config \
    --model-type=nemo_transducer

Speech recognition from a microphone
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

  cd /path/to/sherpa-onnx

  ./build/bin/sherpa-onnx-microphone-offline \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/ort.config \
    --model-type=nemo_transducer

Speech recognition from a microphone with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

  cd /path/to/sherpa-onnx

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

  ./build/bin/sherpa-onnx-vad-microphone-offline-asr \
    --silero-vad-model=./silero_vad.onnx \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/ort.config \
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
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/ort.config \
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

.. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/obama-tdt-v2.txt

.. hint::

   If you want to use a GUI version and want to export ``SRT`` format, please visit
   `<https://k2-fsa.github.io/sherpa/onnx/tauri/app/vad-asr-file.html>`_ and search for
   ``en-parakeet_tdt``. Please always use the latest version.

RTF on RK3588 with Cortex A76 CPU
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In the following, we test this model on RK3588 with Cortex A76 CPU.

Information about the CPUs on the board is given below:

.. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/rk3588-cpu.txt

You can see that it has 8 CPUs: 4 Cortex A55 + 4 Cortex A76.

We use ``taskset`` below to test the RTF on Cortex A76.

.. code-block:: bash

  taskset 0x80 sherpa-onnx-offline \
    --num-threads=1 \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/ort.config \
    --model-type=nemo_transducer \
    ./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/test_wavs/0.wav

Its output is given below:

.. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/rk3588-a76-rtf.txt


To test the RTF with different ``--num-threads``, we use::

  taskset 0xc0 sherpa-onnx-offline \
    --num-threads=2 \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/ort.config \
    --model-type=nemo_transducer \
    ./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/test_wavs/0.wav

  taskset 0xe0 sherpa-onnx-offline \
    --num-threads=3 \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/ort.config \
    --model-type=nemo_transducer \
    ./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/test_wavs/0.wav

  taskset 0xf0 sherpa-onnx-offline \
    --num-threads=4 \
    --encoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx \
    --tokens=./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt \
    --provider=cpu:./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/ort.config \
    --model-type=nemo_transducer \
    ./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/test_wavs/0.wav

The results are summarized below:

.. list-table::

 * - Number of threads
   - 1
   - 2
   - 3
   - 4
 * - RTF on Cortex A76 CPU
   - 0.220
   - 0.142
   - 0.118
   - 0.088

