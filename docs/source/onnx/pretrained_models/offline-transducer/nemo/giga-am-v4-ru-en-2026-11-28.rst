sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28 (Russian and English)
-----------------------------------------------------------------------------------

This model is converted from `<https://github.com/salute-developers/GigaAM>`_
using the ``v4_rnnt`` ``e2e`` head, which recognizes Russian and English with
punctuation and capitalization.

You can find the conversion script at
`<https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/nemo/GigaAM/run-rnnt-v4-punct.sh>`_.

In the following, we describe how to download it and use it with `sherpa-onnx`_.

Download the model
^^^^^^^^^^^^^^^^^^

Please use the following commands to download it.

.. code-block:: bash

   cd /path/to/sherpa-onnx

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28.tar.bz2
   tar xvf sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28.tar.bz2
   rm sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28.tar.bz2

You should see something like below after downloading::

   ls -lh sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/

   total 236M
   -rw-r--r-- 1 user group 4.4M Nov 29 14:55 decoder.onnx
   -rw-r--r-- 1 user group 229M Nov 29 14:56 encoder.int8.onnx
   -rwxr-xr-x 1 user group 6.0K Nov 29 14:52 export-onnx-rnnt-v4-punct.py
   -rw-r--r-- 1 user group 2.6M Nov 29 14:55 joiner.onnx
   -rw-r--r-- 1 user group 1.1K Nov 29 14:56 LICENSE
   -rw-r--r-- 1 user group  302 Nov 29 14:56 README.md
   -rwxr-xr-x 1 user group  654 Nov 29 14:52 run-rnnt-v4-punct.sh
   -rwxr-xr-x 1 user group 8.7K Nov 29 14:56 test-onnx-rnnt.py
   drwxr-xr-x 2 user group 4.0K Nov 29 14:56 test_wavs
   -rw-r--r-- 1 user group 9.8K Nov 29 14:54 tokens.txt

.. hint::

   This model is also mirrored on Hugging Face at
   `<https://huggingface.co/csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28>`_.

Decode wave files
^^^^^^^^^^^^^^^^^

.. hint::

   It supports decoding only wave files of a single channel with 16-bit
   encoded samples, while the sampling rate does not need to be 16 kHz.

.. code-block:: bash

   cd /path/to/sherpa-onnx

   ./build/bin/sherpa-onnx-offline \
     --encoder=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/encoder.int8.onnx \
     --decoder=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/decoder.onnx \
     --joiner=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/joiner.onnx \
     --tokens=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/tokens.txt \
     --model-type=nemo_transducer \
     ./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/test_wavs/example.wav

.. note::

   Please use ``./build/bin/Release/sherpa-onnx-offline.exe`` for Windows.

Python API example
""""""""""""""""""

Install ``sherpa-onnx`` and ``soundfile`` before running the Python example
from ``/path/to/sherpa-onnx``:

.. code-block:: bash

   pip install sherpa-onnx soundfile

.. code-block:: python

   import sherpa_onnx
   import soundfile as sf

   d = "sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28"
   recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
       encoder=f"{d}/encoder.int8.onnx",
       decoder=f"{d}/decoder.onnx",
       joiner=f"{d}/joiner.onnx",
       tokens=f"{d}/tokens.txt",
       model_type="nemo_transducer",
   )

   audio, sample_rate = sf.read(f"{d}/test_wavs/example.wav", dtype="float32", always_2d=True)
   stream = recognizer.create_stream()
   stream.accept_waveform(sample_rate, audio[:, 0])
   recognizer.decode_stream(stream)
   print(stream.result.text)

You should see the following decoded text::

   Ничьих не требуя похвал, Счастлив уж я надежды сладкой, Что дева с трепетом любви Посмотрит, может быть, украдкой На песни грешные мои У лукоморья дуб зелёный

Real-time/Streaming Speech recognition from a microphone with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   cd /path/to/sherpa-onnx

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

   ./build/bin/sherpa-onnx-vad-microphone-simulated-streaming-asr \
     --silero-vad-model=./silero_vad.onnx \
     --encoder=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/encoder.int8.onnx \
     --decoder=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/decoder.onnx \
     --joiner=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/joiner.onnx \
     --tokens=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/tokens.txt \
     --model-type=nemo_transducer

Speech recognition from a microphone
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   cd /path/to/sherpa-onnx

   ./build/bin/sherpa-onnx-microphone-offline \
     --encoder=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/encoder.int8.onnx \
     --decoder=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/decoder.onnx \
     --joiner=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/joiner.onnx \
     --tokens=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/tokens.txt \
     --model-type=nemo_transducer

Speech recognition from a microphone with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   cd /path/to/sherpa-onnx

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

   ./build/bin/sherpa-onnx-vad-microphone-offline-asr \
     --silero-vad-model=./silero_vad.onnx \
     --encoder=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/encoder.int8.onnx \
     --decoder=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/decoder.onnx \
     --joiner=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/joiner.onnx \
     --tokens=./sherpa-onnx-nemo-transducer-punct-giga-am-v4-ru-en-2026-11-28/tokens.txt \
     --model-type=nemo_transducer
