Haas-ja-v1.5 INT4 (Japanese)
----------------------------

This INT4 encoder package is converted from `Third Intelligence Haas-ja-v1.5
<https://huggingface.co/third-intelligence/Haas-ja-v1.5>`_ (Apache-2.0). The
export code is in
`scripts/nemo/haas-ja-v1.5 <https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/nemo/haas-ja-v1.5>`_.

Haas-ja-v1.5 is an offline Japanese Parakeet-TDT model. Compared with
`Haas-ja-v1.0 <https://huggingface.co/third-intelligence/Haas-ja-v1.0>`_, v1.5
adds two decoder output modes: ``verbatim`` keeps fillers and disfluencies,
while ``intended`` removes some fillers to produce a cleaner transcript. The
v1.0 export has no mode input and uses its single default decoding behavior.
For v1.5, verbatim is the default when ``--mode`` is omitted.

.. note::

   The sherpa-onnx export supports offline ASR only. We do not export the
   upstream model's streaming part, and the speaker network is not supported.
   This package does not produce speaker identities or speaker labels. The
   VAD and simulated-streaming examples below split audio into segments and
   run offline ASR; they do not use the upstream streaming implementation.

Output modes
^^^^^^^^^^^^

The mode controls the transcript style for each input stream:

.. list-table:: Haas-ja-v1.5 output modes
   :header-rows: 1
   :widths: 20 80

   * - Mode
     - Behavior
   * - ``verbatim`` (default)
     - Retains spoken fillers and disfluencies. In the example below, the
       transcript includes ``えーと`` and ``あの``.
   * - ``intended``
     - Produces a cleaner transcript by removing some fillers and disfluencies.
       In the same example, it omits ``えーと`` and ``あの``. It does not
       necessarily remove every correction: both modes retain the speaker's
       correction from 3 p.m. to 4 p.m.

Pass ``--mode=verbatim`` or ``--mode=intended`` to ``sherpa-onnx-offline`` or
``sherpa-onnx-vad-with-offline-asr``. In the API, set
``stream.set_option("mode", "verbatim")`` or
``stream.set_option("mode", "intended")`` before decoding. An unset mode uses
``verbatim``; an unsupported mode logs a warning and falls back to ``verbatim``.
The two modes use the same model files. See the commands, logs, and output
comparison below for a demonstration on the same recording.

External encoder weights
^^^^^^^^^^^^^^^^^^^^^^^^

This INT4 package stores the encoder tensors in the external
``encoder.int4.weights`` file. The 4-bit encoder reduces the encoder weight
file size; the decoder and joiner remain INT8. Keep all three ONNX files and
the external weights file together when deploying the model.

The INT4 encoder ONNX graph uses external data. Keep
``encoder.int4.weights`` in the same directory as ``encoder.int4.onnx``; ONNX
Runtime loads the weights file automatically. The decoder and joiner are
separate INT8 ONNX files.

Download the model
^^^^^^^^^^^^^^^^^^

The INT4 archive is published under the
`asr-models release tag <https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>`_.

.. code-block:: bash

   cd /path/to/sherpa-onnx
   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-haas-ja-v1.5-int4.tar.bz2
   tar xvf sherpa-onnx-nemo-haas-ja-v1.5-int4.tar.bz2
   rm sherpa-onnx-nemo-haas-ja-v1.5-int4.tar.bz2

You should see the following model files after extraction::

   $ cd sherpa-onnx-nemo-haas-ja-v1.5-int4
   $ ls -lh
   total 772944
   -rw-r--r--@ 1 fangjun  staff   6.7K Dec 30 10:39 README.md
   -rw-r--r--@ 1 fangjun  staff    36K Dec 30 10:39 bpe.vocab
   -rw-r--r--@ 1 fangjun  staff   3.8M Dec 30 10:39 decoder.int8.onnx
   -rw-r--r--@ 1 fangjun  staff    40M Dec 30 10:39 encoder.int4.onnx
   -rw-------@ 1 fangjun  staff   331M Dec 30 10:39 encoder.int4.weights
   -rw-r--r--@ 1 fangjun  staff   2.9M Dec 30 10:39 joiner.int8.onnx
   drwxr-xr-x@ 5 fangjun  staff   160B Dec 30 10:39 test_wavs
   -rw-r--r--@ 1 fangjun  staff    28K Dec 30 10:39 tokens.txt

The ``encoder.int4.weights`` file contains external tensor data referenced by
``encoder.int4.onnx``; ONNX Runtime loads the weights file automatically. The encoder is
quantized to INT4, while ``decoder.int8.onnx`` and ``joiner.int8.onnx`` remain INT8. The
listed sizes are from ``ls -lh`` on the extracted package, which totals about 378 MiB.

Listen to the test audio
^^^^^^^^^^^^^^^^^^^^^^^^

The following clip is ``ja2.wav``, the same 7.112-second Japanese test file
used in the command-line examples below.

.. raw:: html

   <audio title="ja2.wav" controls="controls" preload="none">
     <source src="/sherpa/_static/haas-ja-v1.5/ja2.wav" type="audio/wav">
     Your browser does not support the audio element.
   </audio>

Decode with verbatim mode
^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``--mode=verbatim`` to preserve fillers and disfluencies. The command uses
CPU execution and ``--num-run=3`` so the same recognizer decodes the WAV three
times using fresh streams. The first run includes the first inference after
recognizer creation; runs 2 and 3 are useful for observing steady-state speed.

.. code-block:: bash

   ./build/bin/sherpa-onnx-offline \
     --encoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/encoder.int4.onnx \
     --decoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-haas-ja-v1.5-int4/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-haas-ja-v1.5-int4/tokens.txt \
     --provider=cpu \
     --model-type=nemo_transducer \
     --num-threads=2 \
     --num-run=3 \
     --mode=verbatim \
     ./sherpa-onnx-nemo-haas-ja-v1.5-int4/test_wavs/ja2.wav

The local run produced the following output. The CLI writes diagnostics, JSON
results, and timing to standard error in execution order. Append
``2>output.txt`` to save the complete log:

.. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/haas-ja-v1.5-int4-verbatim.txt
   :language: text

.. note::

   Recognizer and ONNX Runtime session creation occur before the decode timer
   starts. The first timed run includes reading the WAV, feature extraction,
   and first inference; it can be slower as runtime state and memory caches
   warm up. Runs 2 and 3 reuse the same recognizer with fresh streams.

Decode with intended mode
^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``--mode=intended`` to remove some fillers and disfluencies. All other
command-line options and the test audio are unchanged.

.. code-block:: bash

   ./build/bin/sherpa-onnx-offline \
     --encoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/encoder.int4.onnx \
     --decoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-haas-ja-v1.5-int4/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-haas-ja-v1.5-int4/tokens.txt \
     --provider=cpu \
     --model-type=nemo_transducer \
     --num-threads=2 \
     --num-run=3 \
     --mode=intended \
     ./sherpa-onnx-nemo-haas-ja-v1.5-int4/test_wavs/ja2.wav

.. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/haas-ja-v1.5-int4-intended.txt
   :language: text

.. note::

   Recognizer and ONNX Runtime session creation occur before the decode timer
   starts. The first timed run includes reading the WAV, feature extraction,
   and first inference; it can be slower as runtime state and memory caches
   warm up. Runs 2 and 3 reuse the same recognizer with fresh streams.

Decode a long audio file with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

FireRed VAD splits the recording into speech segments, and Haas-ja-v1.5
transcribes each segment. Download the ASR package above first, keeping its
external encoder weights beside the ONNX graph. Then download both the
:doc:`FireRed VAD model </onnx/vad/firered-vad>` and the test recording:

.. code-block:: bash

   cd /path/to/sherpa-onnx
   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ja-long.wav

Listen to the 136.348-second Japanese recording:

.. raw:: html

   <audio title="ja-long.wav" controls="controls" preload="none">
     <source src="/sherpa/_static/haas-ja-v1.5/ja-long.wav" type="audio/wav">
     Your browser does not support the audio element.
   </audio>

Run the following command from the sherpa-onnx repository root:

.. code-block:: bash

   ./build/bin/sherpa-onnx-vad-with-offline-asr \
     --fire-red-vad-model=./fire_red_vad.onnx \
     --fire-red-vad-threshold=0.2 \
     --fire-red-vad-min-speech-duration=0.1 \
     --fire-red-vad-min-silence-duration=0.5 \
     --encoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/encoder.int4.onnx \
     --decoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-haas-ja-v1.5-int4/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-haas-ja-v1.5-int4/tokens.txt \
     --model-type=nemo_transducer \
     --mode=verbatim \
     ./ja-long.wav

The command uses the default CPU provider, two ASR threads, and one VAD
thread. ``--mode=verbatim`` applies to every speech segment; change it to
``--mode=intended`` for cleaner transcripts with some fillers removed. If
omitted, the mode defaults to ``verbatim``. An unsupported mode logs a warning
and falls back to ``verbatim``.

The CLI writes diagnostics, recognized segments, and timing to standard error
in execution order. To save the complete log, append ``2>output.txt`` to the
command.

The command was run once with each mode. Segment start and end times are in
seconds relative to the original recording. Expand a tab to see the complete
output, including configuration, all recognized segments, and timing.

.. tabs::

   .. tab:: verbatim

      .. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/haas-ja-v1.5-int4-ja-long-verbatim-fire-red.txt
         :language: text

   .. tab:: intended

      .. literalinclude:: /onnx/pretrained_models/offline-transducer/code-nemo/haas-ja-v1.5-int4-ja-long-intended-fire-red.txt
         :language: text

.. note::

   Each VAD run processes the recording once. The VAD CLI does not expose the
   offline CLI's ``--num-run`` option. The RTF measures one long-file run;
   timings depend on hardware, system load, and the speech segments selected
   by VAD.

Python API example
^^^^^^^^^^^^^^^^^^

The Python API selects the mode on each stream. Install ``sherpa-onnx`` and
``soundfile``, then run this from the repository root. Set ``mode`` to either
``verbatim`` or ``intended`` before decoding.

.. code-block:: bash

   pip install "sherpa-onnx>=2.0.4" soundfile

.. code-block:: python

   import sherpa_onnx
   import soundfile as sf

   d = "sherpa-onnx-nemo-haas-ja-v1.5-int4"
   recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
       encoder=f"{d}/encoder.int4.onnx",
       decoder=f"{d}/decoder.int8.onnx",
       joiner=f"{d}/joiner.int8.onnx",
       tokens=f"{d}/tokens.txt",
       model_type="nemo_transducer",
       provider="cpu",
       num_threads=2,
   )

   audio, sample_rate = sf.read(
       f"{d}/test_wavs/ja2.wav", dtype="float32", always_2d=True
   )
   for mode in ("verbatim", "intended"):
       stream = recognizer.create_stream()
       stream.set_option("mode", mode)
       stream.accept_waveform(sample_rate, audio[:, 0])
       recognizer.decode_stream(stream)
       print(mode, "->", stream.result.text)

Speech recognition from a microphone
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The microphone example uses the model's default ``verbatim`` mode. The
``sherpa-onnx-microphone-offline`` executable does not expose a ``--mode``
option; use the offline CLI above or set the stream option through an API to
select ``intended``.

.. code-block:: bash

   ./build/bin/sherpa-onnx-microphone-offline \
     --encoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/encoder.int4.onnx \
     --decoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-haas-ja-v1.5-int4/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-haas-ja-v1.5-int4/tokens.txt \
     --model-type=nemo_transducer

Speech recognition from a microphone with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This example also uses the default ``verbatim`` mode. Download Silero VAD
before running it:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

   ./build/bin/sherpa-onnx-vad-microphone-offline-asr \
     --silero-vad-model=./silero_vad.onnx \
     --encoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/encoder.int4.onnx \
     --decoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-haas-ja-v1.5-int4/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-haas-ja-v1.5-int4/tokens.txt \
     --model-type=nemo_transducer

Real-time/Streaming speech recognition from a microphone with VAD
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The simulated streaming example uses the model's default ``verbatim`` mode.

.. code-block:: bash

   ./build/bin/sherpa-onnx-vad-microphone-simulated-streaming-asr \
     --silero-vad-model=./silero_vad.onnx \
     --encoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/encoder.int4.onnx \
     --decoder=./sherpa-onnx-nemo-haas-ja-v1.5-int4/decoder.int8.onnx \
     --joiner=./sherpa-onnx-nemo-haas-ja-v1.5-int4/joiner.int8.onnx \
     --tokens=./sherpa-onnx-nemo-haas-ja-v1.5-int4/tokens.txt \
     --model-type=nemo_transducer

Output comparison
^^^^^^^^^^^^^^^^^

Both modes preserve the correction from 3 p.m. to 4 p.m. Verbatim also
transcribes the fillers ``えーと`` and ``あの``; intended omits them. The
following timings are from the local CPU run with two threads. The average
steady-state RTF is the average of runs 2 and 3; lower is faster.

.. list-table:: Haas-ja-v1.5 INT4 output and speed on ``ja2.wav``
   :header-rows: 1
   :widths: 15 20 20 45

   * - Mode
     - First-run RTF
     - Average RTF (runs 2-3)
     - Recognized text
   * - ``verbatim``
     - 0.110
     - 0.083
     - えーと、明日の会議は午後3時、いや、午後4時からです。資料は、あの、まだ送っていません。
   * - ``intended``
     - 0.085
     - 0.084
     - 明日の会議は午後3時、いや、午後4時からです。資料はまだ送っていません。

The recognizer and ONNX Runtime sessions are created before the decode timer
starts, so their initialization time is excluded from the RTF. The first timed
run includes the first WAV read, feature extraction, and inference with the
newly created session, so it can be slower while the operating system and
runtime warm up. Later runs reuse the same recognizer and benefit from cached
input data and initialized runtime state. RTF varies with hardware and system
load.
