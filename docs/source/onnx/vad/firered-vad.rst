.. _sherpa_onnx_firered_vad:

FireRedVAD
==========

`FireRedVAD`_ is a streaming voice activity detection model based on a DFSMN
network, released under the
`Apache License 2.0 <https://github.com/FireRedTeam/FireRedVAD/blob/main/LICENSE>`_.

.. note::

   `FireRedVAD`_ support was added on `sherpa-onnx`_ ``master`` after
   ``v2.0.4``
   (`PR #4467 <https://github.com/k2-fsa/sherpa-onnx/pull/4467>`_,
   `PR #4476 <https://github.com/k2-fsa/sherpa-onnx/pull/4476>`_, and
   `PR #4480 <https://github.com/k2-fsa/sherpa-onnx/pull/4480>`_).

Download model files
--------------------

The exported ONNX models embed custom metadata required by `sherpa-onnx`_
(``model_type=fire-red-vad``, ``sample_rate=16000``, ``frame_length=400``,
``frame_shift=160``, ``normalize_samples=0``, cache dimensions, and CMVN
``neg_mean`` / ``inv_stddev`` vectors). Please download the pre-exported files
from the table below:

.. list-table::
   :header-rows: 1

   * - Model
     - Size
     - Download URL
   * - ``fire_red_vad.onnx`` (fp32)
     - 2.2 MB
     - `Download <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx>`__
   * - ``fire_red_vad.int8.onnx`` (dynamic int8 weights)
     - 662 KB
     - `Download <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.int8.onnx>`__

To export a model from upstream checkpoints yourself, see the export scripts in
`scripts/fire-red-vad <https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/fire-red-vad>`_.

Input audio and resampling
--------------------------

- The FireRedVAD model runs internally at ``16000`` Hz with a 25 ms window
  (400 samples), 10 ms frame shift (160 samples), and 80-bin Kaldi fbank
  features.
- Callers pass standard float32 samples normalized to ``[-1, 1]`` at the audio's
  actual sample rate into a VAD stream. `sherpa-onnx`_ resamples to
  ``vad.sample_rate`` (16 kHz) when needed and scales samples internally before
  computing fbank features.
- Returned speech segments contain normalized ``[-1, 1]`` float32 samples at
  ``vad.sample_rate``, ready to pass directly into ASR recognizers.

Configuration options
---------------------

Configure only one VAD model family in ``VadModelConfig`` (``silero_vad.model``,
``ten_vad.model``, or ``fire_red_vad.model``). Unlike `silero-vad`_ and
`ten-vad`_, ``FireRedVadModelConfig`` does not expose a ``window_size`` field
because the frame window and shift are read from the ONNX model metadata.

.. list-table::
   :header-rows: 1

   * - Field
     - CLI flag
     - Default
     - Description
   * - ``model``
     - ``--fire-red-vad-model``
     - ``""``
     - Path to ``fire_red_vad.onnx`` or ``fire_red_vad.int8.onnx`` (required).
   * - ``threshold``
     - ``--fire-red-vad-threshold``
     - ``0.5``
     - Speech probability threshold in ``[0.01, 1.0)``. Higher values require stronger speech evidence.
   * - ``min_silence_duration``
     - ``--fire-red-vad-min-silence-duration``
     - ``0.25``
     - Minimum silence duration in seconds (``> 0``) required to close a speech segment.
   * - ``min_speech_duration``
     - ``--fire-red-vad-min-speech-duration``
     - ``0.25``
     - Minimum speech duration in seconds (``> 0``) required to keep a speech segment.
   * - ``max_speech_duration``
     - ``--fire-red-vad-max-speech-duration``
     - ``20.0``
     - Maximum segment duration in seconds (``> 0``). Once exceeded, the threshold is raised to ``0.9`` until the segment closes.

Command-line usage
------------------

All VAD CLI binaries (such as ``sherpa-onnx-vad`` and
``sherpa-onnx-vad-with-offline-asr``) accept the ``--fire-red-vad-*`` flags:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/fire_red_vad.onnx
   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav

   sherpa-onnx-vad \
     --fire-red-vad-model=./fire_red_vad.onnx \
     --fire-red-vad-threshold=0.5 \
     --fire-red-vad-min-silence-duration=0.25 \
     --fire-red-vad-min-speech-duration=0.25 \
     ./lei-jun-test.wav \
     ./lei-jun-test-no-silence.wav

Python API example
------------------

Configure ``vad_config.fire_red_vad`` and feed audio through the stream-based
VAD API (see :ref:`sherpa_onnx_vad_stream_api`):

.. code-block:: python

   import numpy as np
   import sherpa_onnx
   import soundfile as sf

   samples, sample_rate = sf.read("./lei-jun-test.wav", dtype="float32", always_2d=True)
   samples = np.ascontiguousarray(samples[:, 0])

   vad_config = sherpa_onnx.VadModelConfig()
   vad_config.fire_red_vad.model = "./fire_red_vad.onnx"
   vad_config.fire_red_vad.threshold = 0.5
   vad_config.fire_red_vad.min_speech_duration = 0.25
   vad_config.fire_red_vad.min_silence_duration = 0.25
   vad_config.fire_red_vad.max_speech_duration = 20.0

   vad = sherpa_onnx.VoiceActivityDetector(vad_config)
   stream = vad.create_stream()

   chunk_size = max(1, int(sample_rate * 0.1))
   for offset in range(0, len(samples), chunk_size):
       stream.accept_waveform(sample_rate, samples[offset : offset + chunk_size])
       while vad.is_ready(stream):
           vad.process(stream)
           while not vad.empty(stream):
               segment = vad.front_of(stream)
               vad.pop(stream)
               start = segment.start / vad.sample_rate
               end = start + len(segment.samples) / vad.sample_rate
               print(f"{start:.3f} -- {end:.3f}")

   vad.flush(stream)
   while not vad.empty(stream):
       segment = vad.front_of(stream)
       vad.pop(stream)
       start = segment.start / vad.sample_rate
       end = start + len(segment.samples) / vad.sample_rate
       print(f"{start:.3f} -- {end:.3f}")

See also the end-to-end Python example combining `FireRedVAD`_ with
:ref:`onnx-sense-voice`:

- `fire-red-vad-with-sense-voice.py <https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/fire-red-vad-with-sense-voice.py>`_

C++ API example
---------------

.. code-block:: cpp

   #include <cstdio>

   #include "sherpa-onnx/c-api/cxx-api.h"

   int main() {
     using namespace sherpa_onnx::cxx;

     VadModelConfig config;
     config.fire_red_vad.model = "./fire_red_vad.onnx";
     config.fire_red_vad.threshold = 0.5f;
     config.fire_red_vad.min_silence_duration = 0.25f;
     config.fire_red_vad.min_speech_duration = 0.25f;
     config.fire_red_vad.max_speech_duration = 20.0f;
     config.num_threads = 1;

     VoiceActivityDetector vad = VoiceActivityDetector::Create(config, 30.0f);
     if (!vad.Get()) {
       std::fprintf(stderr, "Failed to create VoiceActivityDetector\n");
       return -1;
     }

     Wave wave = ReadWave("./lei-jun-test.wav");
     if (wave.samples.empty()) {
       std::fprintf(stderr, "Failed to read wave\n");
       return -1;
     }

     OnlineStream stream = vad.CreateStream();
     stream.AcceptWaveform(wave.sample_rate, wave.samples.data(),
                           static_cast<int32_t>(wave.samples.size()));
     vad.Flush(&stream);

     int32_t sr = vad.SampleRate();
     while (!vad.IsEmpty(&stream)) {
       SpeechSegment seg = vad.Front(&stream);
       vad.Pop(&stream);
       double start = seg.start / static_cast<double>(sr);
       double end = start + seg.samples.size() / static_cast<double>(sr);
       std::printf("%.3f -- %.3f\n", start, end);
     }
     return 0;
   }

The C++ file-based and simulated-streaming VAD examples check model files in the
order ``silero_vad.onnx``, then ``ten-vad.onnx``, then ``fire_red_vad.onnx`` in
the working directory. Remove or move any competing ``silero_vad.onnx`` or
``ten-vad.onnx`` files out of the working directory if you want ``FireRedVAD``
to be selected:

.. list-table::
   :header-rows: 1

   * - Filename
     - Comment
   * - `vad-cxx-api.cc <https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/vad-cxx-api.cc>`_
     - Remove non-speech segments from a wave file
   * - `vad-sense-voice-cxx-api.cc <https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/vad-sense-voice-cxx-api.cc>`_
     - `FireRedVAD`_ with :ref:`onnx-sense-voice` for long-file ASR

C API example
-------------

.. code-block:: c

   #include <stdio.h>
   #include <string.h>

   #include "sherpa-onnx/c-api/c-api.h"

   int main(void) {
     SherpaOnnxVadModelConfig config;
     memset(&config, 0, sizeof(config));
     config.fire_red_vad.model = "./fire_red_vad.onnx";
     config.fire_red_vad.threshold = 0.5f;
     config.fire_red_vad.min_silence_duration = 0.25f;
     config.fire_red_vad.min_speech_duration = 0.25f;
     config.fire_red_vad.max_speech_duration = 20.0f;
     config.num_threads = 1;

     const SherpaOnnxVoiceActivityDetector *vad =
         SherpaOnnxCreateVoiceActivityDetector(&config, 30.0f);
     if (!vad) {
       fprintf(stderr, "Failed to create VoiceActivityDetector\n");
       return -1;
     }

     const SherpaOnnxWave *wave = SherpaOnnxReadWave("./lei-jun-test.wav");
     if (!wave) {
       fprintf(stderr, "Failed to read wave\n");
       SherpaOnnxDestroyVoiceActivityDetector(vad);
       return -1;
     }

     const SherpaOnnxOnlineStream *stream =
         SherpaOnnxVoiceActivityDetectorCreateStream(vad);
     if (!stream) {
       fprintf(stderr, "Failed to create VAD stream\n");
       SherpaOnnxFreeWave(wave);
       SherpaOnnxDestroyVoiceActivityDetector(vad);
       return -1;
     }

     SherpaOnnxOnlineStreamAcceptWaveform(stream, wave->sample_rate,
                                          wave->samples, wave->num_samples);
     SherpaOnnxVoiceActivityDetectorFlushWithStream(vad, stream);

     int32_t sr = SherpaOnnxVoiceActivityDetectorSampleRate(vad);
     while (!SherpaOnnxVoiceActivityDetectorEmptyWithStream(vad, stream)) {
       const SherpaOnnxSpeechSegment *seg =
           SherpaOnnxVoiceActivityDetectorFrontWithStream(vad, stream);
       if (seg) {
         double start = (double)seg->start / (double)sr;
         double end = start + (double)seg->n / (double)sr;
         printf("%.3f -- %.3f\n", start, end);
         SherpaOnnxDestroySpeechSegment(seg);
       }
       SherpaOnnxVoiceActivityDetectorPopWithStream(vad, stream);
     }

     SherpaOnnxDestroyOnlineStream(stream);
     SherpaOnnxFreeWave(wave);
     SherpaOnnxDestroyVoiceActivityDetector(vad);
     return 0;
   }

The C API examples below use the same precedence (``silero_vad.onnx``, then
``ten-vad.onnx``, then ``fire_red_vad.onnx``), so remove or move any competing
``silero_vad.onnx`` or ``ten-vad.onnx`` files out of the working directory
before running them:

.. list-table::
   :header-rows: 1

   * - Filename
     - Comment
   * - `vad-moonshine-c-api.c <https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/vad-moonshine-c-api.c>`_
     - `FireRedVAD`_ with `moonshine`_ for speech recognition on a long file
   * - `vad-sense-voice-c-api.c <https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/vad-sense-voice-c-api.c>`_
     - `FireRedVAD`_ with :ref:`onnx-sense-voice` for speech recognition on a long file
   * - `vad-whisper-c-api.c <https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/vad-whisper-c-api.c>`_
     - `FireRedVAD`_ with :ref:`onnx-whisper` for speech recognition on a long file
