.. _sherpa_onnx_vad_stream_api:

Stream-based VAD API (Sharable Detector)
========================================

Previously, ``VoiceActivityDetector`` kept its recurrent state inside the
detector instance, so every concurrent audio input required its own detector
and its own loaded ONNX model.

The stream-based VAD API lets a single ``VoiceActivityDetector`` share its
loaded model (`silero-vad`_, `ten-vad`_, or `FireRedVAD`_) across multiple
independent ``OnlineStream`` instances. Each stream holds its own audio buffer,
resampler, recurrent VAD state, and completed speech segment queue.

.. note::

   The stream-based VAD APIs were added on `sherpa-onnx`_ ``master`` after
   ``v2.0.4``
   (`PR #4256 <https://github.com/k2-fsa/sherpa-onnx/pull/4256>`_,
   `PR #4457 <https://github.com/k2-fsa/sherpa-onnx/pull/4457>`_, and
   `PR #4465 <https://github.com/k2-fsa/sherpa-onnx/pull/4465>`_).

Sample rate and automatic resampling
------------------------------------

- The VAD model's internal sample rate is read from the ONNX model metadata
  and defaults to ``16000`` Hz when the metadata does not include a
  ``sample_rate`` entry.
- ``VadModelConfig.sample_rate`` is deprecated and ignored. Query the loaded
  model's sample rate instead:

  - Python: ``vad.sample_rate``
  - C++ (``sherpa_onnx::cxx``): ``vad.SampleRate()``
  - C: ``SherpaOnnxVoiceActivityDetectorSampleRate(vad)``

- Pass the input audio's actual sample rate when feeding samples to a VAD
  stream (``stream.accept_waveform(input_sample_rate, samples)`` /
  ``stream.AcceptWaveform(input_sample_rate, samples, n)`` /
  ``SherpaOnnxOnlineStreamAcceptWaveform(stream, input_sample_rate, samples, n)``).
  The stream accepts arbitrary chunk sizes and resamples internally to the
  model sample rate when needed. Keep a fixed input sample rate for a given
  stream: changing the input sample rate after a resampler has been created
  terminates the process. To reuse a stream at a different input rate, flush
  and drain its segments and then call ``reset(stream)`` (or create a new
  stream).
- Returned ``SpeechSegment`` samples and ``start`` sample indices always use
  the **VAD model sample rate**, not the input sample rate.

Stream lifecycle, flushing, and concurrency
-------------------------------------------

1. Create one ``VoiceActivityDetector`` from ``VadModelConfig`` and
   ``buffer_size_in_seconds``.
2. Create one stream per audio input with ``create_stream()`` /
   ``CreateStream()`` / ``SherpaOnnxVoiceActivityDetectorCreateStream()``.
   A stream must only be used with the detector that created it.
3. Feed chunks of float32 samples in ``[-1, 1]`` with their input sample rate.
4. Process ready model windows in a loop with ``is_ready(stream)`` and
   ``process(stream)``, and drain completed segments with ``empty(stream)``,
   ``front_of(stream)`` (C++ ``Front(&stream)`` / C
   ``SherpaOnnxVoiceActivityDetectorFrontWithStream()``), and ``pop(stream)``.
5. At end of input, call ``flush(stream)`` and drain the segment queue again.
   ``flush(stream)`` marks input finished, releases the resampler tail,
   processes remaining windows, and finalizes any ongoing speech segment
   (calling ``input_finished()`` separately is not required). Note that
   ``flush(stream)`` can queue a final segment even when ``is_ready(stream)``
   is false.
6. After ``flush(stream)``, further audio fed to that stream is ignored with a
   warning until ``reset(stream)`` is called.

**Concurrency:** Different streams belonging to the same detector may be
processed from different threads; model inference is serialized internally by
the detector. Operations on the same stream (such as reading, popping, or
resetting segments) must be synchronized by the caller.

**Empty-queue behavior:**

- **C API:** ``SherpaOnnxVoiceActivityDetectorFrontWithStream()`` returns
  ``NULL`` (and logs a warning) when the queue is empty;
  ``SherpaOnnxVoiceActivityDetectorCurrentSegmentWithStream()`` returns
  ``NULL`` quietly when no speech is active, and
  ``SherpaOnnxVoiceActivityDetectorPopWithStream()`` is a no-op on an empty
  queue. Free every non-``NULL`` segment with
  ``SherpaOnnxDestroySpeechSegment()``, destroy every stream with
  ``SherpaOnnxDestroyOnlineStream()`` before destroying the detector, and free
  the detector with ``SherpaOnnxDestroyVoiceActivityDetector()``.
- **C++ wrapper:** ``sherpa_onnx::cxx::VoiceActivityDetector::Front(&stream)``
  and ``CurrentSegment(&stream)`` return a ``SpeechSegment`` with empty
  ``samples`` (``start == 0``). ``Pop(&stream)`` is a no-op on an empty queue.
- **Python:** ``front_of(stream)`` and ``current_segment_of(stream)`` return
  owned copies that survive queue changes, with ``start == -1`` and empty
  ``samples`` when unavailable. ``pop(stream)`` is a no-op on an empty queue.

Python API example
------------------

The example below feeds arbitrary chunks at any input sample rate, drives
ready VAD windows incrementally, flushes at end of input, and writes the
concatenated speech segments at ``vad.sample_rate``. To process multiple audio
inputs with one model, call ``vad.create_stream()`` once per input.

.. code-block:: python

   import numpy as np
   import sherpa_onnx
   import soundfile as sf

   config = sherpa_onnx.VadModelConfig()
   config.silero_vad.model = "./silero_vad.onnx"
   config.silero_vad.threshold = 0.5
   config.silero_vad.min_silence_duration = 0.25
   config.silero_vad.min_speech_duration = 0.25
   config.silero_vad.max_speech_duration = 5.0

   vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)
   stream = vad.create_stream()

   samples, input_sample_rate = sf.read("./input.wav", always_2d=True, dtype="float32")
   samples = np.ascontiguousarray(samples[:, 0])

   chunk_size = int(0.1 * input_sample_rate)  # 100 ms chunks
   speech_samples = []
   for offset in range(0, len(samples), chunk_size):
       stream.accept_waveform(input_sample_rate, samples[offset : offset + chunk_size])
       while vad.is_ready(stream):
           vad.process(stream)
           while not vad.empty(stream):
               segment = vad.front_of(stream)
               vad.pop(stream)
               speech_samples.extend(segment.samples)

   vad.flush(stream)
   while not vad.empty(stream):
       segment = vad.front_of(stream)
       vad.pop(stream)
       speech_samples.extend(segment.samples)

   # Speech segment samples use the VAD model sample rate, not input_sample_rate.
   sf.write(
       "./output.wav",
       np.array(speech_samples, dtype=np.float32),
       samplerate=vad.sample_rate,
   )

C++ API example
---------------

Using ``sherpa-onnx/c-api/cxx-api.h`` (``sherpa_onnx::cxx``):

.. code-block:: cpp

   #include <algorithm>
   #include <cstdint>
   #include <cstdio>

   #include "sherpa-onnx/c-api/cxx-api.h"

   int32_t main() {
     using namespace sherpa_onnx::cxx;

     VadModelConfig config;
     config.silero_vad.model = "./silero_vad.onnx";
     config.silero_vad.threshold = 0.3f;
     config.silero_vad.min_silence_duration = 0.5f;
     config.silero_vad.min_speech_duration = 0.25f;
     config.silero_vad.max_speech_duration = 20.0f;
     config.silero_vad.window_size = 512;

     VoiceActivityDetector vad = VoiceActivityDetector::Create(config, 20.0f);
     if (!vad.Get()) {
       return -1;
     }
     OnlineStream vad_stream = vad.CreateStream();
     if (!vad_stream.Get()) {
       return -1;
     }
     const int32_t model_sample_rate = vad.SampleRate();

     Wave wave = ReadWave("./lei-jun-test.wav");
     if (wave.samples.empty()) {
       return -1;
     }
     const int32_t chunk_size =
         std::max<int32_t>(1, static_cast<int32_t>(wave.sample_rate * 0.1f));

     size_t i = 0;
     bool is_eof = false;
     while (!is_eof) {
       if (i < wave.samples.size()) {
         int32_t n = std::min<size_t>(chunk_size, wave.samples.size() - i);
         vad_stream.AcceptWaveform(wave.sample_rate, wave.samples.data() + i, n);
         i += n;
       } else {
         vad.Flush(&vad_stream);
         is_eof = true;
       }

       while (vad.IsReady(&vad_stream) || !vad.IsEmpty(&vad_stream)) {
         if (vad.IsReady(&vad_stream)) {
           vad.Process(&vad_stream);
         }
         while (!vad.IsEmpty(&vad_stream)) {
           SpeechSegment segment = vad.Front(&vad_stream);
           vad.Pop(&vad_stream);
           double start_s = segment.start / static_cast<double>(model_sample_rate);
           double end_s =
               start_s +
               segment.samples.size() / static_cast<double>(model_sample_rate);
           std::printf("%.3f -- %.3f\n", start_s, end_s);
         }
       }
     }

     return 0;
   }

C API example
-------------

Using ``sherpa-onnx/c-api/c-api.h``:

.. code-block:: c

   #include <stdint.h>
   #include <stdio.h>
   #include <string.h>

   #include "sherpa-onnx/c-api/c-api.h"

   int32_t main(void) {
     const SherpaOnnxWave *wave = SherpaOnnxReadWave("./lei-jun-test.wav");
     if (!wave) {
       return -1;
     }

     SherpaOnnxVadModelConfig config;
     memset(&config, 0, sizeof(config));
     config.silero_vad.model = "./silero_vad.onnx";
     config.silero_vad.threshold = 0.25f;
     config.silero_vad.min_silence_duration = 0.5f;
     config.silero_vad.min_speech_duration = 0.5f;
     config.silero_vad.max_speech_duration = 10.0f;
     config.silero_vad.window_size = 512;
     config.num_threads = 1;

     const SherpaOnnxVoiceActivityDetector *vad =
         SherpaOnnxCreateVoiceActivityDetector(&config, 30.0f);
     if (!vad) {
       SherpaOnnxFreeWave(wave);
       return -1;
     }
     const SherpaOnnxOnlineStream *stream =
         SherpaOnnxVoiceActivityDetectorCreateStream(vad);
     if (!stream) {
       SherpaOnnxDestroyVoiceActivityDetector(vad);
       SherpaOnnxFreeWave(wave);
       return -1;
     }
     int32_t model_sample_rate = SherpaOnnxVoiceActivityDetectorSampleRate(vad);

     SherpaOnnxOnlineStreamAcceptWaveform(
         stream, wave->sample_rate, wave->samples, wave->num_samples);
     while (SherpaOnnxVoiceActivityDetectorIsReady(vad, stream)) {
       SherpaOnnxVoiceActivityDetectorProcess(vad, stream);
     }
     while (!SherpaOnnxVoiceActivityDetectorEmptyWithStream(vad, stream)) {
       const SherpaOnnxSpeechSegment *segment =
           SherpaOnnxVoiceActivityDetectorFrontWithStream(vad, stream);
       if (segment) {
         double start_s = (double)segment->start / model_sample_rate;
         double end_s = start_s + (double)segment->n / model_sample_rate;
         printf("%.3f -- %.3f\n", start_s, end_s);
         SherpaOnnxDestroySpeechSegment(segment);
       }
       SherpaOnnxVoiceActivityDetectorPopWithStream(vad, stream);
     }

     SherpaOnnxVoiceActivityDetectorFlushWithStream(vad, stream);
     while (!SherpaOnnxVoiceActivityDetectorEmptyWithStream(vad, stream)) {
       const SherpaOnnxSpeechSegment *segment =
           SherpaOnnxVoiceActivityDetectorFrontWithStream(vad, stream);
       if (segment) {
         double start_s = (double)segment->start / model_sample_rate;
         double end_s = start_s + (double)segment->n / model_sample_rate;
         printf("%.3f -- %.3f\n", start_s, end_s);
         SherpaOnnxDestroySpeechSegment(segment);
       }
       SherpaOnnxVoiceActivityDetectorPopWithStream(vad, stream);
     }

     SherpaOnnxDestroyOnlineStream(stream);
     SherpaOnnxDestroyVoiceActivityDetector(vad);
     SherpaOnnxFreeWave(wave);
     return 0;
   }

Stream-scoped VAD API reference
-------------------------------

The legacy single-stream detector-owned methods are deprecated in the C
(``c-api.h``) and C++ wrapper (``cxx-api.h``, ``sherpa_onnx::cxx``) APIs and
retained for compatibility. Use the stream-scoped methods below:

.. list-table:: Stream-scoped VAD API reference
   :header-rows: 1

   * - Operation
     - Python (stream-scoped)
     - C++ ``sherpa_onnx::cxx``
     - C API
   * - Create stream
     - ``vad.create_stream()``
     - ``vad.CreateStream()``
     - ``SherpaOnnxVoiceActivityDetectorCreateStream(vad)``
   * - Model sample rate
     - ``vad.sample_rate``
     - ``vad.SampleRate()``
     - ``SherpaOnnxVoiceActivityDetectorSampleRate(vad)``
   * - Feed audio
     - ``stream.accept_waveform(sr, samples)``
     - ``stream.AcceptWaveform(sr, samples, n)``
     - ``SherpaOnnxOnlineStreamAcceptWaveform(stream, sr, samples, n)``
   * - Check ready / run window
     - ``vad.is_ready(stream)`` / ``vad.process(stream)``
     - ``vad.IsReady(&stream)`` / ``vad.Process(&stream)``
     - ``SherpaOnnxVoiceActivityDetectorIsReady(vad, stream)`` / ``SherpaOnnxVoiceActivityDetectorProcess(vad, stream)``
   * - Check empty queue
     - ``vad.empty(stream)``
     - ``vad.IsEmpty(&stream)``
     - ``SherpaOnnxVoiceActivityDetectorEmptyWithStream(vad, stream)``
   * - Speech active
     - ``vad.is_speech_detected(stream)``
     - ``vad.IsDetected(&stream)``
     - ``SherpaOnnxVoiceActivityDetectorDetectedWithStream(vad, stream)``
   * - Read front segment
     - ``vad.front_of(stream)``
     - ``vad.Front(&stream)``
     - ``SherpaOnnxVoiceActivityDetectorFrontWithStream(vad, stream)``
   * - Read ongoing segment
     - ``vad.current_segment_of(stream)``
     - ``vad.CurrentSegment(&stream)``
     - ``SherpaOnnxVoiceActivityDetectorCurrentSegmentWithStream(vad, stream)``
   * - Pop / clear queue
     - ``vad.pop(stream)`` / ``vad.clear(stream)``
     - ``vad.Pop(&stream)`` / ``vad.Clear(&stream)``
     - ``SherpaOnnxVoiceActivityDetectorPopWithStream(vad, stream)`` / ``SherpaOnnxVoiceActivityDetectorClearWithStream(vad, stream)``
   * - Flush / reset stream
     - ``vad.flush(stream)`` / ``vad.reset(stream)``
     - ``vad.Flush(&stream)`` / ``vad.Reset(&stream)``
     - ``SherpaOnnxVoiceActivityDetectorFlushWithStream(vad, stream)`` / ``SherpaOnnxVoiceActivityDetectorResetWithStream(vad, stream)``

Reference examples
------------------

.. list-table::
   :header-rows: 1

   * - Language
     - Example
     - Description
   * - Python
     - `vad-remove-non-speech-segments-from-file.py <https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/vad-remove-non-speech-segments-from-file.py>`_
     - Remove silence from a wave file using ``vad.create_stream()`` and ``vad.flush(stream)``
   * - Python
     - `vad-remove-non-speech-segments.py <https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/vad-remove-non-speech-segments.py>`_
     - Incremental microphone VAD using ``is_ready(stream)`` and ``process(stream)``
   * - Python
     - `vad-with-non-streaming-asr.py <https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/vad-with-non-streaming-asr.py>`_
     - Real-time microphone VAD combined with non-streaming ASR
   * - C++
     - `vad-cxx-api.cc <https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/vad-cxx-api.cc>`_
     - Remove silence from a wave file with Silero VAD or Ten VAD
   * - C++
     - `vad-sense-voice-cxx-api.cc <https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/vad-sense-voice-cxx-api.cc>`_
     - Stream-based VAD combined with SenseVoice non-streaming ASR
   * - C
     - `vad-sense-voice-c-api.c <https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/vad-sense-voice-c-api.c>`_
     - Stream-based C API VAD with SenseVoice ASR
   * - C
     - `vad-moonshine-c-api.c <https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/vad-moonshine-c-api.c>`_
     - Stream-based C API VAD with Moonshine ASR
   * - C
     - `vad-whisper-c-api.c <https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/vad-whisper-c-api.c>`_
     - Stream-based C API VAD with Whisper ASR
