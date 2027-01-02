.. _sherpa_onnx_speaker_diarization_stream_api:

Stream-based Speaker Diarization API (Per-Stream Options)
=========================================================

By default, ``OfflineSpeakerDiarization::Process()`` takes raw samples and reads
``min_duration_on``, ``min_duration_off``, and ``window_shift_ratio`` from the
configuration fixed when creating the diarizer.

The stream-based offline speaker diarization API lets a single
``OfflineSpeakerDiarization`` instance process multiple recordings via
independent ``OfflineStream`` objects, with optional per-recording Pyannote
settings configured through ``SetOption()`` / ``SherpaOnnxOfflineStreamSetOption()``
/ ``OfflineStream.setOption()``.

.. note::

   Stream-based offline speaker diarization was introduced in ``sherpa-onnx``
   ``v2.0.4`` (C++ core in
   `PR #4244 <https://github.com/k2-fsa/sherpa-onnx/pull/4244>`_ and
   `PR #4255 <https://github.com/k2-fsa/sherpa-onnx/pull/4255>`_, C API and
   Dart/Flutter bindings in
   `PR #4308 <https://github.com/k2-fsa/sherpa-onnx/pull/4308>`_). It is
   currently available in the C++ core (``sherpa-onnx/csrc``), C API, and
   Dart/Flutter APIs.

Supported per-stream options
----------------------------

All option values are passed as strings via ``SetOption(key, value)`` and parsed
as floats. Invalid values fall back to the corresponding default: values
accepted by float conversion that fail range checks (including ``NaN``) log an
error, whereas values rejected during float parsing (such as non-numeric
strings, overflow, or ``ERANGE`` underflow/subnormals) fall back silently for
``min_active_ratio``, ``min_duration_on``, and ``min_duration_off``, and log an
error for ``window_shift_ratio``.

.. list-table::
   :header-rows: 1

   * - Option key
     - Valid range
     - Default when unset
     - Description
   * - ``min_active_ratio``
     - ``[0, 1]``
     - ``0.2``
     - Minimum fraction of a window containing clean speech for its embedding
       to be clustered directly. Set to ``"0"`` to cluster all embeddings.
   * - ``min_duration_on``
     - ``>= 0`` (seconds)
     - ``config.min_duration_on``
     - Minimum speech segment duration in seconds; shorter segments are
       discarded.
   * - ``min_duration_off``
     - ``>= 0`` (seconds)
     - ``config.min_duration_off``
     - Minimum gap duration in seconds; shorter same-speaker silences may be
       merged.
   * - ``window_shift_ratio``
     - ``(0, 1]``
     - ``config.segmentation.pyannote.window_shift_ratio``
     - Fraction of the Pyannote segmentation model window used as step size.

Stream lifecycle and resampling
-------------------------------

1. Create an ``OfflineSpeakerDiarization`` instance once from
   ``OfflineSpeakerDiarizationConfig``.
2. Create one ``OfflineStream`` per recording via ``CreateStream()`` /
   ``SherpaOnnxOfflineSpeakerDiarizationCreateOfflineStream()`` /
   ``sd.createStream()``.
3. Optionally call ``SetOption()`` / ``SherpaOnnxOfflineStreamSetOption()`` /
   ``stream.setOption()`` for any of the Pyannote keys above.
4. Feed mono PCM samples normalized to ``[-1, 1]`` together with the input
   sample rate using ``AcceptWaveform()`` / ``SherpaOnnxAcceptWaveformOffline()``
   / ``stream.acceptWaveform()``. The offline stream resamples internally to the
   diarizer's sample rate if needed.
5. Run diarization with ``Process(stream)`` /
   ``SherpaOnnxOfflineSpeakerDiarizationProcessStream()`` (or the callback
   variants). The caller retains ownership of the stream and must destroy it
   when finished.

C API example
-------------

Using ``sherpa-onnx/c-api/c-api.h``:

.. code-block:: c

   #include <stdio.h>
   #include <string.h>

   #include "sherpa-onnx/c-api/c-api.h"

   static int32_t ProgressCallback(int32_t num_processed_chunks,
                                   int32_t num_total_chunks, void *arg) {
     (void)arg;
     float progress = 100.0f * num_processed_chunks / num_total_chunks;
     fprintf(stderr, "Progress: %.2f%%\n", progress);
     return 0;
   }

   int main(void) {
     SherpaOnnxOfflineSpeakerDiarizationConfig config;
     memset(&config, 0, sizeof(config));
     config.segmentation.pyannote.model =
         "./sherpa-onnx-pyannote-segmentation-3-0/model.onnx";
     config.embedding.model =
         "./3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx";
     config.clustering.num_clusters = 4;

     const SherpaOnnxOfflineSpeakerDiarization *sd =
         SherpaOnnxCreateOfflineSpeakerDiarization(&config);
     if (!sd) {
       fprintf(stderr, "Failed to create speaker diarizer\n");
       return -1;
     }

     const SherpaOnnxWave *wave = SherpaOnnxReadWave("./0-four-speakers-zh.wav");
     if (!wave) {
       fprintf(stderr, "Failed to read wave file\n");
       SherpaOnnxDestroyOfflineSpeakerDiarization(sd);
       return -1;
     }

     const SherpaOnnxOfflineStream *stream =
         SherpaOnnxOfflineSpeakerDiarizationCreateOfflineStream(sd);
     if (!stream) {
       fprintf(stderr, "Failed to create diarization stream\n");
       SherpaOnnxFreeWave(wave);
       SherpaOnnxDestroyOfflineSpeakerDiarization(sd);
       return -1;
     }

     SherpaOnnxOfflineStreamSetOption(stream, "min_active_ratio", "0");
     SherpaOnnxOfflineStreamSetOption(stream, "window_shift_ratio", "0.2");
     SherpaOnnxAcceptWaveformOffline(stream, wave->sample_rate, wave->samples,
                                     wave->num_samples);

     const SherpaOnnxOfflineSpeakerDiarizationResult *result =
         SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(
             sd, stream, ProgressCallback, NULL);
     if (result) {
       int32_t n = SherpaOnnxOfflineSpeakerDiarizationResultGetNumSegments(result);
       const SherpaOnnxOfflineSpeakerDiarizationSegment *segments =
           SherpaOnnxOfflineSpeakerDiarizationResultSortByStartTime(result);
       for (int32_t i = 0; i < n; ++i) {
         printf("%.3f -- %.3f speaker_%02d\n", segments[i].start,
                segments[i].end, segments[i].speaker);
       }
       SherpaOnnxOfflineSpeakerDiarizationDestroySegment(segments);
       SherpaOnnxOfflineSpeakerDiarizationDestroyResult(result);
     }

     SherpaOnnxDestroyOfflineStream(stream);
     SherpaOnnxFreeWave(wave);
     SherpaOnnxDestroyOfflineSpeakerDiarization(sd);
     return 0;
   }

See also
``SherpaOnnxOfflineSpeakerDiarizationProcessStream(sd, stream)`` (without a
progress callback) and
``SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallbackNoArg(sd, stream, callback)``
in `c-api.h <https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/c-api/c-api.h>`_.

Dart / Flutter API example
--------------------------

.. code-block:: dart

   final stream = sd.createStream();
   stream.setOption(key: 'min_active_ratio', value: '0');
   stream.setOption(key: 'min_duration_on', value: '0.2');
   stream.setOption(key: 'min_duration_off', value: '0.5');
   stream.setOption(key: 'window_shift_ratio', value: '0.2');

   stream.acceptWaveform(
     samples: waveData.samples,
     sampleRate: waveData.sampleRate,
   );

   final segments = sd.processStream(stream: stream);
   // Or with progress updates:
   // final segments = sd.processStreamWithCallback(
   //   stream: stream,
   //   callback: (int numProcessedChunks, int numTotalChunks) {
   //     return 0;
   //   },
   // );

   stream.free();

For the complete runnable Dart example, see
`speaker-diarization.dart <https://github.com/k2-fsa/sherpa-onnx/blob/master/dart-api-examples/speaker-diarization/bin/speaker-diarization.dart>`_.

API summary
-----------

.. list-table::
   :header-rows: 1

   * - Operation
     - C API
     - C++ core (``sherpa_onnx``)
     - Dart / Flutter
   * - Create stream
     - ``SherpaOnnxOfflineSpeakerDiarizationCreateOfflineStream(sd)``
     - ``sd.CreateStream()``
     - ``sd.createStream()``
   * - Set option
     - ``SherpaOnnxOfflineStreamSetOption(stream, key, val)``
     - ``stream->SetOption(key, val)``
     - ``stream.setOption(key: key, value: val)``
   * - Feed samples
     - ``SherpaOnnxAcceptWaveformOffline(stream, sr, samples, n)``
     - ``stream->AcceptWaveform(sr, samples, n)``
     - ``stream.acceptWaveform(samples: s, sampleRate: sr)``
   * - Process stream
     - ``SherpaOnnxOfflineSpeakerDiarizationProcessStream(sd, stream)``
     - ``sd.Process(stream.get())``
     - ``sd.processStream(stream: stream)``
   * - Process with callback
     - ``SherpaOnnxOfflineSpeakerDiarizationProcessStreamWithCallback(...)``
     - ``sd.Process(stream.get(), cb, arg)``
     - ``sd.processStreamWithCallback(stream: stream, callback: cb)``
   * - Destroy stream
     - ``SherpaOnnxDestroyOfflineStream(stream)``
     - ``std::unique_ptr`` RAII
     - ``stream.free()``

Source files:

- `sherpa-onnx/c-api/c-api.h <https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/c-api/c-api.h>`_
- `sherpa-onnx/csrc/offline-speaker-diarization.h <https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/offline-speaker-diarization.h>`_
- `flutter/sherpa_onnx/lib/src/offline_speaker_diarization.dart <https://github.com/k2-fsa/sherpa-onnx/blob/master/flutter/sherpa_onnx/lib/src/offline_speaker_diarization.dart>`_
