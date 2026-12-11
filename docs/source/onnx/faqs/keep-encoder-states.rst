.. _sherpa-onnx-keep-encoder-states:

How do I keep encoder states after an endpoint in streaming ASR?
=================================================================

By default, calling ``OnlineRecognizer::Reset()`` at an endpoint restores
initial encoder states for streaming CTC models (except T-one CTC) and
streaming NeMo transducer models. When decoding continuous speech across
endpoints, resetting the encoder discards acoustic context from before the pause
and can degrade recognition at the start of the next segment.

To preserve encoder states across ``Reset()`` for a specific stream, set the
per-stream option ``keep_encoder_states`` to ``"1"``. This option was added in
`sherpa-onnx`_ ``v2.0.4``
(`sherpa-onnx PR #4305 <https://github.com/k2-fsa/sherpa-onnx/pull/4305>`_,
closing `issue #4291 <https://github.com/k2-fsa/sherpa-onnx/issues/4291>`_).

Option behavior
---------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - ``keep_encoder_states``
     - Behavior on ``Reset()``
   * - ``"0"`` or unset (default)
     - Resets encoder states to the model's initial states for streaming CTC
       models (except T-one CTC) and streaming NeMo transducer models.
   * - ``"1"`` (any non-zero ``int32_t``)
     - Keeps existing encoder states across ``Reset()``. The decoding result is
       still cleared, and for NeMo transducer models the decoder states are
       always reset. Values ``"0"`` and ``"1"`` are recommended.

Model support and notes
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Model family / backend
     - ``keep_encoder_states`` behavior
   * - Streaming CTC (e.g., NeMo CTC, Zipformer CTC, WeNet CTC)
     - Supported: ``"1"`` skips ``SetStates(model_->GetInitStates())`` in
       `online-recognizer-ctc-impl.h <https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/online-recognizer-ctc-impl.h>`_.
   * - T-one CTC
     - Encoder states are always kept across ``Reset()`` regardless of
       ``keep_encoder_states``.
   * - Streaming NeMo transducer
     - Supported for encoder states in
       `online-recognizer-transducer-nemo-impl.h <https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/online-recognizer-transducer-nemo-impl.h>`_.
       Decoder states and output cache are still reset at each endpoint.
   * - RKNN / QNN / other streaming models
     - Not supported on RKNN or QNN backends, and not used by non-NeMo
       transducer or Paraformer implementations.

.. note::

   - ``keep_encoder_states`` is parsed as a signed 32-bit base-10 integer
     (``int32_t``) via ``OnlineStream::GetOptionInt("keep_encoder_states", 0)``.
     Use ``"1"`` or ``"0"``; non-integer strings such as ``"true"`` or values
     outside the ``int32_t`` range fall back to ``0``.
   - Stream options survive ``Reset()``, so setting ``keep_encoder_states``
     once after creating the stream applies across subsequent endpoints.

Usage examples
--------------

Python
^^^^^^

.. code-block:: python

   import numpy as np
   import sherpa_onnx

   recognizer = sherpa_onnx.OnlineRecognizer.from_nemo_ctc(
       tokens="tokens.txt",
       model="model.onnx",
       enable_endpoint_detection=True,
   )

   stream = recognizer.create_stream()
   stream.set_option("keep_encoder_states", "1")

   segments = []
   for chunk in audio_chunks:
       stream.accept_waveform(sample_rate, chunk)
       while recognizer.is_ready(stream):
           recognizer.decode_stream(stream)
       if recognizer.is_endpoint(stream):
           text = recognizer.get_result(stream)
           if text:
               segments.append(text)
           recognizer.reset(stream)

   tail_paddings = np.zeros(int(0.66 * sample_rate), dtype=np.float32)
   stream.accept_waveform(sample_rate, tail_paddings)
   stream.input_finished()
   while recognizer.is_ready(stream):
       recognizer.decode_stream(stream)
   tail = recognizer.get_result(stream)
   if tail:
       segments.append(tail)

C++ (``sherpa_onnx::cxx``)
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: cpp

   #include <cstdint>
   #include <iostream>
   #include <string>
   #include <vector>

   #include "sherpa-onnx/c-api/cxx-api.h"

   sherpa_onnx::cxx::OnlineStream CreateStreamKeepingEncoderStates(
       const sherpa_onnx::cxx::OnlineRecognizer &recognizer) {
     sherpa_onnx::cxx::OnlineStream stream = recognizer.CreateStream();
     if (stream.Get()) {
       stream.SetOption("keep_encoder_states", "1");
     }
     return stream;
   }

   void ProcessChunk(const sherpa_onnx::cxx::OnlineRecognizer &recognizer,
                     sherpa_onnx::cxx::OnlineStream *stream,
                     int32_t sample_rate,
                     const std::vector<float> &chunk) {
     stream->AcceptWaveform(sample_rate, chunk.data(),
                            static_cast<int32_t>(chunk.size()));
     while (recognizer.IsReady(stream)) {
       recognizer.Decode(stream);
     }
     if (recognizer.IsEndpoint(stream)) {
       sherpa_onnx::cxx::OnlineRecognizerResult result =
           recognizer.GetResult(stream);
       if (!result.text.empty()) {
         std::cout << result.text << "\n";
       }
       recognizer.Reset(stream);
     }
   }

   void FinishStream(const sherpa_onnx::cxx::OnlineRecognizer &recognizer,
                     sherpa_onnx::cxx::OnlineStream *stream,
                     int32_t sample_rate) {
     std::vector<float> tail_paddings(sample_rate > 0 ? sample_rate : 16000,
                                      0.0f);
     stream->AcceptWaveform(sample_rate, tail_paddings.data(),
                            static_cast<int32_t>(tail_paddings.size()));
     stream->InputFinished();
     while (recognizer.IsReady(stream)) {
       recognizer.Decode(stream);
     }
     sherpa_onnx::cxx::OnlineRecognizerResult result =
         recognizer.GetResult(stream);
     if (!result.text.empty()) {
       std::cout << result.text << "\n";
     }
   }

   void RunRecognition(const sherpa_onnx::cxx::OnlineRecognizer &recognizer,
                       int32_t sample_rate,
                       const std::vector<std::vector<float>> &audio_chunks) {
     sherpa_onnx::cxx::OnlineStream stream =
         CreateStreamKeepingEncoderStates(recognizer);
     if (!stream.Get()) {
       return;
     }
     for (const auto &chunk : audio_chunks) {
       ProcessChunk(recognizer, &stream, sample_rate, chunk);
     }
     FinishStream(recognizer, &stream, sample_rate);
   }

C
^

.. code-block:: c

   #include <stdint.h>
   #include <stdio.h>
   #include <stdlib.h>

   #include "sherpa-onnx/c-api/c-api.h"

   const SherpaOnnxOnlineStream *CreateStreamKeepingEncoderStates(
       const SherpaOnnxOnlineRecognizer *recognizer) {
     const SherpaOnnxOnlineStream *stream =
         SherpaOnnxCreateOnlineStream(recognizer);
     if (!stream) {
       return NULL;
     }
     SherpaOnnxOnlineStreamSetOption(stream, "keep_encoder_states", "1");
     return stream;
   }

   void ProcessChunk(const SherpaOnnxOnlineRecognizer *recognizer,
                     const SherpaOnnxOnlineStream *stream,
                     int32_t sample_rate, const float *samples,
                     int32_t num_samples) {
     SherpaOnnxOnlineStreamAcceptWaveform(stream, sample_rate, samples,
                                          num_samples);
     while (SherpaOnnxIsOnlineStreamReady(recognizer, stream)) {
       SherpaOnnxDecodeOnlineStream(recognizer, stream);
     }
     if (SherpaOnnxOnlineStreamIsEndpoint(recognizer, stream)) {
       const SherpaOnnxOnlineRecognizerResult *result =
           SherpaOnnxGetOnlineStreamResult(recognizer, stream);
       if (result) {
         if (result->text && result->text[0] != '\0') {
           printf("%s\n", result->text);
         }
         SherpaOnnxDestroyOnlineRecognizerResult(result);
       }
       SherpaOnnxOnlineStreamReset(recognizer, stream);
     }
   }

   void FinishStream(const SherpaOnnxOnlineRecognizer *recognizer,
                     const SherpaOnnxOnlineStream *stream,
                     int32_t sample_rate) {
     int32_t tail_len = sample_rate > 0 ? sample_rate : 16000;
     float *tail_paddings = (float *)calloc((size_t)tail_len, sizeof(float));
     if (tail_paddings) {
       SherpaOnnxOnlineStreamAcceptWaveform(stream, sample_rate, tail_paddings,
                                            tail_len);
       free(tail_paddings);
     }
     SherpaOnnxOnlineStreamInputFinished(stream);
     while (SherpaOnnxIsOnlineStreamReady(recognizer, stream)) {
       SherpaOnnxDecodeOnlineStream(recognizer, stream);
     }
     const SherpaOnnxOnlineRecognizerResult *result =
         SherpaOnnxGetOnlineStreamResult(recognizer, stream);
     if (result) {
       if (result->text && result->text[0] != '\0') {
         printf("%s\n", result->text);
       }
       SherpaOnnxDestroyOnlineRecognizerResult(result);
     }
   }

   void RunRecognition(const SherpaOnnxOnlineRecognizer *recognizer,
                       int32_t sample_rate, const float *const *chunks,
                       const int32_t *chunk_sizes, int32_t num_chunks) {
     const SherpaOnnxOnlineStream *stream =
         CreateStreamKeepingEncoderStates(recognizer);
     if (!stream) {
       return;
     }
     for (int32_t i = 0; i < num_chunks; ++i) {
       ProcessChunk(recognizer, stream, sample_rate, chunks[i], chunk_sizes[i]);
     }
     FinishStream(recognizer, stream, sample_rate);
     SherpaOnnxDestroyOnlineStream(stream);
   }
