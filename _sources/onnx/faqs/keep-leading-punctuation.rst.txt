.. _sherpa-onnx-keep-leading-punctuation:

How do I keep leading punctuation in streaming ASR results?
===========================================================

By default, ``OnlineRecognizer::GetResult`` strips leading ASCII spaces and
(since `sherpa-onnx`_ ``v2.0.0``) removes a leading punctuation character from
``text`` (and since ``v2.0.2`` also removes the matching prefix or entry from
``tokens`` and parallel per-token arrays). When an application resets a stream
at endpoint boundaries and concatenates segments into a single transcript, a
model that emits a sentence-final punctuation mark right after ``Reset()`` can
lose that mark.

To preserve leading punctuation for a stream, set the per-stream option
``keep_leading_punct`` to ``"1"``. This option requires `sherpa-onnx`_
``v2.0.4`` or newer
(`sherpa-onnx PR #4454 <https://github.com/k2-fsa/sherpa-onnx/pull/4454>`_,
commit
`a620148 <https://github.com/k2-fsa/sherpa-onnx/commit/a62014886a70344667bc8784c57fda1ab3eed07d>`_).

Option behavior
---------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - ``keep_leading_punct``
     - Behavior
   * - ``"0"`` or unset (default)
     - Strips leading ASCII spaces and removes a leading punctuation character
       from ``text`` (and, when the first visible token starts with that
       punctuation, removes its prefix or entry from ``tokens`` and parallel
       per-token arrays; byte-fallback and byte-level BPE tokens that do not
       start with the UTF-8 punctuation string are left unchanged).
   * - ``"1"`` (any non-zero integer)
     - Skips leading punctuation removal so punctuation emitted at the start of
       a segment is preserved. Leading ASCII spaces are still stripped.

.. note::

   - ``keep_leading_punct`` is parsed as a base-10 integer via
     ``OnlineStream::GetOptionInt("keep_leading_punct", 0)``. Pass ``"1"`` or
     ``"0"``; non-integer strings such as ``"true"`` fall back to ``0``.
   - Stream options survive ``Reset()``, so setting ``keep_leading_punct`` once
     after creating the stream is sufficient for the lifetime of that stream.
   - Because the check runs in ``OnlineRecognizer::GetResult``, it applies to
     all streaming ASR model architectures supported by ``OnlineRecognizer``.

Usage examples
--------------

Python
^^^^^^

.. code-block:: python

   import sherpa_onnx

   recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
       tokens="tokens.txt",
       encoder="encoder.onnx",
       decoder="decoder.onnx",
       joiner="joiner.onnx",
       enable_endpoint_detection=True,
   )

   stream = recognizer.create_stream()
   stream.set_option("keep_leading_punct", "1")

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

C++ (``sherpa_onnx::cxx``)
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: cpp

   #include <cstdint>
   #include <iostream>
   #include <string>
   #include <vector>

   #include "sherpa-onnx/c-api/cxx-api.h"

   sherpa_onnx::cxx::OnlineStream CreateStreamKeepingPunct(
       const sherpa_onnx::cxx::OnlineRecognizer &recognizer) {
     sherpa_onnx::cxx::OnlineStream stream = recognizer.CreateStream();
     if (stream.Get()) {
       stream.SetOption("keep_leading_punct", "1");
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

C
^

.. code-block:: c

   #include <stdint.h>
   #include <stdio.h>

   #include "sherpa-onnx/c-api/c-api.h"

   const SherpaOnnxOnlineStream *CreateStreamKeepingPunct(
       const SherpaOnnxOnlineRecognizer *recognizer) {
     const SherpaOnnxOnlineStream *stream =
         SherpaOnnxCreateOnlineStream(recognizer);
     if (!stream) {
       return NULL;
     }
     SherpaOnnxOnlineStreamSetOption(stream, "keep_leading_punct", "1");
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
