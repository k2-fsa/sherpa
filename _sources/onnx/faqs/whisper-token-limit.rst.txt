.. _sherpa-onnx-whisper-token-limit:

Why is Whisper output truncated on long clips or non-Latin scripts?
===================================================================

When decoding with an ONNX Runtime Whisper model, `sherpa-onnx`_ caps the
number of generated tokens per utterance using two per-stream options:

- ``max_tokens_per_second`` (default ``6``): available in `sherpa-onnx`_
  ``v2.0.2`` or newer
  (`sherpa-onnx PR #4211 <https://github.com/k2-fsa/sherpa-onnx/pull/4211>`_,
  commit
  `70776ad <https://github.com/k2-fsa/sherpa-onnx/commit/70776ad52c2973198cc4853b277f9d33819d4785>`_).
- ``max_context_tokens`` (default ``0``): available in `sherpa-onnx`_
  ``v2.0.4`` or newer
  (`sherpa-onnx PR #4420 <https://github.com/k2-fsa/sherpa-onnx/pull/4420>`_,
  commit
  `d08cf93 <https://github.com/k2-fsa/sherpa-onnx/commit/d08cf9348fa5dffa747a3a26108d8c18f33b08da>`_).

If decoding stops before the model emits an end-of-text token, `sherpa-onnx`_
logs a warning such as:

.. code-block:: text

   Warning: the decode stopped at the token limit (224 tokens for 25.00 s of audio,
   max_tokens_per_second=20, max_context_tokens=224) rather than at an end-of-text
   token. The text may be truncated. Set the per-stream options
   'max_tokens_per_second' and/or 'max_context_tokens' to allow more tokens.

Languages whose byte-level BPE tokens represent short sub-word units (for
example Thai, Urdu, or Indic scripts) often exceed 6 tokens per second and can
also exceed half of Whisper's decoder context window on 15 to 30 second clips.

How the token cap is computed
-----------------------------

For each offline stream, ``OfflineWhisperGreedySearchDecoder::Decode`` computes
the maximum number of generated tokens as:

.. code-block:: text

   max_allowed_context_tokens = max(0, n_text_ctx - len(initial_tokens) - 1)
   num_possible_tokens = min(
       int(num_feature_frames / 100.0 * max_tokens_per_second),
       effective_max_context_tokens,
   )

where ``effective_max_context_tokens`` depends on ``max_context_tokens``:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - ``max_context_tokens``
     - Behavior
   * - ``"0"`` or unset (default)
     - Uses ``n_text_ctx / 2`` (``224`` tokens for standard Whisper models with
       ``n_text_ctx = 448``), matching OpenAI Whisper's default ``sample_len``.
   * - Negative integer (e.g., ``"-1"``)
     - Uses the full available decoder context ``max_allowed_context_tokens``.
   * - Positive integer (e.g., ``"350"``)
     - Uses the specified cap, clamped to ``max_allowed_context_tokens`` so
       decoding cannot exceed the decoder KV cache.

.. note::

   - Both options are parsed as base-10 integers; non-integer strings fall back
     to their defaults (``6`` and ``0``). Keep ``max_tokens_per_second``
     positive (a value ``<= 0`` yields zero decoded tokens).
   - Raising ``max_tokens_per_second`` alone still stops at ``n_text_ctx / 2``
     unless ``max_context_tokens`` is also raised (for example ``"-1"``).
   - These options apply to the ONNX Runtime Whisper decoder. The QNN and
     Ascend NPU Whisper backends ignore both options.

Usage examples
--------------

Set both options on the ``OfflineStream`` before decoding.

Python
^^^^^^

.. code-block:: python

   import sherpa_onnx

   recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
       encoder="whisper-small-encoder.int8.onnx",
       decoder="whisper-small-decoder.int8.onnx",
       tokens="whisper-small-tokens.txt",
       language="th",
       task="transcribe",
   )

   stream = recognizer.create_stream()
   stream.set_option("max_tokens_per_second", "20")
   stream.set_option("max_context_tokens", "-1")
   stream.accept_waveform(sample_rate, samples)
   recognizer.decode_stream(stream)
   print(stream.result.text)

C++ (``sherpa_onnx::cxx``)
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: cpp

   #include <cstdint>
   #include <iostream>
   #include <vector>

   #include "sherpa-onnx/c-api/cxx-api.h"

   void DecodeWhisperClip(const sherpa_onnx::cxx::OfflineRecognizer &recognizer,
                          int32_t sample_rate,
                          const std::vector<float> &samples) {
     sherpa_onnx::cxx::OfflineStream stream = recognizer.CreateStream();
     if (!stream.Get()) {
       return;
     }

     stream.SetOption("max_tokens_per_second", "20");
     stream.SetOption("max_context_tokens", "-1");
     stream.AcceptWaveform(sample_rate, samples.data(),
                           static_cast<int32_t>(samples.size()));
     recognizer.Decode(&stream);

     sherpa_onnx::cxx::OfflineRecognizerResult result =
         recognizer.GetResult(&stream);
     std::cout << result.text << "\n";
   }

C
^

.. code-block:: c

   #include <stdint.h>
   #include <stdio.h>

   #include "sherpa-onnx/c-api/c-api.h"

   void DecodeWhisperClip(const SherpaOnnxOfflineRecognizer *recognizer,
                          int32_t sample_rate, const float *samples,
                          int32_t num_samples) {
     const SherpaOnnxOfflineStream *stream =
         SherpaOnnxCreateOfflineStream(recognizer);
     if (!stream) {
       return;
     }

     SherpaOnnxOfflineStreamSetOption(stream, "max_tokens_per_second", "20");
     SherpaOnnxOfflineStreamSetOption(stream, "max_context_tokens", "-1");
     SherpaOnnxAcceptWaveformOffline(stream, sample_rate, samples, num_samples);
     SherpaOnnxDecodeOfflineStream(recognizer, stream);

     const SherpaOnnxOfflineRecognizerResult *result =
         SherpaOnnxGetOfflineStreamResult(stream);
     if (result) {
       printf("%s\n", result->text ? result->text : "");
       SherpaOnnxDestroyOfflineRecognizerResult(result);
     }
     SherpaOnnxDestroyOfflineStream(stream);
   }
