Which speech recognition models support Japanese?
==================================================

The following table links to Japanese-capable ASR models documented in
sherpa-onnx. It includes Japanese-only models and multilingual alternatives;
it covers speech recognition, not speech synthesis or translation. Each model
link leads to download and usage instructions.

.. list-table:: Japanese speech recognition models
   :header-rows: 1
   :widths: 25 20 55

   * - Model and documentation
     - Languages
     - What to know
   * - :doc:`Haas-ja-v1.5 INT8 </onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.5>`
     - Japanese
     - TDT; select verbatim (default) or intended output. External encoder weights must accompany the ONNX file.
   * - :doc:`Haas-ja-v1.5 INT4 </onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.5-int4>`
     - Japanese
     - TDT with a 4-bit encoder and INT8 decoder/joiner; supports verbatim and intended output.
   * - :doc:`Haas-ja-v1.0 </onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.0>`
     - Japanese
     - TDT; a single output mode, without the v1.5 mode selector.
   * - :doc:`Parakeet TDT-CTC 0.6B Japanese </onnx/pretrained_models/offline-ctc/nemo/japanese>`
     - Japanese
     - The documented package exports the CTC branch; trained on ReazonSpeech v2.0.
   * - :doc:`ReazonSpeech Zipformer </onnx/pretrained_models/offline-transducer/zipformer-transducer-models>`
     - Japanese
     - Offline Zipformer transducer; see the Japanese ReazonSpeech section.
   * - :doc:`Moonshine v2 tiny-ja and base-ja </onnx/moonshine/models-v2>`
     - Japanese
     - Separate Japanese models; the page provides quantized packages and VAD examples.
   * - :doc:`SenseVoice </onnx/sense-voice/pretrained>`
     - Multilingual, including Japanese
     - Supports Chinese, Cantonese, English, Japanese, and Korean.
   * - :doc:`Whisper large-v3 </onnx/pretrained_models/whisper/large-v3>`
     - Multilingual, including Japanese
     - Use a multilingual Whisper package. Models with an .en suffix, such as tiny.en, are English-only.
   * - :doc:`Qwen3-ASR </onnx/qwen3-asr/pretrained>`
     - Multilingual, including Japanese
     - The documented 0.6B model supports Japanese (ja); see also the Japanese audio examples.
   * - :doc:`FunASR Nano </onnx/funasr-nano/pretrained>`
     - Multilingual, including Japanese
     - The documented package supports Chinese, English, and Japanese.
   * - :doc:`Cohere Transcribe v1 and v2 Nano </onnx/cohere_transcribe/index>`
     - Multilingual, including Japanese
     - Use --cohere-transcribe-language=ja. v2 also supports automatic language selection.
   * - :doc:`Omnilingual ASR </onnx/omnilingual-asr/models>`
     - Multilingual
     - CTC models covering 1600+ languages; documented packages include 300M and 1B models.
   * - :doc:`Dolphin </onnx/Dolphin/pretrained>`
     - Multilingual
     - Covers Eastern languages and Chinese dialects; follow the model page for downloads and examples.

How should I choose?
--------------------

For Japanese NeMo models, start with :doc:`/onnx/nemo/japanese`.
Haas-ja-v1.5 provides a :doc:`verbatim/intended comparison
</onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.5>` using the same
Japanese audio, with commands and measured output. Select ``verbatim`` to
retain fillers, or ``intended`` to remove some fillers and disfluencies.

These are offline recognition models. To process long recordings or microphone
input in segments, use a VAD with an offline recognizer as shown in the model
examples. This does not turn the model into a native streaming model.
Download the VAD model separately when the example requires it.

The table is not an accuracy or speed ranking. Compare models using your own
Japanese recordings on the target device; timings from different sample files
or machines are not directly comparable. Check each model's upstream license
before deploying it.
