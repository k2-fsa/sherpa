.. _onnx-nemo-tdt-models:

NeMo Parakeet TDT models
========================

This table compares the available Parakeet TDT packages. Archive sizes are
compressed release sizes. Steady-state RTF is the mean of runs 2 and 3 when the
English test WAV shipped with each package is decoded three times by one
recognizer. The
local measurements below use the CPU provider on an Apple M4 Pro with two
threads; lower RTF is faster.

.. list-table:: Parakeet TDT package comparison
   :header-rows: 1
   :widths: 24 13 15 16 12 17 14 12

   * - Model
     - Languages
     - Archive size
     - Encoder weights file size
     - Encoder
     - Decoder and joiner
     - Upstream model
     - Steady-state RTF
   * - `Parakeet TDT 0.6B v2 <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-v2.html>`_
     - English
     - approximately 482 MiB
     - 582 MiB
     - INT8
     - INT8
     - --
     - 0.033
   * - `Parakeet TDT 0.6B v3 <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-v3.html>`_
     - 25 European
     - approximately 488 MiB
     - 583 MiB
     - INT8
     - INT8
     - --
     - 0.039
   * - `Parakeet TDT 0.6B Redux FP32 <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-redux.html>`_
     - 25 European
     - approximately 390 MiB
     - 2.3 GiB
     - FP32
     - FP32
     - `Parakeet Redux <https://huggingface.co/moondream/parakeet-redux>`_
     - 0.057
   * - `Parakeet TDT 0.6B Redux INT8 <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-redux.html>`_
     - 25 European
     - approximately 332 MiB
     - 582 MiB
     - INT8
     - INT8
     - `Parakeet Redux <https://huggingface.co/moondream/parakeet-redux>`_
     - 0.043
   * - `Parakeet TDT 0.6B Redux INT4 <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-redux.html>`_
     - 25 European
     - approximately 174 MiB
     - 313 MiB
     - INT4
     - INT8
     - `Parakeet Redux <https://huggingface.co/moondream/parakeet-redux>`_
     - 0.161
   * - `Parakeet TDT 0.6B Redux INT2 <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-redux.html>`_
     - 25 European
     - approximately 170 MiB
     - 167 MiB
     - INT2
     - INT8
     - `Parakeet Redux <https://huggingface.co/moondream/parakeet-redux>`_
     - 0.157
   * - `Parakeet TDT 0.6B Ultra <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-ultra.html>`_
     - 25 European
     - approximately 488 MiB
     - 583 MiB
     - INT8
     - INT8
     - `Parakeet Ultra <https://huggingface.co/moondream/parakeet-ultra>`_
     - 0.039

.. note::

   v2 is English-only. v3, Redux, and Ultra support 25 European languages.
   Redux is `Moondream <https://huggingface.co/moondream>`_'s `Parakeet
   Redux <https://huggingface.co/moondream/parakeet-redux>`_.
   The FP32 package keeps its encoder, decoder, and joiner in FP32. The INT8 package uses INT8 versions of all
   three. The INT4 and INT2 packages quantize the encoder to 4-bit and 2-bit
   weights respectively, while keeping the decoder and joiner at INT8. The
   reduced precision mainly shrinks the download: on this CPU, the INT4 and INT2
   packages are slower than Redux INT8 for this short WAV. The archive size
   includes the ONNX files, external encoder weights, tokens, and test audio.

   v3 is NVIDIA's multilingual baseline. Redux uses `Moondream
   <https://huggingface.co/moondream>`_'s 1.58-bit ternary weights with the v3
   architecture and tokenizer. The sherpa-onnx `export code
   <https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/nemo/parakeet-tdt-0.6b-redux>`_
   decodes the packed ternary checkpoint into model tensors and exports FP32
   ONNX graphs. It also produces INT8 variants of the encoder, decoder, and
   joiner, plus INT4 and INT2 variants that quantize the encoder's MatMul
   weights while keeping its other convolution weights at FP32 and using INT8
   decoder and joiner models. `Parakeet Ultra
   <https://huggingface.co/moondream/parakeet-ultra>`_ is `Moondream
   <https://huggingface.co/moondream>`_'s post-training of v3 with the same
   architecture and tokenizer.
   In the project's FLEURS evaluation, Redux improved over v3 on Maltese but
   had higher WER on English, German, French, Spanish, and Greek; Ultra had
   lower WER than both v3 and Redux on English, German, French, and Spanish.
   These are project measurements, not results from the model authors.

The detailed usage pages are:

* `Parakeet TDT 0.6B v2 <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-v2.html>`_
* `Parakeet TDT 0.6B v3 <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-v3.html>`_
* `Parakeet TDT 0.6B Redux <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-redux.html>`_
* `Parakeet TDT 0.6B Ultra <../pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-ultra.html>`_
