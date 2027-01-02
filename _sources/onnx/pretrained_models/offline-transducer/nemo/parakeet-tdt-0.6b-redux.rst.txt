Parakeet TDT 0.6B Redux (25 European languages)
------------------------------------------------

This model is converted from `<https://huggingface.co/moondream/parakeet-redux>`_. It is a TDT offline transducer with an encoder, decoder, and joiner. It supports 16 kHz mono audio and is available in four packages.

It supports these 25 languages:

* Bulgarian (bg), Croatian (hr), Czech (cs), Danish (da), Dutch (nl)
* English (en), Estonian (et), Finnish (fi), French (fr), German (de)
* Greek (el), Hungarian (hu), Italian (it), Latvian (lv), Lithuanian (lt)
* Maltese (mt), Polish (pl), Portuguese (pt), Romanian (ro), Slovak (sk)
* Slovenian (sl), Spanish (es), Swedish (sv), Russian (ru), Ukrainian (uk)

The encoder ONNX files use external data. Keep the matching ``encoder*.weights`` file beside its ONNX file. Each package also contains ``ort.config``; pass it through the CPU provider when loading the model from disk. The config disables ONNX Runtime prepacking for the encoder's external weights.

The table shows extracted model file sizes from ``ls -lh`` and compressed archive sizes. Sizes are rounded.

.. list-table:: Redux model file size comparison
   :header-rows: 1

   * - File
     - FP32
     - INT8
     - INT4
     - INT2
   * - Encoder ONNX graph
     - 40 MiB
     - 41 MiB
     - 40 MiB
     - 40 MiB
   * - External encoder weights
     - 2.3 GiB
     - 582 MiB
     - 313 MiB
     - 167 MiB
   * - Decoder ONNX
     - 45 MiB
     - 11 MiB
     - 11 MiB
     - 11 MiB
   * - Joiner ONNX
     - 24 MiB
     - 6.1 MiB
     - 6.1 MiB
     - 6.1 MiB
   * - Compressed archive
     - 390 MiB
     - 332 MiB
     - 174 MiB
     - 170 MiB

.. note::

   INT4 and INT2 use an INT8 decoder and joiner. Their file size reduction is
   mainly in the external encoder weights. Both the encoder ONNX graph and its
   matching weights file are required.

The archives are published under the `asr-models release tag <https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>`_. The complete instructions for each precision are in a separate page section below.

.. include:: ./parakeet-tdt-0.6b-redux-fp32.rst

.. include:: ./parakeet-tdt-0.6b-redux-int8.rst

.. include:: ./parakeet-tdt-0.6b-redux-int4.rst

.. include:: ./parakeet-tdt-0.6b-redux-int2.rst
