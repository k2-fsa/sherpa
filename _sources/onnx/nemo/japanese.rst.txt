Japanese NeMo models
====================

These offline models support Japanese. Follow the model links for downloads,
file sizes, commands, and recognition output.

.. list-table:: Japanese NeMo ASR models
   :header-rows: 1
   :widths: 35 15 50

   * - Model
     - Decoder type
     - Notes
   * - :doc:`Parakeet TDT-CTC 0.6B Japanese </onnx/pretrained_models/offline-ctc/nemo/japanese>`
     - CTC export
     - Uses the CTC branch of NVIDIA's Japanese Parakeet TDT-CTC model.
   * - :doc:`Haas-ja-v1.0 </onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.0>`
     - TDT
     - Japanese transducer with a Kimi Delta Attention prediction network.
   * - :doc:`Haas-ja-v1.5 INT8 </onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.5>`
     - TDT
     - Adds ``verbatim`` and ``intended`` output modes; the encoder uses external weights.
   * - :doc:`Haas-ja-v1.5 INT4 </onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.5-int4>`
     - TDT
     - Uses a 4-bit encoder with INT8 decoder and joiner; supports both output modes.

.. list-table:: Japanese NeMo model file sizes
   :header-rows: 1
   :widths: 30 14 14 14 14 14

   * - Model
     - Encoder / CTC ONNX
     - External encoder weights
     - Decoder ONNX
     - Joiner ONNX
     - Total model files
   * - :doc:`Parakeet TDT-CTC 0.6B Japanese INT8 </onnx/pretrained_models/offline-ctc/nemo/japanese>`
     - 625 MiB
     - Embedded
     - Not applicable
     - Not applicable
     - About 625 MiB
   * - :doc:`Haas-ja-v1.0 INT8 </onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.0>`
     - 623 MiB
     - Embedded
     - 3.9 MiB
     - 3.0 MiB
     - About 630 MiB
   * - :doc:`Haas-ja-v1.5 INT8 </onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.5>`
     - 40.53 MiB
     - 581.57 MiB
     - 3.82 MiB
     - 2.92 MiB
     - 628.84 MiB
   * - :doc:`Haas-ja-v1.5 INT4 </onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.5-int4>`
     - 40.00 MiB
     - 330.60 MiB
     - 3.82 MiB
     - 2.92 MiB
     - 377.33 MiB

.. note::

   These are uncompressed model file sizes, including all ONNX files and any
   external encoder weights. They exclude tokens, vocabulary, README files,
   and test audio; they are not download archive sizes. One MiB is 1,048,576
   bytes. Parakeet and Haas-ja-v1.0 sizes are rounded values from the
   ``ls -lh`` listings on their model pages. Haas-ja-v1.5 sizes were measured
   from the local extracted packages; totals use the original byte counts.

   ``Embedded`` means the weights are already included in the ONNX file.
   The Parakeet CTC export uses a single ``model.int8.onnx`` file and has no
   separate transducer decoder or joiner. Haas-ja-v1.5 INT4 keeps the decoder
   and joiner at INT8 and reduces total model file size by about 40% compared
   with Haas-ja-v1.5 INT8. Smaller files do not necessarily mean faster decoding.

For Japanese models from other families, see
:doc:`/onnx/faqs/japanese-asr-models`.

.. toctree::
   :maxdepth: 2

   ../pretrained_models/offline-transducer/nemo/haas-ja-v1.0
   ../pretrained_models/offline-transducer/nemo/haas-ja-v1.5
   ../pretrained_models/offline-transducer/nemo/haas-ja-v1.5-int4
