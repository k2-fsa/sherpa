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
   * - :doc:`Haas-ja-v1.5 </onnx/pretrained_models/offline-transducer/nemo/haas-ja-v1.5>`
     - TDT
     - Adds ``verbatim`` and ``intended`` output modes; the encoder uses external weights.

For Japanese models from other families, see
:doc:`/onnx/faqs/japanese-asr-models`.

.. toctree::
   :maxdepth: 2

   ../pretrained_models/offline-transducer/nemo/haas-ja-v1.0
   ../pretrained_models/offline-transducer/nemo/haas-ja-v1.5
