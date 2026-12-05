.. _onnx-zipa:

ZIPA multilingual phone recognition
===================================

ZIPA small CTC is a Zipformer model that outputs IPA symbols rather than
ordinary text. It supports multilingual speech and can be used for
pronunciation assessment, forced-alignment preparation, and phonetic
transcription.

The model is available in the ``asr-models`` release of `sherpa-onnx`_.
It is based on
`zipa-small-crctc-500k <https://huggingface.co/anyspeech/zipa-small-crctc-500k>`_
and is licensed under CC BY 4.0. See the
`ZIPA repository <https://github.com/lingjzhu/zipa>`_ for attribution and
model details.

Download
--------

Two model flavors are available:

.. list-table::
   :header-rows: 1

   * - Precision
     - Model archive
   * - int8
     - `sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12.tar.bz2 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12.tar.bz2>`_
   * - fp32
     - `sherpa-onnx-zipa-small-crctc-multi-lang-2026-02-12.tar.bz2 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipa-small-crctc-multi-lang-2026-02-12.tar.bz2>`_

The following commands download and extract the int8 package::

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12.tar.bz2
  tar xvf sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12.tar.bz2
  cd sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12

The archive contains ``model.int8.onnx``, ``tokens.txt``, ``README.md``, and
English, Mandarin, and German test waves under ``test_wavs/``. The fp32
archive uses ``model.onnx`` instead.

Decode a wave file
------------------

From the extracted model directory, run::

  /path/to/sherpa-onnx-offline \
    --zipformer-ctc-model=./model.int8.onnx \
    --tokens=./tokens.txt \
    ./test_wavs/en.wav

Replace ``/path/to/sherpa-onnx-offline`` with the binary from a sherpa-onnx
build (``build/bin/``) or release archive (``bin/``). For the fp32 model,
replace ``model.int8.onnx`` with ``model.onnx``.

The result is a sequence of IPA tokens. For example, the German test wave
contains the sentence ``Alles hat ein Ende, nur die Wurst hat zwei``.

Timestamps and model metadata
-----------------------------

The export scripts add ``subsampling_factor=2`` to the model metadata because
ZIPA output frames are 20 milliseconds apart. sherpa-onnx reads this metadata
in versions later than 2.0.3. With older versions, timestamps can be twice the
actual time.

The metadata and package files are produced by the
`ZIPA export scripts <https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/zipa>`_,
which also document validation against the original ONNX Runtime decoder.
