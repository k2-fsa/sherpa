ZIPA phone recognition models
=============================

This page lists `ZIPA <https://github.com/lingjzhu/zipa>`_ models.
They are non-streaming Zipformer CTC models that output phones instead of words.

.. hint::

   See :ref:`install_sherpa_onnx` to install `sherpa-onnx`_
   before you read this section.

.. _sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12:

sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12 (Multilingual, IPA phones)
----------------------------------------------------------------------------------

This model is converted from `<https://huggingface.co/anyspeech/zipa-small-crctc-500k>`_.
It is a phone recognizer: for speech in any language, it outputs symbols of the
International Phonetic Alphabet (IPA) and their timestamps. Its vocabulary has 127 tokens.

It is described in the paper
`ZIPA: A family of efficient models for multilingual phone recognition <https://aclanthology.org/2025.acl-long.961/>`_.

Since it outputs phones and not words, it is not a replacement for a speech recognition
model. It is useful for

  - phonetic transcription,
  - pronunciation assessment (for example, `Pronunciada <https://github.com/moglearn/pronunciada>`_
    scores a reading against its text with this model),
  - getting phone timestamps for languages that have no lexicon.

You can find the scripts for adding meta data to the model at
`<https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/zipa>`_.

.. caution::

   The output frames of this model are 20 ms long. The model's meta data
   says so (``subsampling_factor=2``), and `sherpa-onnx`_ versions later than
   ``2.0.3`` read it. With an older version, the timestamps are twice the true time.

.. note::

   The model is licensed under `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_.
   If you use it, please credit the paper above.

In the following, we describe how to download it and use it with `sherpa-onnx`_.

Download the model
~~~~~~~~~~~~~~~~~~

Please use the following commands to download it.

.. code-block:: bash

  cd /path/to/sherpa-onnx

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12.tar.bz2

  tar xvf sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12.tar.bz2
  rm sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12.tar.bz2

  ls -lh sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12

Please check that the file sizes of the pre-trained models are correct. See
the sizes of each file below.

.. code-block::

  total 164752
  -rw-r--r--  1 user  staff   1.4K Dec  4 21:51 README.md
  -rw-r--r--  1 user  staff    67M Dec  4 21:51 model.int8.onnx
  drwxr-xr-x  5 user  staff   160B Dec  4 21:51 test_wavs
  -rw-r--r--  1 user  staff   769B Dec  4 21:51 tokens.txt

.. note::

   There is also a ``float32`` model.

    .. list-table::

     * -
       - Download address
       - Comment
     * - ``float32``
       - `URL <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipa-small-crctc-multi-lang-2026-02-12.tar.bz2>`_
       - Not quantized. Its model file is ``model.onnx``.

Decode wave files
~~~~~~~~~~~~~~~~~

.. hint::

   It supports decoding only wave files of a single channel with 16-bit
   encoded samples, while the sampling rate does not need to be 16 kHz.

The package has three test wave files: ``en.wav``, ``zh.wav`` and ``de.wav``.

English
^^^^^^^

.. code-block:: bash

  cd /path/to/sherpa-onnx

  ./build/bin/sherpa-onnx-offline \
    --zipformer-ctc-model=./sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12/model.int8.onnx \
    --tokens=./sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12/tokens.txt \
    ./sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12/test_wavs/en.wav

.. note::

   Please use ``./build/bin/Release/sherpa-onnx-offline.exe`` for Windows.

.. caution::

   If you use Windows and get encoding issues, please run:

      .. code-block:: bash

          CHCP 65001

   in your commandline.

You should see the following output:

.. literalinclude:: ./code-zipa/2026-02-12-int8-en.txt

``tokens`` lists the model's output tokens, and ``timestamps`` gives the time at
which each token starts, in seconds. Most tokens are one phone, but not all: a
space is a token of its own, and a long vowel comes out as two tokens, the vowel
and the length mark ``ː``.

Chinese
^^^^^^^

.. code-block:: bash

  cd /path/to/sherpa-onnx

  ./build/bin/sherpa-onnx-offline \
    --zipformer-ctc-model=./sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12/model.int8.onnx \
    --tokens=./sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12/tokens.txt \
    ./sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12/test_wavs/zh.wav

You should see the following output:

.. literalinclude:: ./code-zipa/2026-02-12-int8-zh.txt

German
^^^^^^

.. code-block:: bash

  cd /path/to/sherpa-onnx

  ./build/bin/sherpa-onnx-offline \
    --zipformer-ctc-model=./sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12/model.int8.onnx \
    --tokens=./sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12/tokens.txt \
    ./sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12/test_wavs/de.wav

You should see the following output:

.. literalinclude:: ./code-zipa/2026-02-12-int8-de.txt
