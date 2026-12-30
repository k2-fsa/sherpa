.. _onnx-tiny-asr:

TinyASR
=======

This section describes how to use models from
`TinyASR <https://huggingface.co/TelegramMessenger/TinyASR>`_.

`TinyASR <https://huggingface.co/TelegramMessenger/TinyASR>`_ is a multilingual
speech recognition model from Telegram. It uses the Zapformer and Zipformer
architectures, supports 75 languages, and runs fast on CPU. We have exported it
to `sherpa-onnx`_ with the scripts in
`scripts/tiny_asr <https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/tiny_asr>`_
and uploaded the models to the
`asr-models <https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>`_
release.

.. caution::

   The TinyASR model weights are licensed under the
   `GNU General Public License version 3.0 (GPL-3.0)
   <https://huggingface.co/TelegramMessenger/TinyASR/blob/7a22af6ecb5b28aab96afb92be6b528b079a4d7d/LICENSE>`_.
   That license is separate from the license of the `sherpa-onnx`_ software,
   and every model package contains the upstream ``LICENSE`` file. Please read
   the GPL-3.0 terms before you redistribute a model or ship it inside a
   product.

.. note::

   TinyASR support was added on `sherpa-onnx`_ ``master`` after ``v2.0.4``
   (`PR #4611 <https://github.com/k2-fsa/sherpa-onnx/pull/4611>`_ and
   `PR #4641 <https://github.com/k2-fsa/sherpa-onnx/pull/4641>`_). The
   ``v2.0.4`` release does not contain it, so please build `sherpa-onnx`_ from
   source.

Offline models
--------------

All TinyASR packages are non-streaming (offline) models. Every model comes in
two flavors:

  - ``int8`` or ``fp32``: the ``int8`` models are much smaller; they are
    produced from the ``fp32`` graphs with ONNX Runtime dynamic quantization

Zapformer
^^^^^^^^^

These packages cover Korean (``ko``), Japanese (``ja``), Lithuanian (``lt``),
Latvian (``lv``), Kazakh (``kk``), Kyrgyz (``ky``), Thai (``th``), and Lao
(``lo``).

The model names in the table below are shortened; for instance,
``zapformer-ko-int8`` is short for
``sherpa-onnx-tiny-asr-zapformer-ko-int8``. Please click a name to download the
model archive.

.. list-table::
   :header-rows: 1

   * - Model
     - Size
   * - `zapformer-ko-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-ko-int8.tar.bz2>`_
     - 67 MB
   * - `zapformer-ko <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-ko.tar.bz2>`_
     - 253 MB
   * - `zapformer-ja-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-ja-int8.tar.bz2>`_
     - 67 MB
   * - `zapformer-ja <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-ja.tar.bz2>`_
     - 109 MB
   * - `zapformer-lt-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-lt-int8.tar.bz2>`_
     - 66 MB
   * - `zapformer-lt <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-lt.tar.bz2>`_
     - 246 MB
   * - `zapformer-lv-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-lv-int8.tar.bz2>`_
     - 66 MB
   * - `zapformer-lv <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-lv.tar.bz2>`_
     - 246 MB
   * - `zapformer-kk-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-kk-int8.tar.bz2>`_
     - 67 MB
   * - `zapformer-kk <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-kk.tar.bz2>`_
     - 250 MB
   * - `zapformer-ky-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-ky-int8.tar.bz2>`_
     - 66 MB
   * - `zapformer-ky <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-ky.tar.bz2>`_
     - 250 MB
   * - `zapformer-th-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-th-int8.tar.bz2>`_
     - 66 MB
   * - `zapformer-th <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-th.tar.bz2>`_
     - 248 MB
   * - `zapformer-lo-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-lo-int8.tar.bz2>`_
     - 66 MB
   * - `zapformer-lo <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-lo.tar.bz2>`_
     - 248 MB

Zipformer
^^^^^^^^^

These packages cover Chinese in the simplified (``zh-hans``) and traditional
(``zh-hant``) script, French (``fr``), German (``de``), English (``en``),
Spanish (``es``), Italian (``it``), and Portuguese (``pt``).

The model names in the table below are shortened; for instance,
``zipformer-zh-hans-int8`` is short for
``sherpa-onnx-tiny-asr-zipformer-zh-hans-int8``. Please click a name to
download the model archive.

.. list-table::
   :header-rows: 1

   * - Model
     - Size
   * - `zipformer-zh-hans-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-zh-hans-int8.tar.bz2>`_
     - 66 MB
   * - `zipformer-zh-hans <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-zh-hans.tar.bz2>`_
     - 112 MB
   * - `zipformer-zh-hant-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-zh-hant-int8.tar.bz2>`_
     - 66 MB
   * - `zipformer-zh-hant <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-zh-hant.tar.bz2>`_
     - 112 MB
   * - `zipformer-fr-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-fr-int8.tar.bz2>`_
     - 57 MB
   * - `zipformer-fr <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-fr.tar.bz2>`_
     - 98 MB
   * - `zipformer-de-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-de-int8.tar.bz2>`_
     - 57 MB
   * - `zipformer-de <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-de.tar.bz2>`_
     - 98 MB
   * - `zipformer-en-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-en-int8.tar.bz2>`_
     - 55 MB
   * - `zipformer-en <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-en.tar.bz2>`_
     - 236 MB
   * - `zipformer-es-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-es-int8.tar.bz2>`_
     - 55 MB
   * - `zipformer-es <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-es.tar.bz2>`_
     - 236 MB
   * - `zipformer-it-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-it-int8.tar.bz2>`_
     - 55 MB
   * - `zipformer-it <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-it.tar.bz2>`_
     - 236 MB
   * - `zipformer-pt-int8 <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-pt-int8.tar.bz2>`_
     - 55 MB
   * - `zipformer-pt <https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-pt.tar.bz2>`_
     - 236 MB

Download
^^^^^^^^

Please use the following commands to download the ``int8`` Korean model::

  cd /path/to/sherpa-onnx

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zapformer-ko-int8.tar.bz2
  tar xvf sherpa-onnx-tiny-asr-zapformer-ko-int8.tar.bz2
  rm sherpa-onnx-tiny-asr-zapformer-ko-int8.tar.bz2

After downloading, you should find the following files::

  ls -lh sherpa-onnx-tiny-asr-zapformer-ko-int8

  total 69M
  -rw-r--r-- 1 sandbox sandbox  35K Dec 28 07:45 LICENSE
  -rw-r--r-- 1 sandbox sandbox 1.1K Dec 28 07:45 README.md
  -rw-r--r-- 1 sandbox sandbox 2.0M Dec 28 07:45 decoder.int8.onnx
  -rw-r--r-- 1 sandbox sandbox  65M Dec 28 07:45 encoder.int8.onnx
  -rw-r--r-- 1 sandbox sandbox 2.1M Dec 28 07:45 joiner.int8.onnx
  drwxr-xr-x 2 sandbox sandbox 4.0K Dec 28 07:45 test_wavs
  -rw-r--r-- 1 sandbox sandbox  34K Dec 28 07:45 tokens.txt

.. hint::

   The ``fp32`` models use ``encoder.onnx``, ``decoder.onnx`` and
   ``joiner.onnx`` instead. The ``int8`` Zipformer packages keep the recurrent
   decoder in FP32, so they contain ``decoder.onnx`` together with
   ``encoder.int8.onnx`` and ``joiner.int8.onnx``.

.. hint::

   The Korean package contains four test wave files and ``trans.txt``, which
   lists their transcripts. The Japanese package contains ``ja.wav``. Every
   other package contains one test wave file, ``test_wavs/0.wav``.

Decode files
^^^^^^^^^^^^

Please use the following command to decode a wave file with the ``int8``
Korean model:

.. code-block:: bash

  cd /path/to/sherpa-onnx

  ./build/bin/sherpa-onnx-offline \
    --tokens=./sherpa-onnx-tiny-asr-zapformer-ko-int8/tokens.txt \
    --encoder=./sherpa-onnx-tiny-asr-zapformer-ko-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-tiny-asr-zapformer-ko-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-tiny-asr-zapformer-ko-int8/joiner.int8.onnx \
    --decoding-method=greedy_search \
    --num-threads=1 \
    ./sherpa-onnx-tiny-asr-zapformer-ko-int8/test_wavs/0.wav

.. literalinclude:: ./code/sherpa-onnx-tiny-asr-zapformer-ko-int8.txt
   :language: text

For Japanese, download ``sherpa-onnx-tiny-asr-zapformer-ja-int8.tar.bz2`` and
decode ``test_wavs/ja.wav``:

.. code-block:: bash

  ./build/bin/sherpa-onnx-offline \
    --tokens=./sherpa-onnx-tiny-asr-zapformer-ja-int8/tokens.txt \
    --encoder=./sherpa-onnx-tiny-asr-zapformer-ja-int8/encoder.int8.onnx \
    --decoder=./sherpa-onnx-tiny-asr-zapformer-ja-int8/decoder.int8.onnx \
    --joiner=./sherpa-onnx-tiny-asr-zapformer-ja-int8/joiner.int8.onnx \
    --decoding-method=greedy_search \
    --num-threads=1 \
    ./sherpa-onnx-tiny-asr-zapformer-ja-int8/test_wavs/ja.wav

.. hint::

   ``sherpa-onnx-offline`` prints one JSON object per wave file on the
   standard output. It contains the recognized ``text``, the ``tokens``, and a
   ``timestamps`` entry for every token. TDT models also contain one
   ``durations`` entry for every token.

.. hint::

   TinyASR TDT models support greedy search only. Modified beam search is
   rejected for them.

Licenses
--------

Model weights
^^^^^^^^^^^^^

The TinyASR model weights are licensed under the GNU General Public License
version 3.0 (GPL-3.0). The weights come from the upstream
`TelegramMessenger/TinyASR <https://huggingface.co/TelegramMessenger/TinyASR>`_
model, and each package contains its ``LICENSE`` file. The GPL-3.0 license
covers the model, and it is separate from the license of the `sherpa-onnx`_
software.

Test audio
^^^^^^^^^^

  - The Korean package contains four clips and ``trans.txt`` from
    `sherpa-onnx-zipformer-korean-2024-06-24
    <https://huggingface.co/k2-fsa/sherpa-onnx-zipformer-korean-2024-06-24>`_.
  - The Japanese package contains ``ja.wav`` from
    `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17
    <https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17>`_.
  - Every other package contains one clip from Google FLEURS, converted to
    16-bit PCM, under the
    `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_ license.

The ``README.md`` in each package records the source and license of its test
audio.

Use TinyASR with our APIs
-------------------------

TinyASR models work with the offline transducer API of `sherpa-onnx`_, the same
way as the other transducer models. The Python example
`offline-tiny-asr-decode-file.py
<https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-tiny-asr-decode-file.py>`_
shows how to create the recognizer with
``OfflineRecognizer.from_transducer()`` and how to print the real time factor
of a decode.
