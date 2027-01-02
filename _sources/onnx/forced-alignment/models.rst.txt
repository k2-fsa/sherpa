.. _sherpa-onnx-forced-alignment-models:

Pre-trained models and CLI
==========================

This section lists the pre-trained forced-alignment model packages available
for `sherpa-onnx`_ and shows how to run them with the ``sherpa-onnx-fa``
command-line tool.

Forced alignment support (``sherpa-onnx-fa``, Python, C, and other language
APIs) is included in ``sherpa-onnx >= 2.0.2``. The implementation in
`sherpa-onnx`_ is in:

  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/forced-aligner.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/forced-aligner-impl.cc>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/sherpa-onnx-fa.cc>`_

Pre-trained models
------------------

All pre-trained packages are published in the `fa-models`_ release
(`<https://github.com/k2-fsa/sherpa-onnx/releases/tag/fa-models>`_). Each
``.tar.bz2`` archive is self-contained: it ships the GMM acoustic model, its
pronunciation lexicon (``lexicon.txt``), a test audio file (``en.wav`` or
``zh.wav``), and a provenance ``README.md``.

.. list-table:: Pre-trained forced-alignment models
   :header-rows: 1

   * - Model
     - Language
     - Details
     - Download
     - Upstream source
   * - ``english-mfa-v2.2.1``
     - English
     - 100 MFA IPA phones, v2.2.1 dictionary (~95k words, ~204k lexicon lines)
     - `english-mfa-v2.2.1.tar.bz2 <https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v2.2.1.tar.bz2>`_
     - `acoustic-english_mfa-v2.2.1 <https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_mfa-v2.2.1>`_
   * - ``english-mfa-v3.0.0``
     - English
     - 100 MFA IPA phones, v3.0.0 dictionary (~95k words, ~204k lexicon lines)
     - `english-mfa-v3.0.0.tar.bz2 <https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.0.0.tar.bz2>`_
     - `acoustic-english_mfa-v3.0.0 <https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_mfa-v3.0.0>`_
   * - ``english-mfa-v3.1.0``
     - English
     - 100 MFA IPA phones, v3.1.0 core dictionary (~42k words, ~43k lexicon lines)
     - `english-mfa-v3.1.0.tar.bz2 <https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2>`_
     - `acoustic-english_mfa-v3.1.0 <https://github.com/MontrealCorpusTools/mfa-models/releases/tag/acoustic-english_mfa-v3.1.0>`_
   * - ``zh-aishell3-pinyin``
     - Chinese
     - Trained on AISHELL-3 (hanzi-keyed lexicon, pinyin-derived phones)
     - `zh-aishell3-pinyin.tar.bz2 <https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-aishell3-pinyin.tar.bz2>`_
     - `lars76/forced-alignment-chinese <https://github.com/lars76/forced-alignment-chinese/releases/tag/model_files>`_
   * - ``zh-biaobei-pinyin``
     - Chinese
     - Trained on biaobei reading corpus (hanzi-keyed lexicon)
     - `zh-biaobei-pinyin.tar.bz2 <https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-biaobei-pinyin.tar.bz2>`_
     - `lars76/forced-alignment-chinese <https://github.com/lars76/forced-alignment-chinese/releases/tag/model_files>`_
   * - ``zh-large-pinyin``
     - Chinese
     - Trained on AISHELL-3 + biaobei + additional data (hanzi-keyed lexicon)
     - `zh-large-pinyin.tar.bz2 <https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-large-pinyin.tar.bz2>`_
     - `lars76/forced-alignment-chinese <https://github.com/lars76/forced-alignment-chinese/releases/tag/model_files>`_

Package contents and lexicon format
-----------------------------------

Each model directory contains:

.. code-block:: text

   <model-dir>/
   ├── meta.json      # required: feature chain and silence/OOV parameters
   ├── final.alimdl   # required: Kaldi TransitionModel + AmDiagGmm (not final.mdl)
   ├── tree           # required: Kaldi ContextDependency tree
   ├── lda.mat        # required iff the feature chain ends in splice+LDA
   ├── phones.txt     # optional: phone symbol table (falls back to meta.json)
   ├── lexicon.txt    # pronunciation dictionary (passed separately via --lexicon)
   ├── en.wav / zh.wav
   └── README.md

Unused files from upstream MFA bundles (``final.mdl``, ``phone_lm.fst``,
``graphemes.txt``, ``rules.yaml``, etc.) are ignored.

``lexicon.txt`` lists one pronunciation per line:

.. code-block:: text

   key [probability columns ...] phone1 phone2 ...

  - Optional numeric probability columns (as in MFA ``.dict`` files) are
    skipped by the lexicon parser. Because ``FaLexicon::LoadFromString`` drops
    every token that parses as a floating-point number anywhere on the line
    (including the leading key), purely numeric keys such as ``2026`` cannot be
    defined in ``lexicon.txt`` and numeric transcript tokens are treated as
    out-of-vocabulary (returning an empty result if every token is OOV). Spell
    out numbers in transcripts and custom lexicons.
  - Multiple lines with the same key are all kept as parallel paths in the
    lexicon FST so the acoustic model selects the best pronunciation (for
    example, Chinese polyphones).
  - Multi-word English phrases or multi-character Chinese entries separate the
    phones of each unit with `` || `` (for example ``do not || d uː || n ɑː t``
    or ``银行 || i n || h a ŋ``); single-unit keys do not need `` || ``.
  - Individual out-of-vocabulary words are mapped to the model's ``oov_phone``
    (for example ``spn``) and logged on stderr. If every token in the
    transcript is out-of-vocabulary, alignment is skipped and an empty result
    is returned.

Quick start (CLI)
-----------------

Build ``sherpa-onnx-fa`` from source or use a pre-built ``sherpa-onnx >= 2.0.2``
binary (adjust ``/path/to/sherpa-onnx/build/bin/sherpa-onnx-fa`` below to match
your build). Input audio at any sample rate is resampled automatically to the
model's sample rate.

English (``english-mfa-v3.1.0``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download and extract the model package:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2
   tar xvf english-mfa-v3.1.0.tar.bz2
   rm english-mfa-v3.1.0.tar.bz2

Run ``sherpa-onnx-fa``:

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx-fa \
     --model-dir=./english-mfa-v3.1.0 \
     --lexicon=./english-mfa-v3.1.0/lexicon.txt \
     --wav=./english-mfa-v3.1.0/en.wav \
     --text="ask not what your country can do for you, ask what you can do for your country." \
     --out=en.TextGrid

You should see output similar to the following:

.. literalinclude:: ./code/english-mfa-v3.1.0.txt

Chinese (``zh-aishell3-pinyin``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download and extract the model package:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-aishell3-pinyin.tar.bz2
   tar xvf zh-aishell3-pinyin.tar.bz2
   rm zh-aishell3-pinyin.tar.bz2

Run ``sherpa-onnx-fa``:

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx-fa \
     --model-dir=./zh-aishell3-pinyin \
     --lexicon=./zh-aishell3-pinyin/lexicon.txt \
     --wav=./zh-aishell3-pinyin/zh.wav \
     --text="不要问你的国家能为你做什么，而要问你能为你的国家做什么。" \
     --out=zh.TextGrid

You should see output similar to the following:

.. literalinclude:: ./code/zh-aishell3-pinyin.txt

CLI options
~~~~~~~~~~~

  - ``--wav``: input wave file (also accepted as the first positional
    argument).
  - ``--text`` / ``--text-file``: transcript of the utterance (inline or from a
    UTF-8 text file).
  - ``--out``: output path for the Praat TextGrid file (prints to stdout when
    empty).
  - ``--beam`` (default ``10``), ``--retry-beam`` (default ``40``; ``0``
    disables retry), ``--transition-scale`` (default ``1``),
    ``--self-loop-scale`` (default ``0.1``), ``--acoustic-scale`` (default
    ``0.1``), and ``--debug`` (default ``false``).
