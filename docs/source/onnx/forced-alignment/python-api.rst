.. _sherpa-onnx-forced-alignment-python-api:

Python API
==========

Forced alignment in Python is available in ``sherpa-onnx >= 2.0.2`` (see
:ref:`install_sherpa_onnx_python`, e.g., ``pip install sherpa-onnx soundfile``).

Download a model package from :ref:`sherpa-onnx-forced-alignment-models`
before running the examples below.

English example
---------------

Download and extract ``english-mfa-v3.1.0.tar.bz2``:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/english-mfa-v3.1.0.tar.bz2
   tar xvf english-mfa-v3.1.0.tar.bz2
   rm english-mfa-v3.1.0.tar.bz2

Align the bundled ``en.wav`` and write ``en.TextGrid``:

.. code-block:: python

   import numpy as np
   import sherpa_onnx
   import soundfile as sf

   model_dir = "./english-mfa-v3.1.0"
   wav = f"{model_dir}/en.wav"
   text = (
       "ask not what your country can do for you, "
       "ask what you can do for your country."
   )

   audio, sample_rate = sf.read(wav, dtype="float32", always_2d=True)
   audio = np.ascontiguousarray(audio[:, 0])

   config = sherpa_onnx.ForcedAlignerConfig()
   config.model_dir = model_dir
   config.lexicon = f"{model_dir}/lexicon.txt"

   aligner = sherpa_onnx.ForcedAligner(config)
   stream = aligner.create_stream()
   # Optional per-stream overrides:
   # stream.set_option("beam", "20")
   # stream.set_option("retry_beam", "80")
   # stream.set_option("debug", "1")
   stream.accept_waveform(sample_rate, audio)

   result = aligner.compute(stream, text)
   if not result.tiers:
       raise RuntimeError("Empty alignment result")

   phones = result.tiers[0]
   words = result.tiers[1]
   for interval in words.intervals:
       if interval.text:
           print(f"{interval.start:.2f} - {interval.end:.2f}  {interval.text}")

   with open("en.TextGrid", "w", encoding="utf-8") as f:
       f.write(result.textgrid)  # equivalent to result.to_textgrid()

Chinese example
---------------

Download and extract ``zh-aishell3-pinyin.tar.bz2``:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/zh-aishell3-pinyin.tar.bz2
   tar xvf zh-aishell3-pinyin.tar.bz2
   rm zh-aishell3-pinyin.tar.bz2

Run the same API with a Chinese model and hanzi transcript (in the ``words``
tier, hanzi text produces one interval per character, while multi-character
dictionary keys provide pronunciation context for polyphones):

.. code-block:: python

   import numpy as np
   import sherpa_onnx
   import soundfile as sf

   model_dir = "./zh-aishell3-pinyin"
   wav = f"{model_dir}/zh.wav"
   text = "不要问你的国家能为你做什么，而要问你能为你的国家做什么。"

   audio, sample_rate = sf.read(wav, dtype="float32", always_2d=True)
   audio = np.ascontiguousarray(audio[:, 0])

   config = sherpa_onnx.ForcedAlignerConfig()
   config.model_dir = model_dir
   config.lexicon = f"{model_dir}/lexicon.txt"

   aligner = sherpa_onnx.ForcedAligner(config)
   stream = aligner.create_stream()
   stream.accept_waveform(sample_rate, audio)

   result = aligner.compute(stream, text)
   if not result.tiers:
       raise RuntimeError("Empty alignment result")

   with open("zh.TextGrid", "w", encoding="utf-8") as f:
       f.write(result.textgrid)

Options and behavior
--------------------

  - **Default and per-stream options**: ``ForcedAlignerConfig.options``
    configures default ``beam`` (``10.0``), ``retry_beam`` (``40.0``; ``0``
    disables retry), ``transition_scale`` (``1.0``), ``self_loop_scale``
    (``0.1``), and ``acoustic_scale`` (``0.1``). Any of these keys, plus
    ``"debug"`` (``"0"`` / ``"1"``), can be overridden per utterance via
    ``stream.set_option(key, value)`` before ``aligner.compute(stream, text)``.
  - **Result structure**: ``result.tiers[0]`` is the ``"phones"`` tier and
    ``result.tiers[1]`` is the ``"words"`` tier. Intervals tile
    ``[0, result.duration]``; silence gaps in the ``"words"`` tier have an
    empty ``text`` string. ``result.duration`` is derived from whole aligned
    feature frames (multiples of the model's ``frame_shift``, typically 10 ms),
    so the aligned result ends on a whole-frame boundary and may differ
    slightly from the exact sample-level audio duration (for example, for
    1.005 s of audio at a 10 ms frame shift, ``result.duration`` is rounded to
    whole frames rather than 1.005 s). Both ``result.textgrid`` and
    ``result.to_textgrid()`` return the Praat TextGrid (long format).
  - **Error and empty-result behavior**: ``compute()`` returns an empty result
    (``result.tiers == []``) when the stream is empty, the text is empty or has
    no tokens after normalization, all tokens are out-of-vocabulary, or word
    boundaries cannot be recovered. It raises ``RuntimeError`` if alignment
    fails (for example, severe audio/transcript mismatch even after
    ``retry_beam``) or if a lexicon phone is missing from the model's phone
    table.

Upstream scripts
----------------

Complete runnable scripts are included in `sherpa-onnx`_:

  - `python-api-examples/forced-alignment-english.py <https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/forced-alignment-english.py>`_
  - `python-api-examples/forced-alignment-chinese.py <https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/forced-alignment-chinese.py>`_
  - `python-api-examples/textgrid-to-word-wavs.py <https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/textgrid-to-word-wavs.py>`_ (slices one ``.wav`` clip per aligned word from a TextGrid)
