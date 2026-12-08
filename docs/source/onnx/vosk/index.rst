.. _onnx-vosk:

Vosk (Kaldi nnet3)
==================

This section describes how to use non-streaming Kaldi nnet3 speech recognition
models exported from `Vosk <https://alphacephei.com/vosk/models>`_ with
`sherpa-onnx`_.

Support for exported Kaldi nnet3 / Vosk ONNX models requires a `sherpa-onnx`_
build containing `sherpa-onnx PR #4368 <https://github.com/k2-fsa/sherpa-onnx/pull/4368>`_
(commit `9be575f <https://github.com/k2-fsa/sherpa-onnx/commit/9be575feaa37b2a0f7104ad56229b268e22dd297>`_
or later; ``v2.0.3`` and earlier releases do not include ``--kaldi-model-dir``
or ``OfflineRecognizer.from_kaldi()``).

The model implementation in `sherpa-onnx`_ is in:

  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/kaldi-model-config.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/kaldi-model.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/kaldi-decoder.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/offline-recognizer-kaldi-impl.h>`_

Pre-trained models
------------------

Pre-trained Vosk ONNX models are hosted in both locations below:

  - GitHub Releases: `<https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>`_
  - Hugging Face Hub (full catalog, including archives larger than 2 GB):
    `<https://huggingface.co/csukuangfj/vosk-models-onnx>`_

Most models are published in two self-contained archives:

  - ``<name>-onnx.zip``: float32 acoustic model (``am/final.onnx``)
  - ``<name>-onnx-int8.zip``: per-channel QInt8 quantized acoustic model
    (``am/final.int8.onnx``, with the input affine kept in float32)

``vosk-model-small-ko-0.22`` is published as float32 only
(``vosk-model-small-ko-0.22-onnx.zip``).

.. list-table:: Available languages and example models
   :header-rows: 1

   * - Language
     - Example compact / lgraph models
     - Example full models
   * - Chinese (``cn``)
     - ``vosk-model-small-cn-0.22``
     - ``vosk-model-cn-0.22``, ``vosk-model-cn-kaldi-multicn-0.15``
   * - German (``de``)
     - ``vosk-model-small-de-0.15``, ``vosk-model-small-de-zamia-0.3``
     - ``vosk-model-de-0.21``, ``vosk-model-de-tuda-0.6-900k`` (HF)
   * - English (``en``)
     - ``vosk-model-small-en-us-0.15``, ``vosk-model-en-us-0.22-lgraph``, ``vosk-model-small-en-in-0.4``
     - ``vosk-model-en-us-0.22``, ``vosk-model-en-us-0.42-gigaspeech`` (HF), ``vosk-model-en-in-0.5``
   * - French (``fr``)
     - ``vosk-model-small-fr-0.22``, ``vosk-model-small-fr-pguyot-0.3``
     - ``vosk-model-fr-0.22``, ``vosk-model-fr-0.6-linto-2.2.0``
   * - Japanese (``ja``)
     - ``vosk-model-small-ja-0.22``
     - ``vosk-model-ja-0.22``
   * - Korean (``ko``)
     - ``vosk-model-small-ko-0.22`` (float32 only)
     -
   * - Ukrainian (``uk``)
     - ``vosk-model-small-uk-v3-nano``, ``vosk-model-small-uk-v3-small``, ``vosk-model-uk-v3-lgraph``
     - ``vosk-model-uk-v3``
   * - Vietnamese (``vn``)
     - ``vosk-model-small-vn-0.4``
     - ``vosk-model-vn-0.4``

Model directory layout and behavior
-----------------------------------

Exported Vosk ONNX models keep the standard Vosk v2 directory layout, so you
only pass the model directory (``--kaldi-model-dir`` / ``model_dir``) and do
not need a separate ``tokens.txt`` file:

.. code-block:: text

   model_dir/
   ├── am/
   │   ├── final.onnx or final.int8.onnx   # required (int8 preferred if both exist)
   │   └── transition_model.mdl            # required (Kaldi TransitionModel)
   ├── conf/
   │   ├── model.conf                      # optional decoder options
   │   └── mfcc.conf                       # optional MFCC options
   ├── ivector/
   │   ├── final.ie                        # required i-vector extractor
   │   ├── final.dubm                      # required UBM (DiagGmm)
   │   ├── final.mat                       # required LDA matrix
   │   ├── global_cmvn.stats               # required global CMVN stats
   │   ├── splice.conf                     # optional (default left/right context: 4/4)
   │   └── online_cmvn.conf                # optional running-CMVN options
   └── graph/
       ├── HCLG.fst                        # large models (takes precedence if present)
       ├── HCLr.fst + Gr.fst + disambig_tid.int  # lgraph / compact models
       └── words.txt                       # optional fallback word symbol table

Key runtime details:

  - **Acoustic model selection**: if both ``am/final.int8.onnx`` and
    ``am/final.onnx`` exist in ``model_dir/am/``, ``am/final.int8.onnx`` is
    loaded automatically. Recurrent acoustic models (``recurrent=1`` in ONNX
    metadata, such as ``vosk-model-en-us-0.42-gigaspeech``) are supported in
    one-shot offline mode with a zero initial LSTM state.
  - **Features and resampling**: audio at any sample rate is resampled
    automatically to the model's ``sample_rate`` (which must match
    ``conf/mfcc.conf``). MFCC features are extracted with
    ``kaldi-native-fbank`` ``OnlineMfcc`` at int16 scale with ``dither=0.0``
    for deterministic output (``--allow-upsample``, ``--allow-downsample``, and
    ``--dither`` in ``conf/mfcc.conf`` are ignored).
  - **Decoding graphs and concurrency**: if ``graph/HCLG.fst`` is present, it
    is loaded as a read-only FST and concurrent ``Decode()`` calls run without
    locking. Otherwise, ``graph/HCLr.fst`` and ``graph/Gr.fst`` are composed
    lazily with lookahead using ``graph/disambig_tid.int``, and ``Decode()``
    calls serialize on an internal mutex because the lazy FST caches expanded
    states. Word symbols come from the graph's embedded output symbol table
    when present, with ``graph/words.txt`` used only as a fallback.
  - **Per-stream decode options**: defaults are loaded from ``conf/model.conf``
    (or Kaldi defaults when unset: ``beam=13.0``, ``max_active=3000``,
    ``min_active=0``, ``lattice_beam=8.0``, ``acoustic_scale=0.1``;
    ``--endpoint.*`` keys are ignored offline), and ``graph_scale`` defaults to
    ``0.9``. Any of these six keys can be overridden per utterance via
    ``OfflineStream::SetOption`` (Python ``stream.set_option(key, value)``):
    ``"beam"``, ``"max_active"``, ``"min_active"``, ``"lattice_beam"``,
    ``"acoustic_scale"``, and ``"graph_scale"``. Unknown keys are ignored.
  - **Empty inputs and post-processing**: empty audio or audio too short to
    produce any MFCC frames skips inference and returns an empty result.
    Inverse text normalization (``rule_fsts`` / ``rule_fars``) and homophone
    replacement (``hr``) are supported.
  - **Current limitations**: offline (non-streaming) recognition only,
    available through the CLI, C++, and Python APIs (not yet exposed in the C
    API). Models are read directly from a filesystem directory and cannot be
    loaded through an Android ``AAssetManager`` or HarmonyOS
    ``NativeResourceManager`` (copy the directory to local storage first).

Quick start (CLI)
-----------------

Adjust ``/path/to/sherpa-onnx/build/bin/sherpa-onnx-offline`` in the commands
below to match your build (built from `sherpa-onnx PR #4368
<https://github.com/k2-fsa/sherpa-onnx/pull/4368>`_ or later).

English (``vosk-model-small-en-us-0.15-onnx-int8``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download and extract the compact English int8 model:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-en-us-0.15-onnx-int8.zip
   unzip vosk-model-small-en-us-0.15-onnx-int8.zip
   rm vosk-model-small-en-us-0.15-onnx-int8.zip

Decode the bundled test audio:

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx-offline \
     --kaldi-model-dir=./vosk-model-small-en-us-0.15-onnx-int8 \
     ./vosk-model-small-en-us-0.15-onnx-int8/test_wavs/en.wav

You should see output similar to the following:

.. literalinclude:: ./code/vosk-model-small-en-us-0.15-onnx-int8.txt

Chinese (``vosk-model-small-cn-0.22-onnx-int8``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download and extract the compact Chinese int8 model:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-small-cn-0.22-onnx-int8.zip
   unzip vosk-model-small-cn-0.22-onnx-int8.zip
   rm vosk-model-small-cn-0.22-onnx-int8.zip

Decode the bundled test audio:

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx-offline \
     --kaldi-model-dir=./vosk-model-small-cn-0.22-onnx-int8 \
     ./vosk-model-small-cn-0.22-onnx-int8/test_wavs/zh.wav

You should see output similar to the following:

.. literalinclude:: ./code/vosk-model-small-cn-0.22-onnx-int8.txt

Vietnamese (``vosk-model-vn-0.4-onnx-int8``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download and extract the Vietnamese int8 model:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/vosk-model-vn-0.4-onnx-int8.zip
   unzip vosk-model-vn-0.4-onnx-int8.zip
   rm vosk-model-vn-0.4-onnx-int8.zip

Decode the bundled test audio:

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx-offline \
     --kaldi-model-dir=./vosk-model-vn-0.4-onnx-int8 \
     ./vosk-model-vn-0.4-onnx-int8/test_wavs/vi.wav

You should see output similar to the following:

.. literalinclude:: ./code/vosk-model-vn-0.4-onnx-int8.txt

Python API
----------

Install a `sherpa-onnx`_ release newer than ``v2.0.3`` once published, or build
and install the Python package from source (see Method 4 in
:ref:`install_sherpa_onnx_python`), along with ``soundfile``
(``pip install soundfile``).

After downloading and extracting ``vosk-model-small-en-us-0.15-onnx-int8.zip``,
decode files with ``OfflineRecognizer.from_kaldi()``:

.. code-block:: python

   import numpy as np
   import sherpa_onnx
   import soundfile as sf


   def load_audio(filename: str):
       audio, sample_rate = sf.read(filename, dtype="float32", always_2d=True)
       return np.ascontiguousarray(audio[:, 0]), sample_rate


   model_dir = "./vosk-model-small-en-us-0.15-onnx-int8"
   recognizer = sherpa_onnx.OfflineRecognizer.from_kaldi(
       model_dir=model_dir,
       num_threads=1,
       provider="cpu",
   )

   samples, sample_rate = load_audio(f"{model_dir}/test_wavs/en.wav")
   stream = recognizer.create_stream()
   # Optional per-stream decoder overrides:
   # stream.set_option("beam", "13.0")
   # stream.set_option("max_active", "3000")
   stream.accept_waveform(sample_rate=sample_rate, waveform=samples)
   recognizer.decode_stream(stream)
   print(stream.result.text)

You can also run the upstream Python example directly from the directory where
``vosk-model-small-en-us-0.15-onnx-int8`` was extracted. If you already have a
local ``sherpa-onnx`` checkout from ``v2.0.3`` or earlier, update it to a
revision containing `sherpa-onnx PR #4368
<https://github.com/k2-fsa/sherpa-onnx/pull/4368>`_ (commit ``9be575f`` or
later) so that ``python-api-examples/offline-kaldi-decode-files.py`` is
present:

.. code-block:: bash

   if [ ! -d sherpa-onnx ]; then
     git clone https://github.com/k2-fsa/sherpa-onnx
   fi
   # If sherpa-onnx already existed from an older release, update it first
   # (for example, `git -C sherpa-onnx pull` on master).
   ls ./sherpa-onnx/python-api-examples/offline-kaldi-decode-files.py && \
     python3 ./sherpa-onnx/python-api-examples/offline-kaldi-decode-files.py

Export your own Vosk / Kaldi nnet3 model
----------------------------------------

To export another Vosk model (or your own Kaldi nnet3 acoustic model with a
Vosk directory layout) to ONNX, use the conversion pipeline in
`<https://github.com/k2-fsa/sherpa-onnx/tree/master/scripts/vosk>`_:

  1. If the model uses the older flat Vosk v1 directory layout (``final.mdl``
     at the top level with no ``conf/`` directory), run
     ``normalize_model_dir.py`` first to rearrange it into the standard v2
     layout.
  2. Run ``export_torch.py`` to parse ``am/final.mdl`` into PyTorch weights
     (``am/am.pt``) and extract ``am/transition_model.mdl``.
  3. Run ``export_onnx.py`` to export ``am/final.onnx`` and
     ``am/final.int8.onnx`` with embedded metadata and parity checks.

Kaldi binaries (``KALDI_ROOT``) are only required during export and reference
verification, not at runtime in `sherpa-onnx`_. See
`<https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/vosk/README.md>`_
for the complete dependency list and step-by-step instructions.
