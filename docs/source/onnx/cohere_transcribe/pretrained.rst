Pre-trained models
==================

This page describes how to download pre-trained `Cohere Transcribe`_ models
for `sherpa-onnx`_.

Cohere Transcribe (03-2026)
---------------------------

Download the released archive from
`<https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>`_:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01.tar.bz2
   tar xvf sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01.tar.bz2
   rm sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01.tar.bz2

   ls -lh sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01

You should see the following output::

  -rw-r--r--@  1 fangjun  staff   146M  1 Apr 19:00 decoder.int8.onnx
  -rw-r--r--@  1 fangjun  staff   2.9M  1 Apr 19:01 encoder.int8.onnx
  -rw-r--r--@  1 fangjun  staff   2.5G  1 Apr 19:01 encoder.int8.onnx.data
  -rw-r--r--@  1 fangjun  staff   294B  1 Apr 19:00 README.md
  drwxr-xr-x@ 11 fangjun  staff   352B  2 Apr 19:14 test_wavs
  -rw-r--r--@  1 fangjun  staff   203K  2 Apr 14:16 tokens.txt

Decode a short audio file
~~~~~~~~~~~~~~~~~~~~~~~~~

The following example shows how to decode a ``wav`` file:

.. code-block:: bash

   ./build/bin/sherpa-onnx-offline \
     --cohere-transcribe-encoder=./sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01/encoder.int8.onnx \
     --cohere-transcribe-decoder=./sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01/decoder.int8.onnx \
     --cohere-transcribe-language=en \
     --cohere-transcribe-use-punct=1 \
     --cohere-transcribe-use-itn=1 \
     --tokens=./sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01/tokens.txt \
     --num-threads=2 \
     ./sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01/test_wavs/en.wav

.. note::

   Cohere Transcribe requires the input language to be set explicitly. Please
   replace ``en`` with the language of your audio, such as ``de`` or ``zh``.

The output logs are given below:

.. literalinclude:: ./code/2026-04-01.txt

Decode a long audio file with VAD (Example 1/2, English)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following examples show how to decode a very long audio file with the help
of VAD.

.. code-block:: bash

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/Obama.wav

  ./build/bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=./silero_vad.onnx \
    --silero-vad-threshold=0.2 \
    --silero-vad-min-speech-duration=0.2 \
    --cohere-transcribe-encoder=./sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01/encoder.int8.onnx \
    --cohere-transcribe-decoder=./sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01/decoder.int8.onnx \
     --tokens=./sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01/tokens.txt \
    --cohere-transcribe-language=en \
    --cohere-transcribe-use-punct=1 \
    --cohere-transcribe-use-itn=1 \
    --num-threads=2 \
    ./Obama.wav

.. raw:: html

  <table>
    <tr>
      <th>Wave filename</th>
      <th>Content</th>
    </tr>
    <tr>
      <td>Obama.wav</td>
      <td>
       <audio title="Obama.wav" controls="controls">
             <source src="/sherpa/_static/sense-voice/Obama.wav" type="audio/wav">
             Your browser does not support the <code>audio</code> element.
       </audio>
      </td>
    </tr>
  </table>

You should see the following output:

.. literalinclude:: ./code/obama.txt

Decode a long audio file with VAD (Example 2/2, Chinese)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following examples show how to decode a very long audio file with the help
of VAD.

.. code-block:: bash

  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
  wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/lei-jun-test.wav

  ./build/bin/sherpa-onnx-vad-with-offline-asr \
    --silero-vad-model=./silero_vad.onnx \
    --silero-vad-threshold=0.2 \
    --silero-vad-min-speech-duration=0.2 \
    --cohere-transcribe-encoder=./sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01/encoder.int8.onnx \
    --cohere-transcribe-decoder=./sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01/decoder.int8.onnx \
     --tokens=./sherpa-onnx-cohere-transcribe-14-lang-int8-2026-04-01/tokens.txt \
    --cohere-transcribe-language=zh \
    --cohere-transcribe-use-punct=1 \
    --cohere-transcribe-use-itn=1 \
    --num-threads=2 \
    ./lei-jun-test.wav

.. raw:: html

  <table>
    <tr>
      <th>Wave filename</th>
      <th>Content</th>
    </tr>
    <tr>
      <td>lei-jun-test.wav</td>
      <td>
       <audio title="lei-jun-test.wav" controls="controls">
             <source src="/sherpa/_static/sense-voice/lei-jun-test.wav" type="audio/wav">
             Your browser does not support the <code>audio</code> element.
       </audio>
      </td>
    </tr>
  </table>

You should see the following output:

.. literalinclude:: ./code/lei-jun.txt

.. _onnx-cohere-transcribe-2-0-nano:

Cohere Transcribe 2.0 Nano
--------------------------

`cohere-transcribe-2.0-nano <https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano>`_
is a 450M-parameter multilingual ASR model (Apache-2.0) supporting the same 14
languages (``ar``, ``de``, ``el``, ``en``, ``es``, ``fr``, ``it``, ``ja``,
``ko``, ``nl``, ``pl``, ``pt``, ``vi``, ``zh``).

Unlike the earlier 03-2026 model, both the encoder and decoder in the exported
``cohere-transcribe-2.0-nano`` packages are self-contained ``.onnx`` files
without a separate ``.onnx.data`` weight file.

.. note::

   Runtime support for ``cohere-transcribe-2.0-nano`` was added in
   `k2-fsa/sherpa-onnx#4481 <https://github.com/k2-fsa/sherpa-onnx/pull/4481>`_
   (requires a build newer than ``v2.0.4``). You still need to pass
   ``--cohere-transcribe-language`` explicitly. In v2, the model uses a fixed
   punctuation and verbatim prompt, so ``--cohere-transcribe-use-punct`` and
   ``--cohere-transcribe-use-itn`` have no disable counterparts.

Download INT8 model
~~~~~~~~~~~~~~~~~~~

Download the quantized ``int8`` archive from
`<https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>`_:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
   tar xvf sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2
   rm sherpa-onnx-cohere-transcribe-2.0-nano-int8.tar.bz2

   ls -lh sherpa-onnx-cohere-transcribe-2.0-nano-int8

HuggingFace mirror:
`<https://huggingface.co/csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8>`_

The extracted directory contains:

- ``cohere-encoder.int8.onnx``
- ``cohere-decoder.int8.onnx``
- ``tokens.txt``
- ``test_wavs/`` (28 sample WAV files across all 14 supported languages)
- ``README.md``

Download FP32 model
~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-cohere-transcribe-2.0-nano.tar.bz2
   tar xvf sherpa-onnx-cohere-transcribe-2.0-nano.tar.bz2
   rm sherpa-onnx-cohere-transcribe-2.0-nano.tar.bz2

   ls -lh sherpa-onnx-cohere-transcribe-2.0-nano

HuggingFace mirror:
`<https://huggingface.co/csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano>`_

The extracted directory contains ``cohere-encoder.onnx``,
``cohere-decoder.onnx``, ``tokens.txt``, ``test_wavs/``, and ``README.md``.

Decode a short audio file
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   ./build/bin/sherpa-onnx-offline \
     --tokens=./sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt \
     --cohere-transcribe-encoder=./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx \
     --cohere-transcribe-decoder=./sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx \
     --cohere-transcribe-language=en \
     --num-threads=2 \
     ./sherpa-onnx-cohere-transcribe-2.0-nano-int8/test_wavs/en_us-1671__row_000110.wav

Replace ``--cohere-transcribe-language=en`` and the input WAV file to test
other supported languages from ``test_wavs/`` (for example ``vi`` with
``test_wavs/vi_vn-1675__row_000005.wav`` or ``zh`` with
``test_wavs/cmn_hans_cn-1759__row_000709.wav``). For the FP32 package, update
all paths (``--tokens``, encoder, decoder, and WAV input) from
``./sherpa-onnx-cohere-transcribe-2.0-nano-int8/`` to
``./sherpa-onnx-cohere-transcribe-2.0-nano/``, and use
``cohere-encoder.onnx`` and ``cohere-decoder.onnx``.

Python API example
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import sherpa_onnx
   import soundfile as sf

   model_dir = "./sherpa-onnx-cohere-transcribe-2.0-nano-int8"
   recognizer = sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
       encoder=f"{model_dir}/cohere-encoder.int8.onnx",
       decoder=f"{model_dir}/cohere-decoder.int8.onnx",
       tokens=f"{model_dir}/tokens.txt",
       num_threads=2,
       debug=False,
   )

   samples, sample_rate = sf.read(
       f"{model_dir}/test_wavs/en_us-1671__row_000110.wav",
       dtype="float32",
       always_2d=True,
   )
   stream = recognizer.create_stream()
   stream.set_option("language", "en")
   stream.accept_waveform(sample_rate, samples[:, 0])
   recognizer.decode_stream(stream)
   print(stream.result.text)
