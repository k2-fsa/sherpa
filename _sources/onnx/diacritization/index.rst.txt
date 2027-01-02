.. _onnx-diacritization:

Diacritization (Arabic Tashkeel)
================================

This section describes how to add Arabic diacritics (tashkeel) to plain Arabic
text with `sherpa-onnx`_ using the offline diacritization API.

At present, `sherpa-onnx`_ supports the **CATT (Context-Aware Transformer for
Tashkeel)** Encoder-Only ONNX model from
`abjadai/catt <https://github.com/abjadai/catt>`_, which consists of two ONNX
files:

  - ``encoder.onnx``: transformer encoder mapping character IDs to contextual
    hidden states.
  - ``decoder.onnx``: non-autoregressive classifier head predicting a tashkeel
    label for each character position.

The model implementation in `sherpa-onnx`_ is in:

  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/offline-diacritization.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/offline-diacritization-catt-impl.h>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/offline-catt-model.h>`_

Model format and behavior
-------------------------

`sherpa-onnx`_ preprocesses input text with ``TashkeelTokenizer`` before
running the CATT encoder and decoder:

  - **Text normalization**: ``CleanText`` first strips tatweel (``U+0640``),
    maps alef wasla (``U+0671``) to plain alef (``U+0627``), and decomposes
    only the four isolated lam-alef presentation ligatures (``U+FEF5``,
    ``U+FEF7``, ``U+FEF9``, ``U+FEFB``) into lam (``U+0644``) plus the
    corresponding alef variant (``U+0622``, ``U+0623``, ``U+0625``,
    ``U+0627``). Other characters are retained by ``CleanText`` only if they
    are ASCII space (``U+0020``), fall within ``U+0621``-``U+063A`` or
    ``U+0641``-``U+0652`` (standard Arabic letters and tashkeel marks), or are
    dagger alef (``U+0670``). All other characters, including non-isolated
    lam-alef forms (such as final lam-alef ``U+FEFC``), extended Arabic letters
    outside those ranges (such as ``U+06A4``), digits, Latin letters, and
    punctuation, are replaced with an ASCII space; ``CleanText`` then collapses
    consecutive spaces to one and trims leading and trailing spaces. Next,
    ``Encode`` strips dagger alef (``U+0670``) and ``SplitTashkeelFromText``
    strips tashkeel marks (``U+064B``-``U+0652``) without re-collapsing spaces,
    so a standalone dagger alef or tashkeel mark surrounded by spaces (for
    example ``ب ٰ ب``) can leave consecutive or edge space tokens in the model
    input. Unsupported characters are omitted before inference, and one
    appearing inside a word splits that word.
  - **Existing diacritics**: any existing tashkeel marks
    (``U+064B``-``U+0652``) in the input are stripped during tokenization and
    predicted fresh by the model; space positions are always assigned
    no-tashkeel (``<NT>``).
  - **Empty or tokenless inputs**: an empty input returns an empty string; an
    input that produces no tokens between BOS and EOS is returned unchanged
    without running model inference.

Quick start (CLI)
-----------------

Download and extract the pre-trained CATT Encoder-Only ONNX model:

.. code-block:: bash

   curl -fSL -O https://github.com/abjadai/catt/releases/download/v2/eo_model_onnx.zip
   unzip eo_model_onnx.zip -d catt_eo_model_onnx
   rm eo_model_onnx.zip

Run ``sherpa-onnx-offline-diacritization`` (adjust
``/path/to/sherpa-onnx/build/bin/sherpa-onnx-offline-diacritization`` to match
your build):

.. code-block:: bash

   /path/to/sherpa-onnx/build/bin/sherpa-onnx-offline-diacritization \
     --catt-encoder=./catt_eo_model_onnx/encoder.onnx \
     --catt-decoder=./catt_eo_model_onnx/decoder.onnx \
     'اللغة العربية من أقدم اللغات السامية'

You should see output similar to the following:

.. literalinclude:: ./code/catt-eo-output.txt

Python API
----------

``OfflineDiacritization`` is included in ``sherpa-onnx >= 2.0.0`` (see
:ref:`install_sherpa_onnx_python`, e.g., ``pip install sherpa-onnx``). After
downloading and extracting ``eo_model_onnx.zip`` into ``./catt_eo_model_onnx``:

.. code-block:: python

   import sherpa_onnx

   config = sherpa_onnx.OfflineDiacritizationConfig(
       model=sherpa_onnx.OfflineDiacritizationModelConfig(
           catt_encoder="./catt_eo_model_onnx/encoder.onnx",
           catt_decoder="./catt_eo_model_onnx/decoder.onnx",
           num_threads=1,
           debug=False,
           provider="cpu",
       ),
   )

   diacrt = sherpa_onnx.OfflineDiacritization(config)
   text = "اللغة العربية من أقدم اللغات السامية"
   print(diacrt.add_diacritics(text))

You can also run the upstream Python example directly from the directory where
``catt_eo_model_onnx`` was extracted:

.. code-block:: bash

   [ -d sherpa-onnx ] || git clone https://github.com/k2-fsa/sherpa-onnx
   python3 ./sherpa-onnx/python-api-examples/add-diacritics.py

C API
-----

See :ref:`sherpa-onnx-c-api` for building the C API library. Set
``config.model.catt_encoder`` and ``config.model.catt_decoder``, then free the
returned text with ``SherpaOfflineDiacritizationFreeText()``:

.. code-block:: c

   #include <stdint.h>
   #include <stdio.h>
   #include <string.h>

   #include "sherpa-onnx/c-api/c-api.h"

   int32_t main() {
     SherpaOnnxOfflineDiacritizationConfig config;
     memset(&config, 0, sizeof(config));
     config.model.catt_encoder = "./catt_eo_model_onnx/encoder.onnx";
     config.model.catt_decoder = "./catt_eo_model_onnx/decoder.onnx";
     config.model.num_threads = 1;
     config.model.debug = 0;
     config.model.provider = "cpu";

     const SherpaOnnxOfflineDiacritization *diacrt =
         SherpaOnnxCreateOfflineDiacritization(&config);
     if (diacrt == NULL) {
       fprintf(stderr, "Failed to create offline diacritization\n");
       return -1;
     }

     const char *text = "اللغة العربية من أقدم اللغات السامية";
     const char *out = SherpaOfflineDiacritizationAddDiacritics(diacrt, text);
     if (out == NULL) {
       fprintf(stderr, "Failed to add diacritics\n");
       SherpaOnnxDestroyOfflineDiacritization(diacrt);
       return -1;
     }

     fprintf(stdout, "%s\n", out);

     SherpaOfflineDiacritizationFreeText(out);
     SherpaOnnxDestroyOfflineDiacritization(diacrt);
     return 0;
   }

Configuration fields
--------------------

The command-line flags are ``--catt-encoder`` and ``--catt-decoder`` (plus
``--num-threads``, ``--debug``, and ``--provider``). The corresponding model
configuration fields across supported language bindings are:

.. list-table::
   :header-rows: 1

   * - API
     - Model config class / struct
     - Encoder / decoder fields
   * - C
     - ``SherpaOnnxOfflineDiacritizationModelConfig``
     - ``catt_encoder``, ``catt_decoder``
   * - C++, Python
     - ``OfflineDiacritizationModelConfig``
     - ``catt_encoder``, ``catt_decoder``
   * - Java (builder)
     - ``OfflineDiacritizationModelConfig.Builder``
     - ``setCattEncoder(...)``, ``setCattDecoder(...)``
   * - Kotlin
     - ``OfflineDiacritizationModelConfig``
     - ``cattEncoder``, ``cattDecoder``

Examples
--------

`sherpa-onnx`_ provides offline diacritization examples for:

  - **C++**:
    `<https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/offline-diacritization-cxx-api.cc>`_
  - **Python**:
    `<https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/add-diacritics.py>`_
  - **Java**:
    `<https://github.com/k2-fsa/sherpa-onnx/blob/master/java-api-examples/OfflineAddDiacritics.java>`_
    (see also :ref:`java-maven-diacritics`, :ref:`java-gradle-diacritics`, and
    :ref:`java-gradle-kts-diacritics`)
  - **Kotlin**:
    `<https://github.com/k2-fsa/sherpa-onnx/blob/master/kotlin-api-examples/test_offline_diacritization.kt>`_
