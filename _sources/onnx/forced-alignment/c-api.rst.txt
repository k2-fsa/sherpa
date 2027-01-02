.. _sherpa-onnx-forced-alignment-c-api:

C API
=====

See :ref:`sherpa-onnx-c-api` for building the C API library
(``sherpa-onnx >= 2.0.2``).

Download and extract a model package from
:ref:`sherpa-onnx-forced-alignment-models` (for example
``english-mfa-v3.1.0.tar.bz2``), then configure
``SherpaOnnxForcedAlignerConfig`` and call ``SherpaOnnxCreateForcedAligner()``
and ``SherpaOnnxForcedAlignerCompute()``:

.. code-block:: c

   #include <stdint.h>
   #include <stdio.h>
   #include <string.h>

   #include "sherpa-onnx/c-api/c-api.h"

   int32_t main() {
     const char *model_dir = "./english-mfa-v3.1.0";
     const char *wav_filename = "./english-mfa-v3.1.0/en.wav";
     const char *text =
         "ask not what your country can do for you, "
         "ask what you can do for your country.";

     const SherpaOnnxWave *wave = SherpaOnnxReadWave(wav_filename);
     if (!wave) {
       fprintf(stderr, "Failed to read %s\n", wav_filename);
       return -1;
     }

     char lexicon[256];
     snprintf(lexicon, sizeof(lexicon), "%s/lexicon.txt", model_dir);

     SherpaOnnxForcedAlignerConfig config;
     memset(&config, 0, sizeof(config));
     config.model_dir = model_dir;
     config.lexicon = lexicon;

     SherpaOnnxForcedAligner *aligner = SherpaOnnxCreateForcedAligner(&config);
     if (!aligner) {
       fprintf(stderr, "Failed to create forced aligner\n");
       SherpaOnnxFreeWave(wave);
       return -1;
     }

     SherpaOnnxOfflineStream *stream =
         SherpaOnnxForcedAlignerCreateStream(aligner);
     if (!stream) {
       fprintf(stderr, "Failed to create offline stream\n");
       SherpaOnnxDestroyForcedAligner(aligner);
       SherpaOnnxFreeWave(wave);
       return -1;
     }
     // Optional per-stream overrides:
     // SherpaOnnxOfflineStreamSetOption(stream, "beam", "20");
     // SherpaOnnxOfflineStreamSetOption(stream, "retry_beam", "0");
     // SherpaOnnxOfflineStreamSetOption(stream, "debug", "1");

     SherpaOnnxAcceptWaveformOffline(stream, wave->sample_rate, wave->samples,
                                     wave->num_samples);

     const SherpaOnnxForcedAlignmentResult *result =
         SherpaOnnxForcedAlignerCompute(aligner, stream, text);

     int32_t rc = 0;
     if (!result || result->num_tiers == 0) {
       fprintf(stderr, "Forced alignment failed or produced an empty result\n");
       rc = -1;
     } else {
       printf("duration: %.3f seconds\n", result->duration);
       for (int32_t i = 0; i < result->num_tiers; ++i) {
         const SherpaOnnxForcedAlignmentTier *t = &result->tiers[i];
         printf("tier %s: %d intervals\n", t->name, t->num_intervals);
       }

       FILE *fp = fopen("en.TextGrid", "wb");
       if (!fp) {
         fprintf(stderr, "Failed to open en.TextGrid for writing\n");
         rc = -1;
       } else {
         if (fputs(result->textgrid, fp) == EOF) {
           fprintf(stderr, "Failed to write en.TextGrid\n");
           rc = -1;
         }
         if (fclose(fp) != 0) {
           fprintf(stderr, "Failed to close en.TextGrid\n");
           rc = -1;
         }
       }
     }

     if (result) {
       SherpaOnnxDestroyForcedAlignmentResult(result);
     }
     SherpaOnnxDestroyOfflineStream(stream);
     SherpaOnnxDestroyForcedAligner(aligner);
     SherpaOnnxFreeWave(wave);
     return rc;
   }

Notes on C API behavior:

  - **Zero-initialized options**: leaving numeric fields in
    ``config.options`` as ``0`` via ``memset`` selects the defaults
    (``beam=10.0``, ``retry_beam=40.0``, ``transition_scale=1.0``,
    ``self_loop_scale=0.1``, ``acoustic_scale=0.1``). To explicitly disable
    retries (``retry_beam=0``), set the per-stream option with
    ``SherpaOnnxOfflineStreamSetOption(stream, "retry_beam", "0")``.
  - **Return value and ownership**: ``SherpaOnnxForcedAlignerCompute()``
    returns ``NULL`` on null arguments or alignment exceptions, and returns a
    non-``NULL`` result with ``num_tiers == 0`` and an empty ``textgrid``
    string when alignment produces no tiers (for example, empty audio or all
    out-of-vocabulary tokens). Always free any non-``NULL`` result with
    ``SherpaOnnxDestroyForcedAlignmentResult()``.

Complete C and C++ examples in `sherpa-onnx`_:

  - `c-api-examples/forced-alignment-en-c-api.c <https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/forced-alignment-en-c-api.c>`_
  - `c-api-examples/forced-alignment-zh-c-api.c <https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/forced-alignment-zh-c-api.c>`_
  - `cxx-api-examples/forced-alignment-en-cxx-api.cc <https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/forced-alignment-en-cxx-api.cc>`_
  - `cxx-api-examples/forced-alignment-zh-cxx-api.cc <https://github.com/k2-fsa/sherpa-onnx/blob/master/cxx-api-examples/forced-alignment-zh-cxx-api.cc>`_
