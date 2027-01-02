VoxLock C API
=============

This page describes how to use VoxLock target-speaker voice isolation with the
C API of `sherpa-onnx`_.

See :ref:`sherpa-onnx-c-api` for how to build `sherpa-onnx`_.

Offline speech enhancement
--------------------------

`sherpa-onnx`_ provides ready-to-build offline examples with and without a
reference voice sample:

.. code-block:: bash

   cd /tmp
   git clone https://github.com/k2-fsa/sherpa-onnx
   cd sherpa-onnx

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
   tar xvf sherpa-onnx-voxlock-int8.tar.bz2

   mkdir build
   cd build

   cmake \
     -DSHERPA_ONNX_ENABLE_C_API=ON \
     -DBUILD_SHARED_LIBS=ON \
     -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_INSTALL_PREFIX=./install \
     ..

   make -j2 install
   cd ..

   gcc -o speech-enhancement-voxlock-with-voice-sample-c-api \
     ./c-api-examples/speech-enhancement-voxlock-with-voice-sample-c-api.c \
     -I ./build/install/include \
     -L ./build/install/lib \
     -l sherpa-onnx-c-api \
     -l onnxruntime

   export LD_LIBRARY_PATH=$PWD/build/install/lib:$LD_LIBRARY_PATH
   export DYLD_LIBRARY_PATH=$PWD/build/install/lib:$DYLD_LIBRARY_PATH

   ./speech-enhancement-voxlock-with-voice-sample-c-api

The offline example sources are available at

  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/speech-enhancement-voxlock-c-api.c>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/speech-enhancement-voxlock-with-voice-sample-c-api.c>`_

The core offline configuration is shown below:

.. code-block:: c

   #include <stdint.h>
   #include <stdio.h>
   #include <string.h>

   #include "sherpa-onnx/c-api/c-api.h"

   int32_t main() {
     SherpaOnnxOfflineSpeechDenoiserConfig config;
     memset(&config, 0, sizeof(config));

     config.model.voxlock.enroll_model =
         "./sherpa-onnx-voxlock-int8/enroll.onnx";
     config.model.voxlock.chunk_model =
         "./sherpa-onnx-voxlock-int8/chunk_int8.onnx";
     config.model.voxlock.voice_sample =
         "./sherpa-onnx-voxlock-int8/test_wavs/en-voice-sample-f.wav";
     config.model.num_threads = 1;
     config.model.debug = 0;
     config.model.provider = "cpu";

     const SherpaOnnxOfflineSpeechDenoiser *sd =
         SherpaOnnxCreateOfflineSpeechDenoiser(&config);
     if (sd == NULL) {
       fprintf(stderr, "Failed to create offline speech denoiser\n");
       return -1;
     }

     const SherpaOnnxWave *wave = SherpaOnnxReadWave(
         "./sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav");
     if (wave == NULL) {
       SherpaOnnxDestroyOfflineSpeechDenoiser(sd);
       fprintf(stderr, "Failed to read input wave\n");
       return -1;
     }

     const SherpaOnnxDenoisedAudio *denoised =
         SherpaOnnxOfflineSpeechDenoiserRun(
             sd, wave->samples, wave->num_samples, wave->sample_rate);
     if (denoised == NULL) {
       SherpaOnnxFreeWave(wave);
       SherpaOnnxDestroyOfflineSpeechDenoiser(sd);
       fprintf(stderr, "Failed to run offline speech denoiser\n");
       return -1;
     }

     int32_t ok = SherpaOnnxWriteWave(
         denoised->samples, denoised->n, denoised->sample_rate,
         "./voxlock-enhanced-with-voice-sample-16k.wav");

     SherpaOnnxDestroyDenoisedAudio(denoised);
     SherpaOnnxFreeWave(wave);
     SherpaOnnxDestroyOfflineSpeechDenoiser(sd);
     if (!ok) {
       fprintf(stderr, "Failed to write output wave\n");
       return -1;
     }
     return 0;
   }

Leave ``config.model.voxlock.voice_sample`` as ``NULL`` (zero-initialized) to
enroll automatically from the loudest 3 seconds within the first 15 seconds of
the input audio (inputs shorter than 3 seconds after resampling cannot provide
an enrollment sample and are returned unchanged, so other speakers remain
audible), or call
``SherpaOnnxOfflineSpeechDenoiserSetVoiceSample(sd, samples, n, sample_rate)``
to enroll from in-memory mono float32 PCM samples normalized to ``[-1, 1]``
(returns ``0`` on success and ``-1`` on error). See :ref:`voxlock-voice-sample`
for details.

Streaming speech enhancement
----------------------------

VoxLock is also available through the streaming denoiser C API:

  - ``SherpaOnnxOnlineSpeechDenoiserConfig``
  - ``SherpaOnnxCreateOnlineSpeechDenoiser()``
  - ``SherpaOnnxOnlineSpeechDenoiserRun()``
  - ``SherpaOnnxOnlineSpeechDenoiserFlush()``
  - ``SherpaOnnxOnlineSpeechDenoiserReset()``
  - ``SherpaOnnxOnlineSpeechDenoiserSetVoiceSample()``

The following example processes a wave file frame by frame and writes the
streaming output to ``voxlock-enhanced-online-with-voice-sample-16k.wav``:

.. code-block:: c

   #include <stdint.h>
   #include <stdio.h>
   #include <stdlib.h>
   #include <string.h>

   #include "sherpa-onnx/c-api/c-api.h"

   static int32_t AppendSamples(float **buffer, int32_t *size,
                                int32_t *capacity, const float *samples,
                                int32_t n) {
     if (n == 0) {
       return 1;
     }

     if (*size + n > *capacity) {
       int32_t new_capacity = *capacity == 0 ? n : *capacity * 2;
       while (new_capacity < *size + n) {
         new_capacity *= 2;
       }

       float *new_buffer =
           (float *)realloc(*buffer, new_capacity * sizeof(float));
       if (new_buffer == NULL) {
         return 0;
       }

       *buffer = new_buffer;
       *capacity = new_capacity;
     }

     memcpy(*buffer + *size, samples, n * sizeof(float));
     *size += n;
     return 1;
   }

   int32_t main() {
     SherpaOnnxOnlineSpeechDenoiserConfig config;
     memset(&config, 0, sizeof(config));

     config.model.voxlock.enroll_model =
         "./sherpa-onnx-voxlock-int8/enroll.onnx";
     config.model.voxlock.chunk_model =
         "./sherpa-onnx-voxlock-int8/chunk_int8.onnx";
     config.model.voxlock.voice_sample =
         "./sherpa-onnx-voxlock-int8/test_wavs/en-voice-sample-f.wav";
     config.model.num_threads = 1;
     config.model.debug = 0;
     config.model.provider = "cpu";

     const SherpaOnnxOnlineSpeechDenoiser *sd =
         SherpaOnnxCreateOnlineSpeechDenoiser(&config);
     if (sd == NULL) {
       fprintf(stderr, "Failed to create online speech denoiser\n");
       return -1;
     }

     const SherpaOnnxWave *wave = SherpaOnnxReadWave(
         "./sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav");
     if (wave == NULL) {
       SherpaOnnxDestroyOnlineSpeechDenoiser(sd);
       fprintf(stderr, "Failed to read input wave\n");
       return -1;
     }

     const int32_t frame_shift =
         SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples(sd);

     float *enhanced = NULL;
     int32_t num_enhanced = 0;
     int32_t capacity = 0;

     for (int32_t start = 0; start < wave->num_samples; start += frame_shift) {
       int32_t n = wave->num_samples - start;
       if (n > frame_shift) {
         n = frame_shift;
       }

       const SherpaOnnxDenoisedAudio *chunk =
           SherpaOnnxOnlineSpeechDenoiserRun(
               sd, wave->samples + start, n, wave->sample_rate);
       if (chunk == NULL) {
         continue;
       }

       if (!AppendSamples(&enhanced, &num_enhanced, &capacity,
                          chunk->samples, chunk->n)) {
         fprintf(stderr, "Failed to grow output buffer\n");
         SherpaOnnxDestroyDenoisedAudio(chunk);
         SherpaOnnxFreeWave(wave);
         SherpaOnnxDestroyOnlineSpeechDenoiser(sd);
         free(enhanced);
         return -1;
       }

       SherpaOnnxDestroyDenoisedAudio(chunk);
     }

     const SherpaOnnxDenoisedAudio *tail =
         SherpaOnnxOnlineSpeechDenoiserFlush(sd);
     if (tail != NULL) {
       if (!AppendSamples(&enhanced, &num_enhanced, &capacity,
                          tail->samples, tail->n)) {
         fprintf(stderr, "Failed to grow output buffer\n");
         SherpaOnnxDestroyDenoisedAudio(tail);
         SherpaOnnxFreeWave(wave);
         SherpaOnnxDestroyOnlineSpeechDenoiser(sd);
         free(enhanced);
         return -1;
       }
       SherpaOnnxDestroyDenoisedAudio(tail);
     }

     int32_t ok = SherpaOnnxWriteWave(
         enhanced, num_enhanced,
         SherpaOnnxOnlineSpeechDenoiserGetSampleRate(sd),
         "./voxlock-enhanced-online-with-voice-sample-16k.wav");

     free(enhanced);
     SherpaOnnxFreeWave(wave);
     SherpaOnnxDestroyOnlineSpeechDenoiser(sd);
     if (!ok) {
       fprintf(stderr, "Failed to write output wave\n");
       return -1;
     }
     return 0;
   }

The streaming example sources are available at

  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/online-speech-enhancement-voxlock-c-api.c>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/c-api-examples/online-speech-enhancement-voxlock-with-voice-sample-c-api.c>`_

.. note::

   ``SherpaOnnxOnlineSpeechDenoiserRun()`` can return ``NULL`` or zero samples
   until enough input audio has been buffered. Call
   ``SherpaOnnxOnlineSpeechDenoiserFlush()`` at the end of the stream to
   retrieve the final tail samples and reset the denoiser state. A successful
   call to ``SherpaOnnxOnlineSpeechDenoiserSetVoiceSample()`` clears the
   existing stream state without returning buffered tail samples, so call
   ``SherpaOnnxOnlineSpeechDenoiserFlush()`` and consume any remaining output
   before switching to a new voice sample.
