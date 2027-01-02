VoxLock
=======

`VoxLock <https://github.com/arbazsiddiqui/voxlock>`_ is a target-speaker voice
isolation model released under the Apache-2.0 license. It keeps the voice of one
speaker (for example, the caller in a phone call) and removes competing voices
and background noise.

Unlike single-file denoisers such as GTCRN or DPDFNet, VoxLock consists of two
ONNX models:

  - An **enroll** model (``enroll.onnx`` / ``voxlock_enroll.onnx``) that runs
    once on a 3-second voice sample of the target speaker at 16 kHz.
  - A **chunk** model (``chunk_int8.onnx`` / ``chunk.onnx`` /
    ``voxlock_chunk*.onnx``) that runs on each audio chunk while carrying LSTM
    state from chunk to chunk.

In `sherpa-onnx`_, VoxLock supports both offline and online streaming speech
enhancement at a native sample rate of 16 kHz (512-sample FFT window,
128-sample hop length, 100 frames per chunk). Inputs at other sample rates are
resampled to 16 kHz automatically, and enhanced audio is returned at 16 kHz.

Pre-trained models
------------------

Ready-to-run model archives with bundled English and Chinese test wave files are
published in the
`speech-enhancement-models release <https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models>`_:

.. list-table::
   :header-rows: 1

   * - Archive
     - Enroll model
     - Chunk model
     - Precision
   * - ``sherpa-onnx-voxlock-int8.tar.bz2``
     - ``enroll.onnx``
     - ``chunk_int8.onnx``
     - int8 (LSTMs in 8-bit)
   * - ``sherpa-onnx-voxlock.tar.bz2``
     - ``enroll.onnx``
     - ``chunk.onnx``
     - fp32

Upstream individual ONNX files with `sherpa-onnx`_ metadata are also published
in the
`VoxLock v2 release <https://github.com/arbazsiddiqui/voxlock/releases/tag/sherpa-onnx-models-v2>`_
(VoxLock 1.2.0) and the
`VoxLock v1 release <https://github.com/arbazsiddiqui/voxlock/releases/tag/sherpa-onnx-models>`_
(VoxLock 1.1.1), sourced from
`Hugging Face <https://huggingface.co/arbazsiddiqui/voxlock>`_. Both 1.1.1 and
1.2.0 models are supported by `sherpa-onnx`_; 1.2.0 lowers per-chunk CPU usage
by precomputing voice-sample attention keys and values in the enroll model.

.. list-table::
   :header-rows: 1

   * - Precision
     - Enroll model
     - Chunk model
   * - int8 (LSTMs in 8-bit)
     - ``voxlock_enroll.onnx``
     - ``voxlock_chunk_int8.onnx``
   * - int8-full (LSTMs and matrix multiplies in 8-bit)
     - ``voxlock_enroll.onnx``
     - ``voxlock_chunk_int8_full.onnx``
   * - fp16 (float16 weights)
     - ``voxlock_enroll_fp16.onnx``
     - ``voxlock_chunk_fp16.onnx``
   * - fp32
     - ``voxlock_enroll.onnx``
     - ``voxlock_chunk.onnx``

Download pre-trained models
---------------------------

Download and extract the int8 archive (recommended for CPU inference):

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
   tar xvf sherpa-onnx-voxlock-int8.tar.bz2

Or download the float32 archive:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock.tar.bz2
   tar xvf sherpa-onnx-voxlock.tar.bz2

Each archive contains ``enroll.onnx``, ``chunk_int8.onnx`` (or ``chunk.onnx``),
and ``test_wavs/`` with mixed recordings and reference voice samples
(``en-combined.wav``, ``en-voice-sample-f.wav``, ``zh-combined.wav``,
``zh-voice-sample-f.wav``, and ``zh-voice-sample-m.wav``).

.. _voxlock-voice-sample:

Voice sample selection
----------------------

The ``voice_sample`` option (``--speech-denoiser-voxlock-voice-sample``) is
optional:

  - **With a voice sample**: pass a wave file containing at least 3 seconds of
    the target speaker's voice. From a longer file, VoxLock selects the loudest
    3 seconds within the first 30 seconds and isolates that speaker from the
    first output sample (streams of at most 256 samples at 16 kHz are too short
    for reflect padding and are returned unchanged on flush). A file that is
    shorter than 3 seconds or cannot be read is ignored as if empty.
  - **Without a voice sample (offline)**: VoxLock selects the loudest 3 seconds
    within the first 15 seconds of the input audio as the target speaker. If
    the resampled input is shorter than 3 seconds, no voice sample can be
    extracted and the input is returned unchanged (other speakers remain
    audible); provide a separate ``voice_sample`` for short recordings.
  - **Without a voice sample (online)**: VoxLock passes audio through unchanged
    while accumulating 10 ms frames whose energy is at least 10 dB above its
    estimated noise floor until 3 seconds (300 frames) are collected. If too
    few frames meet that threshold, audio continues passing through unchanged.
    The ``Run`` call that completes enrollment still returns its full input
    unchanged, and isolation begins on the following call.

The C and C++ APIs also support enrolling or updating the target speaker from
in-memory mono float32 PCM samples via
``SherpaOnnxOfflineSpeechDenoiserSetVoiceSample()`` /
``SherpaOnnxOnlineSpeechDenoiserSetVoiceSample()`` (and
``OfflineSpeechDenoiser::SetVoiceSample()`` /
``OnlineSpeechDenoiser::SetVoiceSample()`` in C++). If the resampled clip is
shorter than 3 seconds, the call fails and leaves any previous voice sample
unchanged. In online mode, a successful call clears the previous stream state
without returning buffered tail samples, so call ``Flush()`` and consume any
remaining output before setting a new voice sample.

Configuration fields
--------------------

The command-line options are ``--speech-denoiser-voxlock-enroll-model``,
``--speech-denoiser-voxlock-chunk-model``, and
``--speech-denoiser-voxlock-voice-sample``. The corresponding binding names
under the VoxLock model configuration are:

.. list-table::
   :header-rows: 1

   * - API
     - Enroll model
     - Chunk model
     - Voice sample
   * - C, C++, Python, Rust, Swift (C struct fields)
     - ``enroll_model``
     - ``chunk_model``
     - ``voice_sample``
   * - Dart / Flutter, JavaScript / WebAssembly / HarmonyOS, Kotlin, Swift (helper parameters)
     - ``enrollModel``
     - ``chunkModel``
     - ``voiceSample``
   * - .NET, Go, Pascal
     - ``EnrollModel``
     - ``ChunkModel``
     - ``VoiceSample``
   * - Java (builder)
     - ``setEnrollModel(String)``
     - ``setChunkModel(String)``
     - ``setVoiceSample(String)``

Command-line examples
---------------------

Offline isolation without a separate voice sample:

.. code-block:: bash

   ./build/bin/sherpa-onnx-offline-denoiser \
     --speech-denoiser-voxlock-enroll-model=./sherpa-onnx-voxlock-int8/enroll.onnx \
     --speech-denoiser-voxlock-chunk-model=./sherpa-onnx-voxlock-int8/chunk_int8.onnx \
     --input-wav=./sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav \
     --output-wav=./voxlock-enhanced-16k.wav

Offline isolation with a target speaker voice sample:

.. code-block:: bash

   ./build/bin/sherpa-onnx-offline-denoiser \
     --speech-denoiser-voxlock-enroll-model=./sherpa-onnx-voxlock-int8/enroll.onnx \
     --speech-denoiser-voxlock-chunk-model=./sherpa-onnx-voxlock-int8/chunk_int8.onnx \
     --speech-denoiser-voxlock-voice-sample=./sherpa-onnx-voxlock-int8/test_wavs/en-voice-sample-f.wav \
     --input-wav=./sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav \
     --output-wav=./voxlock-enhanced-with-voice-sample-16k.wav

Online streaming isolation (with optional ``--speech-denoiser-voxlock-voice-sample``):

.. code-block:: bash

   ./build/bin/sherpa-onnx-online-denoiser \
     --speech-denoiser-voxlock-enroll-model=./sherpa-onnx-voxlock-int8/enroll.onnx \
     --speech-denoiser-voxlock-chunk-model=./sherpa-onnx-voxlock-int8/chunk_int8.onnx \
     --speech-denoiser-voxlock-voice-sample=./sherpa-onnx-voxlock-int8/test_wavs/en-voice-sample-f.wav \
     --num-threads=2 \
     --chunk-duration-ms=80 \
     --input-wav=./sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav \
     --output-wav=./voxlock-enhanced-online-16k.wav

See :doc:`./voxlock-python-api` for Python usage and :doc:`./voxlock-c-api` for
C API examples.
