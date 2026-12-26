VoxLock Python API
==================

This page describes how to use the Python API for VoxLock target-speaker voice
isolation with `sherpa-onnx`_.

See :ref:`install_sherpa_onnx_python` for how to install the Python package of
`sherpa-onnx`_.

The following is a quick way to do that::

  pip install sherpa-onnx soundfile

Download models
---------------

Download and extract the int8 model archive and test wave files:

.. code-block:: bash

   wget https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2
   tar xvf sherpa-onnx-voxlock-int8.tar.bz2

See :doc:`./voxlock` for the float32 archive and individual VoxLock 1.2.0
exports.

Offline speech enhancement
--------------------------

The following example uses ``OfflineSpeechDenoiserVoxLockModelConfig`` and
``OfflineSpeechDenoiser``. Set ``voice_sample`` to a wave file with at least
3 seconds of the target speaker's voice, or omit it to let VoxLock enroll from
the loudest 3 seconds in the first 15 seconds of the input (inputs shorter than
3 seconds after resampling are returned unchanged; see
:ref:`voxlock-voice-sample`):

.. code-block:: python

   import numpy as np
   import sherpa_onnx
   import soundfile as sf


   def load_audio(filename: str):
       samples, sample_rate = sf.read(
           filename,
           always_2d=True,
           dtype="float32",
       )
       samples = np.ascontiguousarray(samples[:, 0])
       return samples, sample_rate


   config = sherpa_onnx.OfflineSpeechDenoiserConfig(
       model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
           voxlock=sherpa_onnx.OfflineSpeechDenoiserVoxLockModelConfig(
               enroll_model="./sherpa-onnx-voxlock-int8/enroll.onnx",
               chunk_model="./sherpa-onnx-voxlock-int8/chunk_int8.onnx",
               voice_sample="./sherpa-onnx-voxlock-int8/test_wavs/en-voice-sample-f.wav",
           ),
           num_threads=1,
           debug=False,
           provider="cpu",
       )
   )

   assert config.validate(), config

   denoiser = sherpa_onnx.OfflineSpeechDenoiser(config)
   samples, sample_rate = load_audio(
       "./sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav"
   )
   denoised = denoiser.run(samples, sample_rate)

   sf.write(
       "./voxlock-enhanced-with-voice-sample-16k.wav",
       denoised.samples,
       denoised.sample_rate,
   )
   print(
       f"Saved to ./voxlock-enhanced-with-voice-sample-16k.wav at "
       f"{denoised.sample_rate} Hz"
   )

You can also run the upstream offline examples directly from the directory
where ``sherpa-onnx-voxlock-int8`` was extracted:

.. code-block:: bash

   git clone https://github.com/k2-fsa/sherpa-onnx
   python3 ./sherpa-onnx/python-api-examples/offline-speech-enhancement-voxlock.py
   python3 ./sherpa-onnx/python-api-examples/offline-speech-enhancement-voxlock-with-voice-sample.py

The example scripts are available at

  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-speech-enhancement-voxlock.py>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-speech-enhancement-voxlock-with-voice-sample.py>`_

Online streaming speech enhancement
-----------------------------------

The Python API also provides ``OnlineSpeechDenoiser``. The following example
feeds one model frame shift at a time and calls ``flush()`` at the end of the
stream to retrieve the remaining tail samples and reset the denoiser state:

.. code-block:: python

   import numpy as np
   import sherpa_onnx
   import soundfile as sf


   def load_audio(filename: str):
       samples, sample_rate = sf.read(
           filename,
           always_2d=True,
           dtype="float32",
       )
       samples = np.ascontiguousarray(samples[:, 0])
       return samples, sample_rate


   config = sherpa_onnx.OnlineSpeechDenoiserConfig(
       model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
           voxlock=sherpa_onnx.OfflineSpeechDenoiserVoxLockModelConfig(
               enroll_model="./sherpa-onnx-voxlock-int8/enroll.onnx",
               chunk_model="./sherpa-onnx-voxlock-int8/chunk_int8.onnx",
               voice_sample="./sherpa-onnx-voxlock-int8/test_wavs/en-voice-sample-f.wav",
           ),
           num_threads=1,
           debug=False,
           provider="cpu",
       )
   )

   assert config.validate(), config

   denoiser = sherpa_onnx.OnlineSpeechDenoiser(config)
   samples, sample_rate = load_audio(
       "./sherpa-onnx-voxlock-int8/test_wavs/en-combined.wav"
   )
   output = []

   for start in range(0, len(samples), denoiser.frame_shift_in_samples):
       chunk = samples[start : start + denoiser.frame_shift_in_samples]
       denoised = denoiser.run(chunk, sample_rate)
       output.append(np.asarray(denoised.samples, dtype=np.float32))

   output.append(np.asarray(denoiser.flush().samples, dtype=np.float32))
   enhanced = np.concatenate(output) if output else np.empty(0, dtype=np.float32)

   sf.write(
       "./voxlock-enhanced-online-with-voice-sample-16k.wav",
       enhanced,
       denoiser.sample_rate,
   )

The streaming denoiser resamples input to 16 kHz when necessary. Keep the input
sample rate constant until ``flush()`` or ``reset()``. When ``voice_sample`` is
omitted, audio passes through unchanged while VoxLock accumulates 10 ms frames
at least 10 dB above its estimated noise floor until 3 seconds (300 frames) are
collected; if too few frames meet that threshold, audio stays unisolated. The
``run()`` call that completes enrollment returns its input unchanged, and
isolation begins on the following call.

You can also run the upstream streaming examples directly from the directory
where ``sherpa-onnx-voxlock-int8`` was extracted (clone ``sherpa-onnx`` first
if you have not already):

.. code-block:: bash

   git clone https://github.com/k2-fsa/sherpa-onnx
   python3 ./sherpa-onnx/python-api-examples/online-speech-enhancement-voxlock.py
   python3 ./sherpa-onnx/python-api-examples/online-speech-enhancement-voxlock-with-voice-sample.py

The streaming example sources are available at

  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/online-speech-enhancement-voxlock.py>`_
  - `<https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/online-speech-enhancement-voxlock-with-voice-sample.py>`_
