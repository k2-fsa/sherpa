.. _sherpa_onnx_vad:

VAD
===

We support `silero-vad`_ and `ten-vad`_ for voice activity detection.

`silero-vad`_ uses `MIT license <https://github.com/snakers4/silero-vad/blob/master/LICENSE>`_ while `ten-vad`_ uses a
`modified version <https://github.com/TEN-framework/ten-vad/blob/main/LICENSE>`_
of Apache License 2.0

Please read the license of the model before you use it.

To share one ``VoiceActivityDetector`` across multiple independent audio streams
with automatic input resampling, see :ref:`sherpa_onnx_vad_stream_api`.

.. toctree::
   :maxdepth: 7

   ./stream-api.rst
   ./silero-vad.rst
   ./ten-vad.rst
