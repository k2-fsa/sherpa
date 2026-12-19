.. _sherpa_onnx_vad:

VAD
===

We support `silero-vad`_, `ten-vad`_, and `FireRedVAD`_ for voice activity detection.

`silero-vad`_ uses the `MIT license <https://github.com/snakers4/silero-vad/blob/master/LICENSE>`_,
`ten-vad`_ uses a `modified version <https://github.com/TEN-framework/ten-vad/blob/main/LICENSE>`_
of Apache License 2.0, and `FireRedVAD`_ uses the
`Apache License 2.0 <https://github.com/FireRedTeam/FireRedVAD/blob/main/LICENSE>`_.

Please read the license of the model before you use it.

To share one ``VoiceActivityDetector`` across multiple independent audio streams
with automatic input resampling, see :ref:`sherpa_onnx_vad_stream_api`.

.. toctree::
   :maxdepth: 7

   ./stream-api.rst
   ./silero-vad.rst
   ./ten-vad.rst
   ./firered-vad.rst
