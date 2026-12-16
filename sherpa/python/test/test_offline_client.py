#!/usr/bin/env python3

import asyncio
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


class FakeSocket:
    def __init__(self):
        self.messages = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def send(self, message):
        self.messages.append(message)

    async def recv(self):
        return "<EMPTY>"


class TestOfflineClient(unittest.TestCase):
    def test_first_channel(self):
        bin_dir = Path(__file__).resolve().parents[2] / "bin"
        wave = torch.tensor([[0.25, -0.5], [0.75, 0.0]])
        socket = FakeSocket()
        websockets = SimpleNamespace(connect=lambda url: socket)
        with patch("torchaudio.load", return_value=(wave, 16000)), patch.dict(
            "sys.modules", websockets=websockets
        ):
            run = runpy.run_path(str(bin_dir / "offline_client.py"))["run"]
            asyncio.run(run("localhost", 6006, ["stereo.wav"]))

        header, data, done = socket.messages
        expected = wave[0].numpy().tobytes()
        self.assertEqual(int.from_bytes(header, "little"), len(expected))
        self.assertEqual(data, expected)
        self.assertEqual(done, "Done")


if __name__ == "__main__":
    unittest.main()
