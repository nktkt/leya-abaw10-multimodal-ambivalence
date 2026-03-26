"""Tests for feature extractors."""

import torch

from leya.extractors.audio import AudioExtractor, SimplifiedMambaBlock
from leya.extractors.face import FaceExtractor, StatisticalPooling
from leya.extractors.scene import SceneExtractor
from leya.extractors.text import TextExtractor


class TestScene:
    def test_output_shape(self):
        model = SceneExtractor()
        x = torch.randn(2, 3, 16, 224, 224)
        out = model(x)
        assert out.shape == (2, 768)


class TestFace:
    def test_statistical_pooling(self):
        pool = StatisticalPooling()
        x = torch.randn(2, 30, 64)
        out = pool(x)
        assert out.shape == (2, 128)

    def test_output_shape(self):
        model = FaceExtractor()
        x = torch.randn(2, 30, 1280)
        out = model(x)
        assert out.shape == (2, 256)


class TestAudio:
    def test_mamba_block(self):
        block = SimplifiedMambaBlock(dim=64)
        x = torch.randn(2, 20, 64)
        out = block(x)
        assert out.shape == (2, 20, 64)

    def test_output_shape(self):
        model = AudioExtractor()
        x = torch.randn(2, 50, 1024)
        out = model(x)
        assert out.shape == (2, 256)


class TestText:
    def test_output_shape(self):
        model = TextExtractor()
        x = torch.randn(2, 768)
        out = model(x)
        assert out.shape == (2, 128)
