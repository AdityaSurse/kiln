"""Tests for kiln.tokenizer."""

import pytest

from kiln.tokenizer import Tokenizer
from kiln.tokenizer.base import Tokenizer as BaseTokenizer


class DummyByteTokenizer(Tokenizer):
    """Minimal concrete tokenizer for testing the abstract interface."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8")

    @property
    def vocab_size(self) -> int:
        return 256


def test_tokenizer_is_abstract() -> None:
    assert Tokenizer is BaseTokenizer
    with pytest.raises(TypeError):
        Tokenizer()  # type: ignore[abstract]


def test_incomplete_subclass_rejected() -> None:
    class MissingDecode(Tokenizer):
        def encode(self, text: str) -> list[int]:
            return []

        @property
        def vocab_size(self) -> int:
            return 0

    with pytest.raises(TypeError):
        MissingDecode()  # type: ignore[abstract]


def test_concrete_tokenizer_interface() -> None:
    tok = DummyByteTokenizer()
    assert tok.vocab_size == 256
    for sample in ["hello world", "café naïve", "🔥🚀", "नमस्ते दुनिया"]:
        ids = tok.encode(sample)
        assert isinstance(ids, list)
        assert all(isinstance(i, int) for i in ids)
        assert tok.decode(ids) == sample
