"""Abstract base class for Kiln tokenizers."""

from abc import ABC, abstractmethod


class Tokenizer(ABC):
    """Minimal interface shared by all Kiln tokenizers."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Encode a string into a list of token IDs."""

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        """Decode a list of token IDs back into a string."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Return the total vocabulary size."""
