"""Model configuration dataclass, presets, and YAML serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class KilnConfig:
    """Configuration for a decoder-only Kiln transformer."""

    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    ffn_mult: float = 8.0 / 3.0
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if not (1 <= self.n_kv_heads <= self.n_heads):
            raise ValueError(
                f"n_kv_heads ({self.n_kv_heads}) must be in [1, n_heads={self.n_heads}]"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.ffn_mult <= 0:
            raise ValueError(f"ffn_mult must be positive, got {self.ffn_mult}")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.rope_theta <= 0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_kv_groups(self) -> int:
        return self.n_heads // self.n_kv_heads

    @property
    def ffn_dim(self) -> int:
        """SwiGLU hidden dimension rounded up to a multiple of 64."""
        raw = int(self.ffn_mult * self.d_model)
        return ((raw + 63) // 64) * 64

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KilnConfig:
        return cls(**data)

    def save_yaml(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load_yaml(cls, path: str | Path) -> KilnConfig:
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping in {in_path}, got {type(data).__name__}")
        return cls.from_dict(data)

    @classmethod
    def from_preset(cls, name: str) -> KilnConfig:
        if name not in PRESETS:
            available = ", ".join(sorted(PRESETS))
            raise KeyError(f"Unknown preset {name!r}. Available presets: {available}")
        return PRESETS[name]


PRESETS: dict[str, KilnConfig] = {
    # ~14.16M params with tied embeddings (4096 vocab)
    "kiln-tiny": KilnConfig(
        vocab_size=4096,
        d_model=384,
        n_layers=8,
        n_heads=6,
        n_kv_heads=2,
        ffn_mult=8.0 / 3.0,
        max_seq_len=512,
        rope_theta=10000.0,
        dropout=0.0,
        tie_embeddings=True,
    ),
    # ~49.30M params with tied embeddings (4096 vocab)
    "kiln-small": KilnConfig(
        vocab_size=4096,
        d_model=512,
        n_layers=16,
        n_heads=8,
        n_kv_heads=4,
        ffn_mult=8.0 / 3.0,
        max_seq_len=1024,
        rope_theta=10000.0,
        dropout=0.0,
        tie_embeddings=True,
    ),
}
