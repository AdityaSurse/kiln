"""Tests for kiln.model."""

from pathlib import Path

import pytest

from kiln.model import PRESETS, KilnConfig


def _expected_params(cfg: KilnConfig) -> int:
    emb = cfg.vocab_size * cfg.d_model
    attn = 2 * cfg.d_model * cfg.d_model + 2 * cfg.d_model * (cfg.n_kv_heads * cfg.head_dim)
    mlp = 3 * cfg.d_model * cfg.ffn_dim
    norms = 2 * cfg.d_model
    lm_head = 0 if cfg.tie_embeddings else emb
    return emb + cfg.n_layers * (attn + mlp + norms) + cfg.d_model + lm_head


def test_presets_exist_and_sizes() -> None:
    assert "kiln-tiny" in PRESETS
    assert "kiln-small" in PRESETS

    tiny = KilnConfig.from_preset("kiln-tiny")
    small = KilnConfig.from_preset("kiln-small")

    tiny_params = _expected_params(tiny)
    small_params = _expected_params(small)

    assert abs(tiny_params - 15_000_000) / 15_000_000 <= 0.10
    assert abs(small_params - 50_000_000) / 50_000_000 <= 0.10
    assert tiny.head_dim % 2 == 0
    assert small.head_dim % 2 == 0
    assert tiny.n_kv_heads < tiny.n_heads
    assert small.n_kv_heads < small.n_heads


def test_config_yaml_round_trip(tmp_path: Path) -> None:
    cfg = KilnConfig.from_preset("kiln-tiny")
    yaml_path = tmp_path / "tiny.yaml"
    cfg.save_yaml(yaml_path)
    loaded = KilnConfig.load_yaml(yaml_path)
    assert loaded == cfg


def test_repo_config_yamls_match_presets() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for name, preset in PRESETS.items():
        loaded = KilnConfig.load_yaml(repo_root / "configs" / f"{name}.yaml")
        assert loaded == preset


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible by n_heads"):
        KilnConfig(d_model=100, n_heads=6, n_kv_heads=2)

    with pytest.raises(ValueError, match="must be even for RoPE"):
        KilnConfig(d_model=30, n_heads=6, n_kv_heads=2)

    with pytest.raises(ValueError, match="divisible by n_kv_heads"):
        KilnConfig(d_model=64, n_heads=8, n_kv_heads=3)

    with pytest.raises(ValueError, match="dropout"):
        KilnConfig(dropout=1.0)

    with pytest.raises(KeyError, match="Unknown preset"):
        KilnConfig.from_preset("does-not-exist")
