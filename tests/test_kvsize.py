import pytest

from kvlimbo.kvsize import kv_shape_from_config, max_context

LLAMA_31_8B = {
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "num_key_value_heads": 8,
}

LLAMA_2_7B = {
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
}


def test_gqa():
    shape = kv_shape_from_config(LLAMA_31_8B)
    assert shape.num_kv_heads == 8
    assert shape.head_dim == 128
    assert shape.bytes_per_token() == 128 * 1024


def test_mha_falls_back_to_attention_heads():
    shape = kv_shape_from_config(LLAMA_2_7B)
    assert shape.num_kv_heads == 32
    assert shape.bytes_per_token() == 512 * 1024


def test_explicit_head_dim_wins():
    config = {**LLAMA_31_8B, "head_dim": 256}
    assert kv_shape_from_config(config).head_dim == 256


def test_text_config_is_used():
    shape = kv_shape_from_config({"text_config": LLAMA_31_8B})
    assert shape.num_layers == 32


def test_dtype():
    shape = kv_shape_from_config(LLAMA_31_8B)
    assert shape.bytes_per_token("fp8") == 64 * 1024
    assert shape.bytes_per_token("float32") == 256 * 1024


def test_mla_rejected():
    with pytest.raises(ValueError):
        kv_shape_from_config({**LLAMA_31_8B, "kv_lora_rank": 512})


def test_max_context():
    assert max_context({"max_position_embeddings": 4096}) == 4096
    assert max_context({"text_config": {"max_position_embeddings": 8192}}) == 8192
    assert max_context(LLAMA_31_8B) is None


@pytest.mark.parametrize(
    "extra",
    [
        {"layer_types": ["full_attention", "sliding_attention"]},
        {"sliding_window": 4096},
        {"linear_num_key_heads": 16},
    ],
)
def test_partial_context_models_rejected(extra):
    with pytest.raises(ValueError, match="not supported"):
        kv_shape_from_config({**LLAMA_31_8B, **extra})


@pytest.mark.parametrize(
    "extra",
    [
        {"layer_types": ["full_attention"] * 32},
        {"sliding_window": 131072, "use_sliding_window": False},
        {"sliding_window": None},
    ],
)
def test_unused_window_is_fine(extra):
    assert kv_shape_from_config({**LLAMA_31_8B, **extra}).bytes_per_token() == 128 * 1024


def test_missing_fields():
    with pytest.raises(ValueError, match="num_attention_heads or num_hidden_layers"):
        kv_shape_from_config({"n_head": 12})
