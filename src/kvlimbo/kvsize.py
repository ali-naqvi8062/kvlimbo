from dataclasses import dataclass

DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "fp8": 1}


@dataclass(frozen=True)
class KVShape:
    num_layers: int
    num_kv_heads: int
    head_dim: int

    def bytes_per_token(self, dtype: str = "bfloat16") -> int:
        # one K and one V vector per layer per kv head
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * DTYPE_BYTES[dtype]


def _keeps_full_context(config: dict) -> bool:
    if any(t != "full_attention" for t in config.get("layer_types") or []):
        return False
    # some configs set a window but leave it switched off
    if config.get("sliding_window") and config.get("use_sliding_window", True):
        return False
    return not any(k.startswith(("linear_num_", "mamba_")) for k in config)


def kv_shape_from_config(config: dict) -> KVShape:
    # multimodal configs keep the language model under text_config
    config = config.get("text_config", config)

    if "kv_lora_rank" in config:
        raise ValueError("MLA models (DeepSeek-style) are not supported yet")

    if not _keeps_full_context(config):
        raise ValueError("models with sliding window or linear attention layers are not supported yet")

    missing = {"num_attention_heads", "num_hidden_layers"} - config.keys()
    if missing:
        raise ValueError(f"config.json has no {' or '.join(sorted(missing))}")

    num_heads = config["num_attention_heads"]
    return KVShape(
        num_layers=config["num_hidden_layers"],
        num_kv_heads=config.get("num_key_value_heads") or num_heads,
        head_dim=config.get("head_dim") or config["hidden_size"] // num_heads,
    )


def max_context(config: dict) -> int | None:
    return config.get("text_config", config).get("max_position_embeddings")
