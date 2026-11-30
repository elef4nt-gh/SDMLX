from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from .contract import KREA2_TEXT_LAYERS


PREFIX = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
PREFIX_TOKENS = 34
SUFFIX_TOKENS = 5
OUTPUT_TOKENS = 512


def compact_text_position_ids(valid: mx.array) -> mx.array:
    position_ids = mx.cumsum(valid.astype(mx.int32), axis=-1) - 1
    return mx.where(valid == 1, position_ids, mx.zeros_like(position_ids))


def tokenize_prompts(tokenizer, pad_token_id: int, prompts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    main_length = OUTPUT_TOKENS + PREFIX_TOKENS - SUFFIX_TOKENS
    suffix_ids = tokenizer.encode(SUFFIX).ids
    input_rows: list[list[int]] = []
    attention_rows: list[list[int]] = []
    for prompt in prompts:
        main_ids = tokenizer.encode(PREFIX + prompt).ids[:main_length]
        main_mask = [1] * len(main_ids)
        padding = main_length - len(main_ids)
        input_rows.append(main_ids + [pad_token_id] * padding + suffix_ids)
        attention_rows.append(main_mask + [0] * padding + [1] * len(suffix_ids))
    return np.asarray(input_rows, dtype=np.int32), np.asarray(attention_rows, dtype=np.int32)


def _source_files(path: str | Path) -> list[Path]:
    source = Path(path).expanduser()
    if source.is_file():
        return [source]
    files = sorted(file for file in source.glob("*.safetensors") if not file.name.startswith("._"))
    if not files:
        files = sorted(file for file in source.glob("**/*.safetensors") if not file.name.startswith("._"))
    if not files:
        raise FileNotFoundError(f"No Qwen3 text-encoder safetensors found under {source}")
    return files


def _normalize_key(key: str) -> str | None:
    prefixes = (
        "model.language_model.",
        "language_model.",
        "text_encoders.qwen3vl_4b.transformer.",
        "text_encoders.qwen3.transformer.",
        "model.",
    )
    normalized = key
    while any(normalized.startswith(prefix) for prefix in prefixes):
        normalized = next(normalized[len(prefix):] for prefix in prefixes if normalized.startswith(prefix))
    if normalized.startswith(("embed_tokens.", "layers.", "norm.")):
        return normalized
    return None


class Krea2TextConditioner:
    def __init__(self, weights_path: str, tokenizer_path: str):
        self.weights_path = weights_path
        self.vision = None  # Allocated only for image-grounded encoding.
        from tokenizers import Tokenizer

        from sdmlx_qwen_native.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import (
            Qwen3TextEncoder,
        )
        from .checkpoints import CheckpointSource

        tokenizer_source = Path(tokenizer_path).expanduser()
        tokenizer_file = tokenizer_source / "tokenizer.json" if tokenizer_source.is_dir() else tokenizer_source
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.pad_token_id = self.tokenizer.token_to_id("<|endoftext|>")
        if self.pad_token_id is None:
            raise RuntimeError("Krea 2 tokenizer is missing the <|endoftext|> padding token")
        prefix_count = len(self.tokenizer.encode(PREFIX).ids)
        suffix_count = len(self.tokenizer.encode(SUFFIX).ids)
        if prefix_count != PREFIX_TOKENS or suffix_count != SUFFIX_TOKENS:
            raise RuntimeError(
                "Krea 2 tokenizer contract mismatch: "
                f"prefix={prefix_count}/{PREFIX_TOKENS}, suffix={suffix_count}/{SUFFIX_TOKENS}"
            )

        self.model = Qwen3TextEncoder(
            num_hidden_layers=max(KREA2_TEXT_LAYERS),
            max_position_embeddings=262_144,
            rope_theta=5_000_000.0,
        )
        for layer in self.model.layers:
            layer.self_attn.sdmlx_use_native_sdpa_dtype = True

        expected = dict(tree_flatten(self.model.parameters(), destination={}))
        loaded: dict[str, mx.array] = {}
        source = CheckpointSource(weights_path)
        for raw_key in source.tensors:
            key = _normalize_key(raw_key)
            if key in expected:
                if key in loaded:
                    raise ValueError(f"Duplicate Krea encoder weight: {key}")
                value = mx.array(source.dense(raw_key)).astype(mx.bfloat16)
                if value.shape != expected[key].shape:
                    raise ValueError(f"Krea encoder shape mismatch: {raw_key}")
                mx.eval(value)
                loaded[key] = value
        # Hugging Face derives this RoPE buffer from config and does not store it.
        loaded.setdefault("rotary_emb.inv_freq", expected["rotary_emb.inv_freq"])
        missing = sorted(set(expected) - set(loaded))
        if missing:
            raise RuntimeError(
                "Krea 2 Qwen3 encoder is incomplete or incompatible; "
                f"missing {len(missing)} tensors, first: {missing[:5]}"
            )
        self.model.load_weights(list(loaded.items()), strict=True)
        mx.eval(self.model.parameters())

    def grounded(self, prompt, images, mode, system_prompt='', interrupt=lambda: None):
        from .grounding import encode_grounded
        return encode_grounded(self, prompt, images, mode, system_prompt, interrupt)

    def _prepare_model_inputs(
        self,
        input_ids: mx.array,
        valid: mx.array,
    ) -> tuple[mx.array, mx.array, tuple[mx.array, mx.array]]:
        hidden, attention_mask, _ = self.model._prepare_decoder_inputs(input_ids, valid)
        position_ids = compact_text_position_ids(valid)
        position_embeddings = self.model.rotary_emb(hidden, position_ids)
        return hidden, attention_mask, position_embeddings

    def __call__(self, prompts: list[str]) -> tuple[mx.array, mx.array]:
        input_ids, attention = tokenize_prompts(self.tokenizer, self.pad_token_id, prompts)
        ids = mx.array(input_ids)
        valid = mx.array(attention)

        hidden, attention_mask, position_embeddings = self._prepare_model_inputs(ids, valid)
        captured: dict[int, mx.array] = {}
        requested = set(KREA2_TEXT_LAYERS)
        for layer_index, layer in enumerate(self.model.layers, start=1):
            hidden, _ = layer(hidden, attention_mask, position_embeddings, past_key_value=None)
            if layer_index in requested:
                captured[layer_index] = hidden
        stacked = mx.stack([captured[index] for index in KREA2_TEXT_LAYERS], axis=2)
        stacked = stacked[:, PREFIX_TOKENS:]
        output_mask = valid[:, PREFIX_TOKENS:].astype(mx.bool_)
        if stacked.shape[1] != OUTPUT_TOKENS or output_mask.shape[1] != OUTPUT_TOKENS:
            raise RuntimeError(
                f"Krea 2 conditioner produced {stacked.shape[1]} tokens, expected {OUTPUT_TOKENS}"
            )
        stacked = stacked.astype(mx.bfloat16)
        mx.eval(stacked, output_mask)
        return stacked, output_mask
