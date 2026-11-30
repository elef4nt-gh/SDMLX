from typing import List

from sdmlx_qwen_native.flux2_vae_keys import normalize_vae_key, normalize_vae_weight

from sdmlx_qwen_native.models.common.config.model_config import ModelConfig
from sdmlx_qwen_native.models.common.tokenizer import LanguageTokenizer
from sdmlx_qwen_native.models.common.weights.loading.weight_definition import ComponentDefinition, TokenizerDefinition
from sdmlx_qwen_native.models.flux2.weights.flux2_weight_mapping import Flux2WeightMapping


class Flux2KleinWeightDefinition:
    normalize_vae_key = staticmethod(normalize_vae_key)
    normalize_vae_weight = staticmethod(normalize_vae_weight)

    @staticmethod
    def get_components() -> List[ComponentDefinition]:
        return [
            ComponentDefinition(
                name="vae",
                hf_subdir="vae",
                precision=ModelConfig.precision,
                mapping_getter=Flux2WeightMapping.get_vae_mapping,
                key_transform=Flux2KleinWeightDefinition.normalize_vae_key,
                weight_transform=Flux2KleinWeightDefinition.normalize_vae_weight,
            ),
            ComponentDefinition(
                name="transformer",
                hf_subdir="transformer",
                precision=ModelConfig.precision,
                mapping_getter=Flux2WeightMapping.get_transformer_mapping,
            ),
            ComponentDefinition(
                name="text_encoder",
                hf_subdir="text_encoder",
                precision=ModelConfig.precision,
                mapping_getter=Flux2WeightMapping.get_text_encoder_mapping,
            ),
        ]

    @staticmethod
    def get_vae_component(
        *,
        hf_subdir: str = "vae",
        weight_files: list[str] | None = None,
    ) -> ComponentDefinition:
        return ComponentDefinition(
            name="vae",
            hf_subdir=hf_subdir,
            precision=ModelConfig.precision,
            mapping_getter=Flux2WeightMapping.get_vae_mapping,
            key_transform=Flux2KleinWeightDefinition.normalize_vae_key,
            weight_transform=Flux2KleinWeightDefinition.normalize_vae_weight,
            weight_files=weight_files,
            skip_quantization=True,
        )

    @staticmethod
    def get_tokenizers() -> List[TokenizerDefinition]:
        return [
            TokenizerDefinition(
                name="qwen3",
                hf_subdir="tokenizer",
                tokenizer_class="Qwen2TokenizerFast",
                encoder_class=LanguageTokenizer,
                max_length=512,
                use_chat_template=True,
                chat_template_kwargs={"enable_thinking": False},
                download_patterns=["tokenizer/**", "added_tokens.json", "chat_template.jinja"],
            ),
        ]

    @staticmethod
    def get_download_patterns() -> List[str]:
        return [
            "vae/*.safetensors",
            "vae/*.json",
            "transformer/*.safetensors",
            "transformer/*.json",
            "text_encoder/*.safetensors",
            "text_encoder/*.json",
            "tokenizer/**",
            "added_tokens.json",
            "chat_template.jinja",
        ]

    @staticmethod
    def quantization_predicate(path: str, module) -> bool:
        return hasattr(module, "to_quantized")
