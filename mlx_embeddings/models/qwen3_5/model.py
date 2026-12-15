from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import mlx.core as mx
from mlx_vlm.models.qwen3_5 import Model as Qwen3_5Backbone
from mlx_vlm.models.qwen3_5 import ModelConfig, TextConfig, VisionConfig

from ..base import BaseModelArgs, BaseModelOutput, normalize_embeddings
from .audio import AudioEncoder

# The contrastive-loss temperature is a training-only tensor.
UNUSED_WEIGHT_PREFIXES = ("logit_scale",)
# Audio tower tensors: ``model.audio.*`` in the original checkpoint,
# ``audio_tower.*`` once converted.
AUDIO_WEIGHT_PREFIXES = ("model.audio.", "audio_tower.")


def build_qwen3_5_config(vlm_config: Dict[str, Any]) -> ModelConfig:
    base_config = dict(vlm_config)
    base_config["model_type"] = "qwen3_5"
    return ModelConfig.from_dict(base_config)


def last_non_padding_token(
    hidden_states: mx.array,
    attention_mask: Optional[mx.array],
) -> mx.array:
    if attention_mask is None:
        return hidden_states[:, -1]

    last_one_positions = mx.argmax(attention_mask[:, ::-1], axis=1)
    token_positions = attention_mask.shape[1] - last_one_positions - 1
    batch_positions = mx.arange(hidden_states.shape[0])
    return hidden_states[batch_positions, token_positions]


@dataclass
class ModelOutput(BaseModelOutput):
    pass


@dataclass
class ModelArgs(BaseModelArgs):
    text_config: Dict[str, Any]
    vision_config: Dict[str, Any]
    vlm_config: Dict[str, Any]
    model_type: str = "qwen3_5"
    normalize: bool = True
    embedding_dimension: Optional[int] = None
    matryoshka_dimensions: List[int] = field(default_factory=list)

    @classmethod
    def from_dict(cls, params):
        text_config_raw = dict(params.get("text_config", {}))
        vision_config_raw = dict(params.get("vision_config", {}))
        inference = params.get("embedding_inference", {}) or {}

        text_config = (
            asdict(TextConfig.from_dict(text_config_raw)) if text_config_raw else {}
        )
        vision_config = (
            asdict(VisionConfig.from_dict(vision_config_raw))
            if vision_config_raw
            else {}
        )

        return cls(
            text_config=text_config,
            vision_config=vision_config,
            vlm_config=dict(params),
            model_type=params.get("model_type", "qwen3_5"),
            normalize=params.get("normalize", True),
            embedding_dimension=params.get(
                "embedding_dimension", inference.get("embedding_dimension")
            ),
            matryoshka_dimensions=list(
                params.get("matryoshka_dimensions", params.get("mrl_dimensions", []))
            ),
        )


class Model(Qwen3_5Backbone):
    """Qwen3.5 (gated-delta + gated-attention hybrid with a Qwen3-VL vision tower)
    as a last-token embedding model, e.g. Tencent's WeMM-Embedding-Omni.

    Text, image, video and audio share one forward: vision features are scattered
    into the image/video pad tokens, audio features (Whisper encoder + Q-Former)
    into the audio pad tokens, positions use interleaved M-RoPE (audio tokens
    advance like text), and the embedding is the final hidden state of the last
    token (the ``<embedding>`` token for WeMM checkpoints).
    """

    def __init__(self, config: ModelArgs):
        self.args = config
        super().__init__(build_qwen3_5_config(config.vlm_config))
        audio_config = config.vlm_config.get("audio_config")
        self.audio_token_id = config.vlm_config.get("audio_token_id")
        if audio_config and self.audio_token_id is not None:
            self.audio_tower = AudioEncoder(audio_config)

    @property
    def visual(self):
        return self.vision_tower

    def _scatter_features(
        self,
        inputs_embeds: mx.array,
        input_ids: mx.array,
        features: mx.array,
        token_id: int,
    ) -> mx.array:
        inputs_embeds, _ = self.merge_input_ids_with_image_features(
            features.astype(inputs_embeds.dtype),
            inputs_embeds,
            input_ids,
            token_id,
            token_id,
        )
        return inputs_embeds

    def _scatter_vision_features(
        self,
        inputs_embeds: mx.array,
        input_ids: mx.array,
        pixel_values: mx.array,
        grid_thw: mx.array,
        token_id: int,
    ) -> mx.array:
        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        features, _ = self.vision_tower(pixel_values.astype(dtype), grid_thw)
        return self._scatter_features(inputs_embeds, input_ids, features, token_id)

    def get_inputs_embeds(
        self,
        input_ids: mx.array,
        pixel_values: Optional[mx.array] = None,
        pixel_values_videos: Optional[mx.array] = None,
        image_grid_thw: Optional[mx.array] = None,
        video_grid_thw: Optional[mx.array] = None,
        audio_features: Optional[mx.array] = None,
    ) -> mx.array:
        # The backbone takes a single pixel tensor; embedding batches may mix
        # images, videos and audio, so each modality is encoded and scattered on
        # its own.
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        if pixel_values is not None:
            inputs_embeds = self._scatter_vision_features(
                inputs_embeds,
                input_ids,
                pixel_values,
                image_grid_thw,
                self.config.image_token_id,
            )
        if pixel_values_videos is not None:
            inputs_embeds = self._scatter_vision_features(
                inputs_embeds,
                input_ids,
                pixel_values_videos,
                video_grid_thw,
                self.config.video_token_id,
            )
        if audio_features is not None:
            if "audio_tower" not in self:
                raise ValueError(
                    "This checkpoint has no audio tower, so it cannot embed audio."
                )
            inputs_embeds = self._scatter_features(
                inputs_embeds,
                input_ids,
                self.audio_tower(audio_features),
                self.audio_token_id,
            )
        return inputs_embeds

    def __call__(
        self,
        input_ids: mx.array = None,
        attention_mask: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        pixel_values: Optional[mx.array] = None,
        pixel_values_videos: Optional[mx.array] = None,
        image_grid_thw: Optional[mx.array] = None,
        video_grid_thw: Optional[mx.array] = None,
        audio_features: Optional[mx.array] = None,
        **kwargs,
    ) -> ModelOutput:
        del kwargs
        if input_ids is None:
            raise ValueError("`input_ids` is required for Qwen3.5 embeddings.")

        if inputs_embeds is None:
            inputs_embeds = self.get_inputs_embeds(
                input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                audio_features=audio_features,
            )

        if position_ids is None:
            position_ids, _ = self.language_model.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
            )

        # Causal model, right padding: the last real token never attends to the
        # padding after it, so the causal mask is all the pooled token needs.
        hidden_states = self.language_model.model(
            input_ids,
            inputs_embeds=inputs_embeds,
            cache=None,
            position_ids=position_ids,
        )

        pooled = last_non_padding_token(hidden_states, attention_mask)
        if self.args.embedding_dimension is not None:
            pooled = pooled[..., : self.args.embedding_dimension]
        # The reference pools in bfloat16 before normalising.
        pooled = pooled.astype(mx.bfloat16).astype(mx.float32)
        text_embeds = normalize_embeddings(pooled) if self.args.normalize else pooled

        return ModelOutput(
            last_hidden_state=hidden_states,
            pooler_output=pooled,
            text_embeds=text_embeds,
        )

    def embed(self, inputs, processor, dimension: Optional[int] = None, **kwargs):
        model_inputs = processor.prepare_embedding_inputs(inputs, **kwargs)
        embeddings = self(**model_inputs).text_embeds
        if dimension is not None:
            allowed = self.args.matryoshka_dimensions
            if allowed and dimension not in allowed:
                raise ValueError(
                    f"dimension must be one of the trained sizes {allowed}, "
                    f"got {dimension}"
                )
            embeddings = truncate_embeddings(embeddings, dimension)
        return embeddings

    def process(self, inputs, processor, **kwargs):
        if processor is None or not hasattr(processor, "prepare_embedding_inputs"):
            raise ValueError(
                "Qwen3.5 high-level processing requires the Qwen3.5 processor."
            )
        return self.embed(inputs, processor, **kwargs)

    def sanitize(self, weights):
        audio, rest = {}, {}
        for key, value in weights.items():
            if key.startswith(UNUSED_WEIGHT_PREFIXES):
                continue
            prefix = next((p for p in AUDIO_WEIGHT_PREFIXES if key.startswith(p)), None)
            if prefix is None:
                rest[key] = value
            else:
                audio[key[len(prefix) :]] = value
        weights = super().sanitize(rest)
        if "audio_tower" in self:
            if audio:
                audio = AudioEncoder.sanitize(audio)
                weights.update({f"audio_tower.{k}": v for k, v in audio.items()})
            else:
                # A conversion without the audio tower still loads for text,
                # image and video; audio inputs then raise a clear error.
                self.pop("audio_tower")
        return weights

    @property
    def quant_predicate(self):
        # The audio tower (108 M parameters) stays unquantized: it computes in
        # float32 to match the reference, and quantizing it would undo that.
        base = super().quant_predicate

        def predicate(path, module):
            if path.startswith("audio_tower"):
                return False
            return True if base is None else base(path, module)

        return predicate


def truncate_embeddings(embeddings: mx.array, dimension: int) -> mx.array:
    """Matryoshka truncation: keep the first ``dimension`` values and re-normalise."""
    if dimension <= 0 or dimension > embeddings.shape[-1]:
        raise ValueError(
            f"dimension must be between 1 and {embeddings.shape[-1]}, got {dimension}"
        )
    return normalize_embeddings(embeddings[..., :dimension])
