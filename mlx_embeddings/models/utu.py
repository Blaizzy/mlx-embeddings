from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union

import mlx.core as mx

from .base import BaseModelOutput, normalize_embeddings
from .pooling import pool_by_config
from .qwen3 import Model as Qwen3EmbeddingModel
from .qwen3 import ModelArgs as Qwen3ModelArgs


@dataclass
class ModelArgs(Qwen3ModelArgs):
    """Youtu-Embedding (UTU) uses the Qwen3 decoder layout (Llama + per-head q/k RMSNorm)."""

    model_type: str = "utu"
    pooling_config: Dict[str, Any] = field(
        default_factory=lambda: {"pooling_mode": "mean", "include_prompt": False}
    )


class Model(Qwen3EmbeddingModel):
    """Youtu-Embedding: Qwen3 decoder with mean pooling that can skip a prompt prefix."""

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: Optional[mx.array] = None,
        prompt_length: Optional[Union[int, mx.array]] = None,
    ) -> BaseModelOutput:
        """
        Args:
            input_ids: Token IDs, shape (batch_size, seq_len), right padded.
            attention_mask: Attention mask, shape (batch_size, seq_len).
            prompt_length: Number of leading tokens (instruction, incl. BOS) to
                exclude from the mean, as an int or one value per row. The
                tokens still take part in attention.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D, got shape {input_ids.shape}")
        if attention_mask is None:
            attention_mask = mx.ones(input_ids.shape, dtype=mx.int32)

        hidden = self.model(input_ids, attention_mask=attention_mask)
        pooled = pool_by_config(
            hidden.astype(mx.float32),
            attention_mask,
            self.config.pooling_config,
            prompt_length,
        )
        return BaseModelOutput(
            text_embeds=normalize_embeddings(pooled), last_hidden_state=hidden
        )
