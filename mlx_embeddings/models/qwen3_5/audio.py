"""WeMM-Embedding-Omni's audio tower: a Whisper encoder, a small Q-Former that reads
each 0.2 s window of encoder frames with one learned query, and a projection into
the language model's hidden size.

One 30 s chunk of 80 x 3000 log-mel features becomes 150 audio embeddings. Module
and parameter names follow the checkpoint's ``model.audio.*`` tensors.
"""

from typing import Any, Dict

import mlx.core as mx
import mlx.nn as nn

# Whisper encodes 30 s per chunk; after the stride-2 conv there are
# ``max_source_positions`` frames per chunk.
CHUNK_SECONDS = 30


class WhisperAttention(nn.Module):
    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dims // num_heads) ** -0.5
        self.q_proj = nn.Linear(dims, dims)
        self.k_proj = nn.Linear(dims, dims, bias=False)
        self.v_proj = nn.Linear(dims, dims)
        self.out_proj = nn.Linear(dims, dims)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape

        def heads(t):
            return t.reshape(B, L, self.num_heads, -1).transpose(0, 2, 1, 3)

        # Whisper scales the queries before the product.
        q = heads(self.q_proj(x) * self.scale)
        k = heads(self.k_proj(x))
        v = heads(self.v_proj(x))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class WhisperEncoderLayer(nn.Module):
    def __init__(self, dims: int, num_heads: int, ffn_dims: int):
        super().__init__()
        self.self_attn = WhisperAttention(dims, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(dims)
        self.fc1 = nn.Linear(dims, ffn_dims)
        self.fc2 = nn.Linear(ffn_dims, dims)
        self.final_layer_norm = nn.LayerNorm(dims)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))


class BertSelfAttention(nn.Module):
    def __init__(self, dims: int, num_heads: int, kv_dims: int):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dims // num_heads) ** -0.5
        self.query = nn.Linear(dims, dims)
        self.key = nn.Linear(kv_dims, dims)
        self.value = nn.Linear(kv_dims, dims)

    def __call__(self, x: mx.array, kv: mx.array) -> mx.array:
        B, L, _ = x.shape
        S = kv.shape[1]
        q = self.query(x).reshape(B, L, self.num_heads, -1).transpose(0, 2, 1, 3)
        k = self.key(kv).reshape(B, S, self.num_heads, -1).transpose(0, 2, 1, 3)
        v = self.value(kv).reshape(B, S, self.num_heads, -1).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return out.transpose(0, 2, 1, 3).reshape(B, L, -1)


class BertOutput(nn.Module):
    def __init__(self, in_dims: int, dims: int, eps: float):
        super().__init__()
        self.dense = nn.Linear(in_dims, dims)
        self.LayerNorm = nn.LayerNorm(dims, eps=eps)

    def __call__(self, hidden: mx.array, residual: mx.array) -> mx.array:
        return self.LayerNorm(self.dense(hidden) + residual)


class BertAttention(nn.Module):
    def __init__(self, dims: int, num_heads: int, kv_dims: int, eps: float):
        super().__init__()
        # Checkpoint name: ``attention.self.query``.
        setattr(self, "self", BertSelfAttention(dims, num_heads, kv_dims))
        self.output = BertOutput(dims, dims, eps)

    def __call__(self, x: mx.array, kv: mx.array = None) -> mx.array:
        attention = getattr(self, "self")
        return self.output(attention(x, x if kv is None else kv), x)


class BertIntermediate(nn.Module):
    def __init__(self, dims: int, ffn_dims: int):
        super().__init__()
        self.dense = nn.Linear(dims, ffn_dims)

    def __call__(self, x: mx.array) -> mx.array:
        return nn.gelu(self.dense(x))


class QFormerLayer(nn.Module):
    """A BERT layer on the query path only (the Q-Former has no text input here)."""

    def __init__(self, dims, num_heads, ffn_dims, kv_dims, eps, cross_attention):
        super().__init__()
        self.attention = BertAttention(dims, num_heads, dims, eps)
        if cross_attention:
            self.crossattention = BertAttention(dims, num_heads, kv_dims, eps)
        self.intermediate_query = BertIntermediate(dims, ffn_dims)
        self.output_query = BertOutput(ffn_dims, dims, eps)

    def __call__(self, queries: mx.array, encoder_states: mx.array) -> mx.array:
        queries = self.attention(queries)
        if "crossattention" in self:
            queries = self.crossattention(queries, encoder_states)
        return self.output_query(self.intermediate_query(queries), queries)


class QFormerEmbeddings(nn.Module):
    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.LayerNorm = nn.LayerNorm(dims, eps=eps)


class QFormerEncoder(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layer = layers


class QFormerBert(nn.Module):
    def __init__(self, config: Dict[str, Any], kv_dims: int):
        super().__init__()
        dims = config["hidden_size"]
        eps = config.get("layer_norm_eps", 1e-12)
        frequency = config.get("cross_attention_freq", 1)
        cross = config.get("add_cross_attention", True)
        self.embeddings = QFormerEmbeddings(dims, eps)
        self.encoder = QFormerEncoder(
            [
                QFormerLayer(
                    dims,
                    config["num_attention_heads"],
                    config["intermediate_size"],
                    kv_dims,
                    eps,
                    cross and i % frequency == 0,
                )
                for i in range(config["num_hidden_layers"])
            ]
        )


class QFormer(nn.Module):
    def __init__(self, config: Dict[str, Any], kv_dims: int):
        super().__init__()
        self.bert = QFormerBert(config, kv_dims)


class AudioEncoder(nn.Module):
    """``audio_config`` of a WeMM checkpoint -> (chunks, 80, 3000) features to
    (chunks * 150, out_hidden_size) audio embeddings.

    The tower always computes in float32, whatever dtype its weights are stored
    in: in bfloat16 its twelve Whisper layers build up large activations and the
    output drifts to cosine 0.999 of float32, which costs the final embedding up
    to 0.004 cosine. MLX promotes bfloat16 weights to float32 on the fly.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        dims = config["d_model"]
        qformer = config["qformer_config"]
        frames_per_second = config["max_source_positions"] / CHUNK_SECONDS
        self.window = round(frames_per_second * config.get("second_per_window", 0.2))
        stride = round(frames_per_second * config.get("second_stride", 0.2))
        if self.window != stride:
            raise ValueError("Overlapping audio windows are not supported.")
        self.conv1 = nn.Conv1d(config["num_mel_bins"], dims, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(dims, dims, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(config["max_source_positions"], dims)
        self.layers = [
            WhisperEncoderLayer(
                dims, config["encoder_attention_heads"], config["encoder_ffn_dim"]
            )
            for _ in range(config["encoder_layers"])
        ]
        self.layer_norm = nn.LayerNorm(dims)
        self.qformer = QFormer(qformer, qformer.get("encoder_width", dims))
        self.q_tokens = mx.zeros(
            (1, qformer.get("query_length", 1), qformer["hidden_size"])
        )
        self.audio_proj = nn.Linear(qformer["hidden_size"], qformer["out_hidden_size"])

    @staticmethod
    def sanitize(weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        """Audio tensors with the ``model.audio.`` prefix removed -> MLX layout."""
        sanitized = {}
        for key, value in weights.items():
            if key.endswith("position_ids"):
                continue
            # PyTorch Conv1d kernels are (out, in, k); MLX wants (out, k, in).
            if key in ("conv1.weight", "conv2.weight") and value.shape[-1] == 3:
                value = value.transpose(0, 2, 1)
            sanitized[key] = value
        return sanitized

    def __call__(self, features: mx.array) -> mx.array:
        x = features.astype(mx.float32).transpose(0, 2, 1)
        x = nn.gelu(self.conv1(x))
        x = nn.gelu(self.conv2(x))
        x = x + self.embed_positions.weight[: x.shape[1]].astype(x.dtype)
        for layer in self.layers:
            x = layer(x)
        x = self.layer_norm(x)

        # Non-overlapping windows over time, each read by the learned queries.
        B, T, C = x.shape
        windows = x.reshape(B * (T // self.window), self.window, C)
        queries = mx.broadcast_to(
            self.q_tokens.astype(x.dtype),
            (windows.shape[0],) + tuple(self.q_tokens.shape[1:]),
        )
        queries = self.qformer.bert.embeddings.LayerNorm(queries)
        for layer in self.qformer.bert.encoder.layer:
            queries = layer(queries, windows)
        out = self.audio_proj(queries)
        return out.reshape(-1, out.shape[-1])
