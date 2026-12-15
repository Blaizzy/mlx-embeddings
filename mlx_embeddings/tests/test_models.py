#!/usr/bin/env python

"""Tests for `mlx_embeddings` package."""

import importlib.util
import os
import re
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

QWEN3_5_SPECIAL_TOKENS = {
    "<embedding>": 59,
    "<|image_pad|>": 63,
    "<|video_pad|>": 62,
    "<|vision_start|>": 61,
    "<|vision_end|>": 60,
    "<|audio_pad|>": 58,
    "<|audio_start|>": 57,
    "<|audio_end|>": 56,
    "<|im_start|>": 55,
    "<|im_end|>": 54,
}


class Qwen3_5DummyTokenizer:
    """Special tokens get the tiny config's ids; other characters get one id each
    (1..50). Records every encoded string."""

    pad_token_id = 0

    def __init__(self):
        self.prompts = []
        self.chars = {}
        self.split = re.compile(
            "(" + "|".join(re.escape(t) for t in QWEN3_5_SPECIAL_TOKENS) + ")"
        )

    def convert_tokens_to_ids(self, token):
        return QWEN3_5_SPECIAL_TOKENS[token]

    def get_added_vocab(self):
        return dict(QWEN3_5_SPECIAL_TOKENS)

    def encode(self, text, add_special_tokens=False):
        self.prompts.append(text)
        ids = []
        for piece in self.split.split(text):
            if piece in QWEN3_5_SPECIAL_TOKENS:
                ids.append(QWEN3_5_SPECIAL_TOKENS[piece])
                continue
            for char in piece:
                ids.append(ord(char) % 50 + 1)
                self.chars[ids[-1]] = char
        return ids

    def decode(self, ids, skip_special_tokens=False):
        names = {v: k for k, v in QWEN3_5_SPECIAL_TOKENS.items()}
        return "".join(
            (
                ""
                if skip_special_tokens and i in names
                else names.get(i, self.chars.get(i, "?"))
            )
            for i in ids
        )


def qwen3_5_audio_config():
    return {
        "d_model": 8,
        "encoder_attention_heads": 2,
        "encoder_ffn_dim": 16,
        "encoder_layers": 1,
        "num_mel_bins": 80,
        "max_source_positions": 1500,
        "second_per_window": 0.2,
        "second_stride": 0.2,
        "qformer_config": {
            "hidden_size": 8,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "num_hidden_layers": 2,
            "cross_attention_freq": 1,
            "add_cross_attention": True,
            "encoder_width": 8,
            "out_hidden_size": 16,
            "query_length": 1,
            "layer_norm_eps": 1e-12,
        },
    }


class TestModels(unittest.TestCase):
    def _qwen3_vl_variant_config(self, model_type, **extra):
        config = {
            "model_type": model_type,
            "text_config": {
                "model_type": "qwen3_vl_text",
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "intermediate_size": 32,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5,
                "head_dim": 8,
                "vocab_size": 32,
                "rope_theta": 1000.0,
                "max_position_embeddings": 128,
                "tie_word_embeddings": True,
                "rope_scaling": {"rope_type": "mrope", "mrope_section": [2, 1, 1]},
            },
            "vision_config": {
                "model_type": "qwen3_vl",
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "out_hidden_size": 16,
                "num_heads": 2,
                "patch_size": 2,
                "in_channels": 3,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 4,
                "deepstack_visual_indexes": [],
            },
            "image_token_id": 31,
            "video_token_id": 30,
            "vision_start_token_id": 29,
            "vision_end_token_id": 28,
            "vocab_size": 32,
            "yes_token_id": 3,
            "no_token_id": 4,
        }
        config.update(extra)
        return config

    def _qwen3_5_embedding_config(self, **extra):
        config = {
            "model_type": "qwen3_5",
            "architectures": ["WeMMEmbeddingOmniModel"],
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 16,
                "intermediate_size": 32,
                "linear_num_value_heads": 1,
                "linear_num_key_heads": 1,
                # The fused gated-delta kernel works on 32-wide key heads.
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "num_hidden_layers": 2,
                "full_attention_interval": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "rms_norm_eps": 1e-6,
                "vocab_size": 64,
                "max_position_embeddings": 128,
                "tie_word_embeddings": True,
                "rope_parameters": {
                    "rope_type": "default",
                    "mrope_section": [2, 1, 1],
                    "mrope_interleaved": True,
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                },
            },
            "vision_config": {
                "model_type": "qwen3_5",
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "out_hidden_size": 16,
                "num_heads": 2,
                "patch_size": 2,
                "in_channels": 3,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 4,
                "deepstack_visual_indexes": [],
            },
            "image_token_id": 63,
            "video_token_id": 62,
            "vision_start_token_id": 61,
            "vision_end_token_id": 60,
            "embedding_dimension": 16,
            "matryoshka_dimensions": [4, 8, 16],
            "vocab_size": 64,
        }
        config.update(extra)
        return config

    def _qwen3_5_model(self, audio=False):
        from mlx_embeddings.models import qwen3_5

        mx.random.seed(0)
        extra = (
            {"audio_config": qwen3_5_audio_config(), "audio_token_id": 58}
            if audio
            else {}
        )
        config = qwen3_5.ModelArgs.from_dict(self._qwen3_5_embedding_config(**extra))
        model = qwen3_5.Model(config)
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))
        model.eval()
        return model

    def model_test_runner(
        self,
        model,
        model_type,
        num_layers,
        last_hidden_state_is_sequence=True,
        text_embeds_is_sequence=False,
    ):
        self.assertEqual(model.config.model_type, model_type)
        if hasattr(model, "encoder"):
            self.assertEqual(len(model.encoder.layer), num_layers)
        elif hasattr(model, "model"):
            self.assertEqual(len(model.model.layers), num_layers)

        batch_size = 1
        seq_length = 5

        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        inputs = mx.array([[0, 1, 2, 3, 4]])
        outputs = model(inputs)
        self.assertEqual(outputs.last_hidden_state.dtype, mx.float32)

        # Verify last_hidden_state shape
        expected_hidden_shape = (
            (batch_size, seq_length, model.config.hidden_size)
            if last_hidden_state_is_sequence
            else (batch_size, model.config.hidden_size)
        )
        self.assertEqual(outputs.last_hidden_state.shape, expected_hidden_shape)

        output_dim = getattr(model.config, "out_features", model.config.hidden_size)

        # Verify text_embeds shape
        expected_embeds_shape = (
            (batch_size, seq_length, output_dim)
            if text_embeds_is_sequence
            else (batch_size, output_dim)
        )
        self.assertEqual(outputs.text_embeds.shape, expected_embeds_shape)
        self.assertEqual(outputs.text_embeds.dtype, mx.float32)

    def vlm_model_test_runner(self, model, model_type, num_layers):
        self.assertEqual(model.config.model_type, model_type)

        # Check layers based on model architecture
        if hasattr(model, "encoder"):
            self.assertEqual(len(model.encoder.layer), num_layers)
        # For SigLIP models, check vision and text layers separately
        elif model_type == "siglip":
            if (
                hasattr(model, "vision_model")
                and hasattr(model.vision_model, "vision_model")
                and hasattr(model.vision_model.vision_model, "encoder")
            ):
                self.assertEqual(
                    len(model.vision_model.vision_model.encoder.layers),
                    model.config.vision_config.num_hidden_layers,
                )
            if hasattr(model, "text_model") and hasattr(model.text_model, "encoder"):
                self.assertEqual(
                    len(model.text_model.encoder.layers),
                    model.config.text_config.num_hidden_layers,
                )

        batch_size = 1
        seq_length = 5

        # Convert model parameters to float32 for testing
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        # Test text-only input if supported
        if hasattr(model, "get_text_features") or not hasattr(model, "vision_config"):
            text_inputs = mx.array([[0, 1, 2, 3, 4]])
            attention_mask = mx.ones((batch_size, seq_length))

            if hasattr(model, "get_text_features"):
                text_outputs = model.get_text_features(text_inputs, attention_mask)
                self.assertIsNotNone(text_outputs)
                self.assertEqual(text_outputs.dtype, mx.float32)
            else:
                text_outputs = model(text_inputs)
                self.assertEqual(
                    text_outputs.last_hidden_state.shape,
                    (batch_size, seq_length, model.config.hidden_size),
                )
                self.assertEqual(text_outputs.last_hidden_state.dtype, mx.float32)

        # Test image-only input if supported
        if hasattr(model, "vision_config"):
            # Get image size from vision config
            image_size = model.vision_config.image_size
            # Create dummy image tensor [batch_size, height, width, channels]
            image_inputs = mx.random.normal((batch_size, 3, image_size, image_size))

            if hasattr(model, "get_image_features"):
                image_outputs = model.get_image_features(image_inputs)
                self.assertIsNotNone(image_outputs)
                self.assertEqual(image_outputs.dtype, mx.float32)
            elif hasattr(model, "encode_image"):
                image_outputs = model.encode_image(image_inputs)
                self.assertIsNotNone(image_outputs)
                self.assertEqual(image_outputs.dtype, mx.float32)

        # Test multimodal input if model supports both text and image
        text_inputs = mx.array([[0, 1, 2, 3, 4]])
        attention_mask = mx.ones((batch_size, seq_length))
        image_size = model.config.vision_config.image_size
        image_inputs = mx.random.normal((batch_size, 3, image_size, image_size))

        # Only try this if the model has a method that accepts both inputs
        multimodal_outputs = model(
            input_ids=text_inputs,
            attention_mask=attention_mask,
            pixel_values=image_inputs,
        )

        self.assertEqual(
            multimodal_outputs.text_model_output[0].shape,
            (batch_size, seq_length, model.config.text_config.hidden_size),
        )
        self.assertEqual(
            multimodal_outputs.vision_model_output[0].shape,
            (batch_size, image_size * 2, model.config.vision_config.hidden_size),
        )
        self.assertEqual(
            multimodal_outputs.text_embeds.shape,
            (batch_size, model.config.text_config.hidden_size),
        )
        self.assertEqual(
            multimodal_outputs.image_embeds.shape,
            (batch_size, model.config.vision_config.hidden_size),
        )
        self.assertEqual(multimodal_outputs.logits_per_image.shape, (batch_size, 1))
        self.assertEqual(multimodal_outputs.logits_per_text.shape, (batch_size, 1))

    def test_xlm_roberta_model(self):
        from mlx_embeddings.models import xlm_roberta

        config = xlm_roberta.ModelArgs(
            model_type="xlm-roberta",
            hidden_size=768,
            num_hidden_layers=12,
            intermediate_size=3072,
            num_attention_heads=12,
            max_position_embeddings=512,
            vocab_size=250002,
        )
        model = xlm_roberta.Model(config)

        self.model_test_runner(
            model,
            config.model_type,
            config.num_hidden_layers,
        )

    def test_bert_model(self):
        from mlx_embeddings.models import bert

        config = bert.ModelArgs(
            model_type="bert",
            hidden_size=384,
            num_hidden_layers=6,
            intermediate_size=1536,
            num_attention_heads=12,
            max_position_embeddings=512,
            vocab_size=30522,
        )
        model = bert.Model(config)

        self.model_test_runner(
            model,
            config.model_type,
            config.num_hidden_layers,
        )

    def test_lfm2_model(self):
        from mlx_embeddings.models import lfm2

        config = lfm2.ModelArgs(
            model_type="lfm2",
            hidden_size=1024,
            num_hidden_layers=16,
            num_attention_heads=16,
            num_key_value_heads=8,
            max_position_embeddings=128000,
            vocab_size=64402,
            norm_eps=1e-05,
            layer_types=[
                "conv",
                "conv",
                "full_attention",
                "conv",
                "conv",
                "full_attention",
                "conv",
                "conv",
                "full_attention",
                "conv",
                "full_attention",
                "conv",
                "full_attention",
                "conv",
                "full_attention",
                "conv",
            ],
            conv_bias=False,
            conv_L_cache=3,
            block_dim=1024,
            block_ff_dim=6656,
            block_multiple_of=256,
            block_ffn_dim_multiplier=1.0,
            block_auto_adjust_ff_dim=True,
            rope_theta=1000000.0,
            out_features=128,
        )
        model = lfm2.Model(config)

        self.model_test_runner(
            model,
            config.model_type,
            config.num_hidden_layers,
            text_embeds_is_sequence=True,
            last_hidden_state_is_sequence=True,
        )

    def test_modernbert_model_mask_token(self):
        from mlx_embeddings.models import modernbert

        config = modernbert.ModelArgs(
            architectures=["ModernBertForMaskedLM"],
            model_type="modernbert",
            hidden_size=768,
            num_hidden_layers=22,
            intermediate_size=1152,
            num_attention_heads=12,
            max_position_embeddings=8192,
            vocab_size=50368,
        )
        model = modernbert.Model(config)

        self.model_test_runner(
            model,
            config.model_type,
            config.num_hidden_layers,
            text_embeds_is_sequence=True,
            last_hidden_state_is_sequence=True,
        )

    def test_modernbert_model_embeddings(self):
        from mlx_embeddings.models import modernbert

        config = modernbert.ModelArgs(
            architectures=["ModernBertModel"],
            model_type="modernbert",
            hidden_size=768,
            num_hidden_layers=22,
            intermediate_size=1152,
            num_attention_heads=12,
            max_position_embeddings=8192,
            vocab_size=50368,
        )
        model = modernbert.Model(config)

        self.model_test_runner(
            model,
            config.model_type,
            config.num_hidden_layers,
            last_hidden_state_is_sequence=False,
            text_embeds_is_sequence=False,
        )

    def test_siglip_model(self):
        from mlx_embeddings.models import siglip

        config = siglip.ModelArgs(
            model_type="siglip",
            text_config=siglip.TextConfig(
                hidden_size=768,
                num_hidden_layers=12,
                intermediate_size=3072,
                num_attention_heads=12,
                max_position_embeddings=512,
                vocab_size=250002,
            ),
            vision_config=siglip.VisionConfig(
                hidden_size=768,
                num_hidden_layers=12,
                intermediate_size=3072,
                num_attention_heads=12,
                image_size=512,
                patch_size=16,
            ),
        )
        model = siglip.Model(config)

        self.vlm_model_test_runner(
            model,
            config.model_type,
            config.text_config.num_hidden_layers,
        )

    def test_siglip2_model(self):
        """Test SigLIP2 with new parameters including num_patches for dynamic resolution."""
        from mlx_embeddings.models import siglip

        # Test SigLIP2 with num_patches specified (new SigLIP2 feature)
        config = siglip.ModelArgs(
            model_type="siglip",
            text_config=siglip.TextConfig(
                hidden_size=768,
                num_hidden_layers=12,
                intermediate_size=3072,
                num_attention_heads=12,
                max_position_embeddings=64,
                vocab_size=32000,
            ),
            vision_config=siglip.VisionConfig(
                hidden_size=768,
                num_hidden_layers=12,
                intermediate_size=3072,
                num_attention_heads=12,
                image_size=512,  # Same as original SigLIP test
                patch_size=16,
                num_patches=1024,  # SigLIP2 feature: (512//16)**2 = 1024
                max_num_patches=1024,  # SigLIP2 naflex feature
            ),
        )
        model = siglip.Model(config)

        # Test basic functionality
        self.vlm_model_test_runner(
            model,
            config.model_type,
            config.text_config.num_hidden_layers,
        )

        # Test SigLIP2-specific features
        import mlx.core as mx

        batch_size = 2
        image_size = config.vision_config.image_size  # Use the config's image_size
        seq_len = 64

        # Test with pixel_attention_mask and spatial_shapes (SigLIP2 naflex features)
        pixel_values = mx.random.normal((batch_size, image_size, image_size, 3))
        input_ids = mx.array([[1, 2, 3, 4, 5] + [0] * (seq_len - 5)] * batch_size)
        attention_mask = mx.ones((batch_size, seq_len))

        # SigLIP2 specific parameters
        pixel_attention_mask = mx.ones((batch_size, image_size, image_size))
        spatial_shapes = mx.array([[image_size, image_size]] * batch_size)

        # Test forward pass with SigLIP2 parameters
        outputs = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
        )

        # Verify outputs have expected shapes
        self.assertIsNotNone(outputs.logits_per_image)
        self.assertIsNotNone(outputs.logits_per_text)
        self.assertEqual(outputs.logits_per_image.shape, (batch_size, batch_size))
        self.assertEqual(outputs.logits_per_text.shape, (batch_size, batch_size))

    def test_llama_nemotron_vl_text_only(self):
        from mlx_embeddings.models.llama_nemotron_vl.model import (
            Model as NemotronVLModel,
        )
        from mlx_embeddings.models.llama_nemotron_vl.model import (
            ModelArgs as NemotronVLModelArgs,
        )
        from mlx_embeddings.models.llama_nemotron_vl.model import (
            TextConfig,
            VisionConfig,
        )

        config = NemotronVLModelArgs(
            model_type="llama_nemotron_vl",
            hidden_size=64,
            vision_config=VisionConfig(
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=2,
                image_size=32,
                patch_size=16,
            ),
            llm_config=TextConfig(
                hidden_size=64,
                num_hidden_layers=2,
                intermediate_size=128,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=32,
                max_position_embeddings=128,
                vocab_size=1000,
            ),
            downsample_ratio=0.5,
            img_context_token_id=999,
        )
        model = NemotronVLModel(config)

        self.model_test_runner(
            model,
            config.model_type,
            config.llm_config.num_hidden_layers,
        )

    def test_llama_bidirec_model(self):
        from mlx_embeddings.models import llama_bidirec

        config = llama_bidirec.ModelArgs(
            model_type="llama_bidirec",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=128,
            vocab_size=1000,
            rms_norm_eps=1e-5,
            rope_theta=500000.0,
        )
        model = llama_bidirec.Model(config)

        self.model_test_runner(
            model,
            config.model_type,
            config.num_hidden_layers,
        )

    def test_openai_privacy_filter_model(self):
        from mlx_embeddings.models import openai_privacy_filter

        config = openai_privacy_filter.ModelArgs(
            model_type="openai_privacy_filter",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            sliding_window=16,
            max_position_embeddings=128,
            num_local_experts=4,
            num_experts_per_tok=2,
            rms_norm_eps=1e-5,
        )
        model = openai_privacy_filter.Model(config)
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        inputs = mx.array([[0, 1, 2, 3, 4]])
        outputs = model(inputs)

        self.assertEqual(outputs.last_hidden_state.shape, (1, 5, config.hidden_size))
        self.assertEqual(outputs.logits.shape, (1, 5, config.num_labels))
        self.assertEqual(outputs.last_hidden_state.dtype, mx.float32)

    def test_qwen3_model(self):
        from mlx_embeddings.models import qwen3

        config = qwen3.ModelArgs(
            model_type="qwen3",
            hidden_size=1024,
            num_hidden_layers=28,
            intermediate_size=3072,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=32768,
            vocab_size=151669,
            rope_theta=1000000,
        )
        model = qwen3.Model(config)

        self.model_test_runner(
            model,
            config.model_type,
            config.num_hidden_layers,
        )

    def test_qwen3_vl_model(self):
        from mlx_embeddings.models import qwen3_vl

        config = qwen3_vl.ModelArgs.from_dict(self._qwen3_vl_variant_config("qwen3_vl"))
        model = qwen3_vl.Model(config)
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        attention_mask = mx.ones((1, 4), dtype=mx.int32)
        outputs = model(
            input_ids=mx.array([[1, 2, 3, 4]], dtype=mx.int32),
            attention_mask=attention_mask,
        )

        self.assertEqual(outputs.last_hidden_state.shape, (1, 4, 16))
        self.assertEqual(outputs.text_embeds.shape, (1, 16))
        self.assertEqual(outputs.logits.shape, (1,))
        self.assertEqual(outputs.scores.shape, (1,))
        self.assertTrue(
            mx.allclose(mx.linalg.norm(outputs.text_embeds, axis=-1), mx.ones((1,)))
        )

    def test_qwen3_vl_model_multimodal(self):
        from mlx_embeddings.models import qwen3_vl

        config = qwen3_vl.ModelArgs.from_dict(self._qwen3_vl_variant_config("qwen3_vl"))
        model = qwen3_vl.Model(config)
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        pixel_values = mx.random.normal((4, 3, 2, 2, 2))
        outputs = model(
            input_ids=mx.array([[1, 31, 2]], dtype=mx.int32),
            attention_mask=mx.ones((1, 3), dtype=mx.int32),
            pixel_values=pixel_values,
            image_grid_thw=mx.array([[1, 2, 2]], dtype=mx.int32),
        )

        self.assertEqual(outputs.last_hidden_state.shape, (1, 3, 16))
        self.assertEqual(outputs.text_embeds.shape, (1, 16))
        self.assertTrue(mx.all(outputs.scores >= 0.0).item())
        self.assertTrue(mx.all(outputs.scores <= 1.0).item())

    def test_qwen3_vl_processor_formats_embedding_and_reranker_inputs(self):
        from mlx_embeddings.models import qwen3_vl

        hf_processor = MagicMock()
        hf_processor.tokenizer.padding_side = "right"
        hf_processor.image_processor = MagicMock()
        hf_processor.apply_chat_template.return_value = {
            "input_ids": np.array([[1, 2, 3]], dtype=np.int32),
            "attention_mask": np.array([[1, 1, 1]], dtype=np.int32),
        }

        processor = qwen3_vl.Processor(hf_processor)

        embedding_inputs = processor.prepare_embedding_inputs(
            {"text": "hello", "instruction": "Represent this"}
        )
        self.assertEqual(embedding_inputs["input_ids"].shape, (1, 3))
        self.assertEqual(hf_processor.tokenizer.padding_side, "right")
        embedding_conversation = hf_processor.apply_chat_template.call_args.args[0][0]
        self.assertEqual(
            embedding_conversation[0]["content"][0]["text"], "Represent this"
        )
        self.assertEqual(
            embedding_conversation[1]["content"][-1], {"type": "text", "text": "hello"}
        )

        reranker_inputs = processor.prepare_reranker_inputs(
            {
                "instruction": "Rank candidates",
                "query": {"text": "query"},
                "documents": [{"text": "doc"}],
            }
        )
        self.assertEqual(reranker_inputs["attention_mask"].shape, (1, 3))
        self.assertEqual(hf_processor.tokenizer.padding_side, "right")
        reranker_conversation = hf_processor.apply_chat_template.call_args.args[0][0]
        self.assertEqual(
            reranker_conversation[0]["content"][0]["text"],
            processor.reranking_system_prompt,
        )
        self.assertEqual(
            reranker_conversation[1]["content"][0]["text"],
            "<Instruct>: Rank candidates",
        )
        self.assertIn(
            {"type": "text", "text": "<Query>:"},
            reranker_conversation[1]["content"],
        )
        self.assertIn(
            {"type": "text", "text": "\n<Document>:"},
            reranker_conversation[1]["content"],
        )

    def test_qwen3_vl_processor_from_pretrained_uses_custom_loader(self):
        from mlx_embeddings.models import qwen3_vl

        class DummyTokenizer:
            def __init__(self):
                self.chat_template = "dummy-template"
                self.padding_side = "right"
                self.name_or_path = "dummy-model"

            def convert_tokens_to_ids(self, token):
                mapping = {
                    "<|image_pad|>": 1,
                    "<|video_pad|>": 2,
                    "<|vision_start|>": 3,
                    "<|vision_end|>": 4,
                }
                return mapping[token]

        dummy_tokenizer = DummyTokenizer()
        dummy_image_processor = MagicMock()
        dummy_image_processor.merge_size = 2
        dummy_auto_tokenizer = MagicMock()
        dummy_auto_tokenizer.from_pretrained.return_value = dummy_tokenizer
        dummy_auto_image_processor = MagicMock()
        dummy_auto_image_processor.from_pretrained.return_value = dummy_image_processor

        with (
            patch.object(
                qwen3_vl.processor,
                "AutoTokenizer",
                dummy_auto_tokenizer,
            ) as mock_tokenizer,
            patch.object(
                qwen3_vl.processor,
                "AutoImageProcessor",
                dummy_auto_image_processor,
            ) as mock_image_processor,
        ):
            processor = qwen3_vl.Processor.from_pretrained("dummy-model")

        mock_tokenizer.from_pretrained.assert_called_once()
        mock_image_processor.from_pretrained.assert_called_once()
        self.assertIs(processor.tokenizer, dummy_tokenizer)
        self.assertIs(processor.image_processor, dummy_image_processor)
        self.assertEqual(processor.processor.chat_template, "dummy-template")
        self.assertEqual(processor.processor.video_processor.merge_size, 2)

    def test_qwen3_vl_model_process_uses_high_level_processor_paths(self):
        from mlx_embeddings.models import qwen3_vl

        class DummyProcessor:
            def prepare_embedding_inputs(self, inputs, **kwargs):
                del inputs, kwargs
                return {
                    "input_ids": mx.array([[1, 2, 3]], dtype=mx.int32),
                    "attention_mask": mx.ones((1, 3), dtype=mx.int32),
                }

            def prepare_reranker_inputs(self, inputs, **kwargs):
                del kwargs
                return {
                    "input_ids": mx.array([[1, 2, 3]], dtype=mx.int32),
                    "attention_mask": mx.ones((1, 3), dtype=mx.int32),
                }

            def prepare_model_inputs(self, inputs, **kwargs):
                if isinstance(inputs, dict) and "documents" in inputs:
                    return self.prepare_reranker_inputs(inputs, **kwargs)
                return self.prepare_embedding_inputs(inputs, **kwargs)

        config = qwen3_vl.ModelArgs.from_dict(self._qwen3_vl_variant_config("qwen3_vl"))
        model = qwen3_vl.Model(config)
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        processor = DummyProcessor()

        embeddings = model.process([{"text": "hello"}], processor=processor)
        self.assertEqual(embeddings.shape, (1, 16))

        scores = model.process(
            {
                "query": {"text": "query"},
                "documents": [{"text": "doc 1"}],
            },
            processor=processor,
        )
        self.assertEqual(scores.shape, (1,))
        self.assertTrue(mx.all(scores >= 0.0).item())
        self.assertTrue(mx.all(scores <= 1.0).item())

    def test_qwen3_5_embedding_model(self):
        model = self._qwen3_5_model()
        self.assertEqual(len(model.language_model.model.layers), 2)

        input_ids = mx.array([[1, 2, 3, 4, 59]], dtype=mx.int32)
        outputs = model(input_ids=input_ids, attention_mask=mx.ones((1, 5)))

        self.assertEqual(outputs.last_hidden_state.shape, (1, 5, 16))
        self.assertEqual(outputs.text_embeds.shape, (1, 16))
        self.assertEqual(outputs.text_embeds.dtype, mx.float32)
        self.assertTrue(
            mx.allclose(mx.linalg.norm(outputs.text_embeds, axis=-1), mx.ones((1,)))
        )
        # Last-token pooling, rounded through bfloat16 as in the reference.
        expected = outputs.last_hidden_state[:, -1].astype(mx.bfloat16)
        self.assertTrue(mx.allclose(outputs.pooler_output, expected.astype(mx.float32)))

    def test_qwen3_5_embedding_model_right_padded_batch(self):
        model = self._qwen3_5_model()

        short = [5, 6, 59]
        long = [1, 2, 3, 4, 5, 6, 59]
        single = [
            model(input_ids=mx.array([ids], dtype=mx.int32)).text_embeds[0]
            for ids in (short, long)
        ]
        batch = model(
            input_ids=mx.array([short + [0] * 4, long], dtype=mx.int32),
            attention_mask=mx.array([[1] * 3 + [0] * 4, [1] * 7]),
        ).text_embeds

        self.assertTrue(mx.allclose(batch[0], single[0], atol=2e-3))
        self.assertTrue(mx.allclose(batch[1], single[1], atol=2e-3))

    def test_qwen3_5_embedding_model_image_and_video(self):
        model = self._qwen3_5_model()

        # One image (grid 1x2x2 -> 1 merged token) and one 2-frame video group.
        image_ids = [1, 61, 63, 60, 2, 59]
        video_ids = [1, 61, 7, 61, 62, 60, 60, 2, 59]
        image_ids = image_ids + [0] * (len(video_ids) - len(image_ids))
        outputs = model(
            input_ids=mx.array([image_ids, video_ids], dtype=mx.int32),
            attention_mask=mx.array([[1] * 6 + [0] * 3, [1] * 9]),
            pixel_values=mx.random.normal((4, 3 * 2 * 2 * 2)),
            image_grid_thw=mx.array([[1, 2, 2]], dtype=mx.int32),
            pixel_values_videos=mx.random.normal((4, 3 * 2 * 2 * 2)),
            video_grid_thw=mx.array([[1, 2, 2]], dtype=mx.int32),
        )

        self.assertEqual(outputs.last_hidden_state.shape, (2, 9, 16))
        self.assertEqual(outputs.text_embeds.shape, (2, 16))
        self.assertTrue(
            mx.allclose(mx.linalg.norm(outputs.text_embeds, axis=-1), mx.ones((2,)))
        )

    def test_qwen3_5_embedding_model_sanitize(self):
        model = self._qwen3_5_model()
        weights = {
            "model.language_model.embed_tokens.weight": mx.zeros((64, 16)),
            "model.language_model.norm.weight": mx.zeros((16,)),
            "model.language_model.layers.0.linear_attn.conv1d.weight": mx.zeros(
                (96, 1, 4)
            ),
            "model.visual.patch_embed.proj.weight": mx.zeros((16, 3, 2, 2, 2)),
            "model.audio.layers.0.fc1.weight": mx.zeros((4, 4)),
            "logit_scale.weight": mx.zeros(()),
            "mtp.fc.weight": mx.zeros((4, 4)),
        }

        sanitized = model.sanitize(weights)

        self.assertEqual(
            set(sanitized),
            {
                "language_model.model.embed_tokens.weight",
                "language_model.model.norm.weight",
                "language_model.model.layers.0.linear_attn.conv1d.weight",
                "vision_tower.patch_embed.proj.weight",
            },
        )
        self.assertEqual(
            sanitized["language_model.model.layers.0.linear_attn.conv1d.weight"].shape,
            (96, 4, 1),
        )
        self.assertEqual(
            sanitized["vision_tower.patch_embed.proj.weight"].shape, (16, 2, 2, 2, 3)
        )
        # Qwen3.5 checkpoints store RMSNorm weights as offsets from 1.
        self.assertTrue(
            mx.all(sanitized["language_model.model.norm.weight"] == 1.0).item()
        )

    def _qwen3_5_processor(self, **kwargs):
        from mlx_embeddings.models import qwen3_5

        options = dict(
            patch_size=2,
            merge_size=2,
            image_min_tokens=1,
            image_max_tokens=64,
            video_min_tokens_per_frame=1,
            video_max_tokens_per_frame=4,
        )
        options.update(kwargs)
        tokenizer = Qwen3_5DummyTokenizer()
        return qwen3_5.Processor(tokenizer, **options), tokenizer

    def test_qwen3_5_processor_builds_reference_prompts(self):
        from PIL import Image

        processor, tokenizer = self._qwen3_5_processor()
        frames = [Image.new("RGB", (16, 8), (i * 60, 0, 0)) for i in range(3)]
        batch = processor.prepare_embedding_inputs(
            [
                {"text": "hello \n", "instruction": "Find it"},
                {"image": np.zeros((12, 8, 3), dtype=np.uint8)},
                {"video": frames, "fps": 1.0},
            ]
        )

        text_prompt, image_prompt, video_prompt = tokenizer.prompts
        self.assertEqual(text_prompt, "<|im_start|>user\nFind it\nhello<|im_end|>")
        self.assertEqual(
            image_prompt,
            "<|im_start|>user<|vision_start|>"
            + "<|image_pad|>" * 6
            + "<|vision_end|><|im_end|>",
        )
        # 3 frames are padded to 4 (two groups), resized to 8x16 -> 2x4 merged
        # tokens, and each group is labelled with the mean of its frames'
        # timestamps (the padded frame repeats the last one).
        group = "<|vision_start|>" + "<|video_pad|>" * 2 + "<|vision_end|>"
        self.assertEqual(
            video_prompt,
            "<|im_start|>user<|vision_start|><0.5 seconds>"
            + group
            + "<2.0 seconds>"
            + group
            + "<|vision_end|><|im_end|>",
        )

        self.assertEqual(batch["image_grid_thw"].tolist(), [[1, 6, 4]])
        self.assertEqual(batch["pixel_values"].shape, (24, 3 * 2 * 2 * 2))
        self.assertEqual(batch["video_grid_thw"].tolist(), [[2, 2, 4]])
        self.assertEqual(batch["pixel_values_videos"].shape, (16, 3 * 2 * 2 * 2))
        lengths = [
            len(tokenizer.encode(p)) + 1
            for p in (text_prompt, image_prompt, video_prompt)
        ]
        self.assertEqual(batch["attention_mask"].sum(axis=1).tolist(), lengths)
        self.assertEqual(batch["input_ids"][0, lengths[0] - 1].item(), 59)
        self.assertEqual(batch["input_ids"][0, lengths[0]].item(), 0)

        # An image with a caption and an instruction, as the reference allows.
        tokenizer.prompts.clear()
        processor.prepare_embedding_inputs(
            {"image": frames[0], "text": "red", "instruction": "Match"}
        )
        self.assertEqual(
            tokenizer.prompts[0],
            "<|im_start|>user\nMatch<|vision_start|>"
            + "<|image_pad|>" * 8
            + "<|vision_end|>red<|im_end|>",
        )

        for bad in (
            {"image": frames[0], "video": frames},
            {"audio": np.zeros(16000, np.float32), "use_audio_in_video": True},
            {"video": frames, "audio": np.zeros(16000, np.float32)},
            {"text": "a", "colour": "red"},
        ):
            with self.assertRaises(ValueError):
                processor.prepare_embedding_inputs(bad)

    def test_qwen3_5_processor_newline_rule(self):
        processor, tokenizer = self._qwen3_5_processor()
        # The checkpoint's normalizer drops a newline that is followed by another
        # newline or ends the text before a special token.
        self.assertEqual(
            processor._encode_text("a\n\n\nb\n<|im_end|>\n<embedding>x\n"),
            tokenizer.encode("a\nb<|im_end|><embedding>x"),
        )

    def test_qwen3_5_processor_audio_and_mixed_inputs(self):
        from mlx_embeddings.models.qwen3_5 import media

        processor, tokenizer = self._qwen3_5_processor()
        t = np.arange(12 * 16000) / 16000
        wave = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

        batch = processor.prepare_embedding_inputs({"audio": wave}, return_tensors="np")
        # Standalone audio: one timestamp per 5 s of real audio; the padding of
        # the 30 s chunk joins the last group (25 + 25 + 10 + 90 tokens).
        pad = "<|audio_pad|>"
        self.assertEqual(
            tokenizer.prompts[-1],
            "<|im_start|>user<|audio_start|><0.0 seconds>"
            + pad * 25
            + "<5.0 seconds>"
            + pad * 25
            + "<10.0 seconds>"
            + pad * 100
            + "<|audio_end|><|im_end|>",
        )
        self.assertEqual(batch["audio_features"].shape, (1, 80, 3000))
        self.assertEqual(int((batch["input_ids"] == 58).sum()), 150)
        features, length = media.whisper_features(wave)
        self.assertEqual(length, 150)
        self.assertTrue(np.array_equal(batch["audio_features"], features))

        # (waveform, rate) is mixed down and resampled to 16 kHz.
        t44 = np.arange(2 * 44100) / 44100
        stereo = np.stack([np.sin(2 * np.pi * 440 * t44)] * 2, axis=1)
        resampled = media.to_mono_16k(stereo, 44100)
        self.assertEqual(resampled.shape, (32000,))
        batch = processor.prepare_embedding_inputs(
            {"audio": (stereo, 44100), "text": "a tone"}, return_tensors="np"
        )
        self.assertTrue(
            np.allclose(batch["audio_features"], media.whisper_features(resampled)[0])
        )

        # Interleaved message: inline audio has no timestamps.
        tokenizer.prompts.clear()
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        batch = processor.prepare_embedding_inputs(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            "Picture ",
                            {"type": "image", "image": image},
                            " and sound ",
                            {"audio": wave[:16000]},
                            " together",
                        ],
                    }
                ]
            },
            return_tensors="np",
        )
        self.assertEqual(
            tokenizer.prompts[0],
            "<|im_start|>user\nPicture<|vision_start|>"
            + "<|image_pad|>" * 4
            + "<|vision_end|>and sound<|audio_start|>"
            + pad * 150
            + "<|audio_end|>together<|im_end|>",
        )
        self.assertEqual(batch["image_grid_thw"].tolist(), [[1, 4, 4]])
        self.assertEqual(batch["audio_features"].shape, (1, 80, 3000))

        # Text next to standalone audio is cut to the text budget.
        processor.audio_text_token_limit = 80
        batch = processor.prepare_embedding_inputs(
            {"audio": wave, "text": "word " * 50}, return_tensors="np"
        )
        ids = batch["input_ids"][0]
        self.assertLessEqual(int((ids != 58).sum()), 80)
        self.assertGreater(int((ids != 58).sum()), 70)
        self.assertEqual(int((ids == 58).sum()), 150)

    @unittest.skipUnless(
        importlib.util.find_spec("soundfile") and importlib.util.find_spec("av"),
        "needs soundfile and av",
    )
    def test_qwen3_5_processor_decodes_audio_and_video_files(self):
        import av
        import soundfile as sf

        from mlx_embeddings.models.qwen3_5 import media

        processor, tokenizer = self._qwen3_5_processor()
        with tempfile.TemporaryDirectory() as tmp:
            t = np.arange(2 * 44100) / 44100
            stereo = np.stack(
                [np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 660 * t)], 1
            ).astype(np.float32)
            wav = os.path.join(tmp, "tone.wav")
            sf.write(wav, stereo, 44100, subtype="FLOAT")
            from_file = processor.prepare_embedding_inputs(
                {"audio": wav}, return_tensors="np"
            )
            from_array = processor.prepare_embedding_inputs(
                {"audio": (stereo, 44100)}, return_tensors="np"
            )
            self.assertTrue(
                np.allclose(
                    from_file["audio_features"],
                    from_array["audio_features"],
                    atol=1e-4,
                )
            )

            # A 4 s clip with a soundtrack: 4 frames at 1 fps (two groups), and
            # the soundtrack's 150 audio tokens split between the groups.
            clip = os.path.join(tmp, "clip.mp4")
            with av.open(clip, "w") as container:
                video = container.add_stream("mpeg4", rate=10)
                video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
                audio = container.add_stream("aac", rate=16000)
                audio.layout = "mono"
                for i in range(40):
                    picture = np.full((48, 64, 3), i * 6, dtype=np.uint8)
                    frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
                    for packet in video.encode(frame):
                        container.mux(packet)
                tone = np.sin(2 * np.pi * 440 * np.arange(4 * 16000) / 16000)
                for start in range(0, tone.shape[0], 1024):
                    chunk = tone[None, start : start + 1024].astype(np.float32)
                    frame = av.AudioFrame.from_ndarray(
                        chunk, format="fltp", layout="mono"
                    )
                    frame.sample_rate = 16000
                    frame.pts = start
                    for packet in audio.encode(frame):
                        container.mux(packet)
                for stream in (video, audio):
                    for packet in stream.encode(None):
                        container.mux(packet)

            frames, timestamps = media.decode_video(clip)
            self.assertEqual(len(frames), 4)
            self.assertEqual(timestamps, [0.0, 1.0, 2.0, 3.0])

            tokenizer.prompts.clear()
            batch = processor.prepare_embedding_inputs(
                {"video": clip, "use_audio_in_video": True}, return_tensors="np"
            )
            self.assertEqual(batch["video_grid_thw"][:, 0].tolist(), [2])
            self.assertEqual(batch["audio_features"].shape, (1, 80, 3000))
            self.assertEqual(int((batch["input_ids"] == 58).sum()), 150)
            prompt = tokenizer.prompts[0]
            self.assertEqual(prompt.count("seconds>"), 2)
            self.assertIn("<|video_pad|><|audio_pad|>", prompt)

            # The same clip with a separate soundtrack.
            separate = processor.prepare_embedding_inputs(
                {"video": clip, "audio": wav}, return_tensors="np"
            )
            self.assertEqual(int((separate["input_ids"] == 58).sum()), 150)

    def test_qwen3_5_model_process_matryoshka(self):
        model = self._qwen3_5_model()

        class DummyProcessor:
            def prepare_embedding_inputs(self, inputs, **kwargs):
                del inputs, kwargs
                return {"input_ids": mx.array([[1, 2, 59], [3, 4, 59]], dtype=mx.int32)}

        full = model.process([{"text": "a"}, {"text": "b"}], processor=DummyProcessor())
        short = model.process(
            [{"text": "a"}, {"text": "b"}], processor=DummyProcessor(), dimension=4
        )

        self.assertEqual(full.shape, (2, 16))
        self.assertEqual(short.shape, (2, 4))
        self.assertTrue(mx.allclose(mx.linalg.norm(short, axis=-1), mx.ones((2,))))
        expected = full[:, :4] / mx.linalg.norm(full[:, :4], axis=-1, keepdims=True)
        self.assertTrue(mx.allclose(short, expected, atol=1e-5))
        with self.assertRaises(ValueError):
            model.process([{"text": "a"}], processor=DummyProcessor(), dimension=5)

    def test_qwen3_5_audio_tower_runs_in_float32(self):
        from mlx_embeddings.models.qwen3_5.audio import AudioEncoder

        mx.random.seed(0)
        tower = AudioEncoder(qwen3_5_audio_config())
        features = mx.random.normal((2, 80, 3000))
        reference = tower(features)
        self.assertEqual(reference.shape, (300, 16))
        self.assertEqual(reference.dtype, mx.float32)

        # bfloat16 weights are promoted, so the result equals running the same
        # (rounded) weights in float32.
        tower.set_dtype(mx.bfloat16)
        rounded = tower(features)
        self.assertEqual(rounded.dtype, mx.float32)
        tower.update(tree_map(lambda p: p.astype(mx.float32), tower.parameters()))
        self.assertTrue(mx.allclose(rounded, tower(features), atol=1e-5))

    def test_qwen3_5_embedding_model_audio_and_mixed(self):
        model = self._qwen3_5_model(audio=True)
        features = mx.random.normal((1, 80, 3000))

        audio_ids = [1, 57] + [58] * 150 + [56, 2, 59]
        single = model(
            input_ids=mx.array([audio_ids], dtype=mx.int32),
            audio_features=features,
        ).text_embeds
        silent = model(
            input_ids=mx.array([audio_ids], dtype=mx.int32),
            audio_features=mx.zeros((1, 80, 3000)),
        ).text_embeds
        self.assertTrue(mx.allclose(mx.linalg.norm(single, axis=-1), mx.ones((1,))))
        self.assertFalse(mx.allclose(single, silent, atol=1e-3))

        # One row with an image and an audio clip, next to a text row.
        mixed_ids = [1, 61, 63, 60, 3, 57] + [58] * 150 + [56, 59]
        text_ids = [5, 6, 59] + [0] * (len(mixed_ids) - 3)
        batch = model(
            input_ids=mx.array([text_ids, mixed_ids], dtype=mx.int32),
            attention_mask=mx.array(
                [[1] * 3 + [0] * (len(mixed_ids) - 3), [1] * len(mixed_ids)]
            ),
            pixel_values=mx.random.normal((4, 3 * 2 * 2 * 2)),
            image_grid_thw=mx.array([[1, 2, 2]], dtype=mx.int32),
            audio_features=features,
        ).text_embeds
        alone = model(input_ids=mx.array([text_ids[:3]], dtype=mx.int32)).text_embeds
        self.assertEqual(batch.shape, (2, 16))
        self.assertTrue(mx.allclose(batch[0], alone[0], atol=2e-3))

        with self.assertRaises(ValueError):
            model(
                input_ids=mx.array([audio_ids], dtype=mx.int32),
                audio_features=mx.random.normal((2, 80, 3000)),
            )
        with self.assertRaises(ValueError):
            self._qwen3_5_model()(
                input_ids=mx.array([audio_ids], dtype=mx.int32),
                audio_features=features,
            )

    def test_qwen3_5_sanitize_keeps_audio_tower(self):
        from mlx.utils import tree_flatten

        model = self._qwen3_5_model(audio=True)
        audio = dict(tree_flatten(model.audio_tower.parameters()))
        # The original checkpoint: `model.audio.*`, PyTorch conv layout, plus
        # BERT position_ids buffers.
        checkpoint = {
            f"model.audio.{k}": (
                v.transpose(0, 2, 1) if k in ("conv1.weight", "conv2.weight") else v
            )
            for k, v in audio.items()
        }
        checkpoint["model.audio.qformer.bert.embeddings.position_ids"] = mx.zeros(
            (1, 512)
        )
        checkpoint["logit_scale"] = mx.zeros(())
        sanitized = model.sanitize(checkpoint)
        self.assertEqual(set(sanitized), {f"audio_tower.{k}" for k in audio})
        self.assertEqual(sanitized["audio_tower.conv1.weight"].shape, (8, 3, 80))
        model.load_weights(list(sanitized.items()), strict=False)
        for k, v in audio.items():
            self.assertTrue(mx.array_equal(sanitized[f"audio_tower.{k}"], v))

        # Converted weights (`audio_tower.*`, MLX layout) pass through unchanged.
        converted = model.sanitize({f"audio_tower.{k}": v for k, v in audio.items()})
        self.assertEqual(converted["audio_tower.conv2.weight"].shape, (8, 3, 8))

        # Audio weights are never quantized.
        predicate = model.quant_predicate
        self.assertFalse(predicate("audio_tower.layers.0.fc1", None))
        self.assertTrue(predicate("language_model.model.layers.0.mlp.up_proj", None))

        # A conversion without the audio tower still loads; audio then raises.
        model = self._qwen3_5_model(audio=True)
        model.sanitize({"model.language_model.norm.weight": mx.zeros((16,))})
        self.assertNotIn("audio_tower", model)

    def test_qwen3_5_model_process_audio_end_to_end(self):
        model = self._qwen3_5_model(audio=True)
        processor, _ = self._qwen3_5_processor()
        wave = np.sin(2 * np.pi * 330 * np.arange(16000) / 16000).astype(np.float32)
        image = np.full((8, 8, 3), 128, dtype=np.uint8)
        inputs = [
            {"text": "a beep", "instruction": "Find the sound"},
            {"audio": wave},
            {"content": ["Slide", {"image": image}, "with", {"audio": wave}]},
        ]
        batch = model.process(inputs, processor=processor)
        self.assertEqual(batch.shape, (3, 16))
        for row, item in enumerate(inputs):
            alone = model.process([item], processor=processor)
            self.assertTrue(mx.allclose(batch[row], alone[0], atol=2e-3))


if __name__ == "__main__":
    unittest.main()
