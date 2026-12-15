import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
from PIL import Image
from transformers import AutoTokenizer

DEFAULT_PATCH_SIZE = 16
DEFAULT_MERGE_SIZE = 2
DEFAULT_TEMPORAL_PATCH_SIZE = 2
DEFAULT_IMAGE_MEAN = (0.5, 0.5, 0.5)
DEFAULT_IMAGE_STD = (0.5, 0.5, 0.5)

# Token budgets of the reference WeMM-Embedding-Omni processor, in merged
# (patch_size * merge_size)^2 vision tokens.
IMAGE_MIN_TOKENS = 4
IMAGE_MAX_TOKENS = 16384
VIDEO_MIN_TOKENS_PER_FRAME = 4
VIDEO_MAX_TOKENS_PER_FRAME = 256
DEFAULT_MAX_FRAMES = 64
DEFAULT_MAX_LENGTH = 32768

EMBEDDING_TOKEN = "<embedding>"
IMAGE_TOKEN = "<|image_pad|>"
VIDEO_TOKEN = "<|video_pad|>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"


def smart_resize(
    height: int,
    width: int,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> Tuple[int, int]:
    """Qwen2-VL resize rule: both sides a multiple of ``factor``, area within
    [min_pixels, max_pixels], aspect ratio kept as close as possible."""
    ratio = max(height, width) / min(height, width)
    if ratio > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {ratio}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def _load_image(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    from mlx_vlm.utils import load_image

    return load_image(image)


class Processor:
    """Builds WeMM-Embedding-Omni inputs without torch.

    Each input is a dict with exactly one of ``text``, ``image`` or ``video``:

    - ``{"text": str, "instruction": Optional[str]}``
    - ``{"image": path | URL | PIL.Image | np.ndarray}``
    - ``{"video": [frames...], "fps": 1.0}``: frames sampled at ``fps`` (the model
      was trained on 1 fps), each a path, PIL image or HxWx3 uint8 array.

    Prompts and pixels follow the reference processor: the text prompt is
    ``<|im_start|>user\\n{instruction\\n}{text}<|im_end|><embedding>``, images and
    videos are resized with the Qwen2-VL rule and patchified in Qwen2-VL order,
    and every 2-frame video group is prefixed with its timestamp.
    """

    def __init__(
        self,
        tokenizer,
        patch_size: int = DEFAULT_PATCH_SIZE,
        merge_size: int = DEFAULT_MERGE_SIZE,
        temporal_patch_size: int = DEFAULT_TEMPORAL_PATCH_SIZE,
        image_mean: Sequence[float] = DEFAULT_IMAGE_MEAN,
        image_std: Sequence[float] = DEFAULT_IMAGE_STD,
        image_min_tokens: int = IMAGE_MIN_TOKENS,
        image_max_tokens: int = IMAGE_MAX_TOKENS,
        video_min_tokens_per_frame: int = VIDEO_MIN_TOKENS_PER_FRAME,
        video_max_tokens_per_frame: int = VIDEO_MAX_TOKENS_PER_FRAME,
        max_frames: int = DEFAULT_MAX_FRAMES,
        max_length: int = DEFAULT_MAX_LENGTH,
    ):
        self.tokenizer = tokenizer
        self.patch_size = patch_size
        self.merge_size = merge_size
        self.temporal_patch_size = temporal_patch_size
        self.image_mean = np.array(image_mean, dtype=np.float32)
        self.image_std = np.array(image_std, dtype=np.float32)
        self.image_min_tokens = image_min_tokens
        self.image_max_tokens = image_max_tokens
        self.video_min_tokens_per_frame = video_min_tokens_per_frame
        self.video_max_tokens_per_frame = video_max_tokens_per_frame
        self.max_frames = max_frames
        self.max_length = max_length

        # WeMM checkpoints pool at a trailing <embedding> token; other Qwen3.5
        # checkpoints have none and pool at their last token.
        embedding_token_id = tokenizer.convert_tokens_to_ids(EMBEDDING_TOKEN)
        if embedding_token_id == getattr(tokenizer, "unk_token_id", None):
            embedding_token_id = None
        self.embedding_token_id = embedding_token_id
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        self.pad_token_id = 0 if pad_token_id is None else pad_token_id

    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        model_dir = Path(model_path)
        is_local = model_dir.exists() and model_dir.is_dir()
        load_path = str(model_dir) if is_local else model_path

        tokenizer = AutoTokenizer.from_pretrained(
            load_path,
            local_files_only=is_local,
            trust_remote_code=kwargs.pop("trust_remote_code", False),
        )

        image_config = cls._read_json(model_dir, "preprocessor_config.json")
        model_config = cls._read_json(model_dir, "config.json")
        inference = model_config.get("embedding_inference", {}) or {}

        options = {
            "patch_size": image_config.get("patch_size", DEFAULT_PATCH_SIZE),
            "merge_size": image_config.get("merge_size", DEFAULT_MERGE_SIZE),
            "temporal_patch_size": image_config.get(
                "temporal_patch_size", DEFAULT_TEMPORAL_PATCH_SIZE
            ),
            "image_mean": image_config.get("image_mean", DEFAULT_IMAGE_MEAN),
            "image_std": image_config.get("image_std", DEFAULT_IMAGE_STD),
            "max_frames": inference.get("max_frames") or DEFAULT_MAX_FRAMES,
            "max_length": inference.get("max_tokens") or DEFAULT_MAX_LENGTH,
        }
        options.update(kwargs)
        return cls(tokenizer, **options)

    @staticmethod
    def _read_json(model_dir: Path, name: str) -> Dict[str, Any]:
        path = model_dir / name
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @property
    def factor(self) -> int:
        return self.patch_size * self.merge_size

    def _encode(self, prompt: str) -> List[int]:
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        ids = list(ids)
        if self.embedding_token_id is not None:
            ids.append(self.embedding_token_id)
        if len(ids) > self.max_length:
            raise ValueError(
                f"Input has {len(ids)} tokens, more than max_length={self.max_length}."
            )
        return ids

    def _patchify(self, frames: np.ndarray) -> Tuple[np.ndarray, List[int]]:
        """(T, H, W, 3) uint8 -> (patches, C * temporal * patch**2), grid (t, h, w)."""
        x = frames.astype(np.float32) / 255.0
        x = (x - self.image_mean) / self.image_std
        x = x.transpose(0, 3, 1, 2)
        temporal = self.temporal_patch_size
        if x.shape[0] % temporal:
            pad = temporal - x.shape[0] % temporal
            x = np.concatenate([x, np.repeat(x[-1:], pad, axis=0)])
        t, c, h, w = x.shape
        p, m = self.patch_size, self.merge_size
        grid_t, grid_h, grid_w = t // temporal, h // p, w // p
        x = x.reshape(grid_t, temporal, c, grid_h // m, m, p, grid_w // m, m, p)
        x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        x = x.reshape(grid_t * grid_h * grid_w, c * temporal * p * p)
        return np.ascontiguousarray(x), [grid_t, grid_h, grid_w]

    def _resize(self, image: Image.Image, min_tokens: int, max_tokens: int):
        height, width = smart_resize(
            image.height,
            image.width,
            factor=self.factor,
            min_pixels=min_tokens * self.factor**2,
            max_pixels=max_tokens * self.factor**2,
        )
        if (image.width, image.height) != (width, height):
            image = image.resize((width, height), Image.BICUBIC)
        return image

    def format_text(self, text: str, instruction: Optional[str] = None) -> str:
        body = ((instruction + "\n") if instruction else "") + text
        return f"<|im_start|>user\n{body.strip()}<|im_end|>"

    def process_image(self, image) -> Dict[str, Any]:
        image = self._resize(
            _load_image(image), self.image_min_tokens, self.image_max_tokens
        )
        frames = np.asarray(image)[None].repeat(self.temporal_patch_size, axis=0)
        pixel_values, grid = self._patchify(frames)
        num_tokens = grid[0] * grid[1] * grid[2] // self.merge_size**2
        prompt = (
            f"<|im_start|>user{VISION_START_TOKEN}"
            + IMAGE_TOKEN * num_tokens
            + f"{VISION_END_TOKEN}<|im_end|>"
        )
        return {"prompt": prompt, "pixel_values": pixel_values, "image_grid_thw": grid}

    def process_video(
        self, frames, fps: float = 1.0, start: float = 0.0
    ) -> Dict[str, Any]:
        frames = [_load_image(frame) for frame in frames]
        if not frames:
            raise ValueError("A video needs at least one frame.")
        if len(frames) > self.max_frames:
            raise ValueError(
                f"Got {len(frames)} frames, more than max_frames={self.max_frames}; "
                "sample the video at 1 fps or split it into clips."
            )
        if len(frames) % self.temporal_patch_size:
            frames += [frames[-1]] * (
                self.temporal_patch_size - len(frames) % self.temporal_patch_size
            )
        first = self._resize(
            frames[0], self.video_min_tokens_per_frame, self.video_max_tokens_per_frame
        )
        size = (first.width, first.height)
        array = np.stack(
            [
                np.asarray(
                    frame if frame.size == size else frame.resize(size, Image.BICUBIC)
                )
                for frame in frames
            ]
        )
        pixel_values, grid = self._patchify(array)
        tokens_per_group = grid[1] * grid[2] // self.merge_size**2
        parts = []
        for group in range(grid[0]):
            # Each group is labelled with the midpoint of its frames.
            first_frame = group * self.temporal_patch_size
            seconds = start + (first_frame + 0.5 * (self.temporal_patch_size - 1)) / fps
            parts.append(
                f"<{seconds:.1f} seconds>{VISION_START_TOKEN}"
                + VIDEO_TOKEN * tokens_per_group
                + VISION_END_TOKEN
            )
        prompt = (
            f"<|im_start|>user{VISION_START_TOKEN}"
            + "".join(parts)
            + f"{VISION_END_TOKEN}<|im_end|>"
        )
        return {
            "prompt": prompt,
            "pixel_values_videos": pixel_values,
            "video_grid_thw": grid,
        }

    def process_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(item, str):
            item = {"text": item}
        modalities = [
            key for key in ("text", "image", "video") if item.get(key) is not None
        ]
        if len(modalities) != 1:
            raise ValueError(
                "Each input needs exactly one of 'text', 'image' or 'video'; "
                f"got {modalities or 'none'}."
            )
        if modalities[0] == "text":
            processed = {
                "prompt": self.format_text(item["text"], item.get("instruction"))
            }
        elif item.get("instruction"):
            raise ValueError("Instructions are only supported for text inputs.")
        elif modalities[0] == "image":
            processed = self.process_image(item["image"])
        else:
            processed = self.process_video(
                item["video"], fps=item.get("fps", 1.0), start=item.get("start", 0.0)
            )
        processed["input_ids"] = self._encode(processed["prompt"])
        return processed

    def prepare_embedding_inputs(
        self, inputs, return_tensors: str = "mlx", **kwargs
    ) -> Dict[str, Any]:
        del kwargs
        items = inputs if isinstance(inputs, list) else [inputs]
        processed = [self.process_item(item) for item in items]

        width = max(len(p["input_ids"]) for p in processed)
        input_ids = np.full((len(processed), width), self.pad_token_id, dtype=np.int32)
        attention_mask = np.zeros((len(processed), width), dtype=np.int32)
        for row, p in enumerate(processed):
            input_ids[row, : len(p["input_ids"])] = p["input_ids"]
            attention_mask[row, : len(p["input_ids"])] = 1

        batch = {"input_ids": input_ids, "attention_mask": attention_mask}
        for values_key, grid_key in (
            ("pixel_values", "image_grid_thw"),
            ("pixel_values_videos", "video_grid_thw"),
        ):
            rows = [p for p in processed if values_key in p]
            if rows:
                batch[values_key] = np.concatenate([p[values_key] for p in rows])
                batch[grid_key] = np.array([p[grid_key] for p in rows], dtype=np.int32)

        if return_tensors == "np":
            return batch
        if return_tensors != "mlx":
            raise ValueError(f"Unsupported return_tensors: {return_tensors}")
        return {key: mx.array(value) for key, value in batch.items()}

    def prepare_model_inputs(self, inputs, return_tensors: str = "mlx", **kwargs):
        return self.prepare_embedding_inputs(
            inputs, return_tensors=return_tensors, **kwargs
        )

    def __call__(self, inputs, return_tensors: str = "mlx", **kwargs):
        return self.prepare_embedding_inputs(
            inputs, return_tensors=return_tensors, **kwargs
        )
