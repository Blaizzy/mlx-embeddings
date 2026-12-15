import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
from PIL import Image
from transformers import AutoTokenizer

from . import media
from .media import smart_resize

DEFAULT_PATCH_SIZE = 16
DEFAULT_MERGE_SIZE = 2
DEFAULT_TEMPORAL_PATCH_SIZE = 2
DEFAULT_IMAGE_MEAN = (0.5, 0.5, 0.5)
DEFAULT_IMAGE_STD = (0.5, 0.5, 0.5)

# Limits of the reference WeMM-Embedding-Omni processor. Vision budgets are in
# merged (patch_size * merge_size)^2 tokens; video budgets are per 2-frame group.
IMAGE_MIN_TOKENS = 64
IMAGE_MAX_TOKENS = 8192
VIDEO_MIN_TOKENS_PER_FRAME = 4
VIDEO_MAX_TOKENS_PER_FRAME = 256
VIDEO_TOTAL_TOKENS = 8192
DEFAULT_MAX_FRAMES = 64
DEFAULT_MAX_LENGTH = 32768
# Standalone audio: one timestamp per 5 s, and text + timestamps within 1024 tokens.
AUDIO_GROUP_SECONDS = 5.0
AUDIO_TEXT_TOKEN_LIMIT = 1024

EMBEDDING_TOKEN = "<embedding>"
IMAGE_TOKEN = "<|image_pad|>"
VIDEO_TOKEN = "<|video_pad|>"
AUDIO_TOKEN = "<|audio_pad|>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"
AUDIO_START_TOKEN = "<|audio_start|>"
AUDIO_END_TOKEN = "<|audio_end|>"

MEDIA_KINDS = ("image", "video", "audio", "video_audio")
_MARKERS = tuple(f"<{kind}>" for kind in MEDIA_KINDS)
_MARKER_RE = re.compile("(" + "|".join(re.escape(m) for m in _MARKERS) + ")")
_ITEM_KEYS = {
    "text",
    "instruction",
    "image",
    "video",
    "audio",
    "use_audio_in_video",
    "fps",
    "frame_timestamps",
}


def _load_image(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    from mlx_vlm.utils import load_image

    return load_image(image)


def _drops_newline(tokenizer) -> bool:
    """Whether the tokenizer's normalizer deletes a trailing newline."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    normalizer = getattr(backend, "normalizer", None)
    if normalizer is None:
        return False
    try:
        return normalizer.normalize_str("a\n") == "a"
    except Exception:
        return False


def _pair_means(timestamps: Sequence[float]) -> List[float]:
    """One timestamp per 2-frame group: the mean of its frames' timestamps (an odd
    last frame is paired with itself)."""
    t = list(timestamps)
    if len(t) % 2:
        t.append(t[-1])
    return [(t[i] + t[i + 1]) / 2.0 for i in range(0, len(t), 2)]


def _split_audio(length: int, groups: int, per_group: float) -> List[int]:
    """Audio tokens of a video's soundtrack per 2-frame group: floor boundaries,
    the remainder goes to the last group."""
    bounds = [0]
    bounds += [
        min(max(int(math.floor(i * per_group)), 0), length) for i in range(1, groups)
    ]
    bounds += [length]
    return [bounds[i + 1] - bounds[i] for i in range(groups)]


class Processor:
    """Builds WeMM-Embedding-Omni inputs without torch.

    Each input is one dict, mirroring the reference processor's call
    ``processor(text=, image=, video=, audio=, use_audio_in_video=, instruction=)``:

    - ``{"text": str, "instruction": str}``: a text query or document.
    - ``{"image": path | URL | PIL.Image | np.ndarray, "text": optional caption}``
    - ``{"video": path, "text": ...}``: frames decoded at 1 fps (at most 64).
      ``{"video": [frames], "fps": 1.0}`` takes frames you already sampled.
    - ``{"video": path, "use_audio_in_video": True}``: frames plus the file's
      own soundtrack; ``{"video": path, "audio": other}`` uses a separate one.
    - ``{"audio": path | bytes | waveform | (waveform, sample_rate), "text": ...}``:
      a bare array is taken as mono 16 kHz. At most 360 s are read.
    - ``{"messages": [{"role": "system" | "user", "content": [...]}, ...]}`` or
      ``{"content": [...]}`` (one user turn): text interleaved with any number
      of images, videos and audio clips, as the reference's structured messages.
      A part is a string, ``{"text": ...}``, ``{"image": ...}``, ``{"video": ...}``,
      ``{"audio": ...}`` or ``{"video_audio": path, "audio": optional}``.

    Text, image, video and audio inputs may carry an ``instruction`` (the task
    prompt of a query); in messages, write it as text. Token ids, pixel values
    and audio features match the reference processor
    (processing_wemm_embedding.py); the sequence ends with the ``<embedding>``
    token whose hidden state is pooled.

    Decoding audio or video files needs ``soundfile`` and ``av``
    (``pip install "mlx-embeddings[audio]"``).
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
        video_total_tokens: int = VIDEO_TOTAL_TOKENS,
        max_frames: int = DEFAULT_MAX_FRAMES,
        max_length: int = DEFAULT_MAX_LENGTH,
        max_audio_seconds: float = media.MAX_AUDIO_SECONDS,
        audio_group_seconds: float = AUDIO_GROUP_SECONDS,
        audio_text_token_limit: int = AUDIO_TEXT_TOKEN_LIMIT,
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
        self.video_total_tokens = video_total_tokens
        self.max_frames = max_frames
        self.max_length = max_length
        self.max_audio_seconds = max_audio_seconds
        self.audio_group_seconds = audio_group_seconds
        self.audio_text_token_limit = audio_text_token_limit

        # WeMM checkpoints pool at a trailing <embedding> token; other Qwen3.5
        # checkpoints have none and pool at their last token.
        self.embedding_token_id = self._token_id(EMBEDDING_TOKEN)
        self.audio_token_id = self._token_id(AUDIO_TOKEN)
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        self.pad_token_id = 0 if pad_token_id is None else pad_token_id

        # The WeMM checkpoint's tokenizer.json normalizer is Replace("\n$", ""),
        # run with Oniguruma's line anchor on each piece of text between special
        # tokens: it deletes every newline followed by another newline or by the
        # end of the piece ("<|im_end|>\n<embedding>", "a\n\nb" -> "a\nb"). The
        # reference token ids depend on it, but transformers' Qwen3.5 tokenizer
        # class, and tokenizers saved by it (e.g. by mlx_embeddings.convert), drop
        # that normalizer, so the rule is applied here when the tokenizer lacks it.
        self._newline_rule = None
        if self.embedding_token_id is not None and not _drops_newline(tokenizer):
            special = set(getattr(tokenizer, "get_added_vocab", dict)())
            special |= {EMBEDDING_TOKEN, IMAGE_TOKEN, VIDEO_TOKEN, AUDIO_TOKEN}
            special |= {VISION_START_TOKEN, VISION_END_TOKEN, "<|im_end|>"}
            special |= {AUDIO_START_TOKEN, AUDIO_END_TOKEN, "<|im_start|>"}
            pattern = "|".join(re.escape(t) for t in sorted(special, key=len)[::-1])
            self._newline_rule = re.compile(f"\n(?=\n|{pattern}|\\Z)")

    def _token_id(self, token: str) -> Optional[int]:
        token_id = self.tokenizer.convert_tokens_to_ids(token)
        if token_id is None or token_id == getattr(
            self.tokenizer, "unk_token_id", None
        ):
            return None
        return token_id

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
            "max_audio_seconds": inference.get("max_audio_seconds")
            or media.MAX_AUDIO_SECONDS,
            "audio_group_seconds": inference.get("standalone_audio_group_seconds")
            or AUDIO_GROUP_SECONDS,
            "audio_text_token_limit": inference.get("standalone_audio_text_token_limit")
            or AUDIO_TEXT_TOKEN_LIMIT,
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

    def _encode_text(self, text: str) -> List[int]:
        if self._newline_rule is not None:
            text = self._newline_rule.sub("", text)
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    # ----------------------------------------------------------------- pixels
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

    def _image(self, image) -> Dict[str, Any]:
        image = _load_image(image)
        height, width = smart_resize(
            image.height,
            image.width,
            self.factor,
            self.image_min_tokens * self.factor**2,
            self.image_max_tokens * self.factor**2,
        )
        if (image.width, image.height) != (width, height):
            image = image.resize((width, height), Image.BICUBIC)
        frames = np.asarray(image)[None].repeat(self.temporal_patch_size, axis=0)
        pixel_values, grid = self._patchify(frames)
        return {"type": "image", "pixel_values": pixel_values, "grid": grid}

    def _video(
        self, frames, timestamps, fps, min_pixels, max_pixels, total_pixels
    ) -> Dict[str, Any]:
        # Each frame is resized like an image, the count is padded to a whole
        # number of temporal groups, and the total budget is checked once more.
        frames = [_load_image(frame) for frame in frames]
        if not 1 <= len(frames) <= self.max_frames:
            raise ValueError(
                f"A video needs 1 to {self.max_frames} frames, got {len(frames)}; "
                "sample it at 1 fps or split it into clips."
            )
        if len(timestamps) != len(frames) or any(
            not math.isfinite(t) or t < 0 for t in timestamps
        ):
            raise ValueError("frame_timestamps must be finite and match the frames.")
        if any(b < a for a, b in zip(timestamps, timestamps[1:])):
            raise ValueError("frame_timestamps must be in order.")
        sized = []
        for frame in frames:
            height, width = smart_resize(
                frame.height, frame.width, self.factor, min_pixels, max_pixels
            )
            if (frame.width, frame.height) != (width, height):
                frame = frame.resize((width, height), Image.BICUBIC)
            sized.append(frame)
        if len({frame.size for frame in sized}) != 1:
            raise ValueError("All frames of a video must have the same size.")
        count = len(sized) + len(sized) % self.temporal_patch_size
        sized += [sized[-1]] * (count - len(sized))
        cap = min(
            max_pixels,
            max(
                min(768 * self.factor**2, total_pixels / count * 2),
                int(min_pixels * 1.05),
            ),
        )
        height, width = sized[0].height, sized[0].width
        if smart_resize(height, width, self.factor, min_pixels, cap) != (height, width):
            raise ValueError("The video exceeds the total pixel budget.")
        pixel_values, grid = self._patchify(np.stack([np.asarray(f) for f in sized]))
        return {
            "type": "video",
            "pixel_values": pixel_values,
            "grid": grid,
            "timestamps": _pair_means(timestamps),
            "fps": float(fps),
            "start": 0.0,
        }

    # ----------------------------------------------------------------- media
    def _audio_wave(self, audio) -> np.ndarray:
        if isinstance(audio, tuple) and len(audio) == 2:
            wave = media.to_mono_16k(audio[0], int(audio[1]))
        elif isinstance(audio, np.ndarray):
            if audio.ndim != 1:
                raise ValueError(
                    "Pass a bare audio array as mono 16 kHz, or (waveform, rate)."
                )
            wave = audio.astype(np.float32)
        else:
            wave = media.read_audio(audio, max_seconds=self.max_audio_seconds)
        return wave[: int(self.max_audio_seconds * media.SAMPLE_RATE)]

    @staticmethod
    def _check_container(path, what: str):
        if isinstance(path, (str, Path)) and str(path).lower().endswith(".zip"):
            raise ValueError(
                f"ZIP archives of frames are not supported for {what}; pass the "
                "frames as a list of images."
            )

    def _load(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        kind = spec["type"]
        if kind == "image":
            return self._image(spec["image"])
        if kind == "audio":
            wave = self._audio_wave(spec["audio"])
            features, length = media.whisper_features(wave)
            return {
                "type": "audio",
                "features": features,
                "length": length,
                "seconds": wave.shape[0] / media.SAMPLE_RATE,
            }
        min_pixels = self.video_min_tokens_per_frame * self.factor**2
        max_pixels = self.video_max_tokens_per_frame * self.factor**2
        total_pixels = self.video_total_tokens * self.factor**2
        if kind == "video":
            video = spec["video"]
            if isinstance(video, (list, tuple)):
                fps = float(spec.get("fps") or 1.0)
                timestamps = spec.get("frame_timestamps")
                if timestamps is None:
                    timestamps = [i / fps for i in range(len(video))]
                frames = list(video)
            else:
                self._check_container(video, "video")
                frames, timestamps = media.decode_video(
                    video, max_frames=self.max_frames, fps=1.0
                )
                fps = 1.0
            return self._video(
                frames,
                [float(t) for t in timestamps],
                fps,
                min_pixels,
                max_pixels,
                total_pixels,
            )
        if kind == "video_audio":
            video = spec["video"]
            if isinstance(video, (list, tuple)):
                raise ValueError(
                    "Video with a soundtrack needs the original video file (its "
                    "timestamps align the two tracks), not a list of frames."
                )
            self._check_container(video, "video with audio")
            decoded = media.decode_av(
                video,
                audio=spec.get("audio"),
                factor=self.factor,
                max_frames=self.max_frames,
                max_seconds=self.max_audio_seconds,
            )
            item = self._video(
                [Image.fromarray(frame) for frame in decoded["frames"]],
                decoded["frame_timestamps"],
                decoded["fps"],
                decoded["min_pixels"],
                decoded["max_pixels"],
                decoded["total_pixels"],
            )
            item["start"] = decoded["start"]
            item["features"], item["length"] = media.whisper_features(decoded["audio"])
            return item
        raise ValueError(f"Unknown media type: {kind}")

    # ----------------------------------------------------------------- inputs
    def _call_inputs(self, item: Dict[str, Any]):
        """The reference ``processor(text=, image=, video=, audio=, ...)`` call:
        text plus at most one image, or one video (with its own or a separate
        soundtrack), or one audio clip."""
        unknown = set(item) - _ITEM_KEYS
        if unknown:
            raise ValueError(f"Unknown input keys: {sorted(unknown)}")
        image, video, audio = item.get("image"), item.get("video"), item.get("audio")
        own_audio = bool(item.get("use_audio_in_video"))
        if own_audio and (video is None or audio is not None):
            raise ValueError("use_audio_in_video needs a video and no separate audio.")
        if image is not None and (video is not None or audio is not None):
            raise ValueError(
                "Use one image, or one video and/or audio, per input; use "
                "'messages' to interleave several."
            )
        specs = []
        if image is not None:
            specs.append({"type": "image", "image": image})
        elif video is not None:
            if own_audio or audio is not None:
                specs.append({"type": "video_audio", "video": video, "audio": audio})
            else:
                specs.append(
                    {
                        "type": "video",
                        "video": video,
                        "fps": item.get("fps"),
                        "frame_timestamps": item.get("frame_timestamps"),
                    }
                )
        elif audio is not None:
            specs.append({"type": "audio", "audio": audio})
        text = item.get("text") or ""
        if not specs and not text:
            raise ValueError("An input needs text, an image, a video or audio.")
        instruction = item.get("instruction")
        if instruction is not None and not isinstance(instruction, str):
            raise ValueError("instruction must be a string.")
        # Instruction, media markers and text are joined by newlines; the
        # instruction is a protected prefix.
        parts = [instruction or ""] + [f"<{s['type']}>" for s in specs] + [text]
        value = "\n".join(part for part in parts if part)
        prefix = (instruction + "\n") if instruction else None
        return [{"role": "user", "value": value, "prefix": prefix}], specs

    def _message_inputs(self, item: Dict[str, Any]):
        """The reference's structured messages: a list of turns, each a string or a
        list of parts. Assistant turns are skipped, as the reference does."""
        unknown = set(item) - {"messages", "content"}
        if unknown:
            raise ValueError(f"Unknown message keys: {sorted(unknown)}")
        if "messages" in item:
            messages = item["messages"]
        else:
            messages = [{"role": "user", "content": item["content"]}]
        turns, specs = [], []
        for message in messages:
            content = message["content"]
            parts = []
            for part in [content] if isinstance(content, str) else content:
                if isinstance(part, str):
                    parts.append(part)
                    continue
                kind = part.get("type")
                if kind is None:
                    kind = next(
                        (
                            k
                            for k in ("video_audio", "image_url", *MEDIA_KINDS, "text")
                            if k in part
                        ),
                        None,
                    )
                if kind == "text":
                    parts.append(part["text"])
                    continue
                if kind == "image_url":
                    kind, part = "image", {"image": part["image_url"]}
                if kind not in MEDIA_KINDS:
                    raise ValueError(f"Unsupported content type: {kind}")
                value = part.get(kind, part.get("path", part.get("url")))
                if kind == "video_audio":
                    if value is None:
                        value = part.get("video")
                    specs.append(
                        {"type": kind, "video": value, "audio": part.get("audio")}
                    )
                elif kind == "video":
                    specs.append(
                        {
                            "type": kind,
                            "video": value,
                            "fps": part.get("fps", part.get("sample_fps")),
                            "frame_timestamps": part.get("frame_timestamps"),
                        }
                    )
                else:
                    specs.append({"type": kind, kind: value})
                parts.append(f"<{kind}>")
            turns.append({"role": message["role"], "value": "".join(parts)})
        return turns, specs

    def _content(self, value: str, loaded: list, cursor: int):
        """Split a turn at media markers; when there are markers every text piece
        is stripped and empty ones dropped."""
        pieces = [p for p in _MARKER_RE.split(value) if p]
        has_marker = any(p in _MARKERS for p in pieces)
        items = []
        for piece in pieces:
            if piece in _MARKERS:
                if cursor < len(loaded):
                    items.append(loaded[cursor])
                    cursor += 1
            else:
                text = piece.strip() if has_marker else piece
                if text:
                    items.append({"type": "text", "text": text})
        return items, cursor

    def _truncate(self, items: list, limit: int) -> list:
        """A running token budget over the text items (media pass through)."""
        remaining, out = int(limit), []
        for item in items:
            if item.get("type") != "text":
                out.append(item)
                continue
            if remaining <= 0:
                continue
            ids = self._encode_text(item["text"])
            text = item["text"]
            if len(ids) > remaining:
                ids = ids[:remaining]
                text = self.tokenizer.decode(ids, skip_special_tokens=True)
            if text:
                out.append({**item, "text": text})
            remaining -= len(ids)
        return out

    def _audio_groups(self, length: int, seconds: float):
        """Standalone audio is labelled every ``audio_group_seconds`` over its real
        duration; the padding tokens of the last 30 s chunk join the last group."""
        window = media.SECOND_PER_WINDOW
        group_fps = 1.0 / self.audio_group_seconds
        effective = max(1, min(length, int(math.ceil(seconds / window - 1e-9))))
        duration = min(length * window, max(0.0, seconds))
        if duration <= 0:
            duration = min(length * window, effective * window)
        count = max(1, int(math.ceil(duration * group_fps - 1e-9)))
        per_group = 1.0 / (group_fps * window)
        sizes, stamps, offset = [], [], 0
        for g in range(count):
            end = min(effective, int(math.ceil((g + 1) * per_group - 1e-9)))
            if end > offset:
                stamps.append(offset * window)
                sizes.append(end - offset)
                offset = end
        if length - effective > 0 and sizes:
            sizes[-1] += length - effective
        return sizes, stamps

    def _render(self, role, items, standalone_audio, groups_only=False) -> str:
        """One turn of the chat template with every media placeholder expanded."""
        merge = self.merge_size**2
        out = []
        for item in items:
            kind = item["type"]
            if kind == "text":
                out.append(item["text"])
            elif kind == "image":
                t, h, w = item["grid"]
                out.append(
                    VISION_START_TOKEN
                    + IMAGE_TOKEN * (t * h * w // merge)
                    + VISION_END_TOKEN
                )
            elif kind == "video":
                groups, h, w = item["grid"]
                per_group = h * w // merge
                stamps = (item["timestamps"] + [item["timestamps"][-1]] * groups)[
                    :groups
                ]
                if "length" in item:
                    seconds_per_group = self.temporal_patch_size / item["fps"]
                    audio = _split_audio(
                        item["length"],
                        groups,
                        seconds_per_group / media.SECOND_PER_WINDOW,
                    )
                else:
                    audio = [0] * groups
                text = VISION_START_TOKEN
                for g in range(groups):
                    text += f"<{item['start'] + stamps[g]:.1f} seconds>"
                    text += VISION_START_TOKEN + VIDEO_TOKEN * per_group
                    text += AUDIO_TOKEN * audio[g] + VISION_END_TOKEN
                out.append(text + VISION_END_TOKEN)
            elif kind == "audio":
                if standalone_audio:
                    sizes, stamps = self._audio_groups(item["length"], item["seconds"])
                    text = AUDIO_START_TOKEN
                    for stamp, size in zip(stamps, sizes):
                        text += f"<{stamp:.1f} seconds>"
                        text += AUDIO_TOKEN * (1 if groups_only else size)
                    out.append(text + AUDIO_END_TOKEN)
                else:
                    out.append(
                        AUDIO_START_TOKEN
                        + AUDIO_TOKEN * item["length"]
                        + AUDIO_END_TOKEN
                    )
        return f"<|im_start|>{role}\n" + "".join(out).strip() + "<|im_end|>\n"

    def _budget_audio_text(self, rendered: list, limit: int) -> None:
        """Text and timestamps of standalone audio must fit ``limit`` tokens;
        unprotected text is cut from the end."""

        def excess():
            n = 0
            for role, items in rendered:
                ids = self._encode_text(self._render(role, items, True, True))
                ids.append(self.embedding_token_id)
                n += sum(1 for i in ids if i != self.audio_token_id)
            return n - limit

        over = excess()
        texts = [
            item
            for _, items in rendered
            for item in items
            if item.get("type") == "text" and not item.get("protected")
        ]
        for item in reversed(texts):
            if over <= 0:
                break
            ids = self._encode_text(item["text"])
            while over > 0 and item["text"]:
                ids = ids[: max(0, len(ids) - over)]
                item["text"] = self.tokenizer.decode(ids, skip_special_tokens=False)
                over = excess()
        if over > 0:
            raise ValueError("Audio timestamps and instruction exceed the text limit.")

    def _build(self, turns: list, specs: list) -> Dict[str, Any]:
        loaded = [self._load(spec) for spec in specs]
        standalone = bool(loaded) and all(m["type"] == "audio" for m in loaded)
        limit = self.audio_text_token_limit if standalone else None
        cursor, rendered = 0, []
        for turn in turns:
            role = {"human": "user", "gpt": "assistant"}.get(turn["role"], turn["role"])
            if role == "assistant":
                continue
            prefix = turn.get("prefix")
            if prefix:
                if limit is not None and len(self._encode_text(prefix)) > limit:
                    raise ValueError("The instruction exceeds the audio text limit.")
                rest, cursor = self._content(
                    turn["value"][len(prefix) :], loaded, cursor
                )
                items = [{"type": "text", "text": prefix, "protected": True}] + rest
            else:
                items, cursor = self._content(turn["value"], loaded, cursor)
            if limit is not None:
                items = self._truncate(items, limit)
            rendered.append((role, items))
        if cursor != len(loaded):
            raise ValueError(
                f"{len(loaded)} media items were given but {cursor} were placed."
            )
        if standalone:
            self._budget_audio_text(rendered, limit)

        input_ids = []
        for role, items in rendered:
            input_ids += self._encode_text(self._render(role, items, standalone))
            if self.embedding_token_id is not None:
                input_ids.append(self.embedding_token_id)
        if len(input_ids) > self.max_length:
            raise ValueError(
                f"Input has {len(input_ids)} tokens, more than "
                f"max_length={self.max_length}."
            )

        out = {"input_ids": input_ids}
        images = [m for m in loaded if m["type"] == "image"]
        videos = [m for m in loaded if m["type"] == "video"]
        # Audio clips and video soundtracks, in the order they appear.
        sounds = [m for m in loaded if "features" in m]
        if images:
            out["pixel_values"] = np.concatenate([m["pixel_values"] for m in images])
            out["image_grid_thw"] = [m["grid"] for m in images]
        if videos:
            out["pixel_values_videos"] = np.concatenate(
                [m["pixel_values"] for m in videos]
            )
            out["video_grid_thw"] = [m["grid"] for m in videos]
        if sounds:
            out["audio_features"] = np.concatenate([m["features"] for m in sounds])
        return out

    def process_item(self, item) -> Dict[str, Any]:
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            raise ValueError("Each input must be a string or a dict.")
        if "messages" in item or "content" in item:
            turns, specs = self._message_inputs(item)
        else:
            turns, specs = self._call_inputs(item)
        return self._build(turns, specs)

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
            ("audio_features", None),
        ):
            rows = [p for p in processed if values_key in p]
            if rows:
                batch[values_key] = np.concatenate([p[values_key] for p in rows])
                if grid_key is not None:
                    grids = [grid for p in rows for grid in p[grid_key]]
                    batch[grid_key] = np.array(grids, dtype=np.int32)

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
