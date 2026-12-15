"""Torch-free media decoding and audio features for WeMM-Embedding-Omni.

Each function follows the reference code shipped with the checkpoint:

- ``read_audio``: ``media_loader.decode_audio``. SoundFile first (wav, flac, mp3,
  ogg), PyAV for anything else FFmpeg opens (m4a/aac, a video's soundtrack).
  Channels are averaged and the native rate is resampled to 16 kHz once with
  ``resample``, a NumPy copy of ``torchaudio.functional.resample`` (Hann-windowed
  sinc, 6 zero crossings, roll-off 0.99).
- ``whisper_features``: ``WhisperFeatureExtract`` and Transformers'
  ``WhisperFeatureExtractor`` (80 log-mel bins, 25 ms window, 10 ms hop, 30 s
  chunks, audio shorter than 1 s padded to 1 s): 150 audio tokens per started
  30 s chunk.
- ``decode_video``: ``media_loader.pyav_video`` (frames at 1 fps by source frame
  index, at most 64, evenly re-picked when there are more).
- ``decode_av``: ``decode_worker.decode_media_pyav`` / ``decode_external_pyav``
  with ``media_loader.VideoAudioPolicy``: one time window shared by both tracks,
  at most 1 fps and 64 frames, a joint 8192-token budget from which the audio's
  150 tokens per 30 s are taken first, frames scaled by FFmpeg (bicubic) and the
  soundtrack resampled to mono 16 kHz by FFmpeg.

Audio and video files need the optional ``soundfile`` and ``av`` packages
(``pip install "mlx-embeddings[audio]"``). Waveform arrays and lists of frames
need neither.
"""

import io
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

SAMPLE_RATE = 16000
CHUNK_SECONDS = 30
SECOND_PER_WINDOW = 0.2  # audio_config.second_per_window: one audio token per 0.2 s
TOKENS_PER_CHUNK = round(CHUNK_SECONDS / SECOND_PER_WINDOW)  # 150
MAX_AUDIO_SECONDS = 360  # embedding_inference.max_audio_seconds


def _require(module: str):
    try:
        return __import__(module)
    except ImportError as e:
        raise ImportError(
            f"Decoding audio and video files needs `{module}`: "
            'pip install "mlx-embeddings[audio]" (soundfile and av). '
            "Waveform arrays and lists of video frames work without it."
        ) from e


def _source(value):
    if isinstance(value, (bytes, bytearray)):
        return io.BytesIO(bytes(value))
    return str(value)


# --------------------------------------------------------------------- resampling
def _sinc_kernel(orig: int, new: int, width_zeros: int = 6, rolloff: float = 0.99):
    """torchaudio ``_get_sinc_resample_kernel`` (sinc_interp_hann) in float32."""
    base = min(orig, new) * rolloff
    width = math.ceil(width_zeros * orig / base)
    idx = np.arange(-width, width + orig, dtype=np.float32)[None, None] / np.float32(
        orig
    )
    t = np.arange(0, -new, -1, dtype=np.float32)[:, None, None] / np.float32(new) + idx
    t = (t * np.float32(base)).astype(np.float32)
    t = np.clip(t, -width_zeros, width_zeros)
    window = np.cos(t * np.float32(math.pi / width_zeros / 2)) ** 2
    t = t * np.float32(math.pi)
    scale = np.float32(base / orig)
    with np.errstate(divide="ignore", invalid="ignore"):
        kernel = np.where(t == 0, np.float32(1.0), np.sin(t) / t).astype(np.float32)
    return (kernel * (window * scale)).astype(np.float32), width


def resample(wave: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """``torchaudio.functional.resample`` with its defaults, for a 1-D signal."""
    wave = np.asarray(wave, dtype=np.float32)
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Audio sample rates must be positive.")
    if src_rate == dst_rate:
        return wave
    g = math.gcd(int(src_rate), int(dst_rate))
    orig, new = int(src_rate) // g, int(dst_rate) // g
    kernel, width = _sinc_kernel(orig, new)
    kernel = kernel[:, 0, :]
    padded = np.pad(wave, (width, width + orig))
    n_out = (padded.shape[0] - kernel.shape[1]) // orig + 1
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_out, kernel.shape[1]),
        strides=(padded.strides[0] * orig, padded.strides[0]),
    )
    out = (frames @ kernel.T).astype(np.float32).reshape(-1)
    target = math.ceil(new * wave.shape[0] / orig)
    return np.ascontiguousarray(out[:target])


def to_mono_16k(wave, sample_rate: int) -> np.ndarray:
    """A (samples,) or (samples, channels) / (channels, samples) array at any rate
    -> mono float32 at 16 kHz."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim == 2:
        wave = wave.mean(axis=int(np.argmin(wave.shape)))
    elif wave.ndim != 1:
        raise ValueError("Audio arrays must be 1-D or 2-D (samples x channels).")
    return resample(wave, int(sample_rate), SAMPLE_RATE)


# --------------------------------------------------------------------- audio files
def _soundfile_audio(source, max_seconds):
    sf = _require("soundfile")
    with sf.SoundFile(_source(source)) as handle:
        rate = int(handle.samplerate)
        stop = len(handle) / rate
        if max_seconds is not None:
            stop = min(stop, float(max_seconds))
        if stop <= 0:
            raise ValueError("Empty audio.")
        count = min(len(handle), math.ceil((stop + 1) * rate))
        channels = handle.read(frames=count, dtype="float32", always_2d=True)
    wave = resample(channels.mean(axis=1), rate, SAMPLE_RATE)
    wave = wave[: max(0, math.ceil(stop * SAMPLE_RATE - 1e-6))]
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError("Audio must contain finite, nonempty samples.")
    return wave


def _pyav_audio(source, max_seconds):
    av = _require("av")
    pieces, cursor = [], None
    with av.open(_source(source)) as container:
        if not container.streams.audio:
            raise ValueError("No audio stream.")
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        rate = int(stream.codec_context.sample_rate)
        origin = (
            float(stream.start_time * stream.time_base)
            if stream.start_time is not None
            else 0.0
        )
        stop = float("inf") if max_seconds is None else origin + float(max_seconds)
        planar = av.AudioResampler(format="fltp", layout=stream.layout.name, rate=rate)

        def consume(frame):
            nonlocal cursor
            point = (
                float(frame.pts * frame.time_base)
                if frame.pts is not None
                else (cursor or origin)
            )
            data = frame.to_ndarray()
            lo = max(0, math.ceil((origin - point) * rate - 1e-6))
            hi = data.shape[1]
            if math.isfinite(stop):
                hi = min(hi, math.ceil((stop - point) * rate - 1e-6))
            if hi <= lo:
                return
            actual = point + lo / rate
            if cursor is not None and abs(actual - cursor) > 0.002:
                raise ValueError("Audio PTS discontinuity.")
            pieces.append(data[:, lo:hi].copy())
            cursor = point + hi / rate

        for frame in container.decode(stream):
            if frame.pts is not None and float(frame.pts * frame.time_base) >= stop:
                break
            for output in planar.resample(frame):
                consume(output)
        for output in planar.resample(None):
            consume(output)
    if not pieces:
        raise ValueError("Empty audio.")
    wave = resample(np.concatenate(pieces, axis=1).mean(axis=0), rate, SAMPLE_RATE)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError("Audio must contain finite, nonempty samples.")
    return wave


def read_audio(source, max_seconds: Optional[float] = MAX_AUDIO_SECONDS) -> np.ndarray:
    """A file path or bytes -> mono float32 at 16 kHz, at most ``max_seconds``."""
    errors = []
    for name, reader in (("SoundFile", _soundfile_audio), ("PyAV", _pyav_audio)):
        try:
            return reader(source, max_seconds)
        except ImportError:
            raise
        except Exception as e:  # try the next decoder, as the reference does
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
    raise ValueError("Cannot decode audio: " + " | ".join(errors))


# --------------------------------------------------------------------- log-mel
def _hz_to_mel(freq):
    freq = np.asarray(freq, dtype=np.float64)
    mels = 3.0 * freq / 200.0
    log_region = freq >= 1000.0
    log_mels = 15.0 + np.log(np.maximum(freq, 1e-12) / 1000.0) * (27.0 / np.log(6.4))
    return np.where(log_region, log_mels, mels)


def _mel_to_hz(mels):
    mels = np.asarray(mels, dtype=np.float64)
    freq = 200.0 * mels / 3.0
    log_region = mels >= 15.0
    log_freq = 1000.0 * np.exp(np.log(6.4) / 27.0 * (mels - 15.0))
    return np.where(log_region, log_freq, freq)


def mel_filters(n_mels: int = 80, n_fft: int = 400) -> np.ndarray:
    """Slaney-scale, Slaney-normalised mel filter bank: (n_fft // 2 + 1, n_mels)."""
    n_bins = 1 + n_fft // 2
    mel_freqs = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), n_mels + 2)
    filter_freqs = _mel_to_hz(mel_freqs)
    fft_freqs = np.linspace(0, SAMPLE_RATE // 2, n_bins)
    diff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    bank = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    return bank * enorm[None, :]


_MEL_FILTERS = None
# torch.hann_window(400), periodic
_HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32)


def log_mel(chunk: np.ndarray) -> np.ndarray:
    """One 30 s chunk (zero-padded to 480000 samples) -> (80, 3000) float32."""
    global _MEL_FILTERS
    if _MEL_FILTERS is None:
        _MEL_FILTERS = mel_filters().astype(np.float32)
    n = SAMPLE_RATE * CHUNK_SECONDS
    x = np.zeros(n, np.float32)
    x[: min(n, len(chunk))] = chunk[:n]
    x = np.pad(x, (200, 200), mode="reflect")  # center=True, reflect padding
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(1 + n // 160, 400), strides=(x.strides[0] * 160, x.strides[0])
    )
    spec = np.fft.rfft(frames * _HANN, axis=-1)
    power = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)[:-1]
    mel = (power @ _MEL_FILTERS).T
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


def audio_tokens(num_samples: int) -> int:
    """Audio placeholder tokens for a 16 kHz waveform: 150 per started 30 s chunk."""
    n = SAMPLE_RATE * CHUNK_SECONDS
    return int(math.ceil(max(1, num_samples) / n) * TOKENS_PER_CHUNK)


def whisper_features(wave: np.ndarray) -> Tuple[np.ndarray, int]:
    """Mono 16 kHz waveform -> (chunks, 80, 3000) log-mel features and the number
    of audio tokens they become."""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        wave = np.zeros(1, np.float32)
    length = audio_tokens(wave.shape[0])
    if wave.shape[0] < SAMPLE_RATE:
        wave = np.pad(wave, (0, SAMPLE_RATE - wave.shape[0]))
    n = SAMPLE_RATE * CHUNK_SECONDS
    chunks = [log_mel(wave[o : o + n]) for o in range(0, wave.shape[0], n)]
    return np.stack(chunks), length


# --------------------------------------------------------------------- video
def smart_resize(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int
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


def _open_video_stream(container):
    if not container.streams.video:
        raise ValueError("No video stream.")
    stream = container.streams.video[0]
    stream.codec_context.thread_count = 1
    return stream


def decode_video(
    source, max_frames: int = 64, fps: float = 1.0
) -> Tuple[List[Image.Image], List[float]]:
    """Frames picked by source frame index at ``fps`` (at most ``max_frames``,
    else evenly re-picked) as RGB images at the source size, with their
    timestamps (frame index / source fps)."""
    av = _require("av")
    if max_frames < 1 or fps <= 0:
        raise ValueError("Invalid video sampling options.")

    with av.open(_source(source)) as container:
        stream = _open_video_stream(container)
        total, source_fps = int(stream.frames or 0), float(stream.average_rate or 0)
    if not total or not (np.isfinite(source_fps) and source_fps > 0):
        first = last = None
        total = 0
        with av.open(_source(source)) as container:
            for frame in container.decode(_open_video_stream(container)):
                if frame.pts is not None:
                    last = float(frame.pts * frame.time_base)
                    if total == 0:
                        first = last
                total += 1
        if not total:
            raise ValueError("Video has no decodable frames.")
        if not (np.isfinite(source_fps) and source_fps > 0):
            if total < 2 or first is None or last is None or last <= first:
                raise ValueError("Missing verifiable source FPS.")
            source_fps = (total - 1) / (last - first)

    def sample(count):
        indices = range(0, count, max(1, round(source_fps / fps)))
        if len(indices) > max_frames:
            indices = [
                round(i / max(1, max_frames - 1) * (count - 1))
                for i in range(max_frames)
            ]
        wanted, pictures, actual = set(indices), {}, 0
        with av.open(_source(source)) as container:
            for index, frame in enumerate(
                container.decode(_open_video_stream(container))
            ):
                actual += 1
                if index in wanted:
                    pictures[index] = Image.fromarray(frame.to_ndarray(format="rgb24"))
        return actual, list(indices), pictures

    actual, indices, pictures = sample(total)
    if not actual:
        raise ValueError("Empty video.")
    if actual != total:
        total = actual
        actual, indices, pictures = sample(total)
        if actual != total:
            raise ValueError("Unstable frame count.")
    return [pictures[i] for i in indices], [i / source_fps for i in indices]


class VideoAudioPolicy:
    """``media_loader.VideoAudioPolicy`` with the reference processor's values."""

    def __init__(
        self,
        factor: int = 32,
        media_token_budget: int = 8192,
        max_frame_tokens: int = 512,
        min_frame_tokens: int = 4,
        max_seconds: float = MAX_AUDIO_SECONDS,
        max_frames: int = 64,
    ):
        if max_frames < 2 or max_frames % 2:
            raise ValueError("Audio-visual max_frames must be an even integer >= 2.")
        self.factor = factor
        self.media_token_budget = int(media_token_budget)
        self.max_frame_pixels = int(max_frame_tokens) * factor**2
        self.min_frame_pixels = int(min_frame_tokens) * factor**2
        self.max_seconds = float(max_seconds)
        self.max_frames = max_frames

    def window(self, video_start, video_end, audio_start, audio_end):
        bounds = (video_start, video_end, audio_start, audio_end)
        if not all(math.isfinite(x) for x in bounds) or audio_end <= audio_start:
            raise ValueError("Invalid audio-visual time bounds.")
        start = max(video_start, audio_start)
        if min(video_end, audio_end) - start <= 0:
            raise ValueError("No positive common audio-visual window.")
        end = min(audio_end, start + self.max_seconds)
        video_end = min(video_end, end)
        duration = video_end - start
        fps = min(1.0, self.max_frames / duration)
        frames = min(self.max_frames, max(1, math.ceil(duration * fps - 1e-7)))
        return dict(start=start, end=end, video_end=video_end, fps=fps, frames=frames)

    def budget(self, frames, audio_samples):
        audio = audio_tokens(audio_samples) if audio_samples > 0 else 0
        visual = self.media_token_budget - audio
        groups = (frames + 1) // 2
        max_pixels = min(self.max_frame_pixels, visual * self.factor**2 // groups)
        if audio_samples <= 0 or max_pixels < self.min_frame_pixels:
            raise ValueError("The media budget cannot hold this audio and video.")
        return dict(max_pixels=max_pixels, total_pixels=visual * self.factor**2)


def _track_bounds(path, container, stream):
    av = _require("av")
    if (
        stream.start_time is not None
        and stream.duration is not None
        and stream.duration > 0
    ):
        start = float(stream.start_time * stream.time_base)
        return start, start + float(stream.duration * stream.time_base)
    tag = re.fullmatch(
        r"(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)", stream.metadata.get("DURATION", "")
    )
    if (
        tag
        and stream.start_time is not None
        and "matroska" in container.format.name.split(",")
    ):
        start = float(stream.start_time * stream.time_base)
        hours, minutes, seconds = tag.groups()
        end = 3600 * int(hours) + 60 * int(minutes) + float(seconds)
        if end > start:
            return start, end
    first = last = last_end = None
    with av.open(path) as scan:
        for packet in scan.demux(scan.streams[stream.index]):
            if packet.pts is None or packet.time_base is None:
                continue
            t = packet.pts * packet.time_base
            first = t if first is None else min(first, t)
            if last is None or t >= last:
                last = t
                last_end = (
                    t + packet.duration * packet.time_base
                    if packet.duration and packet.duration > 0
                    else None
                )
    if first is None or last_end is None or last_end <= first:
        raise ValueError(f"Missing verifiable {stream.type} time bounds.")
    start = (
        float(stream.start_time * stream.time_base)
        if stream.start_time is not None
        else float(first)
    )
    if float(last_end) <= start:
        raise ValueError(f"Invalid {stream.type} end timestamp.")
    return start, float(last_end)


def _frames_on_grid(path, start, end, fps, count, height, width):
    """``decode_worker.decode_video_frames_pyav``: the frame nearest to each point
    of ``start + k / fps``, scaled by FFmpeg."""
    av = _require("av")
    frames, pts = [], []
    grid = start + np.arange(count) / fps
    previous = None

    def append(frame, t):
        picture = frame.reformat(
            width=width, height=height, format="rgb24", interpolation="BICUBIC"
        )
        frames.append(picture.to_ndarray())
        pts.append(t)

    with av.open(path) as container:
        stream = _open_video_stream(container)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Missing video PTS.")
            t = float(frame.pts * frame.time_base)
            if previous is not None and t <= previous[0]:
                raise ValueError("Non-monotonic video PTS.")
            if t >= end:
                break
            while len(frames) < count and grid[len(frames)] <= t:
                wanted = grid[len(frames)]
                chosen = (t, frame)
                if (
                    previous is not None
                    and previous[0] >= start
                    and wanted - previous[0] < t - wanted
                ):
                    chosen = previous
                append(chosen[1], chosen[0])
            previous = (t, frame)
            if len(frames) == count:
                break
        if previous is not None:
            while (
                len(frames) < count and 0 <= grid[len(frames)] - previous[0] <= 1 / fps
            ):
                append(previous[1], previous[0])
    if len(frames) != count or max(abs(np.asarray(pts) - grid)) > 1 / fps:
        raise ValueError("Decoded video does not cover the requested sampling grid.")
    return frames, pts


def _external_audio(path, max_seconds):
    av = _require("av")
    limit = math.ceil(max_seconds * SAMPLE_RATE)
    pieces, count, origin = [], 0, None
    with av.open(_source(path)) as container:
        if len(container.streams.audio) != 1:
            raise ValueError("External audio needs exactly one audio track.")
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)

        def consume(frame):
            nonlocal count, origin
            if count >= limit:
                return
            if frame.pts is None:
                raise ValueError("Missing external audio PTS.")
            t = float(frame.pts * frame.time_base)
            if origin is None:
                origin = t
            if abs(t - origin - count / SAMPLE_RATE) > 0.002:
                raise ValueError("External audio PTS discontinuity.")
            values = frame.to_ndarray().reshape(-1)[: limit - count]
            pieces.append(values.copy())
            count += len(values)

        for frame in container.decode(stream):
            for output in resampler.resample(frame):
                consume(output)
            if count >= limit:
                break
        for output in resampler.resample(None):
            consume(output)
    if not count:
        raise ValueError("Empty external audio.")
    return np.concatenate(pieces)


def _own_soundtrack(path, start, end):
    """The video file's audio track over [start, end), mono 16 kHz by FFmpeg."""
    av = _require("av")
    pieces, cursor, tolerance = [], None, 0.002
    with av.open(path) as container:
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)

        def consume(frame):
            nonlocal cursor
            if frame.pts is None:
                raise ValueError("Missing decoded audio PTS.")
            t = float(frame.pts * frame.time_base)
            values = frame.to_ndarray().reshape(-1)
            lo = max(0, math.ceil((start - t) * SAMPLE_RATE - 1e-06))
            hi = min(len(values), math.ceil((end - t) * SAMPLE_RATE - 1e-06))
            if hi <= lo:
                return
            actual = t + lo / SAMPLE_RATE
            expected = start if cursor is None else cursor
            if abs(actual - expected) > tolerance:
                raise ValueError(
                    f"Audio PTS discontinuity: actual={actual}, expected={expected}"
                )
            pieces.append(values[lo:hi].copy())
            cursor = actual + (hi - lo) / SAMPLE_RATE

        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Missing source audio PTS.")
            if float(frame.pts * frame.time_base) >= end + 0.1:
                break
            for output in resampler.resample(frame):
                consume(output)
        for output in resampler.resample(None):
            consume(output)
    if not pieces or abs(cursor - end) > tolerance:
        raise ValueError("Decoded audio does not cover the audio-visual window.")
    wave = np.concatenate(pieces)
    if abs(len(wave) / SAMPLE_RATE - (end - start)) > tolerance:
        raise ValueError("Cumulative audio timing drift.")
    return wave


def decode_av(
    path,
    audio=None,
    factor: int = 32,
    max_frames: int = 64,
    max_seconds: float = MAX_AUDIO_SECONDS,
) -> Dict[str, Any]:
    """A video file with its own soundtrack, or with ``audio`` (a separate file)
    aligned to the video's first frame, decoded as the reference ``ReadVideoAudio``
    does.

    Returns frames (HxWx3 uint8, already at the model's size), the 16 kHz mono
    waveform, the sampling fps, the window start and per-frame timestamps
    relative to it, and the per-frame pixel limits for the second resize pass.
    """
    av = _require("av")
    path = str(path)
    policy = VideoAudioPolicy(
        factor=factor, max_seconds=max_seconds, max_frames=max_frames
    )
    if audio is not None:
        wave = _external_audio(audio, max_seconds)
        with av.open(path) as container:
            if len(container.streams.video) != 1:
                raise ValueError("Audio-visual input needs exactly one video track.")
            stream = container.streams.video[0]
            video_start, video_end = _track_bounds(path, container, stream)
            height, width = stream.height, stream.width
        plan = policy.window(0, video_end - video_start, 0, len(wave) / SAMPLE_RATE)
        wave = wave[: math.ceil(plan["end"] * SAMPLE_RATE - 1e-6)].copy()
        budget = policy.budget(plan["frames"], len(wave))
        h, w = smart_resize(
            height, width, factor, policy.min_frame_pixels, budget["max_pixels"]
        )
        frames, pts = _frames_on_grid(
            path,
            video_start,
            video_start + plan["video_end"],
            plan["fps"],
            plan["frames"],
            h,
            w,
        )
        pts = [p - video_start for p in pts]
        start = plan["start"]
    else:
        with av.open(path) as container:
            if len(container.streams.video) != 1 or len(container.streams.audio) != 1:
                raise ValueError(
                    "use_audio_in_video needs a file with one video track and one "
                    "audio track."
                )
            video, sound = container.streams.video[0], container.streams.audio[0]
            video_start, video_end = _track_bounds(path, container, video)
            audio_start, audio_end = _track_bounds(path, container, sound)
            plan = policy.window(video_start, video_end, audio_start, audio_end)
            height, width = video.height, video.width
        start = plan["start"]
        wave = _own_soundtrack(path, start, plan["end"])
        budget = policy.budget(plan["frames"], len(wave))
        h, w = smart_resize(
            height, width, factor, policy.min_frame_pixels, budget["max_pixels"]
        )
        frames, pts = _frames_on_grid(
            path, start, plan["video_end"], plan["fps"], plan["frames"], h, w
        )
    return dict(
        frames=frames,
        audio=wave.astype(np.float32),
        fps=plan["fps"],
        start=start,
        frame_timestamps=[float(t) - start for t in pts],
        min_pixels=policy.min_frame_pixels,
        max_pixels=budget["max_pixels"],
        total_pixels=budget["total_pixels"],
    )
