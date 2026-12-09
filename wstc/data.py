"""Exact existing PCM decoding, eight-window sampling and preprocessing."""
import wave
from pathlib import Path

import numpy as np


def decode_pcm(raw, width):
    if width == 3:
        a = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)
        v = (v ^ 0x800000) - 0x800000
        return v.astype(np.float32) / 8388608.
    if width == 2:
        return np.frombuffer(raw, "<i2").astype(np.float32) / 32768.
    if width == 4:
        return np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.
    raise ValueError(f"Unsupported integer PCM sample width: {width} bytes")


def load_wav_clips(path):
    """Return raw full-scale float32 [8, 2048] and sample starts.

    Preserve the original one-second margins. Do not resample or convert stereo.
    """
    with wave.open(str(Path(path)), "rb") as w:
        rate, channels = w.getframerate(), w.getnchannels()
        width, frames = w.getsampwidth(), w.getnframes()
        if rate != 48000 or channels != 1 or w.getcomptype() != "NONE":
            raise ValueError("Expected uncompressed 48 kHz mono integer-PCM WAV")
        if frames <= 2 * rate + 2048:
            raise ValueError("WAV is too short for the frozen eight-window sampling rule")
        starts = np.linspace(rate, frames - rate - 2048, 8).round().astype(int)
        clips = []
        for start in starts:
            w.setpos(int(start))
            raw = w.readframes(2048)
            if len(raw) != 2048 * width:
                raise ValueError("Truncated WAV payload")
            clips.append(decode_pcm(raw, width))
    return np.stack(clips), starts


def preprocess(clips, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Source RMS scale must be finite and positive")
    x = np.array(clips, dtype=np.float32, copy=True)
    if x.ndim != 3 or x.shape[1:] != (8, 2048) or not np.isfinite(x).all():
        raise ValueError("Expected finite raw PCM clips shaped [recordings, 8, 2048]")
    x -= x.mean(axis=-1, keepdims=True)
    x /= scale
    return x


def arrays(cache, records, indices, scale):
    return preprocess(cache[indices], scale), np.array(
        [records[i]["label"] for i in indices], dtype=np.int64
    )
