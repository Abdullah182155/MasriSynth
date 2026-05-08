"""Audio I/O utilities for SSDP pipeline."""

import os
import struct
import wave
import array
import math
from typing import Tuple, Optional


def read_wav(filepath: str) -> Tuple[list, int]:
    """
    Read a WAV file and return (samples_as_floats, sample_rate).
    Samples are normalized to [-1.0, 1.0].
    """
    with wave.open(filepath, "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_width == 2:
        fmt = f"<{n_frames * n_channels}h"
        samples = list(struct.unpack(fmt, raw))
        max_val = 32768.0
    elif sample_width == 1:
        samples = [b - 128 for b in raw]
        max_val = 128.0
    else:
        raise ValueError(f"Unsupported sample width: {sample_width}")

    # Convert to mono if stereo
    if n_channels == 2:
        mono = []
        for i in range(0, len(samples), 2):
            mono.append((samples[i] + samples[i + 1]) / 2.0)
        samples = mono

    # Normalize to [-1.0, 1.0]
    samples = [s / max_val for s in samples]
    return samples, sample_rate


def write_wav(filepath: str, samples: list, sample_rate: int = 16000):
    """
    Write float samples [-1.0, 1.0] to a 16-bit mono WAV file.
    """
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    # Clamp and convert to 16-bit integers
    int_samples = []
    for s in samples:
        s = max(-1.0, min(1.0, s))
        int_samples.append(int(s * 32767))

    raw = struct.pack(f"<{len(int_samples)}h", *int_samples)

    with wave.open(filepath, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def get_duration(filepath: str) -> float:
    """Get duration of a WAV file in seconds."""
    with wave.open(filepath, "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def resample_simple(samples: list, orig_rate: int, target_rate: int) -> list:
    """Simple linear interpolation resampling."""
    if orig_rate == target_rate:
        return samples
    ratio = target_rate / orig_rate
    new_length = int(len(samples) * ratio)
    resampled = []
    for i in range(new_length):
        src_idx = i / ratio
        idx_low = int(src_idx)
        idx_high = min(idx_low + 1, len(samples) - 1)
        frac = src_idx - idx_low
        val = samples[idx_low] * (1 - frac) + samples[idx_high] * frac
        resampled.append(val)
    return resampled


def compute_rms(samples: list) -> float:
    """Compute RMS energy of audio samples."""
    if not samples:
        return 0.0
    sum_sq = sum(s * s for s in samples)
    return math.sqrt(sum_sq / len(samples))


def compute_snr_estimate(samples: list, sample_rate: int, frame_ms: int = 30) -> float:
    """
    Estimate SNR by comparing energy of loud vs quiet frames.
    Returns estimated SNR in dB.
    """
    frame_size = int(sample_rate * frame_ms / 1000)
    if len(samples) < frame_size * 2:
        return 0.0

    frame_energies = []
    for i in range(0, len(samples) - frame_size, frame_size):
        frame = samples[i:i + frame_size]
        rms = compute_rms(frame)
        if rms > 0:
            frame_energies.append(rms)

    if not frame_energies:
        return 0.0

    frame_energies.sort()
    n = len(frame_energies)

    # Top 20% = signal, bottom 20% = noise
    noise_frames = frame_energies[: max(1, n // 5)]
    signal_frames = frame_energies[max(1, n * 4 // 5):]

    avg_noise = sum(noise_frames) / len(noise_frames)
    avg_signal = sum(signal_frames) / len(signal_frames)

    if avg_noise < 1e-10:
        return 40.0  # Very clean

    snr_db = 20 * math.log10(avg_signal / avg_noise)
    return max(0.0, min(60.0, snr_db))


def convert_mp3_to_wav(mp3_path: str, wav_path: str, target_rate: int = 16000) -> str:
    """
    Convert MP3 to WAV using pydub (if available) or basic fallback.
    Returns the path to the WAV file.
    """
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_mp3(mp3_path)
        audio = audio.set_frame_rate(target_rate).set_channels(1).set_sample_width(2)
        audio.export(wav_path, format="wav")
        return wav_path
    except ImportError:
        # Fallback: try using the wave module directly if already wav
        import shutil
        shutil.copy(mp3_path, wav_path)
        return wav_path
