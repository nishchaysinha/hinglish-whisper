"""Audio augmentation for robust ASR training."""

import math
import random
from typing import Tuple

import numpy as np
import torch
import torchaudio


class AudioAugment:
    """
    Flexible audio augmentation with multiple modes for variety:
    
    Augmentation modes (randomly selected per sample):
      1. CLEAN (30%) - No augmentation, original audio
      2. LIGHT_NOISE (25%) - Just add background noise
      3. PHONE_CALL (30%) - Full phone-call simulation (bandpass, codec, noise)
      4. HEAVY_NOISE (15%) - Aggressive noise for robustness
    
    This creates diverse training data that helps the model generalize.
    """

    def __init__(
        self,
        # Probability distribution for augmentation modes
        p_clean: float = 0.30,        # 30% clean (no augmentation)
        p_light_noise: float = 0.25,  # 25% light noise only
        p_phone_call: float = 0.30,   # 30% phone-call simulation
        p_heavy_noise: float = 0.15,  # 15% heavy noise
        # Phone-call settings
        p_dropout: float = 0.15,
        p_clipping: float = 0.25,
        target_sr_choices: Tuple[int, ...] = (8000, 16000),
        # Noise settings
        light_snr_db_range: Tuple[float, float] = (15.0, 25.0),  # Mild noise
        phone_snr_db_range: Tuple[float, float] = (8.0, 18.0),   # Moderate noise
        heavy_snr_db_range: Tuple[float, float] = (3.0, 10.0),   # Heavy noise
        dropout_ms_range: Tuple[int, int] = (30, 120),
        seed: int = 42,
    ):
        # Mode probabilities (should sum to 1.0)
        self.p_clean = p_clean
        self.p_light_noise = p_light_noise
        self.p_phone_call = p_phone_call
        self.p_heavy_noise = p_heavy_noise
        
        # Other settings
        self.p_dropout = p_dropout
        self.p_clipping = p_clipping
        self.target_sr_choices = target_sr_choices
        self.light_snr_db_range = light_snr_db_range
        self.phone_snr_db_range = phone_snr_db_range
        self.heavy_snr_db_range = heavy_snr_db_range
        self.dropout_ms_range = dropout_ms_range
        self.rng = random.Random(seed)

        # Bandpass filters cache
        self._bp_cache = {}
    
    def _select_mode(self) -> str:
        """Randomly select augmentation mode based on probabilities."""
        r = self.rng.random()
        cumulative = 0.0
        
        cumulative += self.p_clean
        if r < cumulative:
            return "clean"
        
        cumulative += self.p_light_noise
        if r < cumulative:
            return "light_noise"
        
        cumulative += self.p_phone_call
        if r < cumulative:
            return "phone_call"
        
        return "heavy_noise"

    def _bandpass(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        # Highpass 300, lowpass 3400 (approx telephone NB)
        # Using biquad filters; cascade is simple and fast.
        wav = torchaudio.functional.highpass_biquad(wav, sr, cutoff_freq=300.0)
        wav = torchaudio.functional.lowpass_biquad(wav, sr, cutoff_freq=3400.0)
        return wav

    def _mulaw_quantize(self, wav: torch.Tensor, mu: int = 255) -> torch.Tensor:
        # Approx mu-law companding + 8-bit quantization + expand
        # (Not exactly PSTN, but gives the right type of distortion.)
        x = wav.clamp(-1.0, 1.0)
        y = torch.sign(x) * torch.log1p(mu * x.abs()) / math.log1p(mu)
        # quantize to 256 levels
        q = torch.round((y + 1.0) * 127.5) / 127.5 - 1.0
        x_hat = torch.sign(q) * (1.0 / mu) * ((1.0 + mu) ** q.abs() - 1.0)
        return x_hat.clamp(-1.0, 1.0)

    def _make_noise(self, n: int, device: torch.device) -> torch.Tensor:
        # Simple "structured" synthetic noise:
        # mix of white + low-frequency hum + pink-ish component.
        white = torch.randn(n, device=device)

        # low-frequency hum (50/60 Hz random)
        hum_f = 50.0 if self.rng.random() < 0.5 else 60.0
        t = torch.arange(n, device=device) / 16000.0  # normalized time base
        hum = 0.2 * torch.sin(2 * math.pi * hum_f * t)

        # pink-ish: cumulative sum of white (very rough)
        pink = torch.cumsum(torch.randn(n, device=device), dim=0)
        pink = pink / (pink.std() + 1e-6)

        noise = 0.6 * white + 0.25 * pink + 0.15 * hum
        noise = noise / (noise.std() + 1e-6)
        return noise

    def _mix_at_snr(self, clean: torch.Tensor, noise: torch.Tensor, snr_db: float) -> torch.Tensor:
        # clean, noise: shape [T]
        clean_rms = clean.pow(2).mean().sqrt().clamp_min(1e-6)
        noise_rms = noise.pow(2).mean().sqrt().clamp_min(1e-6)
        desired_noise_rms = clean_rms / (10 ** (snr_db / 20.0))
        noise = noise * (desired_noise_rms / noise_rms)
        return (clean + noise).clamp(-1.0, 1.0)

    def _apply_dropout(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        # Zero out 1-3 random short spans (packet loss style)
        T = wav.numel()
        n_spans = 1 + int(self.rng.random() * 3)
        for _ in range(n_spans):
            ms = self.rng.randint(self.dropout_ms_range[0], self.dropout_ms_range[1])
            span = int(sr * (ms / 1000.0))
            if span <= 0 or span >= T:
                continue
            start = self.rng.randint(0, max(0, T - span))
            wav[start : start + span] = 0.0
        return wav

    def _apply_clipping(self, wav: torch.Tensor) -> torch.Tensor:
        # Mild soft clipping
        drive_db = self.rng.uniform(3.0, 10.0)
        drive = 10 ** (drive_db / 20.0)
        x = (wav * drive).clamp(-3.0, 3.0)
        return torch.tanh(x).clamp(-1.0, 1.0)

    @torch.no_grad()
    def __call__(self, wav_np: np.ndarray, sr: int) -> Tuple[np.ndarray, int]:
        # Convert to torch, normalize
        device = torch.device("cpu")
        wav = torch.tensor(wav_np, dtype=torch.float32, device=device)

        # Mono safety
        if wav.ndim > 1:
            wav = wav.mean(dim=-1)

        # Normalize peak (gentle)
        peak = wav.abs().max().clamp_min(1e-6)
        wav = (wav / peak).clamp(-1.0, 1.0)

        # Select augmentation mode
        mode = self._select_mode()
        
        # MODE 1: CLEAN - Return original audio (no augmentation)
        if mode == "clean":
            return wav.cpu().numpy().astype(np.float32), sr
        
        # MODE 2: LIGHT_NOISE - Just add mild background noise
        elif mode == "light_noise":
            snr_db = self.rng.uniform(*self.light_snr_db_range)
            noise = self._make_noise(wav.numel(), device=wav.device)
            wav = self._mix_at_snr(wav, noise, snr_db)
            return wav.cpu().numpy().astype(np.float32), sr
        
        # MODE 3: PHONE_CALL - Full phone simulation
        elif mode == "phone_call":
            # Resample to 8k/16k
            target_sr = self.rng.choice(self.target_sr_choices)
            if sr != target_sr:
                wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
                sr = target_sr

            # Bandpass telephone
            wav = self._bandpass(wav, sr)

            # Codec-like distortion
            wav = self._mulaw_quantize(wav)

            # Add noise (50% chance)
            if self.rng.random() < 0.5:
                snr_db = self.rng.uniform(*self.phone_snr_db_range)
                noise = self._make_noise(wav.numel(), device=wav.device)
                wav = self._mix_at_snr(wav, noise, snr_db)

            # Optional dropouts
            if self.rng.random() < self.p_dropout:
                wav = self._apply_dropout(wav, sr)

            # Optional clipping
            if self.rng.random() < self.p_clipping:
                wav = self._apply_clipping(wav)

            return wav.cpu().numpy().astype(np.float32), sr
        
        # MODE 4: HEAVY_NOISE - Aggressive noise for robustness
        else:  # heavy_noise
            snr_db = self.rng.uniform(*self.heavy_snr_db_range)
            noise = self._make_noise(wav.numel(), device=wav.device)
            wav = self._mix_at_snr(wav, noise, snr_db)
            
            # Also apply some clipping occasionally
            if self.rng.random() < 0.3:
                wav = self._apply_clipping(wav)
            
            return wav.cpu().numpy().astype(np.float32), sr


# Alias for backward compatibility
PhoneCallAugment = AudioAugment
