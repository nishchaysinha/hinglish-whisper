"""Data collator for batching audio samples with augmentation."""

from dataclasses import dataclass
from typing import List, Dict, Any

import torch
import torchaudio
from transformers import WhisperProcessor

from augmentation import PhoneCallAugment


@dataclass
class WhisperCallCollator:
    """
    Collator for Whisper training that:
    - Applies phone call augmentation
    - Converts audio to features
    - Handles per-sample language conditioning
    """
    
    processor: WhisperProcessor
    augment: PhoneCallAugment
    max_audio_seconds: float = 30.0
    max_label_len: int = 256

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Apply augmentation + length trim, then extract features
        input_features = []
        label_ids = []
        langs = []

        for ex in batch:
            audio = ex["audio"]
            text = ex["text"]
            lang = ex["lang"]

            wav = audio["array"]
            sr = audio["sampling_rate"]

            # Trim very long audio (Whisper typically uses ~30s chunks)
            max_len = int(sr * self.max_audio_seconds)
            if len(wav) > max_len:
                start = 0  # deterministic; replace with random offset if desired
                wav = wav[start : start + max_len]

            # Phone-call simulation
            wav_aug, sr_aug = self.augment(wav, sr)

            # Whisper expects 16k for feature extractor (processor handles resampling? safer to resample here)
            if sr_aug != 16000:
                wav_t = torch.tensor(wav_aug, dtype=torch.float32)
                wav_t = torchaudio.functional.resample(wav_t, orig_freq=sr_aug, new_freq=16000)
                wav_aug = wav_t.numpy()
                sr_aug = 16000

            # Features
            feats = self.processor.feature_extractor(
                wav_aug, sampling_rate=sr_aug, return_tensors="pt"
            ).input_features[0]
            input_features.append(feats)

            # Per-sample language conditioning:
            # Whisper uses special prefix tokens for (language, task).
            # We set prefix for each sample individually.
            self.processor.tokenizer.set_prefix_tokens(language=lang, task="transcribe")

            labels = self.processor.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_label_len,
            ).input_ids[0]

            label_ids.append(labels)
            langs.append(lang)

        # Pad features
        input_features = torch.stack(input_features, dim=0)

        # Pad labels
        label_ids_padded = torch.nn.utils.rnn.pad_sequence(
            label_ids, batch_first=True, padding_value=self.processor.tokenizer.pad_token_id
        )
        # Replace pad tokens with -100 for loss masking
        labels_out = label_ids_padded.masked_fill(
            label_ids_padded == self.processor.tokenizer.pad_token_id, -100
        )

        # Don't include langs in output - accelerate can't concatenate strings
        # Could log them separately if needed for debugging
        return {
            "input_features": input_features,
            "labels": labels_out,
        }
