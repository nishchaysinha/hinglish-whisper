"""Balanced multilingual streaming dataset for Shrutilipi."""

from typing import Dict, List, Any, Iterable, Optional
import numpy as np
import torchaudio
import io

from datasets import load_dataset
from torch.utils.data import IterableDataset

from utils import pick_first_existing_key
from transliterate import hindi_to_hinglish


def manual_decode_audio(audio_data, target_sr: int = 16000) -> Optional[Dict[str, Any]]:
    """
    Decode audio from AudioDecoder object or dict.
    
    Returns dict with 'array' and 'sampling_rate' keys, or None if invalid.
    """
    if audio_data is None:
        return None
    
    try:
        # If it's already properly decoded dict
        if isinstance(audio_data, dict) and "array" in audio_data and "sampling_rate" in audio_data:
            if audio_data["array"] is not None:
                return audio_data
        
        # Handle AudioDecoder object (from torchcodec)
        if hasattr(audio_data, 'get_all_samples'):
            # Call get_all_samples() to get AudioSamples object
            samples = audio_data.get_all_samples()
            
            # AudioSamples has .data (tensor) and .sample_rate attributes
            waveform_tensor = samples.data  # Shape: [channels, samples]
            sr = samples.sample_rate
            
            # Convert to mono if multi-channel
            if waveform_tensor.shape[0] > 1:
                waveform_tensor = waveform_tensor.mean(dim=0, keepdim=True)
            
            # Resample if needed
            if sr != target_sr:
                waveform_tensor = torchaudio.functional.resample(waveform_tensor, sr, target_sr)
                sr = target_sr
            
            # Convert to numpy and squeeze
            waveform = waveform_tensor.squeeze().numpy().astype(np.float32)
            
            return {"array": waveform, "sampling_rate": sr}
        
        # Fallback: try to extract path/bytes and load with torchaudio
        path = None
        audio_bytes = None
        
        if isinstance(audio_data, dict):
            path = audio_data.get('path')
            audio_bytes = audio_data.get('bytes')
        elif isinstance(audio_data, str):
            path = audio_data
        
        if path:
            waveform, sr = torchaudio.load(path)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            if sr != target_sr:
                waveform = torchaudio.functional.resample(waveform, sr, target_sr)
                sr = target_sr
            return {"array": waveform.squeeze().numpy().astype(np.float32), "sampling_rate": sr}
        
        return None
        
    except Exception as e:
        # Skip corrupted audio files
        return None


class BalancedMultiLangShrutilipi(IterableDataset):
    """
    Streams Shrutilipi language configs and yields a balanced mix.

    Each yielded example has:
      - "audio": {"array": float32 np.ndarray, "sampling_rate": int}
      - "text": transcript string
      - "lang": language config name
    """

    def __init__(
        self,
        dataset_name: str,
        languages: List[str],
        split: str = "train",
        streaming: bool = True,
        max_hours_per_lang: Optional[float] = None,  # optional cap for quick experiments
        shuffle_buffer: int = 2000,
        seed: int = 42,
        transliterate: bool = False,  # Convert Devanagari to Latin script
    ):
        super().__init__()
        self.dataset_name = dataset_name
        self.languages = languages
        self.split = split
        self.streaming = streaming
        self.max_hours_per_lang = max_hours_per_lang
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.transliterate = transliterate
        
        # Cache for column names (avoid re-detecting every time)
        self._column_cache: Dict[str, Dict[str, str]] = {}
    
    def _detect_columns(self, lang: str) -> Dict[str, str]:
        """Detect and cache audio/text column names for a language."""
        if lang in self._column_cache:
            return self._column_cache[lang]
        
        # Load one example to detect columns
        ds = load_dataset(self.dataset_name, lang, split=self.split, streaming=self.streaming)
        first_example = next(iter(ds))
        
        # Detect audio column
        audio_column = None
        for possible_name in ["audio_filepath", "audio", "file", "path"]:
            if possible_name in first_example:
                audio_column = possible_name
                break
        
        if audio_column is None:
            raise ValueError(f"Could not find audio column. Available columns: {list(first_example.keys())}")
        
        # Detect text key
        text_key = pick_first_existing_key(first_example, ["text", "sentence", "transcript", "normalized_text", "utt", "label"])
        
        # Cache it
        self._column_cache[lang] = {"audio": audio_column, "text": text_key}
        return self._column_cache[lang]

    def _make_lang_iter(self, lang: str) -> Iterable[Dict[str, Any]]:
        # Get cached column names (only does detection once per language)
        columns = self._detect_columns(lang)
        audio_column = columns["audio"]
        text_key = columns["text"]
        
        # Load dataset
        ds = load_dataset(self.dataset_name, lang, split=self.split, streaming=self.streaming)
        
        # Streaming shuffle (buffered)
        ds = ds.shuffle(buffer_size=self.shuffle_buffer, seed=self.seed)
        
        it = iter(ds)

        # Yield examples with manually decoded audio
        if self.max_hours_per_lang is None:
            for ex in it:
                # Manually decode audio using torchaudio (bypasses datasets' issues)
                audio_data = manual_decode_audio(ex[audio_column], target_sr=16000)
                if audio_data is None:
                    continue
                text = ex[text_key]
                if self.transliterate:
                    text = hindi_to_hinglish(text)
                yield {"audio": audio_data, "text": text, "lang": lang}
        else:
            max_seconds = float(self.max_hours_per_lang) * 3600.0
            seen = 0.0
            for ex in it:
                # Manually decode audio using torchaudio
                audio_data = manual_decode_audio(ex[audio_column], target_sr=16000)
                if audio_data is None:
                    continue
                    
                a = audio_data["array"]
                sr = audio_data["sampling_rate"]
                dur = float(len(a)) / float(sr)
                seen += dur
                text = ex[text_key]
                if self.transliterate:
                    text = hindi_to_hinglish(text)
                yield {"audio": audio_data, "text": text, "lang": lang}
                if seen >= max_seconds:
                    break

    def __iter__(self):
        # Create per-language iterators
        lang_iters = {lang: iter(self._make_lang_iter(lang)) for lang in self.languages}

        # Round-robin sampling to balance languages
        # (If one iterator exhausts due to cap, we restart it.)
        idx = 0
        while True:
            lang = self.languages[idx % len(self.languages)]
            idx += 1
            try:
                yield next(lang_iters[lang])
            except StopIteration:
                lang_iters[lang] = iter(self._make_lang_iter(lang))
                yield next(lang_iters[lang])
