"""
Inference script for Hindi ASR with Hinglish (romanized) output.

Usage:
    # From audio file
    python inference_hinglish.py audio.wav
    
    # From microphone (records for N seconds)
    python inference_hinglish.py --mic --duration 5
    
    # Use specific checkpoint
    python inference_hinglish.py audio.wav --checkpoint ./whisper_hindi/checkpoint-5000
"""

import argparse
import sys
import numpy as np
import torch
import torchaudio
from pathlib import Path


def load_model(checkpoint_path: str = None):
    """Load the trained Hinglish ASR model."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    
    # Default to latest checkpoint or final model
    if checkpoint_path is None:
        # Try common paths
        candidates = [
            "./whisper_hindi/final",
            "./whisper_hindi/checkpoint-10000",
            "./whisper_hindi/checkpoint-5000",
            "./whisper_hindi/checkpoint-1000",
        ]
        for path in candidates:
            if Path(path).exists():
                checkpoint_path = path
                break
        
        if checkpoint_path is None:
            print("❌ No trained model found. Train first with: accelerate launch train.py --mode hindi")
            sys.exit(1)
    
    print(f"📦 Loading model from {checkpoint_path}")
    processor = WhisperProcessor.from_pretrained(checkpoint_path)
    model = WhisperForConditionalGeneration.from_pretrained(checkpoint_path)
    
    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded on {device}")
    return model, processor, device


def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load and preprocess audio file."""
    waveform, sr = torchaudio.load(path)
    
    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    # Resample if needed
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)
    
    return waveform.squeeze().numpy()


def record_audio(duration: float, sample_rate: int = 16000) -> np.ndarray:
    """Record audio from microphone."""
    try:
        import sounddevice as sd
    except ImportError:
        print("❌ sounddevice not installed. Run: pip install sounddevice")
        sys.exit(1)
    
    print(f"🎤 Recording for {duration} seconds... Speak now!")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()
    print("✅ Recording complete!")
    
    return audio.squeeze()


def trim_silence(audio: np.ndarray, sr: int = 16000, threshold_db: float = -40, min_silence_sec: float = 0.8) -> np.ndarray:
    """Trim trailing silence from audio."""
    # Convert to amplitude threshold
    threshold = 10 ** (threshold_db / 20)
    
    # Find last sample above threshold
    abs_audio = np.abs(audio)
    
    # Use a sliding window to find sustained audio
    window_size = int(0.05 * sr)  # 50ms window
    
    last_audio_idx = len(audio)
    for i in range(len(audio) - 1, window_size, -window_size):
        window = abs_audio[max(0, i - window_size):i]
        if np.mean(window) > threshold:
            last_audio_idx = i
            break
    
    # Only trim if there's significant silence (>min_silence_sec)
    silence_duration = (len(audio) - last_audio_idx) / sr
    if silence_duration > min_silence_sec:
        # Keep a small buffer
        buffer_samples = int(0.3 * sr)
        trim_idx = min(last_audio_idx + buffer_samples, len(audio))
        return audio[:trim_idx]
    
    return audio


def transcribe(model, processor, audio: np.ndarray, device: str) -> str:
    """Transcribe audio to Hinglish text."""
    # Trim silence to reduce hallucination
    audio = trim_silence(audio)
    
    # Get audio duration for dynamic token limit
    duration_sec = len(audio) / 16000
    
    # Prepare input features
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    input_features = inputs.input_features.to(device)
    
    # Dynamic token limit based on audio length
    # ~3 tokens per second for Hindi speech is reasonable
    max_tokens = min(128, max(20, int(duration_sec * 4)))
    
    # Generate with anti-repetition settings
    with torch.no_grad():
        generated_ids = model.generate(
            input_features,
            max_new_tokens=max_tokens,
            num_beams=3,
            repetition_penalty=1.2,
            no_repeat_ngram_size=4,
            early_stopping=True,
            length_penalty=1.0,
        )
    
    # Decode
    transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    return transcription.strip()


def main():
    parser = argparse.ArgumentParser(description="Hindi ASR with Hinglish output")
    parser.add_argument("audio_path", nargs="?", help="Path to audio file")
    parser.add_argument("--mic", action="store_true", help="Record from microphone")
    parser.add_argument("--duration", type=float, default=5.0, help="Recording duration in seconds")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--loop", action="store_true", help="Continuous recording mode")
    args = parser.parse_args()
    
    if not args.audio_path and not args.mic:
        print("Usage: python inference_hinglish.py <audio.wav>")
        print("   or: python inference_hinglish.py --mic --duration 5")
        sys.exit(1)
    
    # Load model
    model, processor, device = load_model(args.checkpoint)
    
    if args.mic:
        if args.loop:
            # Continuous mode
            print("\n🔄 Continuous mode - Press Ctrl+C to stop\n")
            try:
                while True:
                    audio = record_audio(args.duration)
                    text = transcribe(model, processor, audio, device)
                    if text:
                        print(f"📝 {text}\n")
                    else:
                        print("(no speech detected)\n")
            except KeyboardInterrupt:
                print("\n👋 Stopped")
        else:
            # Single recording
            audio = record_audio(args.duration)
            text = transcribe(model, processor, audio, device)
            print(f"\n📝 Transcription:\n{text}")
    else:
        # From file
        if not Path(args.audio_path).exists():
            print(f"❌ File not found: {args.audio_path}")
            sys.exit(1)
        
        print(f"🎵 Loading {args.audio_path}")
        audio = load_audio(args.audio_path)
        
        print("🔄 Transcribing...")
        text = transcribe(model, processor, audio, device)
        
        print(f"\n📝 Transcription:\n{text}")


if __name__ == "__main__":
    main()
