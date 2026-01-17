"""
Inference script to test trained Whisper model with your own voice.

Usage:
    # Test with audio file
    python inference.py --checkpoint ./whisper_test_run/checkpoint-1000 --audio my_audio.wav
    
    # Record from microphone (5 seconds)
    python inference.py --checkpoint ./whisper_test_run/checkpoint-1000 --record 5
    
    # Interactive mode (record multiple times)
    python inference.py --checkpoint ./whisper_test_run/checkpoint-1000 --interactive
"""

import argparse
import os
import sys
import numpy as np
import torch
import torchaudio
from transformers import WhisperProcessor, WhisperForConditionalGeneration


def load_model(checkpoint_path: str, device: str = "cuda"):
    """Load trained model and processor from checkpoint."""
    print(f"📂 Loading model from: {checkpoint_path}")
    
    processor = WhisperProcessor.from_pretrained(checkpoint_path)
    model = WhisperForConditionalGeneration.from_pretrained(checkpoint_path)
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded on {device}")
    return model, processor


def trim_silence(audio: np.ndarray, threshold: float = 0.005, sample_rate: int = 16000) -> np.ndarray:
    """Trim excessive silence from the end of audio (very conservative)."""
    # Only trim if there's more than 1 second of near-silence at the end
    window_size = int(0.1 * sample_rate)  # 100ms windows
    min_audio_length = int(1.0 * sample_rate)  # Keep at least 1 second
    
    if len(audio) < min_audio_length:
        return audio
    
    audio_abs = np.abs(audio)
    
    # Find the last point where audio is above threshold
    last_speech_idx = len(audio)
    
    for i in range(len(audio) - window_size, min_audio_length, -window_size):
        window_energy = np.mean(audio_abs[i:i + window_size])
        if window_energy > threshold:
            # Keep 0.8 seconds after last detected speech
            last_speech_idx = min(i + window_size + int(0.8 * sample_rate), len(audio))
            break
    
    # Only trim if we'd remove more than 1 second
    if len(audio) - last_speech_idx > sample_rate:
        trimmed = audio[:last_speech_idx]
        trim_duration = (len(audio) - len(trimmed)) / sample_rate
        print(f"   ✂️  Trimmed {trim_duration:.1f}s silence from end")
        return trimmed
    
    return audio


def load_audio(audio_path: str, target_sr: int = 16000) -> np.ndarray:
    """Load and preprocess audio file."""
    print(f"🎵 Loading audio: {audio_path}")
    
    waveform, sr = torchaudio.load(audio_path)
    
    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    # Resample to 16kHz
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    
    audio = waveform.squeeze().numpy()
    
    # Trim trailing silence to prevent hallucination
    audio = trim_silence(audio, sample_rate=target_sr)
    
    duration = len(audio) / target_sr
    print(f"   Duration: {duration:.2f}s, Sample rate: {target_sr}Hz")
    
    return audio


def record_audio(duration: float = 5.0, sample_rate: int = 16000) -> np.ndarray:
    """Record audio from microphone."""
    try:
        import sounddevice as sd
    except ImportError:
        print("❌ sounddevice not installed. Install with: pip install sounddevice")
        print("   Or use --audio to provide an audio file instead.")
        sys.exit(1)
    
    print(f"🎤 Recording for {duration} seconds... Speak now!")
    print("   (Press Ctrl+C to stop early)")
    
    try:
        audio = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()
        audio = audio.squeeze()
        
        # Trim trailing silence to prevent hallucination
        audio = trim_silence(audio, sample_rate=sample_rate)
        
        print(f"✅ Recorded {len(audio) / sample_rate:.2f}s of audio (after trimming)")
        return audio
    except KeyboardInterrupt:
        sd.stop()
        print("\n⏹️  Recording stopped early")
        audio = audio.squeeze()
        return trim_silence(audio, sample_rate=sample_rate)


def transcribe(
    model,
    processor,
    audio: np.ndarray,
    language: str = None,
    device: str = "cuda"
) -> str:
    """Transcribe audio using the model."""
    
    # Prepare input features
    input_features = processor.feature_extractor(
        audio,
        sampling_rate=16000,
        return_tensors="pt"
    ).input_features.to(device)
    
    # Generation parameters - balanced for quality without over-generating
    gen_kwargs = {
        "max_new_tokens": 128,           # Reasonable limit
        "num_beams": 5,                  # Beam search for better quality
        "repetition_penalty": 1.2,       # Moderate penalty for repetition
        "no_repeat_ngram_size": 4,       # Don't repeat 4-grams
        "length_penalty": 1.0,           # Neutral length preference
        "early_stopping": True,          # Stop when all beams finish
        "do_sample": False,              # Deterministic (greedy with beam)
    }
    
    # Generate
    with torch.no_grad():
        if language:
            # Force specific language
            forced_decoder_ids = processor.get_decoder_prompt_ids(
                language=language,
                task="transcribe"
            )
            generated_ids = model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids,
                **gen_kwargs
            )
        else:
            # Auto-detect language
            generated_ids = model.generate(
                input_features,
                **gen_kwargs
            )
    
    # Decode
    transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return transcription


def interactive_mode(model, processor, device: str = "cuda"):
    """Interactive recording and transcription loop."""
    print("\n" + "="*60)
    print("🎙️  INTERACTIVE MODE")
    print("="*60)
    print("Commands:")
    print("  [Enter]     - Record 5 seconds and transcribe")
    print("  [number]    - Record for [number] seconds")
    print("  hindi/tamil - Set language hint")
    print("  q           - Quit")
    print("="*60 + "\n")
    
    language = None
    
    while True:
        try:
            user_input = input("\n🎤 Press Enter to record (or type command): ").strip().lower()
            
            if user_input == 'q':
                print("👋 Goodbye!")
                break
            
            # Check if it's a language
            languages = ["hindi", "tamil", "telugu", "kannada", "malayalam", 
                        "marathi", "bengali", "gujarati", "punjabi", "english"]
            if user_input in languages:
                language = user_input
                print(f"   Language set to: {language}")
                continue
            
            # Check if it's a duration
            try:
                duration = float(user_input) if user_input else 5.0
            except ValueError:
                duration = 5.0
            
            # Record
            audio = record_audio(duration=duration)
            
            # Transcribe
            print("\n🔄 Transcribing...")
            text = transcribe(model, processor, audio, language=language, device=device)
            
            print("\n" + "="*60)
            print("📝 TRANSCRIPTION:")
            print(f"   {text}")
            print("="*60)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break


def main():
    parser = argparse.ArgumentParser(description="Test trained Whisper model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained checkpoint (e.g., ./whisper_test_run/checkpoint-1000)"
    )
    parser.add_argument(
        "--audio",
        type=str,
        default=None,
        help="Path to audio file to transcribe"
    )
    parser.add_argument(
        "--record",
        type=float,
        default=None,
        help="Record from microphone for N seconds"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode - record multiple times"
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language hint (e.g., hindi, tamil, telugu)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda/cpu)"
    )
    args = parser.parse_args()
    
    # Validate checkpoint
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        print("\nAvailable checkpoints:")
        for dir in ["./whisper_test_run", "./whisper_shrutilipi_call"]:
            if os.path.exists(dir):
                for item in os.listdir(dir):
                    if item.startswith("checkpoint"):
                        print(f"   {os.path.join(dir, item)}")
        sys.exit(1)
    
    # Load model
    model, processor = load_model(args.checkpoint, args.device)
    
    # Run inference
    if args.interactive:
        interactive_mode(model, processor, args.device)
    elif args.audio:
        if not os.path.exists(args.audio):
            print(f"❌ Audio file not found: {args.audio}")
            sys.exit(1)
        audio = load_audio(args.audio)
        print("\n🔄 Transcribing...")
        text = transcribe(model, processor, audio, language=args.language, device=args.device)
        print("\n" + "="*60)
        print("📝 TRANSCRIPTION:")
        print(f"   {text}")
        print("="*60)
    elif args.record:
        audio = record_audio(duration=args.record)
        print("\n🔄 Transcribing...")
        text = transcribe(model, processor, audio, language=args.language, device=args.device)
        print("\n" + "="*60)
        print("📝 TRANSCRIPTION:")
        print(f"   {text}")
        print("="*60)
    else:
        print("❌ Please specify --audio, --record, or --interactive")
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
