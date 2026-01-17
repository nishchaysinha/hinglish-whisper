#!/usr/bin/env python3
"""
Live audio transcription using trained Whisper model.
Continuously listens to microphone and transcribes in real-time.
"""

import argparse
import sys
import queue
import numpy as np
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from augmentation import AudioAugment

# Audio settings
SAMPLE_RATE = 16000
CHUNK_DURATION = 3.0  # seconds per chunk
OVERLAP_DURATION = 0.5  # overlap between chunks for continuity

# Global augmenter (initialized in main)
AUGMENTER = None


def load_model(checkpoint_path: str, device: str):
    """Load the trained Whisper model."""
    print(f"Loading model from {checkpoint_path}...")
    processor = WhisperProcessor.from_pretrained(checkpoint_path)
    model = WhisperForConditionalGeneration.from_pretrained(checkpoint_path)
    model.to(device)
    model.eval()
    print(f"Model loaded on {device}")
    return processor, model


def has_speech(audio: np.ndarray, threshold: float = 0.008) -> bool:
    """Check if audio chunk contains speech using energy-based VAD."""
    # RMS energy (lowered threshold)
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < threshold:
        return False
    
    # Check for sustained energy (not just a click/pop)
    # Split into 10 segments and check how many have energy
    segments = np.array_split(audio, 10)
    active_segments = sum(1 for seg in segments if np.sqrt(np.mean(seg ** 2)) > threshold * 0.3)
    
    # Need at least 2 segments with energy (20% of chunk)
    return active_segments >= 2


def transcribe_chunk(audio: np.ndarray, processor, model, device: str, apply_augment: bool = False) -> str:
    """Transcribe a single audio chunk."""
    if len(audio) < SAMPLE_RATE * 0.5:  # Skip if less than 0.5s
        return ""
    
    # Better voice activity detection
    if not has_speech(audio):
        return ""
    
    # Apply phone call augmentation to match training distribution
    if apply_augment and AUGMENTER is not None:
        audio, _ = AUGMENTER(audio, SAMPLE_RATE)  # Returns (audio, sr) tuple
        # Ensure 1D numpy float32 array
        if isinstance(audio, torch.Tensor):
            audio = audio.numpy()
        audio = np.asarray(audio).flatten().astype(np.float32)
    
    # Process audio
    inputs = processor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    )
    input_features = inputs.input_features.to(device)
    
    # Generate transcription (aggressive anti-hallucination for live)
    with torch.no_grad():
        gen_ids = model.generate(
            input_features,
            max_new_tokens=32,  # Shorter for 3s chunks
            do_sample=False,
            repetition_penalty=1.5,
            no_repeat_ngram_size=3,
        )
    
    # Decode
    text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
    
    # Post-filter: reject suspiciously long outputs (hallucination indicator)
    # ~3 words per second is natural speech, so 3s chunk = ~9 words max
    word_count = len(text.split())
    if word_count > 15:  # Way too many words for a 3s chunk
        return ""
    
    return text


def audio_callback(indata, frames, time_info, status, audio_queue):
    """Callback for sounddevice to capture audio."""
    if status:
        print(f"Audio status: {status}", file=sys.stderr)
    audio_queue.put(indata.copy().flatten())


def live_transcribe(checkpoint_path: str, device: str, apply_augment: bool = False):
    """Main live transcription loop."""
    try:
        import sounddevice as sd
    except ImportError:
        print("Error: sounddevice not installed. Run: pip install sounddevice")
        sys.exit(1)
    
    # Load model
    processor, model = load_model(checkpoint_path, device)
    
    # Audio buffer and queue
    audio_queue = queue.Queue()
    audio_buffer = np.array([], dtype=np.float32)
    
    chunk_samples = int(CHUNK_DURATION * SAMPLE_RATE)
    overlap_samples = int(OVERLAP_DURATION * SAMPLE_RATE)
    
    print("\n" + "="*50)
    print("🎤 LIVE TRANSCRIPTION STARTED")
    if apply_augment:
        print("📞 Phone call augmentation: ENABLED")
    print("="*50)
    print("Speak into your microphone...")
    print("Press Ctrl+C to stop\n")
    
    # Start audio stream
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype=np.float32,
        blocksize=int(SAMPLE_RATE * 0.1),  # 100ms blocks
        callback=lambda *args: audio_callback(*args, audio_queue),
    )
    
    last_text = ""
    
    try:
        with stream:
            while True:
                # Get audio from queue
                try:
                    chunk = audio_queue.get(timeout=0.1)
                    audio_buffer = np.concatenate([audio_buffer, chunk])
                except queue.Empty:
                    continue
                
                # Process when we have enough audio
                if len(audio_buffer) >= chunk_samples:
                    # Take chunk for processing
                    process_audio = audio_buffer[:chunk_samples]
                    
                    # Keep overlap for next chunk
                    audio_buffer = audio_buffer[chunk_samples - overlap_samples:]
                    
                    # Transcribe
                    text = transcribe_chunk(process_audio, processor, model, device, apply_augment)
                    
                    # Only print if we got new text
                    if text and text != last_text:
                        print(f"  {text}")
                        last_text = text
                        
    except KeyboardInterrupt:
        print("\n\n" + "="*50)
        print("Transcription stopped.")
        print("="*50)


def main():
    global CHUNK_DURATION, AUGMENTER
    
    parser = argparse.ArgumentParser(description="Live audio transcription")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./whisper_hindi/checkpoint-2000",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda/cpu)"
    )
    parser.add_argument(
        "--chunk-duration",
        type=float,
        default=3.0,
        help="Duration of each audio chunk in seconds (default: 3.0)"
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply phone call augmentation to match training data distribution"
    )
    
    args = parser.parse_args()
    
    CHUNK_DURATION = args.chunk_duration
    
    # Initialize augmenter if needed (always apply phone call effect for consistency)
    if args.augment:
        AUGMENTER = AudioAugment(
            p_clean=0.0,        # Never clean
            p_light_noise=0.0,  # Skip light noise
            p_phone_call=1.0,   # Always phone call
            p_heavy_noise=0.0,  # Skip heavy noise
        )
    
    live_transcribe(args.checkpoint, args.device, args.augment)


if __name__ == "__main__":
    main()
