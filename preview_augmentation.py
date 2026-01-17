"""
Preview augmentation effects on random samples from the dataset.

Saves audio files to ./augmentation_preview/ so you can listen to them.

Usage:
    python preview_augmentation.py
    python preview_augmentation.py --play  # Also plays audio (requires sounddevice)
"""

import os
import argparse
import numpy as np
import torch
import torchaudio
from dataset import BalancedMultiLangShrutilipi
from augmentation import AudioAugment


def save_audio(audio: np.ndarray, sr: int, path: str):
    """Save audio to file."""
    waveform = torch.from_numpy(audio).unsqueeze(0)
    torchaudio.save(path, waveform, sr)
    print(f"   💾 Saved: {path}")


def play_audio(audio: np.ndarray, sr: int):
    """Play audio (requires sounddevice)."""
    try:
        import sounddevice as sd
        print("   🔊 Playing...")
        sd.play(audio, sr)
        sd.wait()
    except ImportError:
        print("   ⚠️  sounddevice not installed, skipping playback")


def main():
    parser = argparse.ArgumentParser(description="Preview augmentation effects")
    parser.add_argument("--play", action="store_true", help="Play audio after saving")
    parser.add_argument("--num-samples", type=int, default=1, help="Number of samples to preview")
    args = parser.parse_args()
    
    # Create output directory
    output_dir = "./augmentation_preview"
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*70)
    print("AUGMENTATION PREVIEW")
    print("="*70)
    print()
    
    # Load one sample from Hindi dataset
    print("📦 Loading Hindi dataset...")
    ds = BalancedMultiLangShrutilipi(
        dataset_name="ai4bharat/Shrutilipi",
        languages=["hindi"],
        split="train",
        streaming=True,
        max_hours_per_lang=0.01,  # Just need a few samples
        shuffle_buffer=100,
        seed=42,
    )
    
    print("✅ Dataset loaded")
    print()
    
    # Create augmenters for each mode (force specific modes)
    augmenters = {
        "1_original": None,  # No augmentation
        "2_light_noise": AudioAugment(p_clean=0, p_light_noise=1, p_phone_call=0, p_heavy_noise=0),
        "3_phone_call": AudioAugment(p_clean=0, p_light_noise=0, p_phone_call=1, p_heavy_noise=0),
        "4_heavy_noise": AudioAugment(p_clean=0, p_light_noise=0, p_phone_call=0, p_heavy_noise=1),
    }
    
    # Get samples
    iterator = iter(ds)
    
    for sample_idx in range(args.num_samples):
        print(f"{'='*70}")
        print(f"SAMPLE {sample_idx + 1}")
        print(f"{'='*70}")
        
        sample = next(iterator)
        audio = sample["audio"]["array"]
        sr = sample["audio"]["sampling_rate"]
        text = sample["text"]
        
        print(f"📝 Text: {text[:100]}{'...' if len(text) > 100 else ''}")
        print(f"🎵 Duration: {len(audio)/sr:.2f}s, Sample rate: {sr}Hz")
        print()
        
        for name, augmenter in augmenters.items():
            print(f"🔧 {name.replace('_', ' ').title()}:")
            
            if augmenter is None:
                # Original audio
                aug_audio = audio.copy()
                aug_sr = sr
            else:
                # Apply augmentation
                aug_audio, aug_sr = augmenter(audio.copy(), sr)
            
            # Save
            filename = f"sample{sample_idx+1}_{name}.wav"
            filepath = os.path.join(output_dir, filename)
            save_audio(aug_audio, aug_sr, filepath)
            
            # Play if requested
            if args.play:
                play_audio(aug_audio, aug_sr)
            
            print()
        
        print()
    
    print("="*70)
    print("DONE!")
    print("="*70)
    print()
    print(f"Audio files saved to: {output_dir}/")
    print()
    print("Files:")
    for f in sorted(os.listdir(output_dir)):
        if f.endswith('.wav'):
            print(f"  🎵 {f}")
    print()
    print("You can play these files with any audio player!")
    print("  - VLC: vlc augmentation_preview/sample1_1_original.wav")
    print("  - mpv: mpv augmentation_preview/sample1_1_original.wav")
    print("  - Or open in your file manager")


if __name__ == "__main__":
    main()
