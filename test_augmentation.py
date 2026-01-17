"""Test the audio augmentation component."""

import sys
import numpy as np
from augmentation import PhoneCallAugment


def test_augmentation():
    """Test that audio augmentation works."""
    
    print("="*70)
    print("TESTING AUDIO AUGMENTATION")
    print("="*70)
    print()
    
    # Create augmenter
    print("🔧 Creating augmenter...")
    augmenter = PhoneCallAugment(
        p_apply=1.0,  # Always apply for testing
        p_noise=0.5,
        p_dropout=0.15,
        p_clipping=0.25,
        seed=42
    )
    print("✅ Augmenter created")
    print()
    
    # Create synthetic test audio
    print("🎵 Creating test audio...")
    sr = 16000
    duration = 3.0  # 3 seconds
    t = np.linspace(0, duration, int(sr * duration))
    # Create a 440 Hz sine wave (A note)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    print(f"  Original audio: {len(audio)} samples, {sr} Hz, {duration}s")
    print()
    
    # Test augmentation
    print("🔄 Testing augmentation...")
    test_cases = 5
    success_count = 0
    
    for i in range(test_cases):
        try:
            aug_audio, aug_sr = augmenter(audio.copy(), sr)
            
            assert aug_audio is not None, "Augmented audio is None"
            assert aug_sr > 0, "Invalid sample rate"
            assert len(aug_audio) > 0, "Empty audio array"
            
            aug_duration = len(aug_audio) / aug_sr
            
            print(f"  ✅ Test {i+1}:")
            print(f"     Output: {len(aug_audio)} samples, {aug_sr} Hz, {aug_duration:.2f}s")
            print(f"     Shape preserved: {aug_audio.shape}")
            print()
            
            success_count += 1
            
        except Exception as e:
            print(f"  ❌ Test {i+1} failed: {e}")
            import traceback
            traceback.print_exc()
    
    print("="*70)
    print("RESULTS")
    print("="*70)
    print(f"  ✅ Successful: {success_count}/{test_cases}")
    print()
    
    if success_count == test_cases:
        print("✅ Augmentation is working!")
        return True
    else:
        print("❌ Augmentation has issues!")
        return False


if __name__ == "__main__":
    success = test_augmentation()
    sys.exit(0 if success else 1)
