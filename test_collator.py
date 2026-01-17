"""Test the data collator component."""

import sys
import numpy as np
from transformers import WhisperProcessor
from augmentation import PhoneCallAugment
from collator import WhisperCallCollator


def test_collator():
    """Test that collator processes batches correctly."""
    
    print("="*70)
    print("TESTING DATA COLLATOR")
    print("="*70)
    print()
    
    # Load processor
    print("📦 Loading Whisper processor...")
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    print("✅ Processor loaded")
    print()
    
    # Create augmenter
    print("🔧 Creating augmenter...")
    augmenter = PhoneCallAugment(p_apply=0.5, seed=42)
    print("✅ Augmenter created")
    print()
    
    # Create collator
    print("🔧 Creating collator...")
    collator = WhisperCallCollator(
        processor=processor,
        augment=augmenter,
        max_audio_seconds=30.0,
        max_label_len=256,
    )
    print("✅ Collator created")
    print()
    
    # Create synthetic batch
    print("🎵 Creating synthetic batch...")
    sr = 16000
    batch = []
    
    for i in range(3):  # 3 examples
        # Create test audio
        duration = 2.0 + i  # 2s, 3s, 4s
        t = np.linspace(0, duration, int(sr * duration))
        audio_array = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        
        example = {
            "audio": {
                "array": audio_array,
                "sampling_rate": sr
            },
            "text": f"Test sentence number {i+1} in Hindi.",
            "lang": "hindi"
        }
        batch.append(example)
    
    print(f"  Created batch with {len(batch)} examples")
    print()
    
    # Test collation
    print("🔄 Testing collation...")
    try:
        output = collator(batch)
        
        print("  ✅ Collation successful!")
        print()
        print("  Output structure:")
        print(f"    input_features: {output['input_features'].shape}")
        print(f"    labels: {output['labels'].shape}")
        print(f"    langs: {output['langs']}")
        print()
        
        # Validate shapes
        assert output['input_features'].shape[0] == len(batch), "Batch size mismatch"
        assert output['labels'].shape[0] == len(batch), "Labels batch size mismatch"
        assert len(output['langs']) == len(batch), "Language list size mismatch"
        
        print("="*70)
        print("RESULTS")
        print("="*70)
        print("  ✅ All validations passed!")
        print()
        print("✅ Collator is working!")
        return True
        
    except Exception as e:
        print(f"  ❌ Collation failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        print("❌ Collator has issues!")
        return False


if __name__ == "__main__":
    success = test_collator()
    sys.exit(0 if success else 1)
