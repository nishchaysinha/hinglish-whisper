"""Test the complete data pipeline (dataset + collator)."""

import sys
from torch.utils.data import DataLoader
from transformers import WhisperProcessor

from dataset import BalancedMultiLangShrutilipi
from augmentation import PhoneCallAugment
from collator import WhisperCallCollator


def test_pipeline():
    """Test the complete data loading pipeline."""
    
    print("="*70)
    print("TESTING COMPLETE DATA PIPELINE")
    print("="*70)
    print()
    
    # Create dataset
    print("📦 Creating dataset...")
    ds = BalancedMultiLangShrutilipi(
        dataset_name="ai4bharat/Shrutilipi",
        languages=["hindi"],
        split="train",
        streaming=True,
        max_hours_per_lang=0.01,  # ~36 seconds for quick test
        shuffle_buffer=100,
        seed=42,
    )
    print("✅ Dataset created")
    print()
    
    # Create processor and collator
    print("📦 Loading Whisper processor...")
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    print("✅ Processor loaded")
    print()
    
    print("🔧 Creating collator...")
    augmenter = PhoneCallAugment(p_apply=0.5, seed=42)
    collator = WhisperCallCollator(
        processor=processor,
        augment=augmenter,
        max_audio_seconds=30.0,
        max_label_len=256,
    )
    print("✅ Collator created")
    print()
    
    # Create DataLoader
    print("🔧 Creating DataLoader...")
    print("   Note: Using num_workers=0 to avoid multiprocessing issues")
    loader = DataLoader(
        ds,
        batch_size=2,
        num_workers=0,  # Use 0 to avoid multiprocessing for testing
        collate_fn=collator,
    )
    print("✅ DataLoader created")
    print()
    
    # Test batching
    print("🔄 Testing batch loading...")
    print()
    
    try:
        iterator = iter(loader)
        
        for i in range(3):  # Try to get 3 batches
            print(f"  Fetching batch {i+1}...")
            batch = next(iterator)
            
            print(f"    ✅ Batch {i+1}:")
            print(f"       input_features: {batch['input_features'].shape}")
            print(f"       labels: {batch['labels'].shape}")
            print(f"       langs: {batch['langs']}")
            print()
        
        print("="*70)
        print("RESULTS")
        print("="*70)
        print("  ✅ Pipeline is working!")
        print()
        print("✅ All components integrated successfully!")
        print()
        print("⚠️  NOTE: The original error occurred with num_workers=4.")
        print("   If this test passes but training fails, try setting")
        print("   num_workers=0 in trainer.py temporarily.")
        return True
        
    except Exception as e:
        print(f"  ❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        print("❌ Pipeline has issues!")
        return False


if __name__ == "__main__":
    success = test_pipeline()
    sys.exit(0 if success else 1)
