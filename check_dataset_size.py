"""
Check what's being downloaded and how much data we're dealing with.
"""

import os
from datasets import load_dataset
from datasets.utils.info_utils import get_size


def check_dataset_info():
    """Check Shrutilipi dataset information without downloading everything."""
    
    print("="*70)
    print("SHRUTILIPI DATASET INFORMATION")
    print("="*70)
    print()
    
    print("📊 Loading dataset info (metadata only)...")
    print("   This will NOT download audio files.")
    print()
    
    # Test with one language first
    test_lang = "hindi"
    
    print(f"🔍 Checking {test_lang} dataset...")
    print()
    
    # Load with streaming (no full download)
    ds = load_dataset(
        "ai4bharat/Shrutilipi",
        test_lang,
        split="train",
        streaming=True
    )
    
    print("✅ Dataset loaded in streaming mode")
    print()
    
    print("📝 Dataset Information:")
    print(f"   Type: {type(ds)}")
    print(f"   Features: {ds.features}")
    print()
    
    print("🔄 Testing iteration (first 3 samples)...")
    print("   Note: Audio downloads happen NOW, one at a time")
    print()
    
    iterator = iter(ds)
    
    for i in range(3):
        try:
            print(f"   Fetching sample {i+1}...")
            example = next(iterator)
            
            if example["audio"] is None:
                print(f"      ⚠️  Audio is None (skipping)")
                continue
            
            if example["audio"]["array"] is None:
                print(f"      ⚠️  Audio array is None (skipping)")
                continue
            
            # Get sample info
            audio_len = len(example["audio"]["array"])
            sr = example["audio"]["sampling_rate"]
            duration = audio_len / sr
            
            # Estimate size (rough)
            # Float32 array = 4 bytes per sample
            size_mb = (audio_len * 4) / (1024 * 1024)
            
            print(f"      ✅ Sample {i+1}:")
            print(f"         Duration: {duration:.2f}s")
            print(f"         Sample rate: {sr} Hz")
            print(f"         Approx size: {size_mb:.2f} MB")
            print()
            
        except StopIteration:
            print(f"      ⚠️  Iterator exhausted")
            break
        except Exception as e:
            print(f"      ❌ Error: {e}")
    
    print("="*70)
    print("HOW MUCH DATA IS SHRUTILIPI?")
    print("="*70)
    print("""
The Shrutilipi dataset contains:
  - 12+ Indian languages
  - ~6,400 hours of total audio across all languages
  - If downloaded fully: ~500GB+ of audio files

With streaming=True (what we're using):
  ✅ Only downloads audio as needed during training
  ✅ Metadata files: ~few MB
  ✅ Memory usage: only current batch in RAM
  ✅ No need to download everything upfront!

Example with max_hours_per_lang=0.5 (test mode):
  - 3 languages × 0.5 hours = 1.5 hours total
  - Approx 150-300 MB downloaded during training
  - Downloads happen incrementally during iteration
    """)
    
    print("="*70)
    print("CACHE LOCATION")
    print("="*70)
    
    cache_dir = os.path.expanduser("~/.cache/huggingface/datasets")
    print(f"  Default cache: {cache_dir}")
    print()
    
    # Check if cache exists and get size
    if os.path.exists(cache_dir):
        try:
            import subprocess
            result = subprocess.run(
                ["du", "-sh", cache_dir],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                size = result.stdout.split()[0]
                print(f"  Current cache size: {size}")
        except:
            print("  (Could not determine cache size)")
    else:
        print("  Cache directory doesn't exist yet")
    
    print()
    print("  To clear cache: rm -rf ~/.cache/huggingface/datasets")
    print()


if __name__ == "__main__":
    check_dataset_info()
