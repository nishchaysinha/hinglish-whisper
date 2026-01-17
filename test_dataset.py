"""Test the dataset loading component."""

import sys
from dataset import BalancedMultiLangShrutilipi


def test_dataset():
    """Test that dataset loads properly and yields valid examples."""
    
    print("="*70)
    print("TESTING DATASET LOADER")
    print("="*70)
    print()
    
    # Create dataset with minimal config
    print("📦 Creating dataset...")
    ds = BalancedMultiLangShrutilipi(
        dataset_name="ai4bharat/Shrutilipi",
        languages=["hindi"],  # Start with just one language
        split="train",
        streaming=True,
        max_hours_per_lang=0.01,  # Just ~36 seconds for quick test
        shuffle_buffer=100,
        seed=42,
    )
    
    print("✅ Dataset created")
    print()
    
    # Test iteration
    print("🔄 Testing iteration...")
    print()
    
    iterator = iter(ds)
    success_count = 0
    error_count = 0
    
    for i in range(10):  # Try to get 10 examples
        try:
            example = next(iterator)
            
            # Validate structure
            assert "audio" in example, "Missing 'audio' key"
            assert "text" in example, "Missing 'text' key"
            assert "lang" in example, "Missing 'lang' key"
            
            # Check audio is not None
            if example["audio"] is None:
                print(f"  ❌ Example {i+1}: audio is None!")
                error_count += 1
                continue
            
            assert "array" in example["audio"], "Missing 'array' in audio"
            assert "sampling_rate" in example["audio"], "Missing 'sampling_rate' in audio"
            
            audio_array = example["audio"]["array"]
            sr = example["audio"]["sampling_rate"]
            text = example["text"]
            lang = example["lang"]
            
            # Check audio array is not None
            if audio_array is None:
                print(f"  ❌ Example {i+1}: audio array is None!")
                error_count += 1
                continue
            
            duration = len(audio_array) / sr
            
            print(f"  ✅ Example {i+1}:")
            print(f"     Language: {lang}")
            print(f"     Duration: {duration:.2f}s")
            print(f"     Sample rate: {sr} Hz")
            print(f"     Text: {text[:50]}..." if len(text) > 50 else f"     Text: {text}")
            print()
            
            success_count += 1
            
        except StopIteration:
            print(f"  ⚠️  Iterator exhausted after {i} examples")
            break
        except Exception as e:
            print(f"  ❌ Example {i+1} failed: {e}")
            error_count += 1
    
    print()
    print("="*70)
    print("RESULTS")
    print("="*70)
    print(f"  ✅ Successful: {success_count}")
    print(f"  ❌ Errors: {error_count}")
    print()
    
    if success_count > 0:
        print("✅ Dataset loader is working!")
        return True
    else:
        print("❌ Dataset loader failed!")
        return False


if __name__ == "__main__":
    success = test_dataset()
    sys.exit(0 if success else 1)
