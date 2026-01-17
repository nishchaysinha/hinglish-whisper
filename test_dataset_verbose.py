"""Test dataset with verbose output and timeout."""

import sys
import signal
from contextlib import contextmanager


class TimeoutException(Exception):
    pass


@contextmanager
def time_limit(seconds):
    """Context manager for timeout."""
    def signal_handler(signum, frame):
        raise TimeoutException("Timed out!")
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)


def test_dataset_verbose():
    """Test dataset with verbose output."""
    
    print("="*70)
    print("VERBOSE DATASET TEST")
    print("="*70)
    print()
    
    print("📦 Step 1: Importing dataset module...")
    from dataset import BalancedMultiLangShrutilipi
    print("   ✅ Import successful")
    print()
    
    print("📦 Step 2: Creating dataset object...")
    ds = BalancedMultiLangShrutilipi(
        dataset_name="ai4bharat/Shrutilipi",
        languages=["hindi"],
        split="train",
        streaming=True,
        max_hours_per_lang=0.01,
        shuffle_buffer=100,
        seed=42,
    )
    print("   ✅ Dataset object created")
    print()
    
    print("📦 Step 3: Creating iterator...")
    iterator = iter(ds)
    print("   ✅ Iterator created")
    print()
    
    print("📦 Step 4: Fetching first example...")
    print("   (This downloads the first audio file - may take 10-30 seconds)")
    print("   Waiting up to 60 seconds...")
    print()
    
    try:
        with time_limit(60):
            print("   🌐 Downloading first sample...")
            example = next(iterator)
            print("   ✅ First sample downloaded!")
            print()
            
            if example["audio"] is None:
                print("   ❌ ERROR: audio is None")
                print()
                print("   This means the dataset has corrupted/missing files.")
                print("   Let's try a few more samples...")
                print()
                
                for i in range(5):
                    print(f"   Trying sample {i+2}...")
                    example = next(iterator)
                    if example["audio"] is not None and example["audio"]["array"] is not None:
                        print(f"   ✅ Found valid sample at position {i+2}!")
                        break
                else:
                    print("   ❌ No valid samples found in first 5 attempts")
                    return False
            
            # Check the sample
            print("   📊 Sample details:")
            if example["audio"]["array"] is not None:
                audio_len = len(example["audio"]["array"])
                sr = example["audio"]["sampling_rate"]
                duration = audio_len / sr
                print(f"      Duration: {duration:.2f}s")
                print(f"      Sample rate: {sr} Hz")
                print(f"      Text: {example['text'][:100]}")
                print(f"      Language: {example['lang']}")
                print()
                print("   ✅ Sample is valid!")
                return True
            else:
                print("      ❌ Audio array is None")
                return False
                
    except TimeoutException:
        print()
        print("   ❌ TIMEOUT: Download took more than 60 seconds")
        print()
        print("   Possible issues:")
        print("   1. Slow internet connection")
        print("   2. HuggingFace servers are slow")
        print("   3. Dataset files are corrupted")
        print()
        print("   Suggestions:")
        print("   - Check your internet connection")
        print("   - Try again later")
        print("   - Try a different language")
        return False
    except Exception as e:
        print()
        print(f"   ❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_dataset_verbose()
    sys.exit(0 if success else 1)
