"""Simplest possible test - load dataset directly without our wrapper."""

from datasets import load_dataset, Audio


def test_direct_load():
    """Test loading Shrutilipi directly without our custom dataset class."""
    
    print("="*70)
    print("DIRECT DATASET LOAD TEST")
    print("="*70)
    print()
    
    print("Testing if Shrutilipi dataset is accessible at all...")
    print()
    
    print("📦 Loading Hindi subset directly from HuggingFace...")
    print("   This bypasses our custom code entirely.")
    print()
    
    try:
        # Load directly with minimal config
        ds = load_dataset(
            "ai4bharat/Shrutilipi",
            "hindi",
            split="train",
            streaming=True,
            trust_remote_code=True  # Some datasets need this
        )
        
        print("✅ Dataset loaded successfully")
        print()
        
        print("📊 Dataset info:")
        print(f"   Type: {type(ds)}")
        print(f"   Features: {ds.features}")
        print()
        
        print("🔍 Checking first example (this may take 30-60 seconds)...")
        iterator = iter(ds)
        
        # Try to get first valid example
        for i in range(10):
            print(f"   Attempt {i+1}...", end=" ", flush=True)
            try:
                example = next(iterator)
                print("fetched!", end=" ", flush=True)
                
                # Check for audio column (might be "audio" or "audio_filepath")
                audio_col = None
                for col in ["audio_filepath", "audio", "file", "path"]:
                    if col in example:
                        audio_col = col
                        break
                
                if audio_col is None:
                    print(f"no audio column (keys: {list(example.keys())})")
                    continue
                
                if example[audio_col] is None:
                    print(f"{audio_col} is None")
                    continue
                
                # Try to access audio data
                if "array" not in example[audio_col]:
                    print(f"no 'array' in {audio_col}")
                    continue
                    
                if example[audio_col]["array"] is None:
                    print("array is None")
                    continue
                
                # Success!
                print("✅ VALID!")
                print()
                print(f"   Audio column name: {audio_col}")
                print(f"   Audio length: {len(example[audio_col]['array'])}")
                print(f"   Sample rate: {example[audio_col]['sampling_rate']}")
                
                # Check text keys
                text_keys = [k for k in example.keys() if k != "audio"]
                print(f"   Available keys: {text_keys}")
                
                # Try to find text
                for key in ["text", "sentence", "transcript", "transcription"]:
                    if key in example:
                        print(f"   Text ({key}): {example[key][:100]}")
                        break
                
                print()
                print("✅ Direct loading works!")
                print()
                print("This means:")
                print("  - Shrutilipi dataset is accessible")
                print("  - Internet connection is working")
                print("  - Audio files can be downloaded")
                print()
                print("The issue might be in our custom dataset wrapper.")
                return True
                
            except StopIteration:
                print("iterator exhausted")
                break
            except Exception as e:
                print(f"error: {e}")
        
        print()
        print("❌ Could not find valid example in first 10 attempts")
        return False
        
    except Exception as e:
        print(f"❌ Failed to load dataset: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    import sys
    success = test_direct_load()
    sys.exit(0 if success else 1)
