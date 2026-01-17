"""Test different audio decoding approaches."""

from datasets import load_dataset, Audio
import datasets


def test_decode_approaches():
    """Test different ways to decode audio from Shrutilipi."""
    
    print("="*70)
    print("TESTING AUDIO DECODING METHODS")
    print("="*70)
    print()
    
    print("📦 Loading dataset...")
    ds = load_dataset(
        "ai4bharat/Shrutilipi",
        "hindi",
        split="train",
        streaming=True,
    )
    print("✅ Loaded")
    print()
    
    # Approach 1: Without explicit cast (let it auto-decode)
    print("🔬 Approach 1: Auto-decode (no explicit cast)")
    try:
        it = iter(ds)
        ex = next(it)
        audio_data = ex["audio_filepath"]
        print(f"   Type: {type(audio_data)}")
        print(f"   Content: {audio_data}")
        if isinstance(audio_data, dict):
            print(f"   Keys: {audio_data.keys()}")
            if "array" in audio_data:
                print(f"   ✅ Has 'array' key!")
                print(f"   Array shape: {audio_data['array'].shape}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
    print()
    
    # Approach 2: Cast with specific sampling rate
    print("🔬 Approach 2: Cast with sampling_rate=16000")
    try:
        ds2 = load_dataset(
            "ai4bharat/Shrutilipi",
            "hindi",
            split="train",
            streaming=True,
        )
        ds2 = ds2.cast_column("audio_filepath", Audio(sampling_rate=16000, decode=True))
        it2 = iter(ds2)
        ex2 = next(it2)
        audio_data2 = ex2["audio_filepath"]
        print(f"   Type: {type(audio_data2)}")
        if isinstance(audio_data2, dict):
            print(f"   Keys: {audio_data2.keys()}")
            if "array" in audio_data2:
                print(f"   ✅ Has 'array' key!")
                print(f"   Array shape: {audio_data2['array'].shape}")
                print(f"   Sample rate: {audio_data2['sampling_rate']}")
                return True
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        import traceback
        traceback.print_exc()
    print()
    
    # Approach 3: Try disabling torchcodec
    print("🔬 Approach 3: Disable torchcodec backend")
    try:
        # Force use of soundfile/audioread backend instead of torchcodec
        ds3 = load_dataset(
            "ai4bharat/Shrutilipi",
            "hindi",
            split="train",
            streaming=True,
        )
        
        # Create Audio feature with specific backend preference
        from datasets.features import Audio as AudioFeature
        
        ds3 = ds3.cast_column(
            "audio_filepath", 
            AudioFeature(sampling_rate=16000, mono=True, decode=True)
        )
        
        it3 = iter(ds3)
        ex3 = next(it3)
        audio_data3 = ex3["audio_filepath"]
        print(f"   Type: {type(audio_data3)}")
        if isinstance(audio_data3, dict):
            print(f"   Keys: {audio_data3.keys()}")
            if "array" in audio_data3:
                print(f"   ✅ Has 'array' key!")
                print(f"   Array shape: {audio_data3['array'].shape}")
                return True
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        import traceback
        traceback.print_exc()
    print()
    
    return False


if __name__ == "__main__":
    import sys
    success = test_decode_approaches()
    sys.exit(0 if success else 1)
