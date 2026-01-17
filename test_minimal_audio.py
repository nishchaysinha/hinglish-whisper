"""Minimal test to see what's in the audio column without any decoding."""

from datasets import load_dataset
import sys


def check_raw_audio_structure():
    """Check what the raw audio data looks like."""
    
    print("Loading dataset (no decoding)...")
    ds = load_dataset("ai4bharat/Shrutilipi", "hindi", split="train", streaming=True)
    
    print("Getting first example...")
    ex = next(iter(ds))
    
    print("\n" + "="*70)
    print("EXAMPLE STRUCTURE")
    print("="*70)
    print(f"Keys: {list(ex.keys())}")
    print()
    
    for key, value in ex.items():
        print(f"{key}:")
        print(f"  Type: {type(value)}")
        if isinstance(value, dict):
            print(f"  Dict keys: {list(value.keys())}")
            for k, v in value.items():
                print(f"    {k}: {type(v)} = {str(v)[:100]}")
        else:
            print(f"  Value: {str(value)[:200]}")
        print()
    
    # Check if audio_filepath is a path or dict
    if "audio_filepath" in ex:
        audio_data = ex["audio_filepath"]
        print("="*70)
        print("AUDIO_FILEPATH DETAILS")
        print("="*70)
        print(f"Type: {type(audio_data)}")
        print(f"Value: {audio_data}")
        print()
        
        if isinstance(audio_data, dict):
            print("It's a dict! Keys:", list(audio_data.keys()))
            if 'path' in audio_data:
                print(f"  Path: {audio_data['path']}")
            if 'bytes' in audio_data:
                print(f"  Bytes length: {len(audio_data['bytes']) if audio_data['bytes'] else 'None'}")
        elif isinstance(audio_data, str):
            print(f"It's a string path: {audio_data}")
            print("Can try to load with torchaudio directly")
        else:
            print(f"Unknown type: {type(audio_data)}")
            print(f"Dir: {[x for x in dir(audio_data) if not x.startswith('_')]}")


if __name__ == "__main__":
    try:
        check_raw_audio_structure()
    except KeyboardInterrupt:
        print("\n\n❌ Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
