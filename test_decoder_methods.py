"""Test what methods/properties AudioDecoder has."""

from datasets import load_dataset
import inspect


def explore_decoder():
    """Explore the AudioDecoder object to find how to extract audio."""
    
    print("="*70)
    print("EXPLORING AudioDecoder OBJECT")
    print("="*70)
    print()
    
    print("📦 Loading one example...")
    ds = load_dataset("ai4bharat/Shrutilipi", "hindi", split="train", streaming=True)
    ex = next(iter(ds))
    decoder = ex["audio_filepath"]
    
    print(f"✅ Got decoder: {type(decoder)}")
    print()
    
    print("📋 Available methods and attributes:")
    for attr in dir(decoder):
        if not attr.startswith('_'):
            print(f"   - {attr}")
    print()
    
    # Try common patterns
    print("🔬 Testing common patterns:")
    print()
    
    # Pattern 1: Direct array access
    try:
        if hasattr(decoder, 'array'):
            print("   ✅ decoder.array exists!")
            print(f"      Type: {type(decoder.array)}")
            print(f"      Shape: {decoder.array.shape}")
    except Exception as e:
        print(f"   ❌ decoder.array failed: {e}")
    
    # Pattern 2: Call it
    try:
        result = decoder()
        print(f"   ✅ decoder() callable! Returns: {type(result)}")
        if isinstance(result, dict):
            print(f"      Keys: {result.keys()}")
    except Exception as e:
        print(f"   ❌ decoder() failed: {e}")
    
    # Pattern 3: Decode method
    try:
        if hasattr(decoder, 'decode'):
            result = decoder.decode()
            print(f"   ✅ decoder.decode() exists! Returns: {type(result)}")
            if isinstance(result, dict):
                print(f"      Keys: {result.keys()}")
    except Exception as e:
        print(f"   ❌ decoder.decode() failed: {e}")
    
    # Pattern 4: Get audio method
    try:
        if hasattr(decoder, 'get_audio'):
            result = decoder.get_audio()
            print(f"   ✅ decoder.get_audio() exists! Returns: {type(result)}")
    except Exception as e:
        print(f"   ❌ decoder.get_audio() failed: {e}")
    
    # Pattern 5: Index access
    try:
        result = decoder[:]
        print(f"   ✅ decoder[:] works! Returns: {type(result)}")
        if isinstance(result, dict):
            print(f"      Keys: {result.keys()}")
    except Exception as e:
        print(f"   ❌ decoder[:] failed: {e}")
    
    # Pattern 6: Check attributes
    for attr in ['sampling_rate', 'sample_rate', 'sr', 'rate']:
        if hasattr(decoder, attr):
            val = getattr(decoder, attr)
            print(f"   ✅ decoder.{attr} = {val}")
    
    print()
    print("📝 Full object inspection:")
    print(f"   {decoder}")
    print()
    print(f"   repr: {repr(decoder)}")
    print()
    
    # Check the actual class
    print("🔍 Class info:")
    print(f"   Module: {decoder.__class__.__module__}")
    print(f"   Class: {decoder.__class__.__name__}")
    
    # Get signature if callable
    if callable(decoder):
        try:
            sig = inspect.signature(decoder.__call__)
            print(f"   __call__ signature: {sig}")
        except:
            pass


if __name__ == "__main__":
    explore_decoder()
