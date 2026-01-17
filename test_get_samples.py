"""Test calling get_all_samples() on AudioDecoder."""

from datasets import load_dataset
import sys


print("Loading dataset...")
ds = load_dataset("ai4bharat/Shrutilipi", "hindi", split="train", streaming=True)

print("Getting first example...")
ex = next(iter(ds))

print(f"Audio type: {type(ex['audio_filepath'])}")

decoder = ex['audio_filepath']

print(f"\nCalling get_all_samples() (this will download/decode audio)...")
try:
    result = decoder.get_all_samples()
    print(f"✅ Success!")
    print(f"Result type: {type(result)}")
    print(f"Result: {result}")
    
    if isinstance(result, dict):
        print(f"Dict keys: {list(result.keys())}")
        for k, v in result.items():
            print(f"  {k}: type={type(v)}, shape={getattr(v, 'shape', 'N/A')}")
    elif isinstance(result, tuple):
        print(f"Tuple length: {len(result)}")
        for i, item in enumerate(result):
            print(f"  Item {i}: type={type(item)}, shape={getattr(item, 'shape', 'N/A')}")
    else:
        print(f"Shape: {getattr(result, 'shape', 'N/A')}")
    
except Exception as e:
    print(f"❌ Failed: {e}")
    import traceback
    traceback.print_exc()
