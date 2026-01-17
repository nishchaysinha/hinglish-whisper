"""
Check Whisper tokenizer coverage for Indic languages.
Run this before training to verify tokenizer handles your languages well.
"""

from transformers import WhisperProcessor
from collections import Counter


def check_tokenizer_coverage(model_name="openai/whisper-small"):
    """Check how well the Whisper tokenizer handles Indic scripts."""
    
    print(f"Loading {model_name} tokenizer...")
    processor = WhisperProcessor.from_pretrained(model_name)
    tokenizer = processor.tokenizer
    
    # Sample texts in different Indian languages
    test_texts = {
        "hindi": "नमस्ते, यह एक परीक्षण वाक्य है।",
        "tamil": "வணக்கம், இது ஒரு சோதனை வாக்கியம்.",
        "telugu": "నమస్కారం, ఇది ఒక పరీక్ష వాక్యం.",
        "kannada": "ನಮಸ್ಕಾರ, ಇದು ಒಂದು ಪರೀಕ್ಷಾ ವಾಕ್ಯ.",
        "malayalam": "നമസ്കാരം, ഇത് ഒരു പരീക്ഷണ വാക്യമാണ്.",
        "bengali": "নমস্কার, এটি একটি পরীক্ষার বাক্য।",
        "marathi": "नमस्कार, हे एक चाचणी वाक्य आहे.",
        "gujarati": "નમસ્તે, આ એક પરીક્ષણ વાક્ય છે.",
        "punjabi": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਇਹ ਇੱਕ ਟੈਸਟ ਵਾਕ ਹੈ।",
        "odia": "ନମସ୍କାର, ଏହା ଏକ ପରୀକ୍ଷା ବାକ୍ୟ।",
    }
    
    print("\n" + "="*70)
    print("TOKENIZER COVERAGE TEST FOR INDIC LANGUAGES")
    print("="*70 + "\n")
    
    for lang, text in test_texts.items():
        # Tokenize
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)
        
        # Check for unknown tokens
        token_texts = [tokenizer.decode([t]) for t in tokens]
        unk_count = sum(1 for t in token_texts if '<|' in t or '�' in t)
        
        # Calculate character coverage (rough metric)
        coverage = len(decoded) / len(text) * 100 if len(text) > 0 else 0
        
        print(f"Language: {lang.upper()}")
        print(f"  Original:  {text}")
        print(f"  Decoded:   {decoded}")
        print(f"  Tokens:    {len(tokens)} tokens")
        print(f"  Coverage:  {coverage:.1f}%")
        print(f"  Unknown:   {unk_count} tokens")
        
        # Check if text survived encoding/decoding
        if decoded.strip() == text.strip():
            print(f"  Status:    ✅ Perfect roundtrip")
        elif coverage > 95:
            print(f"  Status:    ✅ Good coverage")
        elif coverage > 80:
            print(f"  Status:    ⚠️  Acceptable (some loss)")
        else:
            print(f"  Status:    ❌ Poor coverage")
        print()
    
    # Check supported languages
    print("="*70)
    print("WHISPER SUPPORTED LANGUAGES")
    print("="*70)
    
    # Whisper has language tokens
    supported_langs = [
        "hindi", "tamil", "telugu", "kannada", "malayalam",
        "marathi", "bengali", "gujarati", "punjabi", "urdu", "nepali"
    ]
    
    for lang in supported_langs:
        try:
            # Try to set language prefix
            tokenizer.set_prefix_tokens(language=lang, task="transcribe")
            print(f"  ✅ {lang.capitalize()}")
        except:
            print(f"  ❌ {lang.capitalize()} (not supported)")
    
    print("\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)
    print("""
The Whisper multilingual tokenizer was trained on 96+ languages including
major Indian languages. For Shrutilipi dataset:

✅ GOOD: Standard Whisper tokenizer should work well for:
   - Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali, Marathi

⚠️  CONSIDER: For optimal performance with rare words or code-mixed text,
   you might want to expand the tokenizer vocabulary (advanced).

🚀 RECOMMENDATION: Start training with the standard tokenizer.
   Monitor WER during training. Only expand tokenizer if WER is poor.
    """)


if __name__ == "__main__":
    import sys
    
    model_name = sys.argv[1] if len(sys.argv) > 1 else "openai/whisper-small"
    check_tokenizer_coverage(model_name)
