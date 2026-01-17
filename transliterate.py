"""
Hindi (Devanagari) to Hinglish (Romanized) transliteration.

Converts text like "नमस्ते" → "namaste"
"""

import re
from typing import Optional


# Devanagari to Latin mapping
VOWELS = {
    'अ': 'a', 'आ': 'aa', 'इ': 'i', 'ई': 'ee', 'उ': 'u', 'ऊ': 'oo',
    'ऋ': 'ri', 'ए': 'e', 'ऐ': 'ai', 'ओ': 'o', 'औ': 'au',
    'अं': 'an', 'अः': 'ah',
}

# Vowel signs (matras)
VOWEL_SIGNS = {
    'ा': 'aa', 'ि': 'i', 'ी': 'ee', 'ु': 'u', 'ू': 'oo',
    'ृ': 'ri', 'े': 'e', 'ै': 'ai', 'ो': 'o', 'ौ': 'au',
    'ं': 'n', 'ः': 'h', 'ँ': 'n',
}

# Consonants
CONSONANTS = {
    'क': 'k', 'ख': 'kh', 'ग': 'g', 'घ': 'gh', 'ङ': 'ng',
    'च': 'ch', 'छ': 'chh', 'ज': 'j', 'झ': 'jh', 'ञ': 'ny',
    'ट': 't', 'ठ': 'th', 'ड': 'd', 'ढ': 'dh', 'ण': 'n',
    'त': 't', 'थ': 'th', 'द': 'd', 'ध': 'dh', 'न': 'n',
    'प': 'p', 'फ': 'ph', 'ब': 'b', 'भ': 'bh', 'म': 'm',
    'य': 'y', 'र': 'r', 'ल': 'l', 'व': 'v', 'w': 'w',
    'श': 'sh', 'ष': 'sh', 'स': 's', 'ह': 'h',
    'क्ष': 'ksh', 'त्र': 'tr', 'ज्ञ': 'gy',
    # Nukta variants
    'क़': 'q', 'ख़': 'kh', 'ग़': 'gh', 'ज़': 'z', 'ड़': 'r', 'ढ़': 'rh', 'फ़': 'f',
}

# Digits
DIGITS = {
    '०': '0', '१': '1', '२': '2', '३': '3', '४': '4',
    '५': '5', '६': '6', '७': '7', '८': '8', '९': '9',
}

# Special characters
SPECIAL = {
    '।': '.', '॥': '.', '॰': '.',  # Punctuation
    '्': '',  # Virama (halant) - suppress inherent vowel
}


class HindiTransliterator:
    """Convert Hindi (Devanagari) text to Hinglish (Romanized Latin)."""
    
    def __init__(self):
        # Build combined mapping
        self.char_map = {}
        self.char_map.update(VOWELS)
        self.char_map.update(VOWEL_SIGNS)
        self.char_map.update(CONSONANTS)
        self.char_map.update(DIGITS)
        self.char_map.update(SPECIAL)
        
        # Sort by length (longer first) for proper matching
        self.sorted_chars = sorted(self.char_map.keys(), key=len, reverse=True)
    
    def transliterate(self, text: str) -> str:
        """
        Convert Devanagari text to Latin script.
        
        Args:
            text: Hindi text in Devanagari script
            
        Returns:
            Romanized text in Latin script
        """
        if not text:
            return text
        
        result = []
        i = 0
        
        while i < len(text):
            char = text[i]
            
            # Check for multi-char sequences first
            matched = False
            for seq in self.sorted_chars:
                if text[i:i+len(seq)] == seq:
                    roman = self.char_map[seq]
                    
                    # Handle consonant + inherent 'a' vowel
                    if seq in CONSONANTS:
                        # Check if followed by virama or vowel sign
                        next_char = text[i+len(seq)] if i+len(seq) < len(text) else ''
                        if next_char == '्':  # Virama - no inherent vowel
                            result.append(roman)
                            i += len(seq) + 1  # Skip virama too
                        elif next_char in VOWEL_SIGNS:
                            result.append(roman)
                            i += len(seq)
                        elif next_char == '' or next_char == ' ' or next_char in '।॥,.!?':
                            # Word-final consonant: no inherent 'a' in modern Hindi
                            result.append(roman)
                            i += len(seq)
                        else:
                            # Mid-word consonant: add inherent 'a' vowel
                            result.append(roman + 'a')
                            i += len(seq)
                    else:
                        result.append(roman)
                        i += len(seq)
                    
                    matched = True
                    break
            
            if not matched:
                # Keep non-Devanagari characters as-is
                result.append(char)
                i += 1
        
        # Clean up result
        output = ''.join(result)
        
        # Remove double spaces
        output = re.sub(r'\s+', ' ', output)
        
        # Normalize long vowels to common Hinglish style
        output = output.replace('aa', 'a')  # आ → a (common in Hinglish)
        output = output.replace('ee', 'i')  # ई → i
        output = output.replace('oo', 'u')  # ऊ → u
        
        return output.strip()
    
    def __call__(self, text: str) -> str:
        """Shorthand for transliterate()."""
        return self.transliterate(text)


# Global instance for convenience
_transliterator = HindiTransliterator()


def hindi_to_hinglish(text: str) -> str:
    """
    Convert Hindi (Devanagari) text to Hinglish (Romanized).
    
    Example:
        >>> hindi_to_hinglish("नमस्ते")
        'namaste'
        >>> hindi_to_hinglish("मेरा नाम राहुल है")
        'mera naam rahul hai'
    """
    return _transliterator(text)


# Test function
def test_transliteration():
    """Test the transliterator with sample texts."""
    test_cases = [
        ("नमस्ते", "namaste"),
        ("मेरा नाम राहुल है", "mera nam rahul hai"),
        ("आप कैसे हैं", "ap kaise hain"),
        ("भारत", "bharat"),
        ("हिंदी", "hindi"),
        ("धन्यवाद", "dhanyavad"),
        ("कृपया", "kripaya"),
        ("शुभ प्रभात", "shubh prabhat"),
    ]
    
    print("="*60)
    print("TRANSLITERATION TEST")
    print("="*60)
    
    transliterator = HindiTransliterator()
    
    for hindi, expected_pattern in test_cases:
        result = transliterator(hindi)
        print(f"  {hindi}")
        print(f"  → {result}")
        print()
    
    print("="*60)


if __name__ == "__main__":
    test_transliteration()
