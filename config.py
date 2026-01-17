"""Training configuration settings."""

from dataclasses import dataclass, asdict
from typing import List, Optional
import json


@dataclass
class TrainingConfig:
    """Configuration for Whisper training on Shrutilipi dataset."""
    
    # Dataset settings
    dataset_name: str = "ai4bharat/Shrutilipi"
    languages: List[str] = None
    train_split: str = "train"
    eval_split: str = "validation"
    streaming: bool = True
    
    # Model settings
    model_name: str = "openai/whisper-small"
    
    # Training hyperparameters
    seed: int = 42
    batch_size: int = 8  # per device
    grad_accum: int = 4  # effective batch = 32
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_steps: int = 500
    max_steps: int = 20000
    log_every: int = 50
    eval_every: int = 500
    save_every: int = 1000
    output_dir: str = "./whisper_shrutilipi_call"
    
    # Data/augmentation settings
    max_audio_seconds: float = 30.0
    max_label_len: int = 256
    shuffle_buffer: int = 2000
    max_hours_per_lang: Optional[float] = None  # set e.g. 10.0 for quick experiments
    
    # Augmentation policy (probabilities for each mode, should sum to 1.0)
    aug_p_clean: float = 0.30        # 30% clean (no augmentation)
    aug_p_light_noise: float = 0.25  # 25% light background noise
    aug_p_phone_call: float = 0.30   # 30% phone-call simulation
    aug_p_heavy_noise: float = 0.15  # 15% heavy noise
    
    # Text processing
    transliterate: bool = False      # Convert Devanagari to Latin (Hinglish output)
    
    def __post_init__(self):
        """Set default languages if not provided."""
        if self.languages is None:
            # Major Indian languages available in Shrutilipi
            self.languages = [
                "hindi",      # Most spoken
                "tamil",      # South India
                "telugu",     # South India  
                "kannada",    # South India
                "malayalam",  # South India
                "marathi",    # West India
                "bengali",    # East India
            ]
    
    def to_dict(self):
        """Convert config to dictionary."""
        return asdict(self)
    
    def save(self, path: str):
        """Save config to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def from_dict(cls, config_dict: dict):
        """Create config from dictionary."""
        return cls(**config_dict)
    
    @classmethod
    def load(cls, path: str):
        """Load config from JSON file."""
        with open(path, "r") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
