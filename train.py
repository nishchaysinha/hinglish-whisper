"""Main training script for Whisper fine-tuning on Shrutilipi dataset."""

import argparse
from config import TrainingConfig
from trainer import WhisperTrainer


def get_quick_test_config():
    """Configuration for quick testing (~1-2 hour run)."""
    return TrainingConfig(
        # Use smaller model for faster iteration
        model_name="openai/whisper-small",
        
        # Reduced data for quick test
        max_hours_per_lang=1.0,  # 1 hour per language
        
        # Fewer languages for initial test
        languages=["hindi", "tamil", "telugu"],  # Start with 3 languages
        
        # Longer training for better convergence
        max_steps=1000,  # More steps for WER to improve
        batch_size=8,    # Increased from 4 (uses more VRAM)
        grad_accum=2,    # Effective batch = 16
        
        # Learning rate
        lr=1e-5,
        warmup_steps=100,
        
        # More frequent logging for testing
        log_every=20,
        eval_every=100,
        save_every=250,
        
        # Test output directory
        output_dir="./whisper_test_run",
    )


def get_hindi_config():
    """Configuration for Hindi-only training with Hinglish output.
    
    Key improvements based on Whisper fine-tuning best practices:
    - Lower learning rate (3e-6 vs 1e-5) to prevent overfitting
    - Fewer total steps (5000) with early checkpoints
    - More warmup steps for stability
    - Higher weight decay for regularization
    """
    return TrainingConfig(
        model_name="openai/whisper-small",
        
        # Hindi only - focused training
        languages=["hindi"],
        
        # Use more data since we're focusing on one language
        max_hours_per_lang=None,  # Use all available Hindi data
        
        # Training settings
        max_steps=5000,   # Reduced - model overfits after ~2-3k steps
        batch_size=4,
        grad_accum=8,     # Effective batch = 32
        
        # Learning rate - MUCH LOWER for fine-tuning pre-trained models
        lr=3e-6,          # Was 1e-5, now 3x lower to prevent overfitting
        warmup_steps=500, # More warmup for stability
        weight_decay=0.05,  # Increased from 0.01 for regularization
        
        # Logging - more frequent evals to catch overfitting early
        log_every=25,
        eval_every=250,   # Eval every 250 steps
        save_every=250,   # Save frequently to find sweet spot
        
        output_dir="./whisper_hindi_v2",
        
        # Output in Hinglish (romanized) instead of Devanagari
        transliterate=True,
    )


def get_full_training_config():
    """Configuration for full training run."""
    return TrainingConfig(
        model_name="openai/whisper-small",
        
        # 9 major Indian languages (all available in Shrutilipi)
        languages=[
            "hindi", "tamil", "telugu", "kannada", "malayalam",
            "marathi", "bengali", "gujarati", "punjabi",
        ],
        
        # No data cap - use all available
        max_hours_per_lang=None,
        
        # Safe batch size for 16GB VRAM
        max_steps=20000,
        batch_size=6,    # Reduced from 12 for memory safety
        grad_accum=8,    # Effective batch = 48 (same as before)
        
        # Learning rate
        lr=1e-5,
        warmup_steps=500,
        
        # Logging
        log_every=50,
        eval_every=500,
        save_every=1000,
        
        output_dir="./whisper_shrutilipi_call",
    )


def main():
    """Main entry point for training."""
    parser = argparse.ArgumentParser(description="Train Whisper on Shrutilipi")
    parser.add_argument(
        "--mode",
        type=str,
        default="hindi",
        choices=["test", "hindi", "full"],
        help="Training mode: 'test' (quick), 'hindi' (Hindi only), 'full' (all languages)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from (e.g., ./whisper_hindi/checkpoint-1000)"
    )
    args = parser.parse_args()
    
    # Select configuration based on mode
    if args.mode == "test":
        print("🧪 Running QUICK TEST mode (1000 steps, 3 languages, 1h each)")
        config = get_quick_test_config()
    elif args.mode == "hindi":
        print("🇮🇳 Running HINDI-ONLY mode (10k steps, unlimited Hindi data)")
        config = get_hindi_config()
    else:
        print("🚀 Running FULL TRAINING mode (20k steps, 9 languages, unlimited data)")
        config = get_full_training_config()
    
    # Create trainer and start training
    trainer = WhisperTrainer(config, resume_from=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
