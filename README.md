# Whisper Fine-tuning on Shrutilipi Dataset

This project fine-tunes OpenAI's Whisper model on the AI4Bharat Shrutilipi multilingual Indian language dataset with phone call quality augmentation.

## Project Structure

```
voice_model/
├── train.py              # Main training entry point
├── trainer.py            # Training logic and loops
├── config.py             # Training configuration
├── dataset.py            # Balanced multilingual dataset loader
├── augmentation.py       # Phone call audio augmentation
├── collator.py          # Data collator for batching
├── utils.py             # Helper utilities
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Features

- **Multilingual Support**: Trains on 12+ Indian languages from Shrutilipi dataset
- **Balanced Sampling**: Round-robin language sampling for balanced multilingual training
- **Phone Call Augmentation**: Simulates phone call quality with:
  - Bandpass filtering (300-3400 Hz)
  - Mu-law quantization
  - Background noise injection
  - Packet loss simulation
  - Optional clipping
- **Streaming Dataset**: Memory-efficient streaming for large datasets
- **Multi-GPU Support**: Uses HuggingFace Accelerate for distributed training
- **Mixed Precision**: FP16 training for faster training and lower VRAM usage

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start (Recommended)

Use the automated quick start script:

```bash
chmod +x quick_start.sh
./quick_start.sh
```

This will:
1. Check tokenizer coverage for Indic languages
2. Configure Accelerate (if needed)
3. Let you choose test or full training mode

### Manual Usage

#### Option 1: Test Mode (Quick Validation)

For a quick 30-60 minute test run to validate your setup:

```bash
# Single GPU
python train.py --mode test

# Multi-GPU
accelerate launch train.py --mode test
```

Test mode settings:
- 3 languages (Hindi, Tamil, Telugu)
- 0.5 hours per language
- 200 training steps (~30-60 minutes)
- Output: `./whisper_test_run`

#### Option 2: Full Training

For complete training on all 12 languages:

```bash
# Single GPU
python train.py --mode full

# Multi-GPU (recommended)
accelerate config  # First time only
accelerate launch train.py --mode full
```

Full mode settings:
- 12 Indian languages
- Unlimited data per language
- 20,000 training steps (many hours)
- Output: `./whisper_shrutilipi_call`

### Check Tokenizer Before Training

Verify Whisper's tokenizer handles Indic scripts well:

```bash
python check_tokenizer.py
```

This checks coverage for Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi, and Odia.

### Custom Configuration

Edit `train.py` or create your own config:

```python
config = TrainingConfig(
    model_name="openai/whisper-medium",  # Use larger model
    max_steps=50000,                      # Train longer
    batch_size=4,                         # Adjust for your GPU
    languages=["hindi", "tamil"],         # Train on specific languages
    max_hours_per_lang=10.0,             # Limit data for testing
)
```

## Configuration Options

Key settings in `TrainingConfig`:

- `model_name`: Whisper model size (small/medium/large)
- `batch_size`: Per-device batch size
- `grad_accum`: Gradient accumulation steps
- `lr`: Learning rate
- `max_steps`: Total training steps
- `languages`: List of languages to train on
- `p_apply_call_aug`: Probability of applying phone augmentation
- `output_dir`: Where to save checkpoints

## Hardware Requirements

- **whisper-small**: ~16GB VRAM with batch_size=8
- **whisper-medium**: ~24GB VRAM with batch_size=4
- **whisper-large**: 40GB+ VRAM recommended

## Output

Checkpoints are saved to `output_dir`:
- `checkpoint-{step}/`: Regular checkpoints
- `final/`: Final trained model
- `config.json`: Training configuration

## Evaluation

The trainer automatically evaluates on validation set every `eval_every` steps, reporting:
- Loss
- Word Error Rate (WER)

## License

This code is provided as-is for research and development purposes.
