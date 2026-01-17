#!/bin/bash
# Quick start script for Whisper training on Shrutilipi

echo "================================================"
echo "Whisper-Shrutilipi Quick Start"
echo "================================================"
echo ""

# Step 1: Check tokenizer
echo "📝 Step 1: Checking tokenizer coverage for Indic languages..."
python check_tokenizer.py
echo ""
read -p "Press Enter to continue to training setup..."
echo ""

# Step 2: Configure accelerate (if needed)
echo "⚙️  Step 2: Configuring Accelerate..."
if [ ! -f ~/.cache/huggingface/accelerate/default_config.yaml ]; then
    echo "No accelerate config found. Running accelerate config..."
    accelerate config
else
    echo "✅ Accelerate already configured"
    echo "   Config: ~/.cache/huggingface/accelerate/default_config.yaml"
    echo "   (Run 'accelerate config' to reconfigure)"
fi
echo ""

# Step 3: Choose training mode
echo "🎯 Step 3: Choose training mode"
echo ""
echo "1) TEST MODE - Quick validation (30-60 min, 200 steps, 3 languages)"
echo "2) FULL MODE - Complete training (many hours, 20k steps, 12 languages)"
echo ""
read -p "Enter choice (1 or 2): " choice
echo ""

if [ "$choice" = "1" ]; then
    echo "🧪 Starting TEST MODE..."
    echo "   - 3 languages (Hindi, Tamil, Telugu)"
    echo "   - 0.5 hours per language"
    echo "   - 200 training steps (~30-60 minutes)"
    echo "   - Output: ./whisper_test_run"
    echo ""
    accelerate launch train.py --mode test
elif [ "$choice" = "2" ]; then
    echo "🚀 Starting FULL MODE..."
    echo "   - 12 languages"
    echo "   - Unlimited data"
    echo "   - 20,000 training steps (many hours)"
    echo "   - Output: ./whisper_shrutilipi_call"
    echo ""
    accelerate launch train.py --mode full
else
    echo "❌ Invalid choice. Exiting."
    exit 1
fi
