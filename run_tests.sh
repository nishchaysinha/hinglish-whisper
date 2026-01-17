#!/bin/bash
# Run all component tests

echo "================================================"
echo "COMPONENT TESTING SUITE"
echo "================================================"
echo ""

FAILED=0

# Test 1: Augmentation (no external dependencies)
echo "📝 Test 1: Audio Augmentation"
echo "================================================"
python test_augmentation.py
if [ $? -ne 0 ]; then
    echo "❌ Augmentation test FAILED"
    FAILED=$((FAILED + 1))
else
    echo "✅ Augmentation test PASSED"
fi
echo ""
read -p "Press Enter to continue to next test..."
echo ""

# Test 2: Dataset Loading
echo "📝 Test 2: Dataset Loading"
echo "================================================"
python test_dataset.py
if [ $? -ne 0 ]; then
    echo "❌ Dataset test FAILED"
    FAILED=$((FAILED + 1))
else
    echo "✅ Dataset test PASSED"
fi
echo ""
read -p "Press Enter to continue to next test..."
echo ""

# Test 3: Collator
echo "📝 Test 3: Data Collator"
echo "================================================"
python test_collator.py
if [ $? -ne 0 ]; then
    echo "❌ Collator test FAILED"
    FAILED=$((FAILED + 1))
else
    echo "✅ Collator test PASSED"
fi
echo ""
read -p "Press Enter to continue to next test..."
echo ""

# Test 4: Complete Pipeline
echo "📝 Test 4: Complete Pipeline"
echo "================================================"
python test_pipeline.py
if [ $? -ne 0 ]; then
    echo "❌ Pipeline test FAILED"
    FAILED=$((FAILED + 1))
else
    echo "✅ Pipeline test PASSED"
fi
echo ""

# Summary
echo "================================================"
echo "TEST SUMMARY"
echo "================================================"
if [ $FAILED -eq 0 ]; then
    echo "✅ ALL TESTS PASSED!"
    echo ""
    echo "You can now run training with:"
    echo "  accelerate launch train.py --mode test"
else
    echo "❌ $FAILED TEST(S) FAILED"
    echo ""
    echo "Please fix the failing components before training."
fi
echo "================================================"

exit $FAILED
