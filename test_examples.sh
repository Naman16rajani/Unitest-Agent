#!/bin/bash
# Example script to test the enhanced workflow

echo "🧪 Testing Enhanced Unit Test Generation Agent"
echo "=============================================="
echo ""

# Set environment variables if needed
# export GOOGLE_API_KEY="your-key-here"

# Test 1: Basic usage with default settings
echo "📝 Test 1: Basic calculator with 80% coverage target"
uv run python main.py sample_project/calculator.py --coverage-target 80

echo ""
echo "=============================================="
echo ""

# Test 2: Higher coverage target
echo "📝 Test 2: Complex module  with 90% coverage target"
uv run python main.py sample_project/complex.py --coverage-target 90

echo ""
echo "=============================================="
echo ""

# Test 3: Use original workflow (no enhancement)
echo "📝 Test 3: Using original workflow (no iteration)"
uv run python main.py sample_project/calculator.py --enhanced false

echo ""
echo "✅ All tests completed!"
