# Enhanced Unit Test Generation - Usage Examples

This document provides examples of using the enhanced unit test generation agent with coverage iteration and error resolution.

## Basic Usage

### Generate tests with default settings (80% coverage target):
```bash
uv run python main.py sample_project/calculator.py
```

### Specify custom coverage target:
```bash
# Target 90% coverage
uv run python main.py sample_project/calculator.py --coverage-target 90

# Target 95% coverage
uv run python main.py sample_project/complex.py --coverage-target 95
```

### Use different LLM providers:
```bash
# Use OpenAI
uv run python main.py sample_project/calculator.py --llm openai

# Use Ollama (local)
uv run python main.py sample_project/calculator.py --llm ollama

# Use Claude
uv run python main.py sample_project/calculator.py --llm claude
```

### Custom output directory:
```bash
uv run python main.py sample_project/calculator.py --output ./my_tests
```

## Advanced Usage

### Combine multiple options:
```bash
uv run python main.py sample_project/complex.py \
    --llm gemini \
    --coverage-target 85 \
    --output ./tests/generated
```

### Use original workflow (without enhancement):
```bash
# This skips coverage iteration and error resolution
uv run python main.py sample_project/calculator.py --enhanced false
```

## Configuration

### Coverage Settings

Edit `.env` file or use environment variables:
```bash
# Set coverage target
export COVERAGE_TARGET=85

# Maximum coverage iterations
export MAX_COVERAGE_ITERATIONS=5

# Maximum error fix attempts
export MAX_ERROR_FIX_ATTEMPTS=3
```

### Configuration in Code

For programmatic usage, configure via `SystemConfig`:

```python
from config import get_default_config, LLMProvider
from workflow_enhanced import enhanced_workflow

# Create config
config = get_default_config(LLMProvider.GEMINI)

# Customize settings
config.testing.coverage_target = 90.0
config.testing.max_coverage_iterations = 5
config.testing.max_error_fix_attempts = 3

# Use enhanced workflow
llm = create_llm_instance(config.llm)
tokens = enhanced_workflow(
    llm_instance=llm,
    file="path/to/source.py",
    save_path="path/to/test_source.py",
    folder_structure=folder_tree,
    config=config
)
```

## How It Works

### Phase 1: Mock Class Generation
- Analyzes classes in the source file
- Generates mock classes for testing

### Phase 2: Initial Test Generation
- Analyzes all methods and functions
- Generates comprehensive unit tests
- Checks syntax and retries if needed

### Phase 3: Coverage Iteration & Error Resolution
1. **Run Tests with Coverage**
   - Executes pytest with coverage measurement
   - Displays test results and coverage report

2. **Error Resolution (if tests fail)**
   - Parses error messages and tracebacks
   - Uses AI agent to automatically fix errors
   - Re-runs tests until passing or max attempts reached

3. **Coverage Gap Analysis (if below target)**
   - Parses coverage reports to find uncovered code
   - Identifies specific functions/methods needing tests
   - Generates targeted tests for uncovered code
   - Repeats until target coverage achieved or max iterations reached

### Final Summary
- Reports final coverage percentage
- Shows total iterations performed
- Displays token usage
- Provides link to HTML coverage report

## Output

The tool generates:
- `test_*.py` files with comprehensive unit tests
- `.coverage` SQLite database with coverage data
- `htmlcov/` directory with HTML coverage reports
- Console output with detailed progress and results

## Troubleshooting

### Tests not reaching target coverage
- Increase `max_coverage_iterations` in config
- Check HTML coverage report to see what's uncovered
- Some code (like `__init__`, simple getters) may be hard to test

### Errors not being resolved
- Check error logs for details
- Increase `max_error_fix_attempts`
- Try a different LLM provider
- Manual intervention may be needed for complex errors

### High token usage
- Reduce coverage target
- Reduce max iterations
- Use a more efficient model (e.g., gemini-1.5-flash)

## Examples

See `test_examples.sh` for a collection of usage examples.
