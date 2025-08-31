# DeepConf: Confidence-Based Early Stopping for LLMs

[![Python Version](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A Python implementation of the **DeepConf** algorithm for confidence-based early stopping in Large Language Models (LLMs). This project replicates the method described in the paper ["Deep Think with Confidence"](https://arxiv.org/abs/2508.15260) by Meta AI, achieving up to 99.9% accuracy on AIME 2025 while reducing token usage by up to 84.7%.

## 🎯 What is DeepConf?

DeepConf is a novel approach that uses model-internal confidence signals to dynamically filter low-quality reasoning traces during generation. It operates in two modes:

- **Offline Mode**: Generates multiple reasoning traces and filters the best ones using confidence scores
- **Online Mode**: Performs real-time early stopping when confidence drops below a threshold

## ✨ Key Features

- 🧠 **Confidence-Based Early Stopping**: Uses negative mean of top-k token logprobs for confidence calculation
- 🔥 **Parallel Thread Generation**: Generates multiple reasoning traces simultaneously  
- 📊 **Advanced Visualization**: Timeline plots with X markers for early-stopped threads
- 💾 **Comprehensive JSON Output**: Detailed thread results with confidence history
- 🎛️ **Sliding Window Tracking**: Configurable confidence window size and warmup periods
- 🚀 **High Performance**: Up to 84.7% token reduction with improved accuracy
- 🔧 **Easy Integration**: Drop-in replacement for existing LLM inference

## 📦 Installation

### Prerequisites

- Python 3.12+
- OpenAI API key

### Quick Install

```bash
git clone https://github.com/yourusername/deepthink-with-confidence-openai.git
cd deepthink-with-confidence-openai
pip install -e .
```

### Development Install

```bash
pip install -e . -r requirements-dev.txt
```

## 🚀 Quick Start

### 1. Environment Setup

Copy the example environment file and add your API key:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:
```bash
OPENAI_API_KEY=your_openai_api_key_here
```

### 2. Basic Usage

```bash
# Simple confidence-based generation
python cli.py "Explain quantum computing"

# With custom parameters
python cli.py "Solve this math problem: 2x + 5 = 13" \
    --threads 6 \
    --threshold 15.0 \
    --warmup 10 \
    --visualization results.png
```

### 3. Advanced Usage

```bash
# Generate with JSON output
python cli.py "Write a short story about AI" \
    --threads 8 \
    --threshold 12.0 \
    --model gpt-4o-mini \
    --visualization story_analysis.png

# Benchmark mode
python cli.py --benchmark --prompts-file prompts.txt
```

## 📋 CLI Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--threads` | Number of parallel threads | 6 |
| `--threshold` | Confidence threshold for early stopping | 17.0 |
| `--window` | Confidence sliding window size | 8 |
| `--warmup` | Warmup tokens before early stopping | 10 |
| `--model` | Model name to use | gpt-4o-mini |
| `--max-tokens` | Maximum tokens per generation | 100 |
| `--visualization` | Save visualization to file | None |
| `--no-visualization` | Disable visualization | False |
| `--benchmark` | Run benchmark mode | False |

## 🔧 Configuration

### Environment Variables

```bash
# Required
OPENAI_API_KEY=your_openai_api_key_here

# Optional overrides
DEV_MODEL_NAME=gpt-4o-mini
DEFAULT_CONFIDENCE_THRESHOLD=17.0
DEFAULT_WINDOW_SIZE=8
DEFAULT_WARMUP_TOKENS=10
```

### Model Options

- `gpt-4o-mini` (recommended)
- `gpt-4o`
- `gpt-3.5-turbo`

## 💻 Python API

```python
from llm import llm_instance

# Initialize provider
provider = llm_instance("gpt-4o-mini")

# Confidence-based generation
result_text, confidence_info = provider.generate_with_confidence(
    messages=[{"role": "user", "content": "Explain neural networks"}],
    window_size=8,
    threshold=15.0,
    parallel_threads=6,
    enable_visualization=True,
    save_visualization_path="analysis.png",
    warmup_tokens=10
)

print(f"Best result: {result_text}")
print(f"Confidence: {confidence_info['average_confidence']:.2f}")
```

## 📊 Understanding the Output

### Console Output

```
================================================================================
CONFIDENCE-BASED GENERATION RESULTS
================================================================================
Thread 0: ✅ COMPLETED - Tokens: 85, Confidence: 18.45
Thread 1: 🛑 STOPPED - Tokens: 23, Confidence: 12.34
Thread 2: ✅ COMPLETED - Tokens: 92, Confidence: 19.87
================================================================================
```

### Visualization

- **Timeline Plot**: Shows confidence evolution over time
- **X Markers**: Indicate early-stopped threads
- **Threshold Line**: Shows the stopping threshold
- **Warmup Shading**: Indicates warmup period

### JSON Output

```json
{
  "metadata": {
    "model": "gpt-4o-mini",
    "configuration": {
      "threshold": 15.0,
      "window_size": 8,
      "warmup_tokens": 10
    }
  },
  "summary": {
    "total_threads": 6,
    "completed_count": 4,
    "early_stopped_count": 2,
    "average_confidence_all": 16.78
  },
  "threads": [
    {
      "thread_id": 0,
      "early_stopped": false,
      "final_confidence_level": 18.45,
      "token_count": 85,
      "generated_text": "Neural networks are...",
      "confidence_details": {
        "confidence_history": [...]
      }
    }
  ]
}
```

## 🧮 DeepConf Algorithm

The confidence score is calculated using the DeepConf formula:

```
Ci = −(1/k) × Σ[j=1 to k] log(Pi(j))
```

Where:
- `Ci` is the confidence for token position i
- `k` is the number of top-k tokens (usually 20)
- `Pi(j)` is the probability of the j-th top token

## 📈 Performance

Based on the original paper:

- **Accuracy**: Up to 99.9% on AIME 2025
- **Efficiency**: Up to 84.7% token reduction
- **Speed**: Real-time confidence tracking with minimal overhead

## 🔍 Examples

### Mathematical Reasoning

```bash
python cli.py "Solve: If x^2 + 5x + 6 = 0, find x" \
    --threshold 12.0 \
    --threads 4 \
    --visualization math_solution.png
```

### Creative Writing

```bash
python cli.py "Write a haiku about artificial intelligence" \
    --threshold 15.0 \
    --threads 3 \
    --warmup 5
```

### Code Generation

```bash
python cli.py "Write a Python function to calculate fibonacci numbers" \
    --model gpt-4o-mini \
    --threshold 10.0 \
    --max-tokens 150
```

## 🛠️ Development

### Setup

```bash
make install-dev
```

### Testing

```bash
make test
# or
pytest tests/
```

### Code Quality

```bash
make lint      # Run linting
make format    # Format code
```

### Build

```bash
make build
```

## 📁 Project Structure

```
deepthink-with-confidence-openai/
├── src/llm/
│   ├── __init__.py
│   ├── llm_provider.py           # Base classes and confidence tracking
│   ├── langchain_provider.py     # DeepConf implementation
│   └── visualization.py          # Timeline visualization
├── cli.py                        # Main CLI interface
├── tests/                        # Test suite
├── .env.example                  # Environment template
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Make your changes
4. Run tests (`make test`)
5. Submit a pull request

## 📚 References

- **Paper**: ["Deep Think with Confidence"](https://arxiv.org/abs/2508.15260)
- **Authors**: Meta AI Research Team
- **Website**: [https://jiaweizzhao.github.io/deepconf/](https://jiaweizzhao.github.io/deepconf/)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support

- 🐛 **Issues**: [GitHub Issues](https://github.com/yourusername/deepthink-with-confidence-openai/issues)
- 📖 **Documentation**: Check the `/docs` directory
- 💬 **Discussions**: Use GitHub Discussions for questions

## 🙏 Acknowledgments

- Meta AI for the original DeepConf paper and algorithm
- OpenAI for providing the API and logprobs functionality
- The open-source community for inspiration and contributions