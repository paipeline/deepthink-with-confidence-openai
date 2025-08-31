#!/usr/bin/env python3
"""
DeepThink with Confidence - CLI Interface
A comprehensive CLI tool for confidence-based LLM generation with parallel processing and visualization
"""

import os
import sys
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from llm import llm_instance
from llm.llm_provider import ConfidenceTracker

class DeepThinkCLI:
    """Main CLI class for DeepThink with Confidence"""

    def __init__(self):
        self.provider = None
        self.model_name = os.getenv("DEV_MODEL_NAME") or os.getenv("DEV_LLM_NAME") or "gpt-4o-mini"

    def initialize_provider(self, model_name: Optional[str] = None):
        """Initialize the LLM provider"""
        if model_name:
            self.model_name = model_name

        try:
            self.provider = llm_instance(self.model_name)
            print("✅ LLM provider initialized successfully")
            print(f"🎯 Using model: {self.model_name}")
            return True
        except Exception as e:
            print(f"❌ Failed to initialize LLM provider: {e}")
            return False

    def run_confidence_generation(
        self,
        prompt: str,
        window_size: int = 8,
        threshold: float = 17.0,
        parallel_threads: int = 6,
        max_tokens: int = 100,
        warmup_tokens: int = 10,
        output_file: Optional[str] = None,
        json_output_file: Optional[str] = None,
        enable_visualization: bool = True,
        save_visualization_path: Optional[str] = None
    ):
        """Run confidence-based generation"""

        if not self.provider:
            if not self.initialize_provider():
                return

        print("\n" + "="*80)
        print("🎯 CONFIDENCE-BASED GENERATION")
        print("="*80)
        print(f"• Model: {self.model_name}")
        print(f"• Threads: {parallel_threads}")
        print(f"• Window Size: {window_size}")
        print(f"• Confidence Threshold: {threshold}")
        print(f"• Warmup Tokens: {warmup_tokens}")
        print(f"• Max Tokens: {max_tokens}")
        print(f"• Visualization: {'Enabled' if enable_visualization else 'Disabled'}")
        print()

        messages = [{"role": "user", "content": prompt}]

        print("🔄 Starting confidence-based generation...")
        print("📊 Monitoring confidence levels in real-time...")

        try:
            result_text, confidence_info = self.provider.generate_with_confidence(
                messages=messages,
                output_confidence=True,
                window_size=window_size,
                threshold=threshold,
                parallel_threads=parallel_threads,
                enable_visualization=enable_visualization,
                save_visualization_path=save_visualization_path,
                max_tokens=max_tokens,
                warmup_tokens=warmup_tokens,
                temperature=0.7
            )

            print("\n" + "="*60)
            print("🎯 GENERATION COMPLETE!")
            print("="*60)

            # Display results
            print("Best Response:")
            print("-" * 40)
            print(result_text[:500] + "..." if len(result_text) > 500 else result_text)

            if confidence_info:
                print("\n📊 Final Confidence Analysis:")
                print(f"  • Confidence: {confidence_info.get('average_confidence', 'N/A'):.2f}")
                print(f"  • Total Tokens: {confidence_info.get('total_tokens', 'N/A')}")
                print(f"  • Window Size: {confidence_info.get('window_size', 'N/A')}")
                print(f"  • Threshold: {confidence_info.get('threshold', 'N/A')}")

            # Save results if requested
            if output_file:
                result_data = {
                    "timestamp": datetime.now().isoformat(),
                    "model": self.model_name,
                    "prompt": prompt,
                    "result": result_text,
                    "confidence_info": confidence_info,
                    "parameters": {
                        "window_size": window_size,
                        "threshold": threshold,
                        "parallel_threads": parallel_threads,
                        "max_tokens": max_tokens
                    }
                }

                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(result_data, f, indent=2, ensure_ascii=False)

                print(f"\n💾 Results saved to: {output_file}")

            if enable_visualization and save_visualization_path:
                print(f"\n📁 Visualization saved to: {save_visualization_path}")

            return result_text, confidence_info

        except Exception as e:
            print(f"❌ Error during generation: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    def run_benchmark(
        self,
        prompts_file: Optional[str] = None,
        window_sizes: List[int] = None,
        thresholds: List[float] = None,
        parallel_threads: int = 6,
        output_dir: str = "benchmark_results"
    ):
        """Run benchmark with multiple configurations"""

        if not self.provider:
            if not self.initialize_provider():
                return

        # Default test configurations
        if window_sizes is None:
            window_sizes = [5, 8, 10]
        if thresholds is None:
            thresholds = [8.0, 12.0, 17.0]  # Include DeepConf default

        # Default prompts if no file provided
        if not prompts_file:
            prompts = [
                "Explain machine learning briefly.",
                "What is quantum computing?",
                "Describe the water cycle."
            ]
        else:
            with open(prompts_file, 'r', encoding='utf-8') as f:
                prompts = [line.strip() for line in f if line.strip()]

        print("\n" + "="*80)
        print("🏃 BENCHMARK MODE")
        print("="*80)
        print(f"• Model: {self.model_name}")
        print(f"• Prompts: {len(prompts)}")
        print(f"• Window Sizes: {window_sizes}")
        print(f"• Thresholds: {thresholds}")
        print(f"• Threads: {parallel_threads}")
        print()

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        results = []

        for i, prompt in enumerate(prompts):
            print(f"\n📝 Testing Prompt {i+1}/{len(prompts)}: {prompt[:50]}...")

            for window_size in window_sizes:
                for threshold in thresholds:
                    print(f"  🔬 Config: Window={window_size}, Threshold={threshold}")

                    try:
                        result_text, confidence_info = self.provider.generate_with_confidence(
                            messages=[{"role": "user", "content": prompt}],
                            output_confidence=True,
                            window_size=window_size,
                            threshold=threshold,
                            parallel_threads=parallel_threads,
                            enable_visualization=False,  # Disable for benchmark speed
                            max_tokens=100
                        )

                        result = {
                            "prompt_index": i,
                            "prompt": prompt,
                            "window_size": window_size,
                            "threshold": threshold,
                            "result_length": len(result_text) if result_text else 0,
                            "confidence": confidence_info.get('average_confidence', 0) if confidence_info else 0,
                            "tokens": confidence_info.get('total_tokens', 0) if confidence_info else 0
                        }
                        results.append(result)

                        print(".1f")
                    except Exception as e:
                        print(f"    ❌ Error: {e}")
                        results.append({
                            "prompt_index": i,
                            "prompt": prompt,
                            "window_size": window_size,
                            "threshold": threshold,
                            "error": str(e)
                        })

        # Save benchmark results
        output_file = f"{output_dir}/benchmark_{timestamp}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print("\n💾 Benchmark results saved to:")
        print(f"  📁 {output_file}")

        # Print summary
        print("\n📊 Benchmark Summary:")
        successful = [r for r in results if 'error' not in r]
        if successful:
            avg_confidence = sum(r['confidence'] for r in successful) / len(successful)
            avg_tokens = sum(r['tokens'] for r in successful) / len(successful)
            print(".2f")
            print(".1f")
        print(f"  • Total Tests: {len(results)}")
        print(f"  • Successful: {len(successful)}")
        print(f"  • Failed: {len(results) - len(successful)}")

def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="DeepThink with Confidence - Confidence-based LLM Generation (DeepConf Algorithm)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
DeepConf Algorithm Implementation (based on https://jiaweizzhao.github.io/deepconf/):
- Uses negative mean of candidate logprobs for confidence calculation
- Implements sliding window confidence tracking
- Triggers early stopping when moving average confidence < threshold
- Default threshold: 17.0 (matches DeepConf defaults)

Examples:
  # Basic generation (uses DeepConf defaults: threshold=17.0, window=8)
  python cli.py "Explain neural networks"

  # Advanced generation with custom parameters
  python cli.py "What is AI?" --threads 8 --window 10 --threshold 15.0

  # Benchmark mode
  python cli.py --benchmark --prompts-file prompts.txt

  # Save results
  python cli.py "Hello world" --output results.json --visualization results.png
        """
    )

    parser.add_argument(
        "prompt",
        nargs="?",
        help="Prompt for generation (use --benchmark for benchmark mode)"
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Model name to use"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=6,
        help="Number of parallel threads"
    )

    parser.add_argument(
        "--window",
        type=int,
        default=8,
        help="Confidence window size"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=17.0,
        help="Confidence threshold for early stopping (DeepConf default: 17.0)"
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Number of warmup tokens before early stopping is enabled (default: 10)"
    )

    parser.add_argument(
        "--confidence-strategy",
        choices=['deepconf', 'min', 'variance', 'trend', 'hybrid'],
        default='deepconf',
        help="Confidence calculation strategy (default: deepconf)"
    )

    parser.add_argument(
        "--stopping-criteria",
        choices=['threshold', 'consecutive', 'trend', 'variance', 'composite'],
        default='threshold',
        help="Early stopping criteria (default: threshold)"
    )

    parser.add_argument(
        "--consecutive-count",
        type=int,
        default=3,
        help="Number of consecutive low confidence tokens for early stopping (default: 3)"
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Maximum tokens per generation"
    )

    parser.add_argument(
        "--output",
        help="Output file for results (JSON format)"
    )

    parser.add_argument(
        "--visualization",
        help="Save visualization to file (also saves threads JSON with same basename)"
    )

    parser.add_argument(
        "--json-output",
        help="Save detailed thread results to JSON file"
    )

    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="Disable visualization"
    )

    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark mode"
    )

    parser.add_argument(
        "--prompts-file",
        help="File containing prompts for benchmark (one per line)"
    )

    parser.add_argument(
        "--benchmark-output-dir",
        default="benchmark_results",
        help="Output directory for benchmark results"
    )

    args = parser.parse_args()

    # Initialize CLI
    cli = DeepThinkCLI()

    if args.benchmark or not args.prompt:
        # Benchmark mode
        cli.run_benchmark(
            prompts_file=args.prompts_file,
            parallel_threads=args.threads,
            output_dir=args.benchmark_output_dir
        )
    else:
        # Single generation mode
        enable_viz = not args.no_visualization

        # Initialize with model override if provided
        if args.model:
            cli.initialize_provider(args.model)
        
        cli.run_confidence_generation(
            prompt=args.prompt,
            window_size=args.window,
            threshold=args.threshold,
            parallel_threads=args.threads,
            max_tokens=args.max_tokens,
            warmup_tokens=args.warmup,
            output_file=args.output,
            json_output_file=args.json_output,
            enable_visualization=enable_viz,
            save_visualization_path=args.visualization
        )

if __name__ == "__main__":
    main()
