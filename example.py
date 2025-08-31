#!/usr/bin/env python3
"""
Example usage of DeepConf confidence-based generation
"""

import sys
import os
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from llm import llm_instance

def main():
    """Demonstrate DeepConf usage"""
    
    print("🧠 DeepConf Example - Confidence-Based Generation")
    print("=" * 60)
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY environment variable not set")
        print("Please set your OpenAI API key:")
        print("export OPENAI_API_KEY='your-api-key-here'")
        return
    
    try:
        # Initialize provider
        provider = llm_instance("gpt-4o-mini")
        print("✅ LLM provider initialized")
        
        # Simple generation
        print("\n📝 Simple generation:")
        response = provider.generate([
            {"role": "user", "content": "What is 2 + 2?"}
        ])
        print(f"Response: {response}")
        
        # Confidence-based generation
        print("\n🎯 Confidence-based generation:")
        result_text, confidence_info = provider.generate_with_confidence(
            messages=[{"role": "user", "content": "Explain the concept of recursion in programming"}],
            window_size=8,
            threshold=12.0,
            parallel_threads=3,
            enable_visualization=False,
            warmup_tokens=10
        )
        
        print(f"Best result: {result_text[:200]}...")
        if confidence_info:
            print(f"Final confidence: {confidence_info['average_confidence']:.2f}")
            print(f"Total tokens: {confidence_info['total_tokens']}")
            print(f"Stopped early: {confidence_info.get('stopped_early', False)}")
        
        print("\n✅ Example completed successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())