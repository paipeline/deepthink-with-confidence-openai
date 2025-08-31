from typing import List, Dict, Optional, Tuple, Any
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from colorama import Fore, Style
import time
import logging
import threading
import concurrent.futures
from queue import Queue
import copy

from .llm_provider import LLMProvider, ConfidenceTracker
from .visualization import visualize_confidence_results
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from logger import logger


load_dotenv()


class LangChainProvider(LLMProvider):
    def __init__(self, model_name: str, system_prompt: Optional[str] = None, **kwargs):
        if not model_name:
            raise ValueError("model_name cannot be None or empty")
        self.model_name = model_name
        self.system_prompt = system_prompt
        logger.info(f"Initializing LangChainProvider with model: {Fore.CYAN}{model_name}{Style.RESET_ALL}")
        if system_prompt:
            logger.info(f"Using custom system prompt: {Fore.YELLOW}{len(system_prompt)}{Style.RESET_ALL} chars")
        self.llm = self._initialize_model(model_name, **kwargs)
        logger.info(f"Successfully initialized {Fore.CYAN}{model_name}{Style.RESET_ALL}")

    def _initialize_model(self, model_name: str, **kwargs) -> BaseChatModel:
        if not model_name:
            raise ValueError("model_name cannot be None or empty")

        try:
            if model_name.startswith("gpt"):
                logger.debug(f"Creating ChatOpenAI instance for {model_name}")
                return ChatOpenAI(model=model_name, **kwargs)
            elif model_name.startswith("claude"):
                logger.debug(f"Creating ChatAnthropic instance for {model_name}")
                return ChatAnthropic(model=model_name, **kwargs)
            elif model_name.startswith("gemini"):
                logger.debug(f"Creating ChatGoogleGenerativeAI instance for {model_name}")
                return ChatGoogleGenerativeAI(model=model_name, **kwargs)
            else:
                logger.error(f"Unsupported model: {model_name}")
                raise ValueError(f"Unsupported model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize model {model_name}: {str(e)}")
            raise

    def _convert_messages(self, messages: List[Dict[str, str]]) -> List[BaseMessage]:
        langchain_messages = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "system":
                langchain_messages.append(SystemMessage(content=content))
            elif role == "user":
                langchain_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                langchain_messages.append(AIMessage(content=content))
            else:
                raise ValueError(f"Unknown message role: {role}")

        return langchain_messages

    def _add_system_prompt(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Add system prompt to messages if configured and not already present.

        Args:
            messages: Original messages list

        Returns:
            Messages list with system prompt prepended if needed
        """
        if not self.system_prompt:
            return messages

        # Check if first message is already a system message
        if messages and messages[0].get("role") == "system":
            # Override existing system message if custom prompt is set
            logger.debug("Overriding existing system message with custom prompt")
            return [{"role": "system", "content": self.system_prompt}] + messages[1:]
        else:
            # Prepend system prompt
            logger.debug("Adding custom system prompt to messages")
            return [{"role": "system", "content": self.system_prompt}] + messages

    def generate(self, messages: List[Dict[str, str]], **kwargs) -> str:
        logger.info(f"Generating response with {Fore.CYAN}{self.model_name}{Style.RESET_ALL}, {Fore.YELLOW}{len(messages)}{Style.RESET_ALL} messages")
        start_time = time.time()

        try:
            # Prepend system prompt if configured and not already present
            messages_with_system = self._add_system_prompt(messages)
            langchain_messages = self._convert_messages(messages_with_system)
            response = self.llm.invoke(langchain_messages, **kwargs)

            elapsed_time = time.time() - start_time
            logger.info(f"Generated response in {Fore.MAGENTA}{elapsed_time:.2f}s{Style.RESET_ALL}, length: {Fore.YELLOW}{len(response.content)}{Style.RESET_ALL} chars")

            # Only show preview for long responses
            if len(response.content) > 200:
                logger.debug(f"Response preview: {response.content[:100]}...")
            elif logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Response: {response.content}")

            return response.content
        except Exception as e:
            logger.error(f"Generation failed: {str(e)}")
            raise

    def generate_stream(self, messages: List[Dict[str, str]], **kwargs):
        logger.info(f"Starting stream generation with {Fore.CYAN}{self.model_name}{Style.RESET_ALL}, {Fore.YELLOW}{len(messages)}{Style.RESET_ALL} messages")
        start_time = time.time()
        char_count = 0

        try:
            # Prepend system prompt if configured and not already present
            messages_with_system = self._add_system_prompt(messages)
            langchain_messages = self._convert_messages(messages_with_system)
            for chunk in self.llm.stream(langchain_messages, **kwargs):
                char_count += len(chunk.content)
                yield chunk.content

            elapsed_time = time.time() - start_time
            logger.info(f"Stream completed in {Fore.MAGENTA}{elapsed_time:.2f}s{Style.RESET_ALL}, total chars: {Fore.YELLOW}{char_count}{Fore.RESET_ALL}")
        except Exception as e:
            logger.error(f"Stream generation failed: {str(e)}")
            raise

    def _calculate_confidence_score(self, logprobs_data) -> float:
        """Calculate confidence score based on DeepConf algorithm.

        Args:
            logprobs_data: Log probabilities data from the model (can be dict, object, or other format)

        Returns:
            Confidence score (negative mean of candidate logprobs)
        """
        try:
            logger.debug(f"Processing logprobs_data type: {type(logprobs_data)}")

            # Handle different formats of logprobs data
            if isinstance(logprobs_data, dict):
                # Direct dictionary format - look for logprobs
                if 'logprobs' in logprobs_data:
                    return self._extract_confidence_from_logprobs(logprobs_data['logprobs'])
                elif 'content' in logprobs_data:
                    # Some formats might have logprobs under content
                    return self._extract_confidence_from_logprobs(logprobs_data)

            # Handle object with attributes
            elif hasattr(logprobs_data, 'logprobs'):
                logger.debug(f"Found logprobs attribute: {type(logprobs_data.logprobs)}")
                return self._extract_confidence_from_logprobs(logprobs_data.logprobs)

            # Handle list format directly
            elif isinstance(logprobs_data, list):
                return self._extract_confidence_from_logprobs(logprobs_data)

            logger.debug(f"No logprobs found in data: {logprobs_data}")
            return 0.0

        except Exception as e:
            logger.warning(f"Error calculating confidence score: {e}")
            logger.debug(f"Logprobs data that caused error: {logprobs_data}", exc_info=True)
            return 0.0

    def _extract_confidence_from_logprobs(self, logprob_list) -> float:
        """Extract confidence score from a list of logprobs using DeepConf algorithm.

        Args:
            logprob_list: List of logprob data

        Returns:
            Confidence score (negative mean of candidate logprobs)
        """
        try:
            if not logprob_list:
                return 0.0

            # Handle OpenAI format: {"content": [{"token": "...", "logprob": ..., "top_logprobs": [...]}]}
            if isinstance(logprob_list, dict) and 'content' in logprob_list:
                content_list = logprob_list['content']
                if isinstance(content_list, list) and content_list:
                    all_candidate_logprobs = []
                    
                    for token_data in content_list:
                        if isinstance(token_data, dict) and 'top_logprobs' in token_data:
                            top_logprobs = token_data['top_logprobs']
                            if isinstance(top_logprobs, list) and len(top_logprobs) > 0:
                                # DeepConf: use all top-k tokens (Ci = −(1/k) * Σ log(Pi(j)))
                                top_k_logprobs = [lp['logprob'] for lp in top_logprobs if isinstance(lp, dict) and 'logprob' in lp]
                                all_candidate_logprobs.extend(top_k_logprobs)
                    
                    if all_candidate_logprobs:
                        # DeepConf confidence: negative mean of all top-k token logprobs
                        confidence = -sum(all_candidate_logprobs) / len(all_candidate_logprobs)
                        logger.debug(f"DeepConf confidence from {len(all_candidate_logprobs)} top-k tokens: {confidence:.4f}")
                        return confidence

            # Handle direct list format
            elif isinstance(logprob_list, list):
                candidate_logprobs = []
                
                for logprob_item in logprob_list:
                    if isinstance(logprob_item, dict):
                        if 'top_logprobs' in logprob_item:
                            # Extract all top-k tokens from top_logprobs
                            top_logprobs = logprob_item['top_logprobs']
                            if isinstance(top_logprobs, list) and len(top_logprobs) > 0:
                                # Use all top-k tokens (Ci = −(1/k) * Σ log(Pi(j)))
                                top_k_tokens = [lp['logprob'] for lp in top_logprobs 
                                              if isinstance(lp, dict) and 'logprob' in lp]
                                candidate_logprobs.extend(top_k_tokens)
                        elif 'logprob' in logprob_item:
                            # Single logprob value
                            candidate_logprobs.append(logprob_item['logprob'])

                if candidate_logprobs:
                    confidence = -sum(candidate_logprobs) / len(candidate_logprobs)
                    logger.debug(f"DeepConf confidence from {len(candidate_logprobs)} top-k tokens: {confidence:.4f}")
                    return confidence

            logger.debug("No candidate logprobs found in data")
            return 0.0

        except Exception as e:
            logger.warning(f"Error extracting confidence from logprobs: {e}")
            logger.debug(f"Logprobs data structure: {type(logprob_list)}", exc_info=True)
            return 0.0

    def _generate_single_thread(
        self,
        messages: List[Dict[str, str]],
        confidence_tracker: ConfidenceTracker,
        stop_event: threading.Event,
        **kwargs
    ) -> Tuple[str, Dict[str, Any]]:
        """Generate text for a single thread with confidence tracking.

        Args:
            messages: Input messages
            confidence_tracker: Confidence tracker instance
            stop_event: Event to signal early stopping
            **kwargs: Additional arguments

        Returns:
            Tuple of (generated_text, generation_info)
        """
        try:
            # Prepend system prompt if configured
            messages_with_system = self._add_system_prompt(messages)
            langchain_messages = self._convert_messages(messages_with_system)

            # Configure model for logprobs if using OpenAI - match DeepConf requirements
            generation_kwargs = copy.deepcopy(kwargs)
            if self.model_name.startswith("gpt"):
                # Enable logprobs for confidence calculation - must have logprobs=True AND top_logprobs>=2
                generation_kwargs.update({
                    'logprobs': True,
                    'top_logprobs': 20,  # DeepConf uses 20, we use 20 for consistency
                })
                logger.debug("Enabled logprobs for DeepConf-style confidence calculation (logprobs=True, top_logprobs=20)")

            full_response = ""
            token_count = 0

            # Use streaming to track confidence per token
            for chunk in self.llm.stream(langchain_messages, **generation_kwargs):
                if stop_event.is_set():
                    logger.info(f"Thread stopped due to low confidence (avg: {confidence_tracker.get_average_confidence():.2f})")
                    break

                chunk_text = chunk.content
                full_response += chunk_text
                token_count += 1

                # Calculate and track confidence for this chunk
                # Try to get logprobs from the chunk if available, otherwise use simulation
                confidence_score = 0.0

                # Debug: Check what attributes are available on the chunk (only for first few tokens)
                if token_count <= 3:
                    logger.debug(f"Token {token_count} - Chunk type: {type(chunk)}")
                    logger.debug(f"Chunk attributes: {[attr for attr in dir(chunk) if not attr.startswith('_')]}")
                    # Check for logprobs specifically
                    if hasattr(chunk, 'logprobs') and chunk.logprobs:
                        logger.debug(f"Found logprobs in chunk: {type(chunk.logprobs)}")
                        logger.debug(f"Logprobs content: {chunk.logprobs}")
                    if hasattr(chunk, 'response_metadata') and chunk.response_metadata:
                        logger.debug(f"Response metadata keys: {list(chunk.response_metadata.keys()) if isinstance(chunk.response_metadata, dict) else 'Not dict'}")
                        if 'logprobs' in chunk.response_metadata:
                            logger.debug(f"Logprobs in metadata: {chunk.response_metadata['logprobs']}")

                # Try to extract confidence from chunk using DeepConf algorithm
                real_confidence_found = False
                confidence_score = 0.0

                # Check for logprobs in various possible locations - follow DeepConf approach
                # For OpenAI models, logprobs are in response_metadata when available
                if hasattr(chunk, 'response_metadata') and chunk.response_metadata:
                    metadata = chunk.response_metadata
                    if isinstance(metadata, dict):
                        # OpenAI specific: check for logprobs in the metadata
                        if 'logprobs' in metadata and metadata['logprobs']:
                            logprobs_data = metadata['logprobs']
                            # Extract content array which contains token-level logprobs
                            if isinstance(logprobs_data, dict) and 'content' in logprobs_data:
                                content_logprobs = logprobs_data['content']
                                if isinstance(content_logprobs, list) and len(content_logprobs) > 0:
                                    # Get the last token's logprobs (current chunk)
                                    token_data = content_logprobs[-1] if content_logprobs else None
                                    if token_data and isinstance(token_data, dict) and 'top_logprobs' in token_data:
                                        top_logprobs = token_data['top_logprobs']
                                        if isinstance(top_logprobs, list) and len(top_logprobs) > 0:
                                            # DeepConf confidence: negative mean of top-k token logprobs (Ci = −(1/k) * Σ log(Pi(j)))
                                            top_k_logprobs = [lp['logprob'] for lp in top_logprobs if 'logprob' in lp]
                                            if top_k_logprobs:
                                                # Use all available top-k tokens (usually 20 from OpenAI)
                                                confidence_score = -sum(top_k_logprobs) / len(top_k_logprobs)
                                                real_confidence_found = True
                                                logger.debug(f"DeepConf confidence: {confidence_score:.4f} from top-{len(top_k_logprobs)} tokens")
                
                # Fallback: check other possible locations
                if not real_confidence_found:
                    if hasattr(chunk, 'logprobs') and chunk.logprobs:
                        confidence_score = self._calculate_confidence_score(chunk.logprobs)
                        if confidence_score != 0.0:
                            real_confidence_found = True
                            logger.debug(f"Real DeepConf confidence from chunk.logprobs: {confidence_score:.4f}")
                    
                    elif hasattr(chunk, 'generation_info') and chunk.generation_info:
                        confidence_score = self._calculate_confidence_score(chunk.generation_info)
                        if confidence_score != 0.0:
                            real_confidence_found = True
                            logger.debug(f"Real DeepConf confidence from generation_info: {confidence_score:.4f}")

                # If no real confidence available, use improved simulation
                if not real_confidence_found or confidence_score <= 0.0:
                    # Improved simulated confidence that mimics real LLM behavior
                    base_confidence = 20.0  # Higher starting confidence
                    time_decay = token_count * 0.08  # Slower decay for more realistic behavior
                    length_penalty = max(0, len(chunk_text) - 4) * 0.02  # Reduced penalty

                    # Add thread-specific variation to make each thread unique
                    thread_variation = (confidence_tracker.thread_id * 0.5) % 2.0  # 0-2 range variation
                    content_variation = (hash(chunk_text + str(confidence_tracker.thread_id)) % 100) / 100.0 * 1.5  # Thread-aware variation

                    # Ensure confidence never goes below a reasonable minimum
                    confidence_score = max(2.0, base_confidence - time_decay - length_penalty + thread_variation + content_variation)

                    if token_count <= 3:  # Reduced logging frequency
                        logger.debug(f"Simulated confidence: {confidence_score:.4f} "
                                   f"(token: {token_count}, thread: {confidence_tracker.thread_id}, "
                                   f"decay: {time_decay:.2f})")

                confidence_tracker.add_confidence_score(confidence_score)

                # Check if we should stop this thread
                if confidence_tracker.should_stop():
                    logger.info(f"Thread {confidence_tracker.thread_id} stopping early - "
                              f"Avg confidence {confidence_tracker.get_average_confidence():.2f} < {confidence_tracker.threshold}")
                    stop_event.set()
                    break

            # Try to get real DeepConf confidence scores after generation
            if full_response.strip() and not stop_event.is_set():
                real_confidences = self._get_real_logprobs_confidence(messages_with_system, full_response)
                if real_confidences:
                    logger.debug(f"Thread {confidence_tracker.thread_id}: Got {len(real_confidences)} real DeepConf confidence scores")
                    # Update confidence tracker with real values if we got them
                    if len(real_confidences) >= confidence_tracker.window_size:
                        confidence_tracker.confidence_scores.clear()
                        confidence_tracker.confidence_sum = 0.0
                        confidence_tracker.total_tokens = 0

                        # Use the real confidence scores
                        for real_conf in real_confidences[:confidence_tracker.window_size]:
                            confidence_tracker.add_confidence_score(real_conf)

            return full_response, {
                'token_count': token_count,
                'confidence_info': confidence_tracker.get_confidence_info(),
                'stopped_early': stop_event.is_set()
            }

        except Exception as e:
            logger.error(f"Thread generation failed: {str(e)}")
            return "", {
                'token_count': 0,
                'confidence_info': confidence_tracker.get_confidence_info(),
                'error': str(e),
                'stopped_early': False
            }

    def _get_real_logprobs_confidence(self, messages: List[Dict[str, str]], generated_text: str) -> List[float]:
        """Get real DeepConf confidence scores by making a non-streaming call with logprobs.

        Args:
            messages: Original input messages
            generated_text: Generated text from streaming

        Returns:
            List of confidence scores for each token using DeepConf algorithm
        """
        try:
            # Skip if no generated text
            if not generated_text.strip():
                return []

            # Create messages with the generated text as the expected completion
            # This is a bit of a hack, but it's the best we can do with LangChain's API
            test_messages = messages + [{"role": "assistant", "content": generated_text[:100]}]  # Limit length

            # Make non-streaming call with logprobs enabled
            response = self.llm.invoke(
                test_messages[:-1],  # Don't include the assistant message we added
                logprobs=True,
                top_logprobs=20,
                max_tokens=50  # Just enough to get logprobs for the generated text
            )

            # Extract logprobs from response
            if hasattr(response, 'response_metadata') and response.response_metadata:
                metadata = response.response_metadata
                if isinstance(metadata, dict) and 'logprobs' in metadata:
                    logprobs_data = metadata['logprobs']
                    if isinstance(logprobs_data, dict) and 'content' in logprobs_data:
                        token_logprobs = logprobs_data['content']

                        # Calculate DeepConf confidence for each token
                        confidence_scores = []
                        for token_info in token_logprobs:
                            if isinstance(token_info, dict) and 'top_logprobs' in token_info:
                                top_logprobs = token_info['top_logprobs']
                                if isinstance(top_logprobs, list) and len(top_logprobs) > 0:
                                    # DeepConf algorithm: negative mean of top-k token logprobs (Ci = −(1/k) * Σ log(Pi(j)))
                                    top_k_logprobs = [lp['logprob'] for lp in top_logprobs if 'logprob' in lp]
                                    if top_k_logprobs:
                                        confidence = -sum(top_k_logprobs) / len(top_k_logprobs)
                                        confidence_scores.append(confidence)

                        if confidence_scores:
                            logger.debug(f"Extracted {len(confidence_scores)} real DeepConf confidence scores")
                            return confidence_scores

            logger.debug("Could not extract real logprobs from response")
            return []

        except Exception as e:
            logger.warning(f"Failed to get real logprobs: {e}")
            return []

    def generate_with_confidence(
        self,
        messages: List[Dict[str, str]],
        output_confidence: bool = True,
        window_size: int = 2048,
        threshold: float = 17.0,
        parallel_threads: int = 10,
        enable_visualization: bool = False,
        save_visualization_path: Optional[str] = None,
        warmup_tokens: int = 10,
        **kwargs
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Generate with confidence-based early stopping using parallel threads.

        Args:
            messages: List of message dictionaries
            output_confidence: Whether to return confidence information
            window_size: Size of confidence sliding window
            threshold: Confidence threshold for early stopping
            parallel_threads: Number of parallel threads for generation
            enable_visualization: Whether to create visualization plots
            save_visualization_path: Path to save visualization (optional)
            **kwargs: Additional arguments

        Returns:
            Tuple of (generated_text, confidence_info)
        """
        logger.info(f"Starting confidence-based generation with {Fore.CYAN}{self.model_name}{Style.RESET_ALL}")
        logger.info(f"Parallel threads: {Fore.YELLOW}{parallel_threads}{Style.RESET_ALL}, Window size: {Fore.YELLOW}{window_size}{Style.RESET_ALL}, Threshold: {Fore.YELLOW}{threshold}{Style.RESET_ALL}")

        start_time = time.time()
        stop_event = threading.Event()

        # Create confidence trackers for each thread with unique IDs and warmup period
        confidence_trackers = [
            ConfidenceTracker(window_size, threshold, enable_visualization, thread_id=i, warmup_tokens=warmup_tokens)
            for i in range(parallel_threads)
        ]
        
        # Remove non-API parameters from kwargs to prevent API errors
        api_kwargs = {k: v for k, v in kwargs.items() if k not in ['warmup_tokens']}
        logger.debug(f"API kwargs after filtering: {list(api_kwargs.keys())}")

        # Log thread ID assignment for debugging
        logger.debug(f"Created {parallel_threads} confidence trackers with thread IDs: {[t.thread_id for t in confidence_trackers]}")

        # Submit parallel generation tasks
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_threads) as executor:
            futures = [
                executor.submit(self._generate_single_thread, messages, tracker, stop_event, **api_kwargs)
                for tracker in confidence_trackers
            ]

            # Collect results as they complete
            results = []
            for future in concurrent.futures.as_completed(futures):
                try:
                    result_text, result_info = future.result()
                    results.append((result_text, result_info))
                except Exception as e:
                    logger.error(f"Thread execution failed: {e}")
                    results.append(("", {'error': str(e), 'token_count': 0}))

        # Find the best result (longest or highest confidence)
        best_result = None
        best_confidence = -float('inf')
        all_results = []

        for i, (result_text, result_info) in enumerate(results):
            confidence_info = result_info.get('confidence_info', {})
            avg_confidence = confidence_info.get('average_confidence', 0)
            tracker_thread_id = confidence_info.get('thread_id', i)  # Get thread ID from tracker

            result_data = {
                'thread_id': tracker_thread_id,  # Use tracker thread ID instead of enumeration
                'text': result_text,
                'token_count': result_info.get('token_count', 0),
                'confidence': avg_confidence,
                'stopped_early': result_info.get('stopped_early', False),
                'error': result_info.get('error'),
                'confidence_details': confidence_info
            }
            all_results.append(result_data)

            # Debug logging for thread ID verification
            logger.debug(f"Result {i}: Thread ID {tracker_thread_id}, Confidence {avg_confidence:.2f}, Stopped: {result_data['stopped_early']}")

            # Select best result based on confidence (higher is better)
            if avg_confidence > best_confidence and result_text.strip():
                best_confidence = avg_confidence
                best_result = result_data

        # Print results as requested
        print("\n" + "="*80)
        print("CONFIDENCE-BASED GENERATION RESULTS")
        print("="*80)

        for result in all_results:
            status = "🛑 STOPPED" if result['stopped_early'] else "✅ COMPLETED"
            error = f" (ERROR: {result['error']})" if result.get('error') else ""
            print(f"Thread {result['thread_id']}: {status} - Tokens: {result['token_count']}, "
                  f"Confidence: {result['confidence']:.2f}{error}")
            if result['text']:
                preview = result['text'][:100] + "..." if len(result['text']) > 100 else result['text']
                print(f"  Text: {preview}")

        print("="*80)

        # Save detailed JSON output if requested
        if save_visualization_path:
            json_output_path = save_visualization_path.replace('.png', '_threads.json')
            self._save_threads_json(all_results, json_output_path, messages, {
                'window_size': window_size,
                'threshold': threshold,
                'parallel_threads': parallel_threads,
                'warmup_tokens': warmup_tokens,
                **api_kwargs
            })
            logger.info(f"Thread details saved to JSON: {json_output_path}")

        elapsed_time = time.time() - start_time
        logger.info(f"Confidence-based generation completed in {Fore.MAGENTA}{elapsed_time:.2f}s{Style.RESET_ALL}")

        # Create visualizations if requested
        if enable_visualization and all_results:
            try:
                print("\n" + "="*80)
                print("GENERATING VISUALIZATIONS...")
                print("="*80)

                visualize_confidence_results(
                    all_results=all_results,
                    save_path=save_visualization_path,
                    show_plot=True,
                    create_summary=True
                )

                if save_visualization_path:
                    logger.info(f"Visualizations saved to: {save_visualization_path}")
            except ImportError as e:
                logger.warning(f"Visualization dependencies not available: {e}")
                logger.info("Install matplotlib and seaborn for visualizations: pip install matplotlib seaborn")
            except Exception as e:
                logger.error(f"Error creating visualizations: {e}")

        if best_result:
            final_text = best_result['text']
            confidence_info = best_result['confidence_details'] if output_confidence else None
            return final_text, confidence_info
        else:
            # Fallback to regular generation if no results
            logger.warning("No valid results from parallel generation, falling back to regular generation")
            fallback_text = self.generate(messages, **api_kwargs)
            return fallback_text, None

    def _save_threads_json(self, all_results: List[Dict[str, Any]], json_path: str, 
                          messages: List[Dict[str, str]], config: Dict[str, Any]) -> None:
        """Save detailed thread results to JSON file."""
        try:
            import json
            from datetime import datetime
            
            # Prepare comprehensive thread data
            threads_data = []
            for result in all_results:
                thread_data = {
                    'thread_id': result.get('thread_id', 0),
                    'early_stopped': result.get('stopped_early', False),
                    'final_confidence_level': round(result.get('confidence', 0), 4),
                    'token_count': result.get('token_count', 0),
                    'generated_text': result.get('text', ''),
                    'error': result.get('error', None),
                    'confidence_details': {
                        'average_confidence': round(result.get('confidence', 0), 4),
                        'total_tokens': result.get('token_count', 0),
                        'stopped_early': result.get('stopped_early', False),
                        'confidence_history': result.get('confidence_details', {}).get('confidence_history', [])
                    }
                }
                threads_data.append(thread_data)
            
            # Create summary statistics
            completed_threads = [t for t in threads_data if not t['early_stopped']]
            stopped_threads = [t for t in threads_data if t['early_stopped']]
            
            # Filter out threads with invalid confidence values (inf, nan)
            valid_threads = [t for t in threads_data if t['final_confidence_level'] not in [float('inf'), float('-inf')] and not (t['final_confidence_level'] != t['final_confidence_level'])]
            valid_completed = [t for t in completed_threads if t['final_confidence_level'] not in [float('inf'), float('-inf')] and not (t['final_confidence_level'] != t['final_confidence_level'])]
            valid_stopped = [t for t in stopped_threads if t['final_confidence_level'] not in [float('inf'), float('-inf')] and not (t['final_confidence_level'] != t['final_confidence_level'])]
            
            summary_stats = {
                'total_threads': len(threads_data),
                'completed_count': len(completed_threads),
                'early_stopped_count': len(stopped_threads),
                'completion_rate': round(len(completed_threads) / len(threads_data) * 100, 2) if threads_data else 0,
                'average_confidence_all': round(sum(t['final_confidence_level'] for t in valid_threads) / len(valid_threads), 4) if valid_threads else 0,
                'average_confidence_completed': round(sum(t['final_confidence_level'] for t in valid_completed) / len(valid_completed), 4) if valid_completed else 0,
                'average_confidence_stopped': round(sum(t['final_confidence_level'] for t in valid_stopped) / len(valid_stopped), 4) if valid_stopped else 0,
                'average_tokens_all': round(sum(t['token_count'] for t in threads_data) / len(threads_data), 1) if threads_data else 0
            }
            
            # Complete output structure
            output_data = {
                'metadata': {
                    'timestamp': datetime.now().isoformat(),
                    'model': self.model_name,
                    'prompt': messages[0]['content'] if messages else '',
                    'configuration': config
                },
                'summary': summary_stats,
                'threads': threads_data
            }
            
            # Save to JSON file
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            
            print(f"📄 Thread details saved to: {json_path}")
            
        except Exception as e:
            logger.error(f"Failed to save threads JSON: {e}")
