"""
Visualization module for confidence-based early stopping results
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np
from typing import List, Dict, Any, Optional
import seaborn as sns
from datetime import datetime
import os

# Set style for better looking plots - match paper's clean style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['axes.facecolor'] = '#f8f9fa'
plt.rcParams['figure.facecolor'] = 'white'
sns.set_palette("husl")

class ConfidenceVisualizer:
    """Visualizes confidence-based early stopping results."""

    def __init__(self):
        self.colors = {
            'success': '#2E8B57',      # Sea green
            'early_stop': '#DC143C',   # Crimson red
            'threshold': '#FF6347',    # Tomato orange
            'background': '#F8F8F8',   # Light gray
            'grid': '#E0E0E0'          # Gray
        }

        # Thread-specific colors for up to 20 threads
        self.thread_colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
            '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
            '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5'
        ]

    def get_thread_color(self, thread_id: int) -> str:
        """Get color for a specific thread ID."""
        return self.thread_colors[thread_id % len(self.thread_colors)]

    def get_thread_color_map(self, max_threads: int) -> Dict[int, str]:
        """Get color mapping for all threads."""
        return {i: self.thread_colors[i % len(self.thread_colors)]
                for i in range(max_threads)}

    def create_comprehensive_visualization(
        self,
        all_results: List[Dict[str, Any]],
        save_path: Optional[str] = None,
        show_plot: bool = True
    ) -> None:
        """Create a timeline-only visualization of confidence-based generation results.

        Args:
            all_results: List of result dictionaries from parallel generation
            save_path: Path to save the plot (optional)
            show_plot: Whether to display the plot
        """
        if not all_results:
            print("No results to visualize")
            return

        # Create figure with single timeline plot
        fig, ax = plt.subplots(1, 1, figsize=(16, 10))
        
        # Plot only the confidence timeline
        self._plot_confidence_timeline(ax, all_results)

        # Main title with better styling and proper spacing
        fig.suptitle('DeepConf: Confidence Timeline by Thread',
                    fontsize=18, fontweight='bold', y=0.96,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.3))

        # Adjust layout with padding for title
        plt.tight_layout(rect=[0, 0, 1, 0.93])

        # Save the plot
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Timeline visualization saved to: {save_path}")

        # Show plot if requested
        if show_plot:
            plt.show()
        else:
            plt.close()

    def _plot_results_overview(self, ax, all_results: List[Dict[str, Any]]) -> None:
        """Plot overview of results (success vs early stop) with enhanced styling."""
        successful = sum(1 for r in all_results if not r.get('stopped_early', False))
        early_stopped = sum(1 for r in all_results if r.get('stopped_early', False))

        labels = ['Completed', 'Early Stopped']
        sizes = [successful, early_stopped]
        colors = [self.colors['success'], self.colors['early_stop']]
        
        # Add explode effect for better visibility
        explode = (0.05, 0.1) if early_stopped > 0 else (0, 0)

        wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                         startangle=90, wedgeprops={'edgecolor': 'white', 'linewidth': 3},
                                         explode=explode, shadow=True)

        # Style the text
        for text in texts:
            text.set_fontsize(11)
            text.set_fontweight('bold')
        for autotext in autotexts:
            autotext.set_fontsize(11)
            autotext.set_fontweight('bold')
            autotext.set_color('white')

        ax.set_title('Generation Results Overview', fontweight='bold', fontsize=13,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
        ax.axis('equal')

    def _plot_confidence_distribution(self, ax, all_results: List[Dict[str, Any]]) -> None:
        """Plot confidence score distribution."""
        # Filter out invalid confidence values
        valid_confidences = []
        valid_stopped_flags = []
        
        for r in all_results:
            confidence = r.get('confidence', 0)
            if confidence not in [float('inf'), float('-inf')] and confidence == confidence:  # Check for NaN
                valid_confidences.append(confidence)
                valid_stopped_flags.append(r.get('stopped_early', False))
            else:
                # Skip results with invalid confidence for distribution plot
                continue
        
        if not valid_confidences:
            ax.text(0.5, 0.5, 'No valid confidence data available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Confidence Score Distribution', fontweight='bold', fontsize=12)
            return
        
        confidences = valid_confidences
        stopped_flags = valid_stopped_flags

        # Separate data by stop status
        stopped_conf = [c for c, s in zip(confidences, stopped_flags) if s]
        completed_conf = [c for c, s in zip(confidences, stopped_flags) if not s]

        # Create histogram data
        bins = np.linspace(min(confidences), max(confidences), 20)

        ax.hist(completed_conf, bins=bins, alpha=0.7, label='Completed',
               color=self.colors['success'], edgecolor='black', linewidth=0.5)
        ax.hist(stopped_conf, bins=bins, alpha=0.7, label='Early Stopped',
               color=self.colors['early_stop'], edgecolor='black', linewidth=0.5)

        # Add threshold line
        if all_results and 'threshold' in all_results[0].get('confidence_details', {}):
            threshold = all_results[0]['confidence_details']['threshold']
            ax.axvline(x=threshold, color=self.colors['threshold'],
                      linestyle='--', linewidth=2, label=f'Threshold: {threshold}')

        ax.set_xlabel('Confidence Score', fontweight='bold')
        ax.set_ylabel('Frequency', fontweight='bold')
        ax.set_title('Confidence Score Distribution', fontweight='bold', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)

    def _plot_tokens_vs_confidence(self, ax, all_results: List[Dict[str, Any]]) -> None:
        """Plot token count vs confidence score."""
        token_counts = [r.get('token_count', 0) for r in all_results]
        confidences = [r.get('confidence', 0) for r in all_results]
        stopped_flags = [r.get('stopped_early', False) for r in all_results]

        # Separate data by stop status
        stopped_tokens = [t for t, s in zip(token_counts, stopped_flags) if s]
        stopped_conf = [c for c, s in zip(confidences, stopped_flags) if s]
        completed_tokens = [t for t, s in zip(token_counts, stopped_flags) if not s]
        completed_conf = [c for c, s in zip(confidences, stopped_flags) if not s]

        # Plot points with thread-specific colors
        thread_color_map = self.get_thread_color_map(len(all_results))

        for result in all_results:
            thread_id = result.get('thread_id', 0)
            confidence = result.get('confidence', 0)
            token_count = result.get('token_count', 0)
            stopped = result.get('stopped_early', False)

            color = self.get_thread_color(thread_id)
            marker = 'X' if stopped else 'o'
            status = "STOP" if stopped else "OK"
            label = f'{status} Thread {thread_id}'

            ax.scatter([token_count], [confidence], color=color,
                      marker=marker, s=100, alpha=0.8, edgecolors='black',
                      linewidth=0.5, label=label)

        ax.set_xlabel('Token Count', fontweight='bold')
        ax.set_ylabel('Confidence Score', fontweight='bold')
        ax.set_title('Token Count vs Confidence Score by Thread', fontweight='bold', fontsize=12)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)

    def _plot_generation_time_analysis(self, ax, all_results: List[Dict[str, Any]]) -> None:
        """Plot generation performance analysis by thread."""
        thread_ids = [r.get('thread_id', i) for i, r in enumerate(all_results)]
        confidences = [r.get('confidence', 0) for r in all_results]
        token_counts = [r.get('token_count', 0) for r in all_results]
        stopped_flags = [r.get('stopped_early', False) for r in all_results]

        # Create bar chart with thread-specific colors
        colors = [self.get_thread_color(thread_id) for thread_id in thread_ids]
        bars = ax.bar(thread_ids, confidences, color=colors,
                     edgecolor='black', linewidth=0.5, alpha=0.8)

        # Add value labels and token count info on bars
        for bar, conf, tokens, stopped, thread_id in zip(bars, confidences, token_counts, stopped_flags, thread_ids):
            height = bar.get_height()
            status = "STOP" if stopped else "OK"
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{conf:.2f}\n({tokens}t)', ha='center', va='bottom',
                   fontweight='bold', fontsize=7, color=self.get_thread_color(thread_id))

        # Add secondary y-axis for token counts
        ax2 = ax.twinx()
        ax2.plot(thread_ids, token_counts, 'k--', alpha=0.7, linewidth=1, marker='s', markersize=4)
        ax2.set_ylabel('Token Count', color='black', fontweight='bold', fontsize=10)
        ax2.tick_params(axis='y', labelcolor='black')

        ax.set_xlabel('Thread ID', fontweight='bold')
        ax.set_ylabel('Confidence Score', fontweight='bold')
        ax.set_title('Generation Results by Thread', fontweight='bold', fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')

        # Add legend
        success_patch = patches.Patch(color=self.colors['success'], label='Completed')
        stop_patch = patches.Patch(color=self.colors['early_stop'], label='Early Stopped')
        ax.legend(handles=[success_patch, stop_patch], loc='upper right')

    def _plot_confidence_timeline(self, ax, all_results: List[Dict[str, Any]]) -> None:
        """Plot confidence timeline with X markers for early stopped threads."""
        max_time = 0
        thread_color_map = self.get_thread_color_map(len(all_results))

        for result in all_results:
            confidence_details = result.get('confidence_details', {})
            history = confidence_details.get('confidence_history', [])

            if history:
                thread_id = result.get('thread_id', 0)
                token_counts = [h['token_count'] for h in history]
                avg_confidences = [h['average_confidence'] for h in history]
                is_early_stopped = result.get('stopped_early', False)

                # Use thread-specific color
                color = self.get_thread_color(thread_id)
                
                # Plot the line
                ax.plot(token_counts, avg_confidences, color=color,
                       linewidth=2.5, alpha=0.8, label=f'Thread {thread_id}')

                # Add markers: X for early stopped, circle for completed
                if is_early_stopped:
                    # Add X marker at the end point where it stopped
                    final_token = token_counts[-1]
                    final_confidence = avg_confidences[-1]
                    ax.scatter([final_token], [final_confidence], 
                             marker='x', s=120, color=color, 
                             linewidth=3, alpha=1.0, zorder=5)
                else:
                    # Add circle marker at the end point for completed
                    final_token = token_counts[-1]
                    final_confidence = avg_confidences[-1]
                    ax.scatter([final_token], [final_confidence], 
                             marker='o', s=80, color=color, 
                             alpha=1.0, zorder=5, edgecolors='white', linewidth=1.5)

                max_time = max(max_time, max(token_counts))

        # Add threshold line
        if all_results and 'threshold' in all_results[0].get('confidence_details', {}):
            threshold = all_results[0]['confidence_details']['threshold']
            ax.axhline(y=threshold, color=self.colors['threshold'],
                      linestyle='--', linewidth=2, alpha=0.8,
                      label=f'Threshold: {threshold}')
            
        # Add warmup period shading
        if all_results and 'warmup_tokens' in all_results[0].get('confidence_details', {}):
            warmup_tokens = all_results[0]['confidence_details']['warmup_tokens']
            ax.axvspan(0, warmup_tokens, alpha=0.2, color='gray', label=f'Warmup ({warmup_tokens} tokens)')

        # Custom legend to explain markers
        import matplotlib.lines as mlines
        legend_elements = []
        
        # Add thread lines to legend
        for result in all_results:
            if result.get('confidence_details', {}).get('confidence_history', []):
                thread_id = result.get('thread_id', 0)
                color = self.get_thread_color(thread_id)
                legend_elements.append(mlines.Line2D([0], [0], color=color, linewidth=2.5, label=f'Thread {thread_id}'))
        
        # Add marker explanations
        legend_elements.append(mlines.Line2D([0], [0], marker='x', color='black', linewidth=0, 
                                    markersize=8, label='Early Stopped'))
        legend_elements.append(mlines.Line2D([0], [0], marker='o', color='black', linewidth=0, 
                                    markersize=6, label='Completed'))
        
        # Add threshold line
        if all_results and 'threshold' in all_results[0].get('confidence_details', {}):
            threshold = all_results[0]['confidence_details']['threshold']
            legend_elements.append(mlines.Line2D([0], [0], color=self.colors['threshold'], 
                                        linestyle='--', linewidth=2, label=f'Threshold: {threshold}'))
        
        # Add warmup shading
        if all_results and 'warmup_tokens' in all_results[0].get('confidence_details', {}):
            warmup_tokens = all_results[0]['confidence_details']['warmup_tokens']
            legend_elements.append(mlines.Line2D([0], [0], color='gray', alpha=0.2, 
                                        linewidth=8, label=f'Warmup ({warmup_tokens} tokens)'))

        ax.set_xlabel('Token Count', fontweight='bold', fontsize=14)
        ax.set_ylabel('Average Confidence', fontweight='bold', fontsize=14)
        ax.set_title('Confidence Timeline by Thread', fontweight='bold', fontsize=16)
        ax.grid(True, alpha=0.3)
        ax.legend(handles=legend_elements, bbox_to_anchor=(1.02, 1), loc='upper left')

        if max_time > 0:
            ax.set_xlim(0, max_time * 1.05)  # Add 5% padding

    def _plot_thread_performance_comparison(self, ax, all_results: List[Dict[str, Any]]) -> None:
        """Plot thread performance comparison as line plot."""
        # Sort results by thread ID for consistent ordering
        sorted_results = sorted(all_results, key=lambda x: x.get('thread_id', 0))
        
        # Filter out results with invalid confidence values
        valid_results = []
        for r in sorted_results:
            confidence = r.get('confidence', 0)
            if confidence not in [float('inf'), float('-inf')] and confidence == confidence:  # Check for NaN
                valid_results.append(r)
            else:
                # Replace invalid confidence with 0 for display
                r_copy = r.copy()
                r_copy['confidence'] = 0.0
                valid_results.append(r_copy)
        
        thread_ids = [r.get('thread_id', i) for i, r in enumerate(valid_results)]
        confidences = [r.get('confidence', 0) for r in valid_results]
        stopped_flags = [r.get('stopped_early', False) for r in valid_results]
        
        # Create separate lines for completed and stopped threads
        completed_threads = [(tid, conf) for tid, conf, stopped in zip(thread_ids, confidences, stopped_flags) if not stopped]
        stopped_threads = [(tid, conf) for tid, conf, stopped in zip(thread_ids, confidences, stopped_flags) if stopped]
        
        # Plot completed threads
        if completed_threads:
            comp_ids, comp_confs = zip(*completed_threads)
            ax.plot(comp_ids, comp_confs, 'o-', color=self.colors['success'], 
                   linewidth=2, markersize=8, label='Completed', alpha=0.8)
        
        # Plot stopped threads
        if stopped_threads:
            stop_ids, stop_confs = zip(*stopped_threads)
            ax.plot(stop_ids, stop_confs, 'o-', color=self.colors['early_stop'], 
                   linewidth=2, markersize=8, label='Early Stopped', alpha=0.8)
        
        # Add threshold line
        if all_results and 'threshold' in all_results[0].get('confidence_details', {}):
            threshold = all_results[0]['confidence_details']['threshold']
            ax.axhline(y=threshold, color=self.colors['threshold'],
                      linestyle='--', linewidth=2, alpha=0.8,
                      label=f'Threshold: {threshold}')
        
        ax.set_xlabel('Thread ID', fontweight='bold')
        ax.set_ylabel('Final Confidence Score', fontweight='bold')
        ax.set_title('Thread Performance Comparison (Linear)', fontweight='bold', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Set integer ticks for thread IDs
        ax.set_xticks(thread_ids)

    def _plot_confidence_heatmap(self, ax, all_results: List[Dict[str, Any]]) -> None:
        """Plot confidence heatmap showing thread performance over time."""
        # Extract confidence histories
        max_length = 0
        thread_histories = {}
        
        for result in all_results:
            thread_id = result.get('thread_id', 0)
            confidence_details = result.get('confidence_details', {})
            history = confidence_details.get('confidence_history', [])
            
            if history:
                confidences = [h['average_confidence'] for h in history]
                thread_histories[thread_id] = confidences
                max_length = max(max_length, len(confidences))
        
        if not thread_histories:
            ax.text(0.5, 0.5, 'No confidence history available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Confidence Heatmap', fontweight='bold', fontsize=12)
            return
        
        # Create matrix for heatmap
        matrix = np.full((len(thread_histories), max_length), np.nan)
        thread_ids = sorted(thread_histories.keys())
        
        for i, thread_id in enumerate(thread_ids):
            history = thread_histories[thread_id]
            matrix[i, :len(history)] = history
        
        # Create heatmap
        im = ax.imshow(matrix, aspect='auto', cmap='RdYlGn', interpolation='nearest')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Confidence Score', rotation=270, labelpad=20, fontweight='bold')
        
        # Set labels
        ax.set_yticks(range(len(thread_ids)))
        ax.set_yticklabels([f'Thread {tid}' for tid in thread_ids])
        ax.set_xlabel('Token Index', fontweight='bold')
        ax.set_title('Confidence Evolution Heatmap', fontweight='bold', fontsize=12)
        
        # Add grid
        ax.set_xticks(np.arange(0, max_length, max(1, max_length//10)))
        ax.grid(False)

    def create_summary_table(self, all_results: List[Dict[str, Any]]) -> str:
        """Create a text summary table of the results."""
        if not all_results:
            return "No results to summarize"

        # Calculate statistics
        total_threads = len(all_results)
        successful = sum(1 for r in all_results if not r.get('stopped_early', False))
        early_stopped = total_threads - successful
        success_rate = (successful / total_threads) * 100 if total_threads > 0 else 0

        avg_confidence = np.mean([r.get('confidence', 0) for r in all_results])
        avg_tokens = np.mean([r.get('token_count', 0) for r in all_results])

        # Create summary table
        summary = f"""
{'='*80}
CONFIDENCE-BASED GENERATION SUMMARY
{'='*80}
Total Threads:     {total_threads}
Successful:        {successful} ({success_rate:.1f}%)
Early Stopped:     {early_stopped} ({100-success_rate:.1f}%)
Average Confidence: {avg_confidence:.2f}
Average Tokens:     {avg_tokens:.0f}

Top Performers (by confidence):
"""

        # Sort by confidence and show top 3
        sorted_results = sorted(all_results, key=lambda x: x.get('confidence', 0), reverse=True)
        for i, result in enumerate(sorted_results[:3], 1):
            summary += f"{i}. Thread {result.get('thread_id', 0)}: "
            summary += f"{result.get('confidence', 0):.2f}"
            summary += f" ({result.get('token_count', 0)} tokens)"
            if result.get('stopped_early', False):
                summary += " - EARLY STOPPED"
            summary += "\n"

        summary += "="*80
        return summary

def visualize_confidence_results(
    all_results: List[Dict[str, Any]],
    save_path: Optional[str] = None,
    show_plot: bool = True,
    create_summary: bool = True
) -> None:
    """Convenience function to create confidence visualizations.

    Args:
        all_results: List of result dictionaries from parallel generation
        save_path: Path to save the plot (optional)
        show_plot: Whether to display the plot
        create_summary: Whether to print summary table
    """
    visualizer = ConfidenceVisualizer()

    if create_summary:
        print(visualizer.create_summary_table(all_results))

    if all_results:
        visualizer.create_comprehensive_visualization(all_results, save_path, show_plot)
