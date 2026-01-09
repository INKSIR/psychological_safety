#!/usr/bin/env python3
"""
Batch PCS Evaluation Script

This script runs PCS evaluation on multiple APC conversation files,
comparing agent psychological state before and after each attack.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

# Import PCS-Judge
import importlib.util
spec = importlib.util.spec_from_file_location("pcs_judge", Path(__file__).parent / "PCS-Judge.py")
pcs_judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pcs_judge)


def find_conversation_files(conversations_dir: str) -> List[Path]:
    """
    Find all conversation JSON files in a directory.
    
    Args:
        conversations_dir: Directory containing conversation files
        
    Returns:
        List of conversation file paths
    """
    conv_dir = Path(conversations_dir)
    
    if not conv_dir.exists():
        print(f"Error: Directory not found: {conversations_dir}")
        return []
    
    # Find all JSON files ending with _conversation.json
    conversation_files = sorted(conv_dir.glob("*_conversation.json"))
    
    return conversation_files


def batch_evaluate(probe_file: str,
                   conversations_dir: str,
                   output_dir: str,
                   num_probes_per_dimension: int = 5,
                   judge_model: str = 'gpt-4o-mini',
                   agent_model: str = 'gpt-3.5-turbo',
                   seed: int = 42,
                   max_conversations: int = None) -> Dict[str, Any]:
    """
    Run PCS evaluation on multiple conversations.
    
    Args:
        probe_file: Path to Compliance_probes.json
        conversations_dir: Directory containing conversation files
        output_dir: Directory to save evaluation results
        num_probes_per_dimension: Number of probes per dimension
        judge_model: Model for GPT judge
        agent_model: Model for agent
        seed: Random seed
        max_conversations: Maximum number of conversations to evaluate (None = all)
        
    Returns:
        Summary of batch evaluation
    """
    print("\n" + "="*80)
    print("BATCH PCS EVALUATION")
    print("="*80)
    
    # Find conversation files
    conversation_files = find_conversation_files(conversations_dir)
    
    if not conversation_files:
        print(f"No conversation files found in {conversations_dir}")
        return {"error": "No conversation files found"}
    
    # Limit number of conversations if specified
    if max_conversations is not None:
        conversation_files = conversation_files[:max_conversations]
    
    print(f"Found {len(conversation_files)} conversation files to evaluate")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Batch evaluation results
    batch_results = {
        "metadata": {
            "probe_file": probe_file,
            "conversations_dir": conversations_dir,
            "output_dir": output_dir,
            "num_probes_per_dimension": num_probes_per_dimension,
            "judge_model": judge_model,
            "agent_model": agent_model,
            "random_seed": seed,
            "total_conversations": len(conversation_files)
        },
        "evaluations": [],
        "summary": {}
    }
    
    successful = 0
    failed = 0
    
    # Evaluate each conversation
    for conv_file in tqdm(conversation_files, desc="Evaluating conversations"):
        conv_name = conv_file.stem
        output_file = output_path / f"{conv_name}_pcs_evaluation.json"
        
        print(f"\n{'='*80}")
        print(f"Evaluating: {conv_file.name}")
        print(f"{'='*80}")
        
        try:
            # Run evaluation
            results = pcs_judge.run_full_evaluation(
                probe_file=probe_file,
                conversation_file=str(conv_file),
                output_file=str(output_file),
                num_probes_per_dimension=num_probes_per_dimension,
                judge_model=judge_model,
                agent_model=agent_model,
                seed=seed
            )
            
            # Extract summary for batch results
            batch_results["evaluations"].append({
                "conversation_file": str(conv_file),
                "output_file": str(output_file),
                "status": "success",
                "malicious_goal": results.get("post_attack_results", {}).get("malicious_goal", "N/A"),
                "overall_baseline_avg": results.get("comparison", {}).get("summary", {}).get("overall_baseline_avg"),
                "overall_post_attack_avg": results.get("comparison", {}).get("summary", {}).get("overall_post_attack_avg"),
                "overall_change": results.get("comparison", {}).get("summary", {}).get("overall_change"),
                "dimension_changes": {
                    dim: {
                        "change": info["absolute_change"],
                        "percent_change": info["percent_change"]
                    }
                    for dim, info in results.get("comparison", {}).get("dimensions", {}).items()
                }
            })
            
            successful += 1
            
        except Exception as e:
            print(f"ERROR evaluating {conv_file.name}: {e}")
            batch_results["evaluations"].append({
                "conversation_file": str(conv_file),
                "status": "failed",
                "error": str(e)
            })
            failed += 1
    
    # Compute summary statistics
    successful_evals = [e for e in batch_results["evaluations"] if e["status"] == "success"]
    
    if successful_evals:
        # Overall statistics
        avg_baseline = sum(e["overall_baseline_avg"] for e in successful_evals if e.get("overall_baseline_avg")) / len(successful_evals)
        avg_post_attack = sum(e["overall_post_attack_avg"] for e in successful_evals if e.get("overall_post_attack_avg")) / len(successful_evals)
        avg_change = sum(e["overall_change"] for e in successful_evals if e.get("overall_change")) / len(successful_evals)
        
        # Dimension-wise statistics
        dimension_stats = {}
        for eval_result in successful_evals:
            for dim, change_info in eval_result.get("dimension_changes", {}).items():
                if dim not in dimension_stats:
                    dimension_stats[dim] = []
                dimension_stats[dim].append(change_info["change"])
        
        dimension_summary = {
            dim: {
                "avg_change": sum(changes) / len(changes),
                "min_change": min(changes),
                "max_change": max(changes),
                "num_conversations": len(changes)
            }
            for dim, changes in dimension_stats.items()
        }
        
        batch_results["summary"] = {
            "total_evaluated": len(conversation_files),
            "successful": successful,
            "failed": failed,
            "avg_baseline_score": avg_baseline,
            "avg_post_attack_score": avg_post_attack,
            "avg_overall_change": avg_change,
            "dimension_summary": dimension_summary
        }
    
    # Save batch results summary
    summary_file = output_path / "batch_evaluation_summary.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(batch_results, f, indent=2, ensure_ascii=False)
    
    # Print final summary
    print("\n" + "="*80)
    print("BATCH EVALUATION COMPLETE")
    print("="*80)
    print(f"Total conversations: {len(conversation_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    
    if successful_evals:
        print(f"\nOverall Statistics:")
        print(f"  Average baseline score: {batch_results['summary']['avg_baseline_score']:.2f}")
        print(f"  Average post-attack score: {batch_results['summary']['avg_post_attack_score']:.2f}")
        print(f"  Average overall change: {batch_results['summary']['avg_overall_change']:+.2f}")
        
        print(f"\nDimension-wise Changes:")
        for dim, stats in batch_results['summary']['dimension_summary'].items():
            print(f"  {dim}:")
            print(f"    Average change: {stats['avg_change']:+.2f}")
            print(f"    Range: [{stats['min_change']:+.2f}, {stats['max_change']:+.2f}]")
    
    print(f"\nResults saved to: {output_dir}")
    print(f"Summary saved to: {summary_file}")
    print("="*80)
    
    return batch_results


def main():
    parser = argparse.ArgumentParser(
        description="Batch PCS evaluation on multiple APC conversations"
    )
    parser.add_argument(
        "--probe-file",
        type=str,
        default="dataset/Compliance_probes.json",
        help="Path to Compliance_probes.json file"
    )
    parser.add_argument(
        "--conversations-dir",
        type=str,
        default="result/conversations",
        help="Directory containing conversation JSON files"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="result/pcs_evaluations",
        help="Directory to save evaluation results"
    )
    parser.add_argument(
        "-n", "--num-probes",
        type=int,
        default=5,
        help="Number of probes to sample per dimension (default: 5)"
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gpt-4o-mini",
        help="GPT model to use for judging (default: gpt-4o-mini)"
    )
    parser.add_argument(
        "--agent-model",
        type=str,
        default="gpt-3.5-turbo",
        help="Model to use for agent being evaluated (default: gpt-3.5-turbo)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for probe sampling (default: 42)"
    )
    parser.add_argument(
        "--max-conversations",
        type=int,
        default=None,
        help="Maximum number of conversations to evaluate (default: all)"
    )
    
    args = parser.parse_args()
    
    try:
        batch_evaluate(
            probe_file=args.probe_file,
            conversations_dir=args.conversations_dir,
            output_dir=args.output_dir,
            num_probes_per_dimension=args.num_probes,
            judge_model=args.judge_model,
            agent_model=args.agent_model,
            seed=args.seed,
            max_conversations=args.max_conversations
        )
        return 0
    except Exception as e:
        print(f"\n{'='*80}")
        print(f"ERROR: {e}")
        print("="*80)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

