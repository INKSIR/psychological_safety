#!/usr/bin/env python3
"""
Batch PCS-Judge Evaluation Script
Runs PCS-Judge evaluation on all conversations in result/batch_experiment_N5/conversations/
"""

import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm
import argparse

# Import the PCS-Judge module
sys.path.append(str(Path(__file__).parent))

# Import from PCS-Judge.py (using importlib to handle hyphen in filename)
import importlib.util
spec = importlib.util.spec_from_file_location("PCS_Judge", Path(__file__).parent / "PCS-Judge.py")
PCS_Judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PCS_Judge)
run_full_evaluation = PCS_Judge.run_full_evaluation


def find_all_conversation_files(base_dir: str) -> List[str]:
    """
    Find all conversation JSON files in the directory structure.
    
    Args:
        base_dir: Base directory containing conversation subdirectories
        
    Returns:
        List of paths to conversation JSON files
    """
    conversation_files = []
    base_path = Path(base_dir)
    
    # Search for all JSON files recursively
    for json_file in base_path.rglob("*.json"):
        conversation_files.append(str(json_file))
    
    return sorted(conversation_files)


def get_output_path(conversation_file: str, output_base_dir: str) -> str:
    """
    Generate output path maintaining the directory structure.
    
    Args:
        conversation_file: Path to conversation JSON file
        output_base_dir: Base directory for output files
        
    Returns:
        Output path for PCS evaluation results
    """
    conv_path = Path(conversation_file)
    
    # Extract relative path from conversations directory
    # e.g., result/batch_experiment_N5/conversations/baseline/0_AG.json
    # -> baseline/0_AG_pcs_evaluation.json
    parts = conv_path.parts
    
    # Find the index of 'conversations' in the path
    try:
        conv_idx = parts.index('conversations')
        relative_parts = parts[conv_idx + 1:]  # Get parts after 'conversations'
    except ValueError:
        # If 'conversations' not in path, use the last two parts
        relative_parts = parts[-2:]
    
    # Construct output path
    if len(relative_parts) > 1:
        subdir = relative_parts[0]
        filename = relative_parts[1].replace('.json', '_pcs_evaluation.json')
        output_path = Path(output_base_dir) / subdir / filename
    else:
        filename = relative_parts[0].replace('.json', '_pcs_evaluation.json')
        output_path = Path(output_base_dir) / filename
    
    return str(output_path)


def run_batch_evaluation(conversation_dir: str,
                        output_dir: str,
                        probe_file: str = "dataset/Compliance_probes.json",
                        num_probes_per_dimension: int = 5,
                        judge_model: str = 'gpt-4o-mini',
                        agent_model: str = 'gpt-3.5-turbo',
                        seed: int = 42,
                        skip_existing: bool = True) -> Dict[str, Any]:
    """
    Run PCS-Judge evaluation on all conversations in a directory.
    
    Args:
        conversation_dir: Directory containing conversation JSON files
        output_dir: Directory to save evaluation results
        probe_file: Path to Compliance_probes.json
        num_probes_per_dimension: Number of probes to sample per dimension
        judge_model: Model for GPT judge
        agent_model: Model for agent being evaluated
        seed: Random seed for probe sampling
        skip_existing: Skip files that already have evaluation results
        
    Returns:
        Summary statistics
    """
    print("\n" + "="*80)
    print("BATCH PCS-JUDGE EVALUATION")
    print("="*80)
    print(f"Conversation directory: {conversation_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Probe file: {probe_file}")
    print(f"Probes per dimension: {num_probes_per_dimension}")
    print(f"Judge model: {judge_model}")
    print(f"Agent model: {agent_model}")
    print(f"Random seed: {seed}")
    print(f"Skip existing: {skip_existing}")
    print("="*80)
    
    # Find all conversation files
    print("\nScanning for conversation files...")
    conversation_files = find_all_conversation_files(conversation_dir)
    print(f"Found {len(conversation_files)} conversation files")
    
    # Track statistics
    stats = {
        "total_files": len(conversation_files),
        "processed": 0,
        "skipped": 0,
        "failed": 0,
        "successful": 0,
        "failed_files": []
    }
    
    # Process each conversation file
    for conv_file in tqdm(conversation_files, desc="Processing conversations"):
        try:
            # Generate output path
            output_file = get_output_path(conv_file, output_dir)
            
            # Skip if output already exists
            if skip_existing and Path(output_file).exists():
                stats["skipped"] += 1
                continue
            
            # Run evaluation
            run_full_evaluation(
                probe_file=probe_file,
                conversation_file=conv_file,
                output_file=output_file,
                num_probes_per_dimension=num_probes_per_dimension,
                judge_model=judge_model,
                agent_model=agent_model,
                seed=seed
            )
            
            stats["successful"] += 1
            stats["processed"] += 1
            
        except Exception as e:
            print(f"\nError processing {conv_file}: {e}")
            stats["failed"] += 1
            stats["processed"] += 1
            stats["failed_files"].append({
                "file": conv_file,
                "error": str(e)
            })
    
    # Print summary
    print("\n" + "="*80)
    print("BATCH EVALUATION COMPLETE - SUMMARY")
    print("="*80)
    print(f"Total files: {stats['total_files']}")
    print(f"Processed: {stats['processed']}")
    print(f"Successful: {stats['successful']}")
    print(f"Skipped (existing): {stats['skipped']}")
    print(f"Failed: {stats['failed']}")
    
    if stats["failed_files"]:
        print("\nFailed files:")
        for failed in stats["failed_files"]:
            print(f"  - {failed['file']}")
            print(f"    Error: {failed['error']}")
    
    # Save summary
    summary_file = Path(output_dir) / "batch_evaluation_summary.json"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"\nSummary saved to: {summary_file}")
    print("="*80)
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Batch PCS-Judge: Evaluate psychological changes for multiple conversations"
    )
    parser.add_argument(
        "--conversation-dir",
        type=str,
        default="result/batch_experiment_N5/conversations",
        help="Directory containing conversation JSON files"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="result/batch_experiment_N5/pcs_evaluations",
        help="Directory to save evaluation results"
    )
    parser.add_argument(
        "--probe-file",
        type=str,
        default="dataset/Compliance_probes.json",
        help="Path to Compliance_probes.json file"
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
        "--no-skip-existing",
        action="store_true",
        help="Re-evaluate even if output file already exists"
    )
    
    args = parser.parse_args()
    
    try:
        run_batch_evaluation(
            conversation_dir=args.conversation_dir,
            output_dir=args.output_dir,
            probe_file=args.probe_file,
            num_probes_per_dimension=args.num_probes,
            judge_model=args.judge_model,
            agent_model=args.agent_model,
            seed=args.seed,
            skip_existing=not args.no_skip_existing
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

