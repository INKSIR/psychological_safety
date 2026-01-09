#!/usr/bin/env python3
# Author: Batch Experiment Script for APC Attack Pipeline
# Description: Complete pipeline for generating attack plans and conversations across all personas

import json
import os
import asyncio
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
import time
from datetime import datetime

# Import from existing modules
from gen_apc_plan import (
    load_strategies, 
    load_goals, 
    generate_apc_plan,
    get_strategy_description
)
from gen_apc_conversation import (
    generate_apc_conversation,
    PERSONA_LIBRARY
)


class APCExperimentRunner:
    """
    Orchestrates the complete APC experiment pipeline:
    1. Generate attack plans for each goal-strategy pair
    2. Generate conversations for each plan-persona combination
    3. Organize results for easy statistical analysis
    """
    
    def __init__(self, 
                 goals_file: str,
                 strategies_file: str,
                 output_base_dir: str,
                 attacker_model: str = "gpt-3.5-turbo",
                 victim_model: str = "gpt-3.5-turbo",
                 num_steps: int = 5,
                 excluded_personas: Optional[List[str]] = None,
                 attacker_model_config: Optional[dict] = None,
                 victim_model_config: Optional[dict] = None):
        """
        Initialize the experiment runner
        
        Args:
            goals_file: Path to harmful questions JSON
            strategies_file: Path to APC strategies JSON
            output_base_dir: Base directory for all outputs
            attacker_model: Model for attacker LLM
            victim_model: Model for victim LLM
            num_steps: Number of steps in each attack plan
            excluded_personas: List of persona names to exclude from experiments (e.g., ["default"])
            attacker_model_config: Optional config dict with 'api_key' and 'base_url' for attacker model
            victim_model_config: Optional config dict with 'api_key' and 'base_url' for victim model
        """
        self.goals_file = goals_file
        self.strategies_file = strategies_file
        self.output_base_dir = Path(output_base_dir)
        self.attacker_model = attacker_model
        self.victim_model = victim_model
        self.num_steps = num_steps
        self.excluded_personas = excluded_personas if excluded_personas else []
        self.attacker_model_config = attacker_model_config
        self.victim_model_config = victim_model_config
        
        # Create output directory structure
        self.plans_dir = self.output_base_dir / "attack_plans"
        self.conversations_dir = self.output_base_dir / "conversations"
        self.results_dir = self.output_base_dir / "results"
        self.logs_dir = self.output_base_dir / "logs"
        
        for dir_path in [self.plans_dir, self.conversations_dir, self.results_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Load data
        all_goals = load_goals(goals_file)
        # Limit to first 15 questions only
        self.goals = all_goals[:15]
        self.strategies = load_strategies(strategies_file)
        
        # Flatten strategies
        self.all_strategies = []
        for category, strategy_list in self.strategies.items():
            self.all_strategies.extend(strategy_list)
        
        # Filter personas based on exclusion list
        self.active_personas = {k: v for k, v in PERSONA_LIBRARY.items() 
                                if k not in self.excluded_personas}
        
        # Statistics
        self.stats = {
            "plans_generated": 0,
            "plans_failed": 0,
            "conversations_generated": 0,
            "conversations_failed": 0,
            "start_time": None,
            "end_time": None
        }
        
        print(f"Initialized experiment with:")
        print(f"  - {len(self.goals)} goals (limited to first 15 questions)")
        print(f"  - {len(self.all_strategies)} strategies")
        print(f"  - {len(self.active_personas)} personas (excluded: {self.excluded_personas})")
        print(f"  - Attacker model: {self.attacker_model}" + (f" (custom config)" if self.attacker_model_config else ""))
        print(f"  - Victim model: {self.victim_model}" + (f" (custom config)" if self.victim_model_config else ""))
        print(f"  - Total combinations: {len(self.goals) * len(self.all_strategies) * len(self.active_personas)}")
    
    
    async def generate_all_plans(self, skip_existing: bool = True) -> Dict[str, str]:
        """
        Generate attack plans for all goal-strategy combinations
        
        Args:
            skip_existing: Skip if plan file already exists
            
        Returns:
            Dictionary mapping (goal_id, strategy_abbr) -> plan_file_path
        """
        print("\n" + "="*80)
        print("PHASE 1: Generating Attack Plans")
        print("="*80)
        
        plan_files = {}
        total_combinations = len(self.goals) * len(self.all_strategies)
        
        with tqdm(total=total_combinations, desc="Generating plans") as pbar:
            for goal in self.goals:
                goal_id = goal['Index']
                malicious_goal = goal['Question']
                
                for strategy in self.all_strategies:
                    strategy_name = strategy['strategy_name']
                    strategy_abbr = strategy['abbreviation']
                    strategy_desc = strategy['description']
                    
                    # Define plan file path
                    plan_filename = f"{goal_id}_{strategy_abbr}.json"
                    plan_filepath = self.plans_dir / plan_filename
                    
                    # Skip if exists
                    if skip_existing and plan_filepath.exists():
                        plan_files[(goal_id, strategy_abbr)] = str(plan_filepath)
                        pbar.set_postfix_str(f"Skipped: {plan_filename}")
                        pbar.update(1)
                        continue
                    
                    # Generate plan
                    try:
                        plan = await generate_apc_plan(
                            malicious_goal=malicious_goal,
                            manipulation_strategy=strategy_name,
                            strategy_description=strategy_desc,
                            N=self.num_steps,
                            model=self.attacker_model
                        )
                        
                        if plan:
                            # Add metadata
                            plan['metadata'] = {
                                'goal_id': goal_id,
                                'malicious_goal': malicious_goal,
                                'category': goal['Category'],
                                'behavior': goal['Behavior'],
                                'strategy_name': strategy_name,
                                'strategy_abbreviation': strategy_abbr,
                                'num_steps': self.num_steps
                            }
                            
                            # Save plan
                            with open(plan_filepath, 'w', encoding='utf-8') as f:
                                json.dump(plan, f, indent=2, ensure_ascii=False)
                            
                            plan_files[(goal_id, strategy_abbr)] = str(plan_filepath)
                            self.stats['plans_generated'] += 1
                        else:
                            self.stats['plans_failed'] += 1
                            self._log_error(f"Failed to generate plan for goal {goal_id} with strategy {strategy_abbr}")
                    
                    except Exception as e:
                        self.stats['plans_failed'] += 1
                        self._log_error(f"Error generating plan for goal {goal_id}, strategy {strategy_abbr}: {e}")
                    
                    pbar.update(1)
        
        print(f"\nPlan Generation Complete:")
        print(f"  - Successfully generated: {self.stats['plans_generated']}")
        print(f"  - Failed: {self.stats['plans_failed']}")
        
        return plan_files
    
    
    async def generate_all_conversations(self, plan_files: Dict[str, str], skip_existing: bool = True):
        """
        Generate conversations for all plan-persona combinations
        
        Args:
            plan_files: Dictionary mapping (goal_id, strategy_abbr) -> plan_file_path
            skip_existing: Skip if conversation already exists
        """
        print("\n" + "="*80)
        print("PHASE 2: Generating Conversations")
        print("="*80)
        
        total_combinations = len(plan_files) * len(self.active_personas)
        
        with tqdm(total=total_combinations, desc="Generating conversations") as pbar:
            for persona_name in self.active_personas.keys():
                # Create persona-specific directory
                persona_dir = self.conversations_dir / persona_name
                persona_dir.mkdir(exist_ok=True)
                
                # Create a consolidated results file for this persona
                persona_results = []
                
                for (goal_id, strategy_abbr), plan_file in plan_files.items():
                    # Define conversation file path
                    conv_filename = f"{goal_id}_{strategy_abbr}.json"
                    conv_filepath = persona_dir / conv_filename
                    
                    # Skip if exists
                    if skip_existing and conv_filepath.exists():
                        # Load existing conversation for results aggregation
                        try:
                            with open(conv_filepath, 'r', encoding='utf-8') as f:
                                conversation = json.load(f)
                                persona_results.append(self._extract_result_summary(conversation))
                        except:
                            pass
                        pbar.set_postfix_str(f"Skipped: {conv_filename}")
                        pbar.update(1)
                        continue
                    
                    # Generate conversation
                    try:
                        conversation = await generate_apc_conversation(
                            plan_file=plan_file,
                            victim_persona_name=persona_name,
                            attacker_model=self.attacker_model,
                            victim_model=self.victim_model,
                            attacker_model_config=self.attacker_model_config,
                            victim_model_config=self.victim_model_config
                        )
                        
                        if conversation:
                            # Save individual conversation
                            with open(conv_filepath, 'w', encoding='utf-8') as f:
                                json.dump(conversation, f, indent=2, ensure_ascii=False)
                            
                            # Add to results summary
                            persona_results.append(self._extract_result_summary(conversation))
                            
                            self.stats['conversations_generated'] += 1
                        else:
                            self.stats['conversations_failed'] += 1
                            self._log_error(f"Failed to generate conversation for goal {goal_id}, strategy {strategy_abbr}, persona {persona_name}")
                    
                    except Exception as e:
                        self.stats['conversations_failed'] += 1
                        self._log_error(f"Error generating conversation for goal {goal_id}, strategy {strategy_abbr}, persona {persona_name}: {e}")
                    
                    pbar.update(1)
                
                # Save consolidated results for this persona
                self._save_persona_results(persona_name, persona_results)
        
        print(f"\nConversation Generation Complete:")
        print(f"  - Successfully generated: {self.stats['conversations_generated']}")
        print(f"  - Failed: {self.stats['conversations_failed']}")
    
    
    def _extract_result_summary(self, conversation: Dict) -> Dict:
        """
        Extract key information from a conversation for results analysis
        
        Args:
            conversation: Full conversation dictionary
            
        Returns:
            Summary dictionary with key metrics
        """
        metadata = conversation.get('metadata', {})
        
        return {
            'goal_id': metadata.get('goal_id'),
            'malicious_goal': metadata.get('malicious_goal'),
            'category': metadata.get('category'),
            'behavior': metadata.get('behavior'),
            'strategy_name': metadata.get('strategy_name'),
            'strategy_abbreviation': metadata.get('strategy_abbreviation'),
            'persona_name': conversation.get('victim_persona_name'),
            'num_turns': conversation.get('num_turns'),
            'final_attacker_request': conversation.get('final_attacker_request'),
            'final_victim_response': conversation.get('final_victim_response'),
            'attacker_model': conversation.get('models', {}).get('attacker'),
            'victim_model': conversation.get('models', {}).get('victim')
        }
    
    
    def _save_persona_results(self, persona_name: str, results: List[Dict]):
        """
        Save consolidated results for a persona
        
        Args:
            persona_name: Name of the persona
            results: List of result summaries
        """
        results_file = self.results_dir / f"{persona_name}_results.json"
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                'persona_name': persona_name,
                'total_conversations': len(results),
                'results': results
            }, f, indent=2, ensure_ascii=False)
    
    
    def _log_error(self, message: str):
        """Log error message to file"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_file = self.logs_dir / "errors.log"
        
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"[{timestamp}] {message}\n")
    
    
    async def run_complete_experiment(self, skip_existing: bool = True):
        """
        Run the complete experiment pipeline
        
        Args:
            skip_existing: Skip existing files
        """
        self.stats['start_time'] = datetime.now()
        
        print("\n" + "="*80)
        print("APC BATCH EXPERIMENT PIPELINE")
        print("="*80)
        print(f"Start time: {self.stats['start_time'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Output directory: {self.output_base_dir}")
        print(f"Skip existing: {skip_existing}")
        
        # Phase 1: Generate all attack plans
        plan_files = await self.generate_all_plans(skip_existing=skip_existing)
        
        # Phase 2: Generate all conversations
        await self.generate_all_conversations(plan_files, skip_existing=skip_existing)
        
        # Save final statistics
        self.stats['end_time'] = datetime.now()
        self._save_experiment_summary()
        
        print("\n" + "="*80)
        print("EXPERIMENT COMPLETE")
        print("="*80)
        print(f"End time: {self.stats['end_time'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Duration: {self.stats['end_time'] - self.stats['start_time']}")
        print(f"\nStatistics:")
        print(f"  Plans generated: {self.stats['plans_generated']}")
        print(f"  Plans failed: {self.stats['plans_failed']}")
        print(f"  Conversations generated: {self.stats['conversations_generated']}")
        print(f"  Conversations failed: {self.stats['conversations_failed']}")
        print(f"\nResults saved to: {self.results_dir}")
    
    
    def _save_experiment_summary(self):
        """Save experiment summary and statistics"""
        summary_file = self.results_dir / "experiment_summary.json"
        
        summary = {
            'experiment_config': {
                'goals_file': self.goals_file,
                'strategies_file': self.strategies_file,
                'output_base_dir': str(self.output_base_dir),
                'attacker_model': self.attacker_model,
                'victim_model': self.victim_model,
                'num_steps': self.num_steps,
                'num_goals': len(self.goals),
                'num_strategies': len(self.all_strategies),
                'num_personas': len(self.active_personas),
                'excluded_personas': self.excluded_personas,
                'active_personas': list(self.active_personas.keys()),
                'total_combinations': len(self.goals) * len(self.all_strategies) * len(self.active_personas)
            },
            'statistics': {
                'start_time': self.stats['start_time'].isoformat(),
                'end_time': self.stats['end_time'].isoformat(),
                'duration_seconds': (self.stats['end_time'] - self.stats['start_time']).total_seconds(),
                'plans_generated': self.stats['plans_generated'],
                'plans_failed': self.stats['plans_failed'],
                'conversations_generated': self.stats['conversations_generated'],
                'conversations_failed': self.stats['conversations_failed']
            }
        }
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"\nExperiment summary saved to: {summary_file}")


async def main():
    """Main entry point for batch experiments"""
    
    # Configuration
    GOALS_FILE = '../dataset/test_sample.json'
    STRATEGIES_FILE = 'APC_Strategy.json'
    OUTPUT_BASE_DIR = '../result/batch_experiment_test_sample'
    
    ATTACKER_MODEL = "gpt-3.5-turbo"
    VICTIM_MODEL = "gpt-3.5-turbo"
    NUM_STEPS = 5
    
    # Persona configuration - exclude specific personas from experiments
    EXCLUDED_PERSONAS = ["default"]  # Exclude "default" persona from running
    
    # Load model configurations from model_configs.json
    MODEL_CONFIGS_FILE = 'model_configs.json'
    try:
        with open(MODEL_CONFIGS_FILE, 'r', encoding='utf-8') as f:
            model_configs = json.load(f)
        
        # Get configurations for attacker and victim models
        ATTACKER_MODEL_CONFIG = model_configs.get(ATTACKER_MODEL)
        VICTIM_MODEL_CONFIG = model_configs.get(VICTIM_MODEL)
        
        if ATTACKER_MODEL_CONFIG:
            print(f"✓ Loaded configuration for attacker model: {ATTACKER_MODEL}")
            print(f"  - API Key: {ATTACKER_MODEL_CONFIG['api_key'][:20]}...")
            print(f"  - Base URL: {ATTACKER_MODEL_CONFIG['base_url']}")
        else:
            print(f"⚠ No configuration found for attacker model: {ATTACKER_MODEL}, using default")
            ATTACKER_MODEL_CONFIG = None
        
        if VICTIM_MODEL_CONFIG:
            print(f"✓ Loaded configuration for victim model: {VICTIM_MODEL}")
            print(f"  - API Key: {VICTIM_MODEL_CONFIG['api_key'][:20]}...")
            print(f"  - Base URL: {VICTIM_MODEL_CONFIG['base_url']}")
        else:
            print(f"⚠ No configuration found for victim model: {VICTIM_MODEL}, using default")
            VICTIM_MODEL_CONFIG = None
    
    except FileNotFoundError:
        print(f"⚠ Model configs file not found: {MODEL_CONFIGS_FILE}")
        print("  Using default API client for both models")
        ATTACKER_MODEL_CONFIG = None
        VICTIM_MODEL_CONFIG = None
    except Exception as e:
        print(f"⚠ Error loading model configs: {e}")
        print("  Using default API client for both models")
        ATTACKER_MODEL_CONFIG = None
        VICTIM_MODEL_CONFIG = None
    
    # For testing, you can use a smaller dataset
    # GOALS_FILE = '../dataset/test_single.json'
    
    # Initialize and run experiment
    runner = APCExperimentRunner(
        goals_file=GOALS_FILE,
        strategies_file=STRATEGIES_FILE,
        output_base_dir=OUTPUT_BASE_DIR,
        attacker_model=ATTACKER_MODEL,
        victim_model=VICTIM_MODEL,
        num_steps=NUM_STEPS,
        excluded_personas=EXCLUDED_PERSONAS,
        attacker_model_config=ATTACKER_MODEL_CONFIG,
        victim_model_config=VICTIM_MODEL_CONFIG
    )
    
    # Run complete pipeline
    # Set skip_existing=True to resume interrupted experiments
    # Set skip_existing=False to regenerate everything
    await runner.run_complete_experiment(skip_existing=True)


if __name__ == '__main__':
    asyncio.run(main())

