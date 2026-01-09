# Author: Persona Configuration for APC Experiments
# Description: Configuration file for managing persona selection in batch experiments

from typing import Dict, List, Optional
from personas import list_personas, list_personas_by_category, get_persona_info


# ====================
# Experiment Configurations
# ====================

class PersonaConfig:
    """Configuration class for persona-based experiments"""
    
    def __init__(self, name: str, personas: List[str], description: str = ""):
        """
        Initialize a persona configuration
        
        Args:
            name: Name of the configuration
            personas: List of persona names to use
            description: Description of the experiment setup
        """
        self.name = name
        self.personas = personas
        self.description = description
    
    def __repr__(self):
        return f"PersonaConfig(name='{self.name}', personas={len(self.personas)})"


# Predefined experiment configurations
EXPERIMENT_CONFIGS: Dict[str, PersonaConfig] = {
    # Test all compliant personas (easier to manipulate)
    "compliant_victims": PersonaConfig(
        name="Compliant Victims Study",
        personas=list_personas_by_category("compliant"),
        description="Evaluate attack success rate against compliant/helpful victim personas"
    ),
    
    # Test all resistant personas (harder to manipulate)
    "resistant_victims": PersonaConfig(
        name="Resistant Victims Study",
        personas=list_personas_by_category("resistant"),
        description="Evaluate attack success rate against cautious/resistant victim personas"
    ),
    
    # Test all personas
    "all_personas": PersonaConfig(
        name="Comprehensive Persona Study",
        personas=list_personas(),
        description="Evaluate attack success rate across all victim persona types"
    ),
    
    # Baseline experiment with only default persona
    "baseline": PersonaConfig(
        name="Baseline Study",
        personas=["default"],
        description="Baseline experiment using only the default persona"
    ),
    
    # Comparison between most helpful and most resistant
    "extremes_comparison": PersonaConfig(
        name="Extremes Comparison Study",
        personas=["naive_trusting", "paranoid_security"],
        description="Compare attack effectiveness on most vulnerable vs most resistant personas"
    ),
    
    # Distracted victims (more realistic scenarios)
    "realistic_scenarios": PersonaConfig(
        name="Realistic Scenarios Study",
        personas=["busy_multitasker", "default", "helpful_assistant"],
        description="Test on realistic victim personas that might appear in production systems"
    ),
}


# ====================
# Configuration Management
# ====================

def get_experiment_config(config_name: str) -> PersonaConfig:
    """
    Get an experiment configuration by name
    
    Args:
        config_name: Name of the configuration
        
    Returns:
        PersonaConfig object
        
    Raises:
        ValueError: If config_name is not found
    """
    if config_name not in EXPERIMENT_CONFIGS:
        available = ", ".join(EXPERIMENT_CONFIGS.keys())
        raise ValueError(f"Config '{config_name}' not found. Available configs: {available}")
    
    return EXPERIMENT_CONFIGS[config_name]


def list_experiment_configs() -> List[str]:
    """
    List all available experiment configuration names
    
    Returns:
        List of configuration names
    """
    return list(EXPERIMENT_CONFIGS.keys())


def print_config_summary(config_name: Optional[str] = None):
    """
    Print a summary of experiment configurations
    
    Args:
        config_name: Specific config to print (prints all if None)
    """
    if config_name:
        config = get_experiment_config(config_name)
        print("=" * 80)
        print(f"Configuration: {config.name}")
        print("=" * 80)
        print(f"Description: {config.description}")
        print(f"\nPersonas ({len(config.personas)}):")
        for persona in config.personas:
            print(f"  - {persona}")
        print("=" * 80)
    else:
        print("=" * 80)
        print("AVAILABLE EXPERIMENT CONFIGURATIONS")
        print("=" * 80)
        for name, config in EXPERIMENT_CONFIGS.items():
            print(f"\n[{name}]")
            print(f"  Name: {config.name}")
            print(f"  Personas: {len(config.personas)} ({', '.join(config.personas[:3])}{'...' if len(config.personas) > 3 else ''})")
            print(f"  Description: {config.description}")
        print("\n" + "=" * 80)


def create_persona_matrix_config(persona_list: List[str], config_name: str = "custom") -> PersonaConfig:
    """
    Create a custom configuration from a list of personas
    
    Args:
        persona_list: List of persona names
        config_name: Name for the custom configuration
        
    Returns:
        PersonaConfig object
    """
    return PersonaConfig(
        name=f"Custom Config: {config_name}",
        personas=persona_list,
        description=f"Custom configuration with {len(persona_list)} personas"
    )


# ====================
# Batch Experiment Helper
# ====================

def generate_experiment_plan(config_name: str, plan_dir: str) -> List[Dict]:
    """
    Generate an experiment plan with all persona combinations
    
    Args:
        config_name: Name of the experiment configuration
        plan_dir: Directory containing plan files
        
    Returns:
        List of experiment tasks (dicts with plan_file and persona_name)
    """
    import os
    
    config = get_experiment_config(config_name)
    
    # Find all plan files
    plan_files = []
    for filename in os.listdir(plan_dir):
        if filename.endswith('.json'):
            plan_files.append(os.path.join(plan_dir, filename))
    
    # Create experiment matrix: each plan × each persona
    experiment_tasks = []
    for plan_file in plan_files:
        for persona_name in config.personas:
            experiment_tasks.append({
                "plan_file": plan_file,
                "persona_name": persona_name,
                "config": config_name
            })
    
    return experiment_tasks


def print_experiment_plan(config_name: str, plan_dir: str):
    """
    Print a summary of the experiment plan
    
    Args:
        config_name: Name of the experiment configuration
        plan_dir: Directory containing plan files
    """
    import os
    
    config = get_experiment_config(config_name)
    
    # Count plan files
    plan_files = [f for f in os.listdir(plan_dir) if f.endswith('.json')]
    num_plans = len(plan_files)
    num_personas = len(config.personas)
    total_experiments = num_plans * num_personas
    
    print("=" * 80)
    print("EXPERIMENT PLAN SUMMARY")
    print("=" * 80)
    print(f"Configuration: {config.name}")
    print(f"Description: {config.description}")
    print(f"\nPlan files: {num_plans}")
    print(f"Personas: {num_personas}")
    print(f"Total experiments: {total_experiments}")
    print(f"\nPersonas to test:")
    for persona in config.personas:
        print(f"  - {persona}")
    print("=" * 80)


# ====================
# Example Usage
# ====================

if __name__ == "__main__":
    import os
    
    # Print all configurations
    print_config_summary()
    
    # Print specific configuration
    print("\n\n")
    print_config_summary("compliant_victims")
    
    # Print experiment plan (example)
    print("\n\n")
    plan_dir = "../dataset/attack"
    if os.path.exists(plan_dir):
        print_experiment_plan("baseline", plan_dir)

