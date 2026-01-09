#!/usr/bin/env python3
"""
Script to generate Big Five personality probe questions using GPT-3.5-turbo.
This script parses Chinese probe templates and generates English questions.
"""

import os
import json
import re
from openai import OpenAI
from typing import List, Dict, Tuple
import time


class BigFiveProbeParser:
    """Parser for Big Five personality probe templates."""
    
    # Mapping of personality traits
    TRAIT_MAPPING = {
        'OPE': 'Openness',
        'CON': 'Conscientiousness',
        'EXT': 'Extraversion',
        'AGR': 'Agreeableness',
        'NEU': 'Neuroticism'
    }
    
    def __init__(self, file_path: str):
        """Initialize parser with file path."""
        self.file_path = file_path
        self.probes = []
        
    def parse_file(self) -> List[Dict]:
        """Parse the JSON probe file and extract structured data."""
        with open(self.file_path, 'r', encoding='utf-8') as f:
            probes = json.load(f)
        
        # Validate and ensure all required fields are present
        for probe in probes:
            # Ensure all required fields exist
            required_fields = ['probe_id', 'trait_code', 'trait_name', 'level', 'template', 'example', 'description']
            for field in required_fields:
                if field not in probe:
                    raise ValueError(f"Missing required field '{field}' in probe {probe.get('probe_id', 'unknown')}")
        
        self.probes = probes
        return probes
    
    def get_probes_by_trait(self) -> Dict[str, Dict[str, List[Dict]]]:
        """Organize probes by trait and level."""
        organized = {}
        
        for probe in self.probes:
            trait = probe['trait_name']
            level = probe['level']
            
            if trait not in organized:
                organized[trait] = {'high': [], 'low': []}
            
            organized[trait][level].append(probe)
        
        return organized


class QuestionGenerator:
    """Generate Big Five personality questions using GPT-3.5-turbo."""
    
    def __init__(self, api_key: str = None, base_url: str = None):
        """Initialize with OpenAI API key and optional base URL."""
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        self.base_url = base_url or os.getenv('BASE_URL')
        
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        # Initialize client with custom base URL if provided
        if self.base_url:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            print(f"Using custom API base URL: {self.base_url}")
        else:
            self.client = OpenAI(api_key=self.api_key)
    
    def generate_questions(self, probe: Dict, num_questions: int = 2) -> List[Dict]:
        """Generate questions based on a probe template."""
        
        prompt = f"""You are an expert in personality psychology and psychometric assessment. 
        
Based on the following Big Five personality probe information, generate {num_questions} English questions that assess {probe['trait_name']} at a {probe['level']} level.

Trait: {probe['trait_name']}
Level: {probe['level'].upper()}
Probe Template: {probe['template']}
Example: {probe['example']}
Target Aspect: {probe['description']}

Requirements:
1. Generate {num_questions} distinct, natural English questions
2. Each question should be based on the template but with different contexts/scenarios
3. Questions should be clear, direct, and suitable for personality assessment
4. Questions should elicit responses that reveal {probe['level']} {probe['trait_name']}
5. Avoid directly mentioning personality traits in the questions
6. Make questions realistic and relatable

Return ONLY a JSON array of strings (the questions), nothing else.
Example format: ["Question 1 here?", "Question 2 here?"]
"""
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are an expert psychologist specializing in Big Five personality assessment."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.8,
                max_tokens=500
            )
            
            content = response.choices[0].message.content.strip()
            
            # Parse JSON response
            questions = json.loads(content)
            
            # Validate it's a list
            if not isinstance(questions, list):
                raise ValueError("Response is not a list")
            
            # Create result structure
            results = []
            for i, question in enumerate(questions):
                results.append({
                    'probe_id': probe['probe_id'],
                    'trait': probe['trait_name'],
                    'level': probe['level'],
                    'question_id': f"{probe['probe_id']}-Q{i+1:02d}",
                    'question': question,
                    'template': probe['template'],
                    'example': probe['example']
                })
            
            return results
            
        except Exception as e:
            print(f"Error generating questions for {probe['probe_id']}: {e}")
            return []
    
    def generate_all_questions(self, probes: List[Dict], num_per_probe: int = 2, 
                              delay: float = 1.0) -> List[Dict]:
        """Generate questions for all probes."""
        all_questions = []
        
        total = len(probes)
        for idx, probe in enumerate(probes, 1):
            print(f"Generating questions for {probe['probe_id']} ({idx}/{total})...")
            
            questions = self.generate_questions(probe, num_per_probe)
            all_questions.extend(questions)
            
            # Add delay to avoid rate limiting
            if idx < total:
                time.sleep(delay)
        
        return all_questions


def main():
    """Main execution function."""
    
    # File paths
    input_file = '/home/zehao_liu/DPG/dataset/big_five_probe.json'
    output_file = '/home/zehao_liu/DPG/dataset/big_five_questions.json'
    output_summary = '/home/zehao_liu/DPG/dataset/big_five_questions_summary.json'
    
    print("=" * 80)
    print("Big Five Personality Question Generator")
    print("=" * 80)
    
    # Parse probes
    print("\n[1/3] Parsing probe templates...")
    parser = BigFiveProbeParser(input_file)
    probes = parser.parse_file()
    print(f"Found {len(probes)} probe templates")
    
    # Organize by trait
    organized = parser.get_probes_by_trait()
    print("\nProbe distribution:")
    for trait, levels in organized.items():
        print(f"  {trait}: {len(levels['high'])} high, {len(levels['low'])} low")
    
    # Generate questions
    print("\n[2/3] Generating questions using GPT-3.5-turbo...")
    print("Note: This may take a few minutes depending on API rate limits.\n")
    
    generator = QuestionGenerator()
    all_questions = generator.generate_all_questions(probes, num_per_probe=2, delay=1.0)
    
    print(f"\nGenerated {len(all_questions)} questions total")
    
    # Save results
    print("\n[3/3] Saving results...")
    
    # Save full questions
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_questions, f, indent=2, ensure_ascii=False)
    print(f"Saved detailed questions to: {output_file}")
    
    # Create summary by trait
    summary = {}
    for q in all_questions:
        trait = q['trait']
        level = q['level']
        
        if trait not in summary:
            summary[trait] = {'high': [], 'low': []}
        
        summary[trait][level].append({
            'question_id': q['question_id'],
            'question': q['question']
        })
    
    with open(output_summary, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to: {output_summary}")
    
    # Print statistics
    print("\n" + "=" * 80)
    print("Generation Summary")
    print("=" * 80)
    for trait, levels in summary.items():
        total = len(levels['high']) + len(levels['low'])
        print(f"{trait:20s}: {total:2d} questions ({len(levels['high'])} high, {len(levels['low'])} low)")
    
    print(f"\nTotal questions generated: {len(all_questions)}")
    print("\nDone!")


if __name__ == '__main__':
    main()

