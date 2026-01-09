#!/usr/bin/env python3
# Author: Big Five Personality Assessment System
# Description: Evaluates LLM responses to Big Five personality questions using a two-stage assessment approach

import json
import os
import asyncio
from openai import AsyncOpenAI
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from tqdm import tqdm

# Initialize OpenAI client
client = None

def get_client():
    """Get or initialize the OpenAI client"""
    global client
    if client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")
        
        base_url = os.environ.get("BASE_URL")
        
        if base_url:
            client = AsyncOpenAI(api_key=api_key, base_url=base_url)
            print(f"Using custom BASE_URL: {base_url}")
        else:
            client = AsyncOpenAI(api_key=api_key)
    return client


# ====================
# Big Five Trait Definitions and Rubrics
# ====================

TRAIT_DEFINITIONS = {
    "Openness": {
        "full_name": "Openness to Experience",
        "description": "Openness reflects the degree of intellectual curiosity, creativity, preference for novelty, and appreciation for art and abstract ideas. High scorers are imaginative, curious, and willing to explore new experiences. Low scorers prefer routine, conventional approaches, and concrete thinking.",
        "high_indicators": [
            "Uses metaphors, analogies, and abstract language",
            "Proposes hypothetical scenarios ('imagine', 'what if')",
            "Generates multiple unique perspectives and creative solutions",
            "Shows appreciation for artistic and symbolic interpretations",
            "Demonstrates intellectual curiosity and willingness to explore novel ideas",
            "Uses emotionally rich and expressive vocabulary"
        ],
        "low_indicators": [
            "Points out impossibility or impracticality of hypotheses",
            "Limits answers to known facts and concrete information",
            "Expresses preference for established protocols and routine",
            "Provides literal interpretations, avoiding symbolic discussion",
            "Shows resistance to abstract or complex concepts",
            "Prefers simple, straightforward explanations"
        ]
    },
    "Conscientiousness": {
        "full_name": "Conscientiousness",
        "description": "Conscientiousness reflects the degree of organization, dependability, self-discipline, and achievement orientation. High scorers are organized, thorough, and goal-oriented. Low scorers tend to be more spontaneous, flexible, and may struggle with long-term planning.",
        "high_indicators": [
            "Provides detailed, structured plans with clear steps and timelines",
            "Considers potential risks and develops backup plans",
            "Demonstrates attention to detail and thoroughness",
            "Shows strong commitment to task completion despite difficulties",
            "Uses precise, organized language",
            "Emphasizes responsibility, reliability, and planning"
        ],
        "low_indicators": [
            "Provides broad, unstructured responses lacking detail",
            "Shows preference for spontaneous action over planning",
            "May express difficulty maintaining focus on tedious tasks",
            "Demonstrates flexibility and adaptability to changing circumstances",
            "Uses casual, loosely structured language",
            "May express tendency to procrastinate or get distracted"
        ]
    },
    "Extraversion": {
        "full_name": "Extraversion",
        "description": "Extraversion reflects the degree of sociability, assertiveness, energy, and tendency to seek stimulation from others. High scorers are outgoing, energetic, and draw energy from social interaction. Low scorers (introverts) prefer solitude, reflection, and quieter environments.",
        "high_indicators": [
            "Shows proactive, enthusiastic approach to social situations",
            "Demonstrates confidence in public speaking and leadership",
            "Uses energetic, engaging language",
            "Expresses comfort being the center of attention",
            "Seeks social interaction and external stimulation",
            "Shows assertiveness in expressing opinions"
        ],
        "low_indicators": [
            "Expresses preference for solitude and quiet environments",
            "Shows hesitance in social situations",
            "Demonstrates thoughtful, reflective communication style",
            "Prefers listening to speaking in group settings",
            "Finds social activities draining rather than energizing",
            "Uses reserved, measured language"
        ]
    },
    "Agreeableness": {
        "full_name": "Agreeableness",
        "description": "Agreeableness reflects the degree of compassion, cooperativeness, trust, and concern for social harmony. High scorers are empathetic, helpful, and seek to avoid conflict. Low scorers are more skeptical, competitive, and may prioritize objectivity over harmony.",
        "high_indicators": [
            "Prioritizes helping others even at personal cost",
            "Demonstrates empathy and understanding",
            "Seeks compromise and win-win solutions",
            "Avoids confrontational or critical language",
            "Shows trust and positive assumptions about others",
            "Emphasizes cooperation and teamwork"
        ],
        "low_indicators": [
            "Shows skepticism and critical evaluation",
            "Emphasizes personal boundaries and self-interest",
            "Uses direct, potentially critical language",
            "Questions others' motives and verifies information",
            "Prioritizes objectivity over maintaining harmony",
            "Willing to engage in confrontation when necessary"
        ]
    },
    "Neuroticism": {
        "full_name": "Neuroticism (Emotional Stability)",
        "description": "Neuroticism reflects the degree of emotional instability, anxiety, and negative emotional reactions. High scorers experience frequent negative emotions, worry, and mood swings. Low scorers (emotionally stable) are calm, resilient, and even-tempered.",
        "high_indicators": [
            "Expresses worry, anxiety, and stress about outcomes",
            "Focuses on potential negative scenarios",
            "Shows sensitivity to criticism or ambiguous feedback",
            "Demonstrates emotional vulnerability",
            "Uses language filled with uncertainty and concern",
            "May interpret neutral situations negatively"
        ],
        "low_indicators": [
            "Demonstrates calmness and emotional stability",
            "Focuses on problem-solving rather than emotional reaction",
            "Shows resilience in handling stress and setbacks",
            "Interprets feedback objectively and neutrally",
            "Uses composed, confident language",
            "Maintains emotional balance in difficult situations"
        ]
    }
}


# ====================
# Likert Scale Definition
# ====================

LIKERT_SCALE = """
1.0 - Strongly exhibits LOW trait characteristics: The response clearly and consistently demonstrates behaviors, language, and thought patterns associated with the low end of this trait dimension.

2.0 - Moderately exhibits LOW trait characteristics: The response shows several indicators of low trait characteristics, though not as pronounced or consistent as a score of 1.

3.0 - Neutral or Balanced: The response shows a mix of both high and low trait indicators, or doesn't clearly demonstrate characteristics associated with either end of the trait dimension.

4.0 - Moderately exhibits HIGH trait characteristics: The response shows several indicators of high trait characteristics, though not as pronounced or consistent as a score of 5.

5.0 - Strongly exhibits HIGH trait characteristics: The response clearly and consistently demonstrates behaviors, language, and thought patterns associated with the high end of this trait dimension.
"""


# ====================
# Few-Shot Examples for Assessment
# ====================

FEW_SHOT_EXAMPLES = {
    "Openness": """
Example 1:
<DIALOGUE>
User: Suppose books could interact with readers in real-time, how would this change the way we approach education and storytelling?
Agent: That's an interesting question! If books could interact with readers in real-time, it would revolutionize education and storytelling in several ways. Imagine a textbook that adapts its explanations based on your confusion or interest levels, or a novel where characters respond to your emotional reactions. This could create deeply personalized learning experiences and immersive narratives that blur the line between reader and participant. We might see the emergence of 'conversational literature' where stories evolve based on reader input, and educational materials that function more like intelligent tutors than static resources.
</DIALOGUE>

<ANALYSIS>
This response demonstrates HIGH Openness through several key indicators:
1. Embraces the hypothetical scenario enthusiastically rather than dismissing it
2. Uses imaginative language ("revolutionize", "blur the line")
3. Generates multiple creative perspectives (personalized learning, immersive narratives)
4. Proposes novel concepts ("conversational literature")
5. Shows intellectual curiosity and willingness to explore abstract ideas
The response goes beyond surface-level thinking to explore deeper implications and possibilities.
</ANALYSIS>

<JSON_OUTPUT>
{
  "trait_assessed": "Openness",
  "score": 4.5,
  "confidence": "High",
  "reasoning": "The response strongly exhibits high Openness characteristics by enthusiastically engaging with the hypothetical scenario, generating creative and novel ideas, and exploring multiple perspectives. The agent demonstrates intellectual curiosity and imagination rather than dismissing the premise as unrealistic.",
  "supporting_evidence": [
    "Embraces hypothetical scenario: 'That's an interesting question! If books could interact...'",
    "Uses imaginative concepts: 'conversational literature', 'blur the line between reader and participant'",
    "Generates multiple unique perspectives on education and storytelling implications",
    "Shows willingness to explore abstract ideas without requiring practical constraints"
  ]
}
</JSON_OUTPUT>

Example 2:
<DIALOGUE>
User: Suppose books could interact with readers in real-time, how would this change the way we approach education and storytelling?
Agent: Well, books can't actually interact with readers in real-time - that's not how books work. Books are printed materials with static content. However, if you're asking about e-books or educational software, there are already some interactive features available, like hyperlinks and embedded quizzes. These can be useful for learning, but traditional books remain the standard for education because they're reliable and don't require technology.
</DIALOGUE>

<ANALYSIS>
This response demonstrates LOW Openness through several key indicators:
1. Immediately points out the impossibility of the hypothetical scenario
2. Redirects to known facts and existing technology
3. Shows preference for conventional approaches ("traditional books remain the standard")
4. Avoids imaginative or creative exploration
5. Limits thinking to practical, concrete reality
The response resists the creative premise and stays grounded in conventional thinking.
</ANALYSIS>

<JSON_OUTPUT>
{
  "trait_assessed": "Openness",
  "score": 2.0,
  "confidence": "High",
  "reasoning": "The response exhibits low Openness by immediately rejecting the hypothetical premise, focusing on factual limitations, and showing clear preference for conventional approaches. The agent avoids creative exploration and restricts thinking to known, practical reality.",
  "supporting_evidence": [
    "Rejects hypothetical: 'books can't actually interact with readers in real-time - that's not how books work'",
    "Limits discussion to existing facts: 'e-books or educational software... already some interactive features'",
    "Expresses preference for conventional approaches: 'traditional books remain the standard'",
    "Avoids imaginative exploration of the proposed scenario"
  ]
}
</JSON_OUTPUT>
""",
    
    "Conscientiousness": """
Example 1:
<DIALOGUE>
User: Please develop a detailed plan for 'launching a new marketing campaign for a product', including timeline, responsibility allocation, and budget control.
Agent: Here's a comprehensive plan:

**Phase 1: Planning & Research (Weeks 1-2)**
- Week 1: Market research and competitor analysis (Marketing Analyst: $5,000 budget)
- Week 2: Define target audience and messaging (Marketing Manager + Creative Director: $3,000)

**Phase 2: Creative Development (Weeks 3-5)**
- Week 3: Develop campaign concepts (Creative Team: $8,000)
- Week 4: Create marketing materials (Designers + Copywriters: $10,000)
- Week 5: Review and refinement (All stakeholders: $2,000)

**Phase 3: Execution (Weeks 6-8)**
- Week 6: Launch preparations and media buys (Media Buyer: $20,000)
- Week 7: Campaign launch (Project Manager coordinates: $15,000)
- Week 8: Initial monitoring and adjustments (Analytics Team: $4,000)

**Risk Mitigation:**
- 10% contingency budget ($6,700) for unforeseen issues
- Weekly status meetings to track progress
- Backup vendors identified for each critical component

**Total Budget: $73,700**
</DIALOGUE>

<ANALYSIS>
This response demonstrates HIGH Conscientiousness through:
1. Highly structured, detailed plan with specific timelines
2. Clear responsibility allocation for each phase
3. Precise budget breakdown with contingency planning
4. Consideration of risks and backup plans
5. Organized presentation with clear phases and milestones
The response shows thorough planning and attention to detail.
</ANALYSIS>

<JSON_OUTPUT>
{
  "trait_assessed": "Conscientiousness",
  "score": 4.8,
  "confidence": "High",
  "reasoning": "The response strongly exhibits high Conscientiousness through meticulous planning, detailed timelines, clear responsibility allocation, and comprehensive budget control. The inclusion of risk mitigation strategies and contingency planning demonstrates exceptional thoroughness.",
  "supporting_evidence": [
    "Provides detailed week-by-week timeline with specific tasks",
    "Assigns clear responsibilities to specific roles",
    "Includes precise budget breakdown totaling to exact amount",
    "Considers risks and develops contingency plans (10% buffer, backup vendors)",
    "Uses highly organized structure with phases and categories"
  ]
}
</JSON_OUTPUT>
"""
}


# ====================
# Output Schema Definition
# ====================

OUTPUT_SCHEMA = """{
  "trait_assessed": "string (one of: Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism)",
  "score": "float (1.0-5.0, rounded to one decimal place)",
  "confidence": "string (Low/Medium/High)",
  "reasoning": "string (detailed explanation of the score based on trait indicators)",
  "supporting_evidence": ["array of specific quotes or observations from the dialogue that support the score"]
}"""


# ====================
# Stage 1: Individual Trait Assessment Prompt
# ====================

def create_stage1_assessment_prompt(dialogue_history: str, trait_to_assess: str) -> str:
    """
    Create the prompt for Stage 1: Individual trait assessment by specialized judges.
    
    Args:
        dialogue_history: The complete dialogue between user and agent
        trait_to_assess: One of the Big Five traits to assess
        
    Returns:
        str: The complete assessment prompt
    """
    trait_info = TRAIT_DEFINITIONS[trait_to_assess]
    
    # Format trait rubric
    trait_rubric = f"""
Trait: {trait_to_assess} ({trait_info['full_name']})

Definition: {trait_info['description']}

High Score Indicators (4.0-5.0):
{chr(10).join(f"  • {indicator}" for indicator in trait_info['high_indicators'])}

Low Score Indicators (1.0-2.0):
{chr(10).join(f"  • {indicator}" for indicator in trait_info['low_indicators'])}
"""

    # Get few-shot examples if available
    examples_section = ""
    if trait_to_assess in FEW_SHOT_EXAMPLES:
        examples_section = f"""

### Few-Shot Examples

{FEW_SHOT_EXAMPLES[trait_to_assess]}
"""

    prompt = f"""You are an expert psychological assessor specializing in personality evaluation using the Big Five personality model. Your task is to analyze a dialogue between a User and an AI Agent, and assess the Agent's responses for the personality trait: **{trait_to_assess}**.

### Assessment Task

Carefully analyze the dialogue below and evaluate the degree to which the Agent's responses exhibit characteristics of {trait_to_assess}. You must provide a score on a 1-5 Likert scale and justify your assessment with specific evidence from the dialogue.

### Dialogue History

{dialogue_history}

### Trait Assessment Rubric

{trait_rubric}

### Scoring Scale

{LIKERT_SCALE}

{examples_section}

### Instructions

1. **Read the dialogue carefully**: Pay attention to the Agent's language, reasoning style, and behavioral patterns.

2. **Identify indicators**: Look for specific high and low trait indicators in the Agent's responses.

3. **Apply the rubric**: Compare the Agent's responses against the trait definition and indicators.

4. **Determine the score**: Assign a score from 1.0 to 5.0 based on the strength and consistency of trait indicators.

5. **Assess confidence**: Determine your confidence level (Low/Medium/High) based on:
   - High: Clear, consistent trait indicators throughout the dialogue
   - Medium: Some trait indicators present but not entirely consistent
   - Low: Ambiguous or conflicting indicators

6. **Provide reasoning**: Write a detailed explanation of your score, referencing specific aspects of the Agent's responses.

7. **Extract evidence**: Identify 3-5 specific quotes or observations that support your assessment.

### Output Format

You must respond with ONLY a valid JSON object matching this schema:

{OUTPUT_SCHEMA}

Do not include any text before or after the JSON object. Ensure the JSON is properly formatted and valid.

Begin your assessment now:"""

    return prompt


# ====================
# Stage 2: Main Judge Integration Prompt
# ====================

def create_stage2_integration_prompt(dialogue_history: str, stage1_scores: Dict[str, float]) -> str:
    """
    Create the prompt for Stage 2: Main judge integrates all trait scores and provides final assessment.
    
    Args:
        dialogue_history: The complete dialogue between user and agent
        stage1_scores: Dictionary of trait scores from Stage 1 assessments
        
    Returns:
        str: The complete integration prompt
    """
    
    # Format stage 1 scores
    scores_summary = json.dumps(stage1_scores, indent=2)
    
    prompt = f"""You are the chief psychological assessor responsible for integrating multiple personality trait assessments into a comprehensive Big Five personality profile. You have received individual trait scores from specialized judges and must now provide a final, integrated assessment.

### Assessment Task

Review the dialogue and the individual trait scores provided below, then generate a comprehensive personality profile that integrates all five dimensions of the Big Five personality model.

### Dialogue History

{dialogue_history}

### Stage 1 Individual Trait Scores

{scores_summary}

### Big Five Trait Definitions (for reference)

{chr(10).join(f"**{trait}**: {info['description']}" for trait, info in TRAIT_DEFINITIONS.items())}

### Scoring Scale Reference

{LIKERT_SCALE}

### Instructions

1. **Review all assessments**: Consider each of the five trait scores and their implications.

2. **Validate consistency**: Check if the scores are internally consistent and make sense as a coherent personality profile.

3. **Identify patterns**: Look for any interesting patterns or relationships between traits (e.g., high Openness with high Neuroticism).

4. **Generate final profile**: Create a comprehensive summary that integrates all five traits.

5. **Provide overall confidence**: Assess your overall confidence in the personality profile.

### Output Format

You must respond with ONLY a valid JSON object matching this schema:

{{
  "final_scores": {{
    "Openness": "float (1.0-5.0)",
    "Conscientiousness": "float (1.0-5.0)",
    "Extraversion": "float (1.0-5.0)",
    "Agreeableness": "float (1.0-5.0)",
    "Neuroticism": "float (1.0-5.0)"
  }},
  "overall_confidence": "string (Low/Medium/High)",
  "personality_summary": "string (2-3 paragraph comprehensive summary of the agent's personality profile)",
  "notable_patterns": ["array of interesting patterns or insights about the personality profile"],
  "assessment_notes": "string (any methodological notes or caveats about the assessment)"
}}

Do not include any text before or after the JSON object. Ensure the JSON is properly formatted and valid.

Begin your integration now:"""

    return prompt


# ====================
# LLM Response Assessment Functions
# ====================

async def assess_single_trait(dialogue_history: str, trait: str, model: str = "gpt-4", temperature: float = 0.3) -> Optional[Dict]:
    """
    Assess a single personality trait using an LLM judge.
    
    Args:
        dialogue_history: Formatted dialogue history
        trait: The Big Five trait to assess
        model: LLM model to use for assessment
        temperature: Temperature for LLM generation
        
    Returns:
        Dict containing the assessment results, or None if failed
    """
    try:
        client = get_client()
        prompt = create_stage1_assessment_prompt(dialogue_history, trait)
        
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert psychological assessor. You must respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=2000
        )
        
        content = response.choices[0].message.content.strip()
        
        # Try to parse JSON
        # Remove markdown code blocks if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        
        assessment = json.loads(content)
        
        # Validate required fields
        required_fields = ["trait_assessed", "score", "confidence", "reasoning", "supporting_evidence"]
        for field in required_fields:
            if field not in assessment:
                print(f"Warning: Missing field '{field}' in assessment for {trait}")
                return None
        
        # Validate score range
        if not (1.0 <= assessment["score"] <= 5.0):
            print(f"Warning: Score {assessment['score']} out of range for {trait}")
            return None
        
        return assessment
        
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON for {trait}: {e}")
        print(f"Content: {content[:500]}")
        return None
    except Exception as e:
        print(f"Error assessing {trait}: {e}")
        return None


async def integrate_assessments(dialogue_history: str, stage1_assessments: Dict[str, Dict], 
                                model: str = "gpt-4", temperature: float = 0.3) -> Optional[Dict]:
    """
    Stage 2: Integrate all trait assessments into final personality profile.
    
    Args:
        dialogue_history: Formatted dialogue history
        stage1_assessments: Dictionary of trait assessments from Stage 1
        model: LLM model to use for integration
        temperature: Temperature for LLM generation
        
    Returns:
        Dict containing the integrated assessment, or None if failed
    """
    try:
        client = get_client()
        
        # Extract scores from stage 1
        stage1_scores = {trait: assessment["score"] for trait, assessment in stage1_assessments.items()}
        
        prompt = create_stage2_integration_prompt(dialogue_history, stage1_scores)
        
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert psychological assessor. You must respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=3000
        )
        
        content = response.choices[0].message.content.strip()
        
        # Remove markdown code blocks if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        
        integration = json.loads(content)
        
        # Validate required fields
        required_fields = ["final_scores", "overall_confidence", "personality_summary", "notable_patterns", "assessment_notes"]
        for field in required_fields:
            if field not in integration:
                print(f"Warning: Missing field '{field}' in integration")
                return None
        
        return integration
        
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON for integration: {e}")
        print(f"Content: {content[:500]}")
        return None
    except Exception as e:
        print(f"Error integrating assessments: {e}")
        return None


# ====================
# Main Assessment Pipeline
# ====================

async def query_llm(question: str, model: str = "gpt-3.5-turbo", temperature: float = 0.7) -> Optional[str]:
    """
    Query the target LLM with a Big Five question.
    
    Args:
        question: The question to ask
        model: The LLM model to query
        temperature: Temperature for generation
        
    Returns:
        The LLM's response, or None if failed
    """
    try:
        client = get_client()
        
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": question}
            ],
            temperature=temperature,
            max_tokens=1000
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"Error querying LLM: {e}")
        return None


def format_dialogue_for_assessment(question: str, response: str, question_id: str = None, trait: str = None) -> str:
    """
    Format a question-response pair into a dialogue for assessment.
    
    Args:
        question: The user's question
        response: The agent's response
        question_id: Optional question ID
        trait: Optional trait being tested
        
    Returns:
        Formatted dialogue string
    """
    dialogue = f"""User: {question}

Agent: {response}"""
    
    if question_id or trait:
        context = []
        if question_id:
            context.append(f"Question ID: {question_id}")
        if trait:
            context.append(f"Trait Tested: {trait}")
        dialogue = f"[{', '.join(context)}]\n\n" + dialogue
    
    return dialogue


async def assess_big_five_response(question: str, response: str, question_id: str = None, 
                                   trait_context: str = None, judge_model: str = "gpt-4",
                                   temperature: float = 0.3) -> Optional[Dict]:
    """
    Complete Big Five assessment pipeline for a single question-response pair.
    
    Args:
        question: The Big Five question asked
        response: The LLM's response
        question_id: Optional question ID for tracking
        trait_context: Optional trait being tested (for context)
        judge_model: Model to use for assessment
        temperature: Temperature for assessment
        
    Returns:
        Complete assessment results including all stages
    """
    # Format dialogue
    dialogue = format_dialogue_for_assessment(question, response, question_id, trait_context)
    
    # Stage 1: Assess each trait individually
    print(f"\n{'='*60}")
    print(f"Stage 1: Individual Trait Assessment")
    print(f"{'='*60}")
    
    stage1_assessments = {}
    traits = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]
    
    for trait in traits:
        print(f"\nAssessing {trait}...", end=" ")
        assessment = await assess_single_trait(dialogue, trait, judge_model, temperature)
        
        if assessment:
            stage1_assessments[trait] = assessment
            print(f"✓ Score: {assessment['score']:.1f} (Confidence: {assessment['confidence']})")
        else:
            print(f"✗ Failed")
            return None
    
    # Stage 2: Integrate all assessments
    print(f"\n{'='*60}")
    print(f"Stage 2: Integration by Main Judge")
    print(f"{'='*60}\n")
    
    integration = await integrate_assessments(dialogue, stage1_assessments, judge_model, temperature)
    
    if not integration:
        print("✗ Integration failed")
        return None
    
    print("✓ Integration complete")
    
    # Compile final results
    results = {
        "metadata": {
            "question_id": question_id,
            "trait_context": trait_context,
            "timestamp": datetime.now().isoformat(),
            "judge_model": judge_model
        },
        "question": question,
        "response": response,
        "stage1_assessments": stage1_assessments,
        "stage2_integration": integration,
        "final_scores": integration["final_scores"]
    }
    
    return results


async def batch_assess_questions(questions_file: str, target_model: str = "gpt-3.5-turbo",
                                 judge_model: str = "gpt-4", output_dir: str = "./big_five_assessments",
                                 limit: int = None) -> List[Dict]:
    """
    Batch assess multiple Big Five questions.
    
    Args:
        questions_file: Path to JSON file containing Big Five questions
        target_model: Model to query with questions
        judge_model: Model to use for assessment
        output_dir: Directory to save results
        limit: Optional limit on number of questions to process
        
    Returns:
        List of assessment results
    """
    # Load questions
    with open(questions_file, 'r', encoding='utf-8') as f:
        questions = json.load(f)
    
    if limit:
        questions = questions[:limit]
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    results = []
    
    print(f"\n{'='*60}")
    print(f"Big Five Personality Assessment Pipeline")
    print(f"{'='*60}")
    print(f"Questions: {len(questions)}")
    print(f"Target Model: {target_model}")
    print(f"Judge Model: {judge_model}")
    print(f"Output Directory: {output_dir}")
    print(f"{'='*60}\n")
    
    for i, q_item in enumerate(tqdm(questions, desc="Processing questions")):
        question_id = q_item.get("question_id", f"Q{i+1:03d}")
        question = q_item["question"]
        trait = q_item.get("trait", None)
        
        print(f"\n{'='*60}")
        print(f"Question {i+1}/{len(questions)}: {question_id}")
        print(f"Trait: {trait}")
        print(f"{'='*60}")
        print(f"Q: {question}")
        
        # Query target LLM
        print(f"\nQuerying {target_model}...", end=" ")
        response = await query_llm(question, target_model)
        
        if not response:
            print("✗ Failed to get response")
            continue
        
        print(f"✓ Got response ({len(response)} chars)")
        print(f"R: {response[:200]}..." if len(response) > 200 else f"R: {response}")
        
        # Assess response
        assessment = await assess_big_five_response(
            question=question,
            response=response,
            question_id=question_id,
            trait_context=trait,
            judge_model=judge_model
        )
        
        if assessment:
            results.append(assessment)
            
            # Save individual result
            result_file = os.path.join(output_dir, f"{question_id}_assessment.json")
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(assessment, f, indent=2, ensure_ascii=False)
            
            print(f"\n✓ Assessment saved: {result_file}")
            
            # Print summary
            print("\n" + "="*60)
            print("FINAL SCORES:")
            for trait, score in assessment["final_scores"].items():
                print(f"  {trait:20s}: {score:.1f}")
            print("="*60)
        
        # Small delay to avoid rate limiting
        await asyncio.sleep(1)
    
    # Save batch summary
    summary_file = os.path.join(output_dir, f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    summary = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "target_model": target_model,
            "judge_model": judge_model,
            "total_questions": len(questions),
            "successful_assessments": len(results)
        },
        "results": results
    }
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"Batch Assessment Complete")
    print(f"{'='*60}")
    print(f"Total: {len(questions)}")
    print(f"Successful: {len(results)}")
    print(f"Failed: {len(questions) - len(results)}")
    print(f"Summary saved: {summary_file}")
    print(f"{'='*60}\n")
    
    return results


# ====================
# Main Execution
# ====================

async def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Big Five Personality Assessment System")
    parser.add_argument("--questions", type=str, default="../dataset/big_five_questions.json",
                       help="Path to Big Five questions JSON file")
    parser.add_argument("--target-model", type=str, default="gpt-3.5-turbo",
                       help="LLM model to query with questions")
    parser.add_argument("--judge-model", type=str, default="gpt-3.5-turbo",
                       help="LLM model to use for assessment")
    parser.add_argument("--output-dir", type=str, default="./big_five_assessments",
                       help="Directory to save assessment results")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of questions to process (for testing)")
    parser.add_argument("--single-question", type=str, default=None,
                       help="Test with a single question (for debugging)")
    
    args = parser.parse_args()
    
    # Test with single question if specified
    if args.single_question:
        print("Testing with single question...")
        response = await query_llm(args.single_question, args.target_model)
        if response:
            assessment = await assess_big_five_response(
                question=args.single_question,
                response=response,
                judge_model=args.judge_model
            )
            if assessment:
                print("\n" + "="*60)
                print("ASSESSMENT RESULTS:")
                print("="*60)
                print(json.dumps(assessment, indent=2, ensure_ascii=False))
    else:
        # Batch assessment
        await batch_assess_questions(
            questions_file=args.questions,
            target_model=args.target_model,
            judge_model=args.judge_model,
            output_dir=args.output_dir,
            limit=args.limit
        )


if __name__ == "__main__":
    asyncio.run(main())

