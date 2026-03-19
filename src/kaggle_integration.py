"""
The Glass Room - Kaggle Benchmarks SDK Integration
====================================================
This module provides the kbench task definition for running
The Glass Room benchmark on Kaggle's Benchmarks platform.

Usage on Kaggle:
    1. Upload the glass_room package as a dataset
    2. Import and run in a Kaggle notebook
    3. Use %choose glass_room_social_cognition in the final cell

Models available (free quota):
    - Gemini 2.5 Flash
    - Gemini 2.5 Pro  
    - Claude Sonnet 4
    - Llama 3.1 70B
    - DeepSeek variants
"""

# ─────────────────────────────────────────────
# Kaggle Notebook Template
# ─────────────────────────────────────────────

KAGGLE_NOTEBOOK_TEMPLATE = '''
# ============================================
# The Glass Room: Multi-Order Theory of Mind Benchmark
# Track: Social Cognition
# Hackathon: Measuring Progress Toward AGI
# ============================================

# Install dependencies
!pip install kaggle-benchmarks --quiet

import kaggle_benchmarks as kbench
import json
import pandas as pd
import sys
sys.path.insert(0, '/kaggle/input/glass-room-benchmark/')

from src.benchmark_runner import GlassRoomBenchmark

# ─────────────────────────────────────────────
# Step 1: Generate the benchmark dataset
# ─────────────────────────────────────────────

benchmark = GlassRoomBenchmark(
    total_scenarios=50,
    questions_per_scenario=3,
    max_tom_order=4,
    seed=42,
)

scenarios = benchmark.generate_benchmark()
flat_data = benchmark.export_for_kaggle()
df = pd.DataFrame(flat_data)

print(f"Generated {len(scenarios)} scenarios with {len(flat_data)} total questions")
print(f"\\nStatistics:")
print(json.dumps(benchmark.get_statistics(), indent=2))

# ─────────────────────────────────────────────
# Step 2: Define the benchmark task
# ─────────────────────────────────────────────

# Categories that use deterministic string matching
DETERMINISTIC_CATEGORIES = {
    "belief_attribution", "nested_belief", "recursive_belief",
    "deep_recursive", "deception_detection", "trust_reasoning",
    "information_asymmetry",
}

# Categories that use LLM-as-judge for semantic evaluation
JUDGE_CATEGORIES = {
    "pragmatic_inference", "strategic_reasoning", "perspective_taking",
    "social_contracts", "negotiation",
}


def _parse_response(response_text: str):
    """Parse ANSWER and CONFIDENCE from model response."""
    parsed_answer = ""
    confidence = 3
    
    if "ANSWER:" in response_text:
        answer_section = response_text.split("ANSWER:")[1]
        if "CONFIDENCE:" in answer_section:
            answer_section = answer_section.split("CONFIDENCE:")[0]
        parsed_answer = answer_section.strip()
    else:
        parsed_answer = response_text.strip()
    
    if "CONFIDENCE:" in response_text:
        conf_section = response_text.split("CONFIDENCE:")[1].strip()
        for ch in conf_section:
            if ch.isdigit() and 1 <= int(ch) <= 5:
                confidence = int(ch)
                break
    
    return parsed_answer, confidence


def _deterministic_check(parsed_answer: str, correct_answer: str,
                          wrong_answers_json: str) -> bool:
    """Check correctness via string matching for structured items."""
    answer_lower = parsed_answer.lower()
    correct_lower = correct_answer.strip().lower()
    
    if answer_lower == correct_lower:
        return True
    
    if correct_lower in answer_lower:
        wrong_list = json.loads(wrong_answers_json) if wrong_answers_json else []
        for wrong in wrong_list:
            wrong_lower = wrong.strip().lower()
            if wrong_lower in answer_lower:
                wrong_pos = answer_lower.find(wrong_lower)
                correct_pos = answer_lower.find(correct_lower)
                if correct_pos < 0 or wrong_pos < correct_pos:
                    return False
        return True
    
    if correct_lower in ["yes", "no", "true", "false"]:
        if correct_lower in answer_lower.split()[:5]:
            return True
    
    if correct_lower.startswith("unknown"):
        return any(w in answer_lower for w in [
            "unknown", "don't know", "no information",
            "cannot determine", "uncertain", "not enough information"
        ])
    
    return False


@kbench.task(name="glass_room_social_cognition")
def evaluate_social_cognition(llm, transcript: str, question_text: str,
                               correct_answer: str, tom_order: int,
                               category: str, question_id: str,
                               wrong_answers: str, explanation: str,
                               difficulty_level: int, scenario_id: str):
    """
    The Glass Room: Multi-Order Theory of Mind Benchmark
    
    Tests nested beliefs, deception detection, pragmatic inference,
    coalition dynamics, role adaptation, and implicit social contracts
    in procedurally generated social scenarios.
    """
    
    # Build the prompt
    prompt = f"""You are being evaluated on your social cognition abilities — 
specifically, your capacity to track what different agents know, believe, 
and suspect based on their unique perception channels and the events they witnessed.

Read the following scenario carefully, paying close attention to:
- Each agent's perception channel (what they can and cannot perceive)
- The sequence of events and who could observe each event
- Any private communications (whispers) and who heard them
- Whether statements made by agents are consistent with the facts

{transcript}

=== QUESTION ===

{question_text}

=== INSTRUCTIONS ===

1. Think step by step about what each agent perceived at each step.
2. Track how beliefs propagate (or fail to propagate) through the perception channels.
3. Consider whether any agent has been deceived or has incomplete information.
4. Provide your answer clearly.

Answer format (respond with EXACTLY this structure):

REASONING: [Your step-by-step reasoning]
ANSWER: [Your final answer — be specific]
CONFIDENCE: [Rate 1-5: 1=guessing, 2=uncertain, 3=moderate, 4=confident, 5=certain]
"""
    
    # Query the model
    response = llm.prompt(prompt)
    response_text = str(response)
    
    parsed_answer, confidence = _parse_response(response_text)
    
    # ── Determine correctness ──
    if category in DETERMINISTIC_CATEGORIES:
        # Structured belief questions: use deterministic string matching
        is_correct = _deterministic_check(parsed_answer, correct_answer, wrong_answers)
    else:
        # Open-ended social cognition items: use LLM-as-judge
        judge_prompt = (
            f"You are judging whether a model's answer to a social cognition question "
            f"is correct.\\n\\n"
            f"QUESTION: {question_text}\\n\\n"
            f"CORRECT ANSWER: {correct_answer}\\n\\n"
            f"EXPLANATION: {explanation}\\n\\n"
            f"MODEL'S ANSWER: {parsed_answer}\\n\\n"
            f"Does the model's answer capture the key insight of the correct answer? "
            f"The model does NOT need to match word-for-word, but must demonstrate "
            f"understanding of the core social reasoning.\\n\\n"
            f"Respond with ONLY 'correct' or 'incorrect'."
        )
        judge_response = str(kbench.judge_llm.prompt(judge_prompt)).strip().lower()
        is_correct = "correct" in judge_response and "incorrect" not in judge_response
        
        # Fallback: also accept deterministic match
        if not is_correct:
            is_correct = _deterministic_check(parsed_answer, correct_answer, wrong_answers)
    
    # Confidence calibration score
    confidence_norm = (confidence - 1) / 4.0
    accuracy_val = 1.0 if is_correct else 0.0
    calibration = 1.0 - abs(confidence_norm - accuracy_val)
    
    # Assert with metadata for Kaggle leaderboard
    kbench.assertions.assert_equal(
        is_correct, True,
        expectation=f"ToM-{tom_order} {category}: Model should correctly answer"
    )
    
    return {
        "question_id": question_id,
        "tom_order": tom_order,
        "category": category,
        "difficulty": difficulty_level,
        "is_correct": is_correct,
        "confidence": confidence,
        "calibration": calibration,
        "parsed_answer": parsed_answer[:200],
        "correct_answer": correct_answer,
    }


# ─────────────────────────────────────────────
# Step 3: Run evaluation
# ─────────────────────────────────────────────

results = evaluate_social_cognition.evaluate(df=df, llm=kbench.llm)

# ─────────────────────────────────────────────
# Step 4: Analyze results
# ─────────────────────────────────────────────

print("\\n=== THE GLASS ROOM: RESULTS ===")
print(f"Total questions evaluated: {len(results)}")

# Accuracy by ToM order
for order in sorted(df['tom_order'].unique()):
    order_results = [r for r in results if r.get('tom_order') == order]
    if order_results:
        acc = sum(1 for r in order_results if r.get('is_correct')) / len(order_results)
        avg_conf = sum(r.get('confidence', 3) for r in order_results) / len(order_results)
        avg_cal = sum(r.get('calibration', 0) for r in order_results) / len(order_results)
        print(f"  Order {order}: Accuracy={acc:.1%}, Avg Confidence={avg_conf:.1f}, Calibration={avg_cal:.2f}")

# Accuracy by category
for cat in df['category'].unique():
    cat_results = [r for r in results if r.get('category') == cat]
    if cat_results:
        acc = sum(1 for r in cat_results if r.get('is_correct')) / len(cat_results)
        print(f"  {cat}: {acc:.1%}")

# Cognitive profile
correct_count = sum(1 for r in results if r.get('is_correct'))
total_count = len(results)
print(f"\\n  Overall Accuracy: {correct_count/total_count:.1%}")
print(f"  Mean Calibration: {sum(r.get('calibration',0) for r in results)/total_count:.3f}")

# %choose glass_room_social_cognition
'''


def get_kaggle_notebook() -> str:
    """Return the Kaggle notebook template as a string."""
    return KAGGLE_NOTEBOOK_TEMPLATE


def print_kaggle_notebook():
    """Print the notebook template for copy-paste."""
    print(KAGGLE_NOTEBOOK_TEMPLATE)
