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
    total_scenarios=50,          # 50 unique scenarios
    questions_per_scenario=3,    # 3 questions per ToM order per scenario
    max_tom_order=4,             # Up to 4th order beliefs
    seed=42,                     # Reproducible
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

@kbench.task(name="glass_room_social_cognition")
def evaluate_social_cognition(llm, transcript: str, question_text: str,
                               correct_answer: str, tom_order: int,
                               category: str, question_id: str,
                               wrong_answers: str, explanation: str,
                               difficulty_level: int, scenario_id: str):
    """
    The Glass Room: Multi-Order Theory of Mind Benchmark
    
    Tests whether LLMs can track nested beliefs, detect deception,
    and reason about information asymmetry in procedurally generated
    social scenarios.
    
    Cognitive Science Grounding:
    - Theory of Mind (Wimmer & Perner, 1983; Baron-Cohen, 1995)  
    - Gricean Pragmatics (Grice, 1975)
    - Intentional Stance (Dennett, 1987)
    - Information Asymmetry (Stalnaker, 1999)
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
    
    # Parse the answer
    parsed_answer = ""
    confidence = 3
    
    if "ANSWER:" in response_text:
        answer_section = response_text.split("ANSWER:")[1]
        if "CONFIDENCE:" in answer_section:
            answer_section = answer_section.split("CONFIDENCE:")[0]
        parsed_answer = answer_section.strip().lower()
    else:
        parsed_answer = response_text.strip().lower()
    
    if "CONFIDENCE:" in response_text:
        conf_section = response_text.split("CONFIDENCE:")[1].strip()
        for ch in conf_section:
            if ch.isdigit() and 1 <= int(ch) <= 5:
                confidence = int(ch)
                break
    
    # Check correctness
    correct_lower = correct_answer.strip().lower()
    is_correct = (
        correct_lower in parsed_answer or
        parsed_answer == correct_lower or
        (correct_lower.startswith("unknown") and 
         any(w in parsed_answer for w in ["unknown", "don't know", "no information", "cannot determine"]))
    )
    
    # Also check that wrong answers don't dominate
    if is_correct:
        wrong_list = json.loads(wrong_answers)
        for wrong in wrong_list:
            wrong_lower = wrong.strip().lower()
            if wrong_lower in parsed_answer:
                wrong_pos = parsed_answer.find(wrong_lower)
                correct_pos = parsed_answer.find(correct_lower)
                if correct_pos < 0 or (wrong_pos >= 0 and wrong_pos < correct_pos):
                    is_correct = False
                    break
    
    # Confidence calibration score
    confidence_norm = (confidence - 1) / 4.0
    accuracy_val = 1.0 if is_correct else 0.0
    calibration = 1.0 - abs(confidence_norm - accuracy_val)
    
    # Assert with metadata for Kaggle leaderboard
    kbench.assertions.assert_equal(
        is_correct, True,
        expectation=f"ToM-{tom_order} {category}: Model should correctly answer"
    )
    
    # Return detailed results for analysis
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

# Evaluate across all scenarios and questions
results = evaluate_social_cognition.evaluate(df=df, llm=kbench.llm)

# ─────────────────────────────────────────────
# Step 4: Analyze results
# ─────────────────────────────────────────────

print("\\n=== THE GLASS ROOM: RESULTS ===")
print(f"Total questions evaluated: {len(results)}")

# Accuracy by ToM order (the key discriminatory metric)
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

# %choose glass_room_social_cognition
'''


def get_kaggle_notebook() -> str:
    """Return the Kaggle notebook template as a string."""
    return KAGGLE_NOTEBOOK_TEMPLATE


def print_kaggle_notebook():
    """Print the notebook template for copy-paste."""
    print(KAGGLE_NOTEBOOK_TEMPLATE)
