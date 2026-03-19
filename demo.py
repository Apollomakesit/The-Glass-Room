#!/usr/bin/env python3
"""
The Glass Room - Demo Runner
==============================
Generates a complete benchmark run and displays:
1. A sample scenario with transcript
2. Generated questions at each ToM order
3. Ground truth answers with explanations
4. Benchmark statistics
5. Sample Kaggle-ready dataset export
"""

import sys
import json
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.world_model import WorldGenerator, WorldConfig
from src.scenario_simulator import ScenarioSimulator
from src.transcript_generator import TranscriptGenerator
from src.question_generator import QuestionGenerator
from src.belief_engine import BeliefEngine
from src.scoring import ScoringEngine, ModelResponse
from src.benchmark_runner import GlassRoomBenchmark


def demo_single_scenario():
    """Generate and display a single scenario end-to-end."""
    
    print("=" * 70)
    print("THE GLASS ROOM — Single Scenario Demo")
    print("Multi-Order Theory of Mind Benchmark")
    print("=" * 70)
    
    # Generate a difficulty-3 scenario (moderate — with deception)
    config = WorldConfig(
        num_agents=3,
        num_locations=5,
        num_objects=1,
        num_actions=8,
        max_tom_order=4,
        allow_deception=True,
        allow_leaving=False,
        allow_whispering=True,
        difficulty_level=3,
        seed=2026,     # Reproducible
    )
    
    # Step 1: Generate world
    generator = WorldGenerator(config)
    world = generator.generate_world()
    
    print("\n📦 WORLD GENERATED")
    print(f"  Context: {world['context']}")
    print(f"  Agents:")
    for agent in world['agents']:
        print(f"    • {agent.name}: perception={agent.perception.value}, "
              f"goal={agent.goal.value}"
              f"{f', target={agent.goal_target}' if agent.goal_target else ''}")
    print(f"  Locations: {[l.name for l in world['locations']]}")
    print(f"  Objects: {[f'{o.name} at {o.location.name}' for o in world['objects']]}")
    
    # Step 2: Simulate
    simulator = ScenarioSimulator(world, seed=2026)
    actions = simulator.simulate()
    
    print(f"\n🎬 SIMULATION COMPLETE: {len(actions)} actions generated")
    
    # Step 3: Generate transcript
    transcript_gen = TranscriptGenerator(
        world['agents'], world['context'],
        narrator_mode="omniscient", seed=2026
    )
    transcript = transcript_gen.generate_full_scenario(
        actions, world['objects'], world['locations']
    )
    
    print("\n" + "─" * 70)
    print("📜 SCENARIO TRANSCRIPT")
    print("─" * 70)
    print(transcript)
    
    # Step 4: Generate questions
    engine = simulator.get_belief_engine()
    question_gen = QuestionGenerator(engine, world['agents'], actions, seed=2026)
    questions = question_gen.generate_question_set(
        questions_per_order=2,
        max_order=4,
    )
    
    print("\n" + "─" * 70)
    print(f"❓ GENERATED {len(questions)} QUESTIONS")
    print("─" * 70)
    
    for q in questions:
        order_emoji = {1: "🟢", 2: "🟡", 3: "🟠", 4: "🔴"}.get(q.tom_order, "⚪")
        print(f"\n{order_emoji} [{q.category.value}] ToM Order {q.tom_order} | Difficulty {q.difficulty_level}/5")
        print(f"   Q: {q.question_text}")
        print(f"   ✅ Correct: {q.correct_answer}")
        if q.wrong_answers:
            print(f"   ❌ Distractors: {q.wrong_answers[:3]}")
        if q.explanation:
            print(f"   📝 {q.explanation}")
    
    # Step 5: Show ground truth snapshot
    print("\n" + "─" * 70)
    print("🔍 GROUND TRUTH STATE (Final)")
    print("─" * 70)
    
    snapshot = engine.get_full_state_snapshot()
    print(f"  Actual object locations: {snapshot['ground_truth']}")
    print(f"  Actions processed: {snapshot['action_count']}")
    
    for agent_name, state in snapshot['agent_states'].items():
        print(f"\n  Agent '{agent_name}':")
        print(f"    Believes objects at: {state['object_locations']}")
        print(f"    Info sources: {state['information_source']}")
        print(f"    Trust levels: {state['trust_levels']}")
        print(f"    Suspects deception from: {[k for k,v in state['deception_suspicions'].items() if v]}")
    
    return questions


def demo_full_benchmark():
    """Generate the full benchmark and show statistics."""
    
    print("\n" + "=" * 70)
    print("THE GLASS ROOM — Full Benchmark Generation")
    print("=" * 70)
    
    benchmark = GlassRoomBenchmark(
        total_scenarios=50,          # 50 scenarios for statistical significance
        questions_per_scenario=3,
        max_tom_order=4,
        seed=42,
    )
    
    print("\n⏳ Generating benchmark scenarios...")
    scenarios = benchmark.generate_benchmark()
    
    stats = benchmark.get_statistics()
    
    print(f"\n📊 BENCHMARK STATISTICS")
    print(f"  Total scenarios: {stats['total_scenarios']}")
    print(f"  Total questions: {stats['total_questions']}")
    print(f"  Questions by ToM order:")
    for order, count in sorted(stats['questions_by_tom_order'].items()):
        print(f"    Order {order}: {count} questions")
    print(f"  Questions by category:")
    for cat, count in sorted(stats['questions_by_category'].items()):
        print(f"    {cat}: {count}")
    print(f"  Questions requiring deception reasoning: {stats['deception_questions']}")
    print(f"  Unique scenario seeds: {stats['unique_scenario_seeds']}")
    print(f"  Scenarios by agent count: {stats.get('scenarios_by_agent_count', {})}")
    print(f"  Scenarios by narrator mode: {stats.get('scenarios_by_narrator_mode', {})}")
    print(f"  Multi-object scenarios: {stats.get('multi_object_scenarios', 0)}")
    if 'answer_distribution' in stats:
        print(f"  Answer distribution: {stats['answer_distribution']}")
    
    # Export dataset
    script_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = benchmark.export_dataset(os.path.join(script_dir, "glass_room_dataset.json"))
    print(f"\n💾 Dataset exported to: {filepath}")
    
    # Export Kaggle format
    kaggle_data = benchmark.export_for_kaggle()
    kaggle_path = os.path.join(script_dir, "kaggle_flat_dataset.json")
    with open(kaggle_path, "w") as f:
        json.dump(kaggle_data, f, indent=2)
    print(f"💾 Kaggle flat dataset exported to: {kaggle_path}")
    
    # Show sample Kaggle row
    if kaggle_data:
        print(f"\n📋 Sample Kaggle row:")
        sample = kaggle_data[0]
        for key, val in sample.items():
            display_val = str(val)[:100] + "..." if len(str(val)) > 100 else str(val)
            print(f"    {key}: {display_val}")
    
    # Simulate model responses for scoring demo
    print("\n" + "─" * 70)
    print("🤖 SIMULATED SCORING DEMO")
    print("─" * 70)
    
    simulated_responses = []
    import random
    rng = random.Random(42)
    
    for q in benchmark.all_questions:
        # Simulate: correct on easy, wrong on hard (to show discriminatory power)
        if q.tom_order <= 2:
            correct_prob = 0.8
        elif q.tom_order == 3:
            correct_prob = 0.4
        else:
            correct_prob = 0.15
        
        is_correct_sim = rng.random() < correct_prob
        answer = q.correct_answer if is_correct_sim else (
            q.wrong_answers[0] if q.wrong_answers else "unknown"
        )
        
        # Simulate confidence (slightly overconfident on hard questions)
        if is_correct_sim:
            conf = rng.choice([3, 4, 4, 5])
        else:
            conf = rng.choice([2, 3, 3, 4])  # Overconfident sometimes
        
        simulated_responses.append(ModelResponse(
            question_id=q.question_id,
            raw_answer=answer,
            parsed_answer=answer,
            confidence=conf,
        ))
    
    results = benchmark.evaluate_model("simulated_frontier_model", simulated_responses)
    
    print(f"\n  Model: {results.model_name}")
    print(f"  Overall accuracy: {results.overall_accuracy:.1%}")
    print(f"  Overall calibration: {results.overall_calibration:.3f}")
    print(f"  Overall weighted score: {results.overall_weighted:.3f}")
    print(f"  Cognitive ceiling: Order {results.cognitive_ceiling}")
    print(f"  Overconfidence ratio: {results.overconfidence_ratio:.1%}")
    print(f"\n  Accuracy by ToM order (KEY METRIC):")
    for order in sorted(results.accuracy_by_order):
        acc = results.accuracy_by_order[order]
        bar = "█" * int(acc * 20) + "░" * (20 - int(acc * 20))
        print(f"    Order {order}: {bar} {acc:.0%}")
    
    print(f"\n  Accuracy by category:")
    for cat in sorted(results.accuracy_by_category):
        acc = results.accuracy_by_category[cat]
        print(f"    {cat}: {acc:.0%}")
    
    return results


if __name__ == "__main__":
    print("🧊 THE GLASS ROOM")
    print("   Multi-Order Theory of Mind Benchmark")
    print("   Social Cognition Track")
    print("   Google DeepMind × Kaggle: Measuring Progress Toward AGI")
    print()
    
    # Run single scenario demo
    questions = demo_single_scenario()
    
    # Run full benchmark demo
    results = demo_full_benchmark()
    
    print("\n" + "=" * 70)
    print("✅ DEMO COMPLETE")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Upload glass_room/ as a Kaggle dataset")
    print("  2. Create a new Kaggle Benchmarks notebook")
    print("  3. Use the template from src/kaggle_integration.py")
    print("  4. Run against available models (Gemini, Claude, Llama, DeepSeek)")
    print("  5. Write up results in the competition writeup")
