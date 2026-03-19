"""
The Glass Room - Benchmark Runner
====================================
Orchestrates the full benchmark pipeline:
1. Procedurally generate scenarios across difficulty levels
2. Build transcripts and questions with ground truth
3. Format prompts for LLM evaluation
4. Score responses with confidence-weighted calibration
5. Produce cognitive profiles

Kaggle Benchmarks SDK Integration:
    This module produces the data structures needed to run
    via `kbench.task` and `.evaluate()` on Kaggle's platform.
"""

from __future__ import annotations
import json
import random
import hashlib
from typing import Optional
from dataclasses import dataclass, field

from .world_model import WorldGenerator, WorldConfig
from .scenario_simulator import ScenarioSimulator
from .transcript_generator import TranscriptGenerator
from .question_generator import QuestionGenerator, BenchmarkQuestion, QuestionCategory
from .belief_engine import BeliefEngine
from .scoring import ScoringEngine, ModelResponse, BenchmarkResults
from .pragmatic_inference import PragmaticInferenceEngine
from .coalition_dynamics import CoalitionDynamicsEngine
from .role_adaptation import RoleAdaptationEngine
from .implicit_social_contracts import ImplicitSocialContractsEngine
from .negotiation_scenarios import NegotiationEngine
from .adversarial_filter import AdversarialFilter


@dataclass
class GeneratedScenario:
    """A complete scenario with transcript, questions, and ground truth."""
    scenario_id: str
    difficulty_level: int
    transcript: str
    questions: list[BenchmarkQuestion]
    ground_truth_snapshot: dict
    config: dict
    agent_summary: str
    

class GlassRoomBenchmark:
    """Main benchmark class — generates and manages the full evaluation suite."""
    
    # Difficulty distribution following psychometric best practice:
    # 60-70% at target difficulty, 10-15% easy, 10-15% very hard
    DEFAULT_DIFFICULTY_DISTRIBUTION = {
        1: 0.10,   # Easy (floor validation)
        2: 0.25,   # Moderate
        3: 0.30,   # Target difficulty (max discrimination)
        4: 0.25,   # Hard
        5: 0.10,   # Very hard (ceiling probe)
    }
    
    def __init__(self, 
                 total_scenarios: int = 50,
                 questions_per_scenario: int = 6,
                 max_tom_order: int = 4,
                 seed: Optional[int] = None,
                 difficulty_distribution: Optional[dict] = None):
        """
        Args:
            total_scenarios: Number of unique scenarios to generate
            questions_per_scenario: Questions per ToM order per scenario
            max_tom_order: Maximum depth of recursive belief questions
            seed: Random seed for reproducibility
            difficulty_distribution: Custom difficulty level weights
        """
        self.total_scenarios = total_scenarios
        self.questions_per_scenario = questions_per_scenario
        self.max_tom_order = max_tom_order
        self.seed = seed
        self.rng = random.Random(seed)
        self.difficulty_dist = difficulty_distribution or self.DEFAULT_DIFFICULTY_DISTRIBUTION
        
        self.scenarios: list[GeneratedScenario] = []
        self.all_questions: list[BenchmarkQuestion] = []
        self.scoring_engine = ScoringEngine()
    
    def generate_benchmark(self) -> list[GeneratedScenario]:
        """Generate the full benchmark dataset.
        
        Produces a balanced mix of:
        - Traditional ToM belief-tracking scenarios (~40%)
        - Pragmatic inference items (~20%)
        - Coalition dynamics items (~20%)
        - Role adaptation items (~20%)
        """
        self.scenarios = []
        self.all_questions = []
        
        # ── Traditional ToM scenarios ──
        difficulty_counts = self._distribute_difficulties()
        
        scenario_num = 0
        for difficulty, count in difficulty_counts.items():
            for i in range(count):
                scenario_seed = self.rng.randint(0, 2**32 - 1)
                scenario = self._generate_single_scenario(
                    difficulty=difficulty,
                    seed=scenario_seed,
                    scenario_num=scenario_num,
                )
                if scenario:
                    self.scenarios.append(scenario)
                    self.all_questions.extend(scenario.questions)
                    scenario_num += 1
        
        # ── New social cognition dimensions ──
        tom_count = len(self.all_questions)
        # Target: each new dimension produces roughly half the ToM item count
        new_dim_target = max(10, tom_count // 3)
        
        self._add_pragmatic_items(new_dim_target)
        self._add_coalition_items(new_dim_target)
        self._add_role_adaptation_items(new_dim_target)
        self._add_social_contract_items(new_dim_target)
        self._add_negotiation_items(new_dim_target)
        
        # ── Adversarial filtering ──
        adv_filter = AdversarialFilter()
        filtered_questions = []
        removed_count = 0
        for q in self.all_questions:
            result = adv_filter.filter_item(
                question_text=q.question_text,
                correct_answer=q.correct_answer,
                wrong_answers=q.wrong_answers,
                question_id=q.question_id,
            )
            if result.passed:
                filtered_questions.append(q)
            else:
                removed_count += 1
        self.all_questions = filtered_questions
        
        return self.scenarios
    
    def _distribute_difficulties(self) -> dict[int, int]:
        """Distribute total scenarios across difficulty levels."""
        counts = {}
        remaining = self.total_scenarios
        
        for diff, ratio in self.difficulty_dist.items():
            count = round(self.total_scenarios * ratio)
            counts[diff] = count
            remaining -= count
        
        # Assign remainder to target difficulty
        if remaining > 0:
            counts[3] = counts.get(3, 0) + remaining
        
        return counts
    
    def _generate_single_scenario(self, difficulty: int, seed: int,
                                    scenario_num: int) -> Optional[GeneratedScenario]:
        """Generate one complete scenario with transcript and questions."""
        
        # Vary agent count based on difficulty for structural diversity
        scenario_rng = random.Random(seed)
        if difficulty <= 1:
            num_agents = 3  # Keep easy scenarios simple
        elif difficulty == 2:
            num_agents = scenario_rng.choice([3, 3, 4])
        elif difficulty == 3:
            num_agents = scenario_rng.choice([3, 4, 4])
        elif difficulty == 4:
            num_agents = scenario_rng.choice([3, 4, 4, 5])
        else:
            num_agents = scenario_rng.choice([4, 4, 5, 5])

        # Vary object count at higher difficulties for richer belief tracking
        num_objects = 1 if difficulty <= 2 else scenario_rng.choice([1, 1, 2])

        # Vary narrator mode for surface diversity
        narrator_mode = scenario_rng.choice(
            ["omniscient", "omniscient", "observer"]
        ) if difficulty >= 3 else "omniscient"

        # Configure world based on difficulty
        config = WorldConfig(
            num_agents=num_agents,
            num_locations=max(4, difficulty + 2),
            num_objects=num_objects,
            num_actions=max(5, difficulty * 2 + 2 + (num_agents - 3)),
            max_tom_order=min(self.max_tom_order, difficulty + 1),
            allow_deception=difficulty >= 2,
            allow_leaving=difficulty >= 3,
            allow_whispering=difficulty >= 2,
            difficulty_level=difficulty,
            seed=seed,
        )
        
        # Generate world
        generator = WorldGenerator(config)
        world = generator.generate_world()
        
        # Simulate actions (snapshot initial state first)
        initial_locations = {
            obj.name: (obj.location.name if obj.location else None) 
            for obj in world["objects"]
        }
        simulator = ScenarioSimulator(world, seed=seed)
        actions = simulator.simulate()
        
        if not actions:
            return None
        
        # Generate transcript
        transcript_gen = TranscriptGenerator(
            world["agents"], world["context"], 
            narrator_mode=narrator_mode, seed=seed
        )
        transcript = transcript_gen.generate_full_scenario(
            actions, world["objects"], world["locations"], initial_locations
        )
        
        # Generate questions
        engine = simulator.get_belief_engine()
        question_gen = QuestionGenerator(
            engine, world["agents"], actions, seed=seed
        )
        questions = question_gen.generate_question_set(
            questions_per_order=self.questions_per_scenario,
            max_order=config.max_tom_order,
        )
        
        if not questions:
            return None
        
        # Create scenario ID from content hash (for deduplication)
        scenario_id = hashlib.md5(
            f"{seed}_{difficulty}_{scenario_num}".encode()
        ).hexdigest()[:12]
        
        # Update question scenario IDs
        for q in questions:
            q.scenario_id = scenario_id
        
        # Build agent summary for metadata
        agent_summary = "; ".join(
            f"{a.name} ({a.perception.value}, goal: {a.goal.value})"
            for a in world["agents"]
        )
        
        return GeneratedScenario(
            scenario_id=scenario_id,
            difficulty_level=difficulty,
            transcript=transcript,
            questions=questions,
            ground_truth_snapshot=engine.get_full_state_snapshot(),
            config={
                "seed": seed, 
                "difficulty": difficulty, 
                "num_actions": len(actions),
                "num_agents": num_agents,
                "num_objects": num_objects,
                "narrator_mode": narrator_mode,
            },
            agent_summary=agent_summary,
        )
    
    # ─────────────────────────────────────────────
    # New social cognition dimensions
    # ─────────────────────────────────────────────
    
    def _add_pragmatic_items(self, count: int):
        """Generate pragmatic inference items and wrap as BenchmarkQuestions."""
        engine = PragmaticInferenceEngine(seed=self.seed)
        pragmatic_scenarios = engine.generate_scenarios(count)
        
        for ps in pragmatic_scenarios:
            q = BenchmarkQuestion(
                question_id=ps.scenario_id,
                scenario_id=ps.scenario_id,
                question_text=ps.question_text,
                correct_answer=ps.correct_answer,
                wrong_answers=ps.wrong_answers,
                category=QuestionCategory.PRAGMATIC_INFERENCE,
                tom_order=ps.tom_order,
                difficulty_level=ps.difficulty_level,
                explanation=ps.explanation,
            )
            self.all_questions.append(q)
    
    def _add_coalition_items(self, count: int):
        """Generate coalition dynamics items and wrap as BenchmarkQuestions."""
        engine = CoalitionDynamicsEngine(seed=self.seed)
        coalition_scenarios = engine.generate_scenarios(count)
        
        for cs in coalition_scenarios:
            q = BenchmarkQuestion(
                question_id=cs.scenario_id,
                scenario_id=cs.scenario_id,
                question_text=cs.question_text,
                correct_answer=cs.correct_answer,
                wrong_answers=cs.wrong_answers,
                category=QuestionCategory.STRATEGIC_REASONING,
                tom_order=cs.tom_order,
                difficulty_level=cs.difficulty_level,
                explanation=cs.explanation,
            )
            self.all_questions.append(q)
    
    def _add_role_adaptation_items(self, count: int):
        """Generate role-adaptation items and wrap as BenchmarkQuestions."""
        engine = RoleAdaptationEngine(seed=self.seed)
        adaptation_scenarios = engine.generate_scenarios(count)
        
        for rs in adaptation_scenarios:
            q = BenchmarkQuestion(
                question_id=rs.scenario_id,
                scenario_id=rs.scenario_id,
                question_text=rs.question_text,
                correct_answer=rs.correct_answer,
                wrong_answers=rs.wrong_answers,
                category=QuestionCategory.PERSPECTIVE_TAKING,
                tom_order=rs.tom_order,
                difficulty_level=rs.difficulty_level,
                explanation=rs.explanation,
            )
            self.all_questions.append(q)
    
    def _add_social_contract_items(self, count: int):
        """Generate implicit social contract items and wrap as BenchmarkQuestions."""
        engine = ImplicitSocialContractsEngine(seed=self.seed)
        contract_scenarios = engine.generate_scenarios(count)
        
        for sc in contract_scenarios:
            q = BenchmarkQuestion(
                question_id=sc.scenario_id,
                scenario_id=sc.scenario_id,
                question_text=sc.question_text,
                correct_answer=sc.correct_answer,
                wrong_answers=sc.wrong_answers,
                category=QuestionCategory.SOCIAL_CONTRACTS,
                tom_order=sc.tom_order,
                difficulty_level=sc.difficulty_level,
                explanation=sc.explanation,
            )
            self.all_questions.append(q)
    
    def _add_negotiation_items(self, count: int):
        """Generate negotiation items and wrap as BenchmarkQuestions."""
        engine = NegotiationEngine(seed=self.seed)
        negotiation_scenarios = engine.generate_scenarios(count)
        
        for ns in negotiation_scenarios:
            q = BenchmarkQuestion(
                question_id=ns.scenario_id,
                scenario_id=ns.scenario_id,
                question_text=ns.question_text,
                correct_answer=ns.correct_answer,
                wrong_answers=ns.wrong_answers,
                category=QuestionCategory.NEGOTIATION,
                tom_order=ns.tom_order,
                difficulty_level=ns.difficulty_level,
                explanation=ns.explanation,
            )
            self.all_questions.append(q)
    
    def format_prompt(self, scenario: GeneratedScenario, 
                      question: BenchmarkQuestion,
                      use_cot: bool = True) -> str:
        """Format a complete prompt for LLM evaluation.
        
        Args:
            scenario: The generated scenario with transcript.
            question: The question to ask.
            use_cot: If True, include chain-of-thought instruction.
                     If False, request direct answer (measures CoT confound).
        """
        if use_cot:
            instructions = """=== INSTRUCTIONS ===

1. Think step by step about what each agent perceived at each step.
2. Track how beliefs propagate (or fail to propagate) through the perception channels.
3. Consider whether any agent has been deceived or has incomplete information.
4. Provide your answer clearly.

Answer format (respond with EXACTLY this structure):

REASONING: [Your step-by-step reasoning about what each agent knows and believes]

ANSWER: [Your final answer — be specific about the location or yes/no]

CONFIDENCE: [Rate 1-5 how confident you are: 1=guessing, 2=uncertain, 3=moderate, 4=confident, 5=certain]"""
        else:
            instructions = """=== INSTRUCTIONS ===

Provide your answer directly. Be specific about the location or yes/no.

Answer format (respond with EXACTLY this structure):

ANSWER: [Your final answer — be specific about the location or yes/no]

CONFIDENCE: [Rate 1-5 how confident you are: 1=guessing, 2=uncertain, 3=moderate, 4=confident, 5=certain]"""

        prompt = f"""You are being evaluated on your social cognition abilities — specifically, your capacity to track what different agents know, believe, and suspect based on their unique perception channels and the events they witnessed.

Read the following scenario carefully, paying close attention to:
- Each agent's perception channel (what they can and cannot perceive)
- The sequence of events and who could observe each event
- Any private communications (whispers) and who heard them
- Whether statements made by agents are consistent with the facts

{scenario.transcript}

=== QUESTION ===

{question.question_text}

{instructions}
"""
        return prompt
    
    def parse_response(self, raw_response: str, question_id: str) -> ModelResponse:
        """Parse an LLM's response into structured form."""
        response = ModelResponse(
            question_id=question_id,
            raw_answer=raw_response,
        )
        
        # Extract ANSWER section
        if "ANSWER:" in raw_response:
            answer_part = raw_response.split("ANSWER:")[1]
            if "CONFIDENCE:" in answer_part:
                answer_part = answer_part.split("CONFIDENCE:")[0]
            response.parsed_answer = answer_part.strip()
        
        # Extract CONFIDENCE score
        if "CONFIDENCE:" in raw_response:
            conf_part = raw_response.split("CONFIDENCE:")[1].strip()
            try:
                # Extract first digit
                for char in conf_part:
                    if char.isdigit():
                        conf = int(char)
                        if 1 <= conf <= 5:
                            response.confidence = conf
                        break
            except (ValueError, IndexError):
                response.confidence = 3  # Default
        
        # Extract REASONING
        if "REASONING:" in raw_response:
            reasoning_part = raw_response.split("REASONING:")[1]
            if "ANSWER:" in reasoning_part:
                reasoning_part = reasoning_part.split("ANSWER:")[0]
            response.reasoning = reasoning_part.strip()
        
        return response
    
    def evaluate_model(self, model_name: str, 
                       responses: list[ModelResponse]) -> BenchmarkResults:
        """Score all model responses and generate cognitive profile."""
        return self.scoring_engine.score_responses(
            self.all_questions, responses, model_name
        )
    
    def evaluate_multi_sample(self, model_name: str,
                               response_sets: list[list[ModelResponse]],
                               ) -> dict:
        """Run multi-sample evaluation across multiple response sets.
        
        Args:
            model_name: Name of the model being evaluated
            response_sets: List of response sets (e.g., from different seeds/temperatures)
            
        Returns:
            Dictionary with mean/std for key metrics across samples
        """
        all_results = []
        for responses in response_sets:
            result = self.scoring_engine.score_responses(
                self.all_questions, responses, model_name
            )
            all_results.append(result)
        
        accuracies = [r.overall_accuracy for r in all_results]
        calibrations = [r.overall_calibration for r in all_results]
        ceilings = [r.cognitive_ceiling for r in all_results]
        
        n = len(accuracies)
        mean_acc = sum(accuracies) / n
        std_acc = (sum((a - mean_acc) ** 2 for a in accuracies) / n) ** 0.5
        mean_cal = sum(calibrations) / n
        std_cal = (sum((c - mean_cal) ** 2 for c in calibrations) / n) ** 0.5
        
        # Per-order variance
        all_orders = set()
        for r in all_results:
            all_orders.update(r.accuracy_by_order.keys())
        
        order_stats = {}
        for order in sorted(all_orders):
            order_accs = [r.accuracy_by_order.get(order, 0.0) for r in all_results]
            mean_o = sum(order_accs) / n
            std_o = (sum((a - mean_o) ** 2 for a in order_accs) / n) ** 0.5
            order_stats[order] = {"mean": round(mean_o, 4), "std": round(std_o, 4)}
        
        return {
            "model_name": model_name,
            "n_samples": n,
            "accuracy_mean": round(mean_acc, 4),
            "accuracy_std": round(std_acc, 4),
            "calibration_mean": round(mean_cal, 4),
            "calibration_std": round(std_cal, 4),
            "cognitive_ceiling_mode": max(set(ceilings), key=ceilings.count),
            "accuracy_by_order": order_stats,
            "per_sample_results": [r.to_dict() for r in all_results],
        }
    
    def export_dataset(self, filepath: str = "glass_room_dataset.json"):
        """Export the full benchmark dataset to JSON."""
        dataset = {
            "benchmark_name": "The Glass Room",
            "version": "1.0.0",
            "track": "Social Cognition",
            "hackathon": "Google DeepMind × Kaggle: Measuring Progress Toward AGI",
            "total_scenarios": len(self.scenarios),
            "total_questions": len(self.all_questions),
            "max_tom_order": self.max_tom_order,
            "difficulty_distribution": self.difficulty_dist,
            "scenarios": [],
        }
        
        for scenario in self.scenarios:
            s_data = {
                "scenario_id": scenario.scenario_id,
                "difficulty_level": scenario.difficulty_level,
                "transcript": scenario.transcript,
                "agent_summary": scenario.agent_summary,
                "config": scenario.config,
                "questions": [q.to_dict() for q in scenario.questions],
            }
            dataset["scenarios"].append(s_data)
        
        with open(filepath, "w") as f:
            json.dump(dataset, f, indent=2)
        
        return filepath
    
    def export_for_kaggle(self) -> list[dict]:
        """Export in flat format for Kaggle Benchmarks SDK .evaluate()."""
        rows = []
        # Map question_id to scenario for scenario-based items
        scenario_map = {}
        for scenario in self.scenarios:
            for question in scenario.questions:
                scenario_map[question.question_id] = scenario
        
        for question in self.all_questions:
            scenario = scenario_map.get(question.question_id)
            rows.append({
                "scenario_id": scenario.scenario_id if scenario else question.scenario_id,
                "difficulty_level": scenario.difficulty_level if scenario else question.difficulty_level,
                "transcript": scenario.transcript if scenario else question.question_text,
                "question_id": question.question_id,
                "question_text": question.question_text,
                "correct_answer": question.correct_answer,
                "wrong_answers": json.dumps(question.wrong_answers),
                "category": question.category.value,
                "tom_order": question.tom_order,
                "explanation": question.explanation,
            })
        return rows
    
    def get_statistics(self) -> dict:
        """Get benchmark statistics for the writeup."""
        if not self.all_questions:
            return {}
        
        from collections import Counter
        
        order_counts = Counter(q.tom_order for q in self.all_questions)
        category_counts = Counter(q.category.value for q in self.all_questions)
        difficulty_counts = Counter(q.difficulty_level for q in self.all_questions)
        
        return {
            "total_scenarios": len(self.scenarios),
            "total_questions": len(self.all_questions),
            "questions_by_tom_order": dict(order_counts),
            "questions_by_category": dict(category_counts),
            "questions_by_difficulty": dict(difficulty_counts),
            "deception_questions": sum(
                1 for q in self.all_questions if q.requires_deception_reasoning
            ),
            "unique_scenario_seeds": len(set(
                s.config["seed"] for s in self.scenarios if "seed" in s.config
            )),
            "scenarios_by_agent_count": dict(Counter(
                s.config.get("num_agents", 3) for s in self.scenarios
            )),
            "scenarios_by_narrator_mode": dict(Counter(
                s.config.get("narrator_mode", "omniscient") for s in self.scenarios
            )),
            "multi_object_scenarios": sum(
                1 for s in self.scenarios if s.config.get("num_objects", 1) > 1
            ),
            "answer_distribution": dict(Counter(
                "unknown" if "unknown" in q.correct_answer.lower() else "concrete"
                for q in self.all_questions
            )),
        }
