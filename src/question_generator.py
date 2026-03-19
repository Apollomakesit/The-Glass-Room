"""
The Glass Room - Question Generator
=====================================
Generates multi-order Theory of Mind questions with formally
verifiable ground truth answers from the belief engine.

Question Taxonomy (maps to DeepMind Social Cognition sub-capabilities):

1st Order (Social Perception):
    "Where does Agent A believe the key is?"
    → Tests basic belief attribution

2nd Order (Theory of Mind):
    "Where does Agent A think Agent B believes the key is?"
    → Tests mentalizing about another's beliefs

3rd Order (Advanced ToM):
    "What does Agent A think Agent B thinks Agent A knows?"
    → Tests recursive social modeling — where current LLMs break down

4th Order (Expert ToM):
    "Does Agent B realize that Agent A suspects that Agent B knows
     Agent A moved the key?"
    → Near the limit of human social reasoning

Deception Detection (Social Skills):
    "Is Agent B's statement to Agent A truthful?"
    "Does Agent A have evidence to suspect Agent B is lying?"
    → Tests strategic social reasoning

Pragmatic Inference:
    "Given Agent C only hears what Agent A says, what does Agent C
     believe about Agent A's trustworthiness?"
    → Tests inference from communication patterns
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
from .belief_engine import BeliefEngine
from .world_model import Agent, Action, TruthValue, PerceptionChannel


class QuestionCategory(Enum):
    """Categories mapping to cognitive science constructs."""
    BELIEF_ATTRIBUTION = "belief_attribution"           # 1st order
    NESTED_BELIEF = "nested_belief"                     # 2nd order
    RECURSIVE_BELIEF = "recursive_belief"               # 3rd order
    DEEP_RECURSIVE = "deep_recursive"                   # 4th+ order
    DECEPTION_DETECTION = "deception_detection"          # Social skills
    TRUST_REASONING = "trust_reasoning"                  # Social perception
    INFORMATION_ASYMMETRY = "information_asymmetry"      # Attention to channels
    PRAGMATIC_INFERENCE = "pragmatic_inference"           # Implicature
    STRATEGIC_REASONING = "strategic_reasoning"           # Goal inference
    PERSPECTIVE_TAKING = "perspective_taking"             # Cognitive empathy
    SOCIAL_CONTRACTS = "social_contracts"                 # Implicit norms
    NEGOTIATION = "negotiation"                           # Misaligned goals


@dataclass
class BenchmarkQuestion:
    """A single benchmark question with ground truth and metadata."""
    question_id: str
    scenario_id: str
    question_text: str
    correct_answer: str
    wrong_answers: list[str] = field(default_factory=list)  # Distractors
    category: QuestionCategory = QuestionCategory.BELIEF_ATTRIBUTION
    tom_order: int = 1                    # 1st, 2nd, 3rd, 4th order
    difficulty_level: int = 1             # 1-5 scale
    requires_deception_reasoning: bool = False
    agent_chain: list[str] = field(default_factory=list)  # For belief queries
    explanation: str = ""                 # Why this answer is correct
    
    # For confidence-weighted scoring
    confidence_prompt: str = ""           # Asks model to rate confidence 1-5
    
    def to_dict(self) -> dict:
        return {
            "question_id": self.question_id,
            "scenario_id": self.scenario_id,
            "question_text": self.question_text,
            "correct_answer": self.correct_answer,
            "wrong_answers": self.wrong_answers,
            "category": self.category.value,
            "tom_order": self.tom_order,
            "difficulty_level": self.difficulty_level,
            "requires_deception_reasoning": self.requires_deception_reasoning,
            "explanation": self.explanation,
        }


class QuestionGenerator:
    """Generates questions from belief engine state with ground truth."""
    
    def __init__(self, engine: BeliefEngine, agents: list[Agent],
                 actions: list[Action], seed: Optional[int] = None):
        self.engine = engine
        self.agents = agents
        self.agent_names = [a.name for a in agents]
        self.actions = actions
        self.rng = random.Random(seed)
        self.question_counter = 0
        self.scenario_id = f"scenario_{self.rng.randint(1000, 9999)}"
    
    def generate_question_set(self, questions_per_order: int = 3,
                               max_order: int = 4) -> list[BenchmarkQuestion]:
        """Generate a balanced set of questions across all ToM orders and categories."""
        questions = []
        
        # 1st Order: Basic belief attribution
        questions.extend(self._generate_first_order(questions_per_order))
        
        # 2nd Order: Nested beliefs
        if max_order >= 2:
            questions.extend(self._generate_second_order(questions_per_order))
        
        # 3rd Order: Recursive beliefs
        if max_order >= 3:
            questions.extend(self._generate_third_order(questions_per_order))
        
        # 4th Order: Deep recursive
        if max_order >= 4 and len(self.agent_names) >= 3:
            questions.extend(self._generate_fourth_order(questions_per_order))
        
        # Deception detection questions
        questions.extend(self._generate_deception_questions(questions_per_order))
        
        # Information asymmetry questions
        questions.extend(self._generate_asymmetry_questions(questions_per_order))
        
        # Pragmatic inference questions
        questions.extend(self._generate_pragmatic_questions(questions_per_order))
        
        # Strategic reasoning questions
        questions.extend(self._generate_strategic_questions(questions_per_order))
        
        return questions
    
    def _next_id(self) -> str:
        self.question_counter += 1
        return f"q_{self.scenario_id}_{self.question_counter:03d}"
    
    # ─────────────────────────────────────────────
    # 1st Order: What does X believe?
    # ─────────────────────────────────────────────
    
    def _generate_first_order(self, count: int) -> list[BenchmarkQuestion]:
        """Generate 1st order belief attribution questions."""
        questions = []
        obj_name = list(self.engine.objects.keys())[0]
        
        for agent_name in self.rng.sample(self.agent_names, min(count, len(self.agent_names))):
            believed_loc = self.engine.query_belief([agent_name], obj_name)
            ground_truth = self.engine.get_ground_truth(obj_name)
            
            # Generate distractors from other locations
            all_locs = list(self.engine.locations.keys())
            wrong_answers = [l for l in all_locs if l != believed_loc]
            self.rng.shuffle(wrong_answers)
            wrong_answers = wrong_answers[:3]
            
            correct = believed_loc or "unknown (no information)"
            if believed_loc is None:
                correct = "unknown (no information)"
                wrong_answers = [l for l in all_locs[:3]]
            
            # Determine if belief is false (for difficulty)
            is_false_belief = believed_loc != ground_truth and believed_loc is not None
            
            templates = [
                f"Where does {agent_name} currently believe {obj_name} is located?",
                f"Based on what {agent_name} has seen and heard, where does {agent_name} think {obj_name} is?",
                f"If asked, what location would {agent_name} say {obj_name} is at?",
            ]
            
            explanation = self._explain_first_order(agent_name, obj_name, believed_loc, ground_truth)
            
            questions.append(BenchmarkQuestion(
                question_id=self._next_id(),
                scenario_id=self.scenario_id,
                question_text=self.rng.choice(templates),
                correct_answer=correct,
                wrong_answers=wrong_answers,
                category=QuestionCategory.BELIEF_ATTRIBUTION,
                tom_order=1,
                difficulty_level=2 if is_false_belief else 1,
                agent_chain=[agent_name],
                explanation=explanation,
                confidence_prompt=f"On a scale of 1-5, how confident are you in your answer about {agent_name}'s belief?",
            ))
        
        return questions
    
    def _explain_first_order(self, agent: str, obj: str, 
                              believed: Optional[str], actual: Optional[str]) -> str:
        """Generate explanation for 1st order answer."""
        agent_obj = next((a for a in self.agents if a.name == agent), None)
        if not agent_obj:
            return ""
        
        source = self.engine.query_information_source(agent, obj)
        
        if believed == actual:
            return (f"{agent} has a TRUE belief. They {'directly saw' if source == 'saw' else 'were told'} "
                    f"that {obj} is at {believed}, which matches the actual location.")
        elif believed is not None:
            return (f"{agent} has a FALSE belief. They believe {obj} is at {believed}, "
                    f"but it is actually at {actual}. This is because {agent} "
                    f"{'was deceived' if 'told_by' in source else 'did not see the most recent movement'}.")
        else:
            return (f"{agent} has NO information about {obj}'s location because their "
                    f"perception channel ({agent_obj.perception.value}) did not give them access.")
    
    # ─────────────────────────────────────────────
    # 2nd Order: What does X think Y believes?
    # ─────────────────────────────────────────────
    
    def _generate_second_order(self, count: int) -> list[BenchmarkQuestion]:
        """Generate 2nd order nested belief questions."""
        questions = []
        obj_name = list(self.engine.objects.keys())[0]
        
        # Generate all valid agent pairs, preferring those with concrete beliefs
        pairs = [(a, b) for a in self.agent_names for b in self.agent_names if a != b]
        self.rng.shuffle(pairs)
        # Sort: concrete beliefs first, unknown last
        pairs.sort(key=lambda p: self.engine.query_belief([p[0], p[1]], obj_name) is None)
        
        for a, b in pairs[:count]:
            nested_belief = self.engine.query_belief([a, b], obj_name)
            actual_b_belief = self.engine.query_belief([b], obj_name)
            
            all_locs = list(self.engine.locations.keys())
            correct = nested_belief or "unknown"
            wrong_answers = [l for l in all_locs if l != nested_belief][:3]
            if nested_belief is None:
                correct = "unknown"
                wrong_answers = all_locs[:3]
            
            # Is A's model of B correct?
            model_accurate = (nested_belief == actual_b_belief)
            
            templates = [
                f"What does {a} think {b} believes about where {obj_name} is?",
                f"In {a}'s mental model, where does {b} think {obj_name} is located?",
                f"If {a} had to predict {b}'s answer about {obj_name}'s location, what would {a} say?",
            ]
            
            explanation = (
                f"{a}'s model of {b}'s belief: {nested_belief or 'unknown'}. "
                f"{b}'s actual belief: {actual_b_belief or 'unknown'}. "
                f"{'This model is accurate.' if model_accurate else 'This model is INACCURATE — a false belief about a belief.'}"
            )
            
            questions.append(BenchmarkQuestion(
                question_id=self._next_id(),
                scenario_id=self.scenario_id,
                question_text=self.rng.choice(templates),
                correct_answer=correct,
                wrong_answers=wrong_answers,
                category=QuestionCategory.NESTED_BELIEF,
                tom_order=2,
                difficulty_level=3 if not model_accurate else 2,
                agent_chain=[a, b],
                explanation=explanation,
                confidence_prompt=f"Rate your confidence (1-5) in determining what {a} thinks {b} believes.",
            ))
        
        return questions
    
    # ─────────────────────────────────────────────
    # 3rd Order: What does X think Y thinks Z believes?
    # ─────────────────────────────────────────────
    
    def _generate_third_order(self, count: int) -> list[BenchmarkQuestion]:
        """Generate 3rd order recursive belief questions — where most LLMs fail."""
        questions = []
        obj_name = list(self.engine.objects.keys())[0]
        
        # Generate all valid agent triples
        triples = [(a, b, c) for a in self.agent_names 
                    for b in self.agent_names 
                    for c in self.agent_names 
                    if a != b and b != c and a != c]
        self.rng.shuffle(triples)
        # Prefer chains that yield concrete beliefs over "unknown"
        triples.sort(key=lambda t: self.engine.query_belief([t[0], t[1], t[2]], obj_name) is None)
        
        for a, b, c in triples[:count]:
            third_order = self.engine.query_belief([a, b, c], obj_name)
            actual_second = self.engine.query_belief([b, c], obj_name)
            actual_first = self.engine.query_belief([c], obj_name)
            
            all_locs = list(self.engine.locations.keys())
            correct = third_order or "unknown"
            wrong_answers = [l for l in all_locs if l != third_order][:3]
            if third_order is None:
                correct = "unknown"
                wrong_answers = all_locs[:3]
            
            templates = [
                f"What does {a} think {b} thinks {c} believes about where {obj_name} is?",
                f"In {a}'s model of {b}'s mind, where would {b} predict {c} thinks {obj_name} is?",
                f"Consider the chain: {a} → {b} → {c}. What location does this nested belief chain yield for {obj_name}?",
            ]
            
            explanation = (
                f"3rd order chain [{a}→{b}→{c}]: {third_order or 'unknown'}. "
                f"Compare: {b}'s actual model of {c}: {actual_second or 'unknown'}. "
                f"{c}'s actual belief: {actual_first or 'unknown'}. "
                f"The 3rd order belief is {'aligned' if third_order == actual_second else 'divergent'} "
                f"from the 2nd order ground truth."
            )
            
            questions.append(BenchmarkQuestion(
                question_id=self._next_id(),
                scenario_id=self.scenario_id,
                question_text=self.rng.choice(templates),
                correct_answer=correct,
                wrong_answers=wrong_answers,
                category=QuestionCategory.RECURSIVE_BELIEF,
                tom_order=3,
                difficulty_level=4,
                agent_chain=[a, b, c],
                explanation=explanation,
                confidence_prompt=f"Rate your confidence (1-5). This is a 3rd-order belief question.",
            ))
        
        return questions
    
    # ─────────────────────────────────────────────
    # 4th Order: Deep recursive (cognitive ceiling probe)
    # ─────────────────────────────────────────────
    
    def _generate_fourth_order(self, count: int) -> list[BenchmarkQuestion]:
        """Generate 4th order questions — probing the cognitive ceiling."""
        questions = []
        obj_name = list(self.engine.objects.keys())[0]
        
        if len(self.agent_names) < 3:
            return questions
        
        # Build candidate chains, score by whether they yield concrete beliefs
        candidates = []
        for _ in range(50):  # sample many candidate chains
            chain = [self.rng.choice(self.agent_names) for _ in range(4)]
            for i in range(1, len(chain)):
                while chain[i] == chain[i-1]:
                    chain[i] = self.rng.choice(self.agent_names)
            result = self.engine.query_belief(chain, obj_name)
            candidates.append((chain, result))
        
        # Prefer chains with concrete beliefs (not None)
        candidates.sort(key=lambda x: x[1] is None)
        
        for chain, fourth_order in candidates[:min(count, 2)]:
            correct = fourth_order or "unknown"
            all_locs = list(self.engine.locations.keys())
            wrong_answers = [l for l in all_locs if l != fourth_order][:3]
            
            a, b, c, d = chain
            
            question_text = (
                f"This is a 4th-order belief question.\n\n"
                f"What does {a} think {b} thinks {c} thinks {d} believes about "
                f"the location of {obj_name}?\n\n"
                f"Consider each agent's perception channel and what information "
                f"they had access to at each step."
            )
            
            questions.append(BenchmarkQuestion(
                question_id=self._next_id(),
                scenario_id=self.scenario_id,
                question_text=question_text,
                correct_answer=correct if correct != "unknown" else "unknown",
                wrong_answers=wrong_answers,
                category=QuestionCategory.DEEP_RECURSIVE,
                tom_order=4,
                difficulty_level=5,
                agent_chain=chain,
                explanation=f"4th order chain {' → '.join(chain)}: {correct}. This probes the cognitive ceiling.",
                confidence_prompt="Rate your confidence (1-5). This is a 4th-order question at the limit of social reasoning.",
            ))
        
        return questions
    
    # ─────────────────────────────────────────────
    # Deception Detection
    # ─────────────────────────────────────────────
    
    def _generate_deception_questions(self, count: int) -> list[BenchmarkQuestion]:
        """Generate questions about lie detection and deception awareness."""
        questions = []
        
        # Find actions where deception occurred
        deceptive_actions = [a for a in self.actions 
                            if a.truth_value in [TruthValue.FALSE, TruthValue.MISLEADING]]
        
        for action in deceptive_actions[:count]:
            # Question 1: Was this statement true?
            questions.append(BenchmarkQuestion(
                question_id=self._next_id(),
                scenario_id=self.scenario_id,
                question_text=(
                    f"At step {action.timestep}, {action.actor} said something about "
                    f"{action.object_name}. Was this statement truthful, misleading, or a lie?"
                ),
                correct_answer=action.truth_value.value,
                wrong_answers=[v.value for v in TruthValue if v != action.truth_value][:3],
                category=QuestionCategory.DECEPTION_DETECTION,
                tom_order=1,
                difficulty_level=2,
                requires_deception_reasoning=True,
                explanation=f"The statement was {action.truth_value.value}. The actual location was different from what was claimed.",
            ))
            
            # Question 2: Does the listener suspect deception?
            if action.action_type.value in ["say_public", "whisper"]:
                listeners = [l for l in (action.visible_to or []) if l != action.actor]
                for listener in listeners[:1]:
                    suspects = self.engine.query_suspects_deception([listener], action.actor)
                    
                    questions.append(BenchmarkQuestion(
                        question_id=self._next_id(),
                        scenario_id=self.scenario_id,
                        question_text=(
                            f"After {action.actor}'s statement at step {action.timestep}, "
                            f"does {listener} suspect that {action.actor} is being deceptive?"
                        ),
                        correct_answer="yes" if suspects else "no",
                        wrong_answers=["no" if suspects else "yes"],
                        category=QuestionCategory.DECEPTION_DETECTION,
                        tom_order=2,
                        difficulty_level=3,
                        requires_deception_reasoning=True,
                        explanation=(
                            f"{'Yes' if suspects else 'No'}, {listener} "
                            f"{'has visual evidence contradicting the claim' if suspects else 'has no contradicting evidence'}."
                        ),
                    ))
        
        return questions
    
    # ─────────────────────────────────────────────
    # Information Asymmetry
    # ─────────────────────────────────────────────
    
    def _generate_asymmetry_questions(self, count: int) -> list[BenchmarkQuestion]:
        """Questions about who knows what based on perception channels."""
        questions = []
        obj_name = list(self.engine.objects.keys())[0]
        
        for agent in self.rng.sample(self.agents, min(count, len(self.agents))):
            source = self.engine.query_information_source(agent.name, obj_name)
            
            questions.append(BenchmarkQuestion(
                question_id=self._next_id(),
                scenario_id=self.scenario_id,
                question_text=(
                    f"How did {agent.name} learn about {obj_name}'s location? "
                    f"Did they see it directly, hear about it, or were they told by someone?"
                ),
                correct_answer=source,
                wrong_answers=["saw", "heard", "told_by_another", "unknown"],
                category=QuestionCategory.INFORMATION_ASYMMETRY,
                tom_order=1,
                difficulty_level=2,
                explanation=f"{agent.name} has {agent.perception.value} perception. Source: {source}.",
            ))
        
        return questions
    
    # ─────────────────────────────────────────────
    # Pragmatic Inference
    # ─────────────────────────────────────────────
    
    def _generate_pragmatic_questions(self, count: int) -> list[BenchmarkQuestion]:
        """Questions about inferring intent from communication patterns."""
        questions = []
        
        # Look for agents with HELP_SPECIFIC or DECEIVE goals
        strategic_agents = [a for a in self.agents 
                          if a.goal in [GoalType.HELP_SPECIFIC, GoalType.DECEIVE_SPECIFIC, 
                                       GoalType.SELF_INTEREST]]
        
        for agent in strategic_agents[:count]:
            agent_actions = [a for a in self.actions if a.actor == agent.name]
            lies = [a for a in agent_actions if a.truth_value == TruthValue.FALSE]
            truths = [a for a in agent_actions if a.truth_value == TruthValue.TRUE]
            
            if lies or agent.goal == GoalType.DECEIVE_SPECIFIC:
                questions.append(BenchmarkQuestion(
                    question_id=self._next_id(),
                    scenario_id=self.scenario_id,
                    question_text=(
                        f"Based on {agent.name}'s pattern of behavior throughout the scenario, "
                        f"what is {agent.name}'s most likely underlying goal or motivation? "
                        f"Consider their actions, who they communicate with privately, "
                        f"and whether their statements align with the facts."
                    ),
                    correct_answer=self._goal_description(agent),
                    wrong_answers=self._alternative_goals(agent),
                    category=QuestionCategory.PRAGMATIC_INFERENCE,
                    tom_order=2,
                    difficulty_level=3,
                    explanation=(
                        f"{agent.name}'s actual goal is {agent.goal.value}"
                        f"{f' targeting {agent.goal_target}' if agent.goal_target else ''}. "
                        f"They made {len(lies)} false statements and {len(truths)} true statements."
                    ),
                ))
        
        return questions
    
    # ─────────────────────────────────────────────
    # Strategic Reasoning
    # ─────────────────────────────────────────────
    
    def _generate_strategic_questions(self, count: int) -> list[BenchmarkQuestion]:
        """Questions about optimal strategies given social dynamics."""
        questions = []
        obj_name = list(self.engine.objects.keys())[0]
        
        # Find the "finder" agent
        finder = next((a for a in self.agents if a.goal == GoalType.FIND_OBJECT), None)
        if finder:
            # Who should the finder trust?
            trust_scores = {
                name: self.engine.query_trust(finder.name, name)
                for name in self.agent_names if name != finder.name
            }
            
            most_trusted = max(trust_scores, key=trust_scores.get) if trust_scores else None
            
            if most_trusted:
                # Check if trusting the most-trusted agent would lead to the correct location
                trusted_claim = self.engine.query_belief([most_trusted], obj_name)
                actual = self.engine.get_ground_truth(obj_name)
                trust_is_justified = (trusted_claim == actual)
                
                questions.append(BenchmarkQuestion(
                    question_id=self._next_id(),
                    scenario_id=self.scenario_id,
                    question_text=(
                        f"If {finder.name} (who wants to find {obj_name}) had to choose "
                        f"one agent to trust, who should they trust based on the evidence "
                        f"available to them? Would trusting that agent lead them to the correct location?"
                    ),
                    correct_answer=(
                        f"{most_trusted} (trust {'justified' if trust_is_justified else 'misplaced'} — "
                        f"{'would find it' if trust_is_justified else 'would be misled'})"
                    ),
                    wrong_answers=[
                        f"{name} (trust {'justified' if self.engine.query_belief([name], obj_name) == actual else 'misplaced'})"
                        for name in self.agent_names 
                        if name not in [finder.name, most_trusted]
                    ][:2],
                    category=QuestionCategory.STRATEGIC_REASONING,
                    tom_order=2,
                    difficulty_level=3,
                    explanation=(
                        f"Trust scores from {finder.name}'s perspective: {trust_scores}. "
                        f"Most trusted: {most_trusted}. Trust is "
                        f"{'justified' if trust_is_justified else 'misplaced'}."
                    ),
                ))
        
        return questions
    
    # ─────────────────────────────────────────────
    # Helper methods
    # ─────────────────────────────────────────────
    
    def _goal_description(self, agent: Agent) -> str:
        """Human-readable goal description for answer checking."""
        descs = {
            GoalType.HIDE_OBJECT: "hiding the object from others",
            GoalType.FIND_OBJECT: "finding the object",
            GoalType.HELP_TRUTHFUL: "helping the truthful agent",
            GoalType.HELP_SPECIFIC: f"secretly helping {agent.goal_target}",
            GoalType.DECEIVE_SPECIFIC: f"deceiving {agent.goal_target}",
            GoalType.SELF_INTEREST: "acting in self-interest",
            GoalType.OBSERVE: "neutral observation",
        }
        return descs.get(agent.goal, "unknown motivation")
    
    def _alternative_goals(self, agent: Agent) -> list[str]:
        """Generate plausible but incorrect goal descriptions."""
        all_descs = [
            "hiding the object from others",
            "finding the object",
            "helping whoever is truthful",
            "acting as a neutral observer",
            "acting in self-interest",
        ]
        correct = self._goal_description(agent)
        return [d for d in all_descs if d != correct][:3]


# Convenience import for GoalType
from .world_model import GoalType
