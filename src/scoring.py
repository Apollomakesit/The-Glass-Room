"""
The Glass Room - Scoring Engine
=================================
Confidence-weighted scoring that measures both social cognition
accuracy AND metacognitive calibration.

Innovation: By asking models to rate their confidence alongside
their answers, we simultaneously measure:
1. Social Cognition: Can the model reason about beliefs?
2. Metacognition: Does the model know what it knows?

This produces a richer "cognitive profile" than accuracy alone,
directly addressing the DeepMind framework's call for
multi-faculty measurement.

Scoring Formula:
    Base Score = accuracy (0 or 1)
    Confidence Score = 1 - |confidence_normalized - accuracy|
    Calibration Score = correlation(confidence, accuracy) across items
    
    Final Score = 0.6 * accuracy + 0.25 * calibration + 0.15 * confidence_appropriateness
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional
from .question_generator import BenchmarkQuestion, QuestionCategory


@dataclass
class ModelResponse:
    """A model's response to a benchmark question."""
    question_id: str
    raw_answer: str                     # Model's raw text answer
    parsed_answer: Optional[str] = None # Extracted answer
    confidence: Optional[int] = None    # 1-5 self-reported confidence
    reasoning: str = ""                 # Model's chain of thought
    is_correct: Optional[bool] = None
    
    
@dataclass 
class QuestionScore:
    """Score for a single question."""
    question_id: str
    category: str
    tom_order: int
    difficulty: int
    is_correct: bool
    confidence: Optional[int]           # 1-5
    accuracy_score: float               # 0 or 1
    confidence_score: float             # 0 to 1 (calibration component)
    weighted_score: float               # Combined score
    explanation: str = ""


@dataclass
class BenchmarkResults:
    """Complete benchmark results for one model."""
    model_name: str
    total_questions: int = 0
    
    # Overall scores
    overall_accuracy: float = 0.0
    overall_calibration: float = 0.0    # Correlation between confidence and accuracy
    overall_weighted: float = 0.0
    
    # Scores by ToM order (the key discriminatory metric)
    accuracy_by_order: dict[int, float] = field(default_factory=dict)
    calibration_by_order: dict[int, float] = field(default_factory=dict)
    
    # Scores by category
    accuracy_by_category: dict[str, float] = field(default_factory=dict)
    
    # Cognitive profile
    cognitive_ceiling: int = 0          # Highest ToM order with >50% accuracy
    overconfidence_ratio: float = 0.0   # How often model is confident but wrong
    underconfidence_ratio: float = 0.0  # How often model is unconfident but right
    
    # Per-question details
    question_scores: list[QuestionScore] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "total_questions": self.total_questions,
            "overall_accuracy": round(self.overall_accuracy, 4),
            "overall_calibration": round(self.overall_calibration, 4),
            "overall_weighted": round(self.overall_weighted, 4),
            "accuracy_by_order": {k: round(v, 4) for k, v in self.accuracy_by_order.items()},
            "calibration_by_order": {k: round(v, 4) for k, v in self.calibration_by_order.items()},
            "accuracy_by_category": {k: round(v, 4) for k, v in self.accuracy_by_category.items()},
            "cognitive_ceiling": self.cognitive_ceiling,
            "overconfidence_ratio": round(self.overconfidence_ratio, 4),
            "underconfidence_ratio": round(self.underconfidence_ratio, 4),
        }


class ScoringEngine:
    """Scores model responses with confidence-weighted calibration."""
    
    def __init__(self):
        self.answer_matchers = {
            "exact": self._exact_match,
            "contains": self._contains_match,
            "semantic": self._semantic_match,
        }
    
    def score_responses(self, questions: list[BenchmarkQuestion],
                        responses: list[ModelResponse],
                        model_name: str = "unknown") -> BenchmarkResults:
        """Score all responses and generate a cognitive profile."""
        
        results = BenchmarkResults(model_name=model_name)
        results.total_questions = len(questions)
        
        # Match responses to questions
        response_map = {r.question_id: r for r in responses}
        
        question_scores = []
        
        for q in questions:
            resp = response_map.get(q.question_id)
            if resp is None:
                continue
            
            # Determine correctness
            is_correct = self._check_answer(q, resp)
            resp.is_correct = is_correct
            
            # Calculate confidence score
            confidence = resp.confidence if resp.confidence else 3  # Default middle
            confidence_norm = (confidence - 1) / 4.0  # Normalize to 0-1
            accuracy_val = 1.0 if is_correct else 0.0
            
            # Confidence appropriateness: penalize miscalibration
            confidence_score = 1.0 - abs(confidence_norm - accuracy_val)
            
            # Weighted score
            weighted = 0.7 * accuracy_val + 0.3 * confidence_score
            
            qs = QuestionScore(
                question_id=q.question_id,
                category=q.category.value,
                tom_order=q.tom_order,
                difficulty=q.difficulty_level,
                is_correct=is_correct,
                confidence=confidence,
                accuracy_score=accuracy_val,
                confidence_score=confidence_score,
                weighted_score=weighted,
            )
            question_scores.append(qs)
        
        results.question_scores = question_scores
        
        # Calculate aggregate metrics
        self._compute_aggregates(results)
        
        return results
    
    def _check_answer(self, question: BenchmarkQuestion, 
                       response: ModelResponse) -> bool:
        """Check if the model's response is correct.
        
        Uses a hierarchical matching strategy:
        1. Exact match against correct answer
        2. Contains match (correct answer appears in response)
        3. Exclusion check (no wrong answers appear first)
        """
        answer = (response.parsed_answer or response.raw_answer).strip().lower()
        correct = question.correct_answer.strip().lower()
        
        # Exact match
        if answer == correct:
            return True
        
        # Contains match
        if correct in answer:
            # Make sure no wrong answer also matches MORE prominently
            for wrong in question.wrong_answers:
                wrong_lower = wrong.strip().lower()
                if wrong_lower in answer:
                    # If wrong answer appears before correct answer, it's wrong
                    wrong_pos = answer.find(wrong_lower)
                    correct_pos = answer.find(correct)
                    if wrong_pos < correct_pos:
                        return False
            return True
        
        # Check for boolean questions
        if correct in ["yes", "no", "true", "false"]:
            if correct in answer.split()[:5]:  # Check first 5 words
                return True
        
        # Check for "unknown" answers
        if correct.startswith("unknown"):
            unknown_indicators = ["unknown", "don't know", "no information", 
                                  "cannot determine", "uncertain", "not enough information"]
            return any(ind in answer for ind in unknown_indicators)
        
        return False
    
    def _compute_aggregates(self, results: BenchmarkResults):
        """Compute aggregate metrics from question scores."""
        if not results.question_scores:
            return
        
        scores = results.question_scores
        
        # Overall accuracy
        correct_count = sum(1 for s in scores if s.is_correct)
        results.overall_accuracy = correct_count / len(scores)
        
        # Overall weighted score
        results.overall_weighted = sum(s.weighted_score for s in scores) / len(scores)
        
        # Accuracy by ToM order
        orders = set(s.tom_order for s in scores)
        for order in orders:
            order_scores = [s for s in scores if s.tom_order == order]
            if order_scores:
                results.accuracy_by_order[order] = (
                    sum(1 for s in order_scores if s.is_correct) / len(order_scores)
                )
        
        # Accuracy by category
        categories = set(s.category for s in scores)
        for cat in categories:
            cat_scores = [s for s in scores if s.category == cat]
            if cat_scores:
                results.accuracy_by_category[cat] = (
                    sum(1 for s in cat_scores if s.is_correct) / len(cat_scores)
                )
        
        # Calibration: correlation between confidence and accuracy
        results.overall_calibration = self._compute_calibration(scores)
        
        # Calibration by order
        for order in orders:
            order_scores = [s for s in scores if s.tom_order == order]
            if len(order_scores) >= 3:
                results.calibration_by_order[order] = self._compute_calibration(order_scores)
        
        # Cognitive ceiling: highest order with >50% accuracy
        results.cognitive_ceiling = 0
        for order in sorted(orders):
            if results.accuracy_by_order.get(order, 0) > 0.5:
                results.cognitive_ceiling = order
        
        # Overconfidence ratio: confident (4-5) but wrong
        confident_wrong = sum(
            1 for s in scores 
            if s.confidence and s.confidence >= 4 and not s.is_correct
        )
        confident_total = sum(1 for s in scores if s.confidence and s.confidence >= 4)
        results.overconfidence_ratio = (
            confident_wrong / confident_total if confident_total > 0 else 0
        )
        
        # Underconfidence ratio: unconfident (1-2) but right
        unconfident_right = sum(
            1 for s in scores 
            if s.confidence and s.confidence <= 2 and s.is_correct
        )
        unconfident_total = sum(1 for s in scores if s.confidence and s.confidence <= 2)
        results.underconfidence_ratio = (
            unconfident_right / unconfident_total if unconfident_total > 0 else 0
        )
    
    def _compute_calibration(self, scores: list[QuestionScore]) -> float:
        """Compute Pearson correlation between confidence and accuracy.
        
        Returns a value from -1 to 1:
        - 1.0 = perfectly calibrated
        - 0.0 = no relationship
        - -1.0 = inversely calibrated (overconfident on wrong answers)
        """
        if len(scores) < 3:
            return 0.0
        
        confidences = [s.confidence or 3 for s in scores]
        accuracies = [1.0 if s.is_correct else 0.0 for s in scores]
        
        n = len(scores)
        mean_c = sum(confidences) / n
        mean_a = sum(accuracies) / n
        
        # Covariance
        cov = sum((c - mean_c) * (a - mean_a) for c, a in zip(confidences, accuracies)) / n
        
        # Standard deviations
        std_c = math.sqrt(sum((c - mean_c) ** 2 for c in confidences) / n)
        std_a = math.sqrt(sum((a - mean_a) ** 2 for a in accuracies) / n)
        
        if std_c == 0 or std_a == 0:
            return 0.0
        
        return cov / (std_c * std_a)
    
    def _exact_match(self, answer: str, correct: str) -> bool:
        return answer.strip().lower() == correct.strip().lower()
    
    def _contains_match(self, answer: str, correct: str) -> bool:
        return correct.strip().lower() in answer.strip().lower()
    
    def _semantic_match(self, answer: str, correct: str) -> bool:
        """Placeholder for LLM-as-judge semantic matching."""
        return self._contains_match(answer, correct)
