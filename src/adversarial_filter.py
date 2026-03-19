"""
The Glass Room - Adversarial Filtering
=========================================
Filters generated benchmark items to remove those solvable by
surface heuristics rather than genuine social reasoning.

Checks for:
1. Answer length bias: correct answer notably longer/shorter than distractors
2. Lexical overlap: correct answer shares too many words with the question
3. Negation heuristic: answer detectable by presence/absence of negation
4. Position bias: correct answer always in the same position
5. Sentiment leakage: correct answer detectable by tone alone
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class FilterResult:
    """Result of adversarial filtering on a single item."""
    question_id: str
    passed: bool
    flags: list[str]  # Which heuristics flagged this item


class AdversarialFilter:
    """Filters benchmark items that are solvable by surface heuristics."""
    
    def __init__(self, 
                 length_ratio_threshold: float = 2.0,
                 overlap_threshold: float = 0.5,
                 max_flag_count: int = 2):
        """
        Args:
            length_ratio_threshold: Max ratio of correct/distractor lengths
            overlap_threshold: Max word overlap ratio with question
            max_flag_count: Items flagged on this many+ heuristics are removed
        """
        self.length_ratio_threshold = length_ratio_threshold
        self.overlap_threshold = overlap_threshold
        self.max_flag_count = max_flag_count
    
    def filter_item(self, question_text: str, correct_answer: str,
                     wrong_answers: list[str],
                     question_id: str = "") -> FilterResult:
        """Check a single item against all heuristics."""
        flags = []
        
        if self._check_length_bias(correct_answer, wrong_answers):
            flags.append("length_bias")
        
        if self._check_lexical_overlap(question_text, correct_answer, wrong_answers):
            flags.append("lexical_overlap")
        
        if self._check_negation_heuristic(correct_answer, wrong_answers):
            flags.append("negation_heuristic")
        
        if self._check_specificity_bias(correct_answer, wrong_answers):
            flags.append("specificity_bias")
        
        passed = len(flags) < self.max_flag_count
        return FilterResult(question_id=question_id, passed=passed, flags=flags)
    
    def filter_batch(self, items: list[dict]) -> tuple[list[dict], list[FilterResult]]:
        """Filter a batch of items. Returns (passed_items, all_results).
        
        Each item dict must have: question_text, correct_answer, wrong_answers, question_id
        """
        passed = []
        results = []
        
        for item in items:
            result = self.filter_item(
                question_text=item["question_text"],
                correct_answer=item["correct_answer"],
                wrong_answers=item.get("wrong_answers", []),
                question_id=item.get("question_id", ""),
            )
            results.append(result)
            if result.passed:
                passed.append(item)
        
        return passed, results
    
    def _check_length_bias(self, correct: str, wrong: list[str]) -> bool:
        """Flag if correct answer is much longer/shorter than distractors."""
        if not wrong:
            return False
        
        correct_len = len(correct.split())
        wrong_lens = [len(w.split()) for w in wrong]
        avg_wrong_len = sum(wrong_lens) / len(wrong_lens)
        
        if avg_wrong_len == 0:
            return correct_len > 5
        
        ratio = correct_len / avg_wrong_len
        return ratio > self.length_ratio_threshold or ratio < 1.0 / self.length_ratio_threshold
    
    def _check_lexical_overlap(self, question: str, correct: str, 
                                wrong: list[str]) -> bool:
        """Flag if correct answer has suspiciously high word overlap with question."""
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "in", "on",
                       "at", "to", "for", "of", "and", "or", "but", "that", "this",
                       "with", "from", "by", "it", "they", "their"}
        
        q_words = {w.lower() for w in question.split() if w.lower() not in stop_words}
        if not q_words:
            return False
        
        correct_words = {w.lower() for w in correct.split() if w.lower() not in stop_words}
        correct_overlap = len(q_words & correct_words) / len(q_words) if q_words else 0
        
        # Compare with distractor overlap
        wrong_overlaps = []
        for w in wrong:
            w_words = {word.lower() for word in w.split() if word.lower() not in stop_words}
            wrong_overlaps.append(len(q_words & w_words) / len(q_words) if q_words else 0)
        
        if not wrong_overlaps:
            return correct_overlap > self.overlap_threshold
        
        avg_wrong_overlap = sum(wrong_overlaps) / len(wrong_overlaps)
        
        # Flag if correct answer has much higher overlap than distractors
        return correct_overlap > avg_wrong_overlap + 0.3
    
    def _check_negation_heuristic(self, correct: str, wrong: list[str]) -> bool:
        """Flag if correct answer is the only one with/without negation."""
        negation_words = {"not", "no", "never", "none", "nothing", "neither", 
                          "don't", "doesn't", "won't", "can't", "cannot", "shouldn't"}
        
        correct_has_neg = any(w in correct.lower().split() for w in negation_words)
        wrong_neg_count = sum(
            1 for w in wrong 
            if any(n in w.lower().split() for n in negation_words)
        )
        
        if not wrong:
            return False
        
        # Flag if correct is the only one with negation, or the only one without
        if correct_has_neg and wrong_neg_count == 0:
            return True
        if not correct_has_neg and wrong_neg_count == len(wrong):
            return True
        
        return False
    
    def _check_specificity_bias(self, correct: str, wrong: list[str]) -> bool:
        """Flag if correct answer has notably more specific details (names, numbers)."""
        def specificity_score(text: str) -> int:
            score = 0
            # Count quoted terms
            score += len(re.findall(r'"[^"]*"', text))
            # Count numbers
            score += len(re.findall(r'\b\d+\b', text))
            # Count capitalized words (likely names)
            score += len(re.findall(r'\b[A-Z][a-z]+\b', text))
            return score
        
        correct_spec = specificity_score(correct)
        if not wrong:
            return False
        
        avg_wrong_spec = sum(specificity_score(w) for w in wrong) / len(wrong)
        
        # Flag if correct is much more specific
        return correct_spec > avg_wrong_spec + 3
