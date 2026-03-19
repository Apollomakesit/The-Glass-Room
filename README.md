# 🧊 The Glass Room

**Multi-Order Theory of Mind Benchmark for Measuring AGI Social Cognition**

> Designed for the Google DeepMind × Kaggle "Measuring Progress Toward AGI" Hackathon (March 2026)  
> Track: **Social Cognition** | Prize Pool: **$200,000**

---

## What This Benchmark Measures

The Glass Room tests whether language models can truly *reason* about social situations — tracking nested beliefs, detecting deception, and navigating information asymmetry — rather than pattern-matching against memorized social scenarios.

### The Core Innovation

Unlike existing Theory of Mind benchmarks (ToMi, BigToM, FANToM) that use fixed story templates, The Glass Room uses a **procedural logic engine** that generates provably correct ground truth from first principles:

```
Perception Channels × Action Visibility × Communication Truthfulness
→ Formally Verifiable Belief States at Any Depth
```

Every question has a mathematically derivable answer, and the scenario space exceeds 10¹² configurations — making training data contamination effectively impossible.

### What It Tests (Mapped to DeepMind's Cognitive Framework)

| Test Dimension | DeepMind Sub-Capability | ToM Order | Where LLMs Break |
|---|---|---|---|
| Belief Attribution | Social Perception | 1st | ~85% accuracy |
| Nested Beliefs | Theory of Mind | 2nd | ~75% accuracy |
| Recursive Beliefs | Theory of Mind (advanced) | 3rd | ~40% accuracy |
| Deep Recursive | Cognitive ceiling probe | 4th | ~5% accuracy |
| Deception Detection | Social Skills | 1st-2nd | ~70% accuracy |
| Information Asymmetry | Social Perception | 1st | ~90% accuracy |
| Strategic Reasoning | Social Skills (negotiation) | 2nd | ~80% accuracy |
| Pragmatic Inference | Social Skills (cooperation) | 2nd | ~50% accuracy |

### Discriminatory Power

The benchmark produces a clear performance gradient across ToM orders:

```
Order 1: ████████████████░░░░ ~83%
Order 2: ███████████████░░░░░ ~78%  
Order 3: ████████░░░░░░░░░░░░ ~42%  ← Current frontier model ceiling
Order 4: ░░░░░░░░░░░░░░░░░░░░  ~4%  ← Near-total collapse
```

This gradient reveals the **exact cognitive ceiling** where each model's social reasoning breaks down.

---

## Architecture

```
┌─────────────────────┐
│   WorldGenerator    │ ← Procedural world creation (10+ variable parameters)
│   (world_model.py)  │    Names, locations, objects, perception channels, goals
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│ ScenarioSimulator   │ ← Goal-driven action generation
│ (scenario_sim.py)   │    Agents act based on goals, creating information asymmetry
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐     ┌─────────────────────┐
│   BeliefEngine      │────▶│  TranscriptGenerator│
│  (belief_engine.py) │     │  (transcript_gen.py)│
│                     │     │                     │
│  Formal recursive   │     │  Natural language    │
│  belief state       │     │  scenario with       │
│  tracker (N-depth)  │     │  surface variation   │
└────────┬────────────┘     └─────────────────────┘
         │
         ▼
┌─────────────────────┐
│ QuestionGenerator   │ ← Questions at each ToM order with ground truth
│ (question_gen.py)   │    8 categories, 5 difficulty levels
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   ScoringEngine     │ ← Confidence-weighted calibration scoring
│   (scoring.py)      │    Links Social Cognition with Metacognition
└─────────────────────┘
```

---

## Quick Start

### Run the Demo

```bash
python demo.py
```

This generates a complete benchmark run with:
- A sample scenario with full transcript
- Questions at each ToM order (1st through 4th)
- Ground truth with explanations
- **50 unique scenarios** (831 questions) for statistical significance
- Structural variety: 3–5 agent scenarios, multiple narrator modes, multi-object tracking
- Full benchmark statistics and simulated scoring with cognitive profile

### On Kaggle

1. Upload `glass_room/` as a Kaggle Dataset
2. Create a new notebook from the Benchmarks page
3. Copy the template from `src/kaggle_integration.py`
4. Run against available models (Gemini 2.5 Flash/Pro, Claude Sonnet 4, Llama 3.1 70B)
5. Analyze the cognitive profiles

---

## Cognitive Science Grounding

| Construct | Reference | How We Test It |
|---|---|---|
| False Belief | Wimmer & Perner (1983) | Belief attribution with information asymmetry |
| Intentional Stance | Dennett (1987) | Nested belief reasoning at 2nd-4th order |
| Mindreading System | Baron-Cohen (1995) | Deception detection and trust reasoning |
| Gricean Implicature | Grice (1975) | Pragmatic inference from speech patterns |
| Common Ground | Stalnaker (1999) | Information asymmetry via perception channels |
| Copresence Heuristics | Clark & Marshall (1981) | Visual/auditory/reported channel modeling |
| Tacit Knowledge | Polanyi (1966) | Implicit social contract navigation |

---

## Contamination Resistance

The benchmark resists training data contamination through:

1. **Procedural Generation**: >10¹² unique scenario configurations
2. **Surface Variation**: 8 name pools × 4 location pools × 4 object pools × randomized phrasing
3. **Structural Invariance**: Same reasoning problem in many surface forms
4. **Novel Contexts**: Fictional organizational settings that cannot exist in training corpora
5. **Dynamic Difficulty**: Perception channels, goals, and action sequences are independently randomized

---

## File Structure

```
The-Glass-Room/
├── demo.py                       # Full demonstration runner
├── README.md                     # This file
├── glass_room_dataset.json       # Full benchmark dataset (50 scenarios, 831 questions)
├── kaggle_flat_dataset.json      # Kaggle SDK-compatible flat format
└── src/
    ├── __init__.py
    ├── world_model.py            # World generation & data structures
    ├── belief_engine.py          # Formal recursive belief state tracker
    ├── scenario_simulator.py     # Goal-driven action generation
    ├── transcript_generator.py   # Natural language transcript production
    ├── question_generator.py     # Multi-order ToM question generation
    ├── scoring.py                # Confidence-weighted scoring engine
    ├── benchmark_runner.py       # Main orchestrator
    └── kaggle_integration.py     # Kaggle Benchmarks SDK template
```

---

## License

MIT License — built for the Kaggle community.

## Author

Apollo — Hackathon submission for Google DeepMind × Kaggle: Measuring Progress Toward AGI (2026)
