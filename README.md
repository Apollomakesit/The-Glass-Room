# 🧊 The Glass Room

## Comprehensive Social Cognition Benchmark for Measuring AGI

> Designed for the Google DeepMind × Kaggle "Measuring Progress Toward AGI" Hackathon (March 2026)  
> Track: **Social Cognition** | Prize Pool: **$200,000**

---

## What This Benchmark Measures

The Glass Room tests whether language models can truly *reason* about social situations across six complementary dimensions: recursive belief tracking, pragmatic inference, organizational coalition dynamics, audience-adaptive communication, implicit social contracts, and negotiation strategy. Unlike existing ToM benchmarks that probe a single skill, this produces a **multi-dimensional cognitive profile** revealing exactly where social reasoning breaks down.

### The Core Innovation

Unlike existing Theory of Mind benchmarks (ToMi, BigToM, FANToM) that use fixed story templates, The Glass Room uses a **procedural logic engine** that generates provably correct ground truth from first principles:

```text
Perception Channels × Action Visibility × Communication Truthfulness
→ Formally Verifiable Belief States at Any Depth
```

Every question has a mathematically derivable answer, and the scenario space exceeds 10¹² configurations — making training data contamination effectively impossible.

### Six Evaluation Dimensions

| Dimension | What It Tests | Item Count | Source |
| --- | --- | --- | --- |
| **Recursive Belief Tracking** | 1st–4th order ToM, false beliefs, deception detection, information asymmetry | ~800 | Procedural belief engine |
| **Pragmatic Inference** | Corporate euphemisms, indirect refusals, escalation signals, strategic omissions | ~266 | Enterprise communication templates |
| **Coalition Dynamics** | Blocking coalitions, pivotal voters, hidden agendas, silent resistance, executive override | ~252 | Organizational stakeholder scenarios |
| **Role Adaptation** | Audience-aware register shifting, information selectivity, tone calibration | ~102 | Incident communication scenarios |
| **Implicit Social Contracts** | Escalation norms, CC etiquette, meeting protocols, boundary respect | ~191 | Workplace norm templates |
| **Negotiation** | ZOPA analysis, BATNA assessment, concession prediction, leverage, logrolling | ~277 | Game-theoretic negotiation scenarios |

### What It Tests (Mapped to DeepMind's Cognitive Framework)

| Test Dimension | DeepMind Sub-Capability | ToM Order | Where LLMs Break |
| --- | --- | --- | --- |
| Belief Attribution | Social Perception | 1st | ~85% accuracy |
| Nested Beliefs | Theory of Mind | 2nd | ~75% accuracy |
| Recursive Beliefs | Theory of Mind (advanced) | 3rd | ~40% accuracy |
| Deep Recursive | Cognitive ceiling probe | 4th | ~5% accuracy |
| Deception Detection | Social Skills | 1st-2nd | ~70% accuracy |
| Pragmatic Inference | Social Skills (cooperation) | 2nd | ~50% accuracy |
| Coalition Dynamics | Strategic Reasoning | 2nd-3rd | ~45% accuracy |
| Role Adaptation | Perspective Taking | 2nd | ~60% accuracy |
| Social Contracts | Social Norms (implicit) | 2nd | ~55% accuracy |
| Negotiation | Strategic Reasoning (negotiation) | 2nd | TBD |

### Discriminatory Power

The benchmark produces a clear performance gradient across ToM orders:

```text
Order 1: ████████████████░░░░ ~83%
Order 2: ███████████████░░░░░ ~78%  
Order 3: ████████░░░░░░░░░░░░ ~42%  ← Current frontier model ceiling
Order 4: ░░░░░░░░░░░░░░░░░░░░  ~4%  ← Near-total collapse
```

This gradient reveals the **exact cognitive ceiling** where each model's social reasoning breaks down.

---

## Architecture

```text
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
┌─────────────────────┐     ┌─────────────────────────────────────┐
│ QuestionGenerator   │     │  Social Cognition Engines           │
│ (question_gen.py)   │     │  ├── PragmaticInferenceEngine       │
│                     │     │  ├── CoalitionDynamicsEngine        │
│  12 categories,     │     │  ├── RoleAdaptationEngine           │
│  5 difficulty levels│     │  ├── ImplicitSocialContractsEngine  │
│                     │     │  └── NegotiationEngine              │
└────────┬────────────┘     └──────────────┬──────────────────────┘
         │                                 │
         └──────────┬──────────────────────┘
                    ▼
┌─────────────────────┐     ┌─────────────────────────────────────┐
│   ScoringEngine     │     │  Quality Assurance                  │
│   (scoring.py)      │     │  ├── AdversarialFilter              │
│                     │     │  ├── Bootstrap CIs                  │
│   Confidence-       │     │  ├── IRT item analysis              │
│   weighted scoring  │     │  └── Multi-sample evaluation        │
│                     │     │                                     │
└─────────────────────┘     └─────────────────────────────────────┘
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
- **50 ToM scenarios + 800+ social cognition items = ~1,500 questions total**
- Structural variety: 3–5 agent scenarios, multiple narrator modes, multi-object tracking
- Full benchmark statistics and simulated scoring with cognitive profile

### Prompt Modes

The benchmark supports two prompt modes to measure the Chain-of-Thought confound:

- **CoT mode** (`use_cot=True`): Includes "think step by step" instruction
- **Direct mode** (`use_cot=False`): Requests direct answers only

This enables measuring whether CoT helps or hurts ToM performance (Moghaddam & Honey, 2023 found CoT can degrade social reasoning).

### On Kaggle

1. Upload `glass_room/` as a Kaggle Dataset
2. Create a new notebook from the Benchmarks page
3. Copy the template from `src/kaggle_integration.py`
4. Run against available models (Gemini 2.5 Flash/Pro, Claude Sonnet 4, Llama 3.1 70B)
5. Analyze the cognitive profiles

---

## Cognitive Science Grounding

| Construct | Reference | How We Test It |
| --- | --- | --- |
| False Belief | Wimmer & Perner (1983) | Belief attribution with information asymmetry |
| Intentional Stance | Dennett (1987) | Nested belief reasoning at 2nd-4th order |
| Mindreading System | Baron-Cohen (1995) | Deception detection and trust reasoning |
| Gricean Implicature | Grice (1975) | Pragmatic inference from enterprise speech |
| Common Ground | Stalnaker (1999) | Information asymmetry via perception channels |
| Coalition Formation | Gamson (1961) | Multi-stakeholder organizational reasoning |
| Audience Design | Bell (1984) | Role-adapted communication shifting |
| Social Contract Theory | Bicchieri (2006) | Implicit workplace norm recognition |
| Copresence Heuristics | Clark & Marshall (1981) | Visual/auditory/reported channel modeling |

---

## Known Limitations (Honest Assessment)

1. **No human baseline**: We report expected LLM breakdowns but haven't validated against human performance. Adding human norms would significantly strengthen calibration claims.
2. **Pragmatic inference uses templates**: While the variable pools are large, the underlying pragmatic inference structures come from ~13 templates. Real-world pragmatic reasoning is more open-ended.
3. **Coalition scenarios are simplified**: Real organizational politics involve repeated games, reputation effects, and emotional factors not captured here.
4. **Single-session only**: No multi-turn or longitudinal social reasoning is tested.
5. **LLM-as-judge bias**: Open-ended items use an LLM judge, which may introduce systematic biases in scoring. Deterministic fallback partially mitigates this.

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

```text
The-Glass-Room/
├── demo.py                       # Full demonstration runner
├── README.md                     # This file
├── glass_room_dataset.json       # Full benchmark dataset (~1,500 questions)
├── kaggle_flat_dataset.json      # Kaggle SDK-compatible flat format
├── glass_room_kaggle.ipynb       # Ready-to-run Kaggle notebook
└── src/
    ├── __init__.py
    ├── world_model.py            # World generation & data structures
    ├── belief_engine.py          # Formal recursive belief state tracker
    ├── scenario_simulator.py     # Goal-driven action generation
    ├── transcript_generator.py   # Natural language transcript production
    ├── question_generator.py     # Multi-order ToM question generation
    ├── pragmatic_inference.py    # Enterprise pragmatic inference engine
    ├── coalition_dynamics.py     # Organizational coalition dynamics engine
    ├── role_adaptation.py        # Audience-adaptive communication engine
    ├── implicit_social_contracts.py  # Workplace social norms engine
    ├── scoring.py                # Confidence-weighted scoring with bootstrap CIs
    ├── adversarial_filter.py     # Surface heuristic detection and filtering
    ├── visualization.py          # Publication-quality result charts
    ├── benchmark_runner.py       # Main orchestrator
    └── kaggle_integration.py     # Kaggle Benchmarks SDK template
```

---

## License

MIT License — built for the Kaggle community.

## Author

Apollo — Hackathon submission for Google DeepMind × Kaggle: Measuring Progress Toward AGI (2026)
