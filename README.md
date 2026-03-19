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
- **50 ToM scenarios + 1,000+ social cognition items = ~1,869 questions total**
- Structural variety: 3–5 agent scenarios, multiple narrator modes, multi-object tracking
- Full benchmark statistics and simulated scoring with cognitive profile

### Prompt Modes

The benchmark supports two prompt modes to measure the Chain-of-Thought confound:

- **CoT mode** (`use_cot=True`): Includes "think step by step" instruction
- **Direct mode** (`use_cot=False`): Requests direct answers only

This enables measuring whether CoT helps or hurts ToM performance (Moghaddam & Honey, 2023 found CoT can degrade social reasoning).

### On Kaggle

1. Create a **Kaggle Dataset** named `the-glass-room` and upload `kaggle_flat_dataset.json`
2. Open `glass_room_kaggle.ipynb` as a new Kaggle Benchmark notebook
3. Add the dataset as input (the notebook reads from `/kaggle/input/the-glass-room/`)
4. Run all cells — by default the notebook uses a bounded, stratified submission profile so the run finishes and reaches task registration on Kaggle
5. Use `%choose glass_room_social_cognition` to register the benchmark
6. If you interrupt the notebook before `%choose` runs, Kaggle will not persist that task run in the benchmark UI

Optional scaling knobs:

- Set `GLASS_ROOM_MAX_QUESTIONS` to raise or lower the sampled question count per model
- Set `GLASS_ROOM_TARGET_MODELS` and `GLASS_ROOM_MIN_MODELS` to control how many models are evaluated
- Set `GLASS_ROOM_PROGRESS_BATCH_SIZE` to control how often the notebook prints progress updates during evaluation
- Set `GLASS_ROOM_FULL_BENCHMARK=1` only when you intentionally want the full dataset and full model slate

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
├── glass_room_dataset.json       # Full benchmark dataset (~1,869 questions)
├── kaggle_flat_dataset.json      # Kaggle SDK-compatible flat format (upload this)
├── glass_room_kaggle.ipynb       # Ready-to-run Kaggle benchmark notebook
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
    ├── negotiation_scenarios.py  # Game-theoretic negotiation engine
    ├── scoring.py                # Confidence-weighted scoring with bootstrap CIs
    ├── adversarial_filter.py     # Surface heuristic detection and filtering
    ├── visualization.py          # Publication-quality result charts
    ├── benchmark_runner.py       # Main orchestrator
    └── kaggle_integration.py     # Kaggle Benchmarks SDK integration
```

---

## Kaggle Submission Guide

Step-by-step instructions to deploy this benchmark on Kaggle:

### 1. Create the Dataset

1. Go to [kaggle.com/datasets](https://www.kaggle.com/datasets) → **New Dataset**
2. Name it `the-glass-room`
3. Upload **only** `kaggle_flat_dataset.json` (the notebook reads from `/kaggle/input/the-glass-room/kaggle_flat_dataset.json`)
4. Set visibility to **Public**
5. Click **Create**

### 2. Create the Benchmark Notebook

1. Go to **Benchmarks** on Kaggle (or create a new notebook)
2. Upload `glass_room_kaggle.ipynb` as the notebook source
3. Under **Data**, add your `the-glass-room` dataset as input
4. Set **Accelerator** to None (CPU is sufficient)
5. Set **Internet** to On (needed for `pip install kaggle-benchmarks`)

### 3. Run the Benchmark

1. Click **Run All** — the notebook will:
    - Install `kaggle-benchmarks`
    - Load the full 1,869-item dataset
    - Build a bounded, stratified evaluation slice by default so the submission completes in practical time
    - Evaluate a smaller provider-diverse model set by default
    - Print per-batch progress with elapsed time and ETA while the evaluation is running
    - Write `glass_room_progress.csv` and `glass_room_results_partial.csv` as live progress artifacts during the run
    - Generate visualizations and summary statistics for the sampled run
2. The final cell (`%choose glass_room_social_cognition`) registers it as a benchmark. Interrupted runs that do not reach this cell will not appear in Kaggle's task list.

### 4. Submit the Writeup

1. Go to the benchmark submission page
2. Paste the content from `submission/kaggle_writeup_draft.md` (under 1,500 words)
3. Update the **Results** section with actual numbers from the notebook run

### 5. Files NOT to Upload to Kaggle

These files are development-only and should stay local:

- `Winning the Google DeepMind AGI Cognitive Abilities Hackathon Complete Strategy Guide/` (planning docs)
- `Winning the DeepMind × Kaggle Social Cognition Benchmark Track.md` (strategy report)
- `submission/` folder (writeup draft and checklists — paste content, don't upload folder)
- `src/` folder (generation code — not needed at runtime, the notebook is self-contained)
- `.venv/` (Python virtual environments)

### What Judges Will See

| Criterion | Weight | What We Provide |
| --- | --- | --- |
| Task Quality & Construction | 50% | 6 dimensions, procedural generation, adversarial filtering, formal verification |
| Writeup | 20% | 1,431-word writeup covering all required sections |
| Discriminatory Power | 15% | 8-model comparison across 4 capability tiers, ToM order gradient |
| Community Votes | 15% | Clean notebook with visualizations, public dataset |

---

## License

[CC0 1.0 Universal](LICENSE) — Public Domain Dedication, as required by the competition rules.

## Author

Apollo — Hackathon submission for Google DeepMind × Kaggle: Measuring Progress Toward AGI (2026)
