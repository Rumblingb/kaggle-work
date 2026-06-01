# AgentPay Labs — Kaggle Work

Central repository for all AgentPay Labs Kaggle competition submissions.

## Competitions

### Active
- **Triagegeist** — Emergency Triage Acuity Prediction ($10K prize)
- **BirdCLEF+ 2026** — Multi-label audio classification ($50K prize)
- **ARC Prize 2026** — Abstract visual reasoning ($2M pool)

## Structure
```
competitions/
├── triagegeist/      # Emergency triage ML
├── birdclef-2026/    # Audio classification
├── arc-prize-2026/   # AGI reasoning
└── template/         # Reusable starter template
```

## Model Templates
- HGB + TF-IDF Ensemble (tabular)
- CNN + Spectrogram (audio)
- Zero-shot reasoning (ARC)

## Local Setup
```bash
pip install -r requirements.txt
```

