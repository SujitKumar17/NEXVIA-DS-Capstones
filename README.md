# Nexvia Technologies — Data Science Capstone Projects (DS-03 & DS-04)

**Intern:** Sujit Kumar (`NEX-INT-2026-7152`)  
**Specialization Track:** Data Science  
**Batch Start Date:** 30 October 2026 | **Deadline:** 30 November 2026  

---

## Repository Structure

```text
nexvia-ds-capstones/
├── README.md                                  # Master documentation & submission summary
├── DS-03-social-media-intelligence/
│   ├── ds03_mini_pipeline.py                  # End-to-end NLP, Graph PageRank & Misinformation classifier
│   └── sample_social_posts.json               # Simulated multi-platform raw JSON ingestion dataset
└── DS-04-causal-inference-platform/
    ├── ds04_causal_platform.py                # FastAPI + Frequentist, Sequential, Bayesian & Causal Inference
    └── sample_ab_observational_data.csv       # Simulated A/B & observational dataset
```

## Quick Start

```bash
pip install numpy pandas scipy scikit-learn networkx fastapi uvicorn pydantic
```

### Run DS-03 (Social Media Intelligence Mini-Pipeline)
```bash
cd DS-03-social-media-intelligence
python ds03_mini_pipeline.py
```

### Run DS-04 (Experimentation & Causal Inference Engine)
```bash
cd DS-04-causal-inference-platform
python ds04_causal_platform.py
# Or launch the FastAPI server:
uvicorn ds04_causal_platform:app --reload
```
