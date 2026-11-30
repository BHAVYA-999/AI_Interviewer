# Dynamic AI Interviewer

An interactive technical interviewing web application built with **Streamlit**, **LangChain**, and **Google Gemini (`gemini-2.5-flash`)**[cite: 1, 2]. The app parses a candidate's Job Description (and optional Resume) to conduct a dynamic multi-turn interview, evaluates each response with structured LLM outputs, flags potential integrity/calibration issues, and compiles an algorithmic hiring report backed by a deterministic decision tree and visual analytics[cite: 1, 2].

---

## Features

- **Document-Driven Interview Setup:** Upload a required Job Description PDF and an optional Resume PDF to extract role requirements, seniority, core technologies, and focus areas[cite: 1, 2].
- **Adaptive Multi-Turn Questioning:** Conducts a 5-question interview session that probes deeper when answers remain surface-level and provides brief conversational feedback between turns[cite: 1, 2].
- **Structured Turn-by-Turn Evaluation:** Scores each response (1–5) across **Correctness**, **Confidence**, **Problem Solving**, and **Communication**, classifies answer depth (`surface`, `partial`, or `deep`), tracks concept links, and flags sudden vocabulary/tone shifts[cite: 1, 2].
- **Deterministic Decision Tree (`run_decision_tree`):** Combines aggregated interview metrics with a priority-ordered decision tree to output hiring recommendations (`Strong Hire`, `Hire`, `Discuss / Coach`, `Discuss / Probe Further`, `Leaning No-Hire (Review Required)`, or `High Risk - Needs Review`), risk flags (such as Dunning-Kruger / overconfidence gaps or weak technical foundations), and recommended next steps[cite: 1, 2].
- **Visual Analytics & Final Report:**
  - **Algorithmic Executive Summary:** Displays average scores, decision status, reasoning, risk/integrity alerts, and next steps[cite: 1, 2].
  - **2D Knowledge Depth Matrix:** Interactive Plotly scatter plot mapping Confidence (X) vs. Correctness (Y), sized by depth and colored by mastery[cite: 1, 2].
  - **Concept Topology Graph:** Graphviz directed graph visualizing tested concepts, scores, confidence, and follow-up/building relationships[cite: 1, 2].
  - **Strengths & Gaps:** Summarizes core technical strengths and knowledge gaps[cite: 1, 2].

---

## Project Structure

```text
.
├── app_cdb.py      # Streamlit UI, session flow, decision tree integration, and visualizations
├── agent_cdb.py    # Pydantic schemas, PDF text extraction, Gemini prompts/evaluators, and decision tree
└── database.py     # Session persistence layer (load_session / save_session) [referenced]
