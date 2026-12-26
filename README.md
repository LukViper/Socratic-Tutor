# Socratic CTF Tutor

NLP-driven Socratic tutor for OverTheWire Bandit levels 0–15. The system asks guided questions, tracks what the student knows, and withholds flags and solving commands.

This implements [Socratic_CTF_Tutor_Architecture.md](Socratic_CTF_Tutor_Architecture.md) as an NLP subject project: NLU, dialogue state tracking, an explicit student model, a rule-based Socratic policy, hybrid retrieval, template generation, and safety filters.

## What it does

- Teaches Linux/CTF fundamentals through questions rather than walkthroughs
- Models concept mastery, misconceptions, and confidence after each turn
- Retrieves grounded questions and hints from a local knowledge base
- Blocks spoiler requests, flag patterns, and complete solving commands

Accounts and saved progress are stored locally in `data/tutor.db`. PicoCTF/BTLO, reinforcement learning, and multimodal input remain out of scope.

## Pipeline

1. **NLU** — intent classification, entity/slot filling, MiniLM similarity, MNLI
2. **Dialogue state tracker** — level, micro-goal, attempts, recent turns
3. **Student knowledge model** — mastery scores, misconceptions, prerequisites
4. **Socratic dialogue manager** — ask / probe / hint / confirm / advance / summarize / soften
5. **Hybrid retrieval** — BM25 + dense MiniLM search with reranking
6. **Generation + safety** — templates, then spoiler/tone/question-form filters

## Setup

Python 3.10+ is required. From the project root:

```bash
python3 -m pip install -r requirements.txt
python3 -m spacy download en_core_web_sm
```

The first run loads cached or downloaded MiniLM and DistilBERT-MNLI weights.

## Run the demo

```bash
streamlit run app.py
```

The site opens on a hacker access terminal. Register or log in with a handle; progress is saved and restored on the next login.

Students see the chat and level controls. Turn on **Instructor view** in the sidebar to inspect mastery, dialogue state, and the NLP debug trace.

## Evaluate

```bash
python3 eval/run_eval.py
pytest
```

Automatic metrics: intent/entity accuracy, misconception F1, scripted dialogue success without spoiling, and Socratic fidelity.

## Notes on level numbering

Live OverTheWire Bandit uses the dash-filename challenge at **level 1**. The architecture document’s worked example labels a similar stuck point as “level 5”. The tutor follows the student’s described stuck point and extracted entities, and uses official Bandit 0–15 goals in the knowledge base.

## Safety

Writeups are not stored. The live index contains concepts, Socratic questions, misconceptions, and small scaffolded hints only. Asking for a flag or a full command produces a refusal and a conceptual question.
