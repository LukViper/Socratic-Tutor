# Socratic CTF Tutor – System Architecture
**Domain:** OverTheWire Bandit + Selected PicoCTF / BTLO Beginner Challenges  
**Focus:** NLP-driven Adaptive Socratic Dialogue System

---

## 1. Project Goal

Build a constrained, domain-specific **Socratic tutor** that helps beginners solve easy CTF challenges (primarily OverTheWire Bandit) through guided questioning rather than direct answers.

The system prioritizes:
- Progressive disclosure (never spoil the flag or final command)
- Explicit student knowledge modeling
- Reliable adaptation based on student responses
- Strong grounding in Linux/CTF fundamentals

This is positioned as an **NLP systems + educational dialogue** project, not a general-purpose chatbot.

---

## 2. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User Interface                        │
│              (Streamlit / Gradio / CLI Chat)                 │
└────────────────────────────┬────────────────────────────────┘
                             │ Student utterance
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                   1. Natural Language Understanding          │
│         (Intent • Entities • Semantic Similarity • NLI)     │
└────────────────────────────┬────────────────────────────────┘
                             │ Structured understanding
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                   2. Dialogue State Tracker                  │
│        (Current level • Stuck point • Knowledge state)      │
└────────────────────────────┬────────────────────────────────┘
                             │ Updated state
                             ▼
┌─────────────────────────────────────────────────────────────┐
│              3. Student Knowledge Model                      │
│     (Concept mastery • Misconceptions • Confidence scores)  │
└────────────────────────────┬────────────────────────────────┘
                             │ Knowledge snapshot
                             ▼
┌─────────────────────────────────────────────────────────────┐
│              4. Socratic Dialogue Manager                    │
│         (Policy: Ask / Probe / Hint / Advance / Confirm)    │
└────────────────────────────┬────────────────────────────────┘
                             │ Next action + constraints
                             ▼
┌─────────────────────────────────────────────────────────────┐
│         5. Knowledge Base + Retrieval (RAG)                  │
│     (Concepts • Question bank • Common misconceptions)      │
└────────────────────────────┬────────────────────────────────┘
                             │ Relevant content
                             ▼
┌─────────────────────────────────────────────────────────────┐
│              6. Response Generation Module                   │
│     (Template + Controlled Generation + Safety Filters)     │
└────────────────────────────┬────────────────────────────────┘
                             │ Final Socratic response
                             ▼
                      User Interface
```

---

## 3. Component Breakdown & NLP Correspondence

### 3.1 Natural Language Understanding (NLU)
**Purpose:** Convert free-text student input into structured information.

| Sub-component              | NLP Technique                          | Description |
|----------------------------|----------------------------------------|-------------|
| Intent Classification      | Text Classification (Fine-tuned or zero-shot) | Detects: `stuck_on_level`, `asking_for_hint`, `providing_answer`, `expressing_confusion`, `reporting_command_output`, etc. |
| Named Entity Recognition   | NER (spaCy / custom)                   | Extracts: level number, filename, command tried, error message, tool name |
| Semantic Similarity        | Sentence Embeddings (Sentence-Transformers) | Compare student answer against expected answers / misconceptions |
| Natural Language Inference | NLI model (e.g., DeBERTa or MiniLM)    | Check if student statement entails / contradicts a known concept |
| Slot Filling               | Sequence labeling or LLM structured output | Fill slots: `{level, current_file, tried_commands, understanding_level}` |

**Output:** Structured JSON  
```json
{
  "intent": "stuck_on_level",
  "level": 5,
  "entities": {"filename": "-", "tried": ["cat -"]},
  "semantic_score": 0.42,
  "misconception_detected": "dash_filename_handling"
}
```

---

### 3.2 Dialogue State Tracker
**Purpose:** Maintain the current conversation context and progress.

| Aspect                    | NLP / Dialogue Technique              | Implementation Idea |
|---------------------------|---------------------------------------|---------------------|
| State Representation      | Dialogue State Tracking (DST)         | Explicit state object (level, goal, history) |
| Turn Management           | Dialogue Act Classification           | Classify previous system & user acts |
| Context Window            | Conversation history embedding        | Keep last N turns + summary |
| Goal Tracking             | Slot + hierarchical goals             | Current micro-goal (e.g., “understand ls -la”) |

**State Example:**
```json
{
  "platform": "bandit",
  "level": 5,
  "current_goal": "read_file_starting_with_dash",
  "concepts_covered": ["ls", "cat"],
  "concepts_missing": ["hidden_files", "dash_argument"],
  "attempts": 2,
  "last_student_answer_quality": "partial"
}
```

---

### 3.3 Student Knowledge Model
**Purpose:** Explicitly model what the student knows and doesn’t know.

| Element                     | NLP Technique                        | Notes |
|-----------------------------|--------------------------------------|-------|
| Concept Mastery Scores      | Bayesian Knowledge Tracing or simple scoring | Update after each answer |
| Misconception Detection     | Classification + pattern matching    | From common Bandit failure modes |
| Confidence Estimation       | Uncertainty from similarity / NLI    | Low confidence → ask simpler question |
| Prerequisite Graph          | Knowledge Graph + topological order  | “ls” before “ls -la” before “find” |

This is one of the strongest differentiators versus plain ChatGPT.

---

### 3.4 Socratic Dialogue Manager (Policy)
**Purpose:** Decide the next pedagogical action.

**Possible Actions:**
- Ask clarifying question
- Probe deeper on a concept
- Give a very small scaffolded hint
- Confirm understanding
- Advance to next micro-concept
- Summarize progress
- Detect frustration and soften tone

| Technique                        | Role |
|----------------------------------|------|
| Rule-based Policy + Ranking      | Primary (reliable control) |
| Reinforcement Learning (optional)| Learn better questioning order |
| LLM-as-Policy (constrained)      | Secondary option with heavy guardrails |
| Decision Tree / Hierarchical Policy | Map knowledge gaps → question type |

**Core Principle:** Progressive disclosure enforced by rules, not just prompts.

---

### 3.5 Knowledge Base & Retrieval
**Purpose:** Ground every response in verified domain knowledge.

**Contents:**
- Concept explanations (Linux commands, permissions, etc.)
- Socratic question bank (multiple questions per concept)
- Common misconceptions + recovery paths
- Level-specific stuck points (Bandit 0–15)
- Prerequisite relationships

| NLP Technique               | Usage |
|-----------------------------|-------|
| Dense Retrieval (FAISS / Chroma) | Retrieve relevant concepts & questions |
| Hybrid Search (BM25 + Dense)    | Better precision on command names |
| Re-ranking                      | Cross-encoder for final selection |
| Knowledge Graph (optional)      | Concept prerequisites & relations |

**Important:** Writeups are used offline to *design* the question bank and misconception list. The live system never retrieves full solutions.

---

### 3.6 Response Generation
**Purpose:** Produce natural, Socratic, safe responses.

| Approach                     | NLP Technique                     | Control Level |
|------------------------------|-----------------------------------|---------------|
| Template + Slot Filling      | Classic NLG                       | Highest control |
| Controlled Generation        | Constrained decoding / guidance   | High |
| LLM + Heavy Guardrails       | Prompt + output filtering         | Medium |
| Hybrid (Template first, LLM polish) | Best balance                   | Recommended |

**Safety Filters (Critical):**
- Regex + semantic check: block any full command that solves the level
- Block flag patterns
- Force question form when policy says “ask”
- Tone control (encouraging, never condescending)

---

## 4. Data Flow Example (Bandit Level 5)

1. **Student:** “I’m on level 5. There’s a file called `-` and `cat -` doesn’t work.”
2. **NLU:** Intent=`stuck`, Level=5, Entity=`filename:-`, Tried=`cat -`, Misconception=`dash_as_stdin`
3. **State Tracker:** Updates current_goal = `handle_filename_starting_with_dash`
4. **Knowledge Model:** Marks `basic_cat` as known, `special_filenames` as missing
5. **Dialogue Manager:** Policy decides → Ask about how the shell interprets `-`
6. **Retrieval:** Fetches questions related to “dash filenames” and “end-of-options”
7. **Generation:**  
   > “Ah, I see the problem. The shell treats a single dash in a special way.  
   > Before we fix it — do you know what `cat -` normally means when you don’t give it a filename?”

---

## 5. Suggested Tech Stack (NLP-Focused)

| Layer                    | Recommended Tools                              | Why |
|--------------------------|------------------------------------------------|-----|
| Embeddings               | `all-MiniLM-L6-v2` or `bge-small`             | Fast + good quality |
| NLU / Classification     | spaCy + scikit-learn or SetFit                 | Lightweight & interpretable |
| NLI                      | `cross-encoder/nli-deberta-v3-small`           | Misconception detection |
| Vector Store             | Chroma / FAISS                                 | Simple RAG |
| Dialogue Management      | Custom Python state machine + rules            | Full control |
| Generation               | Templates + optional small local LLM (Phi-3 / Llama-3.2-3B) | Controllable |
| Frontend                 | Streamlit or Gradio                            | Fast demo |
| Evaluation               | Custom metrics + human rating                  | Academic rigor |

---

## 6. Evaluation Plan (NLP Perspective)

| Metric                          | Type          | How to Measure |
|---------------------------------|---------------|----------------|
| Intent / Entity Accuracy        | Automatic     | Held-out annotated dialogues |
| Misconception Detection F1      | Automatic     | Labeled student responses |
| Dialogue Success Rate           | Automatic + Human | Reaches learning goal without spoiling |
| Socratic Fidelity               | Human         | % of turns that are genuine questions vs lectures |
| Adaptation Quality              | Human         | Does difficulty match student knowledge? |
| Learning Gain (optional)        | User study    | Pre/post quiz on concepts |

---

## 7. Key NLP Research Contributions

1. **Constrained Socratic Policy** – combining classical dialogue management with modern retrieval and NLI for educational control.
2. **Explicit Student Knowledge Model** for CTF domain (rare in general LLM tutors).
3. **Progressive Disclosure as a first-class constraint** enforced by architecture, not just prompting.
4. **Misconception-aware questioning** using NLI + domain-specific error patterns from real Bandit writeups.

---

## 8. Future Extensions (Out of Scope for MVP)

- Multi-session long-term student modeling
- Support for PicoCTF web / crypto categories
- Reinforcement learning for optimal question selection
- Multimodal input (student pastes terminal screenshots)
- Teacher dashboard with aggregated misconception analytics

---

**Document Version:** 1.0  
**Last Updated:** August 2026  
**Status:** Architecture for NLP Subject Project
