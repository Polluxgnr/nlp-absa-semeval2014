# Assignment (original brief)

> Copied verbatim from the course brief by B. Dallard (gist 0918ee6d04faa1f2f52bd98cf686df9a) so the repository is self-contained. We chose **option 7, Aspect-Based Sentiment Analysis**; working as a team of two was approved by the teacher.

---

# NLP Final Project - Natural Language Processing

This final project you will design, implement, and evaluate a complete NLP system that addresses a real-world challenge. 

**Keep in mind that this project is optionnal, and if you find time to do it it will be contributing to your final grade (up to 5 points) 🤗**

> Note 1 : This is a personnal project, if you want to work in team just ask me and we will discuss it.

> Note 2 : If you want GPU access, you can use google colab or ask me for access to the university GPU servers.


---

## Table of Contents

- [NLP Final Project - Natural Language Processing](#nlp-final-project---natural-language-processing)
  - [Table of Contents](#table-of-contents)
  - [Mandatory Deliverables](#mandatory-deliverables)
    - [1. Code Repository (GitHub/GitLab)](#1-code-repository-githubgitlab)
    - [Overview](#overview)
    - [Installation](#installation)
    - [Dataset](#dataset)
    - [Model Architecture](#model-architecture)
    - [Training](#training)
    - [Evaluation](#evaluation)
    - [Demo](#demo)
    - [Docker](#docker)
    - [Project Structure](#project-structure)
    - [Future Work](#future-work)
    - [References](#references)
    - [2. Interactive web demo (Streamlit or Gradio)](#2-interactive-web-demo-streamlit-or-gradio)
    - [3. Technical Report (PDF)](#3-technical-report-pdf)
    - [4. Code Structure](#4-code-structure)
    - [5. Documentation](#5-documentation)
    - [6. Testing](#6-testing)
  - [Evaluation Criteria (100 points)](#evaluation-criteria-100-points)
  - [Prohibited Practices](#prohibited-practices)
  - [Project Options (Choose ONE)](#project-options-choose-one)
    - [1. Multi-Lingual Sentiment Analysis with Code-Switching](#1-multi-lingual-sentiment-analysis-with-code-switching)
    - [2. Fact Verification with Evidence Retrieval](#2-fact-verification-with-evidence-retrieval)
    - [3. Zero-Shot Cross-Lingual Transfer](#3-zero-shot-cross-lingual-transfer)
    - [4. Controllable Text Generation with Constraints](#4-controllable-text-generation-with-constraints)
    - [5. Temporal Relation Extraction](#5-temporal-relation-extraction)
    - [6. Semantic Textual Similarity with Explainability](#6-semantic-textual-similarity-with-explainability)
    - [7. Aspect-Based Sentiment Analysis for Product Reviews](#7-aspect-based-sentiment-analysis-for-product-reviews)
    - [8. Long Document Summarization](#8-long-document-summarization)
    - [9. Emotion Cause Detection](#9-emotion-cause-detection)
    - [10. Adversarial Robustness for Text Classification](#10-adversarial-robustness-for-text-classification)
    - [11. KV Cache Optimization for Efficient Transformer Inference](#11-kv-cache-optimization-for-efficient-transformer-inference)
    - [12. Production-Grade Multi-Model Serving Infrastructure](#12-production-grade-multi-model-serving-infrastructure)
    - [13. Multi-Agent LLM System for Legal and Business Advisory](#13-multi-agent-llm-system-for-legal-and-business-advisory)
  - [Personal Project Proposal](#personal-project-proposal)
    - [Minimal Requirements for Personal Projects](#minimal-requirements-for-personal-projects)
    - [Proposal Submission Requirements](#proposal-submission-requirements)
    - [Approval Process](#approval-process)
    - [Examples of Acceptable Personal Projects](#examples-of-acceptable-personal-projects)
  - [Grading Rubric Details](#grading-rubric-details)
    - [Implementation (30 points)](#implementation-30-points)
    - [Experimentation (20 points)](#experimentation-20-points)
    - [Error Analysis (15 points)](#error-analysis-15-points)
    - [Technical Report (15 points)](#technical-report-15-points)
    - [Demo \& Presentation (10 points)](#demo--presentation-10-points)
    - [Documentation (5 points)](#documentation-5-points)
    - [Docker \& Deployment (5 points)](#docker--deployment-5-points)
  - [Guidelines for success](#guidelines-for-success)



---

## Mandatory Deliverables

### 1. Code Repository (GitHub/GitLab)

Structure your README.md file as follows:

---

**Expected README.md Structure:**

### Overview
Brief description of the problem and your approach (3-4 paragraphs)

### Installation

**Prerequisites:**
- Python 3.8+
- CUDA (if using GPU)
- Other dependencies

**Setup:**

Provide step-by-step installation instructions in a bash code block:
```bash
git clone <your-repo>
cd <your-project>
pip install -r requirements.txt
```

### Dataset
- Dataset name and source
- Statistics (size, splits, class distribution)
- Preprocessing steps
- Download instructions or script

### Model Architecture
- Detailed description of your model(s)
- Hyperparameters tuning

### Training

Provide command to train the model:
```bash
python train.py --config configs/baseline.yaml
```

### Evaluation
- Metrics used and why + analysis of your results

### Demo

Provide instructions to run the interactive demo:
```bash
streamlit run app.py
# or
python app.py
```

### Docker

Provide instructions on how to build and run with Docker:
```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project
```

### Project Structure

Show your project directory structure:
```
project/
├── data/
├── models/
├── src/
├── configs/
├── app.py
├── requirements.txt
└── README.md
```

### Future Work
What would you do with more time/resources?

### References
Academic papers and resources used (if any)

---

### 2. Interactive web demo (Streamlit or Gradio)

Create a user-friendly web interface that allows testing your model interactively. 
You will be presenting your project during a 10 to 15 minutes video presentation that you will share me on my email address [benjamin.dallard@centralesupelec.fr](benjamin.dallard@centralesupelec.fr)

Your demo must include :

**Required Features:**
- Text input interface (text box or file upload)
- Real-time prediction/generation
- Visualization of results (confidence scores, attention weights, highlighted text, etc.)
- Example inputs that showcase different capabilities
- Error handling for invalid inputs
- Performance metrics display (inference time, model size)

### 3. Technical Report (PDF)

**Length**: 5 to 10 pages (excluding references and appendices)

**Required Sections**:

1. **Abstract** (150-200 words)
2. **Introduction** - Problem statement, motivation, research questions
3. **Related Work** - Literature review (minimum 10 papers)
4. **Methodology** 
   - Dataset description and preprocessing
   - Model architecture(s)
   - Training procedure and hyperparameters
   - Implementation details
5. **Experiments**
   - Experimental setup
   - Baseline comparisons
   - Ablation studies (minimum 3 ablations)
   - Results with statistical significance tests
6. **Error Analysis** (minimum 2 pages)
   - Categorize 100+ errors by type
   - Quantitative breakdown of error categories
   - Qualitative analysis with examples
   - Discussion of failure modes
7. **Discussion** - Insights, limitations, ethical considerations
8. **Conclusion and Future Work**

### 4. Code Structure

Your project repository must follow this structure:

```
project/
├── data/
│   ├── raw/
│   ├── processed/
│   └── scripts/
├── models/
│   ├── baseline.py
│   ├── advanced.py
│   └── utils.py
├── src/
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   └── inference.py
├── notebooks/
│   ├── exploration.ipynb
│   └── analysis.ipynb
├── configs/
│   └── config.yaml
├── tests/
│   └── test_model.py
├── app.py (Streamlit/Gradio demo)
├── Dockerfile
├── requirements.txt
├── README.md
└── report.pdf
```

### 5. Documentation

- Docstrings for all functions and classes
- Comments for complex logic
- Type hints in Python code

### 6. Testing

Include unit tests for critical components (preprocessing, model forward pass, evaluation metrics)

---

## Evaluation Criteria (100 points)

| Component | Points | Details |
|-----------|--------|---------|
| **Implementation** | 30 | Code quality, correctness, efficiency, reproducibility |
| **Experimentation** | 20 | Baseline comparisons, experiments and hyperparameter tuning, evaluation metrics |
| **Error Analysis** | 15 | Depth of analysis, categorization, insights |
| **Technical Report** | 15 | Clarity, completeness, writing quality, methodology |
| **Demo & Presentation** | 10 | Functionality, UI/UX, live demo performance |
| **Documentation** | 5 | README, code comments, reproducibility |
| **Docker & Deployment** | 5 | Working Dockerfile, easy setup |

---

## Prohibited Practices

❌ **You MUST NOT:**

- Copy entire model implementations from GitHub/tutorials
- Use only API calls to commercial services (OpenAI, Cohere, etc.) without implementing core logic
- Submit work done primarily by AI assistants (ChatGPT, Claude, etc.)
- Plagiarize code or text from others without attribution
- Share code with other students (collaboration within team is OK)

✅ **You CAN:**
- Use standard libraries (Transformers, spaCy, NLTK, scikit-learn)
- Reference research papers and cite them properly
- Ask for debugging help (but must understand the solution)
- Use pre-trained models as starting points (BERT, RoBERTa, etc.)
- Consult documentation and official tutorials

---

## Project Options (Choose ONE)

### 1. Multi-Lingual Sentiment Analysis with Code-Switching

**Context**: Social media users often mix languages in a single text (e.g., Spanish-English, Hindi-English). Standard sentiment models fail on code-switched text because they're trained on monolingual data and can't handle morphological and syntactic mixing patterns.

**Goals**:
- Build a sentiment classifier that handles code-switching between language pairs
- Compare monolingual vs multilingual pre-trained models (mBERT, XLM-R)
- Analyze which language combinations are most challenging and why
- Implement and evaluate language identification at token level
- Study the impact of code-switching density on model performance

**Technical Challenges**:
- Handle mixed-script text preprocessing
- Deal with non-standard orthography and transliteration
- Address data imbalance between languages
- Implement language-aware attention mechanisms

**Datasets**:
- LinCE Benchmark (Sentiment Analysis track)
- SemEval-2020 Task 9: SentiMix (Spanish-English, Hindi-English)
- SAIL 2017 Code-Mixed dataset

**Suggested Approaches**:
- Fine-tune multilingual transformers
- Implement language-specific adapters
- Design character-level models for script mixing
- Create ensemble methods combining language-specific models

**Evaluation Metrics**: F1-score, accuracy, confusion matrices per language pair, error analysis by code-switching type

---

### 2. Fact Verification with Evidence Retrieval

**Context**: Misinformation spreads rapidly online. Automated fact-checking requires retrieving evidence from large document collections and reasoning over multiple sources to verify claims. This is a two-stage problem combining information retrieval and natural language inference.

**Goals**:
- Build a 2-stage pipeline: evidence retrieval + claim verification
- Implement multiple document ranking algorithms (BM25, dense retrieval, hybrid)
- Create reasoning module that aggregates evidence from multiple documents
- Evaluate retrieval quality separately from verification accuracy
- Handle claims that require multi-hop reasoning

**Technical Challenges**:
- Scale retrieval over large corpora efficiently
- Handle noisy and contradictory evidence
- Design aggregation mechanisms for multi-document evidence
- Address the semantic gap between claims and evidence phrasing

**Datasets**:
- FEVER (Fact Extraction and VERification)
- SciFact (scientific claim verification)
- Climate-FEVER
- HoVer (multi-hop evidence retrieval)

**Suggested Approaches**:
- Dense passage retrieval with bi-encoders
- Cross-encoder reranking
- Graph neural networks for multi-hop reasoning
- Ensemble verification models

**Evaluation Metrics**: Retrieval precision@k, recall@k, FEVER score, label accuracy, evidence F1

---

### 3. Zero-Shot Cross-Lingual Transfer

**Context**: Most NLP resources exist for English. Zero-shot cross-lingual transfer trains models on English data and tests on low-resource languages without any training data. Success depends on multilingual representations and typological similarity.

**Goals**:
- Train text classification model on English data only
- Test on 5+ typologically diverse languages without training data in those languages
- Compare different transfer approaches (translate-train, translate-test, multilingual models, adapter-based)
- Analyze which linguistic features (word order, morphology, script) affect transfer success
- Investigate intermediate language selection strategies

**Technical Challenges**:
- Handle script differences (Latin, Cyrillic, Arabic, Chinese, etc.)
- Address vocabulary mismatch across languages
- Deal with different linguistic phenomena (case systems, gender, etc.)
- Minimize English bias in predictions

**Datasets**:
- XNLI (Natural Language Inference in 15 languages)
- MLDoc (document classification in 8 languages)
- WikiANN NER (cross-lingual named entity recognition)
- PAWS-X (paraphrase identification)

**Suggested Approaches**:
- Fine-tune mBERT or XLM-R on English
- Implement language adapters
- Use intermediate task transfer
- Apply data augmentation with back-translation

**Evaluation Metrics**: Accuracy per language, performance gap from English, correlation with typological distance

---

### 4. Controllable Text Generation with Constraints

**Context**: Language models generate fluent text but lack fine-grained control over attributes like formality, sentiment, topic, or length. Controllable generation enables applications like personalized content creation, stylistic editing, and constrained creative writing.

**Goals**:
- Implement controlled generation using PPLM, GeDi, CTRL, or FUDGE approaches
- Support multiple control codes simultaneously (sentiment + topic + length)
- Evaluate trade-off between control accuracy and generation quality (fluency, coherence)
- Analyze failure modes when constraints conflict
- Design metrics for measuring control success

**Technical Challenges**:
- Balance fluency with constraint satisfaction
- Handle conflicting constraints gracefully
- Avoid degeneration (repetition, incoherence)
- Scale to multiple simultaneous constraints
- Maintain computational efficiency during generation

**Datasets**:
- Yelp Reviews (sentiment control)
- WritingPrompts (topic/genre control)
- CommonGen (constrained generation from concepts)
- ROCStories (style and narrative control)

**Suggested Approaches**:
- Plug-and-Play Language Models (PPLM)
- Gradient-based attribute steering
- Discriminator-guided decoding
- Controlled prefix tuning

**Evaluation Metrics**: Control accuracy, perplexity, BLEU/ROUGE (where applicable), human evaluation of fluency

---

### 5. Temporal Relation Extraction

**Context**: Understanding timeline of events in text is crucial for applications like news analysis, medical records, legal documents, and historical research. Temporal reasoning requires identifying events, temporal expressions, and the relations between them.

**Goals**:
- Extract temporal expressions (dates, durations, etc.) and normalize them
- Identify events in text
- Classify temporal relations (BEFORE, AFTER, SIMULTANEOUS, INCLUDES, OVERLAP)
- Build event timelines from multiple sentences and documents
- Handle relative vs absolute time references and temporal reasoning

**Technical Challenges**:
- Resolve temporal ambiguity (context-dependent references)
- Handle implicit temporal information
- Manage relation transitivity and consistency
- Scale to document-level temporal graphs
- Deal with sparse annotation

**Datasets**:
- TimeBank corpus
- MATRES (Multi-Axis Temporal RElations)
- TB-Dense (TempEval-3 extended)
- RED (Richer Event Description)

**Suggested Approaches**:
- Pipeline: temporal expression extraction → event detection → relation classification
- Joint models with structured prediction
- Graph neural networks for global consistency
- Transformer models with temporal-aware attention

**Evaluation Metrics**: Temporal awareness (relation F1), graph accuracy, temporal closure score

---

### 6. Semantic Textual Similarity with Explainability

**Context**: Measuring text similarity is fundamental for search, plagiarism detection, and paraphrase identification. However, black-box models don't explain why texts are similar or different, which limits trust and debugging.

**Goals**:
- Build STS system that provides similarity scores (0-5 scale)
- Generate explanations highlighting matching/differing concepts
- Compare word-level, phrase-level, and sentence-level alignments
- Evaluate both similarity accuracy and explanation quality
- Design human-interpretable visualization of similarities

**Technical Challenges**:
- Balance accuracy with interpretability
- Handle different granularities of similarity
- Deal with paraphrasing and semantic equivalence
- Generate faithful explanations (aligned with model reasoning)
- Evaluate explanation quality automatically

**Datasets**:
- STS Benchmark (Semantic Textual Similarity)
- SICK (Sentences Involving Compositional Knowledge)
- PAWS (Paraphrase Adversaries from Word Scrambling)
- e-SNLI (explanations for Natural Language Inference)

**Suggested Approaches**:
- Siamese networks with attention visualization
- Sentence transformers with token-level alignment
- Explainable matching models (LIME, attention-based)
- Hierarchical matching from words to sentences

**Evaluation Metrics**: Spearman/Pearson correlation, explanation faithfulness, human evaluation of explanation quality

---

### 7. Aspect-Based Sentiment Analysis for Product Reviews

**Context**: Overall sentiment isn't enough for actionable insights. Users want to know opinions about specific product aspects (battery life, screen quality, price, customer service). ABSA requires detecting aspects and determining sentiment for each.

**Goals**:
- Extract aspect terms from reviews (explicit mentions)
- Classify sentiment for each aspect (positive, negative, neutral)
- Handle implicit aspects (sentiment mentioned without explicit aspect term)
- Aggregate aspect-level opinions across multiple reviews
- Build aspect-sentiment visualization dashboard

**Technical Challenges**:
- Handle fine-grained aspect categories
- Resolve aspect-sentiment dependencies
- Deal with multiple aspects per sentence
- Address implicit aspect detection
- Handle negation and modifier scope

**Datasets**:
- SemEval-2014 Task 4 (Laptop and Restaurant reviews)
- SemEval-2015 Task 12
- SemEval-2016 Task 5
- Multi-Domain Aspect Extraction dataset

**Suggested Approaches**:
- Pipeline: aspect extraction → sentiment classification
- Joint models with multi-task learning
- Span-based extraction with relation classification
- Graph convolutional networks modeling aspect-opinion relations

**Evaluation Metrics**: Aspect extraction F1, aspect-sentiment F1, end-to-end accuracy

---

### 8. Long Document Summarization

**Context**: Standard transformer models are limited to 512-1024 tokens due to quadratic attention complexity. Scientific papers, legal documents, and reports require handling much longer inputs (10K+ tokens). This requires specialized architectures and techniques.

**Goals**:
- Implement extractive and abstractive summarization for long documents (5K-15K tokens)
- Compare hierarchical approaches vs sliding windows vs sparse attention mechanisms
- Evaluate faithfulness (no hallucination) and coverage (important content included)
- Analyze performance degradation with document length
- Handle section structure and document hierarchy

**Technical Challenges**:
- Manage memory constraints with long sequences
- Maintain global context while processing locally
- Balance compression with information retention
- Handle document structure (sections, paragraphs)
- Avoid redundancy in summaries

**Datasets**:
- arXiv/PubMed (scientific paper summarization)
- Multi-News (multi-document summarization)
- BookSum (long book summarization)
- BillSum (US Congressional bill summarization)

**Suggested Approaches**:
- Hierarchical transformers (encode paragraphs → encode document)
- Longformer or BigBird with sparse attention
- Extract-then-abstract pipeline
- Sliding window with overlap and aggregation

**Evaluation Metrics**: ROUGE-1/2/L, BERTScore, faithfulness score (NLI-based), human evaluation

---

### 9. Emotion Cause Detection

**Context**: Beyond detecting emotions in text, understanding WHY someone feels a certain way is valuable for mental health applications, customer service, empathetic AI, and social media analysis. This requires identifying both emotions and their textual causes.

**Goals**:
- Identify emotion expressions in text (happiness, sadness, anger, etc.)
- Extract cause spans that trigger each emotion
- Handle cases where cause and emotion are in different clauses or sentences
- Compare joint model vs pipeline approach
- Build emotion-cause pair extraction system

**Technical Challenges**:
- Handle long-distance cause-emotion dependencies
- Deal with implicit causes (not explicitly stated)
- Manage multiple emotions with shared or different causes
- Address inter-sentence cause detection
- Handle subjective and context-dependent causes

**Datasets**:
- RECCON (Recognizing Emotion Cause in Conversations)
- Emotion Cause Corpus (with English version)
- EmoCause (emotion-cause pair extraction)
- GoEmotions (for emotion detection component)

**Suggested Approaches**:
- Two-stage: emotion detection → cause extraction
- Joint multi-task learning
- Span-pair classification
- Graph-based reasoning over clauses

**Evaluation Metrics**: Emotion detection F1, cause extraction F1, emotion-cause pair F1, position-weighted metrics

---

### 10. Adversarial Robustness for Text Classification

**Context**: NLP models are vulnerable to small perturbations (typos, synonym replacements, paraphrasing) that don't change meaning for humans but fool models. Building robust models is critical for security-sensitive applications and reliable real-world deployment.

**Goals**:
- Implement multiple adversarial attack methods (character-level, word-level, sentence-level)
- Test robustness of different model architectures (CNN, LSTM, BERT, RoBERTa)
- Implement defense mechanisms (adversarial training, certified defenses, data augmentation)
- Create comprehensive robustness benchmark with different attack types
- Analyze trade-off between accuracy and robustness

**Technical Challenges**:
- Generate valid adversarial examples (preserve semantics)
- Balance attack success rate with text naturalness
- Scale adversarial training without huge computational cost
- Evaluate semantic preservation objectively
- Transfer attacks across models

**Datasets**:
- SST-2 (Stanford Sentiment Treebank)
- IMDB Movie Reviews
- AG News
- MNLI (Natural Language Inference)

**Attack Libraries to Use**:
- TextAttack
- OpenAttack
- TextFooler

**Suggested Approaches**:
- Implement character-level (typos, insertions), word-level (synonyms), sentence-level (paraphrasing) attacks
- Train with adversarial examples
- Use certified defenses (IBP, CROWN)
- Data augmentation with backtranslation

**Evaluation Metrics**: Clean accuracy, attack success rate, adversarial accuracy, perturbation rate, semantic similarity preservation

---

### 11. KV Cache Optimization for Efficient Transformer Inference

**Context**: During autoregressive text generation, transformers recompute key-value pairs for all previous tokens at each step, causing quadratic complexity. KV cache solves this by storing computations, but introduces memory bottlenecks: for large models (7B+ parameters) and long sequences (4K+ tokens), cache can consume more memory than model weights. Optimizing this trade-off between speed and memory is critical for deploying efficient inference systems.

**Goals**:
- Implement and profile standard KV cache mechanism in transformer models
- Compare memory-speed trade-offs across different caching strategies (quantization, pruning, eviction)
- Build efficient batched inference system handling dynamic sequence lengths
- Analyze cache behavior across model sizes (1B-13B) and context lengths (512-32K tokens)
- Measure throughput and latency improvements in realistic generation scenarios

**Technical Challenges**:
- Balance memory consumption vs computational overhead
- Implement cache quantization without degrading generation quality
- Design effective cache eviction policies for memory-constrained environments
- Handle multi-head and grouped-query attention architectures efficiently

**Datasets**:
- CNN/DailyMail and XSUM (summarization with long inputs)
- ShareGPT and MT-Bench (multi-turn dialogues)
- LongBench (long-context understanding)
- OpenWebText or C4 (open-domain generation)

**Suggested Approaches**:
- Baseline: standard full KV cache implementation
- Quantized caching (INT8, INT4, mixed-precision)
- Multi-Query Attention (MQA) and Grouped-Query Attention (GQA)
- PagedAttention with non-contiguous memory blocks

**Evaluation Metrics**: Latency (TTFT, per-token), throughput (tokens/sec), memory usage (peak GPU memory), generation quality (perplexity, ROUGE), cache efficiency (compression ratio), scaling analysis vs sequence length

---

### 12. Production-Grade Multi-Model Serving Infrastructure

**Context**: Deploying NLP models in production requires efficient multi-model serving, traffic management, monitoring, and reliability. Organizations need systems that handle multiple specialized models (different tasks, sizes, languages), varying traffic patterns, and resource constraints. This software engineering-focused project emphasizes building production-ready infrastructure with vLLM or similar frameworks, focusing on scalability, observability, and operational excellence rather than model development.

**Goals**:
- Build multi-model serving system hosting 5-10 models (1B-7B parameters) with intelligent routing
- Implement RESTful API with OpenAI-compatible endpoints and authentication
- Deploy comprehensive monitoring stack (Prometheus, Grafana, distributed tracing)
- Create load testing framework and demonstrate system performance under stress
- Design zero-downtime deployment with model versioning and auto-scaling

**Technical Challenges**:
- GPU memory management across multiple models (swapping, fragmentation, cold starts)
- Request batching and fair scheduling across different models
- Graceful degradation under high load and concurrent requests
- Distributed system monitoring, debugging, and cost optimization

**Datasets** (for testing and benchmarking):
- SST-2, IMDB (sentiment analysis)
- CoNLL-2003 (NER)
- AG News (classification)
- OpenWebText samples (generation)

**Suggested Approaches**:
- Use vLLM, Ray Serve, or TensorRT-LLM as serving framework
- FastAPI for async API gateway with Redis caching
- Docker + Kubernetes for orchestration (Docker Compose minimum)
- Implement continuous batching, streaming responses, health checks

**Evaluation Metrics**: Latency percentiles (p50, p95, p99), throughput (requests/sec), GPU utilization, uptime, error rates, cost per 1M tokens, code coverage (>80%), load test performance

---

### 13. Multi-Agent LLM System for Legal and Business Advisory

**Context**: Entrepreneurs and business owners face complex legal and regulatory questions when establishing or operating companies across different jurisdictions (company formation, tax optimization, compliance requirements, licensing). These queries require coordinating information from multiple specialized sources (legal databases, tax codes, regulatory APIs, company registries). A multi-agent system can decompose complex questions, route them to specialized agents with access to different data sources and APIs, synthesize responses, and provide actionable guidance with proper citations.

**Goals**:
- Design multi-agent architecture with specialized agents (company formation, taxation, compliance, industry-specific regulations)
- Implement API integration layer for legal databases (e.g., OpenCorporates, World Bank Doing Business, tax treaty APIs, regulatory databases)
- Build intelligent query routing and agent orchestration using LangGraph, AutoGen, or CrewAI
- Create conversation management handling multi-turn dialogues with context retention across jurisdictions
- Implement retrieval-augmented generation (RAG) for jurisdiction-specific legal/regulatory documents
- Design answer synthesis aggregating information from multiple agents with proper source attribution

**Technical Challenges**:
- Handle conflicting or jurisdiction-specific legal information across agents
- Design robust API error handling and fallback mechanisms for external services
- Ensure factual accuracy and prevent legal hallucinations (critical for advisory context)
- Implement proper citation and source attribution for legal references
- Manage conversation state across multiple agent interactions and API calls
- Balance response comprehensiveness with latency constraints
- Handle ambiguous queries requiring clarification or multi-step decomposition

**Datasets**:
- LegalBench (legal reasoning benchmark)
- MultiLegalPile (multi-jurisdiction legal corpus)
- Company formation guides and regulatory documents from government websites (US, UK, EU, Singapore, UAE)
- Tax code documents (IRS publications, OECD tax treaties)
- FreeAsk (legal question answering dataset)
- World Bank Doing Business reports
- SEC filings and business registration requirements

**APIs to Integrate**:
- OpenCorporates API (company registry data)
- OpenFIGI or similar (financial entity identification)
- Government business registration APIs (Companies House UK, SEC EDGAR, etc.)
- Tax treaty databases and calculators
- Legal information APIs (Caselaw Access Project, CourtListener)
- World Bank/OECD APIs for business environment data

**Suggested Approaches**:
- Multi-agent framework: LangGraph, AutoGen, CrewAI, or custom orchestration
- RAG pipeline with vector database (Pinecone, Weaviate, Chroma) for legal documents
- Agent specialization: router agent → specialist agents (formation/tax/compliance) → synthesizer agent
- Tool-use and function calling for API integration
- Implement agent memory and conversation history management
- Chain-of-thought prompting for complex legal reasoning
- Confidence scoring and uncertainty quantification for responses

**Evaluation Metrics**: 
- Answer accuracy on legal/business QA benchmarks (exact match, F1, legal-BERT similarity)
- API integration success rate and latency
- Multi-agent coordination efficiency (number of agent calls, orchestration latency)
- Citation accuracy and source attribution quality
- User study evaluation (helpfulness, accuracy, completeness ratings from business professionals)
- Hallucination rate (factual consistency checks)
- End-to-end response time
- Ablation study: single LLM vs multi-agent performance

**Demo ideas**:
- Interactive chat interface for business queries
- Visualization of agent orchestration flow (which agents were called, API requests made)
- Display of sources and citations for each answer component
- Support for follow-up questions maintaining conversation context
- Example queries: "How do I form an LLC in Delaware vs Singapore?", "What are the tax implications of establishing a holding company in Ireland?", "What licenses do I need to start a fintech company in the EU?"

---

## Personal Project Proposal

You can propose your own NLP project instead of selecting one of the suggested projects, but it must be comparable in scope and difficulty. Make sure your proposal covers the following checklist:

### Minimal Requirements for Personal Projects

- **Problem Definition**: Clearly define a real-world NLP challenge with practical applications
- **Dataset**: Identify at least one substantial dataset (or plan for data collection/generation) with justification for why it's suitable
- **Technical Complexity**: The project must demonstrate advanced NLP concepts beyond basic text classification (e.g., multi-task learning, retrieval systems, generation with constraints, cross-lingual transfer, etc.)
- **Model Architecture**: Propose at least 2-3 different model architectures or approaches to compare
- **Evaluation Framework**: Define clear evaluation metrics beyond simple accuracy (precision/recall/F1, BLEU/ROUGE, human evaluation, etc.)
- **Baseline Comparisons**: Plan for comparing against at least 2 baseline methods
- **Error Analysis**: Outline methodology for categorizing and analyzing errors 
- **Interactive Demo**: Sketch out features for a Streamlit/Gradio demo showcasing your system
- **Deliverables**: Confirm you can provide all mandatory deliverables (code repository, technical report, demo, Docker deployment)

### Proposal Submission Requirements

Your project proposal should include:

1. **Title and Abstract** (200 words): What problem are you solving and why is it important?
2. **Background and Motivation** (300-500 words): Context, related work, gap your project addresses
3. **Dataset Description**: Name, size, source, accessibility, preprocessing needs
4. **Proposed Approach**: 
   - Model architectures you plan to implement
   - Training strategy
   - Experimental design
5. **Expected Challenges**: What technical difficulties do you anticipate?
6. **Evaluation Plan**: Metrics, baselines, ablations
7. **Timeline**: Week-by-week breakdown of tasks
8. **Team Composition** (if applicable): Who will work on what

### Approval Process

- Submit your proposal to the instructor by **[PROPOSAL DEADLINE]**
- Include a 1-page PDF with the above sections
- Be prepared to discuss and refine your proposal
- Final approval required before proceeding

### Examples of Acceptable Personal Projects

✅ **GOOD Personal Project Ideas**:
- Medical report generation from clinical notes with privacy preservation
- Code-mixed speech recognition for multilingual communities
- Stance detection in political debates with argument mining
- Scientific paper review generation with evidence extraction
- Dialogue state tracking for task-oriented conversational AI

❌ **REJECTED Personal Project Ideas**:
- Basic sentiment analysis on movie reviews (too simple)
- Text classification with no novel aspects (not advanced enough)
- Projects relying entirely on commercial APIs without implementation (violates prohibited practices)
- Vague proposals without clear dataset or evaluation plan (insufficient planning)

---

## Grading Rubric Details

### Implementation (30 points)
- **Code correctness** (10 pts): Models train and evaluate without errors, proper handling of edge cases
- **Code quality** (8 pts): Clean structure, documentation, PEP8 compliance, type hints
- **Efficiency** (6 pts): Reasonable runtime, memory usage, optimization where appropriate
- **Reproducibility** (6 pts): Fixed seeds, clear instructions, requirements.txt, configurations

### Experimentation (20 points)
- **Baseline comparison** (6 pts): Compare against at least 2 baseline methods
- **Ablation studies** (8 pts): Remove components systematically, analyze impact (minimum 3 ablations)
- **Hyperparameter tuning** (3 pts): Justify hyperparameter choices with experiments
- **Statistical significance** (3 pts): Report confidence intervals or significance tests

### Error Analysis (15 points)
- **Quantitative analysis** (5 pts): Categorize 100+ errors, provide statistics per category
- **Qualitative analysis** (5 pts): Deep dive into representative examples
- **Insights** (5 pts): What patterns emerged? Why does the model fail? How to improve?

### Technical Report (15 points)
- **Clarity** (5 pts): Well-written, logical flow, proper academic style
- **Completeness** (5 pts): All required sections present with adequate detail
- **Methodology** (5 pts): Clear description allowing replication

### Demo & Presentation (10 points)
- **Demo functionality** (4 pts): Works smoothly, handles various inputs
- **UI/UX** (2 pts): Intuitive, visually clear, informative
- **Presentation** (4 pts): Clear explanation, time management, answers questions

### Documentation (5 points)
- **README** (3 pts): Complete, accurate, easy to follow
- **Code comments** (2 pts): Adequate documentation in code

### Docker & Deployment (5 points)
- **Dockerfile** (3 pts): Builds successfully, runs correctly
- **Ease of use** (2 pts): Simple commands, minimal setup required

---

## Guidelines for success 

By submitting this project, you certify that:

- Start with a simple approach to have a baseline
- The code and written work are your own (or your team's)
- You have properly cited all external sources 
- You are welcome to use coding agents (Claude Code, Copilot etc.), but we expect you to be critical and knowledgeable about the solution you submit 🙈

