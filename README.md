# Adaptive Agentic RAG System

An adaptive Retrieval-Augmented Generation (RAG) system built with LangGraph that dynamically routes user queries between a vector knowledge base and web search, evaluates retrieved context, checks generated responses for hallucinations, and applies corrective actions before returning a final answer.

Unlike traditional RAG pipelines that follow a fixed **Retrieve → Generate → Answer** sequence, this project uses a stateful graph workflow to make decisions at different stages of the RAG pipeline.

The system can:

* Route queries between vector retrieval and web search
* Retrieve relevant documents from a vector database
* Grade retrieved documents for relevance
* Fall back to web search when retrieved context is insufficient
* Generate context-grounded responses
* Check generated responses for hallucinations
* Evaluate whether the response actually answers the user's question
* Regenerate or change retrieval strategy based on evaluation results

---

## Why Adaptive RAG?

A traditional RAG pipeline generally follows a fixed workflow:

```text
Question
    ↓
Retrieve Documents
    ↓
Generate Answer
    ↓
Final Response
```

This approach has several limitations:

* The query may not belong to the knowledge base.
* Retrieved documents may be irrelevant.
* Retrieved context may be insufficient.
* The LLM may generate an unsupported answer.
* A grounded answer may still fail to address the user's question.

This project addresses these limitations using an adaptive LangGraph workflow with routing, retrieval grading, hallucination detection, answer evaluation, and corrective execution paths.

---

## Architecture
<img width="327" height="623" alt="image" src="https://github.com/user-attachments/assets/b52ab292-cf9e-4b67-9d64-973dc6bc07ea" />
## Architecture

The system uses a stateful adaptive RAG workflow that dynamically routes queries, evaluates retrieval quality, performs corrective web search, and validates generated responses before returning a final answer.

```mermaid
---
config:
  flowchart:
    curve: linear
---
flowchart TD

    START([User Question])
    ROUTER{Query Router}

    RETRIEVE[Retrieve Documents<br/>Vector Store]
    GRADE{Grade Documents}
    WEB[Web Search]

    GENERATE[Generate Answer]
    GROUNDED{Grounded in<br/>Evidence?}
    USEFUL{Answer Useful?}

    END([Final Answer])

    START --> ROUTER

    ROUTER -->|Vector Store| RETRIEVE
    ROUTER -->|Web Search| WEB

    RETRIEVE --> GRADE

    GRADE -->|Relevant| GENERATE
    GRADE -->|Insufficient| WEB

    WEB --> GENERATE

    GENERATE --> GROUNDED

    GROUNDED -->|Not Supported| GENERATE
    GROUNDED -->|Supported| USEFUL

    USEFUL -->|Useful| END
    USEFUL -->|Not Useful| WEB
```

### Workflow Decisions

The workflow handles three major failure scenarios:

| Failure Scenario | Corrective Action |
|---|---|
| Retrieved documents are insufficient | Perform web search and generate using augmented context |
| Generated answer is not supported by evidence | Regenerate the answer |
| Answer is grounded but not useful | Perform web search and generate again |

The workflow supports both **proactive routing** and **corrective fallback**. The query router initially selects either the internal vector knowledge base or web search. During execution, retrieval and generation quality checks can dynamically redirect the workflow when the available context or generated response is insufficient.

The workflow is implemented as a stateful graph using LangGraph, where nodes perform individual operations and conditional edges determine the next action.

---

## Workflow

### 1. Query Routing

The system first analyzes the user's question and decides whether the query should be answered using:

* the vector knowledge base, or
* external web search.

This prevents every query from being forced through the same retrieval strategy.

---

### 2. Vector Retrieval

For questions related to the indexed knowledge base, the system performs semantic retrieval from the vector store.

Relevant document chunks are retrieved and passed to the next stage of the graph.

---

### 3. Document Relevance Grading

Each retrieved document is evaluated for relevance to the original question.

The grader determines whether the retrieved context contains useful information for answering the query.

If the retrieved context is insufficient, the workflow can trigger web search to supplement the available information.

---

### 4. Web Search Fallback

When the query requires external information or the retrieved documents are insufficient, the workflow performs web search using Tavily.

The search results are added to the available context before answer generation.

---

### 5. Response Generation

The generation chain receives:

* the original question
* the retrieved or searched context

The LLM then generates an answer grounded in the available evidence.

---

### 6. Hallucination Detection

The generated answer is evaluated against the available documents.

The hallucination grader checks whether the response is supported by the retrieved evidence.

If the answer is unsupported, the workflow can regenerate the response.

---

### 7. Answer Usefulness Evaluation

A grounded answer is not automatically considered useful.

The answer grader separately checks whether the generated response actually addresses the user's original question.

Depending on the result, the workflow can:

* return the final answer,
* regenerate the response, or
* use web search to gather additional information.

---

## Key Features

### Adaptive Query Routing

Routes questions between the vector store and web search depending on the nature of the query.

### Retrieval Quality Evaluation

Evaluates retrieved documents before using them for response generation.

### Corrective RAG Workflow

Uses fallback strategies when the initial retrieval context is insufficient.

### Hallucination Detection

Checks whether generated responses are grounded in retrieved evidence.

### Answer Quality Evaluation

Separately evaluates whether the generated response actually answers the user's question.

### Stateful Graph Orchestration

Uses LangGraph to model the workflow as nodes, edges, conditional transitions, and corrective loops.

### Structured LLM Outputs

Uses structured outputs for routing and grading decisions, making graph transitions easier to control programmatically.

### Local Embeddings

Uses Ollama embeddings for semantic document representation and retrieval.

---

## Technology Stack

| Technology    | Purpose                                                             |
| ------------- | ------------------------------------------------------------------- |
| Python        | Core application development                                        |
| LangGraph     | Stateful workflow and conditional orchestration                     |
| LangChain     | LLM chains, prompts, retrieval integration, and document processing |
| Chroma        | Local vector storage and semantic retrieval                         |
| Ollama        | Local embedding generation                                          |
| Groq          | LLM inference                                                       |
| Tavily        | External web search                                                 |
| Pydantic      | Structured outputs for routing and grading                          |
| python-dotenv | Environment configuration                                           |

---

## Project Structure

```text
Adaptive-agentic-rag/
│
├── graph/
│   │
│   ├── chains/
│   │   ├── answer_grader.py
│   │   ├── generation.py
│   │   ├── hallucination_grader.py
│   │   ├── retrieval_grader.py
│   │   └── router.py
│   │
│   ├── nodes/
│   │   ├── generate.py
│   │   ├── grade_document.py
│   │   ├── retrieve.py
│   │   └── web_search.py
│   │
│   ├── graph.py
│   ├── state.py
│   └── constants.py
│
├── ingestion.py
├── main.py
├── Agent_graph.png
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

---

## Graph Components

### Nodes

The workflow is divided into reusable nodes:

| Node            | Responsibility                                  |
| --------------- | ----------------------------------------------- |
| Retrieve        | Retrieves documents from the vector store       |
| Grade Documents | Evaluates retrieved document relevance          |
| Web Search      | Retrieves external information when required    |
| Generate        | Generates an answer using the available context |

### Decision Chains

The system uses separate LLM chains for different evaluation responsibilities:

| Chain                | Responsibility                                     |
| -------------------- | -------------------------------------------------- |
| Router               | Selects vector retrieval or web search             |
| Retrieval Grader     | Evaluates document relevance                       |
| Hallucination Grader | Checks whether the answer is supported by evidence |
| Answer Grader        | Checks whether the answer addresses the question   |
| Generation Chain     | Produces the final response from context           |

Separating these responsibilities makes the workflow easier to understand, debug, and extend.

---

## Getting Started

### Prerequisites

Make sure the following are available:

* Python 3.11+
* uv package manager
* Ollama
* required API keys for hosted services used by the project

---

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Adaptive-agentic-rag
```

---

### 2. Install Dependencies

Using uv:

```bash
uv sync
```

---

### 3. Configure Environment Variables

Create a `.env` file in the project root and add the required credentials.

Example:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Do not commit the `.env` file to version control.

---

### 4. Start Ollama

Ensure Ollama is installed and running locally.

Pull the embedding model used by the project:

```bash
ollama pull nomic-embed-text
```

---

### 5. Run Document Ingestion

Run the ingestion pipeline to load, split, embed, and store the source documents:

```bash
uv run python ingestion.py
```

---

### 6. Run the Agentic RAG Workflow

```bash
uv run python main.py
```

The application will execute the LangGraph workflow and dynamically determine the appropriate retrieval and generation path.

---

## Example Decision Flow

Consider a question that belongs to the indexed knowledge domain.

```text
Question
    ↓
Router selects Vector Store
    ↓
Retrieve Documents
    ↓
Grade Document Relevance
    ↓
Generate Answer
    ↓
Check Groundedness
    ↓
Check Answer Usefulness
    ↓
Final Answer
```

If the retrieved context is insufficient:

```text
Retrieve Documents
    ↓
Grade Documents
    ↓
Insufficient Context
    ↓
Web Search
    ↓
Generate Answer
```

If the generated answer is unsupported:

```text
Generate Answer
    ↓
Hallucination Grader
    ↓
Unsupported
    ↓
Regenerate
```

This adaptive behavior is the primary difference between the project and a fixed RAG chain.

---

## What I Learned

This project was built to understand how RAG systems can evolve beyond simple retrieval pipelines.

Key areas explored include:

* designing stateful LLM workflows with LangGraph
* implementing conditional graph routing
* separating retrieval relevance from answer quality
* using structured LLM outputs for workflow decisions
* building corrective RAG execution paths
* combining vector retrieval with external web search
* detecting unsupported LLM responses
* designing feedback loops for response regeneration
* separating graph orchestration, operational nodes, and LLM chains

One of the key learnings from this project was that RAG quality is not only a generation problem. Query routing, retrieval relevance, context sufficiency, groundedness, and answer usefulness need to be handled as separate concerns.

---

## Current Limitations

The current implementation is intended as a portfolio and learning project focused on Agentic RAG architecture.

Current limitations include:

* a limited predefined knowledge base
* local vector storage
* no dedicated frontend or REST API
* no systematic offline evaluation dataset
* no reranking stage
* no hybrid sparse and dense retrieval
* limited retry and failure-management strategies
* no production deployment configuration

These limitations provide clear directions for future development.

---

## Future Improvements

Planned and potential improvements include:

* adding retry limits and explicit graph termination controls
* query rewriting before repeated retrieval
* hybrid sparse and dense retrieval
* reranking retrieved documents before generation
* improved source metadata preservation
* incremental document ingestion
* duplicate document detection
* evaluation datasets for routing and retrieval quality
* faithfulness and answer relevance metrics
* graph-level latency and execution-path monitoring
* FastAPI backend
* interactive frontend
* streaming responses
* Docker containerization
* automated testing
* CI/CD pipeline
* cloud deployment

---

## Design Philosophy

The goal of this project is not to add autonomous behavior for its own sake.

The workflow introduces decision-making only where it addresses a specific RAG failure mode:

* routing addresses knowledge-source selection,
* document grading addresses poor retrieval quality,
* web search addresses missing context,
* hallucination grading addresses unsupported generation,
* answer grading addresses responses that are grounded but not useful.

This approach keeps the graph understandable while demonstrating how adaptive and corrective behavior can improve the design of RAG systems.

---

## Author

Developed as part of a hands-on exploration of Retrieval-Augmented Generation, LLM agents, tool calling, and stateful AI workflow orchestration.
