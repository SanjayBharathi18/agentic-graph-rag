# Agentic Graph RAG System with Intelligent Query Routing

A sophisticated retrieval-augmented generation (RAG) system that intelligently routes queries to specialized agents based on query type, powered by OpenAI and Neo4j.

## 🌟 Features

- **🤖 Intelligent Query Routing**: Automatically classifies queries and routes to optimal agent
- **📊 Knowledge Graph Extraction**: Builds entity-relationship graphs from documents
- **🔍 Semantic Search**: Vector-based similarity search with LLM reranking
- **🕸️ Graph Traversal**: Relationship-based queries using Neo4j
- **💡 LLM-Augmented Answers**: All responses enhanced with reasoning and synthesis
- **⚙️ Fully Configurable**: Easy setup via environment variables

## 🏗️ Architecture

![Agentic Graph RAG Architecture](./Images/Architecture.png)  
*Figure 1: Overview of Knowledge Graph Construction and Agentic Retrieval Workflow.*


## 🔄 Workflow

### 🧩 Knowledge Graph Construction Pipeline

1. **User Uploads Files** → PDF, TXT, or MD files are uploaded via the UI.
2. **Backend Starts Processing** → The "Generate Knowledge Base" button triggers the backend pipeline.
3. **Document Loading & Chunking** → Files are read using loaders (like PyMuPDFLoader), then split into manageable chunks.
4. **Ontology Generation** →
   * Chunks are sent to an LLM (OpenAI) to infer entities, relationships, and properties.
   * The ontology is stored and can be refined visually.
5. **Graph Construction** →
   * The LLMGraphTransformer (or similar) extracts nodes and relationships based on the ontology.
   * Each node/edge gets an embedding (using OpenAI embeddings).
   * Duplicate entities across chunks are merged (entity resolution).
6. **Data Storage** →
   * Graph data → stored in Neo4j / AWS Neptune.
   * Embeddings → stored in Pinecone / vector DB with references to the graph nodes.

### 🤖 Agentic Retrieval System

1. **User Query** → User asks a question in chat.
2. **Orchestrator Agent** →
   * Analyzes the query and decides which sub-agent(s) to use:
      * **Semantic Search Agent** → gets meaning-based results from vector DB.
      * **Graph Traversal Agent** → explores relationships in graph DB.
      * **Logical Filtering Agent** → applies filters (dates, attributes) via Cypher queries.
3. **Agent Execution** → Each agent retrieves context from its database.
4. **Orchestrator Reasoning** → Combines all retrieved results, performs reasoning, and generates a coherent answer (via LLM).
5. **Response Delivery** → Streams the reasoning trace and final response back to the user in natural language.


## 💬 Example Usage

### Interactive Mode
```bash
python -m Agents.orchestrator
```

```
You: What is machine learning?

User Query: What is machine learning?

Response:

Answer: Machine learning is a subset of artificial intelligence that enables 
systems to learn and improve from experience without being explicitly programmed. 
According to the retrieved documents, it involves algorithms that identify 
patterns in data and make predictions...

Agents Used: [Semantic Search, Confidence: 95.0%]
```


## 📦 Components

| Component | Purpose |
|-----------|---------|
| `ingestion.py` | Main pipeline - runs graph and embedding ingestion |
| `orchestrator.py` | Query router with LLM augmentation |
| `semantic_search_agent.py` | Vector-based document search |
| `graph_traversal_agent.py` | Relationship-based graph queries |

