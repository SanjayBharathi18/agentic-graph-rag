# Agentic Graph RAG System - Complete Setup Guide

A sophisticated agentic graph retrieval-augmented generation system using OpenAI, Neo4j, and intelligent query routing.

## 📋 Prerequisites

### 1. **Neo4j Aura Database Account**
- Sign up at [https://neo4j.com/cloud/aura/](https://neo4j.com/cloud/aura/)
- Create a free instance
- Save your connection URI, username, and password

### 2. **OpenAI API Key**
- Get your API key from [https://platform.openai.com/api-keys](https://platform.openai.com/api-keys)
- Ensure you have credits available

### 3. **Python 3.8+**
```bash
python --version  # Should be 3.8 or higher
```

## 🚀 Installation

### Step 1: Clone/Download the Project

```bash
# Create project directory
mkdir agentic-graph-rag
cd agentic-graph-rag
```

### Step 2: Install Dependencies

**Option A: Using requirements.txt (Recommended)**
```bash
# Install all dependencies at once
pip install -r requirements.txt
```

**Option B: Manual installation**
```bash
# Install packages individually
pip install python-dotenv neo4j openai langchain langchain-community langchain-openai langchain-experimental pymupdf pypdf tqdm
```

**Option C: Using virtual environment (Best Practice)**
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
````

### Step 3: Setup Environment Variables

1. **Create a `.env` file** in your project root:

```bash
# Copy the template
cp .env.template .env
```

2. **Edit `.env` with your credentials:**

```env
# Neo4j Configuration
NEO4J_URI=neo4j+s://xxxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password

# OpenAI Configuration
OPENAI_API_KEY=sk-your-openai-key-here

# Model Configuration
OPENAI_LLM_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSION=1536

# Adjust based on your tier
OPENAI_TPM_LIMIT = 30_000 # Tokens per minute limit for OpenAI API

# Data Path
PDF_DATA_PATH=/path/to/your/documents
# Example: D:/LyzrAI/Data
```

### Step 4: Prepare Your PDFs

```bash
# Create data directory
mkdir Data  # Windows
# or
mkdir -p Data     # Linux/Mac

# Add your PDF files to this directory
```

## 📁 Project Structure

```
agentic-graph-rag/
├── README.md                      # Basic approach and architecture
├── DETAILED_APPROACH.md                    # Deep reasoning and explanation
├── SETUP_GUIDE.md                 # Quick set up to run the system
├── requirements.txt               # List of packages required to run the system
├── .env                           # Environment variables (create this)
├── .env.template                  # Environment template
├── Ingestion
|    ├──ingestion.py               # Main ingestion pipeline
|    ├──graph_ingestion.py         # Graph extraction module
|    └──embedding_ingestion.py     # Vector embedding module
├── Agents      
|   ├── orchestrator_agent.py      # Main orchestrator
|   ├── semantic_search_agent.py   # Semantic search agent
|   └── graph_traversal_agent.py   # Graph traversal agent
└── Data/                          # Your PDF files
```

### Step 5: Data Ingestion

Run the complete ingestion pipeline:

```bash
python -m Ingestion.ingestion
```

This will:
1. ✅ Verify environment variables
2. ✅ Check for PDF files
3. ✅ Extract knowledge graph (entities & relationships)
4. ✅ Generate vector embeddings
5. ✅ Store everything in Neo4j

**Expected Output:**
```
======================================================================
          MULTI-AGENT RAG INGESTION PIPELINE
======================================================================

Verifying environment variables...
✓ All required environment variables found

✓ Found 5 PDF file(s) in D:\LyzrAI\Data

Ready to start ingestion? (y/n) [y]: y

======================================================================
                    STEP 1: GRAPH INGESTION
======================================================================
Starting graph extraction...
✓ Graph ingestion completed successfully

======================================================================
                   STEP 2: EMBEDDING INGESTION
======================================================================
Starting document embedding...
✓ Embedding ingestion completed successfully

======================================================================
               INGESTION PIPELINE COMPLETE
======================================================================
✓ Total processing time: 5m 32s
```

### Step 6: Query with Orchestrator

Run the orchestrator in interactive mode:

```bash
python -m Agents.orchestrator
```

**Example Session:**

```
======================================================================
          ORCHESTRATOR AGENT - INTERACTIVE MODE
======================================================================

The orchestrator will automatically select the best agent for your query.
Type your questions below. Type 'quit' or 'exit' to stop.

You: What is machine learning?

======================================================================
PROCESSING QUERY
======================================================================

[Analyzing Query...]
  → Selected Agent: SEMANTIC_SEARCH
  → Confidence: 95.0%
  → Reasoning: Content-based query requiring document search

[Retrieving Context from SEMANTIC_SEARCH...]
  ✓ Context retrieved successfully

[Generating Augmented Answer...]
  ✓ Answer generated successfully

======================================================================
RESPONSE
======================================================================

User Query: What is machine learning?

Response:

Answer: Machine learning is a subset of artificial intelligence that 
enables systems to learn and improve from experience without being 
explicitly programmed. According to the retrieved documents, it involves 
algorithms that can identify patterns in data, make predictions, and 
adapt their behavior. The key characteristic is automatic improvement 
through exposure to more data over time.

Agents Used: [Semantic Search, Confidence: 95.0%]

======================================================================

You: Who worked at Google?

======================================================================
PROCESSING QUERY
======================================================================

[Analyzing Query...]
  → Selected Agent: GRAPH_TRAVERSAL
  → Confidence: 98.0%
  → Reasoning: Relationship-based query about employment connections

[Retrieving Context from GRAPH_TRAVERSAL...]
  ✓ Context retrieved successfully

[Generating Augmented Answer...]
  ✓ Answer generated successfully

======================================================================
RESPONSE
======================================================================

User Query: Who worked at Google?

Response:

Answer: Based on the knowledge graph, the following individuals have 
employment relationships with Google: John Smith (Software Engineer, 
2018-2020), Sarah Johnson (Product Manager, 2019-2021), and Michael 
Chen (Senior Developer, 2017-2022). These connections demonstrate 
Google's role as a major technology employer in the dataset.

Agents Used: [Graph Traversal, Confidence: 98.0%]

======================================================================
```

## 🎯 Query Types & Agent Selection

### Semantic Search Agent
**Automatically selected for:**
- ✅ "What is..." questions
- ✅ "How does..." questions
- ✅ "Explain..." requests
- ✅ Topic-based queries
- ✅ Factual information requests

**Example queries:**
- "What are the benefits of Python?"
- "Explain quantum computing"
- "How does photosynthesis work?"
- "What is the difference between AI and ML?"

### Graph Traversal Agent
**Automatically selected for:**
- ✅ "Who worked at..." questions
- ✅ "Which companies..." questions
- ✅ Relationship queries
- ✅ Connection finding
- ✅ Network analysis

**Example queries:**
- "Who worked at Microsoft?"
- "What companies is Kavin K P connected to?"
- "How is Company A related to Company B?"
- "What are the connections between these people?"


## 🔧 Troubleshooting Quick Fixes

### "Neo4j connection failed"
```bash
# Check your Neo4j Aura instance is running
# Verify credentials in .env match Neo4j console
```

### "OpenAI API error"
```bash
# Verify API key is correct
# Check you have credits: https://platform.openai.com/usage
```

### "No PDF files found"
```bash
# Check PDF_DATA_PATH in .env
# Ensure PDFs exist in that folder
# Use full absolute path
```

### "Import error"
```bash
# Reinstall dependencies
pip install --upgrade python-dotenv neo4j openai langchain langchain-community langchain-openai
```

## 📈 Testing Your Setup

### Test 1: Verify Neo4j Connection
```python
from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()
driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
)
driver.verify_connectivity()
print("✓ Neo4j connected!")
```

### Test 2: Verify OpenAI API
```python
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Say hi"}]
)
print(f"✓ OpenAI connected! {response.choices[0].message.content}")
```

### Test 3: Check Neo4j Data After Ingestion
Open Neo4j Browser and run:
```cypher
// Count nodes
MATCH (n) RETURN count(n) as nodes

// Count relationships  
MATCH ()-[r]->() RETURN count(r) as relationships

// Count documents
MATCH (d:Document) RETURN count(d) as documents

// Sample entities
MATCH (n) RETURN labels(n)[0] as type, n.id as id LIMIT 10
```


## 💡 Tips for Best Results

1. **PDF Quality**: Clean, text-based PDFs work best (not scanned images)
2. **Document Types**: Works great with resumes, research papers, technical docs
3. **Query Specificity**: Be specific in questions for better answers


## 🆘 Support & Resources

- **Neo4j Documentation**: [https://neo4j.com/docs/](https://neo4j.com/docs/)
- **OpenAI API Docs**: [https://platform.openai.com/docs](https://platform.openai.com/docs)
- **LangChain Docs**: [https://python.langchain.com/](https://python.langchain.com/)
