# Multi-Agent RAG System: Detailed Technical Explanation

## System Overview

This document provides a comprehensive technical explanation of a multi-agent Retrieval-Augmented Generation (RAG) system that combines knowledge graph construction with intelligent query routing. The system is divided into two main components:

1. **Knowledge Graph Construction Pipeline** (Backend)
2. **Agentic Retrieval System** (Frontend and Backend)

---

## Part 1: Knowledge Graph Construction Pipeline

![Graph Construction Pipeline](./Images/GraphDB_Pipeline.png)  
*Figure 1: Overview of Knowledge Graph Construction and Agentic Retrieval Workflow.*

### Phase 1: Document Intake & Normalization

#### 1.1 File Upload and Registry

**User Action:**
- User uploads documents (PDF, TXT, MD, etc.) via the Ingestion API
- System creates a file registry record with metadata:
  ```json
  {
    "doc_id": "unique_identifier",
    "user_id": "user_identifier",
    "mime": "application/pdf",
    "checksum": "file_hash",
    "source": "original_filename",
    "tags": ["domain", "category"],
    "created_at": "timestamp"
  }
  ```

#### 1.2 Document Conversion

**Supported Formats:**
- **PDF → Text**: Using PyMuPDF (fitz) for extraction
- **Markdown → Text**: Preserves structured hints (headings, lists, links)
- **TXT → Text**: Direct text extraction

**Preservation Features:**
- Page and section offsets maintained
- Source URI preserved for provenance tracking
- Character-level offset tracking for citations

#### 1.3 Optional Parsing Helpers

**Advanced Extraction:**
- **Tables**: Extracted using Camelot/Tabula or fitz → JSON blocks
- **Figures/Captions**: Detected and stored as references
- **Language Detection**: Unicode NFC normalization applied

---

### Phase 2: Document Chunking Strategy

#### 2.1 Semantic Splitting

**Approach:**
- Use `RecursiveCharacterTextSplitter` from LangChain
- Structure-aware splitting respecting document boundaries

**Parameters:**
- **Chunk Size**: 700-1,200 characters (~150-250 tokens)
- **Overlap**: 10-15% between consecutive chunks
- **Boundary Respect**: Maintains headings, lists, paragraph integrity

**Metadata Attachment:**
- Section titles attached to each chunk
- Page numbers and doc_id for traceability
- Table/figure notes as separate "context chunks" with `same_page` metadata

---

### Phase 3: Ontology Generation

#### 3.1 LLM-Driven Ontology Creation

**Process:**
1. Select representative document slices from corpus
2. Provide domain hints to LLM (GPT-4 or similar)
3. LLM proposes ontology structure:
   - **Classes**: Entity types (Person, Organization, Product, etc.)
   - **Relationships**: Edge types (WORKS_AT, CREATED, RELATED_TO)
   - **Attributes**: Properties for entities and relationships
   - **Constraints**: Cardinality, required fields, hierarchies
   - **Hierarchies**: Parent-child relationships between classes

#### 3.2 Schema Object Creation

**Output Format:**
- JSON/OWL/Turtle representation
- Version tagging: `ontology.v{major.minor.patch}`
- Stored for version control and rollback capability

#### 3.3 Human-in-the-Loop Refinement

**Visual Ontology Editor Features:**
- Rename classes and relationships
- Collapse duplicate entities
- Add inverse relationships
- Define cardinalities and required attributes
- Validate with "retrieval testing" sandbox

**Retrieval Testing Sandbox:**
- Run sample questions against draft schema
- Verify key relationship paths exist
- Ensure query coverage before deployment

---

### Phase 4: Knowledge Graph Construction

#### 4.1 Entity and Relationship Extraction

**LLMGraphTransformer Process:**
- Operates on each chunk/section independently
- Constrained by the generated ontology schema
- Extracts:
  - **Nodes**: Entities with types, attributes, source spans
  - **Relationships**: Edges with types, properties, confidence scores
  - **Provenance**: Links to source document, page, character offsets

**Output Format:**
```python
GraphDocument {
  nodes: [Entity],
  relationships: [Relationship],
  doc_id: str,
  page: int,
  char_offsets: (start, end)
}
```

#### 4.2 Entity Resolution & Deduplication

**Multi-Stage Approach:**

1. **Blocking Keys**
   - Normalized entity names (lowercase, trimmed)
   - Create candidate pairs for comparison

2. **Similarity Scoring**
   - Embedding similarity (cosine distance)
   - String matching rules:
     - Levenshtein distance
     - Jaro-Winkler similarity
   - Threshold-based clustering

3. **LLM Tie-Breaker**
   - Used only for borderline clusters
   - Budget-capped to control costs
   - Provides final decision on entity merging

4. **Canonical Entity Management**
   - Maintain `canonical_id` for each entity cluster
   - Create `sameAs` edges between duplicates
   - Store confidence scores for each merge decision

#### 4.3 Embedding Generation

**For Each Node and Relationship:**
- Generate embeddings using OpenAI embedding models
  - `text-embedding-3-large` (high quality)
  - `text-embedding-3-small` (cost-optimized)
- Embeddings used for semantic similarity in retrieval

---

### Phase 5: Database Storage

#### 5.1 Graph Database Storage

**Neo4j Aura DB / AWS Neptune:**

**Neo4j Operations:**
- Use `MERGE` statements for idempotent upserts
- Enforce schema via:
  - Node labels
  - Property constraints
  - Relationship types
  
**Provenance Tracking:**
```cypher
(:Entity)-[:SUPPORTED_BY]->(:Passage)
```
- Each entity linked to supporting text passages
- Maintains document, page, and offset references

**AWS Neptune (RDF mode):**
- SPARQL upserts for triple storage
- RDF schema enforcement
- Similar provenance structure

#### 5.2 Vector Database Storage

**Pinecone / pgvector / FAISS:**

**Stored Metadata:**
```json
{
  "chunk_id": "unique_chunk_identifier",
  "doc_id": "source_document_id",
  "ontology_version": "v1.2.3",
  "page": 42,
  "section": "Introduction",
  "ent_ids": ["entity_1", "entity_2"],
  "rel_types": ["WORKS_AT", "CREATED"],
  "checksum": "chunk_hash",
  "created_at": "timestamp"
}
```

**Hybrid Search Support:**
- Dense vectors for semantic search
- Optional BM25 index for keyword/sparse retrieval
- Fusion strategies for combining results

---

### Phase 6: Visual Graph Exploration

#### 6.1 Neo4j Bloom Integration

**Features for SMEs and Product Owners:**
- Saved perspectives for common entity classes and relationship paths
- Quick filters for focused exploration
- "Sample trails" to verify relationship quality
- Interactive graph visualization

#### 6.2 Custom UI Graph Viewer

**Optional Read-Only Interface:**
- Curated views for non-Bloom users
- Simplified navigation for stakeholders
- Embedded in application UI

---

## Part 2: Agentic Retrieval System

### Component 1: Orchestrator Agent (Router + Reasoner)

#### 1.1 Query Analysis

**Purpose:**
- Receives user natural language query
- Analyzes intent and determines required retrieval methods
- Decides which specialized agent(s) to invoke

#### 1.2 Routing Policy (Multi-Signal)

**Decision Logic:**

**Heuristic Rules:**
- Comparative/numerical queries → Logical Filtering Agent
- Relationship queries (who/what/connected) → Graph Traversal Agent
- Open-ended/semantic queries → Semantic Search Agent

**LLM Router (Mixture of Experts):**
- When heuristics are uncertain
- Can combine multiple agents for complex queries
- Confidence-based tool selection

**Multi-Tool Execution:**
- Low confidence → invoke multiple tools
- Sequential chaining: A→B or B→A
- Tight k (result count) and latency caps

#### 1.3 Query Decomposition

**Complex Query Handling:**
- Break down multi-part questions into sub-queries
- Execute sub-queries independently
- Combine results with reasoning

#### 1.4 Session Memory (Optional)

**Short-Term Context:**
- Track entities already discussed in conversation
- Session-scoped filters (e.g., domain='battery materials')
- Maintain conversation coherence

---

### Component 2: Semantic Search Agent (Tool A)

#### 2.1 Vector Similarity Search

**Process:**
1. Convert user query to embedding vector
2. Query vector database with:
   - Top-k parameter (typically 5-20)
   - Optional metadata filters
   - Similarity threshold

**Hybrid Search:**
- Dense vector search (semantic)
- Optional sparse search (BM25) for keyword matching
- Fusion algorithms to combine results

#### 2.2 Reranking (Optional)

**Purpose:**
- Improve relevance of top results
- Reduce false positives

**Methods:**
- Cohere Rerank API
- LLM-based cross-encoder scoring
- Only applied if latency budget allows

#### 2.3 Output Format

**Returns:**
```json
{
  "contexts": [
    {
      "chunk_id": "...",
      "text": "retrieved passage",
      "relevance_score": 0.95,
      "metadata": {
        "doc_id": "...",
        "page": 10,
        "section": "Results"
      }
    }
  ],
  "citations": ["doc_1:page_10", "doc_3:page_5"]
}
```

---

### Component 3: Graph Traversal Agent (Tool B)

#### 3.1 Two Operating Modes

**Mode 1: Path Finding**
- **Query Type**: "How is X related to Y?"
- **Approach**: 
  - Use Cypher/Gremlin template library
  - LLM expands templates with query parameters
  - Finds shortest or all paths between entities
  
**Example Cypher:**
```cypher
MATCH path = (a:Person {name: 'Alice'})-[*1..3]-(b:Person {name: 'Bob'})
RETURN path, length(path) as distance
ORDER BY distance LIMIT 10
```

**Mode 2: Neighborhood Exploration**
- **Query Type**: "Show projects authored by Marie Curie"
- **Approach**:
  - Parameterized Cypher queries
  - Pagination support for large result sets
  - Configurable hop depth

**Example Cypher:**
```cypher
MATCH (p:Person {name: 'Marie Curie'})-[:AUTHORED]->(proj:Project)
RETURN p, proj
SKIP 0 LIMIT 20
```

#### 3.2 Provenance Retrieval

**Process:**
- Follow `SUPPORTED_BY` edges from entities to passages
- Retrieve original text that mentions the entity/relationship
- Provide quotable citations with source references

#### 3.3 Output Format

**Returns:**
```json
{
  "entities": [
    {"id": "...", "type": "Person", "name": "Alice", "attributes": {...}}
  ],
  "relationships": [
    {"type": "WORKS_AT", "from": "Alice", "to": "Google", "confidence": 0.92}
  ],
  "provenance_passages": [
    {"text": "...", "source": "doc_5:page_3", "offsets": [120, 245]}
  ]
}
```

---

### Component 4: Logical Filtering Agent (Tool C)

#### 4.1 Metadata and Attribute Constraints

**Query Types:**
- Temporal filters: "papers after 2015"
- Numerical comparisons: "devices where capacity > 3Ah"
- Categorical filters: "electrolyte='EC:DEC'"
- Complex boolean logic: AND, OR, NOT operations

#### 4.2 GraphCypherQAChain

**Safe Query Generation:**
- LLM generates Cypher from natural language
- Guardrails enforced:
  - Allowlist for labels and properties
  - Deny destructive operations (DELETE, DETACH DELETE)
  - Query timeouts
  - Result limits

**Example Generated Query:**
```cypher
MATCH (d:Device)
WHERE d.capacity > 3 AND d.electrolyte = 'EC:DEC'
RETURN d.name, d.capacity, d.manufacturer
LIMIT 100
```

#### 4.3 Output Format

**Returns:**
```json
{
  "results": [
    {"name": "Device-A", "capacity": 3.5, "manufacturer": "Corp X"},
    {"name": "Device-B", "capacity": 4.2, "manufacturer": "Corp Y"}
  ],
  "linked_passages": [
    {"text": "...", "source": "doc_12:page_8"}
  ]
}
```

---

### Unified Query Processing Workflow

#### Step 1: Query Reception
- User submits question via chat interface
- Query logged with timestamp and session ID

#### Step 2: Orchestrator Analysis
- Query analyzed for intent and complexity
- Determine required retrieval approach(es)
- Select appropriate agent(s)

#### Step 3: Agent Execution

**Parallel Execution (if multiple agents):**
```
┌─────────────────────┐
│ Orchestrator Agent  │
└──────────┬──────────┘
           │
     ┌─────┴─────┬─────────┬──────────┐
     │           │         │          │
┌────▼────┐ ┌───▼────┐ ┌──▼─────┐   │
│Semantic │ │ Graph  │ │Logical │   │
│ Search  │ │Traversal│ │ Filter │   │
└────┬────┘ └───┬────┘ └──┬─────┘   │
     │           │         │          │
     └───────────┴─────────┴──────────┘
                 │
          ┌──────▼───────┐
          │   Reasoning  │
          │ & Synthesis  │
          └──────┬───────┘
                 │
          ┌──────▼───────┐
          │   Response   │
          └──────────────┘
```

#### Step 4: Result Fusion and Reasoning

**Grounded Synthesis:**
- LLM composes answer using only retrieved contexts
- Inline citations for all claims
- De-duplication of overlapping evidence
- Highlight any conflicting information

**Response Generation:**
```
Answer: [synthesized response with inline citations]

Sources:
- Document A, Page 5: [relevant excerpt]
- Document B, Page 12: [relevant excerpt]

Reasoning Chain:
1. Identified query type: relationship-based
2. Used Graph Traversal Agent
3. Found 3 connecting paths between entities
4. Retrieved supporting passages from 2 documents
5. Synthesized coherent answer
```

#### Step 5: Streaming Response

**Real-Time Delivery:**
- Stream reasoning trace to user
- Progressive answer generation
- "Inspect sources" UI for deep dive
- Visual graph paths + text passages

---

## Advanced Features

### 1. Visual Ontology Refinement

#### Ontology Editor Interface

**Capabilities:**
- Drag-and-drop entity type management
- Rename/merge classes
- Add properties, inverses, cardinalities
- Save as new ontology version

#### Version Management

**Schema Migration:**
- Triggers migration job on version save
- Backward compatibility checks
- Rollback capability

#### Retrieval Testing Bench

**Quality Assurance:**
- Curated question set for testing
- Run across Tools A/B/C
- Compare current vs. previous ontology versions
- Metrics displayed:
  - Precision@k
  - Recall@k
  - NDCG@k
  - Latency
- SME approval workflow for version promotion

---

### 2. Evaluation & Quality Gates

#### 2.1 Ontology & Graph Quality

**Coverage Metrics:**
- % of documents with ≥1 entity
- % of documents with ≥1 relationship
- Average entities per document
- Average relationships per document

**Extraction Quality:**
- Precision/Recall on SME-labeled sample
- LLM-as-judge evaluation (chain-of-thought hidden)
- Entity type accuracy
- Relationship type accuracy

#### 2.2 Entity Resolution Metrics

**ER Performance:**
- Pairwise precision/recall
- Cluster purity
- Duplicate rate
- False positive/negative analysis

#### 2.3 Constraint Validation

**Schema Compliance:**
- Missing required properties
- Invalid cardinalities
- Orphan nodes (entities without relationships)
- Type consistency checks

#### 2.4 Retrieval Quality

**Query Performance:**
- Response latency (p50, p95, p99)
- Answer accuracy (human evaluation)
- Citation precision (correct source attribution)
- Hallucination rate (claims not supported by sources)

---

## System Architecture Considerations

### Microservices Design

**Independent Services:**
- Document processing service
- Graph construction service
- Vector indexing service
- Retrieval service
- Query orchestration service
- Ontology management service

**Benefits:**
- Independent scaling
- Fault isolation
- Technology flexibility
- Easier maintenance and updates

### Database Selection

**Graph Databases:**
- **Neo4j Aura DB**: Managed cloud, excellent for small-medium scale
- **AWS Neptune**: Enterprise-grade, integrates with AWS ecosystem

**Vector Databases:**
- **Pinecone**: Managed, serverless, easy scaling
- **pgvector**: Self-hosted, PostgreSQL extension
- **FAISS**: In-memory, fastest but requires management
- **Weaviate**: Open-source with built-in schema support

### Scalability Considerations

**Horizontal Scaling:**
- Retrieval agents can be replicated
- Load balancing across agent instances
- Database read replicas for query distribution

**Caching Strategies:**
- Query result caching (TTL-based)
- Embedding caching for frequent queries
- Graph traversal pattern caching

---

## Security & Privacy

### Data Protection

**At Rest:**
- Encrypted database storage
- Access control lists per document
- User-level data isolation

**In Transit:**
- TLS/SSL for all API communications
- Encrypted connections to databases
- Secure API key management

### Access Control

**Role-Based Access:**
- Document-level permissions
- Query audit logging
- Rate limiting per user/API key

---

## Performance Optimization

### Latency Targets

**Query Processing:**
- Semantic Search: 2-5 seconds
- Graph Traversal: 1-3 seconds
- Logical Filtering: 1-2 seconds
- LLM Augmentation: 2-4 seconds
- **Total End-to-End**: 5-12 seconds

### Optimization Techniques

**Caching:**
- Popular query results
- Frequently accessed embeddings
- Common graph patterns

**Batch Processing:**
- Bulk document ingestion
- Parallel entity extraction
- Vectorized embedding generation

**Query Optimization:**
- Cypher query planning
- Index utilization
- Projection optimization (return only needed fields)

---

## Cost Management

### Ingestion Costs

**One-Time Costs:**
- ~$0.10-0.50 per 100 pages (LLM + embeddings)
- Higher for ontology generation phase
- Lower for subsequent updates

### Query Costs

**Per-Query Costs:**
- ~$0.001-0.005 per query
- Varies with agent complexity
- Reranking adds ~$0.0005 per query

### Optimization Strategies

**Model Selection:**
- Development: gpt-4o-mini, text-embedding-3-small
- Production: gpt-4o, text-embedding-3-large
- Hybrid: smart routing based on query complexity

**Caching:**
- Reduces redundant LLM calls
- Saves on repeated embedding generation
- ROI: ~40-60% cost reduction for popular queries

---

## Deployment Architecture

### Infrastructure Components

```
┌─────────────────────────────────────────────────────┐
│                    Load Balancer                    │
└────────────────────┬────────────────────────────────┘
                     │
        ┌────────────┴──────────────┐
        │                           │
┌───────▼────────┐         ┌────────▼───────┐
│  API Gateway   │         │  WebSocket     │
│  (REST/GraphQL)│         │  Server        │
└───────┬────────┘         └────────┬───────┘
        │                           │
        └───────────┬───────────────┘
                    │
        ┌───────────▼────────────┐
        │  Orchestrator Service  │
        └───────────┬────────────┘
                    │
     ┌──────────────┼──────────────┐
     │              │              │
┌────▼─────┐  ┌────▼────┐  ┌──────▼────┐
│Semantic  │  │ Graph   │  │  Logical  │
│ Search   │  │Traversal│  │  Filter   │
└────┬─────┘  └────┬────┘  └──────┬────┘
     │             │              │
     │      ┌──────▼──────┐       │
     │      │   Neo4j     │       │
     │      │   Aura DB   │       │
     │      └─────────────┘       │
     │                            │
     └──────────┬─────────────────┘
                │
        ┌───────▼────────┐
        │    Pinecone    │
        │   Vector DB    │
        └────────────────┘
```

---

## Monitoring & Observability

### Key Metrics

**System Health:**
- Service uptime
- Response latency (p50, p95, p99)
- Error rates
- Request throughput

**Data Quality:**
- Extraction accuracy
- Entity resolution precision
- Query success rate
- User satisfaction scores

**Cost Tracking:**
- LLM API usage
- Database query costs
- Storage consumption
- Per-user/per-query cost attribution

### Logging & Debugging

**Structured Logging:**
- Query traces with full pipeline execution
- Agent decision reasoning
- Error stack traces with context
- Performance bottleneck identification

---

## Future Enhancements

### Planned Features

**Multi-Modal Support:**
- Image understanding and embedding
- Video transcript processing
- Audio document handling

**Advanced Reasoning:**
- Multi-hop reasoning chains
- Causal inference
- Temporal reasoning

**Collaborative Features:**
- Shared knowledge bases
- Team annotation tools
- Collaborative ontology building

**Advanced Analytics:**
- Knowledge graph analytics
- Trend detection
- Gap analysis (missing information)

---

## Conclusion

This multi-agent RAG system combines the strengths of:
- **Knowledge Graphs**: Structured, relationship-rich representation
- **Vector Search**: Semantic understanding and relevance
- **LLM Intelligence**: Natural language understanding and generation

The result is a powerful, scalable system capable of answering complex queries across large document collections with high accuracy and explainability.