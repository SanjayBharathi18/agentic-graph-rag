import os, time, logging
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

from pathlib import Path
from typing import List

from dotenv import load_dotenv

root_dir = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=root_dir / ".env")


from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_openai import ChatOpenAI
from langchain_community.graphs import Neo4jGraph

# ---------- logging ----------
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("kg")


# ---------- OpenAI limits / safety ----------
openai_tpm_limit = os.getenv("OPENAI_TPM_LIMIT")  # Adjust based on your tier
SAFETY_MARGIN = 0.85
TOKEN_BUDGET = int(openai_tpm_limit * SAFETY_MARGIN)
RETRY_BACKOFF = [2, 4, 8]

def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.8))

def trim_docs_to_budget(docs: List[Document], token_budget: int) -> List[Document]:
    kept, running = [], 0
    for d in docs:
        t = estimate_tokens(d.page_content)
        if running + t > token_budget:
            break
        kept.append(d)
        running += t
    return kept

def load_pdfs(pdf_dir: str, max_files: int = 20) -> List[Document]:
    p = Path(pdf_dir)
    if not p.exists():
        raise FileNotFoundError(f"PDF dir not found: {pdf_dir}")
    pdfs = sorted(p.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in: {pdf_dir}")

    pages = []
    for i, pdf in enumerate(pdfs):
        if i >= max_files:
            break
        pages.extend(PyMuPDFLoader(str(pdf)).load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    log.info(f"Loaded {len(pages)} pages, chunked -> {len(chunks)} chunks")
    return chunks

# --- IMPROVED: Domain-agnostic schema prompt ---
SCHEMA_PROMPT = PromptTemplate.from_template(
    """You are an expert knowledge graph ontology designer. Analyze the corpus below and identify ALL important entities and relationships present in the documents.

**CRITICAL INSTRUCTIONS:**
1. CAREFULLY READ the corpus and identify the ACTUAL content domain (e.g., resumes, research papers, business docs, etc.)
2. Extract entities that are ACTUALLY PRESENT in the text, not generic assumptions
3. For resumes: look for Person, Skill, Project, Company, Education, Certification, Tool, Technology, etc.
4. For technical docs: look for System, Component, Process, Technology, etc.
5. For business docs: look for Organization, Product, Service, Stakeholder, etc.

**OUTPUT FORMAT:**
You MUST respond with ONLY valid JSON, no other text before or after.
Start your response with {{ and end with }}

{{{{
  "entities": [
    {{{{"name":"EntityType", "description":"what this entity represents", "examples":["example1", "example2"]}}}}
  ],
  "relationships": [
    {{{{"name":"RELATIONSHIP_NAME", "from":"SourceEntity", "to":"TargetEntity", "description":"what this relationship means"}}}}
  ]
}}}}

**RULES:**
- Identify 8-15 entity types that ACTUALLY appear in the corpus
- Identify 10-20 relationship types that connect these entities
- Entity names: UpperCamelCase (Person, Skill, Project, Company)
- Relationship names: UPPER_SNAKE_CASE (HAS_SKILL, WORKED_AT, COMPLETED)
- Be specific to the domain found in the corpus
- Include concrete examples from the text for each entity type
- Look for: people, organizations, skills, technologies, projects, qualifications, locations, dates, tools, processes
- RESPOND WITH JSON ONLY - NO EXPLANATIONS OR ADDITIONAL TEXT

**CORPUS SAMPLE:**
{{corpus}}
"""
)

def infer_schema_json(llm, sample_docs: List[Document]) -> dict:
    budgeted = trim_docs_to_budget(sample_docs, TOKEN_BUDGET)
    text = "\n\n".join(d.page_content for d in budgeted)
    approx = estimate_tokens(text)
    log.info(f"Schema prompt ~{approx} tokens (budget {TOKEN_BUDGET}) from {len(budgeted)} chunks")
    
    if not text.strip():
        log.error("Corpus text is empty! Check PDF loading.")
        raise ValueError("Corpus text is empty")
    
    log.info(f"Corpus preview (first 200 chars): {text[:200]}...")

    from langchain_core.output_parsers import StrOutputParser
    chain = SCHEMA_PROMPT | llm | StrOutputParser()

    for i, backoff in enumerate([1.0, 0.8, 0.6]):
        try:
            if i > 0:
                target = int(TOKEN_BUDGET * backoff)
                budgeted = trim_docs_to_budget(sample_docs, target)
                text = "\n\n".join(d.page_content for d in budgeted)
                log.info(f"Retry {i}: shrinking prompt to ~{estimate_tokens(text)} tokens (target {target})")
            
            raw_output = chain.invoke({"corpus": text})
            log.info(f"Raw LLM output (first 500 chars): {raw_output[:500]}")
            
            import json
            import re
            
            json_match = re.search(r'\{.*\}', raw_output, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                result = json.loads(json_str)
                log.info(f"Schema inferred: {len(result.get('entities', []))} entities, {len(result.get('relationships', []))} relationships")
                return result
            else:
                raise ValueError("No JSON found in LLM output")
                
        except json.JSONDecodeError as e:
            log.error(f"JSON parsing error: {e}")
            log.error(f"Failed to parse output: {raw_output[:1000]}")
            if i < 2:
                log.warning("Retrying with smaller corpus...")
                continue
            raise
        except Exception as e:
            msg = str(e)
            if "429" in msg or "rate_limit" in msg.lower():
                if i < len(RETRY_BACKOFF):
                    sleep_s = RETRY_BACKOFF[i]
                    log.warning(f"Got rate limit error. Backing off {sleep_s}s and retrying...")
                    time.sleep(sleep_s)
                    continue
            raise

def render_schema_text(schema_json: dict) -> str:
    ents_detail = "\n".join([
        f"- {e['name']}: {e.get('description', 'N/A')} (examples: {', '.join(e.get('examples', [])[:3])})"
        for e in schema_json.get("entities", [])
    ])
    rels_detail = "\n".join([
        f"- {r['name']} ({r['from']} → {r['to']}): {r.get('description', 'N/A')}"
        for r in schema_json.get("relationships", [])
    ])
    return f"""
{'='*60}
EXTRACTED ONTOLOGY SCHEMA
{'='*60}

ENTITIES ({len(schema_json.get('entities', []))}):
{ents_detail}

RELATIONSHIPS ({len(schema_json.get('relationships', []))}):
{rels_detail}
{'='*60}
"""

def build_graph_docs_unconstrained(llm, all_docs: List[Document]):
    """Build graph without schema constraints - extracts ALL entities and relationships"""
    log.info("Building graph with NO constraints (will extract all entities/relationships found)")
    
    graph_chain = LLMGraphTransformer(llm=llm)
    return graph_chain.convert_to_graph_documents(all_docs)

def initialize_neo4j() -> Neo4jGraph:
    """Initialize Neo4j connection using credentials from .env"""
    neo4j_url = os.getenv("NEO4J_URI")
    neo4j_username = os.getenv("NEO4J_USERNAME")
    neo4j_password = os.getenv("NEO4J_PASSWORD")
    
    if not all([neo4j_url, neo4j_username, neo4j_password]):
        raise ValueError("Neo4j credentials missing in .env file. Required: NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD")
    
    log.info(f"Connecting to Neo4j at {neo4j_url}...")
    
    try:
        graph = Neo4jGraph(
            url=neo4j_url,
            username=neo4j_username,
            password=neo4j_password
        )
        log.info("✓ Successfully connected to Neo4j")
        return graph
    except Exception as e:
        log.error(f"Failed to connect to Neo4j: {e}")
        raise

def store_graph_in_neo4j(graph: Neo4jGraph, graph_docs: List):
    """Store extracted nodes and relationships in Neo4j"""
    log.info("Starting to store graph data in Neo4j...")
    
    total_nodes_created = 0
    total_rels_created = 0
    
    for i, doc in enumerate(graph_docs):
        log.info(f"Processing document {i+1}/{len(graph_docs)}...")
        
        if hasattr(doc, 'nodes') and doc.nodes:
            for node in doc.nodes:
                try:
                    properties = {
                        "id": node.id,
                        "type": node.type
                    }
                    
                    if hasattr(node, 'properties') and node.properties:
                        properties.update(node.properties)
                    
                    prop_str = ", ".join([f"{k}: ${k}" for k in properties.keys()])
                    
                    query = f"""
                    MERGE (n:{node.type} {{id: $id}})
                    SET n += {{{prop_str}}}
                    RETURN n
                    """
                    
                    graph.query(query, properties)
                    total_nodes_created += 1
                    
                except Exception as e:
                    log.error(f"Error creating node {node.id}: {e}")
        
        if hasattr(doc, 'relationships') and doc.relationships:
            for rel in doc.relationships:
                try:
                    query = f"""
                    MATCH (source:{rel.source.type} {{id: $source_id}})
                    MATCH (target:{rel.target.type} {{id: $target_id}})
                    MERGE (source)-[r:{rel.type}]->(target)
                    RETURN r
                    """
                    
                    params = {
                        "source_id": rel.source.id,
                        "target_id": rel.target.id
                    }
                    
                    graph.query(query, params)
                    total_rels_created += 1
                    
                except Exception as e:
                    log.error(f"Error creating relationship {rel.source.id} -> {rel.target.id}: {e}")
    
    log.info(f"✓ Graph storage complete!")
    log.info(f"  Nodes created/updated: {total_nodes_created}")
    log.info(f"  Relationships created: {total_rels_created}")
    
    return total_nodes_created, total_rels_created

def create_indexes(graph: Neo4jGraph, schema_json: dict):
    """Create indexes on Neo4j for better performance"""
    log.info("Creating indexes in Neo4j...")
    
    entity_types = [e['name'] for e in schema_json.get("entities", [])]
    
    for entity_type in entity_types:
        try:
            query = f"CREATE INDEX IF NOT EXISTS FOR (n:{entity_type}) ON (n.id)"
            graph.query(query)
            log.info(f"  ✓ Index created for {entity_type}")
        except Exception as e:
            log.warning(f"  Could not create index for {entity_type}: {e}")

def run_graph_ingestion(pdf_dir: str):
    """Main function to run graph ingestion"""
    log.info("="*60)
    log.info("STARTING GRAPH INGESTION (OpenAI)")
    log.info("="*60)
    
    # Initialize OpenAI LLM
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_LLM_MODEL", "gpt-4.1-mini"),
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),
    )
    log.info(f"✓ OpenAI LLM initialized: {os.getenv('OPENAI_LLM_MODEL', 'gpt-4.1-mini')}")

    # 1) Load & chunk
    chunks = load_pdfs(pdf_dir, max_files=5)

    # 2) Infer schema from sample
    log.info("Step 1: Inferring schema from corpus...")
    schema_json = infer_schema_json(llm, chunks)

    # 3) Display schema
    schema_text = render_schema_text(schema_json)
    print(schema_text)

    # 4) Load ALL documents
    log.info("Step 2: Loading all documents...")
    all_docs = []
    for pdf in Path(pdf_dir).glob("*.pdf"):
        all_docs.extend(PyMuPDFLoader(str(pdf)).load())
    log.info(f"Loaded {len(all_docs)} total pages from all PDFs")

    # 5) Build graph
    log.info("Step 3: Building knowledge graph without constraints...")
    graph_docs = build_graph_docs_unconstrained(llm, all_docs)

    # 6) Display results
    print(f"\n{'='*60}")
    print(f"KNOWLEDGE GRAPH EXTRACTION COMPLETE")
    print(f"{'='*60}")
    print(f"Total graph documents: {len(graph_docs)}")
    
    if graph_docs:
        total_nodes = sum(len(doc.nodes) for doc in graph_docs if hasattr(doc, 'nodes'))
        total_rels = sum(len(doc.relationships) for doc in graph_docs if hasattr(doc, 'relationships'))
        print(f"Total nodes extracted: {total_nodes}")
        print(f"Total relationships extracted: {total_rels}")
        
        print(f"\n{'='*60}")
        print("SAMPLE EXTRACTIONS (first 3 documents):")
        print(f"{'='*60}")
        for i, doc in enumerate(graph_docs[:3]):
            print(f"\n--- Document {i+1} ---")
            if hasattr(doc, 'nodes') and doc.nodes:
                print(f"Nodes ({len(doc.nodes)}):")
                for node in doc.nodes[:5]:
                    print(f"  • {node.type}: {node.id}")
            if hasattr(doc, 'relationships') and doc.relationships:
                print(f"Relationships ({len(doc.relationships)}):")
                for rel in doc.relationships[:5]:
                    print(f"  • {rel.source.id} --[{rel.type}]--> {rel.target.id}")
    
    # 7) Initialize Neo4j and store graph
    print(f"\n{'='*60}")
    print("STORING GRAPH IN NEO4J")
    print(f"{'='*60}")
    
    try:
        neo4j_graph = initialize_neo4j()
        create_indexes(neo4j_graph, schema_json)
        nodes_count, rels_count = store_graph_in_neo4j(neo4j_graph, graph_docs)
        
        print(f"\n{'='*60}")
        print("✓ SUCCESSFULLY STORED GRAPH IN NEO4J")
        print(f"{'='*60}")
        print(f"Nodes stored: {nodes_count}")
        print(f"Relationships stored: {rels_count}")
        
        return True
        
    except Exception as e:
        log.error(f"Failed to store graph in Neo4j: {e}")
        print(f"\n✗ Error storing graph in Neo4j: {e}")
        return False

if __name__ == "__main__":
    pdf_dir = os.getenv("PDF_DATA_PATH","./Data")
    run_graph_ingestion(pdf_dir)