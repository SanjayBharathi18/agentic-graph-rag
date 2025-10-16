"""
embedding_ingestion.py
Load PDF documents from a folder and store them in Neo4j vector index
using OpenAI text-embedding model
"""

import os
import glob
from dotenv import load_dotenv
from pathlib import Path

root_dir = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=root_dir / ".env")

from neo4j import GraphDatabase
from openai import OpenAI
from typing import List, Dict
from tqdm import tqdm
import time
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("embeddings")


# Configuration from .env
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "1536"))


class DocumentEmbedder:
    """Load PDFs and create embeddings using OpenAI"""
    
    def __init__(self):
        log.info("Initializing Document Embedder...")
        
        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=OPENAI_API_KEY)
        log.info(f"✓ OpenAI client initialized (Model: {EMBEDDING_MODEL})")
        
        # Connect to Neo4j
        self.driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
        )
        log.info("✓ Connected to Neo4j")
    
    def close(self):
        """Close connections"""
        self.driver.close()
    
    def create_vector_index(self):
        """Create vector index in Neo4j"""
        log.info("\nSetting up vector index...")
        
        with self.driver.session() as session:
            # Check if index exists
            result = session.run("SHOW INDEXES")
            indexes = [record["name"] for record in result]
            
            if "document_embeddings" in indexes:
                log.info("✓ Vector index 'document_embeddings' already exists")
                return
            
            # Create vector index
            try:
                query = """
                CREATE VECTOR INDEX document_embeddings IF NOT EXISTS
                FOR (n:Document)
                ON n.embedding
                OPTIONS {
                    indexConfig: {
                        `vector.dimensions`: $dimension,
                        `vector.similarity_function`: 'cosine'
                    }
                }
                """
                session.run(query, dimension=EMBEDDING_DIMENSION)
                log.info(f"✓ Created vector index with {EMBEDDING_DIMENSION} dimensions")
            except Exception as e:
                # Try legacy syntax for older Neo4j versions
                log.info(f"Trying legacy syntax... ({e})")
                query_old = """
                CALL db.index.vector.createNodeIndex(
                    'document_embeddings',
                    'Document',
                    'embedding',
                    $dimension,
                    'cosine'
                )
                """
                session.run(query_old, dimension=EMBEDDING_DIMENSION)
                log.info(f"✓ Created vector index (legacy syntax)")
    
    def load_pdf(self, pdf_path: str) -> List[Dict]:
        """Load a single PDF and extract text"""
        try:
            import pymupdf  # PyMuPDF - best for text extraction
            
            doc = pymupdf.open(pdf_path)
            pages = []
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                
                if text.strip():
                    pages.append({
                        'text': text,
                        'page': page_num + 1,
                        'source': os.path.basename(pdf_path),
                        'full_path': pdf_path
                    })
            
            doc.close()
            return pages
            
        except ImportError:
            # Fallback to pypdf
            from pypdf import PdfReader
            
            reader = PdfReader(pdf_path)
            pages = []
            
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                
                if text.strip():
                    pages.append({
                        'text': text,
                        'page': page_num + 1,
                        'source': os.path.basename(pdf_path),
                        'full_path': pdf_path
                    })
            
            return pages
    
    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        text = text.strip()
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            if chunk.strip():
                chunks.append(chunk.strip())
            
            start += chunk_size - overlap
        
        return chunks if chunks else [text]
    
    def get_embedding(self, text: str) -> List[float]:
        """Get embedding from OpenAI"""
        try:
            response = self.openai_client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            log.error(f"Error getting embedding: {e}")
            raise
    
    def get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts (batch processing)"""
        try:
            response = self.openai_client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            log.error(f"Error getting batch embeddings: {e}")
            # Fallback to one-by-one if batch fails
            return [self.get_embedding(text) for text in texts]
    
    def clear_existing_documents(self):
        """Clear existing documents from Neo4j"""
        with self.driver.session() as session:
            result = session.run("MATCH (d:Document) RETURN count(d) as count")
            count = result.single()["count"]
            
            if count > 0:
                log.info(f"\nFound {count} existing Document nodes in Neo4j")
                session.run("MATCH (d:Document) DETACH DELETE d")
                log.info(f"✓ Deleted {count} Document nodes")
                return True
            return True
    
    def process_pdfs(self, pdf_dir: str):
        """Process all PDFs in the data directory"""
        log.info(f"\n{'='*60}")
        log.info("PROCESSING PDF DOCUMENTS FOR EMBEDDINGS")
        log.info(f"{'='*60}\n")
        
        # Find all PDFs
        pdf_files = glob.glob(os.path.join(pdf_dir, "**/*.pdf"), recursive=True)
        
        if not pdf_files:
            log.error(f"⚠ No PDF files found in {pdf_dir}")
            return False
        
        log.info(f"Found {len(pdf_files)} PDF file(s):")
        for pdf in pdf_files:
            log.info(f"  - {os.path.basename(pdf)}")
        
        # Clear existing documents
        self.clear_existing_documents()
        
        # Process each PDF
        all_chunks = []
        
        log.info("\n" + "="*60)
        log.info("EXTRACTING TEXT FROM PDFs")
        log.info("="*60)
        
        for pdf_path in pdf_files:
            try:
                log.info(f"\nProcessing: {os.path.basename(pdf_path)}")
                pages = self.load_pdf(pdf_path)
                log.info(f"  Extracted {len(pages)} pages")
                
                # Chunk each page
                total_chunks = 0
                for page_data in pages:
                    chunks = self.chunk_text(page_data['text'])
                    total_chunks += len(chunks)
                    
                    for chunk_idx, chunk in enumerate(chunks):
                        all_chunks.append({
                            'text': chunk,
                            'source': page_data['source'],
                            'page': page_data['page'],
                            'chunk': chunk_idx,
                            'full_path': page_data['full_path']
                        })
                
                log.info(f"  Created {total_chunks} chunks")
                
            except Exception as e:
                log.error(f"  ✗ Error processing {pdf_path}: {e}")
        
        log.info(f"\n✓ Total chunks created: {len(all_chunks)}")
        
        if not all_chunks:
            log.error("No content to process!")
            return False
        
        # Generate embeddings and save to Neo4j
        self.save_to_neo4j(all_chunks)
        return True
    
    def save_to_neo4j(self, chunks: List[Dict], batch_size: int = 100):
        """Save chunks with embeddings to Neo4j"""
        log.info(f"\n{'='*60}")
        log.info("GENERATING EMBEDDINGS AND SAVING TO NEO4J")
        log.info(f"{'='*60}\n")
        log.info(f"Processing {len(chunks)} chunks in batches of {batch_size}...")
        
        with self.driver.session() as session:
            for i in tqdm(range(0, len(chunks), batch_size), desc="Processing batches"):
                batch = chunks[i:i+batch_size]
                
                # Generate embeddings for batch
                texts = [chunk['text'][:8000] for chunk in batch]  # Limit text length
                
                try:
                    embeddings = self.get_embeddings_batch(texts)
                    
                    # Save to Neo4j
                    for chunk, embedding in zip(batch, embeddings):
                        query = """
                        CREATE (d:Document {
                            text: $text,
                            source: $source,
                            page: $page,
                            chunk_index: $chunk_index,
                            embedding: $embedding
                        })
                        """
                        session.run(
                            query,
                            text=chunk['text'],
                            source=chunk['source'],
                            page=chunk['page'],
                            chunk_index=chunk['chunk'],
                            embedding=embedding
                        )
                    
                    # Small delay to avoid rate limits
                    time.sleep(0.1)
                    
                except Exception as e:
                    log.error(f"\n✗ Error processing batch {i//batch_size + 1}: {e}")
                    continue
        
        log.info(f"\n✓ Successfully saved {len(chunks)} chunks to Neo4j")
    
    def verify(self):
        """Verify the data in Neo4j"""
        log.info(f"\n{'='*60}")
        log.info("VERIFICATION")
        log.info(f"{'='*60}")
        
        with self.driver.session() as session:
            # Count documents
            result = session.run("MATCH (d:Document) RETURN count(d) as total")
            total = result.single()["total"]
            
            # Count with embeddings
            result = session.run("""
                MATCH (d:Document) 
                WHERE d.embedding IS NOT NULL 
                RETURN count(d) as with_embeddings
            """)
            with_embeddings = result.single()["with_embeddings"]
            
            # Get embedding dimension
            result = session.run("""
                MATCH (d:Document) 
                WHERE d.embedding IS NOT NULL 
                RETURN size(d.embedding) as dim 
                LIMIT 1
            """)
            record = result.single()
            dim = record["dim"] if record else None
            
            # Get unique sources
            result = session.run("""
                MATCH (d:Document) 
                RETURN DISTINCT d.source as source
            """)
            sources = [record["source"] for record in result]
            
            log.info(f"\nTotal documents: {total}")
            log.info(f"Documents with embeddings: {with_embeddings}")
            if dim:
                log.info(f"Embedding dimension: {dim}")
            log.info(f"\nUnique sources ({len(sources)}):")
            for source in sources:
                log.info(f"  - {source}")
            log.info(f"\n{'='*60}\n")

def run_embedding_ingestion(pdf_dir: str):
    """Main function to run embedding ingestion"""
    log.info("\n" + "="*60)
    log.info("STARTING EMBEDDING INGESTION (OpenAI)")
    log.info(f"Using model: {EMBEDDING_MODEL}")
    log.info("="*60 + "\n")
    
    embedder = DocumentEmbedder()
    
    try:
        # Create vector index
        embedder.create_vector_index()
        
        # Process PDFs
        success = embedder.process_pdfs(pdf_dir)
        
        if not success:
            return False
        
        # Verify
        embedder.verify()
        
        log.info("="*60)
        log.info("✓ EMBEDDING INGESTION COMPLETE")
        log.info("="*60)
        log.info("✓ PDFs loaded to Neo4j with OpenAI embeddings")
        log.info("✓ Vector index created")
        log.info("✓ Ready for semantic search!")
        log.info("="*60 + "\n")
        
        return True
        
    except Exception as e:
        log.error(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        embedder.close()


if __name__ == "__main__":
    pdf_dir = os.getenv("PDF_DATA_PATH", "./Data")
    run_embedding_ingestion(pdf_dir)