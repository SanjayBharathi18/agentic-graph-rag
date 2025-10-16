"""
ingestion.py
Main ingestion pipeline that runs both graph and embedding ingestion
"""

import os
import sys
import time
import logging
from dotenv import load_dotenv
from pathlib import Path

root_dir = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=root_dir / ".env")

# Import the ingestion modules
from graph_ingestion import run_graph_ingestion
from embedding_ingestion import run_embedding_ingestion

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger("ingestion_pipeline")

# Load environment variables
load_dotenv()


def print_banner(text: str, char: str = "="):
    """Print a formatted banner"""
    width = 70
    print(f"\n{char * width}")
    print(f"{text.center(width)}")
    print(f"{char * width}\n")


def verify_environment():
    """Verify all required environment variables are set"""
    log.info("Verifying environment variables...")
    
    required_vars = [
        "NEO4J_URI",
        "NEO4J_USERNAME",
        "NEO4J_PASSWORD",
        "OPENAI_API_KEY",
        "PDF_DATA_PATH"
    ]
    
    missing_vars = []
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        log.error(f"Missing required environment variables: {', '.join(missing_vars)}")
        log.error("Please set these in your .env file")
        return False
    
    log.info("✓ All required environment variables found")
    
    # Display configuration
    log.info("\nConfiguration:")
    log.info(f"  Neo4j URI: {os.getenv('NEO4J_URI')}")
    log.info(f"  Neo4j Username: {os.getenv('NEO4J_USERNAME')}")
    log.info(f"  OpenAI LLM Model: {os.getenv('OPENAI_LLM_MODEL', 'gpt-4o-mini')}")
    log.info(f"  OpenAI Embedding Model: {os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')}")
    log.info(f"  Embedding Dimension: {os.getenv('EMBEDDING_DIMENSION', '1536')}")
    log.info(f"  PDF Data Path: {os.getenv('PDF_DATA_PATH')}")
    
    return True


def verify_pdf_directory():
    """Verify PDF directory exists and contains PDFs"""
    pdf_dir = os.getenv("PDF_DATA_PATH")
    
    if not os.path.exists(pdf_dir):
        log.error(f"PDF directory does not exist: {pdf_dir}")
        return False
    
    import glob
    pdf_files = glob.glob(os.path.join(pdf_dir, "**/*.pdf"), recursive=True)
    
    if not pdf_files:
        log.error(f"No PDF files found in: {pdf_dir}")
        return False
    
    log.info(f"✓ Found {len(pdf_files)} PDF file(s) in {pdf_dir}")
    return True


def run_full_ingestion():
    """Run the complete ingestion pipeline"""
    start_time = time.time()
    
    print_banner("MULTI-AGENT RAG INGESTION PIPELINE", "=")
    
    log.info("This pipeline will:")
    log.info("  1. Extract knowledge graph from PDFs (graph_ingestion.py)")
    log.info("  2. Create vector embeddings for semantic search (embedding_ingestion.py)")
    log.info("")
    
    # Verify environment
    if not verify_environment():
        log.error("Environment verification failed. Exiting.")
        return False
    
    # Verify PDF directory
    if not verify_pdf_directory():
        log.error("PDF directory verification failed. Exiting.")
        return False
    
    # Get PDF directory
    pdf_dir = os.getenv("PDF_DATA_PATH")
    
    # Confirm before proceeding
    print("\n" + "="*70)
    response = input("Ready to start ingestion? This will process all PDFs. (y/n) [y]: ").strip().lower()
    if response == 'n':
        log.info("Ingestion cancelled by user.")
        return False
    
    print("="*70 + "\n")
    
    # Step 1: Graph Ingestion
    print_banner("STEP 1: GRAPH INGESTION", "=")
    log.info("Starting graph extraction and knowledge graph building...")
    
    try:
        graph_success = run_graph_ingestion(pdf_dir)
        
        if not graph_success:
            log.error("Graph ingestion failed!")
            log.warning("Continuing to embedding ingestion anyway...")
        else:
            log.info("✓ Graph ingestion completed successfully")
        
        # Small delay between operations
        time.sleep(2)
        
    except Exception as e:
        log.error(f"Graph ingestion failed with error: {e}")
        import traceback
        traceback.print_exc()
        log.warning("Continuing to embedding ingestion anyway...")
    
    # Step 2: Embedding Ingestion
    print_banner("STEP 2: EMBEDDING INGESTION", "=")
    log.info("Starting document embedding and vector index creation...")
    
    try:
        embedding_success = run_embedding_ingestion(pdf_dir)
        
        if not embedding_success:
            log.error("Embedding ingestion failed!")
            return False
        else:
            log.info("✓ Embedding ingestion completed successfully")
        
    except Exception as e:
        log.error(f"Embedding ingestion failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Calculate total time
    elapsed_time = time.time() - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)
    
    # Final summary
    print_banner("INGESTION PIPELINE COMPLETE", "=")
    log.info(f"✓ Total processing time: {minutes}m {seconds}s")
    log.info("")
    log.info("Your Neo4j database now contains:")
    log.info("  • Knowledge Graph (nodes and relationships)")
    log.info("  • Vector Embeddings (for semantic search)")
    log.info("")
    log.info("Next steps:")
    log.info("  1. View your knowledge graph in Neo4j Browser")
    log.info("  2. Run the orchestrator agent:")
    log.info("     python orchestrator_agent.py")
    log.info("")
    print("="*70 + "\n")
    
    return True


def display_help():
    """Display help information"""
    help_text = """
INGESTION PIPELINE - Help
==========================

This script runs a complete ingestion pipeline that:
1. Extracts knowledge graphs from PDFs using OpenAI
2. Creates vector embeddings for semantic search

USAGE:
    python ingestion.py              # Run full pipeline
    python ingestion.py --help       # Show this help

REQUIRED ENVIRONMENT VARIABLES (.env file):
    NEO4J_URI                  - Neo4j database URI
    NEO4J_USERNAME             - Neo4j username (usually 'neo4j')
    NEO4J_PASSWORD             - Neo4j password
    OPENAI_API_KEY             - Your OpenAI API key
    PDF_DATA_PATH              - Path to folder containing PDFs

OPTIONAL ENVIRONMENT VARIABLES:
    OPENAI_LLM_MODEL           - LLM model (default: gpt-4o-mini)
    OPENAI_EMBEDDING_MODEL     - Embedding model (default: text-embedding-3-small)
    EMBEDDING_DIMENSION        - Embedding dimension (default: 1536)

EXAMPLE .env FILE:
    NEO4J_URI=neo4j+s://xxxxx.databases.neo4j.io
    NEO4J_USERNAME=neo4j
    NEO4J_PASSWORD=your_password
    OPENAI_API_KEY=sk-...
    OPENAI_LLM_MODEL=gpt-4o-mini
    OPENAI_EMBEDDING_MODEL=text-embedding-3-small
    EMBEDDING_DIMENSION=1536
    PDF_DATA_PATH=D:\\LyzrAI\\Data

NOTES:
    - This process may take several minutes depending on PDF count and size
    - OpenAI API calls will be made (charges may apply)
    - Existing graph data and document embeddings will be cleared
    - Make sure Neo4j Aura instance is running
    """
    print(help_text)


def main():
    """Main entry point"""
    # Check for help flag
    if "--help" in sys.argv or "-h" in sys.argv:
        display_help()
        return
    
    try:
        success = run_full_ingestion()
        
        if success:
            log.info("Pipeline completed successfully!")
            sys.exit(0)
        else:
            log.error("Pipeline failed!")
            sys.exit(1)
            
    except KeyboardInterrupt:
        log.warning("\n\nPipeline interrupted by user.")
        sys.exit(1)
    except Exception as e:
        log.error(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()