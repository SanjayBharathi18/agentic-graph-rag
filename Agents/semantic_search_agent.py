"""
Agent 1: Semantic Search Agent
Handles conceptual and context-based queries using vector similarity search and LLM reranking.
"""

from neo4j import GraphDatabase
from openai import OpenAI
from typing import List, Dict

# Configuration
import os
from dotenv import load_dotenv
from pathlib import Path

root_dir = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=root_dir / ".env")

from neo4j import GraphDatabase
from openai import OpenAI
from typing import List, Dict


# Configuration
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODEL = os.getenv("OPENAI_LLM_MODEL", "gpt-4.1-mini")


class SemanticSearchAgent:
    """Semantic search agent with reranking"""
    
    def __init__(self):
        # Initialize OpenAI client for embeddings and LLM
        self.openai_client = OpenAI(api_key=OPENAI_API_KEY)
        
        # Connect to Neo4j
        self.driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
        )
    
    def close(self):
        """Close connections"""
        self.driver.close()
    
    def get_query_embedding(self, query: str) -> List[float]:
        """Convert user query to embedding"""
        response = self.openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=query
        )
        return response.data[0].embedding
    
    def vector_search(self, query_embedding: List[float], k: int = 10) -> List[Dict]:
        """Perform vector similarity search in Neo4j"""
        with self.driver.session() as session:
            query = """
            CALL db.index.vector.queryNodes('document_embeddings', $k, $query_embedding)
            YIELD node, score
            RETURN node.text as text,
                   node.source as source,
                   node.page as page,
                   node.chunk_index as chunk_index,
                   score
            ORDER BY score DESC
            """
            
            result = session.run(
                query,
                k=k,
                query_embedding=query_embedding
            )
            
            results = []
            for record in result:
                results.append({
                    'text': record['text'],
                    'source': record['source'],
                    'page': record['page'],
                    'chunk_index': record['chunk_index'],
                    'similarity_score': record['score']
                })
            
            return results
    
    def rerank_results(self, query: str, results: List[Dict], top_k: int = 5) -> List[Dict]:
        """Rerank results using LLM for better relevance"""
        if not results:
            return []
        
        reranked = []
        
        for result in results:
            # Create reranking prompt
            prompt = f"""Rate the relevance of this document to the query on a scale of 0-10.
Consider semantic meaning, context, and how well it answers the query.
Respond with ONLY a number between 0 and 10. No explanation.

Query: {query}

Document: {result['text'][:1000]}

Relevance Score:"""
            
            try:
                # Get relevance score from LLM
                response = self.openai_client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=10
                )
                
                score_text = response.choices[0].message.content.strip()
                relevance_score = float(score_text.split()[0])
                
                result['relevance_score'] = relevance_score
                result['original_rank'] = len(reranked) + 1
                reranked.append(result)
                
            except Exception as e:
                # Use original similarity score as fallback
                result['relevance_score'] = result['similarity_score'] * 10
                result['original_rank'] = len(reranked) + 1
                reranked.append(result)
        
        # Sort by relevance score
        reranked.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return reranked[:top_k]
    
    def generate_answer(self, query: str, context_docs: List[Dict]) -> str:
        """Generate comprehensive answer using LLM with retrieved context"""
        if not context_docs:
            return "I couldn't find any relevant information to answer your query."
        
        # Build context from top documents
        context = "\n\n".join([
            f"[Document {i+1} - Source: {doc['source']}, Page: {doc['page']}]\n{doc['text']}"
            for i, doc in enumerate(context_docs)
        ])
        
        # Create answer generation prompt
        prompt = f"""You are a helpful AI assistant. Answer the user's question based on the provided context documents.

Context Documents:
{context}

User Question: {query}

Instructions:
- Provide a clear, comprehensive answer based on the context
- Cite which document(s) you're referencing (e.g., "According to Document 1...")
- If the context doesn't fully answer the question, say so
- Be specific and detailed in your response

Answer:"""
        
        # Generate answer
        response = self.openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1000
        )
        
        return response.choices[0].message.content
    
    def search(self, query: str, k: int = 10, top_k_rerank: int = 5) -> Dict:
        """
        Perform complete semantic search with reranking
        
        Args:
            query: User's natural language query
            k: Number of initial results from vector search
            top_k_rerank: Number of results after reranking
        
        Returns:
            Dictionary with answer, sources, and metadata
        """
        # Step 1: Convert query to embedding
        query_embedding = self.get_query_embedding(query)
        
        # Step 2: Vector similarity search
        initial_results = self.vector_search(query_embedding, k=k)
        
        if not initial_results:
            return {
                'query': query,
                'answer': "I couldn't find any relevant information in the database.",
                'sources': [],
                'method': 'semantic_search'
            }
        
        # Step 3: Rerank results
        reranked_results = self.rerank_results(query, initial_results, top_k=top_k_rerank)
        
        # Step 4: Generate answer
        answer = self.generate_answer(query, reranked_results)
        
        return {
            'query': query,
            'answer': answer,
            'sources': reranked_results,
            'num_initial_results': len(initial_results),
            'num_reranked': len(reranked_results),
            'method': 'semantic_search_with_reranking'
        }