"""
Orchestrator Agent: Dynamically routes queries to appropriate retrieval agents
with LLM-augmented answer generation
"""

import os
from dotenv import load_dotenv
from pathlib import Path

root_dir = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=root_dir / ".env")

from openai import OpenAI
from typing import Dict, Any
import json

# Import the specialized agents
from semantic_search_agent import SemanticSearchAgent
from graph_traversal_agent import GraphTraversalAgent


class OrchestratorAgent:
    """
    Orchestrator that analyzes queries, routes to optimal agent, and generates
    augmented answers using LLM reasoning
    """
    
    def __init__(self):
        print("\n" + "="*70)
        print("INITIALIZING ORCHESTRATOR AGENT")
        print("="*70)
        
        # Initialize OpenAI client for classification and answer generation
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.llm_model = os.getenv("OPENAI_LLM_MODEL", "gpt-4.1-mini")
        print(f"✓ OpenAI LLM initialized ({self.llm_model})")
        
        # Initialize specialized agents
        print("\nInitializing specialized agents...")
        self.semantic_agent = SemanticSearchAgent()
        self.graph_agent = GraphTraversalAgent()
        
        print("\n✓ All agents ready!")
        print("="*70 + "\n")
    
    def classify_query(self, query: str) -> Dict[str, Any]:
        """
        Classify the query to determine the best retrieval strategy
        
        Returns:
            Dictionary with agent choice, confidence, and reasoning
        """
        classification_prompt = f"""You are a query router for a multi-agent retrieval system. Analyze the user query and determine which agent should handle it.

Available Agents:
1. **semantic_search**: Best for:
   - Content-based questions requiring document search
   - "What", "How", "Explain", "Describe" questions
   - Questions about specific topics, concepts, or information
   - Questions requiring factual answers from documents
   - Examples: "What is X?", "How does Y work?", "Explain Z", "What are the benefits of..."

2. **graph_traversal**: Best for:
   - Relationship-based questions
   - "Who", "Which", "What connections" questions
   - Questions about connections between entities
   - Questions about paths, common connections, networks
   - Questions with entities and relationships
   - Examples: "Who worked at X?", "What companies are connected to Y?", "How is X related to Y?", "What are the connections between..."

User Query: "{query}"

Analyze this query and respond in JSON format:
{{
    "agent": "semantic_search" or "graph_traversal",
    "confidence": 0.0 to 1.0,
    "reasoning": "Brief explanation of why this agent is best",
    "key_indicators": ["list", "of", "keywords", "or", "patterns", "detected"],
    "entities_detected": ["list of entities if any"],
    "query_complexity": "simple/moderate/complex"
}}

Respond with ONLY the JSON object, no additional text."""

        try:
            response = self.openai_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": classification_prompt}],
                temperature=0.1,
                max_tokens=500
            )
            
            classification_text = response.choices[0].message.content.strip()
            
            # Parse JSON response
            if "```json" in classification_text:
                classification_text = classification_text.split("```json")[1].split("```")[0].strip()
            elif "```" in classification_text:
                classification_text = classification_text.split("```")[1].split("```")[0].strip()
            
            classification = json.loads(classification_text)
            return classification
            
        except Exception as e:
            print(f"Warning: Classification failed ({e}), defaulting to semantic_search")
            return {
                "agent": "semantic_search",
                "confidence": 0.5,
                "reasoning": "Classification failed, using default semantic search",
                "key_indicators": [],
                "entities_detected": [],
                "query_complexity": "unknown"
            }
    
    def augment_answer_with_llm(self, query: str, agent_name: str, raw_context: str, confidence: float) -> str:
        """
        Generate an augmented, comprehensive answer using LLM reasoning
        
        Args:
            query: Original user query
            agent_name: Which agent was used
            raw_context: Retrieved context from the agent
            confidence: Confidence score of agent selection
            
        Returns:
            LLM-augmented comprehensive answer
        """
        augmentation_prompt = f"""You are an expert AI assistant providing comprehensive, well-reasoned answers.

USER QUERY: {query}

RETRIEVAL METHOD: {agent_name.upper().replace('_', ' ')}
CONFIDENCE: {confidence:.1%}

RETRIEVED CONTEXT:
{raw_context}

INSTRUCTIONS:
1. Analyze the retrieved context carefully
2. Synthesize a comprehensive, well-structured answer to the user's query
3. Use clear reasoning and logical flow
4. If context is from documents, cite sources naturally (e.g., "According to...")
5. If context is from graph relationships, explain connections clearly
6. Be specific and detailed, but concise
7. If the context doesn't fully answer the query, acknowledge limitations
8. Maintain a helpful, professional tone

Generate a comprehensive answer:"""

        try:
            response = self.openai_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": augmentation_prompt}],
                temperature=0.3,
                max_tokens=1500
            )
            
            augmented_answer = response.choices[0].message.content.strip()
            return augmented_answer
            
        except Exception as e:
            print(f"Warning: Answer augmentation failed ({e})")
            # Return raw context as fallback
            return f"Based on the retrieved information:\n\n{raw_context}"
    
    def route_query(self, query: str) -> Dict[str, Any]:
        """
        Route the query to the appropriate agent and generate augmented answer
        
        Args:
            query: User's natural language query
        
        Returns:
            Dictionary with augmented answer and metadata
        """
        print(f"\n{'='*70}")
        print("PROCESSING QUERY")
        print(f"{'='*70}")
        
        # Step 1: Classify the query
        print(f"\n[Analyzing Query...]")
        classification = self.classify_query(query)
        
        selected_agent = classification["agent"]
        confidence = classification["confidence"]
        reasoning = classification["reasoning"]
        
        print(f"  → Selected Agent: {selected_agent.upper()}")
        print(f"  → Confidence: {confidence:.1%}")
        print(f"  → Reasoning: {reasoning}")
        
        # Step 2: Execute with selected agent and retrieve context
        print(f"\n[Retrieving Context from {selected_agent.upper()}...]")
        
        try:
            if selected_agent == "semantic_search":
                agent_results = self.semantic_agent.search(query, k=10, top_k_rerank=5)
                
                # Extract context for augmentation
                sources = agent_results.get('sources', [])
                if sources:
                    context_parts = []
                    for i, doc in enumerate(sources[:5]):  # Top 5 documents
                        context_parts.append(
                            f"[Source {i+1}: {doc['source']}, Page {doc['page']}]\n"
                            f"Relevance: {doc['relevance_score']:.1f}/10\n"
                            f"Content: {doc['text']}\n"
                        )
                    raw_context = "\n".join(context_parts)
                else:
                    raw_context = "No relevant documents found in the database."
                
            else:  # graph_traversal
                agent_results = self.graph_agent.answer_relationship_query(query)
                
                # Extract context for augmentation
                graph_data = agent_results.get('graph_data', [])
                entities_found = agent_results.get('entities_found', [])
                query_type = agent_results.get('query_type', 'unknown')
                
                if graph_data:
                    context_parts = [
                        f"Query Type: {query_type}",
                        f"Entities Found: {', '.join(entities_found)}",
                        f"\nGraph Relationships Found ({len(graph_data)} results):"
                    ]
                    
                    for i, item in enumerate(graph_data[:10]):  # Top 10 results
                        context_parts.append(f"\n[Relationship {i+1}]")
                        for key, value in item.items():
                            context_parts.append(f"  {key}: {value}")
                    
                    raw_context = "\n".join(context_parts)
                else:
                    raw_context = "No graph relationships found for the specified entities."
            
            print(f"  ✓ Context retrieved successfully")
            
            # Step 3: Augment answer with LLM reasoning
            print(f"\n[Generating Augmented Answer...]")
            
            # Check if agent already provided a good answer
            existing_answer = agent_results.get('answer', '')
            
            # Always augment with orchestrator's LLM for consistency
            augmented_answer = self.augment_answer_with_llm(
                query=query,
                agent_name=selected_agent,
                raw_context=raw_context,
                confidence=confidence
            )
            
            print(f"  ✓ Answer generated successfully")
            
            return {
                "query": query,
                "answer": augmented_answer,
                "agent_used": selected_agent,
                "confidence": confidence,
                "reasoning": reasoning,
                "raw_agent_results": agent_results,
                "classification": classification
            }
            
        except Exception as e:
            print(f"\n✗ Error executing query: {e}")
            import traceback
            traceback.print_exc()
            
            return {
                "query": query,
                "answer": f"I apologize, but I encountered an error while processing your query: {str(e)}",
                "agent_used": selected_agent,
                "confidence": confidence,
                "reasoning": reasoning,
                "error": str(e)
            }
    
    def display_results(self, results: Dict[str, Any]):
        """
        Display results in the specified format
        """
        print(f"\n{'='*70}")
        print("RESPONSE")
        print(f"{'='*70}\n")
        
        # User Query
        print(f"User Query: {results['query']}\n")
        
        # Response section
        print("Response:\n")
        
        # Answer
        print(f"Answer: {results['answer']}\n")
        
        # Agents Used
        agent_display = results['agent_used'].replace('_', ' ').title()
        confidence_display = f"{results['confidence']:.1%}"
        print(f"Agents Used: [{agent_display}, Confidence: {confidence_display}]")
        
        print(f"\n{'='*70}\n")
    
    def interactive_mode(self):
        """
        Interactive mode for continuous query processing
        """
        print("\n" + "="*70)
        print("ORCHESTRATOR AGENT - INTERACTIVE MODE")
        print("="*70)
        print("\nThe orchestrator will automatically select the best agent for your query.")
        print("Type your questions below. Type 'quit' or 'exit' to stop.\n")
        
        while True:
            try:
                query = input("You: ").strip()
                
                if not query:
                    continue
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\nShutting down agents...")
                    self.semantic_agent.close()
                    print("Goodbye!")
                    break
                
                # Route and process query
                results = self.route_query(query)
                
                # Display results in specified format
                self.display_results(results)
                
            except KeyboardInterrupt:
                print("\n\nShutting down agents...")
                self.semantic_agent.close()
                print("Goodbye!")
                break
            except Exception as e:
                print(f"\nError: {e}")
                import traceback
                traceback.print_exc()
    
    def close(self):
        """Clean up resources"""
        self.semantic_agent.close()


def main():
    """Main entry point"""
    orchestrator = OrchestratorAgent()
    
    try:
        import sys
        if len(sys.argv) > 1:
            # Single query mode
            query = " ".join(sys.argv[1:])
            results = orchestrator.route_query(query)
            orchestrator.display_results(results)
        else:
            # Interactive mode
            orchestrator.interactive_mode()
    
    finally:
        orchestrator.close()


if __name__ == "__main__":
    main()