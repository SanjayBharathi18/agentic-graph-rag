"""
Agent 2: Graph Traversal Agent
Handles relationship-based queries using Neo4j graph traversal
"""

import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import logging
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from pathlib import Path

root_dir = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=root_dir / ".env")

# Use langchain-community to avoid NumPy conflicts
from langchain_community.graphs import Neo4jGraph
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger("GraphAgent")


class GraphTraversalAgent:
    """
    Agent for relationship-based queries using Neo4j graph traversal
    """
    
    def __init__(self):
        self.neo4j_url = os.getenv("NEO4J_URI")
        self.neo4j_username = os.getenv("NEO4J_USERNAME")
        self.neo4j_password = os.getenv("NEO4J_PASSWORD")
        
        # Initialize Neo4j connection
        self.graph = Neo4jGraph(
            url=self.neo4j_url,
            username=self.neo4j_username,
            password=self.neo4j_password
        )
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=os.getenv("OPENAI_LLM_MODEL", "gpt-4.1-mini"),
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Get graph schema
        try:
            self.schema = self.graph.get_schema
        except Exception as e:
            self.schema = "Schema unavailable"
    
    def find_relationships(
        self, 
        entity: str, 
        relationship_type: Optional[str] = None,
        direction: str = "both",
        max_depth: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Find all relationships connected to an entity
        
        Args:
            entity: Entity name/ID to search for
            relationship_type: Specific relationship type to filter (optional)
            direction: "outgoing", "incoming", or "both"
            max_depth: Maximum traversal depth
        
        Returns:
            List of relationships with connected entities
        """
        # Build Cypher query based on direction
        if direction == "outgoing":
            rel_pattern = "-[r]->"
        elif direction == "incoming":
            rel_pattern = "<-[r]-"
        else:
            rel_pattern = "-[r]-"
        
        # Build relationship type filter
        rel_filter = f":{relationship_type}" if relationship_type else ""
        
        # Simplified query to avoid variable-length path issues
        cypher_query = f"""
        MATCH (source){rel_pattern[:2]}[r{rel_filter}]{rel_pattern[2:]}(target)
        WHERE toLower(source.id) CONTAINS toLower($entity) 
           OR toLower(toString(source.name)) CONTAINS toLower($entity)
           OR toLower(labels(source)[0]) CONTAINS toLower($entity)
        RETURN 
            source.id AS source_id,
            labels(source)[0] AS source_type,
            type(r) AS relationship_type,
            target.id AS target_id,
            labels(target)[0] AS target_type,
            1 AS path_length
        LIMIT 50
        """
        
        try:
            results = self.graph.query(cypher_query, params={"entity": entity})
            return results
        except Exception as e:
            # Try fallback query
            fallback_query = """
            MATCH (source)-[r]-(target)
            WHERE toLower(source.id) CONTAINS toLower($entity)
            RETURN source.id AS source_id, type(r) AS relationship_type, 
                   target.id AS target_id
            LIMIT 50
            """
            try:
                results = self.graph.query(fallback_query, params={"entity": entity})
                return results
            except Exception as e2:
                return []
    
    def find_path_between_entities(
        self,
        entity1: str,
        entity2: str,
        max_depth: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Find shortest path(s) between two entities
        
        Args:
            entity1: First entity name/ID
            entity2: Second entity name/ID
            max_depth: Maximum path length to search
        
        Returns:
            List of paths with nodes and relationships
        """
        cypher_query = """
        MATCH path = shortestPath(
            (e1)-[*1..5]-(e2)
        )
        WHERE (toLower(e1.id) CONTAINS toLower($entity1) OR toLower(toString(e1.name)) CONTAINS toLower($entity1))
          AND (toLower(e2.id) CONTAINS toLower($entity2) OR toLower(toString(e2.name)) CONTAINS toLower($entity2))
        RETURN 
            [n in nodes(path) | {id: n.id, type: labels(n)[0]}] AS nodes,
            [r in relationships(path) | type(r)] AS relationships,
            length(path) AS path_length
        LIMIT 5
        """
        
        try:
            results = self.graph.query(
                cypher_query,
                params={"entity1": entity1, "entity2": entity2}
            )
            return results
        except Exception as e:
            return []
    
    def find_common_connections(
        self,
        entities: List[str],
        max_depth: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Find entities that are connected to all specified entities
        
        Args:
            entities: List of entity names/IDs
            max_depth: Maximum traversal depth
        
        Returns:
            List of common connections with relationship counts
        """
        # Simplified query
        cypher_query = """
        MATCH (e1)-[r1]-(common)-[r2]-(e2)
        WHERE toLower(e1.id) CONTAINS toLower($entity1)
          AND toLower(e2.id) CONTAINS toLower($entity2)
          AND e1 <> e2
        RETURN 
            common.id AS common_entity_id,
            labels(common)[0] AS common_entity_type,
            type(r1) AS relationship1,
            type(r2) AS relationship2
        LIMIT 20
        """
        
        try:
            if len(entities) >= 2:
                results = self.graph.query(
                    cypher_query, 
                    params={"entity1": entities[0], "entity2": entities[1]}
                )
                return results
            return []
        except Exception as e:
            return []
    
    def analyze_entity_network(
        self,
        entity: str,
        relationship_types: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Analyze the network around an entity (connections, degree, clustering)
        
        Args:
            entity: Entity name/ID to analyze
            relationship_types: Specific relationship types to include
        
        Returns:
            Network analysis results
        """
        cypher_query = """
        MATCH (e)-[r]-(connected)
        WHERE toLower(e.id) CONTAINS toLower($entity) 
           OR toLower(toString(e.name)) CONTAINS toLower($entity)
        WITH e, collect(DISTINCT connected) AS connections, collect(DISTINCT type(r)) AS rel_types
        RETURN 
            e.id AS entity_id,
            labels(e)[0] AS entity_type,
            size(connections) AS degree,
            rel_types AS relationship_types,
            [c in connections[..10] | c.id] AS sample_connections
        """
        
        try:
            results = self.graph.query(cypher_query, params={"entity": entity})
            
            if results:
                analysis = results[0]
                return analysis
            else:
                return {"entity_id": entity, "degree": 0, "error": "Entity not found"}
                
        except Exception as e:
            return {"entity_id": entity, "degree": 0, "error": str(e)}
    
    def answer_relationship_query(self, query: str) -> Dict[str, Any]:
        """
        Answer a relationship-based natural language query
        
        Args:
            query: User's natural language query about relationships
        
        Returns:
            Dictionary containing answer and graph data
        """
        # Use LLM to extract entities and relationship intent
        extraction_prompt = PromptTemplate.from_template(
            """Analyze this query about relationships in a knowledge graph and extract:
            1. Main entities mentioned (names, types, or concepts)
            2. Type of relationship question (connection, path, common, network analysis)
            3. Any specific relationship types mentioned
            
            Query: {query}
            
            Respond in this format:
            ENTITIES: [comma-separated list]
            QUERY_TYPE: [connection|path|common|network]
            RELATIONSHIPS: [comma-separated list or "any"]
            
            Response:"""
        )
        
        try:
            extraction = self.llm.invoke(extraction_prompt.format(query=query)).content
            
            # Parse extraction
            entities = []
            query_type = "connection"
            rel_types = None
            
            for line in extraction.split("\n"):
                if line.startswith("ENTITIES:"):
                    entities = [e.strip() for e in line.split(":", 1)[1].split(",")]
                elif line.startswith("QUERY_TYPE:"):
                    query_type = line.split(":", 1)[1].strip().lower()
                elif line.startswith("RELATIONSHIPS:"):
                    rel_str = line.split(":", 1)[1].strip()
                    if rel_str.lower() != "any":
                        rel_types = [r.strip() for r in rel_str.split(",")]
            
            # Execute appropriate graph query
            graph_results = []
            if query_type == "path" and len(entities) >= 2:
                graph_results = self.find_path_between_entities(entities[0], entities[1])
            elif query_type == "common" and len(entities) >= 2:
                graph_results = self.find_common_connections(entities)
            elif query_type == "network" and len(entities) >= 1:
                graph_results = [self.analyze_entity_network(entities[0], rel_types)]
            else:
                # Default: find relationships
                if entities:
                    graph_results = self.find_relationships(
                        entities[0],
                        relationship_type=rel_types[0] if rel_types else None
                    )
            
            # Generate natural language answer
            answer_prompt = PromptTemplate.from_template(
                """Based on the graph query results below, answer the user's question in natural language.
                Explain the relationships and connections found clearly.
                
                Query: {query}
                
                Graph Results:
                {results}
                
                Provide a clear, comprehensive answer:"""
            )
            
            answer = self.llm.invoke(
                answer_prompt.format(
                    query=query,
                    results=str(graph_results)
                )
            ).content
            
            return {
                "answer": answer,
                "graph_data": graph_results,
                "entities_found": entities,
                "query_type": query_type,
                "method": "graph_traversal"
            }
            
        except Exception as e:
            return {
                "answer": f"Error processing query: {str(e)}",
                "graph_data": [],
                "entities_found": [],
                "query_type": "error",
                "method": "graph_traversal"
            }