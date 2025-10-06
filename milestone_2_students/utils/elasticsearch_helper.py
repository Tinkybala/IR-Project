"""
Elasticsearch helper utilities for the IR capstone project.

This module provides a wrapper class for common Elasticsearch operations
including connection management, index creation with similarity configurations,
data ingestion, and term statistics retrieval for educational purposes.

Used across different milestones:
- Milestone 1: Basic indexing and term statistics
- Milestone 2: Index creation (similarity configurations handled by SimilarityHelper)  
- Milestone 3: Advanced preprocessing and manual calculations
"""

import json
import logging
import time
from typing import Dict, List, Any, Optional, Tuple
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
import pandas as pd


class ElasticsearchHelper:
    """
    Helper class for Elasticsearch operations in the IR capstone project.
    
    Provides methods for:
    - Connection management and health checks
    - Basic index creation (see SimilarityHelper for similarity-specific indexes)
    - Bulk document ingestion with error handling
    - Term statistics retrieval (used in Milestones 1 & 3 for educational purposes)
    - Document search capabilities
    """
    
    def __init__(self, host: str = "localhost", port: int = 9200, suppress_transport_logs: bool = True):
        """
        Initialize Elasticsearch connection.
        
        Args:
            host: Elasticsearch host
            port: Elasticsearch port
            suppress_transport_logs: Whether to suppress verbose elasticsearch transport logs
        """
        self.es = Elasticsearch([f"http://{host}:{port}"])
        self.logger = logging.getLogger(__name__)
        
        # Suppress excessive elasticsearch transport logging
        if suppress_transport_logs:
            transport_logger = logging.getLogger('elastic_transport.transport')
            transport_logger.setLevel(logging.WARNING)
        
    def check_connection(self) -> bool:
        """
        Check if Elasticsearch is running and accessible.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            info = self.es.info()
            self.logger.info(f"Connected to Elasticsearch: {info['version']['number']}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to connect to Elasticsearch: {e}")
            return False
    
    def create_index(self, index_name: str, mapping: Dict[str, Any]) -> bool:
        """
        Create an index with the specified mapping.
        
        Args:
            index_name: Name of the index to create
            mapping: Elasticsearch mapping configuration
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if self.es.indices.exists(index=index_name):
                self.logger.warning(f"Index {index_name} already exists. Deleting...")
                self.es.indices.delete(index=index_name)
            
            self.es.indices.create(index=index_name, body=mapping)
            self.logger.info(f"Created index: {index_name}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to create index {index_name}: {e}")
            return False
    
    def create_index_if_not_exists(self, index_name: str, mapping: Dict[str, Any]) -> bool:
        """
        Create an index only if it doesn't exist or is empty.
        
        Useful for notebooks where students might run cells multiple times.
        
        Args:
            index_name: Name of the index to create
            mapping: Elasticsearch mapping configuration
            
        Returns:
            True if index exists/created with documents, False otherwise
        """
        try:
            if self.es.indices.exists(index=index_name):
                doc_count = self.get_document_count(index_name)
                if doc_count > 0:
                    self.logger.info(f"Index {index_name} already exists with {doc_count:,} documents. Skipping creation.")
                    return True
                else:
                    self.logger.info(f"Index {index_name} exists but is empty. Recreating...")
                    self.es.indices.delete(index=index_name)
            
            self.es.indices.create(index=index_name, body=mapping)
            self.logger.info(f"Created index: {index_name}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to create index {index_name}: {e}")
            return False
    
    def get_default_mapping(self) -> Dict[str, Any]:
        """
        Get the default mapping for basic document indexing (Milestone 1).
        
        This mapping enables term vectors for educational term statistics retrieval.
        For similarity-specific indexes, use SimilarityHelper instead.
        
        Returns:
            Elasticsearch mapping configuration
        """
        return {
            "mappings": {
                "properties": {
                    "doc_id": {
                        "type": "keyword"
                    },
                    "title": {
                        "type": "text",
                        "analyzer": "standard",
                        "term_vector": "yes",
                        "store": True
                    },
                    "content": {
                        "type": "text", 
                        "analyzer": "standard",
                        "term_vector": "yes",
                        "store": True
                    },
                    "full_text": {
                        "type": "text",
                        "analyzer": "standard", 
                        "term_vector": "with_positions_offsets_payloads",
                        "store": True
                    }
                }
            },
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "analysis": {
                    "analyzer": {
                        "standard": {
                            "type": "standard",
                            "stopwords": "_english_"
                        }
                    }
                }
            }
        }
    
    def bulk_index_documents(self, index_name: str, documents: List[Dict[str, Any]], 
                           chunk_size: int = 1000, show_progress: bool = True) -> bool:
        """
        Bulk index documents into Elasticsearch.
        
        Args:
            index_name: Name of the target index
            documents: List of document dictionaries
            chunk_size: Number of documents per batch
            
        Returns:
            True if successful, False otherwise
        """
        try:
            def doc_generator():
                for doc in documents:
                    yield {
                        "_index": index_name,
                        "_id": doc["doc_id"],
                        "_source": doc
                    }
            
            success_count, failed_docs = bulk(
                self.es,
                doc_generator(),
                chunk_size=chunk_size,
                request_timeout=300,  # 5 minutes timeout
                max_retries=3,
                initial_backoff=2,
                max_backoff=600
            )
            
            if show_progress:
                self.logger.info(f"Indexed {success_count} documents to {index_name}")
            if failed_docs:
                self.logger.warning(f"Failed to index {len(failed_docs)} documents")
            
            # Refresh index to make documents searchable
            self.es.indices.refresh(index=index_name)
            return True
            
        except Exception as e:
            self.logger.error(f"Bulk indexing failed: {e}")
            return False
    
    def get_document_count(self, index_name: str) -> int:
        """
        Get total number of documents in the index.
        
        Args:
            index_name: Name of the index
            
        Returns:
            Document count
        """
        try:
            result = self.es.count(index=index_name)
            return result['count']
        except Exception as e:
            self.logger.error(f"Failed to get document count: {e}")
            return 0
    
    def search_documents(self, index_name: str, query: Dict[str, Any], size: int = 10) -> Dict[str, Any]:
        """
        Search documents using Elasticsearch query.
        
        Used across milestones for basic search functionality and testing.
        Milestone 2 evaluation uses direct es.search() calls for similarity scoring.
        
        Args:
            index_name: Name of the index
            query: Elasticsearch query dictionary
            size: Maximum number of results
            
        Returns:
            Search results with hits and scores
        """
        try:
            # Update query with size if not already specified
            if "size" not in query:
                query = query.copy()
                query["size"] = size
            
            response = self.es.search(
                index=index_name,
                body=query
            )
            return response
        except Exception as e:
            self.logger.error(f"Search failed: {e}")
            return {}