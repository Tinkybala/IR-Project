"""
Similarity Helper - Configuration utilities for Elasticsearch similarity models

Please read Elasticsearch's documentation for more information: https://www.elastic.co/docs/reference/elasticsearch/

"""

import logging
from typing import Dict, Any, Optional, List
from elasticsearch import Elasticsearch


class SimilarityHelper:
    """
    Helper class for managing different Elasticsearch similarity configurations.
    
    This class provides methods to create indexes with:
    - TF-IDF similarity (using scripted similarity)
    - BM25 similarity with configurable parameters
    - Different preprocessing configurations
    """
    
    def __init__(self):
        """Initialize the similarity helper."""
        self.logger = logging.getLogger(__name__)
    
    def get_no_preprocessing_analyzer(self) -> Dict[str, Any]:
        """
        Get analyzer configuration with NO preprocessing.
        
        Returns:
            Dictionary with analyzer configuration
        """
        return {
            "analysis": {
                "analyzer": {
                    "no_preprocessing": {
                        "type": "custom",
                        "tokenizer": "whitespace",
                        "filter": []  # No filters at all
                    }
                }
            }
        }
    
    def get_standard_preprocessing_analyzer(self) -> Dict[str, Any]:
        """
        Get analyzer configuration with standard preprocessing.

        Returns:
            Dictionary with analyzer configuration
        """
        # TODO: Add different preprocessing steps and methods
        return {
            "analysis": {
                "char_filter": {
                "remove_punctuation": {
                    "type": "pattern_replace",
                    "pattern": "[\\p{Punct}]",
                    "replacement": ""
                    }
                },
                "analyzer": {
                    "standard_preprocessing": {
                        "type": "custom",
                        "tokenizer": "standard",
                        "char_filter": ["remove_punctuation"],
                        "filter": [
                            "lowercase",
                            "stop"
                        ]
                    }
                }
                    }
                }
    
    def get_tfidf_similarity_config(self) -> Dict[str, Any]:
        """
        Get TF-IDF similarity configuration using scripted similarity.
        
        Returns:
            Dictionary with TF-IDF configuration
        """

        # TODO: Add TF-IDF configuration
        return {
            "similarity": {  
                "custom_tfidf": {
                "type": "scripted",
                "script": {
                  "source": "double tf = Math.sqrt(doc.freq); double idf = Math.log((field.docCount+1.0)/(term.docFreq+1.0)) + 1.0; double norm = 1/Math.sqrt(doc.length); return query.boost * tf * idf * norm;"
                    }
                }
            }
        }

    def get_bm25_similarity_config(self, k1: float = 1, b: float = 1) -> Dict[str, Any]:
        """
        Get BM25 similarity configuration.

        Args:
            k1
            b

        Returns:
            Dictionary with similarity configuration
        """
        # TODO: Add BM25 configuration with right parameters
        return {
            "similarity": {
                "custom_bm25": {
                    "type": "BM25",
                    "k1": k1,
                    "b": b,
                    }
                }
            }

    def get_bm25plus_similarity_config(self, k1: float = 1.2, b: float = 0.75, delta: float = 1.0) -> Dict[str, Any]:
        """
        Get BM25+ similarity configuration using scripted similarity.

        Args:
            k1
            b
            delta

        Returns:
            Dictionary with BM25+ similarity configuration
        """

        return {
            "similarity": {
                "custom_bm25plus": {
                    "type": "scripted",
                    "script": {
                        "source": f"""
                            double k1 = {k1};
                            double b = {b};
                            double delta = {delta};

                            double tf = doc.freq;
                            double dl = doc.length;
                            double avgdl = indexStats.avgFieldLength;
                            double idf = Math.log(1 + (indexStats.docCount - term.docFreq + 0.5) / (term.docFreq + 0.5));

                            double norm = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl));
                            double score = idf * (norm + delta);
                            return score;
                        """
                    }
                }
            }
        }
    
    def create_tfidf_index_config(self, index_name: str, 
                                  use_preprocessing: bool = False) -> Dict[str, Any]:
        """
        Create complete index configuration for TF-IDF similarity.
        
        Args:
            index_name: Name of the index
            use_preprocessing: Whether to apply preprocessing
        
        Returns:
            Complete index configuration dictionary
        """
        # Get analyzer configuration
        if use_preprocessing:
            analyzer_config = self.get_standard_preprocessing_analyzer()
            analyzer_name = "standard_preprocessing"
        else:
            analyzer_config = self.get_no_preprocessing_analyzer()
            analyzer_name = "no_preprocessing"
        
        # Get similarity configuration
        similarity_config = self.get_tfidf_similarity_config()
        
        # Combine configurations
        settings = {
            **analyzer_config,
            **similarity_config
        }
        
        return {
            "settings": settings,
            "mappings": {
                "properties": {
                    "doc_id": {
                        "type": "keyword"
                    },
                    "title": {
                        "type": "text",
                        "analyzer": analyzer_name,
                        "similarity": "custom_tfidf"
                    },
                    "content": {
                        "type": "text",
                        "analyzer": analyzer_name,
                        "similarity": "custom_tfidf"
                    },
                    "full_text": {
                        "type": "text",
                        "analyzer": analyzer_name,
                        "similarity": "custom_tfidf"
                    }
                }
            }
        }
    
    def create_bm25_index_config(self, index_name: str, 
                                k1: float = 1.2, b: float = 0.75,
                                use_preprocessing: bool = False) -> Dict[str, Any]:
        """
        Create complete index configuration for BM25 similarity.
        
        Args:
            index_name: Name of the index
            k1
            b
            use_preprocessing: Whether to apply preprocessing
        
        Returns:
            Complete index configuration dictionary
        """
        # Get analyzer configuration
        if use_preprocessing:
            analyzer_config = self.get_standard_preprocessing_analyzer()
            analyzer_name = "standard_preprocessing"
        else:
            analyzer_config = self.get_no_preprocessing_analyzer()
            analyzer_name = "no_preprocessing"
        
        # Get similarity configuration
        similarity_config = self.get_bm25_similarity_config(k1, b)
        
        # Combine configurations
        settings = {
            **analyzer_config,
            **similarity_config
        }
        
        return {
            "settings": settings,
            "mappings": {
                "properties": {
                    "doc_id": {
                        "type": "keyword"
                    },
                    "title": {
                        "type": "text",
                        "analyzer": analyzer_name,
                        "similarity": "custom_bm25"
                    },
                    "content": {
                        "type": "text",
                        "analyzer": analyzer_name,
                        "similarity": "custom_bm25"
                    },
                    "full_text": {
                        "type": "text",
                        "analyzer": analyzer_name,
                        "similarity": "custom_bm25"
                    }
                }
            }
        }

    def create_bm25plus_index_config(self, index_name: str,
                                    k1: float = 1.2, b: float = 0.75, delta: float = 1.0,
                                    use_preprocessing: bool = False) -> Dict[str, Any]:
        """
        Create complete index configuration for BM25+ similarity.

        Args:
            index_name: Name of the index
            k1
            b:
            delta
            use_preprocessing

        Returns:
            Complete index configuration dictionary
        """
        # Get analyzer configuration
        if use_preprocessing:
            analyzer_config = self.get_standard_preprocessing_analyzer()
            analyzer_name = "standard_preprocessing"
        else:
            analyzer_config = self.get_no_preprocessing_analyzer()
            analyzer_name = "no_preprocessing"

        # Get similarity configuration
        similarity_config = self.get_bm25plus_similarity_config(k1, b, delta)

        # Combine configurations
        settings = {
            **analyzer_config,
            **similarity_config
        }

        return {
            "settings": settings,
            "mappings": {
                "properties": {
                    "doc_id": {
                        "type": "keyword"
                    },
                    "title": {
                        "type": "text",
                        "analyzer": analyzer_name,
                        "similarity": "custom_bm25plus"
                    },
                    "content": {
                        "type": "text",
                        "analyzer": analyzer_name,
                        "similarity": "custom_bm25plus"
                    },
                    "full_text": {
                        "type": "text",
                        "analyzer": analyzer_name,
                        "similarity": "custom_bm25plus"
                    }
                }
            }
        }
    
    def get_hyperparameter_test_configs(self) -> List[Dict[str, Any]]:
        """
        Get list of BM25 configurations for hyperparameter testing.
        
        Returns different combinations of k1 and b values for experimentation.
        
        Returns:
            List of dictionaries with name, k1, b, and description
        """
        return [
            {
                "name": "bm25_default",
                "k1": 1.2,
                "b": 0.75,
                "description": "Default setting for BM25 index."
            },
            {
                "name": "bm25_low_saturation",
                "k1": 0.5,
                "b": 0.75,
                "description": "Repeated terms don't influence the ranking score as much as default."
            },
            {
                "name": "bm25_high_saturation", 
                "k1": 2.0,
                "b": 0.75,
                "description": "Repeated terms have heavy influence on ranking score of document."
            },
            {
                "name": "bm25_no_length_norm",
                "k1": 1.2,
                "b": 0.0,
                "description": "No penalty for the length of the document, that could possibly be less precise than a shorter document."
            },
            {
                "name": "bm25_half_length_norm",
                "k1": 1.2,
                "b": 0.5,
                "description": "50% penalty for longer, possibly more unfocussed documents."
            },
            {
                "name": "bm25_full_length_norm",
                "k1": 1.2,
                "b": 1.0,
                "description": "100% penalty for longer documents."
            }
        ]


def create_metrics_comparison_report(baseline_metrics: Dict, comparison_metrics: Dict,
                                   baseline_name: str = "Baseline", comparison_name: str = "Comparison") -> str:
    """
    Create a formatted comparison report between any two metric sets.

    Args:
        baseline_metrics: Evaluation metrics for the baseline model
        comparison_metrics: Evaluation metrics for the comparison model
        baseline_name: Name for the baseline model (default: "Baseline")
        comparison_name: Name for the comparison model (default: "Comparison")

    Returns:
        Formatted string report
    """
    # Key metrics to compare
    key_metrics = ['map', 'recip_rank', 'P_10', 'ndcg_cut_10']

    # Calculate improvements safely
    def safe_improvement(new_val, old_val):
        return (new_val / max(old_val, 0.001) - 1) * 100

    # Create header
    report = f"""
=== MODEL COMPARISON REPORT ===

{comparison_name} vs {baseline_name}:
   Metric          | {baseline_name:<10} | {comparison_name:<10} | Improvement
   ----------------|------------|------------|------------"""

    # Add metrics comparison
    for metric in key_metrics:
        baseline_val = baseline_metrics.get(metric, 0)
        comparison_val = comparison_metrics.get(metric, 0)
        improvement = safe_improvement(comparison_val, baseline_val)

        metric_display = {
            'map': 'MAP',
            'recip_rank': 'MRR',
            'P_10': 'P@10',
            'ndcg_cut_10': 'NDCG@10'
        }.get(metric, metric.upper())

        report += f"\n   {metric_display:<15} | {baseline_val:<10.4f} | {comparison_val:<10.4f} | {improvement:+6.1f}%"

    return report

