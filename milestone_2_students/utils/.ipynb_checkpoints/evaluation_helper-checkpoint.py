"""
Evaluation helper utilities for the IR capstone project.

This module provides functions for evaluating retrieval systems using
pytrec_eval and formatting results for analysis.
"""

import logging
from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
import pytrec_eval


class EvaluationHelper:
    """
    Helper class for evaluating IR systems using TREC evaluation metrics.
    
    Provides methods for:
    - Loading qrels and run files
    - Computing standard IR metrics using pytrec_eval
    - Formatting results for analysis
    """
    
    def __init__(self):
        """Initialize the evaluation helper."""
        self.logger = logging.getLogger(__name__)
    
    def load_qrels(self, qrels_path: str) -> Dict[str, Dict[str, int]]:
        """
        Load TREC qrels file.
        
        Args:
            qrels_path: Path to qrels file
            
        Returns:
            Dictionary mapping query_id -> {doc_id: relevance}
        """
        qrels = {}
        
        try:
            line_count = 0
            with open(qrels_path, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:  # Skip empty lines
                        continue
                        
                    # Try both tab and space delimiters
                    parts = line.split('\t') if '\t' in line else line.split()
                    
                    if len(parts) >= 4:
                        try:
                            query_id = parts[0]
                            doc_id = parts[2] 
                            relevance = int(parts[3])
                            
                            if query_id not in qrels:
                                qrels[query_id] = {}
                            qrels[query_id][doc_id] = relevance
                            line_count += 1
                            
                        except ValueError as ve:
                            self.logger.warning(f"Invalid relevance value on line {line_num}: '{parts[3]}' - {ve}")
                            continue
                    else:
                        self.logger.warning(f"Invalid format on line {line_num}: {len(parts)} parts, expected >= 4: {parts}")
                        
            self.logger.info(f"Loaded qrels for {len(qrels)} queries from {line_count} lines")
            return qrels
            
        except FileNotFoundError:
            self.logger.error(f"Qrels file not found: {qrels_path}")
            return {}
        except Exception as e:
            self.logger.error(f"Failed to load qrels from {qrels_path}: {e}")
            import traceback
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            return {}
    
    def load_run_file(self, run_path: str) -> Dict[str, Dict[str, float]]:
        """
        Load TREC run file.
        
        Args:
            run_path: Path to run file
            
        Returns:
            Dictionary mapping query_id -> {doc_id: score}
        """
        run_data = {}
        
        try:
            with open(run_path, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 6:
                        query_id = parts[0]
                        doc_id = parts[2]
                        score = float(parts[4])
                        
                        if query_id not in run_data:
                            run_data[query_id] = {}
                        run_data[query_id][doc_id] = score
                        
            self.logger.info(f"Loaded run data for {len(run_data)} queries")
            return run_data
            
        except Exception as e:
            self.logger.error(f"Failed to load run file from {run_path}: {e}")
            return {}
    
    def create_run_dict_from_results(self, results: Dict[str, List[Tuple[str, float]]]) -> Dict[str, Dict[str, float]]:
        """
        Convert results dictionary to TREC run format.
        
        Args:
            results: Dictionary mapping query_id -> [(doc_id, score), ...]
            
        Returns:
            Dictionary mapping query_id -> {doc_id: score}
        """
        run_dict = {}
        
        for query_id, doc_scores in results.items():
            run_dict[query_id] = {}
            for doc_id, score in doc_scores:
                run_dict[query_id][doc_id] = score
                
        return run_dict
    
    def evaluate(self, qrels: Dict[str, Dict[str, int]], 
                run_data: Dict[str, Dict[str, float]], 
                metrics: Optional[List[str]] = None) -> Dict[str, Dict[str, float]]:
        """
        Evaluate run against qrels using pytrec_eval.
        
        Args:
            qrels: Relevance judgments
            run_data: System results
            metrics: List of metrics to compute (default: standard set)
            
        Returns:
            Evaluation results mapping metric -> {query_id: value}
        """
        if metrics is None:
            # Official competition metrics - consistent across all evaluations
            metrics = [
                'recip_rank',      # MRR@10 (primary metric)
                'P_10',            # Precision@10 
                'ndcg_cut_10',     # nDCG@10
                'recall_100',      # Recall@100
                # Additional metrics for development/analysis
                'map', 'P_5', 'P_20', 'ndcg_cut_5', 'ndcg_cut_20'
            ]
        
        try:
            evaluator = pytrec_eval.RelevanceEvaluator(qrels, metrics)
            results = evaluator.evaluate(run_data)
            
            self.logger.info(f"Evaluation completed for {len(results)} queries")
            return results
            
        except Exception as e:
            self.logger.error(f"Evaluation failed: {e}")
            return {}
    
    def compute_aggregate_metrics(self, eval_results: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """
        Compute aggregate (mean) metrics across all queries.
        
        Args:
            eval_results: Results from evaluate()
            
        Returns:
            Dictionary mapping metric_name -> mean_value
        """
        if not eval_results:
            return {}
        
        metrics = list(next(iter(eval_results.values())).keys())
        aggregates = {}
        
        for metric in metrics:
            values = [query_results[metric] for query_results in eval_results.values() 
                     if metric in query_results]
            if values:
                aggregates[metric] = sum(values) / len(values)
        
        return aggregates
    
    def format_results_table(self, eval_results: Dict[str, Dict[str, float]], 
                           show_per_query: bool = False) -> pd.DataFrame:
        """
        Format evaluation results as a pandas DataFrame.
        
        Args:
            eval_results: Results from evaluate()
            show_per_query: Whether to show per-query results or just aggregates
            
        Returns:
            DataFrame with evaluation results
        """
        if not eval_results:
            return pd.DataFrame()
        
        if show_per_query:
            # Create DataFrame with queries as rows and metrics as columns
            df = pd.DataFrame(eval_results).T
            df.index.name = 'query_id'
            return df
        else:
            # Show only aggregate metrics
            aggregates = self.compute_aggregate_metrics(eval_results)
            df = pd.DataFrame([aggregates])
            df.index = ['Mean']
            return df
    
    def save_trec_run_file(self, results: Dict[str, List[Tuple[str, float]]], 
                          output_path: str, run_name: str = "system") -> bool:
        """
        Save results in TREC run file format.
        
        Args:
            results: Dictionary mapping query_id -> [(doc_id, score), ...]
            output_path: Path to save run file
            run_name: Name of the system/run
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with open(output_path, 'w') as f:
                for query_id, doc_scores in results.items():
                    # Sort by score descending
                    sorted_docs = sorted(doc_scores, key=lambda x: x[1], reverse=True)
                    
                    for rank, (doc_id, score) in enumerate(sorted_docs, 1):
                        # TREC format: query_id Q0 doc_id rank score run_name
                        f.write(f"{query_id}\tQ0\t{doc_id}\t{rank}\t{score:.6f}\t{run_name}\n")
            
            self.logger.info(f"Saved run file to {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save run file: {e}")
            return False
    
    def compare_systems(self, system_results: Dict[str, Dict[str, Dict[str, float]]], 
                       metrics: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Compare multiple systems side by side.
        
        Args:
            system_results: Dictionary mapping system_name -> eval_results
            metrics: Metrics to include in comparison
            
        Returns:
            DataFrame comparing systems
        """
        if not system_results:
            return pd.DataFrame()
        
        comparison_data = {}
        
        for system_name, eval_results in system_results.items():
            aggregates = self.compute_aggregate_metrics(eval_results)
            comparison_data[system_name] = aggregates
        
        df = pd.DataFrame(comparison_data).T
        df.index.name = 'System'
        
        if metrics:
            # Filter to requested metrics if specified
            available_metrics = [m for m in metrics if m in df.columns]
            if available_metrics:
                df = df[available_metrics]
        
        return df