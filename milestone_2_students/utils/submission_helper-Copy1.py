"""
Submission helper utilities for the IR capstone project.

This module provides functions for formatting results for Codalab
submission and generating required submission files.
"""

import os
import json
import logging
from typing import Dict, List, Tuple, Any
from datetime import datetime
import zipfile


class SubmissionHelper:
    """
    Helper class for preparing Codalab submissions.
    
    Provides methods for:
    - Formatting results for Codalab
    - Creating submission packages
    - Validating submission format
    """
    
    def __init__(self):
        """Initialize the submission helper."""
        self.logger = logging.getLogger(__name__)
    
    def format_for_codalab(self, results: Dict[str, List[Tuple[str, float]]], 
                          max_results: int = 100) -> Dict[str, List[Tuple[str, float]]]:
        """
        Format results for Codalab submission.
        Ensures each query has at most max_results documents, sorted by score.
        
        Args:
            results: Dictionary mapping query_id -> [(doc_id, score), ...]
            max_results: Maximum number of results per query
            
        Returns:
            Formatted results ready for Codalab
        """
        formatted_results = {}
        
        for query_id, doc_scores in results.items():
            # Sort by score descending and take top max_results
            sorted_docs = sorted(doc_scores, key=lambda x: x[1], reverse=True)
            formatted_results[query_id] = sorted_docs[:max_results]
        
        self.logger.info(f"Formatted results for {len(formatted_results)} queries")
        return formatted_results
    
    def _get_versioned_filename(self, base_path: str) -> str:
        """
        Generate a versioned filename if the base path already exists.
        
        Args:
            base_path: Original file path
            
        Returns:
            Versioned file path (e.g., "results.txt" -> "results_1.txt" if exists)
        """
        import os
        
        if not os.path.exists(base_path):
            return base_path
        
        # Split path into directory, name, and extension
        dir_name = os.path.dirname(base_path)
        base_name = os.path.basename(base_path)
        
        if '.' in base_name:
            name, ext = os.path.splitext(base_name)
        else:
            name, ext = base_name, ''
        
        # Find next available version number
        version = 1
        while True:
            versioned_name = f"{name}_{version}{ext}"
            versioned_path = os.path.join(dir_name, versioned_name)
            
            if not os.path.exists(versioned_path):
                return versioned_path
            
            version += 1
            
            # Safety check to avoid infinite loop
            if version > 999:
                self.logger.warning(f"Too many versions for {base_path}, using {versioned_path}")
                return versioned_path

    def create_submission_file(self, results: Dict[str, List[Tuple[str, float]]], 
                             output_path: str, system_name: str = "team_system", auto_version: bool = True) -> bool:
        """
        Create TREC-formatted submission file with automatic versioning.
        
        Args:
            results: Formatted results
            output_path: Path to save submission file
            system_name: Name of your system
            auto_version: If True, automatically version filename if file exists
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Generate versioned filename if needed
            if auto_version:
                final_path = self._get_versioned_filename(output_path)
                if final_path != output_path:
                    self.logger.info(f"File exists, using versioned name: {final_path}")
            else:
                final_path = output_path
            
            with open(final_path, 'w') as f:
                for query_id, doc_scores in results.items():
                    for rank, (doc_id, score) in enumerate(doc_scores, 1):
                        # TREC format: query_id Q0 doc_id rank score system_name
                        f.write(f"{query_id}\tQ0\t{doc_id}\t{rank}\t{score:.6f}\t{system_name}\n")
            
            self.logger.info(f"Created submission file: {final_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to create submission file: {e}")
            return False
    
    def validate_submission(self, submission_path: str) -> Dict[str, Any]:
        """
        Validate submission file format.
        
        Args:
            submission_path: Path to submission file
            
        Returns:
            Validation report
        """
        report = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'stats': {}
        }
        
        try:
            queries = set()
            total_lines = 0
            
            with open(submission_path, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    total_lines += 1
                    parts = line.strip().split('\t')
                    
                    if len(parts) != 6:
                        report['errors'].append(f"Line {line_num}: Expected 6 fields, got {len(parts)}")
                        report['valid'] = False
                        continue
                    
                    query_id, q0, doc_id, rank, score, system_name = parts
                    
                    # Validate Q0 field
                    if q0 != "Q0":
                        report['errors'].append(f"Line {line_num}: Second field should be 'Q0', got '{q0}'")
                        report['valid'] = False
                    
                    # Validate rank is integer
                    try:
                        int(rank)
                    except ValueError:
                        report['errors'].append(f"Line {line_num}: Rank should be integer, got '{rank}'")
                        report['valid'] = False
                    
                    # Validate score is float
                    try:
                        float(score)
                    except ValueError:
                        report['errors'].append(f"Line {line_num}: Score should be float, got '{score}'")
                        report['valid'] = False
                    
                    queries.add(query_id)
            
            report['stats'] = {
                'total_lines': total_lines,
                'num_queries': len(queries),
                'avg_results_per_query': total_lines / len(queries) if queries else 0
            }
            
        except Exception as e:
            report['valid'] = False
            report['errors'].append(f"Failed to read file: {e}")
        
        return report
    
    def create_metadata_file(self, team_name: str, system_description: str, 
                           approach_details: Dict[str, Any], output_path: str) -> bool:
        """
        Create metadata file for submission.
        
        Args:
            team_name: Name of the team
            system_description: Brief description of the system
            approach_details: Detailed information about the approach
            output_path: Path to save metadata file
            
        Returns:
            True if successful, False otherwise
        """
        metadata = {
            'team_name': team_name,
            'system_description': system_description,
            'submission_date': datetime.now().isoformat(),
            'approach_details': approach_details
        }
        
        try:
            with open(output_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            self.logger.info(f"Created metadata file: {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to create metadata file: {e}")
            return False
    
    def create_submission_package(self, submission_files: List[str], 
                                team_name: str, output_dir: str = "submissions") -> str:
        """
        Create a zip package for submission.
        
        Args:
            submission_files: List of file paths to include
            team_name: Name of the team
            output_dir: Directory to save the package
            
        Returns:
            Path to created zip file
        """
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_filename = f"{team_name}_{timestamp}.zip"
        zip_path = os.path.join(output_dir, zip_filename)
        
        try:
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for file_path in submission_files:
                    if os.path.exists(file_path):
                        arcname = os.path.basename(file_path)
                        zipf.write(file_path, arcname)
                        self.logger.info(f"Added {file_path} to submission package")
                    else:
                        self.logger.warning(f"File not found: {file_path}")
            
            self.logger.info(f"Created submission package: {zip_path}")
            return zip_path
            
        except Exception as e:
            self.logger.error(f"Failed to create submission package: {e}")
            return ""
    
    def create_codabench_submission(self, results: Dict[str, List[Tuple[str, float]]], 
                                   output_path: str, system_name: str = "IR_System", 
                                   auto_increment: bool = True) -> bool:
        """
        Create a Codabench-compatible submission file in TREC format.
        
        This is specifically designed for the IR Capstone Codabench competition.
        Uses automatic filename incrementing for multiple submissions.
        
        Args:
            results: Results dictionary from notebook evaluations
            output_path: Base path for submission file (e.g., 'milestone1_submission.tsv')
            system_name: Name of your system for TREC format
            auto_increment: If True, automatically increment filename (_0, _1, _2, etc.)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Always ensure submissions directory exists
            import os
            
            # Create submissions folder in current directory (notebooks/ or project root)
            submissions_dir = "submissions"
            if not os.path.exists(submissions_dir):
                os.makedirs(submissions_dir)
                self.logger.info(f"Created submissions directory: {submissions_dir}")
            
            # Handle automatic filename incrementing
            if auto_increment:
                final_path = self._get_incremented_filename(output_path)
            else:
                # Even without auto_increment, put file in submissions directory
                filename = os.path.basename(output_path)
                final_path = os.path.join(submissions_dir, filename)
            
            # Ensure we have results
            if not results:
                self.logger.error("No results provided for Codabench submission")
                return False
            
            # Create submission in TREC format
            with open(final_path, 'w') as f:
                for query_id, doc_scores in results.items():
                    # Sort by score descending
                    sorted_docs = sorted(doc_scores, key=lambda x: x[1], reverse=True)
                    
                    # Limit to top 100 results per query (Codabench requirement)
                    top_docs = sorted_docs[:100]
                    
                    for rank, (doc_id, score) in enumerate(top_docs, 1):
                        # TREC format: query_id Q0 doc_id rank score system_name
                        f.write(f"{query_id}\tQ0\t{doc_id}\t{rank}\t{score:.6f}\t{system_name}\n")
            
            self.logger.info(f"Created Codabench submission: {final_path}")
            
            # Validate the submission
            validation_report = self.validate_submission(final_path)
            if not validation_report['valid']:
                self.logger.error("Submission validation failed")
                return False
            
            # Print summary
            self.print_submission_summary(validation_report, final_path)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to create Codabench submission: {e}")
            return False
    
    def convert_notebook_results_to_submission(self, notebook_results: Dict, 
                                              output_path: str, system_name: str = "IR_System") -> bool:
        """
        Convert notebook evaluation results to Codabench submission format.
        
        This handles the format conversion from notebook dictionaries to TREC format.
        
        Args:
            notebook_results: Results from notebook evaluation (various formats)
            output_path: Path to save submission file
            system_name: Name of your system
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Handle different result formats from notebooks
            if isinstance(notebook_results, dict):
                # Check if this is already in the correct format: {qid: [(doc_id, score), ...]}
                first_key = next(iter(notebook_results))
                first_value = notebook_results[first_key]
                
                if isinstance(first_value, list) and len(first_value) > 0:
                    if isinstance(first_value[0], (list, tuple)) and len(first_value[0]) == 2:
                        # Already in correct format
                        return self.create_codabench_submission(notebook_results, output_path, system_name)
                    
                # Convert from other formats if needed
                # Add more conversion logic here as needed for specific notebook formats
                
            self.logger.error(f"Unsupported notebook results format: {type(notebook_results)}")
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to convert notebook results: {e}")
            return False

    def print_submission_summary(self, validation_report: Dict[str, Any], 
                               submission_path: str) -> None:
        """
        Print a summary of the submission for review.
        
        Args:
            validation_report: Report from validate_submission()
            submission_path: Path to submission file
        """
        print("=" * 50)
        print("CODABENCH SUBMISSION SUMMARY")
        print("=" * 50)
        print(f"File: {submission_path}")
        print(f"Valid: {'✓' if validation_report['valid'] else '✗'}")
        print()
        
        stats = validation_report['stats']
        print("STATISTICS:")
        print(f"  Total lines: {stats.get('total_lines', 0)}")
        print(f"  Number of queries: {stats.get('num_queries', 0)}")
        print(f"  Average results per query: {stats.get('avg_results_per_query', 0):.1f}")
        print()
        
        if validation_report['errors']:
            print("ERRORS:")
            for error in validation_report['errors'][:5]:  # Show first 5 errors
                print(f"  - {error}")
            if len(validation_report['errors']) > 5:
                print(f"  ... and {len(validation_report['errors']) - 5} more errors")
            print()
        
        if validation_report['warnings']:
            print("WARNINGS:")
            for warning in validation_report['warnings'][:5]:  # Show first 5 warnings
                print(f"  - {warning}")
            if len(validation_report['warnings']) > 5:
                print(f"  ... and {len(validation_report['warnings']) - 5} more warnings")
            print()
        
        if validation_report['valid']:
            print("✅ Submission is ready for upload to Codabench!")
            print(f"📁 File created: {submission_path}")
            print("\n📤 Upload Instructions:")
            print("1. Look for the file in the 'submissions/' folder in your file browser")
            print("2. Download the file to your computer")
            print("3. Go to the Codabench competition page")
            print("4. Click 'Participate' and then 'Submit'") 
            print("5. Upload this file as your submission")
            print("6. Wait for evaluation results on the leaderboard")
        else:
            print("✗ Please fix the errors before submitting.")
        print("=" * 50)
    
    def _get_incremented_filename(self, base_path: str) -> str:
        """
        Generate an incremented filename for multiple submissions.
        
        Args:
            base_path: Base file path (e.g., 'milestone1_submission.tsv')
            
        Returns:
            Incremented file path in submissions/ directory (e.g., submissions/milestone1_submission_0.tsv)
        """
        import os
        
        # Create submissions directory in current location
        submissions_dir = "submissions"
        if not os.path.exists(submissions_dir):
            os.makedirs(submissions_dir)
            self.logger.info(f"Created submissions directory: {submissions_dir}")
        
        # Extract filename from base_path (ignore any directory part)
        filename = os.path.basename(base_path)
        name, ext = os.path.splitext(filename)
        
        # Find next available increment number in submissions directory
        increment = 0
        while True:
            incremented_name = f"{name}_{increment}{ext}"
            incremented_path = os.path.join(submissions_dir, incremented_name)
            
            if not os.path.exists(incremented_path):
                return incremented_path
                
            increment += 1
    
    def load_test_queries_for_submission(self) -> Dict[str, str]:
        """
        Load test queries for Codabench submissions.
        
        This ensures all submissions contain results for ALL test queries,
        not just the training/validation queries used during development.
        
        Returns:
            Dictionary mapping query_id -> query_text for all test queries
        """
        import pandas as pd
        
        test_queries_path = "../input_data/test_queries.tsv"
        
        try:
            if os.path.exists(test_queries_path):
                df_test = pd.read_csv(test_queries_path, sep='\t', names=['query_id', 'query_text'])
                test_queries = dict(zip(df_test['query_id'], df_test['query_text']))
                self.logger.info(f"Loaded {len(test_queries)} test queries for submission")
                return test_queries
            else:
                self.logger.warning(f"Test queries file not found: {test_queries_path}")
                return {}
                
        except Exception as e:
            self.logger.error(f"Error loading test queries: {e}")
            return {}
    
    def create_full_test_submission(self, index_name: str, es_helper, milestone: str, 
                                   system_name: str = "IR_System") -> bool:
        """
        Create a complete submission using ALL test queries.
        
        This method loads all test queries and runs them against the specified index
        to create a complete submission for Codabench evaluation.
        
        Args:
            index_name: Elasticsearch index to query against
            es_helper: ElasticsearchHelper instance
            milestone: Milestone name (e.g., "milestone1", "milestone2", "milestone3")
            system_name: System name for TREC format
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Load all test queries
            test_queries = self.load_test_queries_for_submission()
            if not test_queries:
                self.logger.error("No test queries loaded - cannot create submission")
                return False
            
            print(f"Creating submission for {len(test_queries)} test queries using index: {index_name}")
            
            # Run queries and collect results
            results = {}
            for query_id, query_text in test_queries.items():
                search_query = {
                    "query": {"match": {"full_text": query_text}},
                    "size": 100  # Top 100 results per query
                }
                
                try:
                    search_results = es_helper.es.search(index=index_name, body=search_query)
                    
                    # Extract results as (doc_id, score) tuples
                    query_results = []
                    for hit in search_results['hits']['hits']:
                        doc_id = hit['_source']['doc_id'] 
                        score = hit['_score']
                        query_results.append((doc_id, score))
                    
                    results[query_id] = query_results
                    
                except Exception as e:
                    self.logger.warning(f"Error processing query {query_id}: {e}")
                    results[query_id] = []  # Empty results for failed queries
            
            # Create submission file (will automatically go to submissions/ directory)
            output_path = f"{milestone}_submission.tsv"
            success = self.create_codabench_submission(
                results=results,
                output_path=output_path,
                system_name=system_name,
                auto_increment=True
            )
            
            if success:
                print(f"✅ Complete test submission created successfully!")
                print(f"📝 Submission contains results for all {len(test_queries)} test queries")
                return True
            else:
                return False
                
        except Exception as e:
            self.logger.error(f"Failed to create full test submission: {e}")
            return False
    
    def create_codabench_model_submission(self, results: Dict[str, List[Tuple[str, float]]], 
                                         system_name: str = "IR_System", 
                                         submission_type: str = "precomputed") -> bool:
        """
        Create a Codabench-compatible submission with model.py in a zip file.
        
        This generates the required model.py file with MyModel class and packages it into a zip.
        
        Args:
            results: Results dictionary mapping query_id -> [(doc_id, score), ...]
            system_name: Name of your system for the submission
            submission_type: Either "precomputed" (embed results) or "live" (run queries)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            import os
            import tempfile
            import shutil
            
            # Create submissions directory
            submissions_dir = "submissions"
            if not os.path.exists(submissions_dir):
                os.makedirs(submissions_dir)
                self.logger.info(f"Created submissions directory: {submissions_dir}")
            
            # Generate model.py content
            model_py_content = self._generate_model_py_content(results, system_name, submission_type)
            
            # Create temporary directory for building the zip
            with tempfile.TemporaryDirectory() as temp_dir:
                model_py_path = os.path.join(temp_dir, "model.py")
                
                # Write model.py file
                with open(model_py_path, 'w') as f:
                    f.write(model_py_content)
                
                # Create zip file with incremented name
                base_zip_name = f"{system_name}_submission.zip"
                zip_path = self._get_incremented_filename(base_zip_name)
                
                # Package into zip (model.py must be at root level)
                import zipfile
                with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                    zipf.write(model_py_path, "model.py")  # Add at root level
                
                self.logger.info(f"Created Codabench model submission: {zip_path}")
                
                # Print submission summary
                self._print_model_submission_summary(zip_path, len(results), system_name)
                
                return True
                
        except Exception as e:
            self.logger.error(f"Failed to create Codabench model submission: {e}")
            return False
    
    def _generate_model_py_content(self, results: Dict[str, List[Tuple[str, float]]], 
                                  system_name: str, submission_type: str) -> str:
        """
        Generate the model.py file content with embedded results.
        
        Args:
            results: Results dictionary
            system_name: System name
            submission_type: Type of submission (precomputed or live)
            
        Returns:
            String content for model.py file
        """
        
        if submission_type == "precomputed":
            # Embed results directly in the model.py file
            results_str = "{\n"
            for qid, doc_scores in results.items():
                # Limit to top 100 and format as required
                top_docs = sorted(doc_scores, key=lambda x: x[1], reverse=True)[:100]
                tuples_str = ", ".join([f"('{doc_id}', {score})" for doc_id, score in top_docs])
                results_str += f"    '{qid}': [{tuples_str}],\n"
            results_str += "}"
            
            model_content = f'''# File: model.py
# Generated by IR Capstone Project - {system_name}

class MyModel:
    def __init__(self):
        """
        Initialize the IR model with precomputed results.
        This submission contains rankings from {system_name}.
        """
        print(f"Initializing {system_name} model...")
        
        # Precomputed results embedded in submission
        self.precomputed_results = {results_str}
        
        print(f"Model initialized with results for {{len(self.precomputed_results)}} queries")

    def predict(self, queries: dict, documents: dict) -> dict:
        """
        Generate predictions using precomputed results.
        
        Args:
            queries (dict): A dictionary of {{qid: query_text}}.
            documents (dict): A dictionary of {{pid: doc_text}}.
            
        Returns:
            dict: A dictionary of {{qid: [(pid, score), ...]}}.
        """
        print(f"Predicting for {{len(queries)}} queries using precomputed results...")
        
        results = {{}}
        
        # Return precomputed results for queries that exist
        for qid in queries.keys():
            if qid in self.precomputed_results:
                results[qid] = self.precomputed_results[qid]
            else:
                # Return empty results for unknown queries
                results[qid] = []
        
        print(f"Returned results for {{len([r for r in results.values() if r])}} queries")
        return results
'''
        else:
            # Live submission template (for advanced users)
            model_content = f'''# File: model.py
# Generated by IR Capstone Project - {system_name}

class MyModel:
    def __init__(self):
        """
        Initialize the IR model for live querying.
        This submission runs queries dynamically.
        """
        print(f"Initializing {system_name} model...")
        # TODO: Initialize your retrieval system here
        # Example: load pre-trained models, build indexes, etc.
        self.index = None
        print("Model initialized and ready for live querying")

    def predict(self, queries: dict, documents: dict) -> dict:
        """
        Generate predictions by running live queries.
        
        Args:
            queries (dict): A dictionary of {{qid: query_text}}.
            documents (dict): A dictionary of {{pid: doc_text}}.
            
        Returns:
            dict: A dictionary of {{qid: [(pid, score), ...]}}.
        """
        print(f"Predicting for {{len(queries)}} queries using {{len(documents)}} documents...")
        
        results = {{}}
        
        # TODO: Implement your retrieval logic here
        # This is a placeholder implementation
        for qid, query_text in queries.items():
            # Simple term overlap scoring as example
            query_terms = query_text.lower().split()
            doc_scores = []
            
            for pid, doc_text in documents.items():
                doc_terms = doc_text.lower().split()
                score = len(set(query_terms) & set(doc_terms))
                if score > 0:
                    doc_scores.append((pid, float(score)))
            
            # Sort by score descending and take top 100
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            results[qid] = doc_scores[:100]
        
        print(f"Generated results for {{len(results)}} queries")
        return results
'''
        
        return model_content
    
    def _print_model_submission_summary(self, zip_path: str, num_queries: int, system_name: str) -> None:
        """
        Print a summary of the model submission.
        
        Args:
            zip_path: Path to created zip file
            num_queries: Number of queries in submission
            system_name: Name of the system
        """
        print("=" * 60)
        print("CODABENCH MODEL SUBMISSION SUMMARY")
        print("=" * 60)
        print(f"System: {system_name}")
        print(f"File: {zip_path}")
        print(f"Format: model.py in ZIP archive (Codabench required format)")
        print(f"Queries: {num_queries}")
        print()
        print("✅ Submission is ready for Codabench!")
        print()
        print("📤 Upload Instructions:")
        print("1. Find the .zip file in the submissions/ folder")
        print("2. Download the .zip file to your computer") 
        print("3. Go to the Codabench competition page")
        print("4. Click 'Participate' → 'Submit'")
        print("5. Upload the .zip file (NOT the .tsv files)")
        print("6. Wait for evaluation results on the leaderboard")
        print()
        print("🔍 Zip Contents:")
        print("   └── model.py (contains MyModel class with your rankings)")
        print("=" * 60)