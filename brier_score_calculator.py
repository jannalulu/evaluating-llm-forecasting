#!/usr/bin/env python3
"""
Unified Brier Score Calculator

This script calculates Brier scores for both direct and narrative prediction CSV files.
It automatically detects the CSV format and handles multiple input files.

Usage: python brier_score_calculator.py <resolutions_file.csv> <outcomes_file1.csv> [outcomes_file2.csv ...]
"""

import csv
import statistics
import sys
import os
import argparse
import logging
from pathlib import Path
from scipy import stats
import numpy as np
import re
from typing import Dict, List, Tuple, Optional, Set

# Set up logging
logging.basicConfig(level=logging.INFO)

def detect_csv_format(csv_file: str) -> Tuple[str, Set[str]]:
    """
    Detect CSV format (direct or narrative) and extract model names.
    
    Returns:
        Tuple of (format_type, set_of_model_prefixes)
    """
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
    
    model_prefixes = set()
    format_type = None
    
    for header in headers:
        if header == 'question_id':
            continue
            
        # Check for narrative format (ends with _prob)
        if header.endswith('_prob'):
            format_type = 'narrative'
            # Extract model prefix (everything before the last single digit and _prob)
            match = re.match(r'(.+)(\d)_prob$', header)
            if match:
                model_prefixes.add(match.group(1))
        
        # Check for direct format (ends with _final)
        elif header.endswith('_final'):
            format_type = 'direct'
            # Extract model prefix (everything before the last single digit and _final)
            match = re.match(r'(.+)(\d)_final$', header)
            if match:
                model_prefixes.add(match.group(1))
    
    if format_type is None:
        raise ValueError(f"Could not detect format for {csv_file}. Expected either '_prob' or '_final' columns.")
    
    return format_type, model_prefixes

def extract_model_iterations(csv_file: str, format_type: str, model_prefixes: Set[str]) -> Dict[str, List[str]]:
    """Extract all model iterations for each model prefix."""
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
    
    model_iterations = {prefix: [] for prefix in model_prefixes}
    
    for header in headers:
        if header == 'question_id':
            continue
            
        if format_type == 'narrative':
            for prefix in model_prefixes:
                pattern = f'^{re.escape(prefix)}(\\d+)_prob$'
                match = re.match(pattern, header)
                if match:
                    iteration = int(match.group(1))
                    model_iterations[prefix].append(iteration)
        
        elif format_type == 'direct':
            for prefix in model_prefixes:
                pattern = f'^{re.escape(prefix)}(\\d+)_final$'
                match = re.match(pattern, header)
                if match:
                    iteration = int(match.group(1))
                    model_iterations[prefix].append(iteration)
    
    # Sort iterations for each model
    for prefix in model_iterations:
        model_iterations[prefix].sort()
    
    return model_iterations

def read_resolutions(resolutions_file: str) -> Dict[str, int]:
    """Read resolution data from CSV file."""
    resolutions = {}
    with open(resolutions_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            resolutions[row['question_id']] = int(row['resolution'])
    return resolutions

def calculate_standard_error(scores: List[float]) -> Optional[float]:
    """Calculate standard error from a list of scores."""
    n = len(scores)
    if n < 2:
        return None
    std_dev = statistics.stdev(scores)
    return std_dev / (n ** 0.5)

def process_predictions(outcomes_file: str, resolutions: Dict[str, int]) -> Tuple[Dict[str, Dict], Dict[str, List[float]], Dict[str, List[str]]]:
    """Process predictions from outcomes file and organize data for calculations."""
    format_type, model_prefixes = detect_csv_format(outcomes_file)
    model_iterations = extract_model_iterations(outcomes_file, format_type, model_prefixes)
    
    logging.info(f"Detected format: {format_type}")
    logging.info(f"Model prefixes: {model_prefixes}")
    
    question_predictions = {}
    brier_scores = {}
    skipped_answers = {}
    
    # Initialize data structures
    for prefix in model_prefixes:
        for iteration in model_iterations[prefix]:
            model_key = f"{prefix}{iteration}"
            brier_scores[model_key] = []
            skipped_answers[model_key] = []
    
    with open(outcomes_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            question_id = row['question_id']
            if question_id in resolutions:
                resolution = resolutions[question_id]
                
                if question_id not in question_predictions:
                    question_predictions[question_id] = {
                        'predictions': [],
                        'resolution': resolution
                    }
                
                for prefix in model_prefixes:
                    for iteration in model_iterations[prefix]:
                        model_key = f"{prefix}{iteration}"
                        
                        # Get prediction value based on format
                        if format_type == 'narrative':
                            column_name = f"{prefix}{iteration}_prob"
                        else:  # direct
                            column_name = f"{prefix}{iteration}_final"
                        
                        prediction_value = row.get(column_name)
                        
                        # Skip if the prediction is None, empty, or invalid
                        if prediction_value is None or prediction_value == '' or prediction_value == 'None':
                            skipped_answers[model_key].append(question_id)
                            continue
                        
                        try:
                            prediction = float(prediction_value) / 100
                            question_predictions[question_id]['predictions'].append(prediction)
                            brier_score = (resolution - prediction) ** 2
                            brier_scores[model_key].append(brier_score)
                        except (ValueError, TypeError):
                            skipped_answers[model_key].append(question_id)
    
    return question_predictions, brier_scores, skipped_answers

def calculate_ensemble_scores(question_predictions: Dict[str, Dict]) -> Tuple[List[float], List[float]]:
    """Calculate Brier scores for median and mean ensembles."""
    median_prediction_brier = []
    mean_prediction_brier = []
    
    for question_data in question_predictions.values():
        predictions = question_data['predictions']
        if not predictions:  # Skip if no valid predictions
            continue
            
        resolution = question_data['resolution']
        
        median_pred = statistics.median(predictions)
        median_prediction_brier.append((resolution - median_pred) ** 2)
        
        mean_pred = statistics.mean(predictions)
        mean_prediction_brier.append((resolution - mean_pred) ** 2)
    
    return median_prediction_brier, mean_prediction_brier

def format_results(brier_scores: Dict[str, List[float]], 
                  median_prediction_brier: List[float],
                  mean_prediction_brier: List[float]) -> Dict[str, Dict[str, float]]:
    """Format final results including scores and standard errors."""
    results = {}
    
    # Individual model results
    for model, scores in brier_scores.items():
        if scores:  # Only include models with valid scores
            results[model] = {
                'score': sum(scores) / len(scores),
                'se': calculate_standard_error(scores),
                'count': len(scores)
            }
    
    # Ensemble results
    if median_prediction_brier:
        results['median_ensemble'] = {
            'score': sum(median_prediction_brier) / len(median_prediction_brier),
            'se': calculate_standard_error(median_prediction_brier),
            'count': len(median_prediction_brier)
        }
    
    if mean_prediction_brier:
        results['mean_ensemble'] = {
            'score': sum(mean_prediction_brier) / len(mean_prediction_brier),
            'se': calculate_standard_error(mean_prediction_brier),
            'count': len(mean_prediction_brier)
        }
    
    return results

def calculate_brier_scores(resolutions_file: str, outcomes_file: str) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[str]]]:
    """Calculate Brier scores for individual models and ensembles."""
    resolutions = read_resolutions(resolutions_file)
    question_predictions, brier_scores, skipped_answers = process_predictions(outcomes_file, resolutions)
    median_prediction_brier, mean_prediction_brier = calculate_ensemble_scores(question_predictions)
    results = format_results(brier_scores, median_prediction_brier, mean_prediction_brier)
    return results, skipped_answers

def print_results(filename: str, results: Dict[str, Dict[str, float]], skipped_answers: Dict[str, List[str]]) -> None:
    """Print formatted results for a single file."""
    print(f"\nResults for: {filename}")
    
    # Separate individual models from ensembles
    individual_models = {k: v for k, v in results.items() if not k.endswith('_ensemble')}
    ensembles = {k: v for k, v in results.items() if k.endswith('_ensemble')}
    
    if individual_models:
        print("\nIndividual Model Brier Scores (score, standard error):")
        for model, metrics in sorted(individual_models.items()):
            score = metrics['score']
            se = metrics.get('se', 0) or 0
            print(f"{model}: {score:.4f}, {se:.4f}")
    
    if ensembles:
        print("\nEnsemble Brier Scores (score, standard error):")
        for ensemble, metrics in sorted(ensembles.items()):
            score = metrics['score']
            se = metrics.get('se', 0) or 0
            ensemble_name = ensemble.replace('_', ' ').title()
            print(f"{ensemble_name}: {score:.4f}, {se:.4f}")
    
    # Print skipped answers summary
    total_skipped = sum(len(skipped_list) for skipped_list in skipped_answers.values())
    if total_skipped > 0:
        print(f"\nSkipped Answers Summary:")
        for model, skipped_list in skipped_answers.items():
            if skipped_list:
                print(f"{model}: {len(skipped_list)} answers skipped")
                print(f"  Question IDs: {', '.join(skipped_list)}")
            else:
                print(f"{model}: 0 answers skipped")
    else:
        print(f"\nSkipped Answers Summary:")
        print("Question IDs: None")

def main():
    parser = argparse.ArgumentParser(
        description="Calculate Brier scores for prediction CSV files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Examples:
            python brier_score_calculator.py data_metaculus/aibq3_resolutions.csv data/aibq3_outcomes_narrative_4o.csv
            python brier_score_calculator.py data_metaculus/aibq4_resolutions.csv data/aibq4_outcomes_direct_claude-3-5-sonnet-20240620.csv
            python brier_score_calculator.py data_metaculus/aibq3_resolutions.csv data/file1.csv data/file2.csv data/file3.csv
            python brier_score_calculator.py resolutions.csv data/*.csv --verbose
        """
    )
    
    parser.add_argument('resolutions_file', 
                       help='CSV file containing question resolutions')
    parser.add_argument('outcomes_files', nargs='+',
                       help='One or more CSV files containing model predictions')
    parser.add_argument('-v', '--verbose', action='store_true',
                       help='Enable verbose logging')
    parser.add_argument('--summary', action='store_true',
                       help='Show summary comparison across all files')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Check if resolutions file exists
    if not os.path.exists(args.resolutions_file):
        logging.error(f"Resolutions file '{args.resolutions_file}' not found.")
        sys.exit(1)
    
    # Check if outcomes files exist
    valid_files = []
    for outcomes_file in args.outcomes_files:
        if os.path.exists(outcomes_file):
            valid_files.append(outcomes_file)
        else:
            logging.warning(f"Outcomes file '{outcomes_file}' not found, skipping.")
    
    if not valid_files:
        logging.error("No valid outcomes files found.")
        sys.exit(1)
    
    # Process each file
    all_results = {}
    try:
        for outcomes_file in valid_files:
            logging.info(f"Processing {outcomes_file}...")
            results, skipped_answers = calculate_brier_scores(args.resolutions_file, outcomes_file)
            all_results[outcomes_file] = results
            print_results(outcomes_file, results, skipped_answers)
        
        # Print summary if requested
        if args.summary and len(valid_files) > 1:
            print("SUMMARY COMPARISON")
            
            # Find all unique models across files
            all_models = set()
            for results in all_results.values():
                all_models.update(results.keys())
            
            print(f"{'Model'},{'File'},{'Score'}")
            for model in sorted(all_models):
                for filename, results in all_results.items():
                    if model in results:
                        score = results[model]['score']
                        short_filename = Path(filename).name
                        print(f"{model},{short_filename},{score}")

    except Exception as e:
        logging.error(f"Error processing files: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()