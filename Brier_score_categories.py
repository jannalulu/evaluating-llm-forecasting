import csv
import statistics
import re
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

def read_resolutions(resolutions_file: str) -> Dict[str, int]:
    """Read resolution data from CSV file."""
    with open(resolutions_file, 'r') as f:
        reader = csv.DictReader(f)
        return {row['question_id']: int(row['resolution']) for row in reader}

def read_categories(categories_file: str) -> Dict[str, str]:
    """Read category data from CSV file."""
    with open(categories_file, 'r') as f:
        reader = csv.DictReader(f)
        return {row['question_id']: row['category'] for row in reader}

def calculate_standard_error(scores: List[float]) -> Optional[float]:
    """Calculate standard error from a list of scores."""
    n = len(scores)
    if n < 2:
        return None
    std_dev = statistics.stdev(scores)
    return std_dev / (n ** 0.5)

def extract_model_names_from_file(outcomes_file: str) -> List[str]:
    """Extract unique model names from the CSV headers."""
    with open(outcomes_file, 'r') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
    
    # Find all model names by looking for pattern: {model_name}{i}_final or {model_name}{i}_prob
    model_names = set()
    
    for header in headers:
        # Match model names ending with single digit (0-4) for run number
        # Handle both _final (direct models) and _prob (narrative models)
        match = re.match(r'^(.+)([0-4])_(?:final|prob)$', header)
        if match:
            model_names.add(match.group(1))
    
    return sorted(list(model_names))

def process_outcomes_file(outcomes_file: str, resolutions: Dict[str, int], categories: Dict[str, str]) -> Tuple[Dict, Dict]:
    """Process a single outcomes file and return category scores and skipped answers."""
    category_scores = defaultdict(lambda: defaultdict(list))
    skipped_answers = defaultdict(lambda: defaultdict(list))
    
    # Get model names from this file
    model_names = extract_model_names_from_file(outcomes_file)
    
    with open(outcomes_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            question_id = row['question_id']
            if question_id not in resolutions or question_id not in categories:
                continue
                
            resolution = resolutions[question_id]
            category = categories[question_id]
            
            # Process each model
            for model_name in model_names:
                predictions = []
                valid_predictions = []
                
                # Collect all reasoning iterations for this model
                for i in range(5):
                    # Try both _final (direct models) and _prob (narrative models)
                    final_col_name = f'{model_name}{i}_final'
                    prob_col_name = f'{model_name}{i}_prob'
                    
                    prediction_value = None
                    if final_col_name in row:
                        prediction_value = row[final_col_name]
                    elif prob_col_name in row:
                        prediction_value = row[prob_col_name]
                    else:
                        continue  # Column not found for this iteration
                    
                    # Skip if the prediction is None, empty, or invalid
                    if prediction_value is None or prediction_value == '' or prediction_value == 'None':
                        skipped_answers[category][f'{model_name}{i}'].append(question_id)
                        continue
                    
                    try:
                        prediction = float(prediction_value) / 100
                        predictions.append(prediction)
                        valid_predictions.append(i)
                    except (ValueError, TypeError):
                        skipped_answers[category][f'{model_name}{i}'].append(question_id)
                
                # Calculate ensemble scores if we have multiple predictions
                if len(predictions) >= 2:
                    # Mean ensemble
                    mean_pred = statistics.mean(predictions)
                    mean_brier = (resolution - mean_pred) ** 2
                    category_scores[category][f'{model_name}_mean_ensemble'].append(mean_brier)
                    
                    # Median ensemble
                    median_pred = statistics.median(predictions)
                    median_brier = (resolution - median_pred) ** 2
                    category_scores[category][f'{model_name}_median_ensemble'].append(median_brier)
                
                elif len(predictions) == 1:
                    # Single prediction case - treat as both individual and ensemble
                    brier_score = (resolution - predictions[0]) ** 2
                    category_scores[category][f'{model_name}_mean_ensemble'].append(brier_score)
                    category_scores[category][f'{model_name}_median_ensemble'].append(brier_score)
    
    return category_scores, skipped_answers

def calculate_brier_scores_by_category_multi(resolutions_file: str, outcomes_files: List[str], categories_file: str) -> Tuple[Dict, Dict]:
    """Calculate Brier scores for multiple models across multiple files within each category."""
    # Read data
    resolutions = read_resolutions(resolutions_file)
    categories = read_categories(categories_file)
    
    # Initialize data structures
    all_category_scores = defaultdict(lambda: defaultdict(list))
    all_skipped_answers = defaultdict(lambda: defaultdict(list))
    
    # Process each outcomes file
    for outcomes_file in outcomes_files:
        print(f"Processing {outcomes_file}...")
        category_scores, skipped_answers = process_outcomes_file(outcomes_file, resolutions, categories)
        
        # Merge results
        for category, models in category_scores.items():
            for model, scores in models.items():
                all_category_scores[category][model].extend(scores)
        
        for category, models in skipped_answers.items():
            for model, skipped_list in models.items():
                all_skipped_answers[category][model].extend(skipped_list)
    
    # Calculate final scores and standard errors
    results = {}
    for category, models in all_category_scores.items():
        results[category] = {}
        for model, scores in models.items():
            if scores:  # Only process if we have scores
                results[category][model] = {
                    'score': sum(scores) / len(scores),
                    'se': calculate_standard_error(scores),
                    'n': len(scores)
                }
    
    return results, dict(all_skipped_answers)

def print_comparison_table(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    """Print a comparison table across categories and models."""
    # Get all unique models across all categories
    all_models = set()
    for category_data in results.values():
        all_models.update(category_data.keys())
    all_models = sorted(list(all_models))
    
    # Get all categories
    categories = sorted(results.keys())
    
    print("\n" + "="*100)
    print("BRIER SCORE COMPARISON TABLE")
    print("="*100)
    
    # Print header
    header = f"{'Model':<40}"
    for category in categories:
        header += f"{category:<15}"
    print(header)
    print("-" * 100)
    
    # Print results for each model
    for model in all_models:
        row = f"{model:<40}"
        for category in categories:
            if category in results and model in results[category]:
                score = results[category][model]['score']
                n = results[category][model]['n']
                row += f"{score:.4f}({n:>3}){'':<4}"
            else:
                row += f"{'N/A':<15}"
        print(row)

def print_detailed_results(results: Dict[str, Dict[str, Dict[str, float]]], skipped_answers: Dict) -> None:
    """Print detailed results by category with standard errors."""
    print("\n" + "="*80)
    print("DETAILED RESULTS BY CATEGORY")
    print("="*80)
    
    for category in sorted(results.keys()):
        print(f"\n{category.upper()} CATEGORY:")
        print("-" * 60)
        
        if category in results:
            for model in sorted(results[category].keys()):
                data = results[category][model]
                se_str = f"{data['se']:.4f}" if data['se'] is not None else "N/A"
                print(f"  {model:<35}: Score = {data['score']:.4f}, SE = {se_str}, n = {data['n']}")
        
        # Print skipped answers for this category
        if category in skipped_answers:
            total_skipped = sum(len(skipped_list) for skipped_list in skipped_answers[category].values())
            if total_skipped > 0:
                print(f"\n  Skipped answers in {category}: {total_skipped} total")
                for model, skipped_list in skipped_answers[category].items():
                    if skipped_list:
                        print(f"    {model}: {len(skipped_list)} skipped")

if __name__ == "__main__":
    # Configuration
    resolutions_file = 'data_metaculus/aibq4_resolutions.csv'
    categories_file = 'data_metaculus/metaculus_data_aibq4_categories_RT.csv' # or metaculus_data_aibq3_categories.csv

    # List of outcomes files to process
    outcomes_files = [
        'data/aibq3_outcomes_direct_gpt-4.1-2025-04-14.csv',
        'data/aibq3_outcomes_direct_gpt-4o-2024-08-06.csv',
        'data/aibq3_outcomes_direct_gpt-4o-mini-2024-07-18.csv',
        'data/aibq3_outcomes_direct_o3-2025-04-16.csv',
        'data/aibq3_outcomes_direct_o4-mini-2025-04-16.csv',
        'data/aibq3_outcomes_direct_o3-pro-2025-06-10.csv',
        'data/aibq3_outcomes_direct_claude-3-5-haiku-20241022.csv',
        'data/aibq3_outcomes_direct_claude-3-6-sonnet.csv',
        'data/aibq3_outcomes_direct_claude-3-5-sonnet-20240620.csv',
        'data/aibq3_outcomes_direct_deepseek-chat.csv',
        'data/aibq3_outcomes_direct_deepseek-reasoner.csv',
        'data/aibq3_outcomes_direct_qwen3-32b-04-28.csv',
        'data/aibq3_outcomes_direct_qwen3-235b-a22b-04-28.csv',
    ]
    
    print(f"Processing {len(outcomes_files)} outcome files...")
    results, skipped_answers = calculate_brier_scores_by_category_multi(resolutions_file, outcomes_files, categories_file)
    
    # Print all results
    print_comparison_table(results)
    print_detailed_results(results, skipped_answers)
