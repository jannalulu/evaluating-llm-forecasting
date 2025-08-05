import pandas as pd
import json
from typing import List

def match_aibq3_proportions(aibq3_categories_file: str = 'metaculus_data_aibq3_categories.csv',
                           aibq3_resolution_file: str = 'metaculus_data_aibq3_wd.json',
                           aibq4_categories_file: str = 'metaculus_data_aibq4_categories_RT.csv',
                           aibq4_resolution_file: str = 'metaculus_data_aibq4_wd_RT.json',
                           n: int = 137,
                           output_file: str = 'metaculus_data_aibq4_subset_RT.csv') -> None:
    """
    Select questions from aibq4 data that match the category and resolution proportions from aibq3 data.
    
    Args:
        aibq3_categories_file (str): Path to aibq3 categories CSV file
        aibq3_resolution_file (str): Path to aibq3 resolution JSON file
        aibq4_categories_file (str): Path to aibq4 categories CSV file
        aibq4_resolution_file (str): Path to aibq4 resolution JSON file
        n (int): Total number of questions to select
        output_file (str): Path to output CSV file
    """
    
    # Read aibq3 data to determine target proportions
    aibq3_categories = pd.read_csv(aibq3_categories_file)
    
    with open(aibq3_resolution_file, 'r') as f:
        aibq3_resolution_data = json.load(f)
    
    # Create resolution mapping for aibq3
    aibq3_resolution_map = {}
    for question in aibq3_resolution_data:
        question_id = question['id']
        resolution = question.get('resolution', None)
        aibq3_resolution_map[question_id] = resolution
    
    # Add resolution to aibq3 categories
    aibq3_categories['resolution'] = aibq3_categories['question_id'].map(aibq3_resolution_map)
    
    # Filter to only binary resolutions
    aibq3_binary = aibq3_categories[aibq3_categories['resolution'].isin(['yes', 'no'])].copy()
    
    if len(aibq3_binary) == 0:
        print("Error: No binary questions found in aibq3 data")
        return
    
    # Calculate target joint distribution from aibq3
    target_joint_dist = aibq3_binary.groupby(['category', 'resolution']).size() / len(aibq3_binary)
    print("Target distribution from aibq3 (category, resolution):")
    print(target_joint_dist)
    
    # Read aibq4 data (source for sampling)
    aibq4_categories = pd.read_csv(aibq4_categories_file)
    
    with open(aibq4_resolution_file, 'r', encoding='utf-8') as f:
        aibq4_resolution_data = json.load(f)
    
    # Create resolution mapping for aibq4
    aibq4_resolution_map = {}
    for question in aibq4_resolution_data:
        question_id = question['id']
        resolution = question.get('resolution', None)
        aibq4_resolution_map[question_id] = resolution
    
    # Add resolution to aibq4 categories
    aibq4_categories['resolution'] = aibq4_categories['question_id'].map(aibq4_resolution_map)
    
    # Filter to only binary resolutions
    aibq4_binary = aibq4_categories[aibq4_categories['resolution'].isin(['yes', 'no'])].copy()
    
    if len(aibq4_binary) == 0:
        print("Error: No binary questions found in aibq4 data")
        return
    
    print(f"\nAvailable aibq4 questions: {len(aibq4_binary)}")
    print("Available distribution in aibq4 (category, resolution):")
    aibq4_joint_dist = aibq4_binary.groupby(['category', 'resolution']).size() / len(aibq4_binary)
    print(aibq4_joint_dist)
    
    # Calculate number of samples needed per category-resolution combination
    samples_per_group = (target_joint_dist * n).round().astype(int)
    
    # Adjust if rounding causes total to not equal n
    total_samples = samples_per_group.sum()
    if total_samples != n:
        # Add or subtract the difference from the largest group
        largest_group = target_joint_dist.idxmax()
        samples_per_group[largest_group] += (n - total_samples)
    
    print(f"\nTarget samples per group:")
    print(samples_per_group)
    
    # Perform stratified sampling from aibq4 data
    selected_questions = []
    for (category, resolution), num_samples in samples_per_group.items():
        if num_samples == 0:
            continue
            
        group_questions = aibq4_binary[(aibq4_binary['category'] == category) & 
                                      (aibq4_binary['resolution'] == resolution)]
        
        if len(group_questions) == 0:
            print(f"Warning: No questions available in aibq4 for category {category} with resolution {resolution}")
            continue
        elif len(group_questions) < num_samples:
            print(f"Warning: Not enough questions in aibq4 for category {category} with resolution {resolution}. Need {num_samples}, have {len(group_questions)}. Using all available.")
            selected = group_questions
        else:
            selected = group_questions.sample(n=num_samples, random_state=42)
        selected_questions.append(selected)
    
    if not selected_questions:
        print("Error: No questions could be selected")
        return
    
    # Combine all selected questions
    result_df = pd.concat(selected_questions, ignore_index=True)
    
    # Save to output file
    result_df.to_csv(output_file, index=False)
    
    print(f"\nSelected {len(result_df)} questions from aibq4 data")
    print("\nActual category distribution in sample:")
    print(result_df['category'].value_counts(normalize=True))
    
    print("\nActual resolution distribution in sample:")
    print(result_df['resolution'].value_counts(normalize=True))
    
    print("\nActual joint distribution in sample:")
    actual_joint = result_df.groupby(['category']).size() / len(result_df)
    print(actual_joint)
    
    print(f"\nOutput saved to: {output_file}")

if __name__ == "__main__":
    match_aibq3_proportions()