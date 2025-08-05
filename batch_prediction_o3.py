#!/usr/bin/env python3
"""
Batch prediction script for OpenAI o3-pro using the batch API and responses endpoint.

This script uses OpenAI's batch API to process multiple predictions efficiently,
preserving reasoning traces from the o3-pro model.

Usage:
  python batch_o3_prediction.py --mode direct --runs 5 --dataset aibq3
  python batch_o3_prediction.py --mode narrative --dataset aibq4
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Dict, List, Optional
from openai import OpenAI
from dotenv import load_dotenv

# Import prompts and utility functions
from prompts import DIRECT_PREDICTION, NARRATIVE_PREDICTION, DIRECT_PREDICTION_BASELINE
from batch_prediction import list_questions, get_news_for_question

load_dotenv()

def setup_logging(log_filename: str):
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename, mode='a', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )

def prepare_batch_requests(questions: List[Dict], mode: str, num_runs: int, news_set: str = 'aibq3') -> List[Dict]:
    """Prepare batch requests for OpenAI batch API using responses endpoint."""
    requests = []
    
    for question in questions:
        formatted_articles = get_news_for_question(question['id'], news_set)
        
        # Prepare prompt input
        prompt_input = {
            "title": question["title"],
            "background": question.get("background", ""),
            "resolution_criteria": question.get("resolution_criteria", ""),
            "fine_print": question.get("fine_print", ""),
            "today": question["open_time"]
        }
        
        if formatted_articles:
            prompt_input["formatted_articles"] = formatted_articles
        
        if mode == 'narrative':
            prompt_input["date"] = question["open_time"]
            prompt_input["scheduled_resolve_time"] = question.get("scheduled_resolve_time", "")
            prompt_template = NARRATIVE_PREDICTION
        elif mode == 'baseline':
            prompt_template = DIRECT_PREDICTION_BASELINE
        else:  # direct mode
            prompt_template = DIRECT_PREDICTION
        
        prompt = prompt_template.format(**prompt_input)
        
        # Create multiple runs for this question
        for run in range(num_runs):
            request = {
                "custom_id": f"q{question['id']}_run{run}",
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": "o3-pro-2025-06-10",
                    "input": prompt,
                    "max_output_tokens": 10000
                }
            }
            
            # Add temperature for narrative mode
            if mode == 'narrative':
                request["body"]["temperature"] = 1.0
            
            requests.append(request)
    
    return requests

def create_batch_file(requests: List[Dict], filename: str) -> str:
    """Create JSONL file for batch API."""
    with open(filename, 'w', encoding='utf-8') as f:
        for request in requests:
            f.write(json.dumps(request) + '\n')
    
    logging.info(f"Created batch file {filename} with {len(requests)} requests")
    return filename

def submit_batch(client: OpenAI, batch_file_path: str) -> str:
    """Submit batch job to OpenAI."""
    # Upload the batch file
    with open(batch_file_path, 'rb') as f:
        batch_input_file = client.files.create(
            file=f,
            purpose="batch"
        )
    
    # Create the batch job
    batch = client.batches.create(
        input_file_id=batch_input_file.id,
        endpoint="/v1/responses",
        completion_window="24h"
    )
    
    logging.info(f"Submitted batch job {batch.id}")
    return batch.id

def wait_for_batch_completion(client: OpenAI, batch_id: str, poll_interval: int = 240) -> Dict:
    """Wait for batch job to complete, polling at specified interval."""
    logging.info(f"Waiting for batch {batch_id} to complete...")
    
    while True:
        batch = client.batches.retrieve(batch_id)
        logging.info(f"Batch status: {batch.status}")
        
        if batch.status == "completed":
            return batch
        elif batch.status in ["failed", "expired", "cancelled"]:
            raise Exception(f"Batch failed with status: {batch.status}")
        
        time.sleep(poll_interval)

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Batch prediction runner for o3-pro')
    parser.add_argument('--mode', choices=['direct', 'narrative', 'baseline'], 
                       default='direct', help='Prediction mode')
    parser.add_argument('--runs', type=int, default=5, help='Number of runs per question')
    parser.add_argument('--dataset', choices=['subset', 'aibq3', 'aibq4'], 
                       default='aibq3', help='Dataset to use')
    parser.add_argument('--poll-interval', type=int, default=60, 
                       help='Polling interval in seconds')
    parser.add_argument('--output-suffix', help='Custom suffix for output files')
    
    args = parser.parse_args()
    
    # Set up logging
    log_filename = f"logs/batch_o3_prediction_{int(time.time())}.log"
    setup_logging(log_filename)
    
    # Initialize OpenAI client
    client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
    
    # Map dataset choice to file path
    dataset_paths = {
        'aibq3': 'data_metaculus/metaculus_data_aibq3_wd.json',
        'aibq4': 'data_metaculus/metaculus_data_aibq4_subset_RT.json'
    }
    
    dataset_path = dataset_paths[args.dataset]
    
    # Load questions
    questions = list_questions(dataset_path)
    logging.info(f"Loaded {len(questions)} questions from {dataset_path}")
    
    # Prepare batch requests
    requests = prepare_batch_requests(questions, args.mode, args.runs, args.dataset)
    logging.info(f"Prepared {len(requests)} batch requests")
    
    # Create batch file
    batch_filename = f"batch_o3_{args.mode}_{int(time.time())}.jsonl"
    create_batch_file(requests, batch_filename)
    
    try:
        # Submit batch
        batch_id = submit_batch(client, batch_filename)
        logging.info(f"Batch {batch_id} submitted successfully")
        
        # Wait for completion
        completed_batch = wait_for_batch_completion(client, batch_id, args.poll_interval)
        
        # Log successful completion
        logging.info(f"Batch {batch_id} completed successfully!")
        logging.info(f"Status: {completed_batch.status}")
        
        print(f"Batch processing completed successfully!")
        print(f"Batch ID: {batch_id}")
        print(f"Final status: {completed_batch.status}")
        
    except Exception as e:
        logging.error(f"Batch processing failed: {e}")
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()