import json
import re
import csv
import os
import sys
import argparse
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)

def extract_probabilities(text):
    # Handle None input
    if text is None:
        logging.info("Received null/None input, returning default values")
        return None, None, None
    
    # Find the prediction line
    prediction_match = re.search(r'Between ([\d.]+)\s*(?:%|percents?) and ([\d.]+)\s*(?:%|percents?), (?:but |with )([\d.]+)\s*(?:%|percents?) being the most likely\.', text)
    if prediction_match:
        min_prob, max_prob, final_prob = map(float, prediction_match.groups())
        logging.info(f"Extracted probabilities: Min: {min_prob}%, Max: {max_prob}%, Final: {final_prob}%")
        return min_prob, max_prob, final_prob
    
    # If the above pattern doesn't match, try to find all percentages
    probabilities = re.findall(r'(\d+(?:\.\d{1,2})?)%', text)
    if probabilities:
        probabilities = [float(p) for p in probabilities]
        if len(probabilities) >= 3:
            min_prob, max_prob, final_prob = probabilities[-3:]
            logging.info(f"Extracted probabilities: Min: {min_prob}%, Max: {max_prob}%, Final: {final_prob}%")
            return min_prob, max_prob, final_prob
    
    logging.warning("Unable to extract probabilities.")
    return None, None, None

def is_jsonl_file(file_path):
    """Check if file is JSONL format based on extension"""
    return Path(file_path).suffix.lower() == '.jsonl'

def parse_custom_id(custom_id):
    """Parse custom_id like 'q30200_run0' to extract question_id and run number"""
    match = re.match(r'q(\d+)_run(\d+)', custom_id)
    if match:
        question_id = int(match.group(1))
        run_number = int(match.group(2))
        return question_id, run_number
    else:
        logging.warning(f"Could not parse custom_id: {custom_id}")
        return None, None

def extract_model_name_from_filename(json_file):
    """Extract model name from filename pattern like 'aibq4_predictions_direct_claude-3-5-sonnet-20240620.json'"""
    filename = Path(json_file).stem
    # Split by underscores and find the model part after 'direct'
    parts = filename.split('_')
    try:
        direct_index = parts.index('direct')
        if direct_index + 1 < len(parts):
            # Join all parts after 'direct' to handle multi-part model names
            model_name = '_'.join(parts[direct_index + 1:])
            return model_name
    except ValueError:
        pass
    
    # Fallback: try to extract from common patterns
    if 'claude' in filename:
        # Extract claude variant
        claude_match = re.search(r'claude[^_]*(?:_[^_]*)*', filename)
        if claude_match:
            return claude_match.group(0)
    
    logging.warning(f"Could not extract model name from {filename}, using 'model'")
    return 'model'

def process_json_data(json_file, model_name=None):
    """Process JSON data and extract probabilities using dynamic model name"""
    with open(json_file, 'r', encoding='utf-8') as file:
        data = json.load(file)

    if model_name is None:
        model_name = extract_model_name_from_filename(json_file)
    
    logging.info(f"Using model name: {model_name}")
    
    results = {}
    for item in data:
        question_id = item['question_id']
        results[question_id] = {}
        
        for i in range(5):
            reasoning_key = f'{model_name}_reasoning{i}'
            
            if reasoning_key in item:
                results[question_id][f'{model_name}{i}'] = extract_probabilities(item[reasoning_key])
            else:
                logging.debug(f"Key '{reasoning_key}' not found for question {question_id}")

    return results, model_name

def process_jsonl_data(jsonl_file, model_name=None):
    """Process JSONL data (o3-pro format) and extract probabilities"""
    if model_name is None:
        model_name = extract_model_name_from_filename(jsonl_file)
    
    logging.info(f"Using model name: {model_name}")
    
    results = {}
    
    with open(jsonl_file, 'r', encoding='utf-8') as file:
        for line_num, line in enumerate(file, 1):
            try:
                item = json.loads(line.strip())
                
                # Parse custom_id to get question_id and run_number
                custom_id = item.get('custom_id')
                if not custom_id:
                    logging.warning(f"Line {line_num}: No custom_id found")
                    continue
                
                question_id, run_number = parse_custom_id(custom_id)
                if question_id is None or run_number is None:
                    logging.warning(f"Line {line_num}: Could not parse custom_id {custom_id}")
                    continue
                
                # Extract text from nested structure
                try:
                    response_body = item['response']['body']
                    output_array = response_body['output']
                    # Look for the message output (type="message")
                    text_content = None
                    for output_item in output_array:
                        if output_item.get('type') == 'message':
                            content_array = output_item.get('content', [])
                            for content_item in content_array:
                                if content_item.get('type') == 'output_text':
                                    text_content = content_item.get('text')
                                    break
                            break
                    
                    if text_content is None:
                        logging.warning(f"Line {line_num}: No text content found for {custom_id}")
                        continue
                    
                except (KeyError, TypeError) as e:
                    logging.warning(f"Line {line_num}: Error extracting text from {custom_id}: {e}")
                    continue
                
                # Initialize question_id in results if not seen before
                if question_id not in results:
                    results[question_id] = {}
                
                # Extract probabilities and store with model_name + run_number key
                run_key = f'{model_name}{run_number}'
                probabilities = extract_probabilities(text_content)
                results[question_id][run_key] = probabilities
                
            except json.JSONDecodeError as e:
                logging.warning(f"Line {line_num}: Invalid JSON: {e}")
                continue
            except Exception as e:
                logging.warning(f"Line {line_num}: Unexpected error: {e}")
                continue
    
    return results, model_name

def generate_output_filename(input_file, model_name):
    """Generate output CSV filename based on input JSON filename"""
    input_path = Path(input_file)
    stem = input_path.stem
    
    # Replace 'predictions_direct' with 'outcomes_direct' and keep the model name
    if 'predictions_direct' in stem:
        output_stem = stem.replace('predictions_direct', 'outcomes_direct')
    else:
        # Fallback: append outcomes to the base name
        output_stem = stem + '_outcomes'
    
    return f"data/{output_stem}.csv"

def write_to_csv(results, model_name, filename=None):
    """Write results to CSV with dynamic model name and filename"""
    if filename is None:
        filename = f"outcomes_direct_{model_name.replace('-', '_')}.csv"
    
    file_exists = os.path.isfile(filename)
    with open(filename, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        
        if not file_exists:
            headers = ['question_id'] + [f'{model_name}{idx}_{metric}' 
                                       for idx in range(5) 
                                       for metric in ['min', 'max', 'final']]
            writer.writerow(headers)
        
        for question_id, probabilities in results.items():
            row = [question_id]
            for i in range(5):
                key = f'{model_name}{i}'
                probs = probabilities.get(key, (None))
                row.extend(probs)
            writer.writerow(row)

    logging.info(f"Results written to {filename}")

def main():
    parser = argparse.ArgumentParser(
        description="Extract probabilities from direct prediction JSON files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python extract_probabilities.py data/aibq4_predictions_direct_claude-3-5-sonnet-20240620.json
  python extract_probabilities.py data/aibq3_predictions_direct_claude-3-5-haiku-20241022.json
  python extract_probabilities.py input.json -o custom_output.csv
        """
    )
    
    parser.add_argument('input_file', 
                       help='Input JSON file with direct predictions')
    parser.add_argument('-o', '--output', 
                       help='Output CSV filename (auto-generated if not specified)')
    parser.add_argument('--model-name', 
                       help='Override model name (auto-extracted from filename if not specified)')
    parser.add_argument('-v', '--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Check if input file exists
    if not os.path.exists(args.input_file):
        logging.error(f"Input file '{args.input_file}' not found.")
        sys.exit(1)
    
    try:
        # Determine file format and process accordingly
        if is_jsonl_file(args.input_file):
            logging.info("Detected JSONL format (o3-pro style)")
            results, model_name = process_jsonl_data(args.input_file, args.model_name)
        else:
            logging.info("Detected JSON format (standard style)")
            results, model_name = process_json_data(args.input_file, args.model_name)
        
        # Generate output filename if not provided
        output_file = args.output
        if output_file is None:
            output_file = generate_output_filename(args.input_file, model_name)
        
        # Write results to CSV
        write_to_csv(results, model_name, output_file)
        
        # Print summary
        total_questions = len(results)
        total_extractions = sum(1 for q_data in results.values() 
                              for val in q_data.values() if val is not None and val != (None))
        logging.info(f"Processed {total_questions} questions, extracted {total_extractions} probability sets")
        
    except Exception as e:
        logging.error(f"Error processing file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()