#!/usr/bin/env python3
"""
Script to match question_ids from aibq4_RTnews.json to 'id' field in 
data_metaculus/metaculus_data_aibq4_wd.json and extract ALL information from 
metaculus data for matching records
"""

import json
from pathlib import Path

def match_metaculus_data():
    """
    Match question_ids and extract complete metaculus data records
    """
    # Define file paths
    rtnews_file = "aibq4_RTnews.json"
    metaculus_file = Path("data_metaculus/metaculus_data_aibq4_wd.json")
    output_file = Path("data_metaculus/metaculus_data_aibq4_wd_RT.json")
    
    # Check if input files exist
    if not Path(rtnews_file).exists():
        print(f"Error: {rtnews_file} does not exist")
        return False
    
    if not metaculus_file.exists():
        print(f"Error: {metaculus_file} does not exist")
        return False
    
    try:
        # Load RTnews data and extract question_ids
        print("Loading RTnews data...")
        with open(rtnews_file, 'r', encoding='utf-8') as f:
            rtnews_data = json.load(f)
        
        # Extract all question_ids from RTnews
        question_ids = set()
        for item in rtnews_data:
            if 'question_id' in item:
                question_ids.add(item['question_id'])
        
        print(f"Found {len(question_ids)} unique question_ids in RTnews data")
        print(f"Question ID range: {min(question_ids)} to {max(question_ids)}")
        
        # Load metaculus data
        print("Loading metaculus data...")
        with open(metaculus_file, 'r', encoding='utf-8') as f:
            metaculus_data = json.load(f)
        
        print(f"Total metaculus records: {len(metaculus_data)}")
        
        # Find matching records - preserve ALL fields from metaculus data
        matched_records = []
        matched_ids = set()
        
        for record in metaculus_data:
            if 'id' in record and record['id'] in question_ids:
                # Add the complete record with all its fields
                matched_records.append(record)
                matched_ids.add(record['id'])
        
        print(f"Found {len(matched_records)} matching records")
        
        # Show what fields are being preserved
        if matched_records:
            print(f"Fields preserved from metaculus data: {list(matched_records[0].keys())}")
        
        # Check for unmatched question_ids
        unmatched_ids = question_ids - matched_ids
        if unmatched_ids:
            print(f"Warning: {len(unmatched_ids)} question_ids from RTnews not found in metaculus data:")
            print(f"Unmatched IDs (first 10): {sorted(list(unmatched_ids))[:10]}")
        
        # Save matched records with ALL original fields
        print(f"Saving complete matched records to {output_file}...")
        
        # Ensure output directory exists
        output_file.parent.mkdir(exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(matched_records, f, indent=2, ensure_ascii=False)
        
        print(f"Successfully saved {len(matched_records)} complete records to {output_file}")
        print(f"Output file size: {output_file.stat().st_size} bytes")
        
        # Summary statistics
        print("\n=== SUMMARY ===")
        print(f"RTnews records: {len(rtnews_data)}")
        print(f"Unique question_ids in RTnews: {len(question_ids)}")
        print(f"Metaculus records: {len(metaculus_data)}")
        print(f"Matched records with complete data: {len(matched_records)}")
        print(f"Match rate: {len(matched_records)/len(question_ids)*100:.1f}%")
        
        return True
        
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    success = match_metaculus_data()
    if success:
        print("Data matching completed successfully!")
    else:
        print("Data matching failed!")