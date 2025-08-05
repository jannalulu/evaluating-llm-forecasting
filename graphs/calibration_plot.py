import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob
import seaborn as sns
import os

def extract_model_name(filename):
    """Extract clean model name from filename."""
    basename = os.path.basename(filename)
    model_name = basename.replace('aibq3_outcomes_narrative_', '').replace('.csv', '')
    # model_name = basename.replace('aibq3_outcomes_direct_', '').replace('.csv', '')
    return model_name

def plot_direct_model_calibration(outcomes_file, resolutions_df, bins, bin_centers, color, label):
    """Plot calibration for direct outcome models."""
    df = pd.read_csv(outcomes_file)

    # final_cols = [col for col in df.columns if col.endswith('_final')]
    # df[final_cols] =df[final_cols].fillna(50)

    merged_df = df.merge(resolutions_df, on='question_id')
    
    all_probs = []
    all_outcomes = []
    
    # Find all final prediction columns
    final_cols = [col for col in df.columns if col.endswith('_prob')]
    # final_cols = [col for col in df.columns if col.endswith('_final')]
    
    for _, row in merged_df.iterrows():
        outcome = row['resolution']
        for col in final_cols:
            if not pd.isna(row[col]):
                prob = float(row[col]) / 100  # Convert to probability
                all_probs.append(prob)
                all_outcomes.append(outcome)
    
    if len(all_probs) == 0:
        return
    
    # Calculate calibration
    bin_indices = np.digitize(all_probs, bins) - 1
    observed_freqs = []
    
    for i in range(len(bins) - 1):
        mask = bin_indices == i
        if np.any(mask):
            freq = np.mean(np.array(all_outcomes)[mask])
            observed_freqs.append(freq)
        else:
            observed_freqs.append(np.nan)
    
    # Filter out NaN values for plotting
    valid_indices = ~np.isnan(observed_freqs)
    if np.any(valid_indices):
        plt.plot(bin_centers[valid_indices], np.array(observed_freqs)[valid_indices], 
                'o-', color=color, label=label, alpha=0.8)

def create_calibration_plot():
    # Read resolutions
    resolutions_df = pd.read_csv('./aibq3_resolutions.csv')
    
    # Find all direct outcome files
    direct_outcome_files = glob.glob('./aibq3_outcomes_narrative_*.csv')
    # direct_outcome_files = glob.glob('./aibq3_outcomes_direct_*.csv')
    direct_outcome_files.sort()
    
    # Create bins for predictions (10% wide)
    bins = np.arange(0, 105, 10) / 100  # Convert to probabilities
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    plt.figure(figsize=(7, 7))
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.7, linewidth=2, label='Perfect calibration')
    
    # Get colors from seaborn palette
    colors = sns.color_palette('tab10', 10) + sns.color_palette('bright', len(direct_outcome_files) - 10)
    
    # Plot each direct model
    for i, outcome_file in enumerate(direct_outcome_files):
        model_name = extract_model_name(outcome_file)
        plot_direct_model_calibration(outcome_file, resolutions_df, bins, bin_centers, 
                                    colors[i], model_name)
    
    plt.xlabel('Predicted Probability', fontsize=12)
    plt.ylabel('Observed Frequency', fontsize=12)
    plt.legend(loc='upper left', fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Set axis limits
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    # Save plot
    plt.tight_layout()
    plt.savefig('graphs/calibration_plot_narrative.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    create_calibration_plot()
