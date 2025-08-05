import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import seaborn as sns
from sklearn.linear_model import LinearRegression

# Read the data
df = pd.read_csv('graphs/releasedates.csv')

# Convert Release Date to datetime 
df['Release Date'] = pd.to_datetime(df['Release Date'])

# Separate Superforecasters and crowd from other models
superforecasters = df[df['Model'] == 'Superforecasters'].copy()
crowd = df[(df['Model'] == 'crowd (Halawi)') | (df['Model'] == 'crowd (Karger)')].copy()
df_models = df.dropna(subset=['Brier score', 'Release Date'])

# Sort by release date
df_models = df_models.sort_values('Release Date')

# Create the plot
plt.figure(figsize=(7, 7))

# Plot individual model points with labels
for i, row in df_models.iterrows():
    plt.scatter(row['Release Date'], row['Brier score'], 
               s=100, alpha=0.7)
    # Add label next to each point
    plt.annotate(row['Model'],
                (row['Release Date'], row['Brier score']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=12, alpha=0.8)


# Calculate and plot line of best fit
x_numeric = np.array([(date - df_models['Release Date'].min()).days for date in df_models['Release Date']]).reshape(-1, 1)
y = df_models['Brier score'].values

reg = LinearRegression()
reg.fit(x_numeric, y)

# Create extended date range for prediction
start_date = pd.to_datetime('2024-05-01')
end_date = pd.to_datetime('2027-07-01')
# Extend the prediction range to match the x-axis limits
trend_start = start_date
trend_end = end_date
date_range = pd.date_range(start=trend_start, end=trend_end, freq='D')

# Convert to numeric for prediction
x_extended = np.array([(date - df_models['Release Date'].min()).days for date in date_range]).reshape(-1, 1)
y_pred = reg.predict(x_extended)

# Find where Superforecasters should be placed on the trend line
if not superforecasters.empty:
    sf_brier = superforecasters['Brier score'].iloc[0]
    # Find the date where trend line equals superforecasters' Brier score
    # y = mx + b, so x = (y - b) / m
    intercept = reg.intercept_
    slope = reg.coef_[0]
    
    # Days from min date where trend line equals sf_brier
    sf_days = (sf_brier - intercept) / slope
    sf_date = df_models['Release Date'].min() + pd.Timedelta(days=sf_days)
    
    # Plot Superforecasters point
    sf_color = sns.color_palette()[9]  # Get 10th color from seaborn palette
    plt.scatter(sf_date, sf_brier, s=120, alpha=0.9, color=sf_color, marker='o')
    plt.annotate('Superforecasters', 
                (sf_date, sf_brier),
                xytext=(-5, 5), textcoords='offset points',
                fontsize=12, alpha=0.8, ha='right')

# Plot crowd scores
if not crowd.empty:
    crowd_colors = sns.color_palette('pastel')[:2]
    
    for i, (idx, row) in enumerate(crowd.iterrows()):
        crowd_brier = row['Brier score']
        crowd_model = row['Model']
        
        # Find the date where this crowd score should be placed on the trend line
        intercept = reg.intercept_
        slope = reg.coef_[0]
        
        crowd_days = (crowd_brier - intercept) / slope
        crowd_date = df_models['Release Date'].min() + pd.Timedelta(days=crowd_days)

        # Plot crowd point
        plt.scatter(crowd_date, crowd_brier, s=120, alpha=0.9, color=crowd_colors[i], marker='o')
        plt.annotate(crowd_model, 
                    (crowd_date, crowd_brier),
                    xytext=(-7, -8), textcoords='offset points',
                    fontsize=12, alpha=0.8, ha='right')


# Plot line of best fit
plt.plot(date_range, y_pred, 
         color='gray', linestyle='--', linewidth=2)

# Customize the plot
plt.xlabel('Release Date', fontsize=12)
plt.ylabel('Brier Score', fontsize=12)

# Set x-axis limits
plt.xlim(start_date, end_date)

# Format x-axis to show year-month
plt.xticks(rotation=45)

# Add grid
plt.grid(True, alpha=0.3)

# Adjust layout to prevent label cutoff
plt.tight_layout()

# Save the plot as PNG
plt.savefig('graphs/brier_score_timeline.png', dpi=300, bbox_inches='tight')

# Show the plot
plt.show()

# Print some statistics
print(f"Number of models plotted: {len(df_models)}")
print(f"Date range: {df_models['Release Date'].min().strftime('%Y-%m-%d')} to {df_models['Release Date'].max().strftime('%Y-%m-%d')}")
print(f"Brier score range: {df_models['Brier score'].min():.4f} to {df_models['Brier score'].max():.4f}")
print(f"Trend: (slope: {reg.coef_[0]:.6f})")
if not superforecasters.empty:
    print(f"Superforecasters placed at: {sf_date.strftime('%Y-%m-%d')} with Brier score: {sf_brier:.4f}")