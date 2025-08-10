"""
Experimental Data Template for CSA Cement Slump and Penetration Resistance Analysis
Author: Research Team
Date: August 2025
"""

import pandas as pd
import numpy as np

# Time points for measurements (minutes)
TIME_POINTS = [0, 20, 40, 60, 80, 100, 120]

# Template experimental data structure
# Please replace these placeholder values with your actual experimental data

# CSA/TSW (Treated Sewage Water) experimental data
CSA_TSW_DATA = {
    'time_minutes': TIME_POINTS,
    # Slump values in mm - replace with your actual data
    'slump_mm': [
        180,  # 0 min - initial slump (typical value)
        150,  # 20 min
        120,  # 40 min
        90,   # 60 min
        65,   # 80 min
        45,   # 100 min
        25    # 120 min
    ],
    # Penetration resistance in kg/cm² - replace with your actual data
    'penetration_resistance_kg_cm2': [
        0,    # 0 min - initial (no resistance)
        50,   # 20 min
        120,  # 40 min
        200,  # 60 min
        280,  # 80 min
        340,  # 100 min
        380   # 120 min (approaching final set at 350+ kg/cm²)
    ],
    'mixture_type': ['CSA/TSW'] * len(TIME_POINTS)
}

# CSA/FTW (Fresh Tap Water) experimental data
CSA_FTW_DATA = {
    'time_minutes': TIME_POINTS,
    # Slump values in mm - replace with your actual data
    'slump_mm': [
        180,  # 0 min - initial slump (same starting point)
        160,  # 20 min (slower slump loss than TSW)
        140,  # 40 min
        115,  # 60 min
        90,   # 80 min
        70,   # 100 min
        50    # 120 min
    ],
    # Penetration resistance in kg/cm² - replace with your actual data
    'penetration_resistance_kg_cm2': [
        0,    # 0 min - initial
        40,   # 20 min (slower setting than TSW)
        100,  # 40 min
        170,  # 60 min
        240,  # 80 min
        300,  # 100 min
        350   # 120 min (final set)
    ],
    'mixture_type': ['CSA/FTW'] * len(TIME_POINTS)
}


def create_experimental_dataframe():
    """
    Create a combined DataFrame with both CSA/TSW and CSA/FTW data

    Returns:
        pd.DataFrame: Combined experimental data
    """
    # Create individual DataFrames
    df_tsw = pd.DataFrame(CSA_TSW_DATA)
    df_ftw = pd.DataFrame(CSA_FTW_DATA)

    # Combine both datasets
    df_combined = pd.concat([df_tsw, df_ftw], ignore_index=True)

    # Add additional calculated features
    df_combined['slump_loss_rate'] = df_combined.groupby('mixture_type')[
        'slump_mm'].pct_change()
    df_combined['resistance_gain_rate'] = df_combined.groupby(
        'mixture_type')['penetration_resistance_kg_cm2'].pct_change()

    # Calculate normalized values (0-1 scale)
    for mixture in df_combined['mixture_type'].unique():
        mask = df_combined['mixture_type'] == mixture
        initial_slump = df_combined.loc[mask, 'slump_mm'].iloc[0]
        max_resistance = df_combined.loc[mask,
                                         'penetration_resistance_kg_cm2'].max()

        df_combined.loc[mask, 'slump_normalized'] = df_combined.loc[mask,
                                                                    'slump_mm'] / initial_slump
        df_combined.loc[mask, 'resistance_normalized'] = df_combined.loc[mask,
                                                                         'penetration_resistance_kg_cm2'] / max_resistance

    return df_combined


def get_mixture_data(df, mixture_type):
    """
    Extract data for a specific mixture type

    Args:
        df (pd.DataFrame): Combined experimental data
        mixture_type (str): 'CSA/TSW' or 'CSA/FTW'

    Returns:
        pd.DataFrame: Filtered data for the specified mixture
    """
    return df[df['mixture_type'] == mixture_type].copy()


def print_data_summary(df):
    """
    Print a summary of the experimental data

    Args:
        df (pd.DataFrame): Experimental data
    """
    print("=" * 60)
    print("EXPERIMENTAL DATA SUMMARY")
    print("=" * 60)
    print(f"Total data points: {len(df)}")
    print(f"Mixture types: {df['mixture_type'].unique()}")
    print(
        f"Time range: {df['time_minutes'].min()} - {df['time_minutes'].max()} minutes")
    print(f"Slump range: {df['slump_mm'].min()} - {df['slump_mm'].max()} mm")
    print(
        f"Penetration resistance range: {df['penetration_resistance_kg_cm2'].min()} - {df['penetration_resistance_kg_cm2'].max()} kg/cm²")
    print("\nData by mixture type:")
    print(df.groupby('mixture_type').agg({
        'slump_mm': ['min', 'max', 'mean'],
        'penetration_resistance_kg_cm2': ['min', 'max', 'mean']
    }).round(2))


# Instructions for updating data
INSTRUCTIONS = """
TO UPDATE WITH YOUR ACTUAL EXPERIMENTAL DATA:

1. Replace the values in CSA_TSW_DATA['slump_mm'] with your TSW slump measurements
2. Replace the values in CSA_TSW_DATA['penetration_resistance_kg_cm2'] with your TSW resistance measurements
3. Replace the values in CSA_FTW_DATA['slump_mm'] with your FTW slump measurements  
4. Replace the values in CSA_FTW_DATA['penetration_resistance_kg_cm2'] with your FTW resistance measurements

The current values are placeholders based on typical CSA cement behavior patterns
described in your research paper.

Time points: 0, 20, 40, 60, 80, 100, 120 minutes
Expected trends:
- Slump: Decreasing over time (workability loss)
- Penetration resistance: Increasing over time (setting progression)
- TSW should show faster slump loss and resistance gain than FTW
"""

if __name__ == "__main__":
    print(INSTRUCTIONS)

    # Create and display sample data
    df = create_experimental_dataframe()
    print_data_summary(df)

    print("\nSample data (first 10 rows):")
    print(df.head(10))
