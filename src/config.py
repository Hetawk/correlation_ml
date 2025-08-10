"""
Configuration File for CSA Cement Analysis
Easy data input - just update the values below with your experimental data
"""

import os
from pathlib import Path

# Base paths configuration
PROJECT_ROOT = Path(__file__).parent.parent  # Go up one level from src/
OUTPUT_BASE = PROJECT_ROOT / "output"

# Output directory structure (created on-demand)
PATHS = {
    "output": {
        "base": OUTPUT_BASE,
        "figures": OUTPUT_BASE / "figures",
        "data": OUTPUT_BASE / "data",
        "models": OUTPUT_BASE / "models",
        "reports": OUTPUT_BASE / "reports"
    },
    "figures": {
        "base": OUTPUT_BASE / "figures",
        "correlations": OUTPUT_BASE / "figures" / "correlations",
        "ml_predictions": OUTPUT_BASE / "figures" / "ml_predictions",
        "time_series": OUTPUT_BASE / "figures" / "time_series"
    },
    "data": {
        "base": OUTPUT_BASE / "data",
        "raw": OUTPUT_BASE / "data" / "raw",
        "processed": OUTPUT_BASE / "data" / "processed",
        "results": OUTPUT_BASE / "data" / "results"
    }
}


def ensure_dir(path):
    """Create directory if it doesn't exist (on-demand creation)"""
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def get_output_path(category, subcategory=None, filename=None):
    """
    Get output path with on-demand directory creation

    Args:
        category: Main category (e.g., 'figures', 'data', 'models')
        subcategory: Subcategory (e.g., 'correlations', 'ml_predictions')
        filename: Optional filename to append

    Returns:
        Path object with directory created on-demand
    """
    if subcategory:
        base_path = PATHS[category][subcategory]
    else:
        base_path = PATHS[category]["base"]

    # Create directory on-demand
    ensure_dir(base_path)

    if filename:
        return base_path / filename
    return base_path


# Time points (minutes) - update if you have different intervals
TIME_POINTS = [0, 20, 40, 60, 80, 100, 120]

# CSA/TSW (Treated Sewage Water) Experimental Data
# Replace these values with your actual measurements
CSA_TSW = {
    "slump_mm": [
        180,  # 0 min - replace with your value
        150,  # 20 min - replace with your value
        120,  # 40 min - replace with your value
        90,   # 60 min - replace with your value
        65,   # 80 min - replace with your value
        45,   # 100 min - replace with your value
        25    # 120 min - replace with your value
    ],
    "resistance_kg_cm2": [
        0,    # 0 min - replace with your value
        50,   # 20 min - replace with your value
        120,  # 40 min - replace with your value
        200,  # 60 min - replace with your value
        280,  # 80 min - replace with your value
        340,  # 100 min - replace with your value
        380   # 120 min - replace with your value
    ]
}

# CSA/FTW (Fresh Tap Water) Experimental Data
# Replace these values with your actual measurements
CSA_FTW = {
    "slump_mm": [
        180,  # 0 min - replace with your value
        160,  # 20 min - replace with your value
        140,  # 40 min - replace with your value
        115,  # 60 min - replace with your value
        90,   # 80 min - replace with your value
        70,   # 100 min - replace with your value
        50    # 120 min - replace with your value
    ],
    "resistance_kg_cm2": [
        0,    # 0 min - replace with your value
        40,   # 20 min - replace with your value
        100,  # 40 min - replace with your value
        170,  # 60 min - replace with your value
        240,  # 80 min - replace with your value
        300,  # 100 min - replace with your value
        350   # 120 min - replace with your value
    ]
}

# Analysis settings
ANALYSIS_CONFIG = {
    "test_size": 0.3,           # Fraction of data for testing (0.3 = 30%)
    "random_state": 42,         # For reproducible results
    "polynomial_degree": 2,     # Degree for polynomial features
    "ridge_alpha": 1.0,         # Ridge regression regularization
    "forest_n_estimators": 50,  # Number of trees in Random Forest
    "figure_dpi": 300,         # Image quality for saved plots
}

# Instructions for updating your data
INSTRUCTIONS = """
TO UPDATE WITH YOUR EXPERIMENTAL DATA:

1. Replace values in CSA_TSW["slump_mm"] with your TSW slump measurements
2. Replace values in CSA_TSW["resistance_kg_cm2"] with your TSW resistance measurements  
3. Replace values in CSA_FTW["slump_mm"] with your FTW slump measurements
4. Replace values in CSA_FTW["resistance_kg_cm2"] with your FTW resistance measurements
5. Update TIME_POINTS if you have different measurement intervals
6. Run 'python main_runner.py' to execute the analysis

Expected data format:
- Slump: Values should decrease over time (workability loss)
- Resistance: Values should increase over time (setting progression)
- TSW typically shows faster changes than FTW
"""


def validate_data():
    """Simple validation of data lengths"""
    errors = []

    if len(CSA_TSW["slump_mm"]) != len(TIME_POINTS):
        errors.append("CSA_TSW slump data length doesn't match time points")

    if len(CSA_TSW["resistance_kg_cm2"]) != len(TIME_POINTS):
        errors.append(
            "CSA_TSW resistance data length doesn't match time points")

    if len(CSA_FTW["slump_mm"]) != len(TIME_POINTS):
        errors.append("CSA_FTW slump data length doesn't match time points")

    if len(CSA_FTW["resistance_kg_cm2"]) != len(TIME_POINTS):
        errors.append(
            "CSA_FTW resistance data length doesn't match time points")

    if errors:
        print("DATA VALIDATION ERRORS:")
        for error in errors:
            print(f"- {error}")
        return False
    else:
        print("Data validation passed ✓")
        return True


def print_data_preview():
    """Print a preview of the current data"""
    print("\nDATA PREVIEW:")
    print("-" * 50)
    print("Time points:", TIME_POINTS)
    print("\nCSA/TSW:")
    print("  Slump (mm):", CSA_TSW["slump_mm"])
    print("  Resistance (kg/cm²):", CSA_TSW["resistance_kg_cm2"])
    print("\nCSA/FTW:")
    print("  Slump (mm):", CSA_FTW["slump_mm"])
    print("  Resistance (kg/cm²):", CSA_FTW["resistance_kg_cm2"])


if __name__ == "__main__":
    print(INSTRUCTIONS)
    print_data_preview()
    validate_data()
