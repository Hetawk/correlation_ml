# CSA Cement ML Correlation Analysis

![Preview of correlation_ml](docs/preview.webp)

A modular Python system for analyzing slump and penetration resistance in CSA cement mixtures using machine learning.

## Quick Start

1. **Test the setup:**

   ```bash
   python tests/test_setup.py
   ```

2. **Update your data in `src/config.py`:**

   - Replace sample values with your experimental measurements
   - Update time points if needed

3. **Run the analysis:**
   ```bash
   python main_runner.py
   ```

## Files Overview

| File              | Purpose         | Key Features                             |
| ----------------- | --------------- | ---------------------------------------- |
| `config.py`       | Data input      | Easy place to update experimental values |
| `data_handler.py` | Data processing | Load, clean, feature engineering         |
| `plotter.py`      | Visualizations  | Time series, correlations, heatmaps      |
| `ml_models.py`    | ML models       | Linear, Ridge, Random Forest             |
| `main_runner.py`  | Main pipeline   | Runs complete analysis                   |
| `test_setup.py`   | System test     | Verify everything works                  |

## Data Structure Expected

**Time Points:** 0, 20, 40, 60, 80, 100, 120 minutes (customizable)

**For each mixture (CSA/TSW and CSA/FTW):**

- Slump measurements (mm) - should decrease over time
- Penetration resistance (kg/cm²) - should increase over time

## Output Files Generated

### Visualizations (saved in `fig/` directory):

- `time_series.png` - Slump and resistance vs time
- `correlation.png` - Slump vs resistance scatter plot
- `normalized.png` - Normalized properties comparison
- `rates.png` - Rate of change analysis
- `heatmap.png` - Correlation matrix

### ML Results:

- `ml_pred_slump.png` - ML predictions for slump
- `ml_pred_resist.png` - ML predictions for resistance
- `results.xlsx` - Complete results in Excel format

## Modules Usage

### Data Handler

```python
from data_handler import DataHandler

dh = DataHandler()
df = dh.create_sample_data()  # Replace with your data loader
df = dh.add_features()        # Add calculated features
dh.summary()                  # Print data summary
```

### Plotter

```python
from plotter import Plotter

plotter = Plotter()
plotter.plot_time_series(df)   # Time series plots
plotter.plot_correlation(df)   # Correlation analysis
plotter.plot_heatmap(df)       # Correlation matrix
```

### ML Models

```python
from ml_models import MLModels

ml = MLModels()
ml.train_models(df, 'slump')         # Train for slump
ml.print_results('slump')            # Show performance
predictions = ml.predict_new(df, 'slump')  # Future predictions
```

## Customization

### Add New Models

Edit `ml_models.py` and add to the `models` dictionary:

```python
models = {
    'Linear': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Forest': RandomForestRegressor(),
    'YourModel': YourModelClass()  # Add here
}
```

### Change Time Range

Update `TIME_POINTS` in `config.py`:

```python
TIME_POINTS = [0, 15, 30, 45, 60, 90, 120]  # Your intervals
```

### Add Features

Edit `data_handler.py` in the `add_features()` method:

```python
def add_features(self):
    # Existing features...

    # Add your custom features
    self.df['your_feature'] = your_calculation
    return self.df
```

## Expected Results

### Based on your research findings:

**CSA/TSW (Treated Sewage Water):**

- Faster slump loss (23% within 40 min)
- Faster setting (17% faster final set)
- Higher early strength, lower ultimate strength

**CSA/FTW (Fresh Tap Water):**

- Slower slump loss
- Slower, more consistent setting
- Better long-term strength development

### ML Model Performance:

- **Linear Regression:** Good baseline
- **Ridge Regression:** Handles overfitting
- **Random Forest:** Captures non-linear relationships

## Troubleshooting

### Import Errors

If you get import errors, install packages:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Data Validation Errors

Run `python config.py` to check your data format.

### No Visualizations

Check that the `fig/` directory exists and you have write permissions.

## Research Context

This analysis supports the findings from your CSA cement research:

1. **Workability:** TSW accelerates fluidity loss due to ionic content
2. **Setting:** TSW catalyzes hydration stages differently than FTW
3. **Strength:** Different trajectories between early and ultimate strength
4. **Statistical Significance:** p < 0.05 for workability differences

## Next Steps

1. Replace sample data with your actual experimental values
2. Run analysis and compare ML predictions with expected trends
3. Use results to validate or refine your research conclusions
4. Export data and visualizations for your research paper

## Project Structure

```
proj_2/
├── main_runner.py          # Main analysis pipeline (run this!)
├── README.md              # This documentation
├── src/                   # Source code modules
│   ├── __init__.py
│   ├── config.py         # Data input configuration
│   ├── data_handler.py   # Data processing module
│   ├── plotter.py        # Visualization module
│   ├── ml_models.py      # Machine learning module
│   ├── experimental_data.py      # Legacy data structure
│   └── ml_correlation_analysis.py # Legacy analysis
├── tests/                # Test files
│   └── test_setup.py     # System testing
├── fig/                  # Output visualizations
└── results.xlsx          # Analysis results (generated)
```
