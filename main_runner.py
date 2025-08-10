"""
Main Runner for CSA Cement ML Analysis  
Simple, modular approach - run this to execute full analysis
"""

from src.config import get_output_path
from src.ml_models import MLModels
from src.plotter import Plotter
from src.data_handler import DataHandler
import pandas as pd
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


class CSAAnalyzer:
    """Main analyzer class that coordinates all modules"""

    def __init__(self):
        self.dh = DataHandler()
        self.plotter = Plotter()
        self.ml = MLModels()
        self.df = None

    def load_data(self):
        """Load and prepare data"""
        print("Loading experimental data...")
        self.df = self.dh.create_sample_data()
        self.df = self.dh.add_features()
        self.dh.summary()
        return self.df

    def visualize(self):
        """Create all visualizations"""
        print("\nCreating visualizations...")

        # Time series plots
        print("📊 Creating time series plots...")
        self.plotter.plot_time_series(self.df, "time_series.png")

        # Correlation plot
        print("📊 Creating correlation plots...")
        self.plotter.plot_correlation(self.df, "correlation.png")

        # Normalized plots
        print("📊 Creating normalized plots...")
        self.plotter.plot_normalized(self.df, "normalized.png")

        # Rate plots
        print("📊 Creating rate plots...")
        self.plotter.plot_rates(self.df, "rates.png")

        # Heatmap
        print("📊 Creating correlation heatmap...")
        self.plotter.plot_heatmap(self.df, "heatmap.png")

        print("✅ All visualizations created and saved to output/figures/")

    def run_ml_analysis(self):
        """Run ML analysis for both targets"""
        print("\nRunning ML analysis...")

        targets = ['slump', 'resist']

        for target in targets:
            print(f"\n--- Analyzing {target.upper()} ---")

            # Train models
            self.ml.train_models(self.df, target)

            # Print results
            self.ml.print_results(target)

            # Plot predictions
            print(f"📊 Creating ML prediction plots for {target}...")
            self.ml.plot_predictions(target)

            # Generate future predictions
            predictions, best_model = self.ml.predict_new(self.df, target)
            print(f"Future predictions generated using {best_model}")

    def export_results(self):
        """Export results to Excel and CSV files"""
        print("\nExporting results...")

        # Create file paths
        xlsx_path = get_output_path(
            'data', 'results', 'csa_analysis_results.xlsx')

        # Export to Excel (multi-sheet)
        with pd.ExcelWriter(xlsx_path, engine='xlsxwriter') as writer:
            # Export raw data
            self.df.to_excel(writer, sheet_name='Data', index=False)

            # Export model results
            for target in ['slump', 'resist']:
                if target in self.ml.results:
                    results_data = []
                    for model_name, metrics in self.ml.results[target].items():
                        results_data.append({
                            'Model': model_name,
                            'R2_Score': metrics['r2'],
                            'RMSE': metrics['rmse'],
                            'MAE': metrics['mae'],
                            'CV_Mean': metrics['cv_mean'],
                            'CV_Std': metrics['cv_std']
                        })

                    results_df = pd.DataFrame(results_data)
                    results_df.to_excel(
                        writer, sheet_name=f'{target}_results', index=False)

        print(f"📊 Excel results exported: {xlsx_path}")

        # Export to CSV files (separate files for each dataset)
        # 1. Raw data CSV
        data_csv_path = get_output_path('data', 'results', 'csa_raw_data.csv')
        self.df.to_csv(data_csv_path, index=False)
        print(f"📊 Raw data CSV exported: {data_csv_path}")

        # 2. Model results CSV for each target
        for target in ['slump', 'resist']:
            if target in self.ml.results:
                results_data = []
                for model_name, metrics in self.ml.results[target].items():
                    results_data.append({
                        'Model': model_name,
                        'R2_Score': metrics['r2'],
                        'RMSE': metrics['rmse'],
                        'MAE': metrics['mae'],
                        'CV_Mean': metrics['cv_mean'],
                        'CV_Std': metrics['cv_std']
                    })

                results_df = pd.DataFrame(results_data)
                csv_path = get_output_path(
                    'data', 'results', f'ml_results_{target}.csv')
                results_df.to_csv(csv_path, index=False)
                print(
                    f"📊 {target.upper()} model results CSV exported: {csv_path}")

        # 3. Combined model results CSV
        all_results = []
        for target in ['slump', 'resist']:
            if target in self.ml.results:
                for model_name, metrics in self.ml.results[target].items():
                    all_results.append({
                        'Target': target.upper(),
                        'Model': model_name,
                        'R2_Score': metrics['r2'],
                        'RMSE': metrics['rmse'],
                        'MAE': metrics['mae'],
                        'CV_Mean': metrics['cv_mean'],
                        'CV_Std': metrics['cv_std']
                    })

        if all_results:
            combined_csv_path = get_output_path(
                'data', 'results', 'ml_results_combined.csv')
            combined_df = pd.DataFrame(all_results)
            combined_df.to_csv(combined_csv_path, index=False)
            print(
                f"📊 Combined model results CSV exported: {combined_csv_path}")

    def run_full_analysis(self):
        """Run complete analysis pipeline"""
        print("CSA CEMENT ML CORRELATION ANALYSIS")
        print("=" * 50)

        # Step 1: Load data
        self.load_data()

        # Step 2: Visualizations
        self.visualize()

        # Step 3: ML analysis
        self.run_ml_analysis()

        # Step 4: Export results
        self.export_results()

        print("\n" + "=" * 50)
        print("ANALYSIS COMPLETE!")
        print("\nGenerated files organized in 'output/' directory:")
        print("\nFigures:")
        print("- output/figures/time_series/time_series.png")
        print("- output/figures/correlations/correlation.png")
        print("- output/figures/correlations/normalized.png")
        print("- output/figures/correlations/rates.png")
        print("- output/figures/correlations/heatmap.png")
        print("- output/figures/ml_predictions/ml_pred_slump.png")
        print("- output/figures/ml_predictions/ml_pred_resist.png")
        print("\nData & Results:")
        print("- output/data/results/csa_analysis_results.xlsx (Excel multi-sheet)")
        print("- output/data/results/csa_raw_data.csv (Raw experimental data)")
        print("- output/data/results/ml_results_slump.csv (Slump model results)")
        print("- output/data/results/ml_results_resist.csv (Resistance model results)")
        print("- output/data/results/ml_results_combined.csv (All model results)")
        print("\nTo update with your actual data:")
        print("1. Edit 'src/config.py' - replace sample values in CSA_TSW and CSA_FTW")
        print("2. Update TIME_POINTS if needed")
        print("3. Run this script again")

        return self.df


def quick_analysis():
    """Quick analysis function"""
    analyzer = CSAAnalyzer()
    return analyzer.run_full_analysis()


if __name__ == "__main__":
    # Run full analysis
    df = quick_analysis()
