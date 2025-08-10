"""
Machine Learning Correlation Analysis for CSA Cement Properties
Correlating Slump and Penetration Resistance with Time

This script implements multiple ML models to analyze and predict:
1. Slump vs Time relationships
2. Penetration Resistance vs Time relationships
3. Cross-correlation between both properties
4. Comparison between CSA/TSW and CSA/FTW mixtures

Author: Research Team
Date: August 2025
"""

from experimental_data import create_experimental_dataframe
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class CSACorrelationAnalyzer:
    def __init__(self):
        """Initialize the analyzer with experimental data"""
        self.df = create_experimental_dataframe()
        self.models = {}
        self.results = {}
        self.scalers = {}

    def prepare_features(self, target_variable):
        """
        Prepare features for ML analysis

        Args:
            target_variable (str): 'slump_mm' or 'penetration_resistance_kg_cm2'

        Returns:
            tuple: X_features, y_target, feature_names
        """
        # Base features
        features = ['time_minutes']

        # Add polynomial features for time
        poly_features = PolynomialFeatures(degree=3, include_bias=False)
        X_time_poly = poly_features.fit_transform(self.df[['time_minutes']])

        # Create feature matrix
        X = np.column_stack([
            X_time_poly,  # Polynomial time features
            self.df['mixture_type'].map(
                # Mixture type encoding
                {'CSA/TSW': 1, 'CSA/FTW': 0}).values.reshape(-1, 1)
        ])

        # Add interaction terms between time and mixture type
        mixture_encoded = self.df['mixture_type'].map(
            {'CSA/TSW': 1, 'CSA/FTW': 0}).values
        time_mixture_interaction = self.df['time_minutes'].values * \
            mixture_encoded

        X = np.column_stack([X, time_mixture_interaction.reshape(-1, 1)])

        # Feature names
        feature_names = (['time', 'time^2', 'time^3',
                         'mixture_type', 'time_x_mixture'])

        y = self.df[target_variable].values

        return X, y, feature_names

    def train_models(self, target_variable):
        """
        Train multiple ML models for the target variable

        Args:
            target_variable (str): 'slump_mm' or 'penetration_resistance_kg_cm2'
        """
        print(f"\nTraining models for {target_variable}...")

        X, y, feature_names = self.prepare_features(target_variable)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42)

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        self.scalers[target_variable] = scaler

        # Define models
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Support Vector Regression': SVR(kernel='rbf', C=100, gamma=0.1)
        }

        # Train and evaluate models
        results = {}
        for name, model in models.items():
            # Use scaled data for SVR, Ridge, Lasso
            if name in ['Support Vector Regression', 'Ridge Regression', 'Lasso Regression']:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                # Cross-validation with scaled data
                cv_scores = cross_val_score(
                    model, X_train_scaled, y_train, cv=3, scoring='r2')
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=3, scoring='r2')

            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)

            results[name] = {
                'model': model,
                'mse': mse,
                'rmse': np.sqrt(mse),
                'r2': r2,
                'mae': mae,
                'cv_r2_mean': cv_scores.mean(),
                'cv_r2_std': cv_scores.std(),
                'predictions': y_pred,
                'actual': y_test
            }

        self.models[target_variable] = models
        self.results[target_variable] = results

        return results

    def print_model_performance(self, target_variable):
        """Print performance metrics for all models"""
        print(f"\n{'='*60}")
        print(f"MODEL PERFORMANCE SUMMARY - {target_variable.upper()}")
        print(f"{'='*60}")

        results = self.results[target_variable]

        # Create performance DataFrame
        perf_data = []
        for name, metrics in results.items():
            perf_data.append({
                'Model': name,
                'R² Score': f"{metrics['r2']:.4f}",
                'RMSE': f"{metrics['rmse']:.2f}",
                'MAE': f"{metrics['mae']:.2f}",
                'CV R² (mean±std)': f"{metrics['cv_r2_mean']:.3f}±{metrics['cv_r2_std']:.3f}"
            })

        perf_df = pd.DataFrame(perf_data)
        print(perf_df.to_string(index=False))

        # Find best model
        best_model = max(results.keys(), key=lambda x: results[x]['r2'])
        print(
            f"\nBest performing model: {best_model} (R² = {results[best_model]['r2']:.4f})")

    def plot_correlations(self):
        """Create comprehensive correlation plots"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('CSA Cement Properties Correlation Analysis',
                     fontsize=16, fontweight='bold')

        # Plot 1: Slump vs Time by mixture type
        for mixture in self.df['mixture_type'].unique():
            data = self.df[self.df['mixture_type'] == mixture]
            axes[0, 0].plot(data['time_minutes'], data['slump_mm'],
                            marker='o', linewidth=2, markersize=8, label=mixture)
        axes[0, 0].set_xlabel('Time (minutes)')
        axes[0, 0].set_ylabel('Slump (mm)')
        axes[0, 0].set_title('Slump vs Time')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: Penetration Resistance vs Time by mixture type
        for mixture in self.df['mixture_type'].unique():
            data = self.df[self.df['mixture_type'] == mixture]
            axes[0, 1].plot(data['time_minutes'], data['penetration_resistance_kg_cm2'],
                            marker='s', linewidth=2, markersize=8, label=mixture)
        axes[0, 1].set_xlabel('Time (minutes)')
        axes[0, 1].set_ylabel('Penetration Resistance (kg/cm²)')
        axes[0, 1].set_title('Penetration Resistance vs Time')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Slump vs Penetration Resistance correlation
        for mixture in self.df['mixture_type'].unique():
            data = self.df[self.df['mixture_type'] == mixture]
            axes[0, 2].scatter(data['slump_mm'], data['penetration_resistance_kg_cm2'],
                               s=100, alpha=0.7, label=mixture)
        axes[0, 2].set_xlabel('Slump (mm)')
        axes[0, 2].set_ylabel('Penetration Resistance (kg/cm²)')
        axes[0, 2].set_title('Slump vs Penetration Resistance')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)

        # Plot 4: Normalized values comparison
        for mixture in self.df['mixture_type'].unique():
            data = self.df[self.df['mixture_type'] == mixture]
            axes[1, 0].plot(data['time_minutes'], data['slump_normalized'],
                            marker='o', linewidth=2, label=f'{mixture} - Slump')
            axes[1, 0].plot(data['time_minutes'], data['resistance_normalized'],
                            marker='s', linewidth=2, linestyle='--', label=f'{mixture} - Resistance')
        axes[1, 0].set_xlabel('Time (minutes)')
        axes[1, 0].set_ylabel('Normalized Value (0-1)')
        axes[1, 0].set_title('Normalized Properties vs Time')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Plot 5: Rate of change analysis
        for mixture in self.df['mixture_type'].unique():
            data = self.df[self.df['mixture_type'] == mixture].dropna()
            if len(data) > 1:
                axes[1, 1].plot(data['time_minutes'], data['slump_loss_rate'],
                                marker='o', linewidth=2, label=f'{mixture} - Slump Rate')
                axes[1, 1].plot(data['time_minutes'], data['resistance_gain_rate'],
                                marker='s', linewidth=2, linestyle='--', label=f'{mixture} - Resistance Rate')
        axes[1, 1].set_xlabel('Time (minutes)')
        axes[1, 1].set_ylabel('Rate of Change (%)')
        axes[1, 1].set_title('Property Change Rates vs Time')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        # Plot 6: Statistical correlation heatmap
        corr_data = self.df[['time_minutes', 'slump_mm',
                             'penetration_resistance_kg_cm2']].corr()
        sns.heatmap(corr_data, annot=True, cmap='RdBu_r', center=0,
                    square=True, ax=axes[1, 2])
        axes[1, 2].set_title('Property Correlation Matrix')

        plt.tight_layout()
        plt.savefig('csa_correlation_analysis.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_ml_predictions(self, target_variable):
        """Plot ML model predictions vs actual values"""
        results = self.results[target_variable]

        # Get best models (top 3)
        sorted_models = sorted(
            results.items(), key=lambda x: x[1]['r2'], reverse=True)[:3]

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(
            f'ML Model Predictions - {target_variable}', fontsize=16, fontweight='bold')

        for i, (name, metrics) in enumerate(sorted_models):
            axes[i].scatter(metrics['actual'],
                            metrics['predictions'], alpha=0.7, s=100)

            # Perfect prediction line
            min_val = min(metrics['actual'].min(),
                          metrics['predictions'].min())
            max_val = max(metrics['actual'].max(),
                          metrics['predictions'].max())
            axes[i].plot([min_val, max_val], [min_val, max_val],
                         'r--', lw=2, label='Perfect Prediction')

            axes[i].set_xlabel(f'Actual {target_variable}')
            axes[i].set_ylabel(f'Predicted {target_variable}')
            axes[i].set_title(f'{name}\nR² = {metrics["r2"]:.4f}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            f'ml_predictions_{target_variable}.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_predictions(self, target_variable, time_range=None):
        """
        Generate predictions for new time points

        Args:
            target_variable (str): Target variable to predict
            time_range (array): Time points for prediction (default: 0-150 minutes)
        """
        if time_range is None:
            # 0 to 150 minutes in 5-minute intervals
            time_range = np.linspace(0, 150, 31)

        # Get best model
        results = self.results[target_variable]
        best_model_name = max(results.keys(), key=lambda x: results[x]['r2'])
        best_model = self.models[target_variable][best_model_name]

        predictions = {}

        for mixture_type in ['CSA/TSW', 'CSA/FTW']:
            # Create feature matrix for prediction
            mixture_encoded = 1 if mixture_type == 'CSA/TSW' else 0

            # Polynomial features for time
            poly_features = PolynomialFeatures(degree=3, include_bias=False)
            X_time_poly = poly_features.fit_transform(
                time_range.reshape(-1, 1))

            # Create full feature matrix
            X_pred = np.column_stack([
                X_time_poly,
                np.full(len(time_range), mixture_encoded).reshape(-1, 1),
                time_range * mixture_encoded
            ])

            # Scale if necessary
            if best_model_name in ['Support Vector Regression', 'Ridge Regression', 'Lasso Regression']:
                X_pred = self.scalers[target_variable].transform(X_pred)

            # Generate predictions
            y_pred = best_model.predict(X_pred)

            predictions[mixture_type] = {
                'time': time_range,
                'predicted': y_pred
            }

        return predictions, best_model_name

    def export_results(self):
        """Export all results to Excel file"""
        with pd.ExcelWriter('csa_ml_analysis_results.xlsx', engine='xlsxwriter') as writer:
            # Export experimental data
            self.df.to_excel(
                writer, sheet_name='Experimental_Data', index=False)

            # Export model performance for each target
            for target in self.results.keys():
                results = self.results[target]
                perf_data = []
                for name, metrics in results.items():
                    perf_data.append({
                        'Model': name,
                        'R²_Score': metrics['r2'],
                        'RMSE': metrics['rmse'],
                        'MAE': metrics['mae'],
                        'CV_R²_mean': metrics['cv_r2_mean'],
                        'CV_R²_std': metrics['cv_r2_std']
                    })

                perf_df = pd.DataFrame(perf_data)
                sheet_name = f'Performance_{target.replace("/", "_")}'
                perf_df.to_excel(writer, sheet_name=sheet_name, index=False)

        print("Results exported to 'csa_ml_analysis_results.xlsx'")


def main():
    """Main analysis pipeline"""
    print("CSA Cement Properties ML Correlation Analysis")
    print("=" * 50)

    # Initialize analyzer
    analyzer = CSACorrelationAnalyzer()

    # Print data summary
    print(f"Loaded {len(analyzer.df)} data points")
    print(f"Mixtures: {analyzer.df['mixture_type'].unique()}")

    # Train models for both target variables
    targets = ['slump_mm', 'penetration_resistance_kg_cm2']

    for target in targets:
        analyzer.train_models(target)
        analyzer.print_model_performance(target)
        analyzer.plot_ml_predictions(target)

    # Create correlation plots
    analyzer.plot_correlations()

    # Generate future predictions
    print("\nGenerating predictions for extended time range...")
    for target in targets:
        predictions, best_model = analyzer.generate_predictions(target)
        print(f"Best model for {target}: {best_model}")

    # Export results
    analyzer.export_results()

    print("\nAnalysis completed! Check the generated files:")
    print("- csa_correlation_analysis.png")
    print("- ml_predictions_slump_mm.png")
    print("- ml_predictions_penetration_resistance_kg_cm2.png")
    print("- csa_ml_analysis_results.xlsx")


if __name__ == "__main__":
    main()
