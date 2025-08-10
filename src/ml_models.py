"""
ML Models Module for CSA Cement Analysis
Simple ML models with short names and modular approach
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from .config import get_output_path


class MLModels:
    """Simple ML models for CSA cement prediction"""

    def __init__(self):
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.poly = PolynomialFeatures(degree=2, include_bias=False)

    def prep_features(self, df, target_col):
        """Prepare features for ML"""
        # Basic features
        X = df[['time']].copy()

        # Add polynomial time features
        X_poly = self.poly.fit_transform(X)

        # Add mixture type (1=TSW, 0=FTW)
        mix_encoded = df['mix'].map({'TSW': 1, 'FTW': 0}).values.reshape(-1, 1)

        # Combine features
        X_final = np.column_stack([X_poly, mix_encoded])

        # Target
        y = df[target_col].values

        return X_final, y

    def train_models(self, df, target_col):
        """Train multiple models"""
        print(f"\nTraining models for {target_col}...")

        # Prepare data
        X, y = self.prep_features(df, target_col)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42)

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Define models
        models = {
            'Linear': LinearRegression(),
            'Ridge': Ridge(alpha=1.0),
            'Forest': RandomForestRegressor(n_estimators=50, random_state=42)
        }

        results = {}

        for name, model in models.items():
            # Use scaled data for Ridge
            if name == 'Ridge':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                cv_scores = cross_val_score(
                    model, X_train_scaled, y_train, cv=3)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                cv_scores = cross_val_score(model, X_train, y_train, cv=3)

            # Calculate metrics
            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)

            results[name] = {
                'model': model,
                'r2': r2,
                'rmse': np.sqrt(mse),
                'mae': mae,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'y_pred': y_pred,
                'y_test': y_test
            }

        self.models[target_col] = models
        self.results[target_col] = results

        return results

    def print_results(self, target_col):
        """Print model performance"""
        if target_col not in self.results:
            print(f"No results for {target_col}")
            return

        print(f"\n{'='*40}")
        print(f"RESULTS - {target_col.upper()}")
        print(f"{'='*40}")

        results = self.results[target_col]

        for name, metrics in results.items():
            print(f"\n{name}:")
            print(f"  R² Score: {metrics['r2']:.4f}")
            print(f"  RMSE: {metrics['rmse']:.2f}")
            print(f"  MAE: {metrics['mae']:.2f}")
            print(
                f"  CV R² (mean±std): {metrics['cv_mean']:.3f}±{metrics['cv_std']:.3f}")

        # Best model
        best_model = max(results.keys(), key=lambda x: results[x]['r2'])
        print(
            f"\nBest model: {best_model} (R² = {results[best_model]['r2']:.4f})")

    def predict_new(self, df, target_col, time_range=None):
        """Generate predictions for new time points"""
        if target_col not in self.results:
            print(f"No trained models for {target_col}")
            return None

        if time_range is None:
            time_range = np.arange(0, 151, 10)  # 0 to 150 min, every 10 min

        # Get best model
        results = self.results[target_col]
        best_name = max(results.keys(), key=lambda x: results[x]['r2'])
        best_model = self.models[target_col][best_name]

        predictions = {}

        for mix_type in ['TSW', 'FTW']:
            # Create prediction data
            pred_df = pd.DataFrame({
                'time': time_range,
                'mix': [mix_type] * len(time_range)
            })

            # Prepare features
            X_pred, _ = self.prep_features(pred_df, 'time')  # Use dummy target

            # Scale if needed
            if best_name == 'Ridge':
                X_pred = self.scaler.transform(X_pred)

            # Predict
            y_pred = best_model.predict(X_pred)

            predictions[mix_type] = {
                'time': time_range,
                'pred': y_pred
            }

        return predictions, best_name

    def plot_predictions(self, target_col):
        """Plot predictions vs actual"""
        if target_col not in self.results:
            return

        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend
        import matplotlib.pyplot as plt

        results = self.results[target_col]
        n_models = len(results)

        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        if n_models == 1:
            axes = [axes]

        for i, (name, metrics) in enumerate(results.items()):
            axes[i].scatter(metrics['y_test'], metrics['y_pred'], alpha=0.7)

            # Perfect prediction line
            min_val = min(metrics['y_test'].min(), metrics['y_pred'].min())
            max_val = max(metrics['y_test'].max(), metrics['y_pred'].max())
            axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)

            axes[i].set_xlabel(f'Actual {target_col}')
            axes[i].set_ylabel(f'Predicted {target_col}')
            axes[i].set_title(f'{name}\nR² = {metrics["r2"]:.3f}')
            axes[i].grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = get_output_path(
            'figures', 'ml_predictions', f'ml_pred_{target_col}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: {save_path}")


# Quick usage example
if __name__ == "__main__":
    from .data_handler import DataHandler

    # Create sample data
    dh = DataHandler()
    df = dh.create_sample_data()
    df = dh.add_features()

    # Train models
    ml = MLModels()

    # Train for both targets
    for target in ['slump', 'resist']:
        ml.train_models(df, target)
        ml.print_results(target)
        ml.plot_predictions(target)
