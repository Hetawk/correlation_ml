"""
Visualization Module for CSA Cement Analysis
Simple plotting functions with short names
"""

from .config import get_output_path
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend


class Plotter:
    """Simple plotter for CSA cement data"""

    def __init__(self):
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")

    def plot_time_series(self, df, save_name="time_series.png"):
        """Plot slump and resistance vs time"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Plot slump vs time
        for mix in df['mix'].unique():
            data = df[df['mix'] == mix]
            ax1.plot(data['time'], data['slump'],
                     marker='o', linewidth=2, label=f'CSA/{mix}')

        ax1.set_xlabel('Time (min)')
        ax1.set_ylabel('Slump (mm)')
        ax1.set_title('Slump vs Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot resistance vs time
        for mix in df['mix'].unique():
            data = df[df['mix'] == mix]
            ax2.plot(data['time'], data['resist'],
                     marker='s', linewidth=2, label=f'CSA/{mix}')

        ax2.set_xlabel('Time (min)')
        ax2.set_ylabel('Resistance (kg/cm²)')
        ax2.set_title('Penetration Resistance vs Time')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = get_output_path('figures', 'time_series', save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: {save_path}")
        ax1.set_ylabel('Slump (mm)')
        ax1.set_title('Slump vs Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot resistance vs time
        for mix in df['mix'].unique():
            data = df[df['mix'] == mix]
            ax2.plot(data['time'], data['resist'],
                     marker='s', linewidth=2, label=f'CSA/{mix}')

        ax2.set_xlabel('Time (min)')
        ax2.set_ylabel('Resistance (kg/cm²)')
        ax2.set_title('Penetration Resistance vs Time')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # This duplicate code should be removed

    def plot_correlation(self, df, save_name="correlation.png"):
        """Plot slump vs resistance correlation"""
        plt.figure(figsize=(8, 6))

        for mix in df['mix'].unique():
            data = df[df['mix'] == mix]
            plt.scatter(data['slump'], data['resist'],
                        s=100, alpha=0.7, label=f'CSA/{mix}')

        plt.xlabel('Slump (mm)')
        plt.ylabel('Penetration Resistance (kg/cm²)')
        plt.title('Slump vs Penetration Resistance')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = get_output_path('figures', 'correlations', save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: {save_path}")

    def plot_normalized(self, df, save_name="normalized.png"):
        """Plot normalized values"""
        plt.figure(figsize=(10, 6))

        for mix in df['mix'].unique():
            data = df[df['mix'] == mix]
            plt.plot(data['time'], data['slump_norm'],
                     marker='o', linewidth=2, label=f'{mix} - Slump')
            plt.plot(data['time'], data['resist_norm'],
                     marker='s', linewidth=2, linestyle='--', label=f'{mix} - Resistance')

        plt.xlabel('Time (min)')
        plt.ylabel('Normalized Value (0-1)')
        plt.title('Normalized Properties vs Time')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = get_output_path('figures', 'correlations', save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: {save_path}")

    def plot_rates(self, df, save_name="rates.png"):
        """Plot rate of changes"""
        plt.figure(figsize=(10, 6))

        for mix in df['mix'].unique():
            data = df[df['mix'] == mix].dropna()
            if len(data) > 1:
                plt.plot(data['time'], data['slump_rate'] * 100,
                         marker='o', linewidth=2, label=f'{mix} - Slump Rate')
                plt.plot(data['time'], data['resist_rate'] * 100,
                         marker='s', linewidth=2, linestyle='--', label=f'{mix} - Resistance Rate')

        plt.xlabel('Time (min)')
        plt.ylabel('Rate of Change (%)')
        plt.title('Property Change Rates vs Time')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)

        plt.tight_layout()
        save_path = get_output_path('figures', 'correlations', save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_heatmap(self, df, save_name="heatmap.png"):
        """Plot correlation heatmap"""
        # Select numeric columns
        numeric_cols = ['time', 'slump', 'resist']
        corr_data = df[numeric_cols].corr()

        plt.figure(figsize=(8, 6))
        sns.heatmap(corr_data, annot=True, cmap='RdBu_r',
                    center=0, square=True, fmt='.3f')
        plt.title('Property Correlation Matrix')

        plt.tight_layout()
        save_path = get_output_path('figures', 'correlations', save_name)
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

    # Create plots
    plotter = Plotter()
    plotter.plot_time_series(df)
    plotter.plot_correlation(df)
    plotter.plot_normalized(df)
    plotter.plot_heatmap(df)
