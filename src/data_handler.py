"""
Data Handler Module for CSA Cement Analysis
Simple, modular approach with short naming conventions
"""

import pandas as pd
import numpy as np


class DataHandler:
    """Simple data handler for CSA cement experimental data"""

    def __init__(self):
        self.df = None
        self.time_pts = [0, 20, 40, 60, 80, 100, 120]  # Time points in minutes

    def create_sample_data(self):
        """Create sample data structure - replace with your actual data"""

        # CSA/TSW data (Treated Sewage Water)
        tsw_data = {
            'time': self.time_pts,
            'slump': [180, 150, 120, 90, 65, 45, 25],  # mm
            'resist': [0, 50, 120, 200, 280, 340, 380],  # kg/cm²
            'mix': ['TSW'] * len(self.time_pts)
        }

        # CSA/FTW data (Fresh Tap Water)
        ftw_data = {
            'time': self.time_pts,
            'slump': [180, 160, 140, 115, 90, 70, 50],  # mm
            'resist': [0, 40, 100, 170, 240, 300, 350],  # kg/cm²
            'mix': ['FTW'] * len(self.time_pts)
        }

        # Combine data
        df_tsw = pd.DataFrame(tsw_data)
        df_ftw = pd.DataFrame(ftw_data)
        self.df = pd.concat([df_tsw, df_ftw], ignore_index=True)

        return self.df

    def add_features(self):
        """Add calculated features to the dataset"""
        if self.df is None:
            return None

        # Add normalized values
        for mix_type in self.df['mix'].unique():
            mask = self.df['mix'] == mix_type

            # Normalize slump (0-1 scale)
            initial_slump = self.df.loc[mask, 'slump'].iloc[0]
            self.df.loc[mask, 'slump_norm'] = self.df.loc[mask,
                                                          'slump'] / initial_slump

            # Normalize resistance (0-1 scale)
            max_resist = self.df.loc[mask, 'resist'].max()
            if max_resist > 0:
                self.df.loc[mask, 'resist_norm'] = self.df.loc[mask,
                                                               'resist'] / max_resist

        # Add rate changes
        self.df['slump_rate'] = self.df.groupby('mix')['slump'].pct_change()
        self.df['resist_rate'] = self.df.groupby('mix')['resist'].pct_change()

        return self.df

    def get_mix_data(self, mix_type):
        """Get data for specific mixture type"""
        if self.df is None:
            return None
        return self.df[self.df['mix'] == mix_type].copy()

    def summary(self):
        """Print data summary"""
        if self.df is None:
            print("No data loaded")
            return

        print("=" * 40)
        print("DATA SUMMARY")
        print("=" * 40)
        print(f"Total points: {len(self.df)}")
        print(f"Mix types: {self.df['mix'].unique()}")
        print(
            f"Time range: {self.df['time'].min()}-{self.df['time'].max()} min")
        print(
            f"Slump range: {self.df['slump'].min()}-{self.df['slump'].max()} mm")
        print(
            f"Resistance range: {self.df['resist'].min()}-{self.df['resist'].max()} kg/cm²")

        print("\nBy mixture type:")
        summary_stats = self.df.groupby('mix').agg({
            'slump': ['min', 'max', 'mean'],
            'resist': ['min', 'max', 'mean']
        }).round(2)
        print(summary_stats)


# Quick usage example
if __name__ == "__main__":
    # Initialize and create sample data
    dh = DataHandler()
    df = dh.create_sample_data()
    df = dh.add_features()

    print("Sample data created:")
    print(df.head())

    dh.summary()
