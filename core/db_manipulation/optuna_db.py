"""
Utility module for extracting and analyzing Optuna optimization results.

This module provides functions to query Optuna database storage and retrieve
best performing trials for analysis and reporting.
"""
import os
from typing import Optional

import optuna
import pandas as pd


def get_optuna_db_path() -> str:
    """Get the Optuna database path from environment variable."""
    db_path = os.getenv('DATABASE_PATH')
    if not db_path:
        raise ValueError("DATABASE_PATH environment variable is not set.")
    return f"sqlite:///{db_path}/hyper_optuna.db"


def get_best_trials(
    storage_path: Optional[str] = None,
    min_value: float = 0.50,
    study_name_filter: Optional[str] = None
) -> pd.DataFrame:
    """
    Retrieve best performing trials from Optuna database.
    
    Args:
        storage_path: Path to Optuna storage database. If None, uses DATABASE_PATH env var.
        min_value: Minimum trial value to include in results.
        study_name_filter: Optional study name filter (partial match supported).
        
    Returns:
        DataFrame with columns: study_name, trial_id, value, params
        
    Example:
        >>> df = get_best_trials(min_value=1.0)
        >>> print(df.head())
    """
    if storage_path is None:
        storage_path = get_optuna_db_path()
    
    all_data = []
    try:
        # Connect to Optuna storage
        storage = optuna.storages.RDBStorage(url=storage_path)

        # Get all study summaries
        study_summaries = optuna.get_all_study_summaries(storage=storage)

        for study_summary in study_summaries:
            study_name = study_summary.study_name
            
            # Filter by study name if provided
            if study_name_filter and study_name_filter not in study_name:
                continue
                
            study = optuna.load_study(storage=storage, study_name=study_name)

            # Get trials with value above threshold
            best_trials = [
                trial for trial in study.trials
                if trial.value is not None and trial.value > min_value
            ]

            for trial in best_trials:
                all_data.append({
                    "study_name": study_name,
                    "trial_id": trial.number,
                    "value": trial.value,
                    "params": trial.params
                })
    except Exception as e:
        print(f"An error occurred while retrieving trials: {e}")
        raise
    
    return pd.DataFrame(all_data)


def export_best_trials_to_csv(
    output_path: str = 'best_trials.csv',
    storage_path: Optional[str] = None,
    min_value: float = 0.50,
    study_name_filter: Optional[str] = None
) -> pd.DataFrame:
    """
    Export best trials to CSV file.
    
    Args:
        output_path: Path to output CSV file.
        storage_path: Path to Optuna storage database.
        min_value: Minimum trial value to include.
        study_name_filter: Optional study name filter.
        
    Returns:
        DataFrame that was exported.
    """
    df = get_best_trials(storage_path, min_value, study_name_filter)
    df.to_csv(output_path, index=False)
    print(f"Exported {len(df)} trials to {output_path}")
    return df


# For backward compatibility
def get_best(storage_path: Optional[str] = None) -> pd.DataFrame:
    """
    Legacy function for backward compatibility.
    
    Args:
        storage_path: Path to Optuna storage database.
        
    Returns:
        DataFrame with best trials.
    """
    if storage_path is None:
        storage_path = get_optuna_db_path()
    return get_best_trials(storage_path=storage_path)


if __name__ == "__main__":
    # Only run when executed as script, not when imported
    import sys
    
    min_value = 0.50
    output_file = 'best_trials.csv'
    
    # Parse simple command line arguments
    if len(sys.argv) > 1:
        try:
            min_value = float(sys.argv[1])
        except ValueError:
            print(f"Invalid min_value: {sys.argv[1]}, using default 0.50")
    
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    
    # Retrieve and export best trials
    df = export_best_trials_to_csv(output_path=output_file, min_value=min_value)
    print(f"\nSummary: Found {len(df)} trials with value > {min_value}")
    if not df.empty:
        print(df.head())
