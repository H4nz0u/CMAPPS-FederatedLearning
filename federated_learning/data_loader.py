"""
Data Loading Module for CMAPSS RUL Prediction
Handles loading, preprocessing, and sequence generation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

class CMAPSSDataLoader:
    """Handles loading and preprocessing of CMAPSS datasets"""
    
    def __init__(self, data_dir='../CMAPSSData', sequence_length=50, rul_cap=125):
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.rul_cap = rul_cap
        
        # Column names for CMAPSS data
        self.columns = ['unit_number', 'time_cycles'] + \
                      [f'op_setting_{i}' for i in range(1, 4)] + \
                      [f'sensor_{i}' for i in range(1, 22)]
        
        self.scaler = None
        self.feature_cols = None
        
    def load_dataset(self, dataset_name):
        """Load a single CMAPSS dataset (e.g., 'FD001')"""
        print(f"  Loading {dataset_name}...")
        
        # Load files
        train_df = pd.read_csv(
            self.data_dir / f'train_{dataset_name}.txt',
            sep=r'\s+', header=None, names=self.columns
        )
        test_df = pd.read_csv(
            self.data_dir / f'test_{dataset_name}.txt',
            sep=r'\s+', header=None, names=self.columns
        )
        rul_df = pd.read_csv(
            self.data_dir / f'RUL_{dataset_name}.txt',
            sep=r'\s+', header=None, names=['RUL']
        )
        
        # Add dataset identifier
        train_df['dataset'] = dataset_name
        test_df['dataset'] = dataset_name
        
        print(f"    Train: {len(train_df):,} samples, {train_df['unit_number'].nunique()} engines")
        print(f"    Test: {len(test_df):,} samples, {test_df['unit_number'].nunique()} engines")
        
        return train_df, test_df, rul_df
    
    def calculate_rul(self, df):
        """Calculate Remaining Useful Life with capping"""
        max_cycles = df.groupby('unit_number')['time_cycles'].max().reset_index()
        max_cycles.columns = ['unit_number', 'max_cycle']
        
        df = df.merge(max_cycles, on='unit_number', how='left')
        df['RUL'] = df['max_cycle'] - df['time_cycles']
        df['RUL'] = df['RUL'].clip(upper=self.rul_cap)
        
        return df
    
    def remove_constant_features(self, train_df, test_df):
        """Remove features with near-zero variance"""
        sensor_cols = [col for col in train_df.columns if col.startswith('sensor_')]
        op_cols = [col for col in train_df.columns if col.startswith('op_setting_')]
        
        constant_features = []
        for col in sensor_cols + op_cols:
            if train_df[col].std() < 0.001:
                constant_features.append(col)
        
        if constant_features:
            train_df = train_df.drop(columns=constant_features)
            test_df = test_df.drop(columns=constant_features)
        
        return train_df, test_df, constant_features
    
    def prepare_features(self, train_df, test_df, fit_scaler=True):
        """Normalize features using MinMaxScaler"""
        feature_cols = [col for col in train_df.columns 
                       if col not in ['unit_number', 'time_cycles', 'max_cycle', 'RUL', 'dataset']]
        
        if fit_scaler:
            self.scaler = MinMaxScaler()
            train_df[feature_cols] = self.scaler.fit_transform(train_df[feature_cols])
            self.feature_cols = feature_cols
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call with fit_scaler=True first.")
            train_df[feature_cols] = self.scaler.transform(train_df[feature_cols])
        
        if len(test_df) > 0:
            test_df[feature_cols] = self.scaler.transform(test_df[feature_cols])
        
        return train_df, test_df, feature_cols
    
    def create_sequences(self, df, feature_cols):
        """Create sequences for LSTM input from training data"""
        sequences = []
        targets = []
        
        for unit_id in df['unit_number'].unique():
            unit_data = df[df['unit_number'] == unit_id]
            
            features = unit_data[feature_cols].values
            rul_values = unit_data['RUL'].values
            
            # Create sliding windows
            for i in range(len(features) - self.sequence_length + 1):
                sequences.append(features[i:i + self.sequence_length])
                targets.append(rul_values[i + self.sequence_length - 1])
        
        return np.array(sequences), np.array(targets)
    
    def create_test_sequences(self, test_df, rul_values, feature_cols):
        """Create test sequences (last sequence per engine)"""
        sequences = []
        targets = []
        unit_ids = []
        
        for idx, unit_id in enumerate(test_df['unit_number'].unique()):
            unit_data = test_df[test_df['unit_number'] == unit_id]
            features = unit_data[feature_cols].values
            
            # Use last sequence_length time steps
            if len(features) >= self.sequence_length:
                sequences.append(features[-self.sequence_length:])
            else:
                # Pad if needed
                padding = np.zeros((self.sequence_length - len(features), features.shape[1]))
                sequences.append(np.vstack([padding, features]))
            
            targets.append(rul_values[idx])
            unit_ids.append(unit_id)
        
        return np.array(sequences), np.array(targets), np.array(unit_ids)
    
    def prepare_client_data(self, dataset_name, constant_features=None):
        """
        Prepare complete dataset for a single federated client
        
        Args:
            dataset_name: Name of the dataset (e.g., 'FD001')
            constant_features: List of features to remove (for consistency across clients)
        """
        # Load raw data
        train_df, test_df, rul_df = self.load_dataset(dataset_name)
        
        # Calculate RUL
        train_df = self.calculate_rul(train_df)
        
        # Remove constant features (use provided list for consistency)
        if constant_features is not None:
            train_df = train_df.drop(columns=constant_features, errors='ignore')
            test_df = test_df.drop(columns=constant_features, errors='ignore')
        
        # Normalize features (each client uses global scaler)
        train_df, test_df, feature_cols = self.prepare_features(
            train_df, test_df, fit_scaler=(self.scaler is None)
        )
        
        # Create sequences
        X_train, y_train = self.create_sequences(train_df, feature_cols)
        X_test, y_test, test_unit_ids = self.create_test_sequences(
            test_df, rul_df['RUL'].values, feature_cols
        )
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_test': X_test,
            'y_test': y_test,
            'test_unit_ids': test_unit_ids,
            'feature_cols': feature_cols,
            'dataset_name': dataset_name
        }
    
    def get_global_constant_features(self, dataset_names):
        """
        Identify features that are constant across ALL datasets
        This ensures consistent feature space for federated learning
        """
        all_constant_features = None
        
        for dataset_name in dataset_names:
            # Load dataset
            train_df, test_df, _ = self.load_dataset(dataset_name)
            train_df = self.calculate_rul(train_df)
            
            # Find constant features for this dataset
            _, _, constant_features = self.remove_constant_features(train_df, test_df)
            
            # Intersection of all constant features
            if all_constant_features is None:
                all_constant_features = set(constant_features)
            else:
                all_constant_features = all_constant_features.intersection(constant_features)
        
        return list(all_constant_features)
