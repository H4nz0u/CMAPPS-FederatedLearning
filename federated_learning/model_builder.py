"""
Model Builder Module for CMAPSS RUL Prediction
Handles model architecture and configuration
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization

class RULModelBuilder:
    """Builds and configures LSTM models for RUL prediction"""
    
    def __init__(self, sequence_length=50, n_features=24, learning_rate=0.001):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.learning_rate = learning_rate
    
    def build_lstm_model(self, lstm_units=[128, 64, 32], dense_units=[64, 32], 
                        dropout_rate=0.3):
        """
        Build LSTM model with configurable architecture
        
        Args:
            lstm_units: List of units for each LSTM layer
            dense_units: List of units for each dense layer
            dropout_rate: Dropout rate for regularization
        """
        model = Sequential(name='RUL_LSTM')
        
        # First LSTM layer
        model.add(LSTM(lstm_units[0], return_sequences=True, 
                      input_shape=(self.sequence_length, self.n_features)))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))
        
        # Middle LSTM layers
        for units in lstm_units[1:-1]:
            model.add(LSTM(units, return_sequences=True))
            model.add(BatchNormalization())
            model.add(Dropout(dropout_rate))
        
        # Last LSTM layer
        model.add(LSTM(lstm_units[-1], return_sequences=False))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))
        
        # Dense layers
        for units in dense_units:
            model.add(Dense(units, activation='relu'))
            model.add(BatchNormalization())
            if units == dense_units[0]:
                model.add(Dropout(dropout_rate - 0.1))  # Less dropout in dense layers
        
        # Output layer (float32 for numerical stability with mixed precision)
        model.add(Dense(1, dtype='float32', name='RUL_output'))
        
        # Compile
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def get_model_config(self):
        """Return model configuration as dictionary"""
        return {
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'learning_rate': self.learning_rate
        }
