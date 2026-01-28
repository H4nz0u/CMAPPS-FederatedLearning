"""
Federated Learning Trainer for CMAPSS RUL Prediction
Implements federated learning with local client training and model aggregation
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from datetime import datetime
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

class FederatedTrainer:
    """
    Federated Learning trainer for RUL prediction
    
    Simulates federated learning where each dataset represents a different
    manufacturer or operating condition (client).
    """
    
    def __init__(self, model_builder, batch_size=256, epochs_per_round=5, 
                 num_rounds=20, aggregation='fedavg'):
        """
        Args:
            model_builder: RULModelBuilder instance
            batch_size: Batch size for training
            epochs_per_round: Local epochs per client per round
            num_rounds: Total federated rounds
            aggregation: Aggregation strategy ('fedavg', 'fedprox')
        """
        self.model_builder = model_builder
        self.batch_size = batch_size
        self.epochs_per_round = epochs_per_round
        self.num_rounds = num_rounds
        self.aggregation = aggregation
        
        self.global_model = None
        self.history = {
            'rounds': [],
            'client_losses': {},
            'global_val_loss': [],
            'global_val_mae': []
        }
    
    def initialize_global_model(self):
        """Initialize the global model"""
        self.global_model = self.model_builder.build_lstm_model()
        print(f"\n🌐 Global Model Initialized")
        self.global_model.summary()
        return self.global_model
    
    def create_client_dataset(self, X, y, shuffle=True):
        """Create tf.data.Dataset for client training"""
        dataset = tf.data.Dataset.from_tensor_slices((X, y))
        
        if shuffle:
            dataset = dataset.shuffle(buffer_size=min(10000, len(X)))
        
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
        
        return dataset
    
    def train_client(self, client_data, client_name, round_num):
        """
        Train a single client (dataset) for local epochs
        
        Args:
            client_data: Dict with X_train, y_train, etc.
            client_name: Name of the client (e.g., 'FD001')
            round_num: Current federated round number
        
        Returns:
            Updated model weights and training metrics
        """
        print(f"\n  📱 Training Client: {client_name} (Round {round_num})")
        
        # Create local model with global weights
        local_model = self.model_builder.build_lstm_model()
        local_model.set_weights(self.global_model.get_weights())
        
        # Prepare data
        X_train = client_data['X_train']
        y_train = client_data['y_train']
        
        # Split for local validation (10%)
        val_split = 0.1
        val_size = int(len(X_train) * val_split)
        indices = np.random.permutation(len(X_train))
        
        X_local_train = X_train[indices[val_size:]]
        y_local_train = y_train[indices[val_size:]]
        X_local_val = X_train[indices[:val_size]]
        y_local_val = y_train[indices[:val_size]]
        
        # Create datasets
        train_dataset = self.create_client_dataset(X_local_train, y_local_train)
        val_dataset = self.create_client_dataset(X_local_val, y_local_val, shuffle=False)
        
        # Train
        history = local_model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=self.epochs_per_round,
            verbose=0
        )
        
        # Get final metrics
        final_loss = history.history['loss'][-1]
        final_val_loss = history.history['val_loss'][-1]
        final_mae = history.history['mae'][-1]
        
        print(f"    Loss: {final_loss:.4f} | Val Loss: {final_val_loss:.4f} | MAE: {final_mae:.4f}")
        
        return {
            'weights': local_model.get_weights(),
            'num_samples': len(X_train),
            'loss': final_loss,
            'val_loss': final_val_loss,
            'mae': final_mae
        }
    
    def aggregate_weights(self, client_updates):
        """
        Aggregate client model weights using FedAvg
        
        Args:
            client_updates: List of dicts with 'weights' and 'num_samples'
        
        Returns:
            Aggregated model weights
        """
        # Calculate total samples
        total_samples = sum(update['num_samples'] for update in client_updates)
        
        # Initialize aggregated weights
        aggregated_weights = []
        
        # For each layer's weights
        num_layers = len(client_updates[0]['weights'])
        for layer_idx in range(num_layers):
            # Weighted average of weights
            layer_weights = np.zeros_like(client_updates[0]['weights'][layer_idx])
            
            for update in client_updates:
                weight = update['num_samples'] / total_samples
                layer_weights += weight * update['weights'][layer_idx]
            
            aggregated_weights.append(layer_weights)
        
        return aggregated_weights
    
    def evaluate_global_model(self, test_datasets):
        """
        Evaluate global model on all client test sets
        
        Args:
            test_datasets: Dict of client_name -> client_data
        
        Returns:
            Evaluation metrics
        """
        results = {}
        total_mse = 0
        total_mae = 0
        total_samples = 0
        
        for client_name, client_data in test_datasets.items():
            X_test = client_data['X_test']
            y_test = client_data['y_test']
            
            # Predict
            y_pred = self.global_model.predict(X_test, verbose=0).flatten()
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            results[client_name] = {
                'MSE': mse,
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2
            }
            
            # Accumulate for global metrics
            total_mse += mse * len(y_test)
            total_mae += mae * len(y_test)
            total_samples += len(y_test)
        
        # Calculate global metrics
        results['global'] = {
            'MSE': total_mse / total_samples,
            'RMSE': np.sqrt(total_mse / total_samples),
            'MAE': total_mae / total_samples
        }
        
        return results
    
    def train_federated(self, client_datasets, model_name='federated_rul'):
        """
        Main federated training loop
        
        Args:
            client_datasets: Dict of client_name -> client_data
            model_name: Name for saving model
        
        Returns:
            Training history
        """
        print("\n" + "="*80)
        print(f"FEDERATED LEARNING TRAINING")
        print(f"Clients: {list(client_datasets.keys())}")
        print(f"Rounds: {self.num_rounds} | Epochs per round: {self.epochs_per_round}")
        print(f"Aggregation: {self.aggregation.upper()}")
        print("="*80)
        
        # Initialize global model
        if self.global_model is None:
            self.initialize_global_model()
        
        # Training loop
        for round_num in range(1, self.num_rounds + 1):
            print(f"\n{'='*80}")
            print(f"🔄 FEDERATED ROUND {round_num}/{self.num_rounds}")
            print(f"{'='*80}")
            
            client_updates = []
            round_losses = {}
            
            # Train each client
            for client_name, client_data in client_datasets.items():
                update = self.train_client(client_data, client_name, round_num)
                client_updates.append(update)
                round_losses[client_name] = update['loss']
            
            # Aggregate weights
            print(f"\n  🔄 Aggregating {len(client_updates)} client models...")
            aggregated_weights = self.aggregate_weights(client_updates)
            self.global_model.set_weights(aggregated_weights)
            
            # Evaluate global model
            print(f"\n  📊 Evaluating global model...")
            eval_results = self.evaluate_global_model(client_datasets)
            
            # Print results
            print(f"\n  📈 Round {round_num} Results:")
            for client_name, metrics in eval_results.items():
                if client_name != 'global':
                    print(f"    {client_name}: RMSE={metrics['RMSE']:.2f}, MAE={metrics['MAE']:.2f}")
            print(f"    {'─'*60}")
            print(f"    GLOBAL: RMSE={eval_results['global']['RMSE']:.2f}, "
                  f"MAE={eval_results['global']['MAE']:.2f}")
            
            # Store history
            self.history['rounds'].append(round_num)
            self.history['client_losses'][round_num] = round_losses
            self.history['global_val_loss'].append(eval_results['global']['MSE'])
            self.history['global_val_mae'].append(eval_results['global']['MAE'])
        
        # Save final model
        model_path = Path('models') / f'{model_name}.keras'
        model_path.parent.mkdir(exist_ok=True)
        self.global_model.save(model_path)
        print(f"\n✅ Global model saved to: {model_path}")
        
        return self.history
    
    def get_final_results(self, client_datasets):
        """Get comprehensive final evaluation results"""
        print("\n" + "="*80)
        print("FINAL EVALUATION")
        print("="*80)
        
        results = self.evaluate_global_model(client_datasets)
        
        print(f"\n{'Client':<15} {'RMSE':<10} {'MAE':<10} {'R²':<10}")
        print("─" * 50)
        
        for client_name, metrics in results.items():
            if client_name != 'global':
                print(f"{client_name:<15} {metrics['RMSE']:<10.2f} "
                      f"{metrics['MAE']:<10.2f} {metrics['R2']:<10.3f}")
        
        print("─" * 50)
        print(f"{'GLOBAL AVG':<15} {results['global']['RMSE']:<10.2f} "
              f"{results['global']['MAE']:<10.2f}")
        
        return results
