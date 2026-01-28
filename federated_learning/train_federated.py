"""
Federated Learning Training Script for CMAPSS RUL Prediction
Simulates federated learning where each dataset represents a different client
(manufacturer or operating condition)
"""

import argparse
import warnings
import numpy as np
import tensorflow as tf
warnings.filterwarnings('ignore')

from data_loader import CMAPSSDataLoader
from model_builder import RULModelBuilder
from federated_trainer import FederatedTrainer
from gpu_config import configure_gpu
from federated_learning.visualization import plot_federated_history, plot_client_comparison

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Federated Learning for CMAPSS RUL Prediction'
    )
    
    parser.add_argument(
        '--clients',
        type=str,
        default='FD001,FD002,FD003,FD004',
        help='Comma-separated list of client datasets (default: FD001,FD002,FD003,FD004)'
    )
    
    parser.add_argument(
        '--rounds',
        type=int,
        default=20,
        help='Number of federated rounds (default: 20)'
    )
    
    parser.add_argument(
        '--epochs-per-round',
        type=int,
        default=5,
        help='Local epochs per client per round (default: 5)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=256,
        help='Batch size for training (default: 256)'
    )
    
    parser.add_argument(
        '--sequence-length',
        type=int,
        default=50,
        help='Sequence length for LSTM input (default: 50)'
    )
    
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=0.001,
        help='Learning rate (default: 0.001)'
    )
    
    parser.add_argument(
        '--gpu',
        action='store_true',
        help='Use GPU for training'
    )
    
    parser.add_argument(
        '--model-name',
        type=str,
        default=None,
        help='Model save name (default: federated_{clients})'
    )
    
    return parser.parse_args()

def main():
    """Main federated learning execution"""
    
    # Parse arguments
    args = parse_arguments()
    
    # Configure GPU/CPU
    gpu_available = configure_gpu(args.gpu)
    
    # Parse client names
    client_names = [name.strip() for name in args.clients.split(',')]
    model_name = args.model_name or f"federated_{'_'.join(client_names)}"
    
    print("\n" + "="*80)
    print("FEDERATED LEARNING FOR RUL PREDICTION")
    print("="*80)
    print(f"Clients: {', '.join(client_names)}")
    print(f"Federated Rounds: {args.rounds}")
    print(f"Epochs per Round: {args.epochs_per_round}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Sequence Length: {args.sequence_length}")
    print(f"Device: {'GPU' if gpu_available and args.gpu else 'CPU'}")
    print("="*80)
    
    # Initialize data loader
    print("\n📂 Preparing Client Data...")
    data_loader = CMAPSSDataLoader(
        sequence_length=args.sequence_length,
        rul_cap=125
    )
    
    # Identify features that are constant across ALL clients (for consistency)
    print(f"  Identifying global constant features...")
    constant_features = data_loader.get_global_constant_features(client_names)
    if constant_features:
        print(f"  Found {len(constant_features)} globally constant features to remove")
    
    # Load data for all clients
    client_datasets = {}
    total_train_samples = 0
    total_test_samples = 0
    
    for client_name in client_names:
        client_data = data_loader.prepare_client_data(client_name, constant_features)
        client_datasets[client_name] = client_data
        
        total_train_samples += len(client_data['X_train'])
        total_test_samples += len(client_data['X_test'])
        
        print(f"  ✓ {client_name}: {len(client_data['X_train']):,} train sequences, "
              f"{len(client_data['X_test']):,} test engines")
    
    print(f"\n  Total training sequences: {total_train_samples:,}")
    print(f"  Total test engines: {total_test_samples:,}")
    print(f"  Feature dimensions: {client_data['X_train'].shape}")
    
    # Initialize model builder
    n_features = client_datasets[client_names[0]]['X_train'].shape[2]
    model_builder = RULModelBuilder(
        sequence_length=args.sequence_length,
        n_features=n_features,
        learning_rate=args.learning_rate
    )
    
    # Initialize federated trainer
    trainer = FederatedTrainer(
        model_builder=model_builder,
        batch_size=args.batch_size,
        epochs_per_round=args.epochs_per_round,
        num_rounds=args.rounds,
        aggregation='fedavg'
    )
    
    # Train federated model
    history = trainer.train_federated(client_datasets, model_name=model_name)
    
    # Final evaluation
    final_results = trainer.get_final_results(client_datasets)
    
    # Create visualizations
    print("\n📊 Creating visualizations...")
    plot_federated_history(history, save_path=f'{model_name}_history.png')
    plot_client_comparison(final_results, save_path=f'{model_name}_comparison.png')
    
    print("\n" + "="*80)
    print("✅ FEDERATED TRAINING COMPLETE!")
    print("="*80)
    print(f"\nModel saved: models/{model_name}.keras")
    print(f"Visualizations:")
    print(f"  • {model_name}_history.png")
    print(f"  • {model_name}_comparison.png")
    print(f"\nTo view detailed per-client performance, check the results above.")
    print("\nKey Insights:")
    print(f"  • Trained across {len(client_names)} different operating conditions")
    print(f"  • Global model aggregates knowledge from all clients")
    print(f"  • Each client maintains data privacy (simulated)")
    print()

if __name__ == "__main__":
    main()
