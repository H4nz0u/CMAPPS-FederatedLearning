"""
Visualization utilities for federated learning results
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_federated_history(history, save_path='federated_training_history.png'):
    """Plot federated training history"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    rounds = history['rounds']
    
    # Loss plot
    ax = axes[0]
    ax.plot(rounds, history['global_val_loss'], 'o-', linewidth=2, 
            markersize=8, label='Global Loss')
    ax.set_xlabel('Federated Round', fontsize=12, fontweight='bold')
    ax.set_ylabel('MSE Loss', fontsize=12, fontweight='bold')
    ax.set_title('Global Model Loss Over Rounds', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # MAE plot
    ax = axes[1]
    ax.plot(rounds, history['global_val_mae'], 'o-', linewidth=2,
            markersize=8, label='Global MAE', color='orange')
    ax.set_xlabel('Federated Round', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Absolute Error', fontsize=12, fontweight='bold')
    ax.set_title('Global Model MAE Over Rounds', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()

def plot_client_comparison(results, save_path='client_comparison.png'):
    """Plot comparison of results across clients"""
    clients = [name for name in results.keys() if name != 'global']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Federated Learning: Client Performance', 
                 fontsize=16, fontweight='bold')
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    
    # RMSE comparison
    ax = axes[0, 0]
    rmse_values = [results[c]['RMSE'] for c in clients]
    bars = ax.bar(clients, rmse_values, color=colors[:len(clients)],
                  edgecolor='black', alpha=0.7)
    ax.set_ylabel('RMSE', fontsize=12, fontweight='bold')
    ax.set_title('Root Mean Squared Error by Client')
    ax.grid(axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # MAE comparison
    ax = axes[0, 1]
    mae_values = [results[c]['MAE'] for c in clients]
    bars = ax.bar(clients, mae_values, color=colors[:len(clients)],
                  edgecolor='black', alpha=0.7)
    ax.set_ylabel('MAE', fontsize=12, fontweight='bold')
    ax.set_title('Mean Absolute Error by Client')
    ax.grid(axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # R² comparison
    ax = axes[1, 0]
    r2_values = [results[c]['R2'] for c in clients]
    bars = ax.bar(clients, r2_values, color=colors[:len(clients)],
                  edgecolor='black', alpha=0.7)
    ax.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax.set_title('R² Score by Client (higher is better)')
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax.grid(axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Metrics summary table
    ax = axes[1, 1]
    ax.axis('off')
    
    table_data = []
    for client in clients:
        table_data.append([
            client,
            f"{results[client]['RMSE']:.2f}",
            f"{results[client]['MAE']:.2f}",
            f"{results[client]['R2']:.3f}"
        ])
    table_data.append([
        'GLOBAL',
        f"{results['global']['RMSE']:.2f}",
        f"{results['global']['MAE']:.2f}",
        'N/A'
    ])
    
    table = ax.table(
        cellText=table_data,
        colLabels=['Client', 'RMSE', 'MAE', 'R²'],
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style last row (global)
    for i in range(4):
        table[(len(table_data), i)].set_facecolor('#ecf0f1')
        table[(len(table_data), i)].set_text_props(weight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()
