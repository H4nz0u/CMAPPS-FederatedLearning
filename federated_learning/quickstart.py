"""
Quick Start Guide for Federated RUL Prediction
"""

print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                FEDERATED LEARNING FOR RUL PREDICTION                       ║
║                        Quick Start Guide                                   ║
╚════════════════════════════════════════════════════════════════════════════╝

📚 PROJECT STRUCTURE
──────────────────────────────────────────────────────────────────────────────

New Modular Components:
  • data_loader.py         - Data loading & preprocessing
  • model_builder.py       - LSTM model architecture  
  • federated_trainer.py   - Federated learning engine
  • gpu_config.py          - GPU configuration
  • train_federated.py     - Main training script
  • visualization.py       - Plotting utilities

Original Files (still available):
  • train_multi_dataset.py - Centralized training approach


🚀 QUICK START
──────────────────────────────────────────────────────────────────────────────

1. Basic Federated Training (2 clients, quick test):
   
   python train_federated.py --clients FD001,FD002 --rounds 5 --gpu


2. Full Federated Training (4 clients):
   
   python train_federated.py --clients FD001,FD002,FD003,FD004 --rounds 20 --gpu


3. Custom Configuration:
   
   python train_federated.py \\
     --clients FD001,FD003 \\
     --rounds 30 \\
     --epochs-per-round 10 \\
     --batch-size 128 \\
     --learning-rate 0.0005 \\
     --gpu


🔬 WHAT IS FEDERATED LEARNING?
──────────────────────────────────────────────────────────────────────────────

Traditional (Centralized):
  [FD001] ─┐
  [FD002] ─┼──> Merge all data ──> Train single model
  [FD003] ─┤
  [FD004] ─┘

Federated (Distributed):
  [FD001] ──> Local training ──┐
  [FD002] ──> Local training ──┼──> Aggregate ──> Global model
  [FD003] ──> Local training ──┤
  [FD004] ──> Local training ──┘

Benefits:
  ✓ Data stays local (privacy)
  ✓ Respects heterogeneity across datasets
  ✓ Models different manufacturers/conditions
  ✓ Collaborative learning without data sharing


📊 WHAT TO EXPECT
──────────────────────────────────────────────────────────────────────────────

Training Output:
  • Round-by-round progress
  • Per-client training metrics
  • Global model evaluation after each round
  • Final comprehensive results table

Generated Files:
  • models/federated_*.keras          - Trained model
  • federated_*_history.png           - Training curves
  • federated_*_comparison.png        - Client comparison


⚙️ KEY PARAMETERS
──────────────────────────────────────────────────────────────────────────────

--clients              Which datasets to use as clients
--rounds               Number of federated rounds (iterations)
--epochs-per-round     How long each client trains locally
--batch-size           Training batch size (256 for RTX 500)
--sequence-length      LSTM sequence length (50 recommended)
--learning-rate        Learning rate (0.001 default)
--gpu                  Enable GPU acceleration
--model-name           Custom name for saved model


🎯 TYPICAL WORKFLOW
──────────────────────────────────────────────────────────────────────────────

1. Start with 2 clients for quick testing:
   python train_federated.py --clients FD001,FD002 --rounds 5 --gpu

2. Scale to 4 clients:
   python train_federated.py --clients FD001,FD002,FD003,FD004 --rounds 20 --gpu

3. Fine-tune parameters based on results

4. Compare with centralized approach:
   python train_multi_dataset.py --datasets FD001,FD002,FD003,FD004 --gpu


💡 TIPS FOR BEST RESULTS
──────────────────────────────────────────────────────────────────────────────

• Start with fewer rounds (5-10) to test quickly
• Increase epochs-per-round if clients underfit
• Use batch-size 256 for RTX 500 GPU (1.6GB VRAM)
• More rounds = better convergence but longer training
• Monitor per-client metrics to identify struggling clients


🐛 TROUBLESHOOTING
──────────────────────────────────────────────────────────────────────────────

Out of Memory?
  → Reduce --batch-size (try 128 or 64)

Training too slow?
  → Reduce --rounds or --epochs-per-round
  → Use fewer --clients for testing

Poor performance?
  → Increase --rounds (try 30-50)
  → Increase --epochs-per-round (try 10)
  → Adjust --learning-rate


📖 FOR MORE DETAILS
──────────────────────────────────────────────────────────────────────────────

See FEDERATED_README.md for:
  • Detailed architecture explanation
  • FedAvg algorithm details
  • Dataset characteristics
  • Future enhancements


═══════════════════════════════════════════════════════════════════════════════
Ready to start? Run:
  python train_federated.py --clients FD001,FD002 --rounds 5 --gpu
═══════════════════════════════════════════════════════════════════════════════
""")
