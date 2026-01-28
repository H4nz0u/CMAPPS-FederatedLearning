"""
GPU Configuration Utilities
"""

import os
import tensorflow as tf
from tensorflow import keras

def configure_gpu(use_gpu=False):
    """
    Configure GPU settings for TensorFlow
    
    Args:
        use_gpu: Whether to use GPU for training
    
    Returns:
        Boolean indicating if GPU is available and configured
    """
    if use_gpu:
        print("\n🖥️ GPU Configuration:")
        gpus = tf.config.list_physical_devices('GPU')
        
        if gpus:
            try:
                # Enable memory growth to avoid allocating all GPU memory at once
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                
                print(f"  ✓ Found {len(gpus)} GPU(s):")
                for i, gpu in enumerate(gpus):
                    print(f"    GPU {i}: {gpu.name}")
                
                # Set visible devices
                tf.config.set_visible_devices(gpus, 'GPU')
                
                logical_gpus = tf.config.list_logical_devices('GPU')
                print(f"  ✓ Using {len(logical_gpus)} Logical GPU(s)")
                
                # Enable mixed precision for better GPU utilization
                print("  ✓ Enabling mixed precision training (FP16)")
                keras.mixed_precision.set_global_policy('mixed_float16')
                
                # Optimize memory allocator for small GPUs
                os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
                print("  ✓ Enabled optimized memory allocator")
                
                return True
            except RuntimeError as e:
                print(f"  ⚠️ GPU configuration error: {e}")
                return False
        else:
            print("  ⚠️ No GPU found. Falling back to CPU.")
            return False
    else:
        print("\n🖥️ Using CPU (--gpu flag not set)")
        # Force CPU usage
        tf.config.set_visible_devices([], 'GPU')
        return False
