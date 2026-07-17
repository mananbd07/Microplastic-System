# verify.py (Final Version)

print("Verifying FINAL library stack...")
try:
    import tensorflow as tf
    import pennylane as qml
    import ultralytics
    import cv2
    import streamlit
    
    print("✅ All major libraries imported successfully.")
    
except ImportError as e:
    print(f"❌ FAILED to import libraries. Error: {e}")
    exit()

print("\n--- Testing TensorFlow GPU Connection ---")

# The final, most important test.
try:
    gpu_list = tf.config.list_physical_devices('GPU')
    if len(gpu_list) > 0:
        print(f"✅✅✅ SUCCESS! TensorFlow has found your RTX GPU:")
        for gpu in gpu_list:
            print(f"   - {gpu.name}")
    else:
        print("❌❌❌ WARNING: TensorFlow DID NOT find your GPU.")
        print("This means your CUDA/cuDNN installation is incorrect.")
except Exception as e:
    print(f"❌❌❌ CRITICAL ERROR during GPU check: {e}")