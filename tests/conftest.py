import os

# MLX CUDA runs FP32 matmuls as TF32 unless told otherwise. Several tests compare FP32 MLX
# results with NumPy at tight tolerances, so request full FP32 before any test imports MLX.
os.environ.setdefault("MLX_ENABLE_TF32", "0")
