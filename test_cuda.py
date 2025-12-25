import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"GPU Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU'}")
print(f"Number of GPUs: {torch.cuda.device_count()}")

# Test rapide
if torch.cuda.is_available():
    x = torch.rand(5, 3).cuda()
    print(f"\n✅ GPU test successful! Tensor on: {x.device}")
    print(f"🚀 RTX 5060 Ti is ready for training!")
else:
    print("\n❌ GPU not detected!")
    print("Training will use CPU (much slower)")
