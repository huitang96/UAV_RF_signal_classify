import torch

def check_cuda_availability():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    """检测CUDA是否可用并返回相关信息"""
    if torch.cuda.is_available():
        print("CUDA 可用!")
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"可用 GPU 数量: {torch.cuda.device_count()}")
        print(f"当前使用的 GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    else:
        print("CUDA 不可用，将使用 CPU 进行计算")

    return device
