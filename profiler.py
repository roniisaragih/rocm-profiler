#!/usr/bin/env python3
"""ROCm profiler & GPU performance analysis."""
import subprocess, json, time

def get_gpu_info():
    result = subprocess.run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showuse", "--showtemp"], capture_output=True, text=True)
    print(result.stdout)
    return result.stdout

def profile_pytorch(model_fn, iterations=100):
    import torch
    print(f"Profiling {iterations} iterations...")
    
    # Warmup
    for _ in range(10):
        model_fn()
    torch.cuda.synchronize()
    
    # Profile
    start = time.time()
    for _ in range(iterations):
        model_fn()
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    print(f"Total: {elapsed:.3f}s | Avg: {elapsed/iterations*1000:.2f}ms/iter | Throughput: {iterations/elapsed:.1f} iter/s")
    
    # Memory
    print(f"GPU Memory: {torch.cuda.memory_allocated()/1e9:.2f}GB / {torch.cuda.max_memory_allocated()/1e9:.2f}GB peak")
    
    return {"elapsed": elapsed, "avg_ms": elapsed/iterations*1000, "throughput": iterations/elapsed}

if __name__ == "__main__":
    get_gpu_info()
    import torch
    model = torch.nn.Linear(4096, 4096).cuda().half()
    x = torch.randn(32, 4096).cuda().half()
    profile_pytorch(lambda: model(x))
