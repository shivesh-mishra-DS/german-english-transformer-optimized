import time
import torch
from train_transformer_iwslt import TransformerModel

def benchmark_model(model_name, n_heads, d_model, device="cuda"):
    print(f"Benchmarking {model_name}...")
    try:
        # Initialize model with specific architecture
        model = TransformerModel(
            src_vocab_size=8000, 
            tgt_vocab_size=8000, 
            d_model=d_model, 
            n_heads=n_heads
        ).to(device)
        model.eval()

        # Create dummy input (Batch=1 for latency, Batch=32 for throughput)
        src = torch.randint(1, 100, (32, 60)).to(device) # Batch size 32
        tgt = torch.randint(1, 100, (32, 60)).to(device)
        
        # Warmup (Wake up the GPU)
        with torch.no_grad():
            for _ in range(10):
                _ = model(src, tgt)

        # Measure Time
        start_time = time.time()
        with torch.no_grad():
            for _ in range(200): # Run 200 times to get stable average
                _ = model(src, tgt)
        end_time = time.time()

        avg_time = (end_time - start_time) / 200
        print(f"  -> Avg Latency: {avg_time*1000:.2f} ms")
        return avg_time
        
    except Exception as e:
        print(f"Error benchmarking {model_name}: {e}")
        return 0

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")
    
    # 1. Test Original (Heavy) Model
    t_original = benchmark_model("Original (8 Heads, 256 Dim)", n_heads=8, d_model=256, device=device)
    
    # 2. Test Optimized (Light) Model
    t_optimized = benchmark_model("Optimized (6 Heads, 192 Dim)", n_heads=6, d_model=192, device=device)

    # 3. Calculate Speedup Percentage
    if t_original > 0:
        improvement = ((t_original - t_optimized) / t_original) * 100
        print("\n" + "="*40)
        print(f"🚀 EFFICIENCY GAIN: {improvement:.2f}% FASTER")
        print("="*40)