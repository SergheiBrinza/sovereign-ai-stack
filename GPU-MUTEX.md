# GPU Mutex — Exclusive Hardware Assignment

## The Problem

Modern CUDA applications reserve GPU memory at startup via `cudaMalloc` and retain it for the process lifetime. When two inference engines start on the same physical GPU:

1. **VRAM exhaustion**: Engine A allocates 20 GB for model weights + KV cache. Engine B attempts the same allocation on the same device → `CUDA_ERROR_OUT_OF_MEMORY`.

2. **NCCL deadlock**: vLLM in tensor-parallel mode uses NCCL for collective operations (all-reduce across GPUs). If Ollama has a NCCL communicator initialized on the same GPU, NCCL's internal mutex enters a deadlock state — both processes hang indefinitely.

3. **Non-deterministic crashes**: `cudaFree` from one process does not flush another process's CUDA context. Memory "freed" by Engine A remains mapped in Engine B's virtual address space until its context is explicitly destroyed. Attempting to access this memory from a third process (e.g., a new Docker container) produces undefined behavior.

## The Solution: Single Writer, Atomic State

```
~/.gpu_master
     │
     ├── "ollama"  →  ollama-combined.service active
     │                vLLM containers stopped
     │
     └── "vllm"   →  vLLM Docker containers active
                     All Ollama services stopped
```

The state file is written atomically using `mv` (POSIX rename semantics), ensuring no reader ever sees a partial write.

## Switch Sequence (Dashboard → GPU Master)

```
User clicks "ACTIVATE vLLM"
         │
         ▼
QThread: GpuSwitchWorker
         │
         ├── POST http://127.0.0.1:9999/systemctl
         │   {action: "stop", service: "ollama-combined.service"}
         │
         ├── POST http://127.0.0.1:9999/systemctl
         │   {action: "stop", service: "ollama.service"}
         │
         ├── sleep(3)   ← CUDA context teardown window
         │
         ├── echo "vllm" > ~/.gpu_master
         │
         └── docker compose up -d
                   │
                   ▼
         vllm-gpu0, vllm-gpu1, vllm-gpu2, vllm-multi
         NVIDIA_VISIBLE_DEVICES=0,1,2 (exclusive)
```

## Boot Sequence

```
systemd target: multi-user.target
         │
         ▼
gpu-master.service (After=network.target ollama.service)
         │
         ├── read ~/.gpu_master
         │
         ├── [if "ollama"]
         │   ├── docker rm -f vllm-* (safety net)
         │   └── systemctl start ollama-combined.service
         │
         └── [if "vllm"]
             ├── systemctl stop ollama-*.service (safety net)
             └── docker compose up -d
```

## Why Not cgroups/MIG?

NVIDIA Multi-Instance GPU (MIG) would be the "correct" enterprise solution for GPU partitioning, but RTX 3090 does not support MIG — it is exclusive to data center GPUs (A100, H100). 

cgroups v2 with `devices.allow` can restrict GPU access per-container but cannot prevent CUDA context retention after container stop, and cannot be applied to systemd services running as the same user.

The mutex approach is simpler, more portable, and has zero overhead compared to hardware partitioning solutions.
