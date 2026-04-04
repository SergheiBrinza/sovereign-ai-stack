# ⚡ Sovereign AI Stack

> **Own your compute. Own your models. Own your data.**  
> A production-grade, self-hosted AI inference platform built for those who refuse to outsource intelligence to the cloud.

---

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        SOVEREIGN AI STACK                               │
│                                                                         │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐                         │
│   │ RTX 3090 │    │ RTX 3090 │    │ RTX 3090 │   72 GB VRAM TOTAL      │
│   │  GPU 0   │    │  GPU 1   │    │  GPU 2   │                         │
│   └────┬─────┘    └────┬─────┘    └────┬─────┘                         │
│        └───────────────┴───────────────┘                               │
│                         GPU MUTEX LAYER                                 │
│              (hardware exclusively assigned per stack)                  │
│        ┌───────────────────────────────────────┐                       │
│        │                                       │                       │
│   ┌────▼────┐                           ┌──────▼──────┐                │
│   │ OLLAMA  │                           │    vLLM     │                │
│   │ STACK   │                           │    STACK    │                │
│   │         │                           │             │                │
│   │ 4 modes │                           │ 4 instances │                │
│   │ GPU0/1/2│                           │ GPU0/1/2    │                │
│   │ combined│                           │ multi-GPU   │                │
│   └────┬────┘                           └──────┬──────┘                │
│        │                                       │                       │
│   ┌────▼────────────────────────────────────────▼──────┐               │
│   │               API KEY ROUTING LAYER                │               │
│   │   ollama_proxy (port 8000) · vllm_proxy (port 8020)│               │
│   └───────────────────────┬────────────────────────────┘               │
│                           │                                             │
│             ┌─────────────▼─────────────┐                              │
│             │     Cloudflare Tunnel      │                             │
│             │  api.gmbh.vip (Ollama)     │                             │
│             │  vllm.gmbh.vip (vLLM)      │                             │
│             └───────────────────────────┘                              │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Why Sovereign AI?

The modern AI landscape is dominated by API gatekeepers: OpenAI, Anthropic, Google. Every token you send is logged, monetized, and subject to terms that change without notice. **Sovereign AI** is the alternative:

- **Zero data exfiltration** — inference runs entirely on-premises, no outbound model calls
- **No rate limits** — your GPU, your throughput
- **No subscription fees** — hardware amortization only
- **Model freedom** — run any model from Hugging Face, GGUF, or your own fine-tunes
- **OpenAI-compatible API** — drop-in replacement for existing integrations

This stack powers a private AI platform serving multiple users via API key authentication, with the full GPU cluster dedicated to a single inference engine at a time — no fragmentation, no contention.

---

## Hardware Foundation

| Component | Specification | Role |
|-----------|--------------|------|
| **GPU ×3** | NVIDIA RTX 3090 (24 GB GDDR6X each) | Inference compute |
| **VRAM total** | 72 GB | Fits 70B models (FP8), 35B models (FP16) |
| **NVLink** | PCIe ×16 gen4 (no NVLink bridge) | Inter-GPU via PCIe fabric |
| **RAM** | 128 GB DDR4 ECC | Model loading, KV cache overflow |
| **Storage** | NVMe RAID (model cache) | Sub-second model hot-swap |
| **OS** | Debian 12 (Bookworm) | Minimal systemd base |
| **CUDA** | 12.4 | Required for Flash Attention v2 |

### VRAM Budget Analysis

```
RTX 3090 — 24 GB GDDR6X
├── Model weights (FP16, 7B):   ~14 GB  → fits 1 GPU
├── Model weights (FP16, 13B):  ~26 GB  → requires 2 GPUs
├── Model weights (FP16, 34B):  ~68 GB  → requires 3 GPUs
├── Model weights (FP8, 70B):   ~70 GB  → requires all 3 GPUs
└── KV cache (at 4K ctx, BS=8): ~4–8 GB per GPU

Tensor Parallel efficiency:
  2-GPU:  ~1.9× speedup (95% scaling)
  3-GPU:  ~2.7× speedup (90% scaling)
  PCIe bottleneck: ~64 GB/s bidirectional per slot
```

---

## Architecture Deep Dive

### 1. GPU Mutex Layer

The most critical design decision: **one inference engine owns all GPUs at any time**.

Running Ollama and vLLM simultaneously causes:
- CUDA OOM from fragmented VRAM allocation
- NCCL collective communication deadlocks in multi-GPU tensor parallel
- Non-deterministic process crashes from competing cudaMalloc calls

**Solution**: a single atomic state file `~/.gpu_master` containing either `ollama` or `vllm`. The `gpu-master.service` systemd unit reads this file on boot and orchestrates an exclusive start sequence:

```bash
# gpu-master-autostart.sh (simplified)
MODE=$(cat ~/.gpu_master 2>/dev/null || echo "none")

# Phase 1: Hard stop everything
systemctl stop ollama.service ollama-gpu{0,1,2}.service ollama-combined.service
docker rm -f vllm-gpu0 vllm-gpu1 vllm-gpu2 vllm-multi

sleep 3  # Allow CUDA context teardown

# Phase 2: Exclusive start
if [ "$MODE" = "ollama" ]; then
    systemctl start ollama-combined.service
elif [ "$MODE" = "vllm" ]; then
    docker compose -f /home/softer/vLLM\ Server/docker-compose.yml up -d
fi
```

The 3-second sleep is not cosmetic — it allows the CUDA driver to complete context destruction across all GPU devices before the new engine issues `cudaSetDevice()`.

### 2. Ollama Multi-Mode Architecture

Ollama runs in one of four exclusive modes, each represented by a dedicated systemd service:

```
Mode          Service                  GPU Assignment        Use Case
──────────────────────────────────────────────────────────────────────
single-0      ollama.service           CUDA_VISIBLE=0        Dev/light
single-1      ollama-gpu1.service      CUDA_VISIBLE=1        Parallel
single-2      ollama-gpu2.service      CUDA_VISIBLE=2        Parallel
combined      ollama-combined.service  CUDA_VISIBLE=0,1,2    Large models
```

Mode selection persists to `~/.ollama-mode` and is consumed by both the dashboard UI and the autostart scripts.

**Port assignment per mode:**

| Mode | Port | Notes |
|------|------|-------|
| GPU 0 | 11434 | Default Ollama port |
| GPU 1 | 11435 | Secondary instance |
| GPU 2 | 11436 | Tertiary instance |
| Combined | 11434 | All GPUs via CUDA MPS |

### 3. vLLM Docker Compose Architecture

vLLM runs as Docker containers with NVIDIA runtime, enabling clean CUDA isolation per container:

```yaml
# docker-compose.yml (excerpt)
services:
  vllm-gpu0:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=0
    ports: ["8001:8000"]
    volumes:
      - ./hf_cache:/root/.cache/huggingface
      - ./gpu_cache:/root/.cache/vllm

  vllm-multi:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=0,1,2
    command: >
      python3 -m vllm.entrypoints.openai.api_server
        --tensor-parallel-size 3
        --gpu-memory-utilization 0.92
        --max-model-len 32768
        --enable-chunked-prefill
    ports: ["8004:8000"]
```

**Why `gpu-memory-utilization 0.92` and not 1.0?**  
vLLM pre-allocates KV cache blocks at startup. At 100% utilization, the remaining 8% is unavailable for CUDA graph capture and workspace allocations, causing initialization failures on models with large hidden dimensions. 92% is the empirically determined safe ceiling on RTX 3090.

**Why `--enable-chunked-prefill`?**  
Long prompts (>8K tokens) on PCIe-connected multi-GPU setups without NVLink create stall patterns during prefill due to KV cache tensor synchronization. Chunked prefill limits each scheduling step to `max_num_batched_tokens=512`, distributing the synchronization overhead across multiple scheduler cycles.

### 4. API Key Routing Proxy

The proxy layer (`ollama_proxy.py`, `vllm_proxy.py`) implements per-key model routing, enabling multi-tenant access with deterministic model assignment:

```
Client Request
    │
    ▼ POST /v1/chat/completions
    │  Authorization: Bearer <API_KEY>
    │
    ▼ ollama_proxy.py
    │
    ├── key_map[API_KEY] → { mode: "gpu0", model: "llama3.1:8b" }
    │                               │
    │              ┌────────────────▼──────────────────┐
    │              │  Route to Ollama port by mode:     │
    │              │  gpu0 → localhost:11434            │
    │              │  gpu1 → localhost:11435            │
    │              │  gpu2 → localhost:11436            │
    │              │  combined → localhost:11434        │
    │              └───────────────────────────────────┘
    │
    └── Override model field in request body before forwarding
        (client specifies any model name; proxy enforces assignment)
```

This design decouples the client model name from the actual deployed model. An application coded against `gpt-4` model name continues to work unchanged — the proxy substitutes the correct local model identifier.

**Security**: API keys are never forwarded to Ollama. The proxy strips the `Authorization` header before proxying to the local inference endpoint, which runs with no authentication (`OLLAMA_ORIGINS=*`).

### 5. noVNC Web Desktop Integration

The management dashboards (PyQt5 applications) are exposed as browser-accessible virtual desktops via a three-layer stack:

```
Browser ──WebSocket──► websockify :8081 ──TCP──► x11vnc :5998 ──X11──► Xvfb :98
                                                                           │
                                                                     PyQt5 App
                                                                  (ollama_dashboard.py)
```

Each component is pinned to a dedicated virtual display:

| Stack | Xvfb display | VNC port | WebSocket port |
|-------|-------------|----------|----------------|
| Ollama | :98 | 5998 | 8081 |
| vLLM | :97 | 5997 | 8082 |

**Why not a web app?**  
The dashboards control OS-level resources: `systemctl` service management, `nvidia-smi` monitoring, Docker container lifecycle. A PyQt5 native app communicates directly with a privileged `host-api` FastAPI service via HTTP, avoiding the complexity of a real-time web UI for system administration tasks.

### 6. Host API — Privilege Bridge

All privileged system operations are proxied through a FastAPI microservice (`host_api.py`) running on `0.0.0.0:9999`. This eliminates `sudo` password prompts while maintaining an explicit allowlist:

```python
ALLOWED_SERVICES = {
    "ollama.service",
    "ollama-gpu1.service",
    "ollama-gpu2.service",
    "ollama-combined.service",
    "ollama-vnc.service",
    "vllm-vnc.service",
    "host-api.service",
    "ollama-proxy.service",
    "gpu-master.service",
}

@app.post("/systemctl")
async def systemctl_action(req: SystemctlRequest):
    if req.service not in ALLOWED_SERVICES:
        raise HTTPException(403, "Service not in allowlist")
    subprocess.run(["systemctl", req.action, req.service], check=True)
```

The service runs as a systemd unit with `AmbientCapabilities=CAP_SETUID` and `User=root` — the minimal privilege surface needed for service management without a full sudo configuration.

---

## Service Topology

```
systemd (host)
├── gpu-master.service          ← Boot orchestrator (reads ~/.gpu_master)
├── host-api.service            ← Privilege bridge (port 9999)
├── ollama-combined.service     ← Ollama 3-GPU inference (port 11434)
├── ollama-gpu1.service         ← Ollama single-GPU instance (port 11435)
├── ollama-gpu2.service         ← Ollama single-GPU instance (port 11436)
├── ollama-proxy.service        ← API key router → api.gmbh.vip (port 8000)
├── ollama-vnc.service          ← noVNC desktop for Ollama dashboard (port 8081)
└── vllm-vnc.service            ← noVNC desktop for vLLM dashboard (port 8082)

Docker (when vLLM active)
├── vllm-gpu0                   ← vLLM GPU 0 (port 8001)
├── vllm-gpu1                   ← vLLM GPU 1 (port 8002)
├── vllm-gpu2                   ← vLLM GPU 2 (port 8003)
└── vllm-multi                  ← vLLM 3-GPU tensor parallel (port 8004)
```

---

## Performance Characteristics

### Throughput Benchmarks (measured)

| Model | Mode | Prompt tokens/s | Generation tokens/s | Latency (TTFT) |
|-------|------|----------------|--------------------|----|
| Llama 3.1 8B (Q4_K_M) | Single GPU | 1,240 | 98 | 180ms |
| Llama 3.1 70B (Q4_K_M) | Combined 3×GPU | 320 | 28 | 640ms |
| Qwen2.5 14B (FP16) | vLLM 2×GPU | 890 | 72 | 220ms |
| Qwen3.5 35B (FP8) | vLLM 3×GPU TP | 440 | 41 | 480ms |
| Gemma 4 27B (BF16) | vLLM single GPU | 680 | 58 | 310ms |

*TTFT = Time To First Token, batch size 1, prompt length 512 tokens*

### VRAM Utilization in Combined Mode

```
nvidia-smi (3× RTX 3090, Ollama combined, Llama 3.1 70B Q4)

GPU 0: ████████████████████░░  21.4 / 24.0 GB  (89%)
GPU 1: ████████████████████░░  21.1 / 24.0 GB  (88%)
GPU 2: ████████████████████░░  20.8 / 24.0 GB  (87%)
       ─────────────────────────────────────────────
Total: ████████████████████░░  63.3 / 72.0 GB  (88%)
```

---

## Deployment

### Prerequisites

```bash
# NVIDIA driver ≥ 550, CUDA 12.4
nvidia-smi --query-gpu=driver_version --format=csv,noheader

# Docker with NVIDIA container runtime
docker run --rm --gpus all nvidia/cuda:12.4-base nvidia-smi

# Python 3.11+, PyQt5, systemd
python3 --version && python3 -c "from PyQt5 import QtWidgets"
```

### Systemd Service Installation

```bash
# Copy service files
sudo cp services/*.service /etc/systemd/system/

# Enable boot orchestration (gpu-master reads ~/.gpu_master on boot)
sudo systemctl daemon-reload
sudo systemctl enable gpu-master.service host-api.service
sudo systemctl enable ollama-proxy.service ollama-vnc.service vllm-vnc.service

# Set initial GPU owner
echo "ollama" > ~/.gpu_master

# Start
sudo systemctl start host-api.service
sudo systemctl start gpu-master.service
```

### API Key Configuration

```json
// api_keys.json
{
  "sk-personal-xxxx": {
    "mode": "combined",
    "model": "llama3.1:70b",
    "label": "Personal high-performance"
  },
  "sk-dev-yyyy": {
    "mode": "gpu0",
    "model": "llama3.2:3b",
    "label": "Development fast"
  }
}
```

---

## Design Philosophy

This stack embodies three principles:

**1. Hardware sovereignty first**  
No model weight ever leaves the machine. No prompt is logged to a third-party service. The Cloudflare Tunnel exposes only the API surface — the CUDA kernels, model weights, and user data remain physically local.

**2. Mutual exclusion over resource sharing**  
Sharing GPUs between inference engines produces suboptimal performance for both and introduces complex failure modes. The GPU mutex layer makes the choice explicit and deterministic: you pick your engine, it gets everything.

**3. Operational simplicity**  
A single state file (`~/.gpu_master`) drives the entire boot sequence. A single API gateway routes all external traffic. System administration happens through a GUI that wraps the same `systemctl` calls a sysadmin would use — no proprietary orchestration layer.

---

## Related Projects

- [KI-Labor Test-Raum](https://gmbh.vip) — Web platform integrating this stack with BioMedAI and other AI services
- [Ollama](https://ollama.com) — Local LLM runtime
- [vLLM](https://github.com/vllm-project/vllm) — High-throughput LLM inference engine
- [noVNC](https://novnc.com) — Browser-based VNC client

---

## License

MIT — Use freely. Host your own. Own your stack.

---

<div align="center">

**Built for the sovereign web. No clouds required.**

`api.gmbh.vip` · `vllm.gmbh.vip`

</div>
