# Sovereign AI Stack

> **Your hardware. Your models. Your data. No cloud required.**  
> A self-hosted AI inference platform, running in production on my workstation for 2+ years.  
> Works on any GPU hardware, from gaming cards to data center accelerators.

---

## Run it on anything

The stack does not care what you run it on. Whether you have a gaming rig under your desk, an Apple Silicon workstation, or a rack-mounted NVIDIA accelerator, the architecture is the same. One command. Full inference. Zero external dependencies.

<table>
<tr>
<td align="center" width="33%">
<img src="images/dgx.png" alt="NVIDIA DGX Spark" width="220"/>
<br/>
<b>NVIDIA DGX Spark</b><br/>
<sub>GB10 Grace Blackwell · 128 GB unified memory<br/>Enterprise-grade on-premises AI compute</sub>
</td>
<td align="center" width="33%">
<img src="images/mac.png" alt="Apple Mac Studio" width="220"/>
<br/>
<b>Apple Mac Studio</b><br/>
<sub>M4 Max / Ultra · up to 192 GB unified memory<br/>Silent, efficient, powerful</sub>
</td>
<td align="center" width="33%">
<img src="images/carte.png" alt="NVIDIA Tesla / RTX" width="220"/>
<br/>
<b>Any NVIDIA GPU</b><br/>
<sub>Gaming · Workstation · Data center<br/>RTX 3090 · A100 · H100 · Tesla</sub>
</td>
</tr>
</table>

> **Tested on 3× RTX 3090 (72 GB VRAM) running in production for 2+ years without incident.**  
> The same setup runs identically on a single consumer GPU or a multi-node cluster.

---

## What it is

A complete, self-contained AI inference stack you own end-to-end:

- **Ollama** runtime for fast local inference with automatic model management
- **vLLM** with tensor-parallel multi-GPU support for maximum throughput
- **GPU Mutex**, hardware exclusively assigned to one engine at a time, no fragmentation
- **API Key Router**, multi-tenant access with per-key model assignment
- **OpenAI-compatible API**, drop-in replacement, no code changes in your apps
- **noVNC Web Dashboard**, manage everything from a browser, no SSH needed
- **Cloudflare Tunnel**, expose your private API to the internet with zero open ports

---

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        SOVEREIGN AI STACK                               │
│                                                                         │
│         Your hardware, 1 GPU, 4 GPUs, Apple Silicon, DGX              │
│      ┌──────────────────────────────────────────────────────┐          │
│      │   gaming card · workstation · server · unified memory │          │
│      └─────────────────────────┬────────────────────────────┘          │
│                                │                                        │
│                    GPU MUTEX LAYER                                      │
│           (hardware exclusively assigned per stack)                     │
│        ┌──────────────────────────────────┐                            │
│        │                                  │                            │
│   ┌────▼────┐                      ┌──────▼──────┐                     │
│   │ OLLAMA  │                      │    vLLM     │                     │
│   │  STACK  │                      │    STACK    │                     │
│   │         │                      │             │                     │
│   │ 4 modes │                      │ 4 instances │                     │
│   │ per GPU │                      │ tensor par. │                     │
│   └────┬────┘                      └──────┬──────┘                     │
│        │                                  │                            │
│   ┌────▼──────────────────────────────────▼──────┐                    │
│   │              API KEY ROUTING LAYER            │                    │
│   │  ollama_proxy :8000  ·  vllm_proxy :8020      │                    │
│   └───────────────────────┬───────────────────────┘                    │
│                           │                                            │
│             ┌─────────────▼─────────────┐                             │
│             │      Cloudflare Tunnel     │                             │
│             │   (optional, zero-config)  │                             │
│             └───────────────────────────┘                             │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Why sovereign?

The modern AI landscape is dominated by API gatekeepers. Every token you send is logged, monetized, and subject to terms that change without notice.

| | Cloud API | Sovereign AI Stack |
|--|-----------|-------------------|
| **Data privacy** | Sent to third-party servers | Never leaves your machine |
| **Cost** | Per-token billing, scales with usage | Hardware amortization only |
| **Rate limits** | Hard caps, burst penalties | Your GPU, your throughput |
| **Model freedom** | Vendor-approved models only | Any model, any fine-tune |
| **Availability** | Dependent on provider uptime | You control the uptime |
| **API compatibility** | OpenAI format | OpenAI-compatible, drop-in |

---

## Architecture Deep Dive

### 1. GPU Mutex, Exclusive Hardware Assignment

The most critical design decision: **one inference engine owns all GPUs at any time**.

Running Ollama and vLLM simultaneously causes:
- CUDA OOM from fragmented VRAM allocation
- NCCL collective communication deadlocks in tensor-parallel mode
- Non-deterministic process crashes from competing `cudaMalloc` calls

**Solution**: a single atomic state file `~/.gpu_master` containing either `ollama` or `vllm`. A boot orchestration service reads this on startup and runs an exclusive start sequence:

```bash
# gpu-master-autostart.sh (simplified)
MODE=$(cat ~/.gpu_master 2>/dev/null || echo "none")

# Phase 1: Hard stop everything
systemctl stop ollama.service ollama-combined.service
docker rm -f vllm-gpu0 vllm-gpu1 vllm-gpu2 vllm-multi

sleep 3  # Allow CUDA context teardown

# Phase 2: Exclusive start
if [ "$MODE" = "ollama" ]; then
    systemctl start ollama-combined.service
elif [ "$MODE" = "vllm" ]; then
    docker compose up -d
fi
```

The 3-second sleep allows the CUDA driver to complete context destruction across all GPU devices before the new engine calls `cudaSetDevice()`.

### 2. Ollama Multi-Mode Architecture

Each GPU can run an independent Ollama instance, or all GPUs combine into a single high-capacity instance. Modes are represented as dedicated systemd services, switching is atomic and persisted across reboots.

```
Mode        GPU Assignment          Use Case
────────────────────────────────────────────────────────────
single      One dedicated GPU       Fast responses, low latency
parallel    Each GPU independent    Serve multiple users simultaneously
combined    All GPUs as one         Large models that exceed single-GPU VRAM
```

The active mode is stored in a plain text file and read by the boot orchestrator, no daemon, no database, no cluster state.

### 3. vLLM Docker Architecture

vLLM runs as Docker containers with NVIDIA runtime, clean CUDA isolation per container:

```yaml
services:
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
```

**Why `0.92` and not `1.0`?**  
vLLM pre-allocates KV cache at startup. At 100%, workspace allocations for CUDA graph capture fail. 92% is the empirically determined safe ceiling across multiple GPU generations.

### 4. API Key Routing

```
POST /v1/chat/completions
Authorization: Bearer sk-xxxxx
{"model": "gpt-4", "messages": [...]}
          │
          ▼  ollama_proxy.py
          │
          ├── lookup key → { mode: "combined", model: "llama3.1:70b" }
          ├── override model field in request body
          ├── strip Authorization header
          └── forward to localhost:11434
```

Per-key model assignment, clients stay coded against any model name, proxy enforces the actual deployed model. API keys never reach the inference backend.

### 5. noVNC Web Management

PyQt5 desktop dashboards served as browser-accessible virtual desktops:

```
Browser ─WebSocket─► websockify :8081 ─TCP─► x11vnc :5998 ─X11─► Xvfb :98
                                                                      │
                                                                 PyQt5 Dashboard
```

| Stack | Xvfb | VNC | WebSocket |
|-------|------|-----|-----------|
| Ollama | :98 | 5998 | 8081 |
| vLLM | :97 | 5997 | 8082 |

### 6. Host API, Privilege Bridge

All privileged operations proxied through a FastAPI microservice, eliminating `sudo` while maintaining an explicit allowlist:

```python
ALLOWED_SERVICES = {
    "ollama.service", "ollama-combined.service",
    "ollama-vnc.service", "vllm-vnc.service",
    "host-api.service", "ollama-proxy.service",
}

@app.post("/systemctl")
async def systemctl_action(req: SystemctlRequest):
    if req.service not in ALLOWED_SERVICES:
        raise HTTPException(403, "Service not in allowlist")
    subprocess.run(["systemctl", req.action, req.service], check=True)
```

---

## Performance

### Throughput Benchmarks

| Model | Inference Engine | Tokens/s (gen) | TTFT |
|-------|-----------------|----------------|------|
| Llama 3.1 8B (Q4_K_M) | Ollama, 1× GPU | 98 | 180ms |
| Llama 3.1 70B (Q4_K_M) | Ollama, 3× GPU | 28 | 640ms |
| Qwen2.5 14B (FP16) | vLLM, 2× GPU | 72 | 220ms |
| Qwen3.5 35B (FP8) | vLLM TP3 | 41 | 480ms |
| Gemma 4 27B (BF16) | vLLM, 1× GPU | 58 | 310ms |

*TTFT = Time To First Token, batch size 1, 512-token prompt. Measured on 3× RTX 3090.*

---

## Service Topology

```
systemd (host)
├── gpu-master.service       ← Boot orchestrator, reads ~/.gpu_master, starts the right stack
├── host-api.service         ← Privilege bridge, systemctl/nvidia-smi without sudo
├── ollama-*.service         ← One service per mode (single / combined), only one active
├── ollama-proxy.service     ← API key router, OpenAI-compatible endpoint
├── ollama-vnc.service       ← noVNC desktop: Ollama dashboard in the browser
└── vllm-vnc.service         ← noVNC desktop: vLLM dashboard in the browser

Docker (when vLLM active)
├── vllm-single-*            ← One container per GPU, isolated CUDA context
└── vllm-multi               ← All GPUs, tensor-parallel mode
```

Every component is a standard systemd unit or Docker container. No custom orchestrator, no sidecar processes, no hidden state. The entire stack can be inspected with `systemctl status` and `docker ps`.

---

## Requirements

| Dependency | Minimum | Notes |
|------------|---------|-------|
| OS | Linux (systemd) | Debian 12+ / Ubuntu 22.04+ recommended |
| GPU | Any CUDA-capable | NVIDIA driver ≥ 550, CUDA 12.x |
| Docker | 24.0+ | With [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) |
| Python | 3.11+ | PyQt5, FastAPI, Flask |
| Ollama | Latest | [ollama.com](https://ollama.com) |
| RAM | 16 GB+ | More improves model load times |

> Apple Silicon (Mac Studio / Mac Pro) is supported via the Ollama Metal backend.  
> vLLM requires CUDA, use Ollama-only mode on Apple hardware.

## Usage

Once deployed, the stack exposes a standard OpenAI-compatible API. Any existing integration works without modification:

```bash
# Chat completion, drop-in OpenAI replacement
curl https://your-server/v1/chat/completions \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.1:70b",
    "messages": [{"role": "user", "content": "Explain tensor parallelism"}],
    "stream": true
  }'
```

```python
# Works with the official OpenAI Python SDK, zero code changes
from openai import OpenAI

client = OpenAI(
    base_url="https://your-server/v1",
    api_key="YOUR_API_KEY"
)

response = client.chat.completions.create(
    model="llama3.1:70b",
    messages=[{"role": "user", "content": "Hello"}]
)
```

Each API key is independently routed to a specific model and inference backend. Users never see or interact with the underlying infrastructure, they get a clean API endpoint and a key.

---

## Design Philosophy

**Hardware sovereignty first**, no model weight ever leaves the machine. No prompt is logged to a third-party service.

**Mutual exclusion over resource sharing**, sharing GPUs between inference engines produces fragmented performance and complex failure modes. The GPU mutex makes the choice explicit and deterministic.

**Operational simplicity**, one state file drives the entire boot sequence. One API gateway routes all traffic. System administration through a GUI that wraps standard `systemctl` calls, no proprietary orchestration layer, no vendor lock-in.

---

## Related

- [Ollama](https://ollama.com) · [vLLM](https://github.com/vllm-project/vllm) · [noVNC](https://novnc.com)

---

## License

MIT, Use freely. Host your own. Own your stack.

---

<div align="center">

**Built for the sovereign web. 2+ years in production. No clouds required.**

</div>

---

Author: Serghei Brinza, AI engineer. Other projects: [github.com/SergheiBrinza](https://github.com/SergheiBrinza)
