# Architecture Reference

## Component Interaction Map

```
External Client
      │
      ▼ HTTPS
Cloudflare Tunnel (Zero Trust)
      │
      ├──► api.gmbh.vip ──────► ollama_proxy.py :8000
      │                               │
      │                               ├── key lookup → mode/model
      │                               ├── GPU0 → :11434
      │                               ├── GPU1 → :11435
      │                               ├── GPU2 → :11436
      │                               └── combined → :11434
      │
      └──► vllm.gmbh.vip ────► vllm_proxy.py :8020
                                     │
                                     ├── key lookup → container/model
                                     ├── gpu0 → :8001
                                     ├── gpu1 → :8002
                                     ├── gpu2 → :8003
                                     └── multi → :8004

Internal Admin
      │
      ▼ Browser (LAN or tunnel)
KI-Labor Test-Raum :80
      │
      ├──► /kube/ollama ──► websockify :8081 ──► x11vnc :5998
      │                                               │
      │                                         Xvfb :98
      │                                         ollama_dashboard.py
      │
      └──► /kube/vllm ───► websockify :8082 ──► x11vnc :5997
                                                     │
                                               Xvfb :97
                                               vllm_dashboard.py
```

## GPU State Machine

```
         ┌──────────────┐
    boot │              │
    ────►│    IDLE      │
         │  (no owner)  │
         └──────┬───────┘
                │ gpu-master reads ~/.gpu_master
                │
        ┌───────┴────────┐
        │                │
        ▼                ▼
  ┌──────────┐      ┌──────────┐
  │  OLLAMA  │      │  vLLM    │
  │  ACTIVE  │      │  ACTIVE  │
  │          │      │          │
  │ systemd  │      │ docker   │
  │ services │      │ containers│
  └──────┬───┘      └────┬─────┘
         │               │
         └───────┬────────┘
                 │ user requests switch
                 │
         ┌───────▼───────┐
         │  TRANSITION   │
         │               │
         │ 1. stop all   │
         │ 2. sleep 3s   │
         │ 3. write new  │
         │    ~/.gpu_master│
         │ 4. start new  │
         └───────────────┘
```

## Data Flow: Chat Completion Request

```
POST /v1/chat/completions HTTP/1.1
Host: api.gmbh.vip
Authorization: Bearer sk-xxxxx
Content-Type: application/json

{"model": "gpt-4", "messages": [...]}

        ▼ Cloudflare edge → tunnel → ollama_proxy.py

1. Extract Bearer token
2. Look up key in api_keys.json
   → { mode: "combined", model: "llama3.1:70b" }
3. Override request body: model = "llama3.1:70b"
4. Strip Authorization header
5. Forward to http://localhost:11434/v1/chat/completions

        ▼ Ollama runtime

6. Load model weights (from NVMe cache if warm)
7. Tokenize input
8. CUDA kernel execution across 3 GPUs
   GPU0: layers 0–26   (24 GB VRAM)
   GPU1: layers 27–53  (24 GB VRAM)
   GPU2: layers 54–80  (24 GB VRAM)
9. Detokenize, stream SSE response back

        ▼ ollama_proxy.py → Cloudflare → Client

HTTP/1.1 200 OK
Content-Type: text/event-stream

data: {"choices": [{"delta": {"content": "..."}}]}
```
