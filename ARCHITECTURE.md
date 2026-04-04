# Architecture Reference

## Component Interaction Map

```
External Client
      │
      ▼ HTTPS
Cloudflare Tunnel (Zero Trust)
      │
      ├──► your-ollama-domain ──► ollama_proxy.py :8000
      │                               │
      │                               ├── key lookup → mode/model
      │                               ├── instance 0 → :11434
      │                               ├── instance 1 → :11435
      │                               ├── instance 2 → :11436
      │                               └── combined   → :11434
      │
      └──► your-vllm-domain ───► vllm_proxy.py :8020
                                     │
                                     ├── key lookup → container/model
                                     ├── instance 0 → :8001
                                     ├── instance 1 → :8002
                                     ├── instance 2 → :8003
                                     └── multi      → :8004

Internal Admin
      │
      ▼ Browser (LAN or tunnel)
Web Dashboard :80
      │
      ├──► /ollama ──► websockify :8081 ──► x11vnc :5998
      │                                         │
      │                                    Xvfb :98
      │                                    ollama_dashboard.py
      │
      └──► /vllm ───► websockify :8082 ──► x11vnc :5997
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
Host: your-domain.com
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
8. CUDA kernel execution (distributed across available GPUs)
9. Detokenize, stream SSE response back

        ▼ ollama_proxy.py → Cloudflare → Client

HTTP/1.1 200 OK
Content-Type: text/event-stream

data: {"choices": [{"delta": {"content": "..."}}]}
```
