import os
import sys

import socketio
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# ── path setup ────────────────────────────────────────────────
base_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(base_dir)

if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

# Keep imports package-stable for both module and direct script execution.
if __package__:
    from . import realtime_engine  # type: ignore
    from .routes.inference_routes import router as inference_router  # type: ignore
else:
    import realtime_engine  # type: ignore
    from routes.inference_routes import router as inference_router  # type: ignore

# ── Pre-load models once at startup ──────────────────────────
realtime_engine.load_models()

# ── Socket.IO server ─────────────────────────────────────────
sio = socketio.AsyncServer(
    async_mode="asgi",
    cors_allowed_origins="*",
    max_http_buffer_size=50_000_000,  # 50 MB
)

# ── FastAPI app ───────────────────────────────────────────────
app = FastAPI(title="AMAC v2", docs_url=None, redoc_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(inference_router)


# Health-check on a dedicated path (won't clash with static mount)
@app.get("/api/health")
async def health_check():
    return {"status": "AMAC v2 Server Running"}

# Serve the frontend/ folder at /frontend so <script src="frontend/..."> works
app.mount(
    "/frontend",
    StaticFiles(directory=os.path.join(project_root, "frontend")),
    name="frontend",
)

# Serve the project root (index.html) at /  — html=True means "/" returns index.html
app.mount(
    "/",
    StaticFiles(directory=project_root, html=True),
    name="root",
)

# Wrap FastAPI inside the Socket.IO ASGI app
socket_app = socketio.ASGIApp(sio, app)

# ── Socket.IO event handlers ─────────────────────────────────
@sio.event
async def connect(sid, environ):
    print(f"[+] Client connected: {sid}")
    await sio.emit(
        "server_status",
        {"msg": "Connected to AMAC Brain", "status": "online"},
        to=sid,
    )

@sio.event
async def disconnect(sid):
    print(f"[-] Client disconnected: {sid}")

@sio.event
async def stream_data(sid, payload):
    """
    Expects: { blob: <binary ArrayBuffer>, phrase: <string> }
    Returns: analysis_result with visual_score, audio_score, feedback.
    """
    print(f"[*] Received data packet from {sid}")

    if not isinstance(payload, dict):
        print(f"[!] Unexpected payload type: {type(payload)}")
        await sio.emit(
            "analysis_result",
            {"visual_score": 0, "audio_score": 0, "feedback": "Invalid payload format.", "word_diff": []},
            to=sid,
        )
        return

    blob = payload.get("blob")
    phrase = payload.get("phrase", "")

    if blob is None:
        await sio.emit(
            "analysis_result",
            {"visual_score": 0, "audio_score": 0, "feedback": "No data received.", "word_diff": []},
            to=sid,
        )
        return

    visual_score, audio_score, feedback, word_diff = await realtime_engine.analyze_blob(
        blob, phrase
    )

    await sio.emit(
        "analysis_result",
        {
            "visual_score": visual_score,
            "audio_score": audio_score,
            "feedback": feedback,
            "word_diff": word_diff,
        },
        to=sid,
    )

# ── Entrypoint ────────────────────────────────────────────────
if __name__ == "__main__":
    print("[*] Starting AMAC v2 Server on http://0.0.0.0:8000")
    uvicorn.run(socket_app, host="0.0.0.0", port=8000)
