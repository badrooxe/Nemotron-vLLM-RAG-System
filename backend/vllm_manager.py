"""
vllm_manager.py — Dual-mode vLLM process lifecycle manager.

In API mode  (IS_API_MODE=True):
  - All lifecycle methods are no-ops (return immediately).
  - get_openai_client() returns an AsyncOpenAI pointing at NVIDIA's API Catalog.
  - health_check() pings the API base URL.

In local mode (IS_LOCAL_MODE=True):
  - Manages two vLLM subprocesses as asyncio subprocesses (chatbot + ingestion).
  - start_chatbot() / start_ingestion_server() launch vLLM, poll /health.
  - swap_to_ingestion() / swap_to_chatbot() orchestrate the stop → start sequence.
  - get_openai_client() returns an AsyncOpenAI pointing at the active local server.

Public API
----------
load()                 → call once at startup (starts chatbot in local mode)
shutdown()             → call at shutdown (stops all subprocesses in local mode)
get_openai_client()    → AsyncOpenAI — always valid for both modes
health_check()         → {"chatbot": bool, "ingestion": bool}
is_chatbot_ready()     → bool
is_ingestion_ready()   → bool
swap_to_ingestion()    → async, stops chatbot, starts ingestion server
swap_to_chatbot()      → async, stops ingestion, starts chatbot
"""

from __future__ import annotations

import asyncio
import logging
import sys
from typing import Any

import httpx
from openai import AsyncOpenAI

from backend.config import (
    CHATBOT_MODEL,
    CHATBOT_PORT,
    INGESTION_MODEL,
    INGESTION_PORT,
    IS_API_MODE,
    IS_LOCAL_MODE,
    MAX_MODEL_LEN,
    NVIDIA_API_BASE_URL,
    NVIDIA_API_KEY,
    is_fp8_local_mode,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

_chatbot_proc: asyncio.subprocess.Process | None = None
_ingestion_proc: asyncio.subprocess.Process | None = None

_chatbot_ready: bool = False
_ingestion_ready: bool = False

# We keep a single AsyncOpenAI client, re-created when the active server changes.
_openai_client: AsyncOpenAI | None = None


# ---------------------------------------------------------------------------
# vLLM command-line flag builders
# ---------------------------------------------------------------------------

def _build_vllm_args(
    model: str,
    port: int,
    max_num_seqs: int,
) -> list[str]:
    """
    Build the vllm serve command for the given model.

    Chooses between NVFP4 and FP8 quantization based on the model name.
    """
    use_fp8 = "FP8" in model.upper() or is_fp8_local_mode()

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--port", str(port),
        "--host", "0.0.0.0",
        "--trust-remote-code",
        "--mamba-ssm-cache-dtype", "float32",
        "--max-num-seqs", str(max_num_seqs),
    ]

    if use_fp8:
        cmd += [
            "--quantization", "fp8",
            "--max-model-len", "16384",
        ]
    else:
        cmd += [
            "--quantization", "modelopt_fp4",
            "--max-model-len", str(MAX_MODEL_LEN),
        ]

    return cmd


# ---------------------------------------------------------------------------
# Process management helpers
# ---------------------------------------------------------------------------

async def _start_server(
    model: str,
    port: int,
    max_num_seqs: int,
    label: str,
    health_timeout: int = 300,
    health_poll_interval: float = 3.0,
) -> asyncio.subprocess.Process:
    """
    Launch a vLLM server process and wait until its /health endpoint is ready.
    Raises RuntimeError if the server doesn't become healthy within *health_timeout* seconds.
    """
    cmd = _build_vllm_args(model, port, max_num_seqs)
    logger.info("[%s] Starting vLLM: %s", label, " ".join(cmd))

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,  # merge stderr into stdout for easier logging
    )
    logger.info("[%s] vLLM PID=%d", label, proc.pid)

    # Poll /health until ready or timeout
    health_url = f"http://127.0.0.1:{port}/health"
    elapsed = 0.0

    async with httpx.AsyncClient(timeout=5.0) as client:
        while elapsed < health_timeout:
            await asyncio.sleep(health_poll_interval)
            elapsed += health_poll_interval

            # Check if process died
            if proc.returncode is not None:
                raise RuntimeError(
                    f"vLLM {label} exited prematurely with code {proc.returncode}"
                )

            try:
                resp = await client.get(health_url)
                if resp.status_code == 200:
                    logger.info("[%s] vLLM is healthy (%.0fs).", label, elapsed)
                    return proc
            except (httpx.ConnectError, httpx.ReadTimeout):
                pass  # not ready yet

    raise RuntimeError(
        f"vLLM {label} did not become healthy within {health_timeout}s."
    )


async def _stop_server(
    proc: asyncio.subprocess.Process | None,
    label: str,
    wait_timeout: int = 30,
) -> None:
    """
    Gracefully stop a vLLM server:  SIGTERM → wait *wait_timeout*s → SIGKILL.
    """
    if proc is None or proc.returncode is not None:
        return

    logger.info("[%s] Sending SIGTERM to PID=%d…", label, proc.pid)
    try:
        proc.terminate()
    except ProcessLookupError:
        return

    try:
        await asyncio.wait_for(proc.wait(), timeout=wait_timeout)
        logger.info("[%s] Process exited cleanly.", label)
    except asyncio.TimeoutError:
        logger.warning("[%s] Graceful shutdown timed out — sending SIGKILL.", label)
        try:
            proc.kill()
            await proc.wait()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# OpenAI client factory
# ---------------------------------------------------------------------------

def _make_client(base_url: str, api_key: str) -> AsyncOpenAI:
    return AsyncOpenAI(base_url=base_url, api_key=api_key)


def get_openai_client() -> AsyncOpenAI:
    """
    Return the AsyncOpenAI client for the current active inference endpoint.
    Always valid — will raise if called before load() in local mode.
    """
    global _openai_client
    if _openai_client is None:
        if IS_API_MODE:
            _openai_client = _make_client(NVIDIA_API_BASE_URL, NVIDIA_API_KEY)
        else:
            _openai_client = _make_client(
                f"http://127.0.0.1:{CHATBOT_PORT}/v1", api_key="not-required"
            )
    return _openai_client


def _set_client_port(port: int) -> None:
    """Replace the OpenAI client to point at a new port."""
    global _openai_client
    _openai_client = _make_client(
        f"http://127.0.0.1:{port}/v1", api_key="not-required"
    )


# ---------------------------------------------------------------------------
# Public: chatbot lifecycle
# ---------------------------------------------------------------------------

async def start_chatbot() -> None:
    """Start the chatbot vLLM server.  No-op in API mode."""
    global _chatbot_proc, _chatbot_ready

    if IS_API_MODE:
        return

    if _chatbot_ready and _chatbot_proc and _chatbot_proc.returncode is None:
        logger.info("Chatbot server already running.")
        return

    _chatbot_proc = await _start_server(
        CHATBOT_MODEL, CHATBOT_PORT, max_num_seqs=16, label="chatbot"
    )
    _chatbot_ready = True
    _set_client_port(CHATBOT_PORT)


async def stop_chatbot() -> None:
    """Stop the chatbot vLLM server.  No-op in API mode."""
    global _chatbot_proc, _chatbot_ready

    if IS_API_MODE:
        return

    await _stop_server(_chatbot_proc, label="chatbot")
    _chatbot_proc = None
    _chatbot_ready = False


# ---------------------------------------------------------------------------
# Public: ingestion lifecycle
# ---------------------------------------------------------------------------

async def start_ingestion_server() -> None:
    """Start the ingestion vLLM server.  No-op in API mode."""
    global _ingestion_proc, _ingestion_ready

    if IS_API_MODE:
        return

    if _ingestion_ready and _ingestion_proc and _ingestion_proc.returncode is None:
        logger.info("Ingestion server already running.")
        return

    _ingestion_proc = await _start_server(
        INGESTION_MODEL, INGESTION_PORT, max_num_seqs=8, label="ingestion"
    )
    _ingestion_ready = True
    _set_client_port(INGESTION_PORT)


async def stop_ingestion_server() -> None:
    """Stop the ingestion vLLM server.  No-op in API mode."""
    global _ingestion_proc, _ingestion_ready

    if IS_API_MODE:
        return

    await _stop_server(_ingestion_proc, label="ingestion")
    _ingestion_proc = None
    _ingestion_ready = False


# ---------------------------------------------------------------------------
# Public: swap between servers
# ---------------------------------------------------------------------------

async def swap_to_ingestion() -> None:
    """
    Stop chatbot server → start ingestion server.
    No-op in API mode (both use the same remote endpoint).
    """
    if IS_API_MODE:
        return
    logger.info("Swapping to ingestion server…")
    await stop_chatbot()
    await start_ingestion_server()


async def swap_to_chatbot() -> None:
    """
    Stop ingestion server → start chatbot server.
    No-op in API mode.
    """
    if IS_API_MODE:
        return
    logger.info("Swapping back to chatbot server…")
    await stop_ingestion_server()
    await start_chatbot()


# ---------------------------------------------------------------------------
# Public: status queries
# ---------------------------------------------------------------------------

def is_chatbot_ready() -> bool:
    """True if chatbot is ready to serve requests."""
    if IS_API_MODE:
        return True  # assume API is always available
    return _chatbot_ready and _chatbot_proc is not None and _chatbot_proc.returncode is None


def is_ingestion_ready() -> bool:
    """True if ingestion server is running."""
    if IS_API_MODE:
        return True
    return _ingestion_ready and _ingestion_proc is not None and _ingestion_proc.returncode is None


# ---------------------------------------------------------------------------
# Public: health check
# ---------------------------------------------------------------------------

async def health_check() -> dict[str, bool]:
    """
    Ping the active server(s) and return readiness flags.

    Returns {"chatbot": bool, "ingestion": bool}
    """
    if IS_API_MODE:
        # Ping NVIDIA API Catalog via the standard /models endpoint
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    NVIDIA_API_BASE_URL.rstrip("/") + "/models",
                    headers={"Authorization": f"Bearer {NVIDIA_API_KEY}"},
                )
            ok = resp.status_code < 500
        except Exception:
            ok = False
        return {"chatbot": ok, "ingestion": ok}

    results: dict[str, bool] = {"chatbot": False, "ingestion": False}
    async with httpx.AsyncClient(timeout=3.0) as client:
        if _chatbot_proc and _chatbot_proc.returncode is None:
            try:
                r = await client.get(f"http://127.0.0.1:{CHATBOT_PORT}/health")
                results["chatbot"] = r.status_code == 200
            except Exception:
                pass

        if _ingestion_proc and _ingestion_proc.returncode is None:
            try:
                r = await client.get(f"http://127.0.0.1:{INGESTION_PORT}/health")
                results["ingestion"] = r.status_code == 200
            except Exception:
                pass

    return results


# ---------------------------------------------------------------------------
# Public: startup / shutdown
# ---------------------------------------------------------------------------

async def load() -> None:
    """
    Called once at FastAPI startup.
    In local mode: starts the chatbot vLLM server.
    In API mode:   verifies the API key is set.
    """
    if IS_API_MODE:
        if not NVIDIA_API_KEY:
            logger.warning(
                "INFERENCE_MODE=nvidia_api but NVIDIA_API_KEY is empty. "
                "API calls will fail."
            )
        else:
            logger.info("API mode active. NVIDIA API Catalog endpoint: %s", NVIDIA_API_BASE_URL)
        return

    logger.info("Local mode: starting chatbot vLLM server…")
    await start_chatbot()


async def shutdown() -> None:
    """
    Called at FastAPI shutdown.
    Gracefully terminates all running vLLM subprocesses.
    """
    if IS_API_MODE:
        return

    logger.info("Shutting down vLLM subprocesses…")
    await asyncio.gather(
        stop_chatbot(),
        stop_ingestion_server(),
        return_exceptions=True,
    )
    logger.info("All vLLM subprocesses stopped.")
