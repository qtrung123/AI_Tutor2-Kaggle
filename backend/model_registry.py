"""Generic model registry: public model IDs mapped to allowlisted Ollama runtime references.

Every generation surface (Study Session chat, Quiz, Summary, Flashcards) resolves its model through
`resolve_generation_model` and never touches an Ollama runtime reference directly. Adding another
future model only requires a new `ModelSpec` entry in `_BUILT_INS` below with `enabled=True` and a
real `ollama_model` reference (either an `hf.co/<repo>:<quant>` GGUF reference or a plain Ollama
library reference such as `gemma3:12b-it-q4_K_M`) - no other file needs to change.

The active generation models are Qwen 2.5 7B (default), Gemma 3 12B, Llama 3.1 8B, Mistral 7B v0.3
and Phi-3.5 Mini 3.8B. Only Qwen (the default) is pulled and warmed at Kaggle/Colab startup; every
other one - and any future entry - is "configured" (offered in the Study
Session selector, resolvable, persisted with generated artifacts) but "lazy": it is pulled on demand,
the first time it is actually selected and used, via `prepare_generation_model`. DeepSeek R1 14B and
GLM-4 9B are temporarily inactive (`enabled=False`): never offered, never resolved for new
generation and never pulled, even if an operator still lists them; their entries stay so artifacts
generated earlier keep a recognizable model (see `describe_generation_model`). `_pull_model` below pulls it with the same
Kaggle-safe mechanism as `pull_model()` in deployment/start_kaggle.sh: any `hf.co/*` reference is
pulled with the `ollama` CLI's `--insecure` flag first (Ollama can otherwise refuse the Hugging Face
-> CDN redirect) and falls back to a plain `ollama pull` if that fails; every other reference
(official Ollama library models) is pulled directly through the HTTP API. See
`deployment/start_kaggle.sh` for the startup/preload split.
"""
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, replace

import httpx
from backend.llm_backend import vllm_model_for, vllm_model_ready
from config import (
    CHAT_MODEL, DEFAULT_GENERATION_MODEL, GENERATION_MODEL_EXCLUSIVE, GENERATION_MODELS, LLM_BACKEND, OLLAMA_BASE_URL,
    QUIZ_VALIDATION_MODEL, VLLM_BASE_URL, VLLM_MODEL,
)


def _parse_reference(reference: str) -> tuple[str, str | None]:
    """Split an Ollama runtime reference into (short display name, quantization)."""
    reference = str(reference or "").strip()
    name, _, quantization = reference.rpartition(":")
    if not name or "/" in quantization:  # no tag ("bge-m3"), or the colon belonged to a host:port
        name, quantization = reference, ""
    name = name.rsplit("/", 1)[-1]
    name = re.sub(r"[-_.]gguf$", "", name, flags=re.IGNORECASE)
    return name or reference, quantization or None


@dataclass(frozen=True)
class ModelSpec:
    """One generation model the registry knows about.

    `ollama_model` is the exact runtime reference sent to Ollama (`ollama pull` / `ChatOllama(model=...)`).
    `quantization` is derived from that reference rather than hand-maintained, so it can't drift from
    what actually runs. A disabled entry (e.g. an unreleased model kept as a placeholder) is never
    offered by `list_generation_models` and never resolves, even if an operator lists its id in
    OLLAMA_GENERATION_MODELS.
    """
    model_id: str
    display_name: str
    ollama_model: str
    enabled: bool = True

    @property
    def quantization(self) -> str | None:
        return _parse_reference(self.ollama_model)[1] if self.ollama_model else None


QWEN_OLLAMA_MODEL = "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"
QWEN_3B_OLLAMA_MODEL = os.getenv(
    "OLLAMA_QWEN_3B_MODEL",
    "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M",
)
# The second chat/Quiz model compared against Qwen2.5-7B: pulled from Hugging Face by Ollama
# exactly like the Qwen model above (hf.co/<repo>:<quant>, see deployment/start_kaggle.sh).
DEEPSEEK_R1_14B_OLLAMA_MODEL = os.getenv(
    "OLLAMA_DEEPSEEK_R1_14B_MODEL",
    "hf.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF:Q4_K_M",
)
# The Qwen3 entries are kept resolvable (but no longer offered in quiz model selection, and no
# longer configured by the Colab notebook or start_kaggle.sh) so that quizzes generated earlier keep
# a readable model name and any external deployment that still sets
# OLLAMA_GENERATION_MODELS/OLLAMA_QUIZ_DEFAULT_GENERATION_MODEL to qwen3-4b/qwen3-8b keeps working.
QWEN3_4B_OLLAMA_MODEL = os.getenv(
    "OLLAMA_QWEN3_4B_MODEL",
    "hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M",
)
QWEN3_8B_OLLAMA_MODEL = os.getenv(
    "OLLAMA_QWEN3_8B_MODEL",
    "hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M",
)
# Configured, lazily-pulled models: never downloaded/warmed at Kaggle startup (only Qwen is). Each
# is pulled on demand, the first time it is actually selected and used - see `ensure_model_prepared`.
# Official Ollama library references (not Hugging Face GGUF), pulled exactly as published by Ollama.
GEMMA3_12B_OLLAMA_MODEL = os.getenv("OLLAMA_GEMMA3_12B_MODEL", "gemma3:12b-it-q4_K_M")
GLM4_9B_OLLAMA_MODEL = os.getenv("OLLAMA_GLM4_9B_MODEL", "glm4:9b-chat-q4_K_M")
# Thesis-evaluation models, also official Ollama library Q4_K_M references and also lazy.
LLAMA31_8B_OLLAMA_MODEL = os.getenv("OLLAMA_LLAMA31_8B_MODEL", "llama3.1:8b-instruct-q4_K_M")
# The explicit v0.3 tag: Ollama's untagged-version "mistral:7b-instruct-q4_K_M" still serves older (v0.2-size)
# weights, which would be recorded and exported as "Mistral 7B v0.3".
MISTRAL_7B_OLLAMA_MODEL = os.getenv("OLLAMA_MISTRAL_7B_MODEL", "mistral:7b-instruct-v0.3-q4_K_M")
PHI35_MINI_OLLAMA_MODEL = os.getenv("OLLAMA_PHI35_MINI_MODEL", "phi3.5:3.8b-mini-instruct-q4_K_M")
_BUILT_INS: dict[str, ModelSpec] = {
    "qwen-2.5-7b": ModelSpec("qwen-2.5-7b", "Qwen 2.5 7B", QWEN_OLLAMA_MODEL),
    "qwen-2.5-3b": ModelSpec("qwen-2.5-3b", "Qwen 2.5 3B", QWEN_3B_OLLAMA_MODEL),
    # Temporarily inactive (historical artifacts only): see the module docstring.
    "deepseek-r1-14b": ModelSpec("deepseek-r1-14b", "DeepSeek R1 Distill Qwen 14B", DEEPSEEK_R1_14B_OLLAMA_MODEL, enabled=False),
    "qwen3-4b": ModelSpec("qwen3-4b", "Qwen3 4B", QWEN3_4B_OLLAMA_MODEL),
    "qwen3-8b": ModelSpec("qwen3-8b", "Qwen3 8B", QWEN3_8B_OLLAMA_MODEL),
    "gemma3-12b": ModelSpec("gemma3-12b", "Gemma 3 12B", GEMMA3_12B_OLLAMA_MODEL),
    "glm4-9b": ModelSpec("glm4-9b", "GLM-4 9B", GLM4_9B_OLLAMA_MODEL, enabled=False),
    "llama3.1-8b": ModelSpec("llama3.1-8b", "Llama 3.1 8B", LLAMA31_8B_OLLAMA_MODEL),
    "mistral-7b": ModelSpec("mistral-7b", "Mistral 7B v0.3", MISTRAL_7B_OLLAMA_MODEL),
    "phi3.5-mini": ModelSpec("phi3.5-mini", "Phi-3.5 Mini 3.8B", PHI35_MINI_OLLAMA_MODEL),
}


def _registry() -> dict[str, ModelSpec]:
    registry = dict(_BUILT_INS)
    # Compatibility: an actual OLLAMA_CHAT_MODEL gets the default public ID.
    registry["qwen-2.5-7b"] = replace(registry["qwen-2.5-7b"], ollama_model=CHAT_MODEL)
    for index, configured in enumerate(GENERATION_MODELS, start=1):
        if configured in registry:
            continue
        if configured == QWEN_OLLAMA_MODEL:
            registry["qwen-2.5-7b"] = replace(registry["qwen-2.5-7b"], ollama_model=configured)
        else:
            # Runtime references may be configured without manually-created aliases.
            public_id = f"configured-model-{index}"
            registry[public_id] = ModelSpec(public_id, f"Configured model {index}", configured)
    return registry


def _configured_ids() -> list[str]:
    registry = _registry()
    ids = []
    for configured in GENERATION_MODELS:
        if configured in registry and registry[configured].enabled:
            ids.append(configured)
        else:
            ids.extend(
                spec.model_id for spec in registry.values()
                if spec.enabled and spec.ollama_model and spec.ollama_model == configured
            )
    return list(dict.fromkeys(ids)) or ["qwen-2.5-7b"]


def resolve_generation_model(model_id: str | None) -> str:
    selected = model_id or DEFAULT_GENERATION_MODEL
    registry = _registry()
    spec = registry.get(selected)
    if spec is None or not spec.enabled or not spec.ollama_model or selected not in _configured_ids():
        raise ValueError("model_id is not an allowed generation model.")
    return spec.ollama_model


def view_model_id(model_id: str | None) -> str | None:
    """The public model id a model-scoped read filters by (None when not given: every model).

    Any registered model is accepted, whether or not this deployment offers it for generation, so
    work a model made earlier stays readable; an unknown id raises ValueError (HTTP 400)."""
    selected = str(model_id or "").strip()
    if not selected:
        return None
    if selected not in _registry():
        raise ValueError("model_id is not a known generation model.")
    return selected


def generation_model_label(model_id: str | None) -> str:
    """Display name of a public model id ("Gemma 3 12B"); the id itself when it is not registered."""
    selected = model_id or DEFAULT_GENERATION_MODEL
    spec = _registry().get(selected)
    return spec.display_name if spec else selected


def list_generation_models() -> list[dict]:
    registry = _registry()
    return [{"id": model_id, "label": registry[model_id].display_name, "default": model_id == DEFAULT_GENERATION_MODEL,
             "ready": _is_installed(registry[model_id].ollama_model)} for model_id in _configured_ids()]


def describe_generation_model(ollama_model: str) -> dict:
    """Public description of the model that ACTUALLY ran a generation, from its runtime reference.

    `ollama_model` is the reference the backend passed to Ollama (what resolve_generation_model
    returned), so the name comes from the model used, never from anything the client typed. The
    runtime reference itself stays private: "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"
    becomes {"model_id": "qwen-2.5-7b", "name": "Qwen2.5-7B-Instruct", "quantization": "Q4_K_M"}.
    `model_id` is None for a runtime reference that has no registry entry. When several ids share the
    reference (OLLAMA_CHAT_MODEL also rebinds qwen-2.5-7b), a configured id wins, so a local Qwen 2.5 3B
    setup records "qwen-2.5-3b"; otherwise the first registry match, as before.
    """
    reference = str(ollama_model or "").strip()
    name, quantization = _parse_reference(reference)
    matches = [spec.model_id for spec in _registry().values() if spec.ollama_model and spec.ollama_model == reference]
    configured = set(_configured_ids()) if len(matches) > 1 else set()
    public_id = next((model_id for model_id in matches if model_id in configured), matches[0] if matches else None)
    return {"model_id": public_id, "name": name or reference, "quantization": quantization}


def _is_installed(model: str) -> bool:
    if LLM_BACKEND == "vllm":
        # Served by the vLLM server (loaded once at its startup), never by Ollama.
        try:
            vllm_model_for(model)
        except ValueError:
            return False
        return vllm_model_ready()
    try:
        with httpx.Client(timeout=3) as client:
            names = {item.get("name") for item in client.get(f"{OLLAMA_BASE_URL}/api/tags").json().get("models", [])}
        return model in names or f"{model}:latest" in names
    except httpx.HTTPError:
        return False


def _run_ollama_pull_cli(*args: str) -> None:
    """Run `ollama pull <args>` as an argv list (never shell=True) and raise on failure.

    Raises `subprocess.SubprocessError` (a non-zero exit or a timeout) or `OSError` (the `ollama`
    binary is missing) - never caught here to substitute another model.
    """
    print(f"[model-prepare] ollama pull {' '.join(args)}")
    subprocess.run(["ollama", "pull", *args], check=True, capture_output=True, text=True, timeout=900)


def _pull_model(model: str, client: httpx.Client) -> None:
    """Pull `model`, generically: the reference shape alone decides the mechanism, so no model gets
    model-specific handling (DeepSeek included).

    A `hf.co/*` reference goes through the exact same Kaggle-safe path as `pull_model()` in
    deployment/start_kaggle.sh: on Kaggle's Ollama 0.34.2, the HTTP API's `"insecure": true` is not
    equivalent to the CLI's `--insecure` flag (Ollama can still refuse the Hugging Face -> CDN
    redirect, "blocked redirect to a different host"), so the real `ollama` CLI is used - `ollama
    pull --insecure <model>` first and, only if that fails, `ollama pull <model>` once more, with no
    `shell=True`. Any other reference (an official Ollama library model, e.g. `gemma3:12b-it-q4_K_M`)
    keeps using the plain HTTP API pull - it never needs `--insecure` and never hits a Hugging Face
    redirect at all.

    Raises on a failed pull (the last attempt's error) - callers never catch that to fall back to
    another model; the caller's request simply fails, loudly.
    """
    if model.startswith("hf.co/"):
        try:
            _run_ollama_pull_cli("--insecure", model)
        except (subprocess.SubprocessError, OSError):
            _run_ollama_pull_cli(model)  # unguarded: this attempt's failure propagates as-is
        return
    response = client.post(f"{OLLAMA_BASE_URL}/api/pull", json={"name": model, "stream": False})
    response.raise_for_status()


def _ensure_installed(model: str) -> bool:
    """Pull `model` into the Ollama cache this process talks to if it isn't already there.

    Returns True if a pull actually happened. Raises `httpx.HTTPError` on a failed pull - callers
    never catch that to fall back to another model; the caller's request simply fails, loudly.
    """
    if LLM_BACKEND == "vllm":
        vllm_model_for(model)  # ValueError for a model vLLM does not serve
        if not vllm_model_ready():
            raise RuntimeError(f"vLLM is not serving {VLLM_MODEL} at {VLLM_BASE_URL}; start it with deployment/start_vllm.sh.")
        return False  # nothing is ever pulled for vLLM
    if _is_installed(model):
        return False
    with httpx.Client(timeout=900) as client:
        _pull_model(model, client)
    return True


_residency_lock = threading.Lock()


def _ollama_loaded_models(client: httpx.Client) -> list[str]:
    """Names of the models Ollama currently holds in memory (GET /api/ps)."""
    response = client.get(f"{OLLAMA_BASE_URL}/api/ps")
    response.raise_for_status()
    return [str(item.get("name") or item.get("model") or "") for item in response.json().get("models", []) or []]


def _generation_references() -> set[str]:
    """Every runtime reference that is a generation model (any registry entry, the chat default and the
    Quiz validator). The embedding model and the PDF Vision model are never in it."""
    return {spec.ollama_model for spec in _registry().values() if spec.ollama_model} | {CHAT_MODEL, QUIZ_VALIDATION_MODEL}


def release_other_generation_models(model: str) -> list[str]:
    """Sequential model switching on a small GPU: before `model` is first loaded, ask Ollama to unload
    the OTHER generation models it still holds, so two 7-12B models are never resident together.

    Only when GENERATION_MODEL_EXCLUSIVE is on (deployment/start_kaggle.sh turns it on for the 15 GB T4;
    off by default, so local runs and tests make no extra request) and only on the Ollama backend.
    Nothing happens when `model` is already loaded, so repeated requests to one model never reload it.
    The embedding model and the Vision model are never unloaded. An unload request (empty prompt,
    keep_alive 0) lets a request still running on that model finish first; Ollama then waits for the
    freed VRAM before loading `model`. Best effort: an Ollama error here is logged and never fails the
    caller's request. Returns the references it asked Ollama to unload."""
    if LLM_BACKEND == "vllm" or not GENERATION_MODEL_EXCLUSIVE:
        return []
    with _residency_lock:   # two different models prepared at once would otherwise unload each other
        try:
            with httpx.Client(timeout=30) as client:
                loaded = _ollama_loaded_models(client)
                if model in loaded or f"{model}:latest" in loaded:
                    return []
                generation = _generation_references()
                released = [name for name in loaded if name and name != model and name in generation]
                for name in released:
                    client.post(f"{OLLAMA_BASE_URL}/api/generate",
                                json={"model": name, "keep_alive": 0, "stream": False}).raise_for_status()
        except httpx.HTTPError as error:
            print(f"[model-residency] could not release other generation models before {model}: {error}")
            return []
    if released:
        print(f"[model-residency] unloading {', '.join(released)} before loading {model}")
    return released


def prepare_generation_model(model_id: str | None) -> dict:
    """Ensure the resolved model is pulled into the Ollama cache this process talks to.

    Reused as the single "make sure this model is ready" choke point: the frontend calls it (via
    `/api/models/{id}/prepare`) the moment the Study Session selector changes, and every generation
    route in backend/api/ (Quiz, Summary, Flashcards, chat) also calls it right before generating,
    so a lazily-pulled model - anything but the Kaggle-startup default - is fetched before its first
    real use instead of failing with "model not found". Never falls back to another model: a failed
    pull raises and the caller's request fails.

    Preparation timing (`model_prepare_ms`, always present in the result) is deliberately kept
    separate from generation timing: this function runs, and returns, before any generation-side
    instrumentation (e.g. backend/quiz_diagnostics.py's total_ms) starts its clock, so pull/load time
    is never counted as generation time and generation time never hides a pull inside it. This is one
    combined measurement (install-check plus pull, when needed) - Ollama does not expose "download"
    vs. "load into memory" as separate timings, so those are not faked as distinct numbers here.

    This never runs locally on its own: it only ever talks to the Ollama a Kaggle-hosted backend runs
    against. Local tests must patch `httpx.Client`/`subprocess.run` (see tests/test_model_registry.py)
    so no real pull ever happens off Kaggle.
    """
    started = time.perf_counter()
    model = resolve_generation_model(model_id)
    prepared = _ensure_installed(model)
    released = release_other_generation_models(model)
    prepare_ms = round((time.perf_counter() - started) * 1000)
    print(f"[model-prepare] model_id={model_id} prepared={prepared} model_prepare_ms={prepare_ms}")
    return {
        "model_id": model_id, "status": "ready", "ready": True, "model_prepare_ms": prepare_ms,
        **({"prepared": True} if prepared else {}),
        **({"released_models": len(released)} if released else {}),
    }


def warm_generation_model(model_id: str, num_ctx: int, keep_alive: str) -> dict:
    """Load the resolved (already pulled) model into memory without generating anything.

    Ollama loads a model on an empty-prompt /api/generate request. `num_ctx` must match what the
    following generation calls send: Ollama reloads the runner when the context size changes, which
    would move load time back into the first measured call. Used by the admin Quiz model benchmark
    so load time is measured here, separately, and never inside a measured run. Raises on failure.
    `warm_ms` is wall-clock time; `ollama_load_ms` is Ollama's own load_duration, or None when the
    response does not report it.
    """
    model = resolve_generation_model(model_id)
    started = time.perf_counter()
    if LLM_BACKEND == "vllm":
        # vLLM loaded the model once at its startup: only confirm it is served, never load it into Ollama.
        _ensure_installed(model)
        warm_ms = round((time.perf_counter() - started) * 1000)
        print(f"[model-warm] model_id={model_id} backend=vllm warm_ms={warm_ms}")
        return {"model_id": model_id, "warm_ms": warm_ms, "ollama_load_ms": None}
    with httpx.Client(timeout=900) as client:
        response = client.post(f"{OLLAMA_BASE_URL}/api/generate", json={
            "model": model, "prompt": "", "stream": False, "keep_alive": keep_alive,
            "options": {"num_ctx": num_ctx},
        })
        response.raise_for_status()
        body = response.json()
    warm_ms = round((time.perf_counter() - started) * 1000)
    load_duration = body.get("load_duration") if isinstance(body, dict) else None
    print(f"[model-warm] model_id={model_id} num_ctx={num_ctx} warm_ms={warm_ms}")
    return {
        "model_id": model_id, "warm_ms": warm_ms,
        "ollama_load_ms": round(load_duration / 1_000_000) if isinstance(load_duration, (int, float)) else None,
    }
