#!/usr/bin/env python3
"""Cerase Media MCP — first-party multimodal understanding via cerase-litellm.

Merges cerase-ocr + cerase-transcriber into one container with three
ASYNC tools, so concurrent requests ride parallel I/O lanes instead of
one queue (the tools are ~100%% LLM-wait). Uses the `multimodal`
tool-model alias through cerase-litellm
and injects the calling Agent's id into LiteLLM metadata for per-agent
billing (×1 multimodal).

Tools:
  - ocr(agent_id, path?, image_url?, image_base64?, prompt?)
      → {text, model} — WHAT IS WRITTEN (verbatim transcription).
  - describe_image(agent_id, path?, image_url?, image_base64?, prompt?)
      → {description, model} — WHAT IS VISIBLE (scene description).
  - analyze_ui(agent_id, path?, image_url?, image_base64?)
      → {analysis, model} — structured UX/UI audit report.
  - compare_screenshots(agent_id, path1?, image1_url?, image1_base64?,
      path2?, image2_url?, image2_base64?)
      → {diff, model} — visual diff between two screenshots.
  - transcribe(agent_id, path?, audio_url?, audio_base64?)
      → {text, model} — audio → text (ffmpeg-normalised to mono 16k mp3).
  - meeting_normalise(source_url, destination_url, declared_seconds?)
      → {decoded_seconds, declared_seconds, bytes, degraded, degraded_reason,
         loudest_db, silent, longest_sound_seconds, speech}
      — measures a meeting recording by DECODING it, normalises it to
      mono 16 kHz Opus and puts it back through a presigned URL.

Exactly one source argument must be supplied per call. `agent_id` is
bound by the gateway (same pattern as cerase-memory's user_id).

Env vars:
  - LITELLM_BASE_URL, LITELLM_MASTER_KEY
  - CERASE_MULTIMODAL_ALIAS (default `multimodal`)
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import ipaddress
import logging
import mimetypes
import os
import socket
import sys
import tempfile
from typing import Any
from urllib.parse import urlparse

from mcp.server.fastmcp import FastMCP

import chunker
import vad

# MCP stdio transport uses stdout as the JSON-RPC channel — any log on stdout
# corrupts the protocol. Own the stderr invariant explicitly (don't depend on
# the mcp SDK's default handler, which could change across versions) and quiet
# httpx so backend request URLs don't leak into the logs. (Shared stdio-logging
# bootstrap across the first-party MCP connectors — search / media / docreader.)
logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

mcp = FastMCP("cerase-media")

_MULTIMODAL_ALIAS = os.environ.get("CERASE_MULTIMODAL_ALIAS", "multimodal")

_OCR_PROMPT = (
    "Transcribe ALL text visible in this image exactly, preserving "
    "reading order and line breaks. Output only the transcribed text, "
    "with no commentary."
)

_DESCRIBE_PROMPT = (
    "Describe what is visible in this image: the overall scene, objects, "
    "people, actions, setting, colors and layout, plus a short summary of "
    "any readable text (do not transcribe it verbatim). Be factual and "
    "concrete; never guess beyond what is visible."
)

_ANALYZE_UI_PROMPT = (
    "You are a UX/UI audit expert. Analyze this screenshot of a user "
    "interface and return a structured report covering these dimensions:\n"
    "1. **Layout** — overall page structure, grid, alignment, whitespace.\n"
    "2. **Typography** — font sizes, weights, readability, hierarchy.\n"
    "3. **Colors** — palette, contrast, colour-blind accessibility.\n"
    "4. **Interactive elements** — buttons, links, inputs, their states "
    "(hover/active/disabled) if visible.\n"
    "5. **Text content** — all readable text, labels, headings, button "
    "copy, error messages, empty states.\n"
    "6. **Visual errors** — broken layouts, misaligned elements, "
    "overflow, truncated text, missing content areas.\n"
    "7. **Accessibility** — contrast violations, missing focus indicators, "
    "small touch targets, missing alt text indicators.\n"
    "8. **Consistency** — repeated patterns, style deviations.\n\n"
    "Be concrete: reference specific elements by position or label. "
    "Output in Markdown with clear section headings."
)

_COMPARE_SCREENSHOTS_PROMPT = (
    "You are comparing two screenshots of a user interface — "
    "Image 1 is the BEFORE (baseline), Image 2 is the AFTER (changed). "
    "List every visual difference you can detect, grouped as:\n"
    "1. **Layout changes** — moved elements, resized areas, new/deleted sections.\n"
    "2. **Text changes** — added, removed, or modified text.\n"
    "3. **Color/style changes** — background, border, font changes.\n"
    "4. **New elements** — buttons, inputs, images that appeared.\n"
    "5. **Removed elements** — elements present in Image 1 but absent in Image 2.\n"
    "6. **Regressions** — broken layouts, overflow, misalignment introduced.\n\n"
    "Be precise: describe the location of each change. "
    "If the two images look identical, state 'No visual differences detected.' "
    "Output in Markdown with clear section headings."
)


def _safe_local_path(path: str) -> str:
    """Path-traversal guard — refuse a `path` that escapes the shared
    workspace root (the agent supplies it)."""
    root = os.path.realpath(os.environ.get("CERASE_TOOL_WORKSPACE_ROOT", "/workspace"))
    resolved = os.path.realpath(path)
    if resolved != root and not resolved.startswith(root + os.sep):
        raise ValueError("path escapes the workspace root")
    return resolved


# Cap on remote audio downloads, in bytes: the ceiling the console's file limit
# is held to (WorkspaceAttachments::CEILING_MB in the control-plane), so a file
# the console allows is never refused here. Held there by
# tests/unit/one_file_size_limit.bats.
_MAX_FETCH_BYTES = int(os.environ.get("CERASE_FETCH_MAX_BYTES", 64 * 1024 * 1024))

# Audio tokenises at a measured,
# content-independent 25 tokens per second (90,000/hour), and speech
# transcribes to far fewer tokens than the audio itself carries. 40 output
# tokens per second of audio is roughly 8x the densest real speech, so it
# never truncates an honest transcript while still bounding a runaway to a
# small multiple of the correct cost. The floor covers clips too short for
# the rate to mean anything.
_TRANSCRIBE_TOKENS_PER_AUDIO_SECOND = int(
    os.environ.get("CERASE_TRANSCRIBE_TOKENS_PER_AUDIO_SECOND", 20)
)
_TRANSCRIBE_MIN_TOKENS = int(os.environ.get("CERASE_TRANSCRIBE_MIN_TOKENS", 512))
# A per-second rate ALONE is not a ceiling, and the test that asserts this
# caught it: at any generous rate an hour of audio computes a budget above the
# model's own 65,535 limit, so the model's ceiling binds first and the runaway
# is back. The hard cap is what makes the bound real on long input. It sits at
# half the model ceiling -- roughly twice the densest hour of Italian speech,
# so an honest transcript never reaches it, while a runaway costs half of what
# it did. Long audio should not arrive here in one payload at all; that is
# a chunking layer's job, and this is the floor under it until there is one.
_TRANSCRIBE_MAX_TOKENS = int(os.environ.get("CERASE_TRANSCRIBE_MAX_TOKENS", 32_768))

TRUNCATION_MARKER = "\n\n[transcription truncated: output ceiling reached]"

# How many chunks of one recording are in flight at once. Every chunk is a
# separate billed call and the model provider rate-limits, so this is the
# throughput knob: an hour of audio finishes in about a chunk's latency times
# the number of chunks divided by this. It is deliberately smaller than the
# gateway's slow pool, so one long transcription cannot use up the provider
# concurrency the other tenants of that pool need.
_TRANSCRIBE_CONCURRENCY = int(os.environ.get("CERASE_TRANSCRIBE_CONCURRENCY", 4))

# Silence prepended to every piece of audio before it goes to the model,
# because a payload that opens on a word loses that sentence. It costs about
# twenty-five input tokens.
_CHUNK_LEAD_SILENCE_SECONDS = float(
    os.environ.get("CERASE_TRANSCRIBE_LEAD_SILENCE_SECONDS", 1.0)
)


def transcription_token_budget(duration_seconds: float) -> int:
    """The output ceiling for an audio payload of this duration.

    Public and pure so a test can exercise THIS rule rather than a copy of
    it: reaching `transcribe` needs a model, a gateway and an agent, and a
    test that re-implemented the arithmetic would keep passing after the
    arithmetic changed.
    """
    if duration_seconds <= 0:
        return _TRANSCRIBE_MIN_TOKENS
    return min(
        _TRANSCRIBE_MAX_TOKENS,
        max(
            _TRANSCRIBE_MIN_TOKENS,
            int(duration_seconds * _TRANSCRIBE_TOKENS_PER_AUDIO_SECOND),
        ),
    )


def _validate_fetch_url(url: str) -> str:
    """SSRF/LFI guard for a caller-supplied fetch URL.

    Only http(s) URLs whose host resolves to a public address may be
    fetched server-side: file:// / ftp:// / any other scheme is refused,
    as is any host that is — or resolves to — a loopback, link-local,
    private (RFC1918), reserved or otherwise non-public address (kills
    the cloud-metadata classic 169.254.169.254 and pivots into the
    compose-internal network). `CERASE_FETCH_ALLOWED_HOSTS` (comma-
    separated, exact hostnames, case-insensitive) optionally pins the
    reachable hosts. Fail-closed: unparseable or unresolvable → raise.
    Mirrors the PHP contract in control-plane `App\\Support\\SafeHttp`.
    """
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").strip().lower()
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"unparseable URL — refusing to fetch: {exc}") from exc
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"URL scheme {parsed.scheme!r} refused — only http/https may be fetched"
        )
    if not host:
        raise ValueError("URL has no host — refusing to fetch")

    allowlist = {
        h.strip().lower()
        for h in os.environ.get("CERASE_FETCH_ALLOWED_HOSTS", "").split(",")
        if h.strip()
    }
    if allowlist and host not in allowlist:
        raise ValueError(f"host {host!r} is not on the fetch allowlist")

    # Name-based fast fail — resolver-independent.
    if host == "localhost" or host.endswith(".localhost"):
        raise ValueError("refusing to fetch localhost")

    try:
        infos = socket.getaddrinfo(
            host, port or (443 if parsed.scheme == "https" else 80),
            proto=socket.IPPROTO_TCP,
        )
    except (socket.gaierror, OSError) as exc:
        raise ValueError(
            f"could not resolve host {host!r} — refusing to fetch (fail-closed)"
        ) from exc
    if not infos:
        raise ValueError(
            f"could not resolve host {host!r} — refusing to fetch (fail-closed)"
        )
    for info in infos:
        addr = ipaddress.ip_address(info[4][0].split("%")[0])
        if (
            str(addr) == "169.254.169.254"  # cloud metadata — named explicitly
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_private
            or addr.is_reserved
            or addr.is_multicast
            or addr.is_unspecified
            or not addr.is_global  # CGNAT, TEST-NETs, anything else non-public
        ):
            raise ValueError(
                f"host {host!r} points at a private/reserved address ({addr}) — "
                "server-side fetch refused"
            )
    return url


def _client():
    from openai import AsyncOpenAI

    base = os.environ.get("LITELLM_BASE_URL", "http://cerase-litellm:4000").rstrip("/")
    return AsyncOpenAI(
        api_key=os.environ.get("LITELLM_MASTER_KEY", ""),
        base_url=base + "/v1",
    )


def _one_source(*sources: str | None) -> None:
    if len([s for s in sources if s]) != 1:
        raise ValueError("supply exactly one source argument")


async def _load_workspace_bytes(agent_id: str, path: str, binding: str = "") -> bytes:
    """Read an uploaded workspace file's CONTENT.

    This is a SHARED runner that mounts no agent work volume, so a `path`
    cannot be `open()`-ed locally in production. Try a local mount first
    (dev/test where CERASE_TOOL_WORKSPACE_ROOT IS the agent's workspace), then
    fall back to the control-plane internal API, which owns workspace access
    (docker exec) and serves the file scoped to (agent_id, path). The image
    `*_url` path can't be used here — the EXTERNAL vision model can't reach an
    internal URL — so we always deliver bytes.
    """
    try:
        local = _safe_local_path(path)
        if os.path.isfile(local):
            with open(local, "rb") as f:
                return f.read()
    except ValueError:
        pass  # not a safe local path → let the control-plane re-guard + serve

    cp = os.environ.get("CERASE_CONTROL_PLANE_URL", "").rstrip("/")
    if not cp or not agent_id or not binding:
        raise ValueError(
            "workspace `path` given but no local file and no control-plane "
            "configured (CERASE_CONTROL_PLANE_URL / agent_id / agent_binding)"
        )
    import httpx

    # The control-plane broker authenticates the call by the calling agent's
    # binding (gateway-injected tool arg).
    headers = {"X-Cerase-Agent-Binding": binding}
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(
            f"{cp}/api/internal/workspace-file/{agent_id}",
            params={"path": path},
            headers=headers,
        )
        resp.raise_for_status()
        return resp.content


def _lay_on_white(data: bytes) -> tuple[bytes, str | None]:
    """Composite an image's alpha channel onto white before the model reads it.

    A vision model reads a transparent pixel as black, so a screenshot or a
    diagram with a transparent background arrives as black where the author
    drew nothing. Returns the PNG-encoded flattened bytes and `image/png` when
    the image carries transparency; an opaque image comes back as the very
    same bytes object with no mime, so its data URL is never re-encoded. Any
    failure (not an image, truncated, Pillow absent, a decompression bomb)
    falls back to the original bytes: behaviour for non-images is unchanged.
    """
    try:
        import io

        from PIL import Image
    except Exception:
        return data, None
    try:
        with Image.open(io.BytesIO(data)) as image:
            transparent = image.mode in ("RGBA", "LA", "PA", "La", "RGBa") or (
                "transparency" in image.info
            )
            if not transparent:
                return data, None
            rgba = image.convert("RGBA")
            canvas = Image.new("RGB", rgba.size, (255, 255, 255))
            canvas.paste(rgba, mask=rgba.getchannel("A"))
            buffer = io.BytesIO()
            canvas.save(buffer, format="PNG")
            return buffer.getvalue(), "image/png"
    except Exception:
        return data, None


async def _image_data_url(
    agent_id: str, path: str | None, image_url: str | None, image_base64: str | None,
    binding: str = "",
) -> str:
    """Resolve the single image source into a URL the vision model can
    consume (workspace paths become data URLs)."""
    _one_source(path, image_url, image_base64)
    if path:
        data = await _load_workspace_bytes(agent_id, path, binding)
        data, flattened_mime = _lay_on_white(data)
        mime = flattened_mime or mimetypes.guess_type(path)[0] or "image/png"
        b64 = base64.b64encode(data).decode("ascii")
        return f"data:{mime};base64,{b64}"
    if image_url:
        return image_url
    payload = image_base64 or ""
    stripped = payload.strip()
    if stripped.startswith("data:"):
        header, sep, encoded = stripped.partition(",")
        if sep and ";base64" in header:
            try:
                raw = base64.b64decode(encoded)
            except Exception:
                return stripped
            laid, mime = _lay_on_white(raw)
            if mime is not None:
                return f"data:{mime};base64,{base64.b64encode(laid).decode('ascii')}"
        return stripped
    # Plain base64, as the tools' description offers and as `transcribe`
    # already accepts: the model reads a URL, so the payload becomes a data URL
    # whose type is read from the bytes. Handed over bare, it answered 400
    # «Invalid URL format» on lt-name-1 on 20 October.
    b64 = "".join(payload.split())
    try:
        raw = base64.b64decode(b64 + "=" * (-len(b64) % 4))
    except Exception:
        raw = None
    if raw is not None:
        laid, mime = _lay_on_white(raw)
        if mime is not None:
            return f"data:{mime};base64,{base64.b64encode(laid).decode('ascii')}"
    head = base64.b64decode(b64[:64] + "=" * (-len(b64[:64]) % 4))
    return f"data:{_image_mime_from_bytes(head)};base64,{b64}"


def _image_mime_from_bytes(head: bytes) -> str:
    """The image type its first bytes declare; PNG when none is recognised."""
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


async def _load_audio_bytes(
    agent_id: str, path: str | None, audio_url: str | None, audio_base64: str | None,
    binding: str = "",
) -> bytes:
    _one_source(path, audio_url, audio_base64)
    if path:
        return await _load_workspace_bytes(agent_id, path, binding)
    if audio_url:
        # Only public http(s) targets — never file:// nor
        # loopback/private/metadata addresses (SSRF); size-bounded
        # stream (httpx does not follow redirects by default — keep that).
        _validate_fetch_url(audio_url)
        import httpx

        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream("GET", audio_url) as resp:
                resp.raise_for_status()
                total = 0
                chunks: list[bytes] = []
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    if total > _MAX_FETCH_BYTES:
                        raise ValueError(
                            f"audio download exceeds the {_MAX_FETCH_BYTES}-byte limit"
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
    payload = audio_base64 or ""
    if "," in payload and payload.strip().startswith("data:"):
        payload = payload.split(",", 1)[1]
    return base64.b64decode(payload)


# What the audio is levelled with before the model hears it. A meeting's minute
# of Italian came back as «It's too late.»: the recording held a voice, mostly
# quiet (−40 to −55 dB RMS per half-second), and the same model handed a quiet
# recording of one sentence read eight times answered with one sentence in 3 of
# 9 runs, and in full in 16 of 16 once levelled. Dynamic rather than one gain
# for the whole file, since the voices of a call are not equally loud. Only
# what the model is handed is levelled; the recording is measured as it is.
_LEVELLER = "dynaudnorm=f=150:g=15:p=0.9:m=30"


async def _normalise_to_mp3(raw: bytes) -> tuple[bytes, float]:
    """Transcode arbitrary audio to a levelled mono 16k mp3 via ffmpeg (async
    subprocess — a long transcode never blocks the other lanes)."""
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in")
        dst = os.path.join(d, "out.mp3")
        with open(src, "wb") as f:
            f.write(raw)
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", src, "-af", _LEVELLER, "-ac", "1", "-ar", "16000", dst,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {stderr.decode(errors='replace')[-400:]}")
        with open(dst, "rb") as f:
            data = f.read()
        return data, await _duration_seconds(dst)


async def _duration_seconds(path: str) -> float:
    """Audio duration via ffprobe, or 0.0 when it cannot be determined.

    A duration ffprobe cannot read must not fail the transcode: the number is
    only used to pick an output ceiling, and the caller falls back to its
    floor.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, _ = await proc.communicate()
        if proc.returncode != 0:
            return 0.0
        return float(out.decode().strip())
    except (ValueError, OSError):
        return 0.0


async def _multimodal(
    agent_id: str,
    content: list[dict[str, Any]],
    max_tokens: int | None = None,
    extra_headers: dict[str, str] | None = None,
) -> str:
    """One multimodal call, billed to the calling agent.

    `max_tokens` is a COST CEILING, not a quality setting. Without it a
    transcription can run away — measured against a running appliance,
    where audio of five, thirty and forty-five
    minutes each came back at the model's own 65,535-token ceiling, and on the
    longest the output was 56% of the call's cost: a five-minute voice note
    billed 58x a one-minute one. Callers that can bound their output pass a
    bound; OCR and image description pass None and keep the old behaviour,
    their input being inherently small. `extra_headers` carries headers the
    caller declares on the request, and is omitted entirely when None so the
    callers that have nothing to declare send exactly what they did before.
    """
    kwargs: dict[str, Any] = {}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if extra_headers is not None:
        kwargs["extra_headers"] = extra_headers
    resp = await _client().chat.completions.create(
        model=_MULTIMODAL_ALIAS,
        messages=[{"role": "user", "content": content}],
        extra_body={"metadata": {"cerase_agent_id": agent_id}},
        **kwargs,
    )
    if not resp.choices:
        return ""
    text = resp.choices[0].message.content or ""
    # A ceiling that truncates in silence is worse than no ceiling: the caller
    # is handed a transcript that LOOKS whole. The marker goes into the text
    # rather than beside it, so every consumer sees it — a separate field is
    # one an existing caller would not read.
    if getattr(resp.choices[0], "finish_reason", None) == "length":
        text += TRUNCATION_MARKER
    return text


@mcp.tool()
async def ocr(
    agent_id: str,
    path: str | None = None,
    image_url: str | None = None,
    image_base64: str | None = None,
    prompt: str | None = None,
    agent_binding: str = "",
) -> dict[str, Any]:
    """Extract the TEXT written in an image via a vision LLM.

    Use when the user wants what is WRITTEN in an uploaded scan / photo / screenshot ("cosa c'è scritto in questa immagine?"). To know what the picture SHOWS instead, use `describe_image`.

    Args:
        agent_id: Cerase Agent PK — bound by the gateway. Required.
        path: workspace file path (the form the attachment-receiver skill uses). Use this OR image_url OR image_base64.
        image_url: http(s) URL of the image.
        image_base64: plain base64 of the image, or a `data:image/...;base64,...` data URL.
        prompt: optional instruction override (default = full transcription).
        agent_binding: injected by the platform (second factor for the workspace-file broker) — do not set it.

    Returns:
        dict with `text` (the transcription) and `model`.
    """
    if not agent_id:
        raise ValueError("agent_id is required (cannot be empty)")
    url = await _image_data_url(agent_id, path, image_url, image_base64, agent_binding)
    text = await _multimodal(agent_id, [
        {"type": "text", "text": prompt or _OCR_PROMPT},
        {"type": "image_url", "image_url": {"url": url}},
    ])
    return {"text": text, "model": _MULTIMODAL_ALIAS}


@mcp.tool()
async def describe_image(
    agent_id: str,
    path: str | None = None,
    image_url: str | None = None,
    image_base64: str | None = None,
    prompt: str | None = None,
    agent_binding: str = "",
) -> dict[str, Any]:
    """Describe what is VISIBLE in an image via a vision LLM.

    Use when the user wants to know what a picture SHOWS — scene, objects, people, context ("cosa si vede / cosa è raffigurato in questa foto?"). To extract the written text verbatim, use `ocr` instead.

    Args:
        agent_id: Cerase Agent PK — bound by the gateway. Required.
        path: workspace file path (the form the attachment-receiver skill uses). Use this OR image_url OR image_base64.
        image_url: http(s) URL of the image.
        image_base64: plain base64 of the image, or a `data:image/...;base64,...` data URL.
        prompt: optional specific question or instruction — pass the user's own question in the user's language to get the answer in that language.
        agent_binding: injected by the platform (second factor for the workspace-file broker) — do not set it.

    Returns:
        dict with `description` and `model`.
    """
    if not agent_id:
        raise ValueError("agent_id is required (cannot be empty)")
    url = await _image_data_url(agent_id, path, image_url, image_base64, agent_binding)
    description = await _multimodal(agent_id, [
        {"type": "text", "text": prompt or _DESCRIBE_PROMPT},
        {"type": "image_url", "image_url": {"url": url}},
    ])
    return {"description": description, "model": _MULTIMODAL_ALIAS}


@mcp.tool()
async def analyze_ui(
    agent_id: str,
    path: str | None = None,
    image_url: str | None = None,
    image_base64: str | None = None,
    agent_binding: str = "",
) -> dict[str, Any]:
    """Analyze a UI screenshot and return a structured UX/UI audit.

    Returns a detailed report covering layout, typography, colors, interactive elements, text content, visual errors, accessibility, and consistency.

    Args:
        agent_id: Cerase Agent PK — bound by the gateway. Required.
        path: workspace file path (the form the attachment-receiver skill uses). Use this OR image_url OR image_base64.
        image_url: http(s) URL of the screenshot.
        image_base64: plain base64 of the image, or a `data:image/...;base64,...` data URL.
        agent_binding: injected by the platform (second factor for the workspace-file broker) — do not set it.

    Returns:
        dict with `analysis` (Markdown report) and `model`.
    """
    if not agent_id:
        raise ValueError("agent_id is required (cannot be empty)")
    url = await _image_data_url(agent_id, path, image_url, image_base64, agent_binding)
    analysis = await _multimodal(agent_id, [
        {"type": "text", "text": _ANALYZE_UI_PROMPT},
        {"type": "image_url", "image_url": {"url": url}},
    ])
    return {"analysis": analysis, "model": _MULTIMODAL_ALIAS}


@mcp.tool()
async def compare_screenshots(
    agent_id: str,
    path1: str | None = None,
    image1_url: str | None = None,
    image1_base64: str | None = None,
    path2: str | None = None,
    image2_url: str | None = None,
    image2_base64: str | None = None,
    agent_binding: str = "",
) -> dict[str, Any]:
    """Compare two UI screenshots and report visual differences.

    Image 1 is the BEFORE (baseline), Image 2 is the AFTER (changed). Returns a structured diff covering layout, text, colors, new/removed elements, and regressions.

    Args:
        agent_id: Cerase Agent PK — bound by the gateway. Required.
        path1: workspace file path for the baseline screenshot. Use this OR image1_url OR image1_base64.
        image1_url: http(s) URL of the baseline screenshot.
        image1_base64: plain base64 or a data URL of the baseline screenshot.
        path2: workspace file path for the changed screenshot. Use this OR image2_url OR image2_base64.
        image2_url: http(s) URL of the changed screenshot.
        image2_base64: plain base64 or a data URL of the changed screenshot.
        agent_binding: injected by the platform (second factor for the workspace-file broker) — do not set it.

    Returns:
        dict with `diff` (Markdown report) and `model`.
    """
    if not agent_id:
        raise ValueError("agent_id is required (cannot be empty)")
    try:
        _one_source(path1, image1_url, image1_base64)
    except ValueError:
        raise ValueError("supply exactly one source for image1 (path1, image1_url, or image1_base64)")
    try:
        _one_source(path2, image2_url, image2_base64)
    except ValueError:
        raise ValueError("supply exactly one source for image2 (path2, image2_url, or image2_base64)")
    url1 = await _image_data_url(agent_id, path1, image1_url, image1_base64, agent_binding)
    url2 = await _image_data_url(agent_id, path2, image2_url, image2_base64, agent_binding)
    diff_text = await _multimodal(agent_id, [
        {"type": "text", "text": _COMPARE_SCREENSHOTS_PROMPT},
        {"type": "image_url", "image_url": {"url": url1}},
        {"type": "image_url", "image_url": {"url": url2}},
    ])
    return {"diff": diff_text, "model": _MULTIMODAL_ALIAS}


async def _slice_mp3(mp3: bytes, start: float, duration: float) -> bytes:
    """One piece of an already-normalised mp3, re-encoded so the cut lands
    where it was asked for rather than on the nearest frame, with a short
    silence in front of it.

    The silence is not cosmetic. Measured against the shipped model: audio
    whose first word begins at zero comes back with that whole first sentence
    missing, and the same audio with a second of silence in front of it comes
    back complete. Every cut produces exactly that -- a piece starting on a
    word -- so without this the chunker would lose a sentence at every seam
    and a lone voice note would lose its opening.

    The length bounds what is read from the source, not the output: bounding
    the output would let the lead silence push the piece's last second out.
    """
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in.mp3")
        dst = os.path.join(d, "part.mp3")
        with open(src, "wb") as f:
            f.write(mp3)
        lead_ms = int(_CHUNK_LEAD_SILENCE_SECONDS * 1000)
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-ss", f"{start:.3f}",
            "-t", f"{max(duration, 0.05):.3f}", "-i", src,
            "-af", f"adelay={lead_ms}|{lead_ms}",
            "-ac", "1", "-ar", "16000", dst,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg slice failed: {stderr.decode(errors='replace')[-400:]}"
            )
        with open(dst, "rb") as f:
            return f.read()


async def _transcribe_piece(agent_id: str, mp3: bytes, duration: float, whole: bool) -> str:
    """One model call for one piece of audio.

    A piece that is not the whole recording says so in the prompt: without
    that, a model handed an excerpt that starts mid-sentence tends to
    apologise for the missing context instead of transcribing what it has.

    No language is named: people speak other languages than the
    organisation's, and the model tells which on its own. It is told only not
    to translate, since a transcript in another language than the one spoken
    is not a transcript.
    """
    hint = ""
    if not whole:
        hint += (
            " This is an excerpt from a longer recording and may begin or end "
            "mid-sentence; transcribe exactly what you hear and nothing else."
        )
    # The router labels the spend row from this header.
    return await _multimodal(agent_id, [
        {
            "type": "text",
            "text": "Transcribe this audio verbatim, every word in the language "
            "it is spoken in; never translate. Output only the transcription, "
            "no commentary." + hint,
        },
        {
            "type": "input_audio",
            "input_audio": {
                "data": base64.b64encode(mp3).decode("ascii"),
                "format": "mp3",
            },
        },
    ], extra_headers={"x-cerase-call-type": "transcription"}, max_tokens=transcription_token_budget(duration))


async def _speech_runs(mp3: bytes) -> list[tuple[float, float]]:
    """Where somebody speaks in already-normalised audio.

    No filter is applied here: the mp3 is already levelled, and the detector
    has to hear the audio the transcription model will hear.
    """
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "speech.mp3")
        with open(path, "wb") as f:
            f.write(mp3)
        return await asyncio.to_thread(vad.speech_runs_of, path)


async def _iter_normalised(
    agent_id: str,
    mp3: bytes,
    duration: float,
    turns: list[chunker.Turn] | None = None,
):
    """Yield the transcript pieces of already-normalised audio as they land.

    Pieces are transcribed concurrently but consumed in order, so a caller
    streaming to a meeting driver gets correct text early instead of correct
    text late: the first piece is a chunk long, not a recording long. Only the
    stretches where somebody speaks are transcribed, and a chunk whose model
    output began repeating itself is cut at the start of the repetition. Each
    yielded mapping carries the piece's bounds, its own transcript, the delta
    it contributed to the assembled one after the seam was resolved, and
    whether the piece was cut for looping.
    """
    chunks = chunker.plan_chunks(
        duration,
        turns=turns,
        speech=vad.stretches(await _speech_runs(mp3), duration),
    )
    limit = asyncio.Semaphore(max(1, _TRANSCRIBE_CONCURRENCY))
    single = len(chunks) == 1

    async def run(chunk: chunker.Chunk) -> str:
        async with limit:
            # A recording short enough to need no cut still goes through the
            # slicer: what it gains there is the lead silence, without which
            # its first sentence is the one the model drops.
            piece = await _slice_mp3(mp3, chunk.start, chunk.duration)
            return await _transcribe_piece(agent_id, piece, chunk.duration, single)

    tasks = [asyncio.create_task(run(chunk)) for chunk in chunks]
    stitcher = chunker.Stitcher()
    try:
        for chunk, task in zip(chunks, tasks):
            raw_text = await task
            text = chunker.cut_repetition(raw_text)
            yield {
                "index": chunk.index,
                "start": chunk.start,
                "end": chunk.end,
                "text": text,
                "delta": stitcher.add(chunk, text),
                "assembled": stitcher.text,
                "duration_seconds": duration,
                "chunks": len(chunks),
                "truncated": raw_text.endswith(TRUNCATION_MARKER),
                "repeated": text.endswith(chunker.REPETITION_MARKER),
            }
    finally:
        # A consumer that walks away — a disconnected stream, an exception —
        # must not leave paid model calls running for a transcript nobody
        # will read.
        for task in tasks:
            task.cancel()


async def iter_transcription(
    agent_id: str,
    raw: bytes,
    turns: list[chunker.Turn] | None = None,
):
    """Transcribe audio of any length, yielding each piece as it lands.

    The recording is normalised once, then the pieces come from
    `_iter_normalised`; closing this generator closes that one too, so its
    pending model calls are cancelled at once.
    """
    mp3, duration = await _normalise_to_mp3(raw)
    async with contextlib.aclosing(
        _iter_normalised(agent_id, mp3, duration, turns)
    ) as pieces:
        async for piece in pieces:
            yield piece


async def transcribe_audio(
    agent_id: str,
    raw: bytes,
    turns: list[chunker.Turn] | None = None,
) -> dict[str, Any]:
    """The whole transcript, assembled. Same path as the streaming form.

    Normalising here means the recording's duration is known whether or not
    any piece was transcribed: a recording in which nobody spoke still lasted
    what it lasted.
    """
    mp3, duration = await _normalise_to_mp3(raw)
    segments: list[dict[str, Any]] = []
    assembled = ""
    truncated = False
    repeated = False
    async with contextlib.aclosing(
        _iter_normalised(agent_id, mp3, duration, turns)
    ) as pieces:
        async for piece in pieces:
            # A segment carries what its chunk ADDED, not what its chunk heard:
            # the two differ by the overlap, and a caller assembling the segments
            # itself must get the transcript back rather than the transcript with
            # every seam said twice.
            segments.append({
                "id": piece["index"],
                "start": piece["start"],
                "end": piece["end"],
                "text": piece["delta"],
            })
            assembled = piece["assembled"]
            truncated = truncated or piece["truncated"]
            repeated = repeated or piece["repeated"]
    return {
        "text": assembled,
        "model": _MULTIMODAL_ALIAS,
        "truncated": truncated,
        "repeated": repeated,
        "duration_seconds": duration,
        "segments": segments,
    }


@mcp.tool()
async def transcribe(
    agent_id: str,
    path: str | None = None,
    audio_url: str | None = None,
    audio_base64: str | None = None,
    agent_binding: str = "",
) -> dict[str, Any]:
    """Transcribe an audio file to text via a multimodal LLM.

    Use when the user sends a voice note / audio recording and wants it in text, or asks "cosa dice questo audio?".

    Args:
        agent_id: Cerase Agent PK — bound by the gateway. Required.
        path: workspace file path (the form the attachment-receiver skill uses). Use this OR audio_url OR audio_base64.
        audio_url: http(s) URL of the audio — public remote hosts only (local files must use `path`, not a file:// URL).
        audio_base64: a base64 / data-URL audio payload.
        agent_binding: injected by the platform (second factor for the workspace-file broker) — do not set it.

    Returns:
        dict with `text` (the transcription) and `model`.
    """
    if not agent_id:
        raise ValueError("agent_id is required (cannot be empty)")
    raw = await _load_audio_bytes(
        agent_id, path, audio_url, audio_base64, agent_binding
    )
    result = await transcribe_audio(agent_id, raw)
    return {
        "text": result["text"],
        "model": result["model"],
        # Explicit, so a caller can branch without matching the marker string.
        # The marker stays in `text` too, for callers that only read that.
        "truncated": result["truncated"],
        "repeated": result["repeated"],
        "duration_seconds": result["duration_seconds"],
        "chunks": len(result["segments"]),
    }


# ---------------------------------------------------------------------------
# Meeting ingestion — the artefact is measured, never believed
# ---------------------------------------------------------------------------

# How much of a meeting's audio is decoded to measure it. A file this long is
# already far past any real call, and the ceiling is here so a malformed or
# hostile object cannot hold a worker for ever.
_MAX_MEETING_SECONDS = float(os.environ.get("CERASE_MEETING_MAX_SECONDS", "36000"))

# Below this share of the declared length the recording is degraded rather than
# short. Measured: a driver reported an 85-second Teams call whose audio ended
# at 6,3 s -- 7% -- having patched the container metadata to claim the full
# duration and logged "completed successfully" twice.
_MEETING_MIN_RATIO = float(os.environ.get("CERASE_MEETING_MIN_RATIO", "0.9"))

# A recording whose loudest half-second stays below this level holds no sound to
# transcribe, and a transcript of it is text nobody said: a Meet capture that
# recorded silence for 490 s came back as invented English. Measured with
# `_loudest_db`: that kind of recording has no sample above zero at all; the
# test sentence as the bot uploads it reads -11.4 dBFS, the same 30 dB quieter
# -41.4, 45 dB quieter -56.9. So the line sits at -70, 13 dB under the quietest
# of them. Hiss is not silence: white noise at -63.5 is above it.
_MEETING_SILENCE_DB = float(os.environ.get("CERASE_MEETING_SILENCE_DB", "-70"))


async def _decoded_seconds(path: str) -> float:
    """How much audio ffmpeg can actually DECODE out of this file.

    Not ffprobe. `format.duration` is metadata, and metadata is exactly what a
    capture driver rewrites when it patches a truncated file to claim the full
    call -- so a check that reads it agrees with the driver about a recording
    that stops 93% early. Decoding to /dev/null reads every frame and reports
    where the audio actually ends.

    `-progress pipe:1` is parsed instead of the human log: the progress stream
    is key=value on stdout and ends with `progress=end`, where the timestamp in
    the log line is formatted for a person and has moved between ffmpeg
    releases.
    """
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-nostdin", "-v", "error", "-progress", "pipe:1",
        "-i", path, "-map", "0:a:0?", "-f", "null", "-",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, _ = await proc.communicate()
    if proc.returncode != 0:
        return 0.0
    last = 0.0
    for line in out.decode(errors="replace").splitlines():
        key, _, value = line.partition("=")
        if key.strip() != "out_time_us":
            continue
        try:
            micros = float(value.strip())
        except ValueError:
            continue   # ffmpeg writes N/A before the first frame lands
        if micros > 0:
            last = micros / 1_000_000
    return last


# A recording holds speech only when its sound lasts. Measured on a live box: a
# capture nobody let in recorded 600 s of the lobby, 1,200 of its 1,202
# half-seconds at -112 dBFS and two in a row at -50 and -22, the chime the
# platform plays. Its loudest half-second was far above the silence line, so it
# was transcribed into 1,438 characters of English nobody said. The test
# sentence sounds for eight half-seconds in a row, loud or 45 dB quieter. So a
# recording holds speech when some stretch of it stays above the silence line
# for this long without a break, and a chime does not.
_MEETING_SPEECH_SECONDS = float(os.environ.get("CERASE_MEETING_SPEECH_SECONDS", "2"))

# The length of one measured window, in seconds: 8,000 samples at 16 kHz.
_LEVEL_WINDOW_SECONDS = 0.5


async def _half_second_levels(path: str) -> list[float | None]:
    """The RMS level of every half-second of the recording, in dBFS, in order.

    None for a half-second in which not one sample is above zero. An empty list
    when nothing could be decoded. A level rather than a peak, because a single
    click is not speech.

    `astats` is reset every frame and the frames are cut to half a second at
    16 kHz; `ametadata` writes each frame's level to a file, which is parsed,
    rather than the human log.
    """
    with tempfile.TemporaryDirectory() as d:
        levels_file = os.path.join(d, "levels.txt")
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0?",
            "-af", "aresample=16000,asetnsamples=n=8000:p=0,astats=metadata=1:reset=1,"
                   f"ametadata=mode=print:key=lavfi.astats.Overall.RMS_level:file={levels_file}",
            "-f", "null", "-",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()
        if proc.returncode != 0 or not os.path.exists(levels_file):
            return []
        levels: list[float | None] = []
        with open(levels_file, encoding="utf-8", errors="replace") as f:
            for line in f:
                key, _, value = line.strip().partition("=")
                if key != "lavfi.astats.Overall.RMS_level":
                    continue
                try:
                    level = float(value)
                except ValueError:
                    continue
                levels.append(None if level == float("-inf") else level)
        return levels


def _loudest_level(levels: list[float | None]) -> float | None:
    """The loudest half-second, or None when none of them holds a sample above zero."""
    heard = [level for level in levels if level is not None]
    return max(heard) if heard else None


async def _loudest_db(path: str) -> float | None:
    """The RMS level of the loudest half-second of the recording, in dBFS.

    None when not one sample in it is above zero, or when nothing could be
    decoded. A half-second rather than the whole file, because a meeting that
    is mostly quiet is still a meeting: one sentence in an hour has to read as
    sound.
    """
    return _loudest_level(await _half_second_levels(path))


def _longest_sound_seconds(levels: list[float | None]) -> float:
    """The longest stretch, in seconds, in which every half-second is above the silence line."""
    longest = run = 0
    for level in levels:
        run = run + 1 if level is not None and level >= _MEETING_SILENCE_DB else 0
        longest = max(longest, run)
    return longest * _LEVEL_WINDOW_SECONDS


def _meeting_has_speech(levels: list[float | None]) -> bool:
    """Whether a recording holds a stretch of sound long enough to be somebody speaking."""
    return _longest_sound_seconds(levels) >= _MEETING_SPEECH_SECONDS


async def _meeting_speech(
    path: str, levels: list[float | None]
) -> tuple[bool, float]:
    """Whether a meeting holds a voice, and how many seconds of it.

    The level rule above says a stretch of sound is long enough; this asks the
    voice detector whether a person is making it. A chime or a noisy room
    passes the first and fails the second, which is the difference between a
    recording with something to transcribe and one with only sound.
    """
    runs = await asyncio.to_thread(vad.speech_runs_of, path, _LEVELLER)
    seconds = sum(end - start for start, end in runs)
    return _meeting_has_speech(levels) and bool(runs), round(seconds, 1)


def _meeting_is_silent(loudest_db: float | None) -> bool:
    """Whether a recording holds no sound to transcribe, from its loudest half-second."""
    return loudest_db is None or loudest_db < _MEETING_SILENCE_DB


async def _to_meeting_opus(src: str, dst: str) -> None:
    """Mono 16 kHz Opus in Ogg -- one shape, whatever the driver sent.

    Two drivers on three platforms produce three encodings: Meet and Zoom
    record through MediaRecorder into WebM, Teams through ffmpeg on the X11
    display. Everything downstream -- the chunker's 120-second window, the
    playback URL, the retention arithmetic -- is written against one of them,
    so the normalisation happens once, here, rather than being a branch in each
    of them.

    A probe of the result reports 48000 Hz whatever is passed here: Opus is
    defined to decode at 48 kHz, and the rate the encoder was fed is recorded
    in the OpusHead instead. So the 16 kHz is a property of the encode, read
    from that header and not from the place a reader would first look.
    """
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", src,
        "-map", "0:a:0", "-ac", "1", "-ar", "16000",
        "-c:a", "libopus", "-b:a", "16k", "-application", "voip",
        "-f", "ogg", dst,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg could not normalise the recording: "
            f"{stderr.decode(errors='replace')[-400:]}"
        )


@mcp.tool()
async def meeting_normalise(
    source_url: str,
    destination_url: str,
    declared_seconds: float = 0.0,
) -> dict[str, Any]:
    """Measure a meeting recording, normalise it, and put it back.

    Both URLs are presigned and expiring: the caller holds the object-store credential and this container never does. The source is fetched, decoded to find out how much audio is really in it and how loud its loudest half-second is, transcoded to mono 16 kHz Opus and PUT to the destination.

    Args:
        source_url: presigned GET for the object the capture driver uploaded.
        destination_url: presigned PUT for the normalised audio.
        declared_seconds: how long the driver said the meeting was. Compared against the decoded length; 0 means it did not say.

    Returns: dict with `decoded_seconds`, `declared_seconds`, `bytes`, `degraded`, `degraded_reason`, `loudest_db` (dBFS, None when no sample is above zero), `silent`, true when the loudest half-second is under `_MEETING_SILENCE_DB`, `longest_sound_seconds`, the longest stretch above that line, `speech_seconds`, how much of the recording the voice detector hears somebody speaking, and `speech`, true when that stretch lasts `_MEETING_SPEECH_SECONDS` and the voice detector hears somebody speak: without it there is nothing to transcribe.
    """
    _validate_fetch_url(source_url)
    _validate_fetch_url(destination_url)

    import httpx

    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "source")
        dst = os.path.join(d, "meeting.ogg")

        total = 0
        async with httpx.AsyncClient(timeout=600) as client:
            async with client.stream("GET", source_url) as resp:
                resp.raise_for_status()
                with open(src, "wb") as f:
                    async for chunk in resp.aiter_bytes():
                        total += len(chunk)
                        if total > _MAX_FETCH_BYTES:
                            raise ValueError(
                                f"the recording exceeds the {_MAX_FETCH_BYTES}-byte limit"
                            )
                        f.write(chunk)
        if total == 0:
            raise ValueError("the recording is empty — nothing was captured")

        decoded = await _decoded_seconds(src)
        if decoded > _MAX_MEETING_SECONDS:
            raise ValueError(
                f"the recording decodes {decoded:.0f}s, past the "
                f"{_MAX_MEETING_SECONDS:.0f}s ceiling"
            )
        if decoded <= 0:
            raise ValueError("no audio could be decoded out of the recording")

        levels = await _half_second_levels(src)
        loudest = _loudest_level(levels)
        speech, speech_seconds = await _meeting_speech(src, levels)

        await _to_meeting_opus(src, dst)
        out_bytes = os.path.getsize(dst)

        async with httpx.AsyncClient(timeout=600) as client:
            with open(dst, "rb") as f:
                put = await client.put(
                    destination_url,
                    content=f.read(),
                    headers={"Content-Type": "audio/ogg"},
                )
            put.raise_for_status()

    degraded, reason = _meeting_degradation(declared_seconds, decoded)
    return {
        "decoded_seconds": round(decoded, 3),
        "declared_seconds": round(float(declared_seconds), 3),
        "bytes": out_bytes,
        "degraded": degraded,
        "degraded_reason": reason,
        "loudest_db": None if loudest is None else round(loudest, 1),
        "silent": _meeting_is_silent(loudest),
        "longest_sound_seconds": _longest_sound_seconds(levels),
        "speech": speech,
        "speech_seconds": speech_seconds,
    }


def _meeting_degradation(declared: float, decoded: float) -> tuple[bool, str]:
    """Whether the decoded audio is short of what the driver claimed.

    A driver that says nothing about the length gets the benefit of it: the
    comparison is the check, and inventing a declared duration would turn every
    such recording into a false alarm.
    """
    declared = float(declared or 0.0)
    if declared <= 0:
        return False, ""
    ratio = decoded / declared
    if ratio >= _MEETING_MIN_RATIO:
        return False, ""
    return True, (
        f"the driver reported {declared:.0f}s and the file decodes "
        f"{decoded:.1f}s — {ratio * 100:.0f}% of the meeting"
    )


if __name__ == "__main__":
    # Load the voice detector at start: an image without the model or the
    # runtime fails its healthcheck before it is published, rather than on the
    # first meeting it is asked to transcribe.
    vad.load()
    mcp.run()
