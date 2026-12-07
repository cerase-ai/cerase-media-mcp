"""media `transcribe(audio_url=…)` SSRF guard.

The `audio_url` fetch must never reach file://, loopback, link-local,
private (RFC1918), reserved, or cloud-metadata targets; unresolvable
hosts fail closed; an optional host allowlist pins the reachable hosts;
the download is size-bounded.

Runs on the host python3 (run-tests.sh unit tier, `unittest discover`) —
the `mcp` import is stubbed and DNS + the httpx transport are mocked, so
no MCP deps and no real network are needed. Mirrors the PHP contract in
`control-plane/app/Support/SafeHttp.php` (`MSecSafeFetch1Test`) and the
docreader twin (`agent-runtime/docreader/test_server.py`).
"""
from __future__ import annotations

import asyncio
import base64
import os
import socket
import sys
import tempfile
import types
import unittest
from unittest import mock

# --- stub `mcp.server.fastmcp` so `import server` needs no MCP deps -------
#
# The stubbed `mcp` and `mcp.server` are PACKAGES, not plain modules: a plain
# module works only while every import names a key set directly in sys.modules,
# and Python answers "'mcp.server' is not a package" the moment it has to
# resolve a middle name itself.
if "mcp.server.fastmcp" not in sys.modules:
    class _FastMCP:
        def __init__(self, *args, **kwargs):
            pass

        def tool(self, *args, **kwargs):
            def deco(fn):
                return fn

            return deco

        def run(self, *args, **kwargs):
            pass

    _fastmcp = types.ModuleType("mcp.server.fastmcp")
    _fastmcp.FastMCP = _FastMCP
    _mcp_server = types.ModuleType("mcp.server")
    _mcp_server.__path__ = []
    _mcp = types.ModuleType("mcp")
    _mcp.__path__ = []
    sys.modules.setdefault("mcp", _mcp)
    sys.modules.setdefault("mcp.server", _mcp_server)
    sys.modules["mcp.server.fastmcp"] = _fastmcp

import chunker  # noqa: E402
import server  # noqa: E402

_PUBLIC_IP = "93.184.216.34"


def _addrinfo(ip: str):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sockaddr = (ip, 80, 0, 0) if family == socket.AF_INET6 else (ip, 80)
    return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr)]


def _resolve_to(ip: str):
    return mock.patch("socket.getaddrinfo", return_value=_addrinfo(ip))


def _fake_httpx(chunks: list[bytes]):
    """A stand-in `httpx` module: AsyncClient.stream() yields `chunks`.

    The real httpx is not on the host python — and the guard must be
    provable without a network anyway. `_load_audio_bytes` imports httpx
    lazily, so injecting this into sys.modules mocks the transport.
    """
    mod = types.ModuleType("httpx")

    class _Resp:
        def raise_for_status(self):
            pass

        async def aiter_bytes(self):
            for c in chunks:
                yield c

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class AsyncClient:
        calls: list[str] = []

        def __init__(self, *args, **kwargs):
            pass

        def stream(self, method, url):
            AsyncClient.calls.append(str(url))
            return _Resp()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    mod.AsyncClient = AsyncClient
    return mod


def _fake_workspace_httpx(content: bytes = b"file-bytes"):
    """A stand-in `httpx` module for the workspace-file broker call."""
    mod = types.ModuleType("httpx")

    class _Resp:
        def __init__(self, body):
            self.content = body

        def raise_for_status(self):
            pass

    class AsyncClient:
        calls: list[dict] = []

        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, params=None, headers=None):
            AsyncClient.calls.append(
                {"url": str(url), "params": params, "headers": dict(headers or {})}
            )
            return _Resp(content)

    mod.AsyncClient = AsyncClient
    return mod


_WORKSPACE_ROOT = os.path.join(tempfile.gettempdir(), "cerase-media-test-workspace")


def _workspace_env(**extra):
    env = {
        "CERASE_TOOL_WORKSPACE_ROOT": _WORKSPACE_ROOT,
        "CERASE_CONTROL_PLANE_URL": "https://control.example",
    }
    env.update(extra)
    return env


def _load_workspace(binding: str = "binding-1") -> bytes:
    path = os.path.join(_WORKSPACE_ROOT, "missing.png")
    return asyncio.run(server._load_workspace_bytes("agent-1", path, binding))


def _load(audio_url: str) -> bytes:
    return asyncio.run(server._load_audio_bytes("a1", None, audio_url, None))


class ValidateFetchUrlRejectsTest(unittest.TestCase):
    """Every hostile shape is refused with ValueError (fail closed)."""

    def test_file_scheme_rejected(self):
        with self.assertRaises(ValueError):
            server._validate_fetch_url("file:///etc/passwd")

    def test_ftp_scheme_rejected(self):
        with self.assertRaises(ValueError):
            server._validate_fetch_url("ftp://example.com/note.mp3")

    def test_metadata_ip_rejected(self):
        with self.assertRaises(ValueError):
            server._validate_fetch_url("http://169.254.169.254/latest/meta-data/")

    def test_rfc1918_ip_rejected(self):
        for ip in ("10.0.0.8", "172.16.3.4", "192.168.1.10"):
            with self.subTest(ip=ip), self.assertRaises(ValueError):
                server._validate_fetch_url(f"http://{ip}/x")

    def test_loopback_rejected(self):
        with self.assertRaises(ValueError):
            server._validate_fetch_url("http://127.0.0.1:4000/x")

    def test_localhost_hostname_rejected(self):
        with _resolve_to("127.0.0.1"), self.assertRaises(ValueError):
            server._validate_fetch_url("http://localhost/x")

    def test_hostname_resolving_private_rejected(self):
        with _resolve_to("10.9.8.7"), self.assertRaises(ValueError):
            server._validate_fetch_url("http://cerase-litellm/x")

    def test_unresolvable_host_fails_closed(self):
        with mock.patch(
            "socket.getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")
        ), self.assertRaises(ValueError):
            server._validate_fetch_url("https://no-such-host.invalid/a.mp3")

    def test_allowlist_blocks_other_hosts(self):
        env = {"CERASE_FETCH_ALLOWED_HOSTS": "cdn.example.com"}
        with mock.patch.dict(os.environ, env), _resolve_to(_PUBLIC_IP):
            with self.assertRaises(ValueError):
                server._validate_fetch_url("https://evil.example.net/a.mp3")
            server._validate_fetch_url("https://cdn.example.com/a.mp3")


class LoadAudioBytesSinkTest(unittest.TestCase):
    """The audio_url sink routes through the guard + bounds the read."""

    def test_file_url_rejected_before_transport(self):
        fake = _fake_httpx([b"nope"])
        fake.AsyncClient.calls = []
        with mock.patch.dict(sys.modules, {"httpx": fake}):
            with self.assertRaises(ValueError):
                _load("file:///etc/passwd")
        self.assertEqual(fake.AsyncClient.calls, [])

    def test_metadata_url_rejected(self):
        with self.assertRaises(ValueError):
            _load("http://169.254.169.254/latest/meta-data/")

    def test_rfc1918_url_rejected(self):
        with self.assertRaises(ValueError):
            _load("http://10.0.0.8/note.ogg")

    def test_public_https_url_fetches(self):
        fake = _fake_httpx([b"RIFF", b"data"])
        with _resolve_to(_PUBLIC_IP), mock.patch.dict(sys.modules, {"httpx": fake}):
            raw = _load("https://cdn.example.com/note.wav")
        self.assertEqual(raw, b"RIFFdata")

    def test_oversized_download_rejected(self):
        fake = _fake_httpx([b"x" * 10, b"y" * 10])
        with _resolve_to(_PUBLIC_IP), mock.patch.dict(
            sys.modules, {"httpx": fake}
        ), mock.patch.object(server, "_MAX_FETCH_BYTES", 16):
            with self.assertRaises(ValueError):
                _load("https://cdn.example.com/note.wav")


class WorkspaceFileBindingTest(unittest.TestCase):
    """The broker call carries the agent's binding, never the shared secret."""

    def test_the_call_sends_the_binding_and_no_authorization(self):
        fake = _fake_workspace_httpx(b"image")
        fake.AsyncClient.calls = []
        env = _workspace_env(CERASE_INTERNAL_SECRET="shared-secret")
        with mock.patch.dict(os.environ, env), mock.patch.dict(
            sys.modules, {"httpx": fake}
        ):
            raw = _load_workspace(binding="binding-1")
        self.assertEqual(raw, b"image")
        call = fake.AsyncClient.calls[0]
        self.assertEqual(call["headers"], {"X-Cerase-Agent-Binding": "binding-1"})
        self.assertNotIn("Authorization", call["headers"])

    def test_the_call_works_with_the_shared_secret_unset(self):
        fake = _fake_workspace_httpx(b"image")
        fake.AsyncClient.calls = []
        with mock.patch.dict(os.environ, _workspace_env()):
            os.environ.pop("CERASE_INTERNAL_SECRET", None)
            with mock.patch.dict(sys.modules, {"httpx": fake}):
                raw = _load_workspace(binding="binding-1")
        self.assertEqual(raw, b"image")
        self.assertEqual(len(fake.AsyncClient.calls), 1)

    def test_a_call_without_a_binding_is_refused_before_the_network(self):
        fake = _fake_workspace_httpx()
        fake.AsyncClient.calls = []
        with mock.patch.dict(os.environ, _workspace_env()), mock.patch.dict(
            sys.modules, {"httpx": fake}
        ):
            with self.assertRaisesRegex(ValueError, "agent_binding"):
                _load_workspace(binding="")
        self.assertEqual(fake.AsyncClient.calls, [])


class TranscriptionTokenBudgetTest(unittest.TestCase):
    """The output ceiling is a rule, not a habit.

    Measured on a running appliance: with no `max_tokens`, three
    of five transcriptions returned the model's own 65,535-token ceiling, and
    a five-minute voice note billed 58x a one-minute one. These cases pin the
    ceiling ITSELF rather than a copy of the arithmetic — `transcription_token_budget`
    is public and pure exactly so this test can call the shipped rule.
    """

    def test_short_audio_gets_the_floor(self):
        # Below the floor the rate is meaningless: a 2-second clip would earn
        # 80 tokens and a legitimate answer could not fit.
        self.assertEqual(server.transcription_token_budget(2), server._TRANSCRIBE_MIN_TOKENS)

    def test_unknown_duration_gets_the_floor_rather_than_no_ceiling(self):
        # ffprobe returning nothing must not become "unbounded" — that is the
        # exact defect this milestone exists for.
        for unknown in (0, 0.0, -1):
            self.assertEqual(
                server.transcription_token_budget(unknown), server._TRANSCRIBE_MIN_TOKENS
            )

    def test_budget_scales_with_duration(self):
        five_min = server.transcription_token_budget(300)
        self.assertEqual(five_min, 300 * server._TRANSCRIBE_TOKENS_PER_AUDIO_SECOND)

    def test_long_audio_is_bounded_by_the_hard_cap_not_by_the_rate(self):
        # THE case this whole milestone is about, and the one a per-second rate
        # alone gets wrong: at any generous rate an hour of audio computes a
        # budget ABOVE the model's own 65,535 ceiling, so the model would bind
        # first and the runaway would be back. Written first, and it failed.
        one_hour = server.transcription_token_budget(3600)
        self.assertEqual(one_hour, server._TRANSCRIBE_MAX_TOKENS)
        self.assertLess(one_hour, 65_535)

    def test_budget_is_generous_against_real_speech(self):
        # Dense speech is ~3 words/second and ~1.5 tokens/word, so ~4.5
        # tokens/second, and Italian tokenises worse than that. The budget must
        # sit several times above it or an honest transcript would be cut.
        self.assertGreater(server.transcription_token_budget(600) / 600, 4.5 * 2)
        # And an hour of dense Italian speech (~13,500 tokens) still fits under
        # the hard cap, so the cap bounds runaways rather than real work.
        self.assertGreater(server._TRANSCRIBE_MAX_TOKENS, 13_500 * 2)


class TranscriptionTruncationIsReportedTest(unittest.TestCase):
    """A ceiling that truncates in silence hands back a transcript that LOOKS whole."""

    def _multimodal_with(self, finish_reason, text="ciao"):
        class _Msg:
            content = text

        class _Choice:
            message = _Msg()

        _Choice.finish_reason = finish_reason

        class _Resp:
            choices = [_Choice()]

        class _Completions:
            def __init__(self):
                self.kwargs = None

            async def create(self, **kwargs):
                self.kwargs = kwargs
                return _Resp()

        completions = _Completions()
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=completions)
        )
        with mock.patch.object(server, "_client", lambda: client):
            out = asyncio.run(server._multimodal("agent", [], max_tokens=123))
        return out, completions.kwargs

    def test_length_stop_is_marked(self):
        out, _ = self._multimodal_with("length")
        self.assertTrue(out.endswith(server.TRUNCATION_MARKER))

    def test_normal_stop_is_not_marked(self):
        out, _ = self._multimodal_with("stop")
        self.assertNotIn(server.TRUNCATION_MARKER, out)

    def test_max_tokens_is_actually_sent(self):
        # The regression that matters: a budget computed and never passed to
        # the provider is a ceiling that does not exist.
        _, kwargs = self._multimodal_with("stop")
        self.assertEqual(kwargs.get("max_tokens"), 123)

    def test_omitted_budget_sends_no_max_tokens(self):
        # OCR and image description must keep their previous behaviour.
        class _Completions:
            def __init__(self):
                self.kwargs = None

            async def create(self, **kwargs):
                self.kwargs = kwargs
                raise RuntimeError("stop here")

        completions = _Completions()
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=completions)
        )
        with mock.patch.object(server, "_client", lambda: client):
            with self.assertRaises(RuntimeError):
                asyncio.run(server._multimodal("agent", []))
        self.assertNotIn("max_tokens", completions.kwargs)


class TranscriptionDeclaresItsCallTypeTest(unittest.TestCase):
    """A transcription is not a turn, and only the call that is one says so."""

    def _call(self, coro):
        class _Msg:
            content = "ciao"

        class _Choice:
            message = _Msg()
            finish_reason = "stop"

        class _Resp:
            choices = [_Choice()]

        class _Completions:
            def __init__(self):
                self.kwargs = None

            async def create(self, **kwargs):
                self.kwargs = kwargs
                return _Resp()

        completions = _Completions()
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=completions)
        )
        with mock.patch.object(server, "_client", lambda: client):
            asyncio.run(coro)
        return completions.kwargs

    def test_a_transcription_piece_declares_transcription(self):
        # Every piece is a transcription, so each one must carry the label --
        # otherwise the rollup counts a meeting's audio as conversation turns.
        kwargs = self._call(
            server._transcribe_piece("agent-1", b"\x00" * 10, 30.0, True)
        )
        self.assertEqual(
            kwargs.get("extra_headers"),
            {"x-cerase-call-type": "transcription"},
        )

    def test_an_ocr_call_declares_no_call_type(self):
        # OCR and image description are not transcriptions, and a header here
        # would move them off the conversation line they still belong to.
        kwargs = self._call(
            server._multimodal("agent-1", [{"type": "text", "text": "x"}])
        )
        self.assertNotIn(
            "x-cerase-call-type", kwargs.get("extra_headers") or {}
        )


class TranscribeChunkingTest(unittest.TestCase):
    """Long audio is cut, transcribed in parallel and re-assembled.

    ffmpeg is stubbed here: what these cases pin is the orchestration -- how
    many model calls a recording costs, what each one is allowed to spend, in
    what order the text is assembled and what happens when the caller walks
    away. The audio handling itself is exercised against real audio in the
    live tier, where a model can say whether the cut was in a sensible place.
    """

    def setUp(self):
        self.slices = []
        self.detected = []
        self.runs = [(0.0, 1e9)]

        async def fake_speech_runs(mp3):
            self.detected.append(mp3)
            return self.runs

        patcher = mock.patch.object(server, "_speech_runs", fake_speech_runs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, duration, texts=None, runs=None, **kwargs):
        """Drive `transcribe_audio` over a recording of `duration` seconds.

        The stand-in model reads back which slice it was handed, so a case can
        assert on the piece a call belongs to rather than on the order the
        calls happened to start in -- they run concurrently.
        """
        import vad

        self.runs = [(0.0, 1e9)] if runs is None else runs
        self.plan = chunker.plan_chunks(
            duration,
            turns=kwargs.get("turns"),
            speech=vad.stretches(self.runs, duration),
        )
        self.calls = {}

        async def fake_normalise(raw):
            return b"NORMALISED", duration

        async def fake_slice(mp3, start, chunk_duration):
            self.slices.append((start, chunk_duration))
            return f"SLICE:{start}".encode()

        async def fake_multimodal(agent_id, content, max_tokens=None, extra_headers=None):
            payload = base64.b64decode(content[1]["input_audio"]["data"]).decode()
            start = float(payload.split(":")[1])
            index = [c.start for c in self.plan].index(start)
            self.calls[index] = max_tokens
            if texts is None:
                return f"piece {index}"
            return texts[index]

        with mock.patch.object(server, "_normalise_to_mp3", fake_normalise), \
             mock.patch.object(server, "_slice_mp3", fake_slice), \
             mock.patch.object(server, "_multimodal", fake_multimodal):
            return asyncio.run(server.transcribe_audio("agent-1", b"RAW", **kwargs))

    def test_a_voice_note_is_still_one_model_call(self):
        result = self._run(45.0)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(result["text"], "piece 0")
        self.assertEqual(len(result["segments"]), 1)

    def test_a_short_recording_is_still_padded_with_the_lead_silence(self):
        # The model drops the opening sentence of audio that starts on a word,
        # so even an uncut recording goes through the slicer to gain it.
        self._run(45.0)
        self.assertEqual(self.slices, [(0.0, 45.0)])

    def test_an_hour_becomes_many_calls_each_bounded_by_its_own_chunk(self):
        self._run(3600.0)
        self.assertEqual(len(self.calls), 30)
        # The ceiling that matters is the chunk's, not the recording's: a
        # budget derived from an hour would be the runaway the cap prevents.
        whole = server.transcription_token_budget(3600.0)
        for index, budget in self.calls.items():
            self.assertLess(budget, whole)
            self.assertEqual(
                budget, server.transcription_token_budget(self.plan[index].duration)
            )

    def test_the_transcript_is_assembled_in_time_order(self):
        result = self._run(300.0, texts=[
            "the surveyor counted the containers twice",
            "counted the containers twice before the tide turned",
            "before the tide turned and the crew went home",
        ])
        self.assertEqual(
            result["text"],
            "the surveyor counted the containers twice before the tide turned"
            " and the crew went home",
        )

    def test_the_segments_put_back_together_are_the_transcript(self):
        # A meeting driver reads the segments, not the assembled text. If they
        # carried what each chunk heard, every seam would be in there twice.
        result = self._run(300.0, texts=[
            "the surveyor counted the containers twice",
            "counted the containers twice before the tide turned",
            "before the tide turned and the crew went home",
        ])
        self.assertEqual(
            "".join(segment["text"] for segment in result["segments"]),
            result["text"],
        )

    def test_a_truncated_chunk_is_reported_for_the_whole_transcript(self):
        result = self._run(
            300.0, texts=["fine", "cut off" + server.TRUNCATION_MARKER, "fine again"]
        )
        self.assertTrue(result["truncated"])

    def test_no_more_than_the_configured_number_of_calls_run_at_once(self):
        live = 0
        peak = 0

        async def fake_normalise(raw):
            return b"NORMALISED", 3600.0

        async def fake_slice(mp3, start, duration):
            return b"SLICE"

        async def fake_multimodal(agent_id, content, max_tokens=None, extra_headers=None):
            nonlocal live, peak
            live += 1
            peak = max(peak, live)
            await asyncio.sleep(0)
            live -= 1
            return "text"

        with mock.patch.object(server, "_normalise_to_mp3", fake_normalise), \
             mock.patch.object(server, "_slice_mp3", fake_slice), \
             mock.patch.object(server, "_multimodal", fake_multimodal):
            asyncio.run(server.transcribe_audio("agent-1", b"RAW"))
        self.assertLessEqual(peak, server._TRANSCRIBE_CONCURRENCY)

    def test_the_first_piece_is_delivered_before_the_last_one_is_transcribed(self):
        """The point of chunking a meeting: text while it is still being spoken."""
        release = None
        seen = []

        async def fake_normalise(raw):
            return b"NORMALISED", 400.0

        async def fake_slice(mp3, start, duration):
            return b"SLICE"

        async def fake_multimodal(agent_id, content, max_tokens=None, extra_headers=None):
            if len(seen) == 0:
                seen.append("first call")
                return "opening words"
            await release.wait()
            return "closing words"

        async def drive():
            nonlocal release
            release = asyncio.Event()
            pieces = server.iter_transcription("agent-1", b"RAW")
            first = await pieces.__anext__()
            still_waiting = not release.is_set()
            release.set()
            await pieces.aclose()
            return first, still_waiting

        with mock.patch.object(server, "_normalise_to_mp3", fake_normalise), \
             mock.patch.object(server, "_slice_mp3", fake_slice), \
             mock.patch.object(server, "_multimodal", fake_multimodal):
            first, still_waiting = asyncio.run(drive())
        self.assertEqual(first["delta"], "opening words")
        self.assertTrue(still_waiting)

    def test_a_caller_that_walks_away_cancels_the_calls_it_did_not_wait_for(self):
        """An abandoned stream must not keep billing for text nobody reads."""
        started = []
        cancelled = []

        async def fake_normalise(raw):
            return b"NORMALISED", 3600.0

        async def fake_slice(mp3, start, duration):
            return b"SLICE"

        async def fake_multimodal(agent_id, content, max_tokens=None, extra_headers=None):
            started.append(1)
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(1)
                raise
            return "text"

        async def drive():
            pieces = server.iter_transcription("agent-1", b"RAW")
            task = asyncio.ensure_future(pieces.__anext__())
            await asyncio.sleep(0.05)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await pieces.aclose()
            await asyncio.sleep(0.05)

        with mock.patch.object(server, "_normalise_to_mp3", fake_normalise), \
             mock.patch.object(server, "_slice_mp3", fake_slice), \
             mock.patch.object(server, "_multimodal", fake_multimodal):
            asyncio.run(drive())
        self.assertGreater(len(started), 0)
        self.assertEqual(len(cancelled), len(started))

    def test_a_speaker_timeline_moves_the_cuts_onto_the_turn_changes(self):
        turns = [chunker.Turn(0, 131, "a"), chunker.Turn(131, 400, "b")]
        self._run(400.0, texts=["a", "b", "c", "d"], turns=turns)
        self.assertEqual(self.slices[0], (0.0, 131.0))
        self.assertEqual(self.slices[1][0], 131.0)

    def test_a_single_speech_stretch_is_the_only_thing_sliced(self):
        result = self._run(245.0, runs=[(0.2, 5.0)])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.slices), 1)
        start, duration = self.slices[0]
        self.assertAlmostEqual(start, 0.0)
        self.assertAlmostEqual(duration, 6.0)
        self.assertTrue(
            all(start + length <= 6.0 for start, length in self.slices)
        )
        self.assertEqual(len(result["segments"]), 1)

    def test_silence_alone_costs_no_model_call(self):
        result = self._run(245.0, runs=[])
        self.assertEqual(self.calls, {})
        self.assertEqual(self.slices, [])
        self.assertEqual(result["text"], "")
        self.assertEqual(result["segments"], [])
        self.assertFalse(result["repeated"])
        # The recording still lasted what it lasted, though nothing in it was said.
        self.assertEqual(result["duration_seconds"], 245.0)

    def test_a_long_silence_between_speech_stretches_is_not_sliced(self):
        self._run(600.0, runs=[(0.0, 100.0), (300.0, 550.0)])
        self.assertGreaterEqual(len(self.slices), 2)
        for start, duration in self.slices:
            self.assertTrue(start + duration <= 101.0 or start >= 299.0)

    def test_the_detector_is_handed_the_levelled_audio(self):
        self._run(45.0)
        self.assertEqual(self.detected, [b"NORMALISED"])

    def test_a_looping_chunk_is_cut_and_reported(self):
        result = self._run(45.0, texts=[" ".join(["the"] * 30)])
        self.assertEqual(
            result["text"], "the" + chunker.REPETITION_MARKER
        )
        self.assertTrue(result["repeated"])
        self.assertFalse(result["truncated"])

    def test_a_transcript_that_does_not_loop_is_not_reported(self):
        text = "one ordinary sentence with no loop in it"
        result = self._run(45.0, texts=[text])
        self.assertEqual(result["text"], text)
        self.assertFalse(result["repeated"])

    def test_the_transcribe_tool_reports_repetition(self):
        async def fake_load(*args, **kwargs):
            return b"RAW"

        async def fake_transcribe_audio(agent_id, raw, turns=None):
            return {
                "text": "cut" + chunker.REPETITION_MARKER,
                "model": "model",
                "truncated": False,
                "repeated": True,
                "duration_seconds": 1.0,
                "segments": [],
            }

        with mock.patch.object(server, "_load_audio_bytes", fake_load), \
             mock.patch.object(server, "transcribe_audio", fake_transcribe_audio):
            result = asyncio.run(server.transcribe("agent-1", audio_base64="eA=="))
        self.assertTrue(result["repeated"])


if __name__ == "__main__":
    unittest.main()


class WhatTheModelIsHandedTest(unittest.TestCase):
    """The 18:00 Meet on guidance, 11 October: about a minute of Italian came
    back as «It's too late.». The recording held a voice, mostly quiet (−40 to
    −55 dB RMS per half-second, loud only for ten seconds), and no beep. The
    same model, handed a quiet recording of one Italian sentence read eight
    times, answered one sentence in 3 of 9 runs; levelled first, 0 of 16."""

    def _level(self, mp3: bytes) -> float:
        import re
        import subprocess
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".mp3") as f:
            f.write(mp3)
            f.flush()
            out = subprocess.run(
                ["ffmpeg", "-nostats", "-hide_banner", "-i", f.name, "-af", "volumedetect", "-f", "null", "-"],
                capture_output=True, text=True, check=True,
            ).stderr
        return float(re.search(r"mean_volume: (-?[0-9.]+) dB", out).group(1))

    def test_a_quiet_recording_reaches_the_model_levelled(self):
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "fixtures", "meeting-quiet-speech.webm"), "rb") as f:
            raw = f.read()
        mp3, _ = asyncio.run(server._normalise_to_mp3(raw))
        # The fixture is at about −61 dB; a voice the model is handed sits
        # where a voice in a call does.
        self.assertGreater(self._level(mp3), -35.0)

    def test_the_transcriber_takes_no_language(self):
        # Decided on 11 October: people may speak another language than the
        # organisation's, and the model tells which on its own.
        import inspect

        for fn in (server.transcribe, server.transcribe_audio, server.iter_transcription, server._transcribe_piece):
            self.assertNotIn("language", inspect.signature(fn).parameters, fn.__name__)

    def test_the_prompt_names_no_language_and_asks_for_no_translation(self):
        seen = []

        async def fake_multimodal(agent_id, content, max_tokens=None, extra_headers=None):
            seen.append(content[0]["text"])
            return "testo"

        with mock.patch.object(server, "_multimodal", fake_multimodal):
            asyncio.run(server._transcribe_piece("agent-1", b"MP3", 30.0, True))
        self.assertNotIn("The audio is in", seen[0])
        self.assertIn("never translate", seen[0])


class ImageDataUrlTest(unittest.TestCase):
    """`image_base64` takes plain base64 as well as a data URL.

    Handed to the model bare, plain base64 answered 400 «Invalid URL format»
    on lt-name-1 on 20 October; the type is read from the image bytes.
    """

    def _resolve(self, image_base64=None, image_url=None):
        return asyncio.run(
            server._image_data_url("agent-1", None, image_url, image_base64)
        )

    @staticmethod
    def _b64(raw: bytes) -> str:
        return base64.b64encode(raw).decode("ascii")

    def test_plain_png_base64_becomes_a_png_data_url(self):
        payload = self._b64(b"\x89PNG\r\n\x1a\n" + b"pixels")
        result = self._resolve(image_base64=payload)
        self.assertTrue(result.startswith("data:image/png;base64,"), result)
        self.assertTrue(result.endswith(payload), result)

    def test_plain_jpeg_base64_becomes_a_jpeg_data_url(self):
        payload = self._b64(b"\xff\xd8\xff\xe0" + b"pixels")
        result = self._resolve(image_base64=payload)
        self.assertTrue(result.startswith("data:image/jpeg;base64,"), result)
        self.assertTrue(result.endswith(payload), result)

    def test_plain_gif_base64_becomes_a_gif_data_url(self):
        payload = self._b64(b"GIF89a" + b"pixels")
        result = self._resolve(image_base64=payload)
        self.assertTrue(result.startswith("data:image/gif;base64,"), result)
        self.assertTrue(result.endswith(payload), result)

    def test_plain_webp_base64_becomes_a_webp_data_url(self):
        payload = self._b64(b"RIFF" + (4).to_bytes(4, "little") + b"WEBP" + b"pixels")
        result = self._resolve(image_base64=payload)
        self.assertTrue(result.startswith("data:image/webp;base64,"), result)
        self.assertTrue(result.endswith(payload), result)

    def test_an_existing_data_url_is_returned_unchanged(self):
        payload = self._b64(b"\x89PNG\r\n\x1a\n" + b"pixels")
        data_url = f"data:image/png;base64,{payload}"
        self.assertEqual(self._resolve(image_base64=data_url), data_url)

    def test_an_http_image_url_is_returned_unchanged(self):
        url = "https://example.com/a.png"
        self.assertEqual(self._resolve(image_url=url), url)

    def test_base64_wrapped_in_whitespace_is_accepted(self):
        payload = self._b64(b"\x89PNG\r\n\x1a\n" + b"pixels")
        wrapped = "\n  " + payload[:8] + "\r\n" + payload[8:] + "  \n"
        result = self._resolve(image_base64=wrapped)
        self.assertTrue(result.startswith("data:image/png;base64,"), result)
        self.assertTrue(result.endswith(payload), result)
        self.assertNotRegex(result, r"\s")


class ImageAlphaTest(unittest.TestCase):
    """An image with an alpha channel reaches the model laid on white.

    The vision model reads a transparent pixel as black, so a screenshot or a
    diagram with a transparent background arrives as black where the author
    drew nothing. The connector composites the image onto white before it
    builds the data URL; an opaque image is still handed over byte for byte.
    """

    SIZE = (40, 20)
    TRANSPARENT = (0, 0)
    STROKE = (5, 5)

    @staticmethod
    def _png(image, **kwargs) -> bytes:
        import io

        buffer = io.BytesIO()
        image.save(buffer, format="PNG", **kwargs)
        return buffer.getvalue()

    @staticmethod
    def _b64(raw: bytes) -> str:
        return base64.b64encode(raw).decode("ascii")

    @staticmethod
    def _rgba():
        from PIL import Image, ImageDraw

        image = Image.new("RGBA", ImageAlphaTest.SIZE, (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.rectangle([2, 2, 10, 8], fill=(0, 0, 0, 255))
        draw.rectangle([20, 10, 35, 17], fill=(0, 0, 0, 255))
        return image

    @staticmethod
    def _palette():
        from PIL import Image, ImageDraw

        image = Image.new("P", ImageAlphaTest.SIZE, 0)
        image.putpalette([0, 0, 0] * 256)
        draw = ImageDraw.Draw(image)
        draw.rectangle([2, 2, 10, 8], fill=1)
        draw.rectangle([20, 10, 35, 17], fill=1)
        image.info["transparency"] = 0
        return image

    @staticmethod
    def _la():
        from PIL import Image, ImageDraw

        image = Image.new("LA", ImageAlphaTest.SIZE, (0, 0))
        draw = ImageDraw.Draw(image)
        draw.rectangle([2, 2, 10, 8], fill=(0, 255))
        draw.rectangle([20, 10, 35, 17], fill=(0, 255))
        return image

    @staticmethod
    def _rgb():
        from PIL import Image, ImageDraw

        image = Image.new("RGB", ImageAlphaTest.SIZE, (12, 34, 56))
        draw = ImageDraw.Draw(image)
        draw.rectangle([2, 2, 10, 8], fill=(200, 30, 90))
        draw.rectangle([20, 10, 35, 17], fill=(10, 220, 40))
        return image

    def _sent_url(self, **kwargs) -> str:
        sent = []

        async def fake_multimodal(agent_id, content, max_tokens=None, extra_headers=None):
            sent.append(content)
            return "described"

        with mock.patch.object(server, "_multimodal", fake_multimodal):
            asyncio.run(server.describe_image("agent-1", **kwargs))
        return sent[0][1]["image_url"]["url"]

    def _sent_image(self, **kwargs):
        import io

        from PIL import Image

        url = self._sent_url(**kwargs)
        self.assertTrue(url.startswith("data:image/png;base64,"), url[:40])
        image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        image.load()
        return image

    def _sent_image_from_path(self, raw: bytes):
        async def fake_load(agent_id, path, binding=""):
            return raw

        with mock.patch.object(server, "_load_workspace_bytes", fake_load):
            return self._sent_image(path="shot.png")

    def _assert_laid_on_white(self, image):
        self.assertEqual(image.size, self.SIZE)
        self.assertNotIn("A", image.mode)
        self.assertNotIn("transparency", image.info)
        self.assertEqual(image.getpixel(self.TRANSPARENT), (255, 255, 255))
        self.assertEqual(image.getpixel(self.STROKE), (0, 0, 0))

    def test_rgba_strokes_are_laid_on_white_by_base64(self):
        self._assert_laid_on_white(
            self._sent_image(image_base64=self._b64(self._png(self._rgba())))
        )

    def test_rgba_strokes_are_laid_on_white_by_path(self):
        self._assert_laid_on_white(self._sent_image_from_path(self._png(self._rgba())))

    def test_rgba_strokes_are_laid_on_white_by_data_url(self):
        payload = self._b64(self._png(self._rgba()))
        self._assert_laid_on_white(
            self._sent_image(image_base64=f"data:image/png;base64,{payload}")
        )

    def test_a_palette_image_with_transparency_is_laid_on_white(self):
        raw = self._png(self._palette(), transparency=0)
        self._assert_laid_on_white(self._sent_image(image_base64=self._b64(raw)))

    def test_an_la_image_is_laid_on_white(self):
        self._assert_laid_on_white(
            self._sent_image(image_base64=self._b64(self._png(self._la())))
        )

    def test_an_opaque_image_is_sent_byte_for_byte(self):
        raw = self._png(self._rgb())
        url = self._sent_url(image_base64=self._b64(raw))
        self.assertEqual(base64.b64decode(url.split(",", 1)[1]), raw)

    def test_a_semi_transparent_stroke_is_mixed_with_white(self):
        from PIL import Image

        image = Image.new("RGBA", self.SIZE, (255, 255, 255, 255))
        image.putpixel((10, 10), (0, 0, 0, 128))
        sent = self._sent_image(image_base64=self._b64(self._png(image)))
        self.assertEqual(sent.size, self.SIZE)
        red, green, blue = sent.convert("RGB").getpixel((10, 10))
        for channel in (red, green, blue):
            self.assertAlmostEqual(channel, 127, delta=2)

    def test_bytes_that_are_not_an_image_pass_through_unchanged(self):
        payload = self._b64(b"\x89PNG\r\n\x1a\n" + b"pixels")
        self.assertEqual(
            self._sent_url(image_base64=payload),
            f"data:image/png;base64,{payload}",
        )
