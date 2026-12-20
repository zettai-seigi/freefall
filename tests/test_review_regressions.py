"""Bugs found in a whole-project review, each with the case that showed it.

Offline: fake sockets, fake planners and pixels; no model, capture or input.
"""

import asyncio
import io
import json
import os
import sys
from types import SimpleNamespace

import httpx
import pytest

from freefall.brain.loop import Printer
from freefall.capture import backends
from freefall.clock import SessionClock
from freefall.commands import Command, Rejected, parse_line
from freefall.config import Config, ConfigError, load_config, self_hosted_hosts
from freefall.decide.base import MalformedDecision, Question
from freefall.decide.structured import StructuredDecider
from freefall.point.dexter import PointResult
from freefall.providers import _http, _ws, chatgpt
from freefall.providers.base import Message, ProviderError
from freefall.providers.fake import FakeProvider
from freefall.providers.gemini import GeminiProvider
from freefall.providers.openai_compatible import OpenAICompatibleProvider
from freefall.safety.gate import SafetyGate
from freefall.server.dispatch import RECOVERY_HINTS, wire_line
from freefall.server.session import Session
from freefall.types import DisplayGeometry

from brain_host import as_brain_host
from test_chatgpt_provider import MSGS, MemoryTransport, fake_codex
from test_elements import client
from test_pointer import brain_with
from test_server import send
from ws_test_server import socket_dir


@pytest.fixture(autouse=True)
def _mac_brain(monkeypatch):
    as_brain_host(monkeypatch, "macos")


# ---------------------------------------------------------------- the gate sees what the client types
@pytest.mark.parametrize(
    "line, text",
    [
        ('type "ok\\nbye"\u200b', '"ok\\nbye"\u200b'),
        ('type \r"x"', "x"),
        ('type "a"\u2028', "a"),
        ("type hello world", "hello world"),
        ('type "say \\"hi\\""', 'say "hi"'),
    ],
)
def test_the_line_sent_spells_exactly_the_text_the_gate_judged(line, text):
    cmd = parse_line(line)
    assert isinstance(cmd, Command) and cmd.args["text"] == text
    sent = wire_line(cmd)
    body = sent.removeprefix("type ")
    assert body[0] == body[-1] == '"', "nothing outside the quotes for a client to trim differently"
    again = parse_line(sent)
    assert again.args["text"] == text and wire_line(again) == sent


@pytest.mark.parametrize(
    "text",
    [
        "rm -r -f ~/Documents",
        "rm -f -r ~/Documents",
        "rm -R --force ~/Documents",
        "rm --recursive --force ~/Documents",
        "rm -v -rf ~/Documents",
        "cd /tmp && rm ~/Documents -r -f",
    ],
)
def test_rm_with_split_or_long_flags_is_denied(text):
    gate = SafetyGate(platform="macos", confirmations=False)
    assert gate.rule_check(Command("type", {"text": text}, raw=""), []).action == "deny"


@pytest.mark.parametrize("text", ["rm -r build", "rm -f a.txt", "rm -r a; ls -f", "rm it, then print -fast -r"])
def test_plain_rm_and_prose_are_not_denied(text):
    gate = SafetyGate(platform="macos", confirmations=False)
    v = gate.rule_check(Command("type", {"text": text}, raw=""), [])
    assert v is None or v.action != "deny"


# ---------------------------------------------------------------- focus of the app keys really go to
async def background_run(monkeypatch, script, *, bundle=True):
    """Background mode without a target app, Safari in front with its search
    field focused. Returns (lines run, confirmations asked)."""
    monkeypatch.setenv("FREEFALL_FAKE_ANSWERS", json.dumps({"risk": 0.4, "step_done": 1.0}))
    monkeypatch.setattr("freefall.server.session.get_provider", lambda *_: FakeProvider(script=[script]))
    monkeypatch.setattr(Session, "scripted_ok", lambda self, mode: True)
    ran, asked = [], []
    async with client(decider="fake", target=None, platform="macos", mode="background") as (ws, _):
        await send(
            ws,
            "client.state",
            held=[],
            frontmost_app="Safari",
            pointer=dict(x=1, y=1),
            ax_focus=dict(role="AXSearchField", title="Search"),
            **({"frontmost_bundle": "com.apple.Safari"} if bundle else {}),
        )
        await asyncio.sleep(0.05)
        await send(ws, "input.text.append", text="Tidy up.")
        async with asyncio.timeout(10):
            while True:
                event = json.loads(await ws.recv())
                kind, data = event["type"], event["data"]
                if kind == "computer.commands":
                    for c in data["cmds"]:
                        ran.append(c["line"])
                        await send(ws, "computer.command.results", results=[dict(cmd_id=c["cmd_id"], at=1, ok=True)])
                elif kind == "confirm.request":
                    asked.append(data["summary"])
                    await send(ws, "confirm.reply", confirm_id=data["confirm_id"], approved=False)
                elif kind == "task.updated" and data.get("state") in ("done", "stopped", "failed", "cancelled"):
                    return ran, asked


def test_return_after_a_scroll_over_another_app_asks(monkeypatch):
    """The scroll moved the keys to the app under it; the search field
    reported in front says nothing about what Return submits there."""
    ran, asked = asyncio.run(background_run(monkeypatch, 'scroll 120 90 0 120\npress return\ndone "x"\n'))
    assert "press return" not in ran and len(asked) == 1


def test_a_front_app_focus_without_its_bundle_does_not_count(monkeypatch):
    """No bundle: the client says keys go to another app than the one in front."""
    ran, asked = asyncio.run(background_run(monkeypatch, 'press return\ndone "x"\n', bundle=False))
    assert "press return" not in ran and len(asked) == 1


def test_return_in_the_search_field_keys_go_to_still_runs(monkeypatch):
    ran, asked = asyncio.run(background_run(monkeypatch, 'press return\ndone "x"\n'))
    assert "press return" in ran and not asked


def test_nothing_runs_after_a_point_that_failed():
    class Down:
        name = "fakepointer"

        async def point(self, instruction, **_):
            return PointResult("error", "cannot reach dexter-server")

    brain, backend, _ = brain_with(Down(), ['point "Click the notes field"\ntype "hi"\npress return\n', 'done "x"\n'])
    asyncio.run(brain.run("test"))
    assert backend.posted == []


def test_model_text_cannot_send_terminal_escapes():
    out = io.StringIO()
    printer = Printer(SessionClock(), out)
    printer('say: "\x1b]52;c;cm0=\x07\x9b2J"')
    printer.raw("a\tb\r\x1b[A")
    assert not set(out.getvalue()) & set("\x1b\x07\x9b\r") and "a\tb" in out.getvalue()


def test_a_reformatted_field_is_explained_to_the_planner():
    assert "twice" in RECOVERY_HINTS["insert_unverified"]


# ---------------------------------------------------------------- deciders: a bad answer asks
class Reply:
    name = "fixture"

    def __init__(self, reply):
        self.reply = reply

    async def stream(self, messages, *, images=(), max_tokens=0):
        if isinstance(self.reply, Exception):
            raise self.reply
        yield self.reply


def decide(reply):
    return asyncio.run(StructuredDecider(Reply(reply)).decide([Question("q", "predicate", "Is it?")]))


@pytest.mark.parametrize(
    "reply",
    [
        '{"answers": [{"name": "q"}]}',
        "I can't help with that.",
        ProviderError("no", status=400),
        ProviderError("no", status=403),
    ],
)
def test_a_refusal_or_malformed_answer_is_a_malformed_decision(reply):
    with pytest.raises(MalformedDecision):
        decide(reply)


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_a_busy_decider_is_a_failed_decider(status):
    with pytest.raises(ProviderError):
        decide(ProviderError("busy", status=status))


# ---------------------------------------------------------------- providers
def stream(monkeypatch, provider, body):
    async def run():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
        async with httpx.AsyncClient(transport=transport) as c:
            monkeypatch.setattr(_http, "client", lambda base_url: c)
            return "".join([s async for s in provider.stream([Message("user", "hi")])])

    return asyncio.run(run()), provider.timing


@pytest.mark.parametrize("end, cut", [("", True), ("data: [DONE]\n\n", False)])
def test_a_stream_that_just_closes_is_truncated(monkeypatch, end, cut):
    """`click 640 30` can be the start of `click 640 300`."""
    body = 'data: {"choices": [{"delta": {"content": "click 640 30"}}]}\n\n' + end
    text, timing = stream(monkeypatch, OpenAICompatibleProvider("m", "k", "https://example.invalid"), body)
    assert text == "click 640 30" and timing.truncated is cut and timing.dropped is cut


@pytest.mark.parametrize("finish, cut", [({}, True), ({"finishReason": "STOP"}, False)])
def test_a_gemini_stream_needs_a_finish_reason(monkeypatch, finish, cut):
    event = {"candidates": [{"content": {"parts": [{"text": "click 640 30"}]}, **finish}]}
    provider = GeminiProvider("gemini-3.5-flash-lite", "k", "https://example.invalid")
    _, timing = stream(monkeypatch, provider, f"data: {json.dumps(event)}\n\n")
    assert timing.truncated is cut


def test_a_websocket_with_a_key_does_not_follow_redirects():
    async def run():
        error = RuntimeError("302 to another host")
        connection = _ws.connect("wss://example.invalid", additional_headers={"Authorization": "Bearer x"})
        assert connection.process_redirect(error) is error

    asyncio.run(run())


def test_a_turn_cancelled_before_its_id_arrives_is_interrupted():
    async def run():
        started = asyncio.Event()

        class SlowStart(MemoryTransport):
            async def send(self, msg):
                if msg.get("method") == "turn/start":
                    started.set()
                    self.sent.append(msg)
                    asyncio.get_running_loop().call_later(0.05, self.to_codex.put_nowait, msg)
                    return
                await super().send(msg)

        async def turn(t):
            pass

        t = SlowStart()
        peer = asyncio.create_task(fake_codex(t, turn))
        p = chatgpt.ChatGPTProvider("", argv=["codex", "app-server"], transport_factory=lambda argv, cwd: t)

        async def consume():
            async for _ in p.stream(MSGS):
                pass

        try:
            async with asyncio.timeout(10):
                task = asyncio.create_task(consume())
                await started.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                while not any(m.get("method") == "turn/interrupt" for m in t.sent):
                    await asyncio.sleep(0.01)
        finally:
            peer.cancel()
            await chatgpt.close_all()

    asyncio.run(run())


# ---------------------------------------------------------------- capture exclusions
def test_an_excluded_app_that_opens_later_is_left_out_at_once(monkeypatch):
    class App:
        def __init__(self, bundle):
            self.bundle = bundle

        def bundleIdentifier(self):
            return self.bundle

    class Filter:
        @classmethod
        def alloc(cls):
            return cls()

        def initWithDisplay_excludingApplications_exceptingWindows_(self, display, apps, windows):
            self.excluded = [a.bundle for a in apps]
            return self

    running = [App("com.apple.Safari")]
    content = SimpleNamespace(
        displays=lambda: [SimpleNamespace(displayID=lambda: 1)], applications=lambda: list(running)
    )
    monkeypatch.setitem(sys.modules, "ScreenCaptureKit", SimpleNamespace(SCContentFilter=Filter))
    backend = backends.SCKBackend(["com.example.vault"])
    backend._content = lambda: content
    display = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)
    assert backend._get_filter(display).excluded == []
    running.append(App("com.example.vault"))
    assert backend._get_filter(display).excluded == ["com.example.vault"]


def test_mss_refuses_exclusions_it_cannot_honour():
    with pytest.raises(backends.CaptureError, match="exclude"):
        backends.make_backend("mss", ["com.example.vault"])


# ---------------------------------------------------------------- config
def test_a_mistyped_boolean_variable_is_an_error_not_false(monkeypatch, tmp_path):
    path = tmp_path / "freefall.toml"
    path.write_text("")
    monkeypatch.setenv("FREEFALL_CONFIRMATIONS", "ture")
    with pytest.raises(ConfigError, match="FREEFALL_CONFIRMATIONS"):
        load_config(path)
    monkeypatch.setenv("FREEFALL_CONFIRMATIONS", "")
    assert load_config(path).confirmations is Config().confirmations


def test_nan_is_not_a_threshold(tmp_path):
    path = tmp_path / "freefall.toml"
    name = next(k for k, v in vars(Config()).items() if type(v) is float)
    path.write_text(f"{name} = nan\n")
    with pytest.raises(ValueError, match="finite"):
        load_config(path)


def test_self_hosted_servers_are_reported_by_host_only(monkeypatch):
    for vendor in ("OLLAMA", "VLLM"):
        monkeypatch.delenv(f"FREEFALL_{vendor}_BASE_URL", raising=False)
    urls = {"ollama": "http://user:secret@gpu.example.com:11434/v1", "vllm": "http://[::1]:8000"}
    hosts = self_hosted_hosts(Config(base_urls=urls), "ollama:qwen", "structured:vllm:m", "off", "openai:gpt")
    assert hosts == {"ollama": "gpu.example.com", "vllm": "[::1]"}


# ---------------------------------------------------------------- control socket
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX control socket")
def test_a_long_control_request_is_read_whole(monkeypatch):
    """asyncio's default 64 KiB line limit broke the connection instead."""
    import freefall.server as server

    class Echo:
        async def call(self, op, **a):
            return {"op": op, "chars": len(a["text"])}

    async def run():
        with socket_dir() as tmp:
            path = os.path.join(tmp, "control.sock")
            monkeypatch.setattr(server, "socket_path", lambda port: path)
            monkeypatch.setattr(server, "take_owner_token", lambda: None)
            hubs = []

            class RecordingHub(server.Hub):
                def __init__(self, *a, **kw):
                    super().__init__(*a, **kw)
                    hubs.append(self)

            monkeypatch.setattr(server, "Hub", RecordingHub)
            brain = asyncio.create_task(server.serve("127.0.0.1", 0, Config(provider="fake", decider="fake")))
            async with asyncio.timeout(10):
                while not os.path.exists(path):
                    await asyncio.sleep(0.01)
                hubs[0].sessions.add(Echo())
                reader, writer = await asyncio.open_unix_connection(path)
                writer.write(json.dumps({"op": "run_task", "text": "x" * 200_000}).encode() + b"\n")
                await writer.drain()
                reply = await reader.readline()
                writer.close()
            hubs[0].sessions.clear()
            brain.cancel()
            with pytest.raises(asyncio.CancelledError):
                await brain
            return reply

    assert b"200000" in asyncio.run(run())


@pytest.mark.parametrize(
    "line, count, sent",
    [
        ("click 775 780 left 1", 1, "click 775 780 left x1"),
        ("click 775, 780, RIGHT, 2", 2, "click 775, 780, RIGHT x2"),
        ("click 775 780 left x2", 2, "click 775 780 left x2"),
        ("click 775 780", 1, "click 775 780"),
    ],
)
def test_a_bare_click_count_after_the_button_is_taken(line, count, sent):
    cmd = parse_line(line, width=1280, height=832)
    assert (cmd.verb, cmd.args["count"], wire_line(cmd)) == ("click", count, sent)


@pytest.mark.parametrize("line", ["click 10 20 3", "click 10 20 30 40", "click 10 20 left 4", "click 10 20 left 1 2"])
def test_a_stray_number_in_a_click_is_still_refused(line):
    assert isinstance(parse_line(line, width=1280, height=832), Rejected)
