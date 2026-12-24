"""Alerts that are sent to a web address. These tests don't use the network."""

import json
import re
import socket
import threading
import urllib.error

import pytest

from flowcount.analytics import AlertWebhook, Event

URL = "https://example.com/hook?token=s3cret"
DWELL, STALLED = (
    Event(kind, 13, "truck", 303, 20.153, {"zone": "shoulder", "dwell_s": 10.0})
    for kind in ("dwell", "stalled")
)


def messages(requests):
    return [json.loads(request.data) for request in requests]


@pytest.fixture
def requests(monkeypatch):
    """Every request that would have been sent."""
    sent = []
    monkeypatch.setattr(AlertWebhook, "_post", lambda self, request, timeout: sent.append(request))
    return sent


def test_an_alert_is_sent_as_json(requests):
    webhook = AlertWebhook(URL, source="i580.mp4")
    webhook.write_events([STALLED])
    webhook.close()
    (request,) = requests
    assert (request.full_url, request.method) == (URL, "POST")
    assert request.get_header("Content-type") == "application/json"
    assert messages(requests) == [
        {
            "text": "truck 13 has stood still in shoulder for 10 s",
            "kind": "stalled",
            "where": "shoulder",
            "source": "i580.mp4",
            "timestamp": 20.153,
            "frame_index": 303,
            "track_id": 13,
            "class_label": "truck",
            "dwell_s": 10.0,
        }
    ]


def test_only_alerts_and_their_end_are_sent(requests):
    webhook = AlertWebhook(URL)
    for kind in ("line_cross", "zone_enter", "dwell", "dwell_clear", "zone_exit", "wrong_way"):
        webhook.write_events([Event(kind, 13, "truck", 303, 20.0)])
    webhook.close()
    assert [message["kind"] for message in messages(requests)] == [
        "dwell",
        "dwell_clear",
        "wrong_way",
    ]


def test_three_tries(monkeypatch, caplog):
    tried = []

    def fail(self, request, timeout):
        tried.append(request)
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(AlertWebhook, "_post", fail)
    monkeypatch.setattr(AlertWebhook, "PAUSES_S", (0, 0, 0))
    webhook = AlertWebhook(URL)
    webhook.write_events([DWELL, STALLED])
    webhook.close()
    assert [message["kind"] for message in messages(tried)] == ["dwell"] * 3 + ["stalled"] * 3
    assert "example.com" in caplog.text and "no route to host" in caplog.text
    assert "s3cret" not in caplog.text


def test_slow_server(monkeypatch, caplog):
    """Neither write_events() nor close() waits for it."""
    answer = threading.Event()
    monkeypatch.setattr(AlertWebhook, "_post", lambda *_: answer.wait(30))
    monkeypatch.setattr(AlertWebhook, "LAST_CHANCE_S", 0.2)
    webhook = AlertWebhook(URL)
    for _ in range(2 * AlertWebhook.MAX_WAITING):
        webhook.write_events([DWELL])
    webhook.close()
    assert "too many are waiting" in caplog.text
    assert "alerts could not be sent to example.com" in caplog.text
    answer.set()
    webhook._thread.join()  # before monkeypatch puts the real _post back


@pytest.mark.parametrize("url", ["example.com/hook", "file:///etc/passwd", "ftp://example.com", ""])
def test_wrong_address(url):
    with pytest.raises(ValueError, match="http"):
        AlertWebhook(url)


class LocalSocket(socket.socket):
    def setsockopt(self, *_):
        """Options for TCP don't exist here."""


class Server:
    """Answers HTTP requests at the other end of a pair of sockets, so that no port is opened."""

    def __init__(self):
        self.answer = "200 OK"
        self.requests = []

    def connect(self, *_, **__):
        ours, theirs = socket.socketpair()
        threading.Thread(target=self.serve, args=(theirs,)).start()
        return LocalSocket(ours.family, ours.type, fileno=ours.detach())

    def serve(self, connection):
        head, _, body = connection.recv(65536).partition(b"\r\n\r\n")
        length = int(re.search(rb"(?i)content-length: (\d+)", head)[1])
        while len(body) < length:
            body += connection.recv(65536)
        self.requests.append((head.split()[0], json.loads(body)["kind"]))
        connection.sendall(f"HTTP/1.1 {self.answer}\r\nContent-Length: 0\r\n\r\n".encode())
        connection.close()


@pytest.mark.parametrize(
    ("answer", "tries"),
    [
        ("200 OK", 1),
        ("500 Internal Server Error", 3),
        # Python would follow it without the alert, and report success.
        ("302 Found\r\nLocation: http://example.com/", 3),
    ],
)
def test_over_http(monkeypatch, caplog, answer, tries):
    server = Server()
    server.answer = answer
    monkeypatch.setattr(socket, "create_connection", server.connect)
    monkeypatch.setattr(AlertWebhook, "PAUSES_S", (0, 0, 0))
    webhook = AlertWebhook("http://example.com/hook")
    webhook.write_events([DWELL])
    webhook.close()
    assert server.requests == [(b"POST", "dwell")] * tries
    assert ("Alert not sent to example.com" in caplog.text) == (tries > 1)
