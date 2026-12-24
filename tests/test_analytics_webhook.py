"""Alerts that are sent to a web address. Nothing here goes over the network."""

import json
import threading
import urllib.error

import pytest

from flowcount.analytics import AlertWebhook, Event


def event(kind, **data):
    return Event(kind, 13, "truck", 303, 20.153, {"zone": "shoulder", **data})


@pytest.fixture
def sent(monkeypatch):
    """What was sent, instead of sending it."""
    requests = []

    def note(self, request, timeout):
        requests.append((request, timeout))

    monkeypatch.setattr(AlertWebhook, "_post", note, raising=False)
    monkeypatch.setattr(AlertWebhook, "PAUSES_S", (0, 0, 0))
    return requests


def test_an_alert_is_sent_as_json(sent):
    webhook = AlertWebhook("https://example.com/hook", source="i580.mp4")
    webhook.write_events([event("stalled", dwell_s=10.0)])
    webhook.close()
    ((request, _),) = sent
    assert (request.full_url, request.method) == ("https://example.com/hook", "POST")
    assert request.get_header("Content-type") == "application/json"
    assert json.loads(request.data) == {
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


def test_only_alerts_and_their_end_are_sent(sent):
    webhook = AlertWebhook("https://example.com/hook")
    kinds = ("line_cross", "zone_enter", "dwell", "dwell_clear", "zone_exit", "wrong_way")
    webhook.write_events([event(kind, dwell_s=1.0, line="north") for kind in kinds])
    webhook.close()
    got = [json.loads(request.data)["kind"] for request, _ in sent]
    assert got == ["dwell", "dwell_clear", "wrong_way"]


def test_a_slow_server_does_not_hold_up_the_counting(sent, monkeypatch):
    answers = threading.Event()
    monkeypatch.setattr(AlertWebhook, "_post", lambda *_: answers.wait(5))
    webhook = AlertWebhook("https://example.com/hook")
    for _ in range(3 * AlertWebhook.MAX_WAITING):  # returns at once, also when nothing gets through
        webhook.write_events([event("dwell", dwell_s=1.0)])
    answers.set()
    webhook.close()


def test_it_tries_again_and_then_gives_up(monkeypatch, caplog):
    tries = []

    def fail(self, request, timeout):
        tries.append(json.loads(request.data)["kind"])
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(AlertWebhook, "_post", fail)
    monkeypatch.setattr(AlertWebhook, "PAUSES_S", (0, 0, 0))
    webhook = AlertWebhook("https://example.com/hook?token=s3cret")
    webhook.write_events([event("dwell", dwell_s=1.0), event("stalled", dwell_s=1.0)])
    webhook.close()
    assert tries == ["dwell"] * 3 + ["stalled"] * 3
    assert "example.com" in caplog.text and "no route to host" in caplog.text
    assert "s3cret" not in caplog.text


def test_closing_does_not_wait_forever(monkeypatch, caplog):
    never = threading.Event()
    monkeypatch.setattr(AlertWebhook, "_post", lambda *_: never.wait(30))
    monkeypatch.setattr(AlertWebhook, "LAST_CHANCE_S", 0.2)
    webhook = AlertWebhook("https://example.com/hook")
    webhook.write_events([event("dwell", dwell_s=1.0), event("stalled", dwell_s=1.0)])
    webhook.close()
    assert "2 alerts could not be sent" in caplog.text
    never.set()


@pytest.mark.parametrize("url", ["example.com/hook", "file:///etc/passwd", "ftp://example.com", ""])
def test_it_has_to_be_a_web_address(url):
    with pytest.raises(ValueError, match="http"):
        AlertWebhook(url)
