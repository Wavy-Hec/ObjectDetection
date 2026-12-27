"""Sends alerts to a web address, for example a chat or a program of your own."""

from __future__ import annotations

import base64
import json
import logging
import queue
import re
import threading
import time
import urllib.request
from urllib.parse import unquote, urlsplit

from .base import ALERTS, Event, FrameContext

logger = logging.getLogger(__name__)


def check_address(url: str) -> None:
    """Raise a ValueError if alerts can't be sent to this address.

    The message doesn't repeat the address, because that may contain a password.
    """
    try:
        parts = urlsplit(url)
        is_complete = parts.scheme in ("http", "https") and parts.hostname and parts.port != 0
    except ValueError:  # the port is no number, for example
        is_complete = False
    if not is_complete or not url.isascii() or re.search(r"[\x00-\x20\x7f]", url):
        raise ValueError("alerts need an address like https://example.com/hook, without spaces")


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Makes a redirect an error. Python would follow it without the alert."""

    def redirect_request(self, *_):
        return None


class AlertWebhook:
    """POSTs every alert as JSON, and another message when it is over.

    This happens on a thread of its own, so that a slow server doesn't hold up the
    counting. It has the same methods as an exporter.
    """

    # Seconds to wait before each try. If the last one fails, too, the alert is dropped.
    PAUSES_S = (0, 2, 10)

    # Seconds to wait for an answer.
    TIMEOUT_S = 5

    # If this many alerts are waiting, new ones are dropped.
    MAX_WAITING = 100

    # Seconds to wait at the end for alerts that haven't been sent yet.
    LAST_CHANCE_S = 10

    files: tuple = ()  # an exporter lists the files it writes here

    def __init__(self, url: str, source: str = ""):
        check_address(url)
        parts = urlsplit(url)
        host_and_port = parts.netloc.rpartition("@")[2]
        self.url = parts._replace(netloc=host_and_port).geturl()
        self.source = source
        self.host = parts.hostname  # for the log: the full address may contain a token
        self._headers = {"Content-Type": "application/json"}
        if parts.username is not None:  # https://name:password@example.com
            login = f"{unquote(parts.username)}:{unquote(parts.password or '')}"
            self._headers["Authorization"] = f"Basic {base64.b64encode(login.encode()).decode()}"
        self._open = urllib.request.build_opener(_NoRedirects).open
        self._waiting: queue.Queue[dict] = queue.Queue(self.MAX_WAITING)
        self._closing = False
        self._thread = threading.Thread(target=self._send_all, name="alerts", daemon=True)
        self._thread.start()

    def write_tracks(self, ctx: FrameContext) -> None:
        """Positions are not sent."""

    def write_events(self, events: list[Event]) -> None:
        for event in events:
            if event.kind in ALERTS or event.kind.endswith("_clear"):
                try:
                    self._waiting.put_nowait(self._message(event))
                except queue.Full:
                    logger.error("Alert not sent, too many are waiting: %s", event.summary())

    def close(self) -> None:
        self._closing = True
        self._thread.join(self.LAST_CHANCE_S)
        if left := self._waiting.unfinished_tasks:
            alerts = "alert was" if left == 1 else "alerts were"
            logger.error("%d %s not sent to %s", left, alerts, self.host)

    def discard(self) -> None:
        """Don't wait. The thread sends what is left, and then ends."""
        self._closing = True

    def _message(self, event: Event) -> dict:
        details = {key: event.data[key] for key in ("direction", "dwell_s") if key in event.data}
        return {
            "text": event.summary(),
            "kind": event.kind,
            "where": event.data.get("line") or event.data.get("zone"),
            "source": self.source,
            "timestamp": round(event.timestamp, 3),
            "frame_index": event.frame_index,
            "track_id": event.track_id,
            "class_label": event.class_label,
            **details,
        }

    def _send_all(self) -> None:
        while not (self._closing and self._waiting.empty()):
            try:
                message = self._waiting.get(timeout=0.2)
            except queue.Empty:
                continue
            self._send(message)
            self._waiting.task_done()

    def _send(self, message: dict) -> None:
        body = json.dumps(message).encode()
        request = urllib.request.Request(self.url, body, self._headers, method="POST")
        problem: Exception | None = None
        for pause in self.PAUSES_S:
            time.sleep(pause)
            try:
                self._post(request)
                return
            except Exception as error:  # whatever it is, the next alert has to be sent
                problem = error
        logger.error("Alert not sent to %s: %s (%s)", self.host, message["text"], problem)

    def _post(self, request: urllib.request.Request) -> None:
        with self._open(request, timeout=self.TIMEOUT_S):
            pass
