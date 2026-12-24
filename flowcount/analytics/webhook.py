"""Sends alerts to a web address, for example to a chat or to a program of your own."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import urllib.request
from urllib.parse import urlsplit

from .base import ALERTS, Event, FrameContext

logger = logging.getLogger(__name__)


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Python would follow one without the alert in it, and report that all went well."""

    def redirect_request(self, *_):
        return None


class AlertWebhook:
    """POSTs every alert as JSON, and another message when it is over.

    That happens on a thread of its own, because a slow server must not hold up the
    counting. The command line and the dashboard use this like an exporter.
    """

    # Seconds to wait before each try. After the last one, an alert is given up.
    PAUSES_S = (0, 2, 10)

    # Seconds to wait for an answer.
    TIMEOUT_S = 5

    # If this many are waiting, the server is down, and more are dropped.
    MAX_WAITING = 100

    # At the end, seconds to wait for alerts that haven't been sent yet.
    LAST_CHANCE_S = 10

    files: tuple = ()  # it doesn't save any

    def __init__(self, url: str, source: str = ""):
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError(f"cannot send alerts to {url!r}: it has to start with https://")
        self.url = url
        self.source = source
        self.host = urlsplit(url).hostname  # for messages, because the rest may hold a password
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
        if self._thread.is_alive():
            left = self._waiting.unfinished_tasks
            logger.error("%d alerts could not be sent to %s", left, self.host)

    def discard(self) -> None:
        """What was sent can't be taken back, so there is nothing more to do."""
        self.close()

    def _message(self, event: Event) -> dict:
        details = {key: event.data[key] for key in ("direction", "dwell_s") if key in event.data}
        return {
            "text": event.summary(),
            "kind": event.kind,
            "where": event.data.get("line") or event.data.get("zone"),
            "source": self.source,
            "timestamp": event.timestamp,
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
        headers = {"Content-Type": "application/json"}
        problem: Exception | None = None
        for pause in self.PAUSES_S:
            time.sleep(pause)
            try:
                self._post(
                    urllib.request.Request(self.url, body, headers, method="POST"), self.TIMEOUT_S
                )
                return
            except (OSError, ValueError) as error:  # no network, no answer, or a refusal
                problem = error
        logger.error("Alert not sent to %s: %s (%s)", self.host, message["text"], problem)

    def _post(self, request: urllib.request.Request, timeout: float) -> None:
        with self._open(request, timeout=timeout):
            pass
