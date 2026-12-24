"""Sends alerts to a web address, for example a chat or a program of your own."""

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
    """Makes a redirect an error. Python would follow it without the alert."""

    def redirect_request(self, *_):
        return None


class AlertWebhook:
    """POSTs every alert as JSON, and another message when it is over.

    This happens on a thread of its own, so that a slow server doesn't hold up the
    counting. It has the same methods as an exporter.
    """

    # Seconds to wait before each try. If the last one fails too, the alert is dropped.
    PAUSES_S = (0, 2, 10)

    # Seconds to wait for an answer.
    TIMEOUT_S = 5

    # If this many alerts are waiting, new ones are dropped.
    MAX_WAITING = 100

    # Seconds to wait at the end for alerts that haven't been sent yet.
    LAST_CHANCE_S = 10

    files: tuple = ()  # an exporter lists the files it writes here

    def __init__(self, url: str, source: str = ""):
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError(f"cannot send alerts to {url!r}: it has to start with https://")
        self.url = url
        self.source = source
        self.host = urlsplit(url).hostname  # for the log: the full URL may contain a password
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
        """The same as close(), because sent alerts can't be taken back."""
        self.close()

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
        headers = {"Content-Type": "application/json"}
        request = urllib.request.Request(self.url, body, headers, method="POST")
        problem: Exception | None = None
        for pause in self.PAUSES_S:
            time.sleep(pause)
            try:
                self._post(request, self.TIMEOUT_S)
                return
            except (OSError, ValueError) as error:  # no network, no answer, or a refusal
                problem = error
        logger.error("Alert not sent to %s: %s (%s)", self.host, message["text"], problem)

    def _post(self, request: urllib.request.Request, timeout: float) -> None:
        with self._open(request, timeout=timeout):
            pass
