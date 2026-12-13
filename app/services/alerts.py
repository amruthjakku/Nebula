"""Alert delivery for model-quality breaches.

Prometheus gauges are pull-based; an operator only notices a breach when
looking at Grafana. This notifier pushes a JSON payload to an optional webhook
(Slack, Discord, Teams, or any URL accepting JSON) when accuracy drops below or
drift rises above the configured thresholds. A cooldown prevents re-paging on
every 30-second quality tick, and clearing the condition re-arms the alert.
"""

import asyncio
import json
import logging
import time
from urllib import request as urlrequest

logger = logging.getLogger(__name__)


class AlertNotifier:
    def __init__(
        self,
        webhook_url: str = "",
        cooldown_seconds: float = 900.0,
        timeout_seconds: float = 5.0,
    ):
        self.webhook_url = webhook_url
        self.cooldown_seconds = cooldown_seconds
        self.timeout_seconds = timeout_seconds
        self._firing: dict[str, bool] = {}
        self._last_sent: dict[str, float] = {}
        self.sent = 0
        self.last_error: str | None = None

    def events(self, quality: dict | None) -> list[dict]:
        if not quality:
            return []
        alerts = quality.get("alerts") or {}
        version = quality.get("active_version")
        events: list[dict] = []
        if alerts.get("accuracy_low"):
            events.append(
                {
                    "type": "accuracy_low",
                    "severity": "warning",
                    "model_version": version,
                    "accuracy": quality.get("accuracy"),
                    "threshold": (quality.get("thresholds") or {}).get("accuracy"),
                    "message": (
                        f"Nebula accuracy {quality.get('accuracy')} is below "
                        f"{(quality.get('thresholds') or {}).get('accuracy')} "
                        f"for model {version}"
                    ),
                }
            )
        if alerts.get("drift_high"):
            events.append(
                {
                    "type": "drift_high",
                    "severity": "warning",
                    "model_version": version,
                    "drift_score": quality.get("drift_score"),
                    "threshold": (quality.get("thresholds") or {}).get("drift"),
                    "message": (
                        f"Nebula feature drift {quality.get('drift_score')} is above "
                        f"{(quality.get('thresholds') or {}).get('drift')} "
                        f"for model {version}"
                    ),
                }
            )
        return events

    def due_events(self, quality: dict | None) -> list[dict]:
        """Return alerts that are firing and outside the cooldown window."""
        events = self.events(quality)
        firing = {event["type"] for event in events}
        for kind in list(self._firing):
            if kind not in firing:
                self._firing[kind] = False

        now = time.monotonic()
        due: list[dict] = []
        for event in events:
            kind = event["type"]
            first = not self._firing.get(kind, False)
            cooled = now - self._last_sent.get(kind, 0.0) >= self.cooldown_seconds
            self._firing[kind] = True
            if first or cooled:
                due.append(event)
                self._last_sent[kind] = now
        return due

    async def notify(self, quality: dict | None) -> int:
        due = self.due_events(quality)
        if not due:
            return 0
        return await self.send_events(due, quality)

    async def send_events(self, events: list[dict], quality: dict | None = None) -> int:
        """Deliver events immediately (used for rollbacks as well as breaches)."""
        if not events:
            return 0
        if not self.webhook_url:
            logger.info(
                "Alert(s) firing without ALERT_WEBHOOK_URL configured: %s",
                ", ".join(event["type"] for event in events),
            )
            return 0

        payload = {
            "source": "nebula",
            "text": "\n".join(event["message"] for event in events),
            "alerts": events,
            "active_version": (quality or {}).get("active_version"),
            "accuracy": (quality or {}).get("accuracy"),
            "drift_score": (quality or {}).get("drift_score"),
        }
        try:
            await asyncio.to_thread(self._post, payload)
        except Exception as exc:  # never break the quality loop on delivery errors
            self.last_error = str(exc)
            logger.warning("Alert webhook delivery failed: %s", exc)
            return 0
        self.sent += len(events)
        logger.info("Delivered %s quality alert(s)", len(events))
        return len(events)

    def _post(self, payload: dict) -> None:
        data = json.dumps(payload).encode()
        request = urlrequest.Request(
            self.webhook_url,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "nebula-alerts/1.0"},
            method="POST",
        )
        with urlrequest.urlopen(request, timeout=self.timeout_seconds) as response:
            response.read()

    @property
    def last_delivery_error(self) -> str | None:
        return self.last_error
