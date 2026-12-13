"""Webhook alerting: first breach delivered, cooldown respected, re-armed."""

from app.services.alerts import AlertNotifier


def _breach() -> dict:
    return {
        "alerts": {"accuracy_low": True, "drift_high": False, "any": True},
        "active_version": "v1",
        "accuracy": 0.5,
        "drift_score": 1.0,
        "thresholds": {"accuracy": 0.85, "drift": 3.0},
    }


async def test_alert_delivered_once_then_cooldown(monkeypatch):
    notifier = AlertNotifier("https://example.invalid/hook", cooldown_seconds=900)
    sent: list[dict] = []
    monkeypatch.setattr(notifier, "_post", lambda payload: sent.append(payload))

    assert await notifier.notify(_breach()) == 1
    assert await notifier.notify(_breach()) == 0  # cooldown
    assert sent and sent[0]["alerts"][0]["type"] == "accuracy_low"
    assert notifier.sent == 1


async def test_alert_rearms_after_clearing(monkeypatch):
    notifier = AlertNotifier("https://example.invalid/hook", cooldown_seconds=900)
    monkeypatch.setattr(notifier, "_post", lambda payload: None)

    assert await notifier.notify(_breach()) == 1
    cleared = {"alerts": {"accuracy_low": False, "drift_high": False, "any": False}}
    assert await notifier.notify(cleared) == 0
    assert await notifier.notify(_breach()) == 1


async def test_no_webhook_configured_is_a_noop():
    notifier = AlertNotifier("")
    assert await notifier.notify(_breach()) == 0
