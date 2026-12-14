#!/usr/bin/env python3
"""End-to-end verification of the Nebula demo flow.

Creates a throwaway user/model/key, exercises prediction, simulated traffic,
metrics and usage reporting, then cleans up unless ``--keep-data`` is given.

Configuration:
    BASE_URL        Base URL of the server (env var or ``--base-url``;
                    default http://localhost:8001)
    ADMIN_API_KEY   Admin API key, required for cleanup (env var only;
                    never printed)

Only the standard library and ``httpx`` (a dev dependency) are used.
Tokens and keys are never printed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

DEFAULT_BASE_URL = "http://localhost:8001"
FEATURES = [0.42, 0.55, 0.61, 0.48]
THROWAWAY_PASSWORD = "hunter22"
TRAFFIC_TOTAL = 12
TRAFFIC_DURATION_SECONDS = 3
TRAFFIC_POLL_TIMEOUT_SECONDS = 30.0
TRAFFIC_POLL_INTERVAL_SECONDS = 0.5
EXPECTED_MIN_PREDICTIONS = 14
REQUEST_TIMEOUT_SECONDS = 60.0


class StepFailure(Exception):
    """A verification step failed with a safe-to-print message."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the Nebula demo flow against a running server: register a "
            "throwaway user, mint a key, create the demo model, predict, "
            "simulate traffic, and check metrics/usage. Cleans up afterwards "
            "unless --keep-data is given."
        ),
        epilog=(
            "Environment variables:\n"
            "  BASE_URL        Server base URL (default: http://localhost:8001;\n"
            "                  overridden by --base-url)\n"
            "  ADMIN_API_KEY   Admin API key required for cleanup (unless\n"
            "                  --keep-data); read from the environment only\n"
            "                  and never printed\n\n"
            "Examples:\n"
            "  $env:ADMIN_API_KEY = \"<admin-key>\"\n"
            "  python scripts/verify_demo.py --base-url http://localhost:8001\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "Base URL of the Nebula server "
            "(env: BASE_URL; default: http://localhost:8001)"
        ),
    )
    parser.add_argument(
        "--keep-data",
        action="store_true",
        help=(
            "Skip cleanup: keep the throwaway user, minted key, demo model "
            "and prediction rows (cleanup would need ADMIN_API_KEY)"
        ),
    )
    return parser.parse_args(argv)


def resolve_base_url(args: argparse.Namespace) -> str:
    raw = args.base_url or os.environ.get("BASE_URL") or DEFAULT_BASE_URL
    raw = raw.strip()
    return (raw or DEFAULT_BASE_URL).rstrip("/")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        import httpx
    except ImportError:
        print("FAIL: httpx is required (install the `dev` extra: pip install -e .[dev])")
        return 1

    base_url = resolve_base_url(args)
    admin_key = os.environ.get("ADMIN_API_KEY") or ""
    username = f"verify{int(time.time() * 1000)}"

    state: dict[str, object] = {
        "token": None,
        "minted_key": None,
        "minted_key_id": None,
        "model_id": None,
    }
    failures = 0

    print(f"Verifying Nebula demo at {base_url} as throwaway user {username}")

    # -- helpers ---------------------------------------------------------------

    def report(label: str, ok: bool, detail: str = "") -> None:
        suffix = f" - {detail}" if detail else ""
        print(f"{'PASS' if ok else 'FAIL'}: {label}{suffix}", flush=True)

    def attempt(label: str, fn) -> None:
        nonlocal failures
        try:
            detail = fn()
        except StepFailure as exc:
            failures += 1
            report(label, False, str(exc))
        except httpx.HTTPError as exc:
            failures += 1
            report(label, False, f"request error ({type(exc).__name__})")
        except Exception as exc:  # never leak str(exc): could embed request data
            failures += 1
            report(label, False, f"unexpected error ({type(exc).__name__})")
        else:
            report(label, True, detail or "")

    def require_status(resp, expected: tuple[int, ...], what: str) -> None:
        if resp.status_code not in expected:
            raise StepFailure(f"{what}: HTTP {resp.status_code}")

    def require_json(resp, expected: tuple[int, ...], what: str) -> dict:
        require_status(resp, expected, what)
        try:
            data = resp.json()
        except ValueError as exc:
            raise StepFailure(f"{what}: invalid JSON response") from exc
        if not isinstance(data, dict):
            raise StepFailure(f"{what}: unexpected non-object JSON response")
        return data

    def bearer_headers() -> dict[str, str]:
        token = state["token"]
        if not token:
            raise StepFailure("bearer token unavailable (earlier step failed)")
        return {"Authorization": f"Bearer {token}"}

    def minted_headers() -> dict[str, str]:
        key = state["minted_key"]
        if not key:
            raise StepFailure("minted API key unavailable (earlier step failed)")
        return {"X-API-Key": str(key)}

    def require_model_id() -> object:
        model_id = state["model_id"]
        if model_id is None:
            raise StepFailure("model id unavailable (earlier step failed)")
        return model_id

    # -- steps -------------------------------------------------------------------

    def step_health() -> str:
        resp = client.get("/health")
        require_status(resp, (200,), "GET /health")
        return "HTTP 200"

    def step_register() -> str:
        resp = client.post(
            "/dev/api/register",
            json={"username": username, "password": THROWAWAY_PASSWORD},
        )
        data = require_json(resp, (200, 201), "POST /dev/api/register")
        token = data.get("token")
        if not isinstance(token, str) or not token:
            raise StepFailure("POST /dev/api/register: response missing token")
        state["token"] = token
        return f"created user {username}"

    def step_mint_key() -> str:
        resp = client.post("/dev/api/mint-key", json={}, headers=bearer_headers())
        data = require_json(resp, (200, 201), "POST /dev/api/mint-key")
        api_key = data.get("api_key") or data.get("key")
        key_id = data.get("id") if data.get("id") is not None else data.get("key_id")
        if not isinstance(api_key, str) or not api_key:
            raise StepFailure("POST /dev/api/mint-key: response missing api_key")
        state["minted_key"] = api_key
        state["minted_key_id"] = key_id
        if key_id is None:
            raise StepFailure("POST /dev/api/mint-key: response missing key id")
        return f"minted key id={key_id}"

    def step_create_demo_model() -> str:
        resp = client.post("/dev/api/models/demo", headers=bearer_headers())
        data = require_json(resp, (200, 201), "POST /dev/api/models/demo")
        model_id = data.get("id")
        name = data.get("name")
        version = data.get("version")
        if model_id is not None and name and version:
            state["model_id"] = model_id
            return f"model id={model_id} name={name} version={version}"
        if model_id is not None:
            state["model_id"] = model_id
        raise StepFailure(
            "POST /dev/api/models/demo: response missing id/name/version"
        )

    def step_dev_predict() -> str:
        model_id = require_model_id()
        resp = client.post(
            f"/dev/api/models/{model_id}/predict",
            json={"features": FEATURES},
            headers=bearer_headers(),
        )
        data = require_json(resp, (200,), f"POST /dev/api/models/{model_id}/predict")
        label = data.get("label")
        if label is None or (isinstance(label, str) and not label.strip()):
            raise StepFailure("dev predict: response missing label")
        return f"label={label}"

    def step_predict() -> str:
        model_id = require_model_id()
        resp = client.post(
            "/predict",
            json={"features": FEATURES, "model_id": model_id},
            headers=minted_headers(),
        )
        data = require_json(resp, (200,), "POST /predict")
        returned = data.get("model_id")
        if returned != model_id and str(returned) != str(model_id):
            raise StepFailure(f"POST /predict: model_id mismatch (got {returned!r})")
        return "model_id matches"

    def step_traffic() -> str:
        model_id = require_model_id()
        resp = client.post(
            f"/dev/api/models/{model_id}/traffic",
            json={
                "total_requests": TRAFFIC_TOTAL,
                "duration_seconds": TRAFFIC_DURATION_SECONDS,
            },
            headers=bearer_headers(),
        )
        require_status(resp, (200,), "POST traffic")

        deadline = time.monotonic() + TRAFFIC_POLL_TIMEOUT_SECONDS
        sent: object = None
        errors: object = None
        while True:
            poll = client.get(
                f"/dev/api/models/{model_id}/traffic", headers=bearer_headers()
            )
            data = require_json(poll, (200,), "GET traffic")
            sent = data.get("sent")
            errors = data.get("errors")
            if not data.get("running"):
                break
            if time.monotonic() >= deadline:
                raise StepFailure(
                    f"traffic still running after {TRAFFIC_POLL_TIMEOUT_SECONDS:.0f}s "
                    f"(sent={sent}, errors={errors})"
                )
            time.sleep(TRAFFIC_POLL_INTERVAL_SECONDS)

        if sent != TRAFFIC_TOTAL or errors != 0:
            raise StepFailure(
                f"traffic finished with sent={sent} errors={errors} "
                f"(expected sent={TRAFFIC_TOTAL} errors=0)"
            )
        return f"sent={sent} errors={errors}"

    def step_metrics() -> str:
        resp = client.get("/metrics")
        require_status(resp, (200,), "GET /metrics")
        text = resp.text
        missing = []
        if "nebula_model_requests_total" not in text:
            missing.append("nebula_model_requests_total")
        if f'tenant="{username}"' not in text:
            missing.append(f'tenant="{username}" label')
        if missing:
            raise StepFailure("GET /metrics missing: " + ", ".join(missing))
        return "nebula_model_requests_total present for throwaway tenant"

    def step_me() -> str:
        resp = client.get("/dev/api/me", headers=bearer_headers())
        data = require_json(resp, (200,), "GET /dev/api/me")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        total = usage.get("total_predictions")
        problems = []
        grafana = data.get("grafana_url_base")
        if not isinstance(grafana, str) or not grafana.strip():
            problems.append("grafana_url_base is empty")
        if (
            not isinstance(total, int)
            or isinstance(total, bool)
            or total < EXPECTED_MIN_PREDICTIONS
        ):
            problems.append(
                f"usage.total_predictions={total!r} "
                f"(expected >= {EXPECTED_MIN_PREDICTIONS})"
            )
        if problems:
            raise StepFailure("; ".join(problems))
        return f"grafana_url_base set; total_predictions={total}"

    def step_cleanup() -> str:
        if not admin_key:
            raise StepFailure("ADMIN_API_KEY env var is required for cleanup")
        headers = {"X-API-Key": admin_key}
        problems = []

        key_id = state["minted_key_id"]
        if key_id is None:
            problems.append("minted key id unavailable (earlier step failed)")
        else:
            resp = client.delete(f"/admin/api/keys/{key_id}", headers=headers)
            if resp.status_code != 200:
                problems.append(f"revoke minted key: HTTP {resp.status_code}")

        resp = client.delete("/admin/api/predictions", headers=headers)
        if resp.status_code != 200:
            problems.append(f"clear predictions: HTTP {resp.status_code}")

        if problems:
            raise StepFailure("; ".join(problems))
        return "minted key revoked; predictions cleared"

    # -- run ---------------------------------------------------------------------

    with httpx.Client(
        base_url=base_url, timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS)
    ) as client:
        attempt("1. GET /health", step_health)
        attempt("2. register throwaway user", step_register)
        attempt("3. mint API key", step_mint_key)
        attempt("4. create demo model", step_create_demo_model)
        attempt("5. dev model predict", step_dev_predict)
        attempt("6. POST /predict with minted key", step_predict)
        attempt("7. simulate traffic", step_traffic)
        attempt("8. GET /metrics tenant series", step_metrics)
        attempt("9. GET /dev/api/me usage and grafana url", step_me)
        if args.keep_data:
            print("SKIP: 10. cleanup (--keep-data)")
        else:
            attempt("10. cleanup (revoke key, clear predictions)", step_cleanup)

    if failures:
        print(f"FAILED: {failures} step(s) failed")
        return 1
    print("OK: all verification steps passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
