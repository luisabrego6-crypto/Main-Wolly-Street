import json
import os
import socket
import time
import redis
import requests


HEARTBEAT_KEY = "wally_fx:live:heartbeat"
CHECK_INTERVAL_SEC = 30
STALE_THRESHOLD_SEC = 120
MAX_MISSED_BEATS = 3


def check_internet_socket() -> bool:
  """Confirms watchdog itself has healthy network connectivity before acting."""
  try:
    with socket.create_connection(("1.1.1.1", 443), timeout=3):
      return True
  except OSError:
    return False


def emergency_liquidate_oanda() -> None:
  api_key = os.environ.get("OANDA_API_KEY", "").strip()
  account_id = os.environ.get("OANDA_ACCOUNT_ID", "").strip()
  base_url = os.environ.get(
      "OANDA_BASE_URL", "[https://api-fxpractice.oanda.com](https://api-fxpractice.oanda.com)"
  ).rstrip("/")

  if not api_key or not account_id:
    print(
        "[Watchdog] No OANDA credentials configured — paper mode liquidation"
        " logged.",
        flush=True,
    )
    return

  headers = {
      "Authorization": f"Bearer {api_key}",
      "Content-Type": "application/json",
  }
  open_url = f"{base_url}/v3/accounts/{account_id}/openPositions"
  resp = requests.get(open_url, headers=headers, timeout=10)
  resp.raise_for_status()

  positions = resp.json().get("positions", [])
  if not positions:
    print("[Watchdog] Verified 0 open broker positions to liquidate.", flush=True)
    return

  for pos in positions:
    inst = pos.get("instrument")
    if not inst:
      continue
    close_url = f"{base_url}/v3/accounts/{account_id}/positions/{inst}/close"
    c_resp = requests.put(
        close_url,
        headers=headers,
        json={"longUnits": "ALL", "shortUnits": "ALL"},
        timeout=10,
    )
    print(
        f"[Watchdog LIQUIDATED] {inst} -> HTTP {c_resp.status_code}",
        flush=True,
    )


def run_watchdog() -> None:
  redis_url = os.environ.get("REDIS_URL", "").strip()
  if not redis_url:
    raise RuntimeError("Watchdog requires REDIS_URL environment variable.")

  r = redis.Redis.from_url(
      redis_url, decode_responses=True, socket_connect_timeout=5, socket_timeout=5
  )
  print("[Watchdog] Multi-Stage Fail-Safe Monitor started.", flush=True)

  missed_liveness_beats = 0
  unready_streak = 0
  liquidated_for_current_outage = False

  while True:
    try:
      raw = r.get(HEARTBEAT_KEY)
      now = time.time()

      if not raw:
        missed_liveness_beats += 1
        print(
            f"[Watchdog Stage 1] Missing heartbeat key ({missed_liveness_beats}/{MAX_MISSED_BEATS})",
            flush=True,
        )
      else:
        hb = json.loads(raw)
        age = now - float(hb.get("timestamp_unix", 0))
        liveness = bool(hb.get("liveness", False))
        readiness = bool(hb.get("readiness", False))

        if not liveness or age > STALE_THRESHOLD_SEC:
          missed_liveness_beats += 1
          print(
              f"[Watchdog Stage 1 - Liveness] Stale beat age={age:.1f}s"
              f" ({missed_liveness_beats}/{MAX_MISSED_BEATS})",
              flush=True,
          )
        else:
          if missed_liveness_beats > 0 or liquidated_for_current_outage:
            print("[Watchdog] Main worker liveness restored.", flush=True)
          missed_liveness_beats = 0
          liquidated_for_current_outage = False

          if not readiness:
            unready_streak += 1
            print(
                f"[Watchdog Stage 2 - Readiness] Worker unready in stage"
                f" {hb.get('cycle_stage')} ({unready_streak}/{MAX_MISSED_BEATS})",
                flush=True,
            )
          else:
            unready_streak = 0

      if (
          missed_liveness_beats >= MAX_MISSED_BEATS
          or unready_streak >= MAX_MISSED_BEATS
      ) and not liquidated_for_current_outage:
        if check_internet_socket():
          print(
              "[Watchdog Stage 3 - EMERGENCY] Confirmed main server failure."
              " Executing blanket liquidation...",
              flush=True,
          )
          emergency_liquidate_oanda()
          liquidated_for_current_outage = True
        else:
          print(
              "[Watchdog Network Guard] Local socket offline — holding fire to"
              " avoid false positive.",
              flush=True,
          )

    except Exception as exc:
      print(f"[Watchdog Loop Error] {exc}", flush=True)

    time.sleep(CHECK_INTERVAL_SEC)


if __name__ == "__main__":
  run_watchdog()
