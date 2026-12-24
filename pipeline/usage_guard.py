"""Hard usage guard. Stops a job before it can use more than ~10% of any free limit.

The ledger lives on the `usage` branch (usage/ledger.json) so every workflow run sees
what earlier runs spent. Workflows call:

  python pipeline/usage_guard.py reserve SERVICE AMOUNT --ledger L --note TEXT   -> prints an id, or exits 3 if over cap
  python pipeline/usage_guard.py settle  ID ACTUAL --ledger L                    -> replace the estimate with the real figure
  python pipeline/usage_guard.py left SERVICE --ledger L                         -> how much may still be used
  python pipeline/usage_guard.py report --ledger L                               -> used / cap for every service

A reservation that is never settled (a crashed job) stays at its estimate, which errs on the safe side.
"""
import argparse, datetime as dt, json, os, sys, uuid

LIMITS = os.path.join(os.path.dirname(__file__), "..", "usage", "limits.json")


def now():
    return dt.datetime.now(dt.timezone.utc)


def window_start(kind, t):
    if kind == "day_utc":
        return t.replace(hour=0, minute=0, second=0, microsecond=0)
    if kind == "day_pacific":  # YouTube resets at midnight Pacific; use UTC-8 (earlier start = safer)
        p = t - dt.timedelta(hours=8)
        return p.replace(hour=0, minute=0, second=0, microsecond=0) + dt.timedelta(hours=8)
    if kind == "rolling_7d":
        return t - dt.timedelta(days=7)
    if kind == "month_utc":
        return t.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    raise ValueError(kind)


def load(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"entries": []}


def save(path, led):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(led, f, indent=1)


def used(led, service, limits, t=None):
    t = t or now()
    start = window_start(limits[service]["window"], t)
    return sum(e["amount"] for e in led["entries"]
               if e["service"] == service and dt.datetime.fromisoformat(e["ts"]) >= start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["reserve", "settle", "report", "left"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    with open(LIMITS) as f:
        limits = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    led = load(a.ledger)

    if a.cmd == "report":
        for s, lim in limits.items():
            print(f"{s}: {used(led, s, limits):.1f} of cap {lim['cap']} (free limit {lim['free_limit']}, {lim['window']})")
        return

    if a.cmd == "left":
        print(max(0, int(limits[a.args[0]]["cap"] - used(led, a.args[0], limits))))
        return

    if a.cmd == "reserve":
        service, amount = a.args[0], float(a.args[1])
        if service not in limits:
            sys.exit(f"unknown service {service}")
        u, cap = used(led, service, limits), limits[service]["cap"]
        if u + amount > cap:
            print(f"USAGE GUARD STOP: {service} would reach {u + amount:.1f}, cap is {cap} "
                  f"({100 * cap / limits[service]['free_limit']:.0f}% of the free limit). Nothing was run.", file=sys.stderr)
            sys.exit(3)
        rid = uuid.uuid4().hex[:10]
        led["entries"].append({"id": rid, "service": service, "amount": amount, "estimate": True,
                               "ts": now().isoformat(), "note": a.note, "run": os.getenv("GITHUB_RUN_ID", "")})
        save(a.ledger, led)
        print(rid)
        print(f"reserved {amount} {service}; now {u + amount:.1f}/{cap}", file=sys.stderr)
        return

    if a.cmd == "settle":
        rid, actual = a.args[0], float(a.args[1])
        for e in led["entries"]:
            if e["id"] == rid:
                e["amount"], e["estimate"] = actual, False
        save(a.ledger, led)
        print(f"settled {rid} at {actual}", file=sys.stderr)


if __name__ == "__main__":
    main()
