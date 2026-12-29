"""What does the show need right now? Run all afternoon and evening by the daily workflow; does nothing unless something is due.

usage: python pipeline/tick.py next STATE.json OUT_DIR      -> writes the episode file and prints GitHub outputs (episode=..., day=...)
       python pipeline/tick.py sent STATE.json EPISODE.json POSTED.json
       python pipeline/tick.py wait STATE.json                 -> in the afternoon, sleeps until today's episode may be made
       python pipeline/tick.py ahead STATE.json OUT_DIR DAY  -> writes that day's episode early (rehearsals; days that need a vote are refused)
The season runs in threes: a main episode opens the vote, a short keeps it going, and the lorry comes on the third night.
Main episodes and shorts are made from 6pm and go out at about 7pm UK. Lorry nights are made just after 7pm, once the vote has closed.
Votes are read under every video since the vote opened, the short too, and each person counts once.
STATE: {"live": false, "start": "2026-12-28", "out": [], "used": [], "posted": {}}
"""
import datetime as dt, json, os, random, sys, time, zoneinfo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_episode as BE

UK = zoneinfo.ZoneInfo("Europe/London")
VOTE_CLOSES = 19      # 7pm UK
STORY_FROM = 18       # main episodes and shorts start being made at 6pm, so they are out around 7pm


def now():
    """The time in the UK. The small hours still belong to the evening before: a run that GitHub starts late catches that night up instead of losing it."""
    t = dt.datetime.fromisoformat(os.environ["NOW"]).astimezone(UK) if os.getenv("NOW") else dt.datetime.now(UK)
    return (t - dt.timedelta(days=1)).replace(hour=23, minute=59) if t.hour < 4 else t


def wait(state, t):
    """Seconds until today's episode may be made, for a run that starts in the afternoon. GitHub skips most timed runs (2 a day arrived out of 7
    in December 2026, hours late), so the first one that does turn up stays and waits instead of trusting that another will come."""
    if t.hour < 12:
        return 0
    day, why = nxt(state, t.replace(hour=23), lambda *a: {"top": ["-"], "votes": {}, "total": 0, "how": "few"})
    if day is None:
        return 0
    at = t.replace(hour=VOTE_CLOSES if BE.kind_of(day) in ("bin", "finale") else STORY_FROM, minute=1, second=0)
    return max(0, min(5.6 * 3600, (at - t).total_seconds()))


def nxt(state, t, count):
    """Return the next day to make, or None. `count` counts a vote: count(video_ids, closes_iso, names, keep) -> result."""
    if not state.get("live"):
        return None, "the show is switched off (live: false)"
    day = len(state["posted"]) + 1
    if day > 20:
        return None, "the season is finished"
    due = dt.date.fromisoformat(state["start"]) + dt.timedelta(days=day - 1)
    if t.date() < due:
        return None, f"day {day} is due on {due}"
    if any(p["at"][:10] == t.date().isoformat() for p in state["posted"].values()):
        return None, "today's episode is already out"
    kind = BE.kind_of(day)
    counted = kind in ("bin", "finale")
    if t.hour < (VOTE_CLOSES if counted else STORY_FROM):
        return None, f"day {day} waits until {VOTE_CLOSES if counted else STORY_FROM}:00"
    if counted:
        gone = {o["who"] for o in state["out"]}
        here = [w for w in BE.ALL if BE.ARRIVES.get(w, 1) <= day and w not in gone]
        opened = max(d for d in range(1, day) if BE.kind_of(d) == "vote")
        videos = [v for d in range(opened, day) if (v := state["posted"][str(d)].get("youtube"))]
        closes = t.replace(hour=VOTE_CLOSES, minute=0, second=0, microsecond=0).astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        r = count(videos, closes, here, kind == "finale")
        pick = r["top"][0] if len(r["top"]) == 1 else random.Random(f"{videos}{r['total']}").choice(r["top"])
        if kind == "finale":
            state["winner"], state["final_vote"] = pick, r
        else:
            state["out"] = [o for o in state["out"] if o["day"] != day] + [
                {"who": pick, "day": day, "votes": r["votes"].get(pick, 0), "total": r["total"], "how": r["how"]}]
    return day, kind


def main():
    state = json.load(open(sys.argv[2]))
    if sys.argv[1] == "sent":
        ep, posted = json.load(open(sys.argv[3])), json.load(open(sys.argv[4]))
        link = (posted.get("youtube") or {}).get("link") or ""
        state["posted"][str(ep["day"])] = {"at": now().isoformat(), "youtube": link.rstrip("/").split("/")[-1].split("v=")[-1].split("?")[0] or None,
                                           "links": {k: v.get("link") for k, v in posted.items()}}
        state["used"] = state.get("used", []) + ep.get("uses", [])
        json.dump(state, open(sys.argv[2], "w"), indent=1)
        return
    if sys.argv[1] == "wait":
        s = wait(state, now())
        print(f"waiting {s / 60:.0f} minutes" if s else "no need to wait", flush=True)
        return time.sleep(s)
    if sys.argv[1] == "ahead":
        day = int(sys.argv[4])
        if BE.kind_of(day) in ("bin", "finale"):
            sys.exit(f"day {day} needs its vote first")
        return write(BE.build(day, state), day)
    from votes import fetch, tally
    count = lambda videos, closes, here, keep: tally([c for v in videos for c in fetch(v)], here, closes, keep)
    day, why = nxt(state, now(), count)
    print("nothing to do:" if day is None else f"making day {day}:", why, file=sys.stderr)
    if day is None:
        print("episode="); return
    write(BE.build(day, state), day)
    json.dump(state, open(sys.argv[2], "w"), indent=1)


def write(ep, day):
    os.makedirs(sys.argv[3], exist_ok=True)
    json.dump(ep, open(f"{sys.argv[3]}/{ep['id']}.json", "w"), indent=1)
    print(f"episode=show/{ep['id']}.json"); print(f"name={ep['id']}"); print(f"day={day}")


if __name__ == "__main__":
    main()
