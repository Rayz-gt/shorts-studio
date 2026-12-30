"""Schedule one finished video on the show's YouTube and TikTok, outside the daily run.

usage: python pipeline/post_once.py ORDER.json VIDEO.mp4 STATE.json
ORDER: {"do": "schedule" | "replace" | "status" | "cancel", "title", "youtube", "tiktok", "at": {"youtube": "2026-12-30T19:00:00.000Z", "tiktok": ...}}
STATE remembers what was scheduled, so running it again never posts twice. "replace" and "cancel" only ever delete a post that has not gone out.
"""
import json, os, sys, time
from datetime import datetime, timezone
import publish as P


def look(state):
    for svc, p in state.items():
        r = P.gql("query($i: PostId!) { post(input: {id: $i}) { status dueAt externalLink error { message } } }", {"i": p["id"]})["post"]
        p.update(status=r["status"], due=r.get("dueAt"), link=r.get("externalLink"), error=(r.get("error") or {}).get("message"))
        print(svc, p["status"], p["due"], p["link"] or p["error"] or "")


def withdraw(state, soon=300):
    look(state)
    for svc in list(state):
        p = state[svc]
        if p["status"] not in ("scheduled", "draft", "needs_approval"):
            print(f"{svc}: already '{p['status']}', left alone"); continue
        if (datetime.fromisoformat(p["due"].replace("Z", "+00:00")) - datetime.now(timezone.utc)).total_seconds() < soon:
            print(f"{svc}: goes out within minutes, left alone"); continue
        r = P.gql("mutation($i: DeletePostInput!) { deletePost(input: $i) { __typename } }", {"i": {"id": p["id"]}})["deletePost"]["__typename"]
        print(svc, "withdrawn:", r)
        if "Success" in r:
            del state[svc]


def main():
    o, video, path = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    state = json.load(open(path)) if os.path.exists(path) else {}
    save = lambda: json.dump(state, open(path, "w"), indent=1)
    if o["do"] in ("replace", "cancel"):
        withdraw(state); save()
    if o["do"] in ("schedule", "replace"):
        org, ch = P.channels()
        ch = {s: c for s, c in ch.items() if s in o['at']}
        if set(ch) != set(o['at']):
            sys.exit(f"expected {sorted(o['at'])}, found {sorted(ch)}")
        todo = [s for s in ch if s not in state]
        asset = P.upload(org, video) if todo else None
        for svc in todo:
            due = datetime.fromisoformat(o["at"][svc].replace("Z", "+00:00"))
            if (due - datetime.now(timezone.utc)).total_seconds() < 120:
                print(f"::warning::{svc}: its time has passed, not scheduled"); continue
            meta = {"youtube": {"title": o["title"], "categoryId": "23", "privacy": "public", "type": "short", "madeForKids": False, "isAiGenerated": True}} if svc == "youtube" else {"tiktok": {"isAiGenerated": True}}
            r = P.gql(P.POST, {"input": {"channelId": ch[svc], "text": o[svc], "schedulingType": "automatic", "mode": "customScheduled", "dueAt": o["at"][svc],
                                         "assets": [{"video": {"id": asset, "metadata": {"thumbnailOffset": 1500}}}], "metadata": meta, "aiAssisted": True}})["createPost"]
            if "post" not in r:
                print(f"::warning::{svc}: {r.get('message')}"); continue
            state[svc] = {"id": r["post"]["id"], "video": o.get("video")}; save()
        time.sleep(5)
    look(state); save()


if __name__ == "__main__":
    main()
