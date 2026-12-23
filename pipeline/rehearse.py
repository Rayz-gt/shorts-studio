"""Play out a whole season with made-up votes and write every episode file, so all of them can be rendered and watched before launch.
usage: python pipeline/rehearse.py SEED OUT_DIR"""
import json, os, random, sys
import build_episode as B

r, out = random.Random(int(sys.argv[1])), sys.argv[2]
os.makedirs(out, exist_ok=True)
state = {"out": [], "used": []}
for day in range(2, 21):
    kind = B.read_day(day)[0]["kind"]
    gone = {o["who"] for o in state["out"]}
    here = [w for w in B.ALL if B.ARRIVES.get(w, 1) <= day and w not in gone]
    if kind == "bin":
        total = r.randint(20, 400)
        state["out"].append({"day": day, "who": r.choice(here), "how": r.choice(["votes", "votes", "tie", "few"]), "votes": round(total * r.uniform(.3, .6)), "total": total})
    elif kind == "finale":
        state["winner"] = r.choice(here)
    ep = B.build(day, state)
    state["used"] += ep["uses"]
    json.dump(ep, open(f"{out}/ep{day:03d}.json", "w"), indent=1)
print("gone:", [(o["day"], o["who"], o["how"]) for o in state["out"]], "winner:", state["winner"])
