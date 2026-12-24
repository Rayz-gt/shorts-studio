"""Count a vote. One vote per account: the first housemate each account names. Nothing else is looked at, nothing is made up.

usage: python pipeline/votes.py YOUTUBE_VIDEO_ID CLOSES_ISO name1,name2,... OUT.json
Needs YOUTUBE_API_KEY (reads public comments only; about 1 quota unit per 100 comments).
"""
import json, os, re, sys, urllib.parse, urllib.request

ALIASES = {
    "krispin": ["krispin", "crispin", "krisp", "crisp", "crisps", "crisp packet", "packet"],
    "nana_peel": ["nana peel", "nana", "nan", "banana", "peel", "granny"],
    "dent": ["dent", "can", "coke", "cola"],
    "margo": ["margo", "margot", "jar", "jam"],
    "skye": ["skye", "sky", "cup", "coffee"],
    "tally": ["tally", "receipt"],
    "watts": ["watts", "watt", "battery"],
    "button": ["button", "bear", "teddy"],
    "pepper": ["pepper", "pizza", "box", "pizza box"]}
MIN = 15


def named(text, allowed, keep=False):
    """The first housemate mentioned, or None. 'not Button' and 'save Button' style comments don't count as votes against.
    In the final the vote is for who stays, so there 'save Button' is a vote for Button and only 'not Button' is not."""
    no = {"not", "dont", "never"} if keep else {"not", "save", "keep", "dont", "protect", "never", "justice", "love"}
    t = " " + re.sub(r"[^a-z| ]+", " ", re.sub(r"[.,;!?\n]+", " | ", text.lower().replace("'", "").replace("’", ""))) + " "
    hits = []
    for who in allowed:
        for a in ALIASES[who]:
            if a == "can" and not re.search(r"\b(the|red|dented|that|drinks?|cola|coke) can\b|^[\s|]*can[\s|]*$", t):
                continue                                        # "can we vote" is not a vote for the can
            for m in re.finditer(rf"\b{a}\b", t):
                before = t[:m.start()].split("|")[-1].split()[-3:]
                if set(before) & no:
                    continue
                hits.append((m.start(), who))
    return min(hits)[1] if hits else None


def tally(comments, allowed, closes, keep=False):
    votes, seen = {w: 0 for w in allowed}, set()
    for c in sorted(comments, key=lambda c: c["at"]):
        if c["at"] >= closes or c["by"] in seen:
            continue
        w = named(c["text"], allowed, keep)
        if w:
            seen.add(c["by"]); votes[w] += 1
    total = sum(votes.values())
    top = sorted((w for w in allowed if votes[w] == max(votes.values())))
    if total < MIN:
        return {"votes": votes, "total": total, "how": "few", "top": sorted(allowed)}
    return {"votes": votes, "total": total, "how": "votes" if len(top) == 1 else "tie", "top": top}


def fetch(video):
    out, page = [], ""
    for _ in range(50):
        q = {"part": "snippet", "videoId": video, "maxResults": 100, "order": "time", "textFormat": "plainText", "key": os.environ["YOUTUBE_API_KEY"]}
        if page:
            q["pageToken"] = page
        with urllib.request.urlopen("https://www.googleapis.com/youtube/v3/commentThreads?" + urllib.parse.urlencode(q), timeout=60) as r:
            d = json.load(r)
        for i in d["items"]:
            s = i["snippet"]["topLevelComment"]["snippet"]
            out.append({"by": (s.get("authorChannelId") or {}).get("value") or s["authorDisplayName"], "text": s["textOriginal"], "at": s["publishedAt"]})
        page = d.get("nextPageToken")
        if not page:
            break
    return out


if __name__ == "__main__":
    vid, closes, allowed, out = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
    r = tally(fetch(vid), allowed, closes)
    json.dump(r, open(out, "w"), indent=1)
    print(json.dumps(r))
