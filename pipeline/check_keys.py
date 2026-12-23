"""Do the two keys work? Only reads: nothing is posted, scheduled or uploaded, and other channels are counted, never named."""
import json, os, urllib.error, urllib.parse, urllib.request
import publish


def youtube():
    q = urllib.parse.urlencode({"part": "snippet", "videoId": "jNQXAC9IVRw", "maxResults": 5, "key": os.environ["YOUTUBE_API_KEY"]})     # the first video ever put on YouTube
    try:
        with urllib.request.urlopen("https://www.googleapis.com/youtube/v3/commentThreads?" + q, timeout=60) as r:
            print("YOUTUBE ok: read", len(json.loads(r.read())["items"]), "public comments")
    except urllib.error.HTTPError as e:
        x = json.loads(e.read() or b"{}").get("error", {})
        print("YOUTUBE PROBLEM", e.code, [d.get("reason") for d in x.get("errors", [])], [d.get("reason") for d in x.get("details", [])])


def buffer():
    try:
        ch = publish.all_channels()
    except Exception as e:
        return print("BUFFER PROBLEM", str(e)[:300])
    for c in ch:
        print("BUFFER", c["service"], "->", c["name"] if publish.mine(c["name"]) else "NOT named Bin Night")
    print("BUFFER ok:", len(ch), "connected;", "would post to", sorted(publish.channels()[1]) or "nothing")


for name, f in (("YOUTUBE_API_KEY", youtube), ("BUFFER_API_KEY", buffer)):
    f() if os.getenv(name, "").strip() else print(name, "is missing")
