"""Post a finished episode to YouTube and TikTok through Buffer's free API, or check on posts already sent.

usage: python pipeline/publish.py post EPISODE.json VIDEO.mp4 OUT.json [--draft]
       python pipeline/publish.py status OUT.json
       python pipeline/publish.py remove OUT.json      (deletes drafts only)
Needs BUFFER_API_KEY. Finds the YouTube and TikTok channels connected to that Buffer account by itself.
Both posts carry the platforms' own "made with AI" label.
"""
import base64, json, os, sys, time, urllib.error, urllib.request

API, UP = os.getenv("BUFFER_API", "https://api.buffer.com"), os.getenv("BUFFER_UPLOADS", "https://uploads.buffer.com/uploads")


def http(url, data, headers, timeout=300):
    req = urllib.request.Request(url, data, {"Authorization": f"Bearer {os.environ['BUFFER_API_KEY']}", "User-Agent": "shorts-bot", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Buffer answered {e.code}: {e.read()[:400]!r}") from None


def gql(q, v=None):
    r = http(API, json.dumps({"query": q, "variables": v or {}}).encode(), {"Content-Type": "application/json"}, 60)
    if r.get("errors"):
        raise RuntimeError("Buffer: " + "; ".join(e["message"] for e in r["errors"]))
    return r["data"]


def mine(name):
    """Only channels that carry the show's name are ever posted to, whatever else is connected."""
    n = "".join(c for c in name.lower() if c.isalnum())
    return "binnight" in n or "lockedinthebin" in n


def all_channels():
    out = []
    for o in gql("query { account { organizations { id } } }")["account"]["organizations"]:
        out += [{**c, "org": o["id"]} for c in gql("query($o: OrganizationId!) { channels(input: {organizationId: $o}) { id name service } }", {"o": o["id"]})["channels"]]
    return out


def channels():
    ch = [c for c in all_channels() if c["service"].lower() in ("youtube", "tiktok") and mine(c["name"])]
    if len({c["service"] for c in ch}) < len(ch) or len({c["org"] for c in ch}) > 1:
        sys.exit("more than one Bin Night channel for the same app is connected to Buffer; not guessing")
    return (ch[0]["org"] if ch else None), {c["service"].lower(): c["id"] for c in ch}


def upload(org, path):
    b = lambda s: base64.b64encode(s.encode()).decode()
    data = open(path, "rb").read()
    if len(data) > 95_000_000:
        sys.exit("video is over Buffer's 100 MB single-upload size")
    a = http(UP, data, {"Tus-Resumable": "1.0.0", "Content-Type": "application/offset+octet-stream", "Upload-Length": str(len(data)),
                        "Upload-Metadata": f"filename {b(os.path.basename(path))},organizationId {b(org)}"})
    for _ in range(40):
        if a.get("status") == "ready":
            return a["id"]
        if a.get("status") == "failed":
            sys.exit("Buffer could not read the video")
        time.sleep(float(os.getenv("POLL_S", "6")))
        a = gql("query($o: OrganizationId!, $i: [AssetId!]) { assets(input: {organizationId: $o, ids: $i}) { edges { node { id status } } } }",
                {"o": org, "i": [a["id"]]})["assets"]["edges"][0]["node"]
    sys.exit("Buffer never finished processing the video")


def words_for(ep):
    d, t = ep["day"], ep["title"]
    vote = ep.get("kind") in ("vote", "short")                                # the vote opens with a main episode and stays open under the short after it
    closes = "tomorrow" if d == 19 or ep.get("kind") == "short" else "in two days"
    names = {"krispin": "Krispin", "nana_peel": "Nana Peel", "dent": "Dent", "margo": "Margo", "skye": "Skye", "tally": "Tally", "watts": "Watts",
             "button": "Button", "pepper": "Pepper"}
    who = ", ".join(names[w] for w in ep.get("in", []))
    ask = " ".join(x for x in ep.get("end_card", []) if not x.startswith(("COMMENT", "VOTE", "ONE NAME"))).split("?")[0].capitalize() + "?"      # the question on the last screen
    for n in names.values():
        ask = ask.replace(n.lower(), n)
    yt = f"{t}{'' if t[-1:] in '?!.' else '.'} {ask}\n\n"
    if vote:
        keep = d == 19
        yt += (f"VOTE: comment ONE name to {'KEEP them in' if keep else 'send them to the lorry'}. {who}.\nOne vote per person, first name counts. "
               f"Voting closes 7pm UK time {closes}. Real votes, really counted.\n\n")
    yt += f"Bin Night, day {d}: a reality show where the housemates are rubbish. Something new every night, and the lorry comes every third.\nMade with AI.\n\n#shorts #binnight #comedy"
    tk = f"{t}{'' if t[-1:] in '?!.' else '.'} {ask} 🗑️ " + ("Vote in the comments on our YouTube. " if vote else "") + "#binnight #comedy #realitytv #ukcomedy"
    return f"{t} | Bin Night Day {d}"[:100], yt, tk


POST = """mutation($input: CreatePostInput!) { createPost(input: $input) {
  ... on PostActionSuccess { post { id status } } ... on MutationError { message } } }"""


def post(ep, video, out, draft):
    title, yt, tk = words_for(ep)
    org, ch = channels()
    done = json.load(open(out)) if os.path.exists(out) else {}
    if not ch:
        sys.exit("no Bin Night channel is connected to this Buffer account")
    todo = {k: v for k, v in ch.items() if k not in done}
    if todo:
        asset = upload(org, video)
    for svc, cid in todo.items():
        meta = ({"youtube": {"title": title, "categoryId": "23", "privacy": "public", "type": "short", "madeForKids": False, "isAiGenerated": True}}
                if svc == "youtube" else {"tiktok": {"isAiGenerated": True}})
        inp = {"channelId": cid, "text": yt if svc == "youtube" else tk, "schedulingType": "automatic", "mode": "shareNow",
               "assets": [{"video": {"id": asset, "metadata": {"thumbnailOffset": 1500}}}], "metadata": meta, "aiAssisted": True}
        if draft:
            inp.update(saveToDraft=True, mode="customScheduled",                   # dated a year away, so nothing could go out even if the draft flag were ignored
                       dueAt=time.strftime("%Y-%m-%dT12:00:00.000Z", time.gmtime(time.time() + 360 * 86400)))
        r = gql(POST, {"input": inp})["createPost"]
        if "post" not in r:
            print(f"::warning::{svc}: {r.get('message')}")
            continue
        done[svc] = {"id": r["post"]["id"]}
        json.dump(done, open(out, "w"), indent=1)              # written after each one, so a retry never double-posts
        print("posted to", svc)
    if not draft:
        status(out, wait=True)
    if set(ch) - set(done):
        sys.exit("not every channel took the post")


def status(out, wait=False):
    done = json.load(open(out))
    for svc, p in done.items():
        for _ in range(30 if wait else 1):
            r = gql("query($i: PostId!) { post(input: {id: $i}) { status externalLink error { message } } }", {"i": p["id"]})["post"]
            p.update(status=r["status"], link=r.get("externalLink"), error=(r.get("error") or {}).get("message"))
            if r["status"] in ("sent", "error"):
                break
            time.sleep(float(os.getenv("POLL_S", "10")))
        print(svc, p["status"], p.get("link") or p.get("error") or "")
    json.dump(done, open(out, "w"), indent=1)


def remove(out):
    """Delete the drafts a check left behind. Refuses anything that is not a draft."""
    for svc, p in json.load(open(out)).items():
        r = gql("query($i: PostId!) { post(input: {id: $i}) { status } }", {"i": p["id"]})["post"]["status"]
        if r != "draft":
            sys.exit(f"{svc}: this post is '{r}', not a draft; left alone")
        r = gql("mutation($i: DeletePostInput!) { deletePost(input: $i) { __typename } }", {"i": {"id": p["id"]}})["deletePost"]
        print(svc, "was a draft;", r["__typename"])


if __name__ == "__main__":
    if sys.argv[1] == "status":
        status(sys.argv[2])
    elif sys.argv[1] == "remove":
        remove(sys.argv[2])
    else:
        post(json.load(open(sys.argv[2])), sys.argv[3], sys.argv[4], "--draft" in sys.argv)
