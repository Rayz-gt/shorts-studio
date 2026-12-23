# Daytime extras: where this stands (23 December 2026, paused for the usage limit)

**Done:** draft scripts (`extras.txt`, `extras_people.txt`), three new sets in `cast/rooms` (game, set, lorry). Nothing is voiced, and nothing should be until the voices are settled. Scripts may need simplifying once episode 1's new clarity rules are known.

**Open question first:** how often to post (daily, or a main episode every 2 to 3 days with extras between). Still to research: how often comparable story series post, and voting time per episode.

## Research so far
- YouTube Shorts: evenings, 7 to 9pm most days, Friday 4 to 7pm. Timing matters less than for long videos ([Buffer, 1.8M videos](https://buffer.com/resources/best-time-to-post-on-youtube/)).
- YouTube's Shorts lead: no bonus for hitting a number of posts a day ([Benzinga, 2023](https://benzinga.com/z/34020532)).
- TikTok, 11.4M posts: views per post +17% at 2 to 5 a week, +29% at 6 to 10, +34% at 11 or more. The median video stays flat at about 500 views; more posts mostly buy more chances of a hit. Their advice is 2 to 5 a week ([Buffer](https://buffer.com/resources/how-often-should-you-post-on-tiktok/)). All accounts, not new ones and not story series.
- TikTok times differ a lot by day and by source ([Buffer, 7M posts](https://buffer.com/resources/best-time-to-post-on-tiktok)). No solid UK-only data found.
- Buffer free: 3 channels, 10 queued posts per channel, refilled as they publish ([plans](https://buffer.com/faq/plans-pricing/)). API: 150 requests per 15 min, 600 a day, 1,000 per channel per 30 days ([limits](https://developers.buffer.com/guides/api-limits.md)). `publish.py` polls too often for two posts a day: slow it down.

## Design to build
- `pipeline/extras.py`: `build(day, state)` picks who is in, seeded by day, never the same person's block twice; `every_line()` feeds the voice bank. The extra for day N goes out at lunch before episode N, only if N-1 is posted; if missed it is skipped. Kept in `state["extras"]`, never in `posted` (that count drives the season).
- Exit interview: whoever left on day N-1; nobody left, use a diary instead. "~" rows: first with somebody not yet seen in that extra. Test every combination of evictions.
- `pipeline/extras_draw.py`, with small hooks in `episode.py`: shot kinds board (quiz card, 3 options, countdown, right one turns green), clap, stare (split screen, loser blinks), spot (before/after, red circle), and a dark shot with options. New sounds: tick, ding, clap. Own title and one-line explainer per format on the title sting.
- Under 45 s on purpose; `algo_check.py` needs a separate rule for extras (it demands 62 s).
- Then: `daily.yml` lunch slot, `show/status.json`, titles and descriptions, and backups on `renders` posted if the evening episode fails by about 10pm UK (the "0 | backup" script plus a few archive diaries).
- Props still to make: `runs/cast.json` has them, but the image guard (1,000 units a day, resets midnight UTC) stopped them. Set `only` to the six `prop_` names and push.
