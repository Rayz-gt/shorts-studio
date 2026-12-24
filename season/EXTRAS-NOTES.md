# Daytime extras: where this stands (24 December 2026, paused until episode 1's new story is approved)

**Done:** draft scripts (`extras.txt`, `extras_people.txt`), three new sets in `cast/rooms` (game, set, lorry). Nothing is voiced, and nothing should be until the voices are settled. Scripts may need simplifying once episode 1's new clarity rules are known.

## Posting plan recommended to Aaryan (24 December, not yet confirmed)
One upload a day at about 7pm UK, in a three-night loop that matches "every three nights, the lorry comes":
1. **Night 1:** main episode, ends by opening the vote.
2. **Night 2:** a short extra (under 45 s) that says the vote is still open.
3. **Night 3:** vote closes 7pm UK, lorry episode goes out just after.

So 48 hours of voting instead of 24, two main episodes in three nights, 7 uploads a week. Look at our own numbers after five loops (15 days) and change it if they disagree.

Why
- 25 Shorts-first channels under 10K subscribers that were breaking out: median 26 uploads in 30 days (OverseerOS, https://www.overseeros.com/blog/youtube-upload-frequency). Only winners were studied, so it shows what is normal, not what causes it.
- Metricool, 799,718 Shorts: each one did best at 2 to 4 a week, but total monthly views kept rising with volume. Read second-hand at https://www.dailies-studio.com/en/insights/how-often-to-post-shorts/.
- Similar shows: Fruit Love Island, 28 episodes 13 to 28 March 2026, so nearly 2 a day (https://en.wikipedia.org/wiki/Fruit_Love_Island). Skibidi Toilet, at least 2 a week and sometimes daily, then slower for quality (https://en.wikipedia.org/wiki/Skibidi_Toilet).
- Vote length: Shorts get most views in 24 to 48 hours, TikToks peak over 3 to 7 days (Measure Studio, 2025, https://www.measure.studio/blog/tiktok-vs-reels-vs-shorts). Socialinsider's 9.8M Shorts suggest far later views, so sources disagree. 48 hours is a judgement.

Thin evidence: nothing found on brand-new accounts, on story series as a group, or on vote length. All of it is correlation.

Changes this needs: the 20-night scripts are now story, vote, lorry (three main episodes a loop) and one extra every day; cut to two mains and one extra a loop. `tick.py`: vote closes on the night after next, and `nxt`/`votes` must read the vote episode, not simply yesterday's post. The new episode list has its first lorry in "Episode 6", which only fits "every three nights" if nights and episodes are counted separately: settle with the episode 1 thread.

## Research so far
- YouTube Shorts: evenings, 7 to 9pm most days, Friday 4 to 7pm. Timing matters less than for long videos ([Buffer, 1.8M videos](https://buffer.com/resources/best-time-to-post-on-youtube/)).
- YouTube's Shorts lead: no bonus for hitting a number of posts a day ([Benzinga, 2023](https://benzinga.com/z/34020532)).
- TikTok, 11.4M posts: views per post +17% at 2 to 5 a week, +29% at 6 to 10, +34% at 11 or more. The median video stays flat at about 500 views; more posts mostly buy more chances of a hit. Their advice is 2 to 5 a week ([Buffer](https://buffer.com/resources/how-often-should-you-post-on-tiktok/)). All accounts, not new ones and not story series.
- TikTok times differ a lot by day and by source ([Buffer, 7M posts](https://buffer.com/resources/best-time-to-post-on-tiktok)). No solid UK-only data found.
- Buffer free: 3 channels, 10 queued posts per channel, refilled as they publish ([plans](https://buffer.com/faq/plans-pricing/)). API: 150 requests per 15 min, 600 a day, 1,000 per channel per 30 days ([limits](https://developers.buffer.com/guides/api-limits.md)). `publish.py` polls too often for two posts a day: slow it down.

## Design to build
- `pipeline/extras.py`: `build(day, state)` picks who is in, seeded by day, never the same person's block twice; `every_line()` feeds the voice bank. (Written for a daily lunchtime extra; now one extra on night 2 of each loop.) Kept in `state["extras"]`, never in `posted` (that count drives the season).
- Exit interview: whoever left on day N-1; nobody left, use a diary instead. "~" rows: first with somebody not yet seen in that extra. Test every combination of evictions.
- `pipeline/extras_draw.py`, with small hooks in `episode.py`: shot kinds board (quiz card, 3 options, countdown, right one turns green), clap, stare (split screen, loser blinks), spot (before/after, red circle), and a dark shot with options. New sounds: tick, ding, clap. Own title and one-line explainer per format on the title sting.
- Under 45 s on purpose; `algo_check.py` needs a separate rule for extras (it demands 62 s).
- Then: `daily.yml` three-night loop, `show/status.json`, titles and descriptions, and backups on `renders` posted if the evening episode fails by about 10pm UK (the "0 | backup" script plus a few archive diaries).
- Props still to make: `runs/cast.json` has them, but the image guard (1,000 units a day, resets midnight UTC) stopped them. Set `only` to the six `prop_` names and push.
