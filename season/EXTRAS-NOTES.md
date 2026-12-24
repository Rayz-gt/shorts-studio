# Season one after episode 1: how nights 2 to 20 work

**Scripts:** `season1.txt` is the running order, `scenes.txt` the scenes, `people.txt` each housemate's own lines. `python pipeline/build_episode.py takes` turns them into `takes/season1.json` (what to paste on Google's page) and `all_lines.json` (how to cut the recordings). Line ids are the same all season, so one voice pack covers every way the votes can go. `python pipeline/build_episode.py` picks each night's scenes from the votes.

**The loop:** main episode opens the vote (nights 1, 4, 7, 10, 13, 16, 19), a short extra keeps it open (2, 5, 8, 11, 14, 17), the bin lorry comes (3, 6, 9, 12, 15, 18), night 20 is the finale. Votes are counted over the main episode and the short, one per person. In the finale people vote to keep someone, not to bin them.

## Posting plan recommended to Aaryan (24 December)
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

## Research so far
- YouTube Shorts: evenings, 7 to 9pm most days, Friday 4 to 7pm. Timing matters less than for long videos ([Buffer, 1.8M videos](https://buffer.com/resources/best-time-to-post-on-youtube/)).
- YouTube's Shorts lead: no bonus for hitting a number of posts a day ([Benzinga, 2023](https://benzinga.com/z/34020532)).
- TikTok, 11.4M posts: views per post +17% at 2 to 5 a week, +29% at 6 to 10, +34% at 11 or more. The median video stays flat at about 500 views; more posts mostly buy more chances of a hit. Their advice is 2 to 5 a week ([Buffer](https://buffer.com/resources/how-often-should-you-post-on-tiktok/)). All accounts, not new ones and not story series.
- TikTok times differ a lot by day and by source ([Buffer, 7M posts](https://buffer.com/resources/best-time-to-post-on-tiktok)). No solid UK-only data found.
- Buffer free: 3 channels, 10 queued posts per channel, refilled as they publish ([plans](https://buffer.com/faq/plans-pricing/)). API: 150 requests per 15 min, 600 a day, 1,000 per channel per 30 days ([limits](https://developers.buffer.com/guides/api-limits.md)). `publish.py` polls too often for two posts a day: slow it down.

## Still to build
`show/status.json` for a quick daily look, and a ready-made spare video for an evening when the episode fails. The three sets `game`, `set` and `lorry` in `cast/rooms` are not used yet.
