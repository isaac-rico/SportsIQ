# SportsIQ

SportsIQ helps basketball fans, players, and coaches understand a call, read a play, or make sense of a stat. Describe what happened in your own words. SportsIQ gives a short explanation and points you to the notes behind it.

**Available today** · You can run SportsIQ on your computer from a terminal or through its API. There’s no public web app yet. [Get started with the setup guide](DEVELOPMENT.md#quick-start).

## Did the shooter beat the clock?

> The ball left the shooter’s hand before the shot clock hit zero, but it didn’t touch the rim until after the horn. Is that a violation?

**No.** The shooter released the ball in time. On a miss, the ball can hit the rim after the horn and still satisfy the shot clock rule.

Change one detail and the call changes. If the shooter **still had the ball in hand at zero**, it’s a violation even if the shot later hits the rim.

[Check the ruling in NBA Rule 7, Section II(d)](https://official.nba.com/rule-no-7-24-second-clock/)

## What can I ask?

| Topic | Try asking |
| --- | --- |
| Shot clock | With two minutes left, we rebound our own miss after it hits the rim. How much time do we get? |
| Footwork | When I start a dribble, can I lift my pivot foot before I release the ball? |
| Pick-and-roll | My defender goes under the screen. What are my options? |
| Shooting stats | Why does effective field goal percentage give extra credit for threes? |

**Tip** · Include the details that might change the call, like who touched the ball last, whether it hit the rim, and how much time was left. Each question stands on its own, so repeat those details in follow-ups.

## Where do the answers come from?

SportsIQ searches [reviewed basketball notes](data/nba_notes.json) for matching words and related ideas. Qdrant Cloud helps it recognize that “we grabbed our own miss” describes an offensive rebound. OpenAI drafts an explanation and checks it against the notes it cites. When the evidence falls short, SportsIQ can say it doesn’t have enough information.

The collection covers selected **2025–26 NBA rules**, pick-and-roll decisions, turnovers, and shooting efficiency. It doesn’t include live scores, game results, or the full rulebook. AI can make mistakes. For an official ruling, consult the [NBA Rulebook](https://official.nba.com/rulebook/).

## Can I save an answer?

The API supports personal bookmarks through Supabase. You’ll need a user sign-in token from the project’s Supabase Auth service. You choose which answers to save. Bookmarks stay separate from the notes SportsIQ searches.

[Run SportsIQ](DEVELOPMENT.md#quick-start) · [Explore the API](DEVELOPMENT.md#run-the-http-api) · [Set up saved answers](DEVELOPMENT.md#supabase-saved-answers)
