# NW FloodWatch Cloudflare Scheduler

Cloudflare owns the clock for `pgiordana/NW-HydroClimate-FloodWatch`. The Worker calls
`nw-floodwatch-daily.yml` on `main` through GitHub's `workflow_dispatch` event.
Keep the production workflow free of `on.schedule`. GitHub automatically disables
[scheduled workflows in inactive public repositories after 60 days](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).

## Daily checks

Cloudflare runs the UTC candidates for CET and CEST. The Worker converts each scheduled
timestamp to Europe/Rome and acts only at the four local times below.

| Rome | UTC in winter | UTC in summer |
| --- | --- | --- |
| 10:17 | 09:17 | 08:17 |
| 11:00 | 10:00 | 09:00 |
| 12:30 | 11:30 | 10:30 |
| 14:00 | 13:00 | 12:00 |

During September–December, today's bulletin counts as complete only after scientific
approval and inference, with three finite probabilities for each of 20 distinct
basins. An incomplete or blocked result can be retried at the next check. From
January through August a dated off-season technical bulletin is sufficient.

If the site is unavailable, the Worker still checks GitHub. An active or queued run
for today suppresses a duplicate launch. A failed GitHub status check stops dispatch.
Public HTTP requests, including `?check=1`, never launch production.

## Deployment and recovery

Cloudflare Workers Builds tracks `cloudflare-scheduler-v1` from `/cloudflare_scheduler`
and runs `npx wrangler deploy`. Run `node --test scheduler.test.mjs` before pushing.
Verify the active version, four triggers and the read-only health endpoint after deployment.
UTC trigger changes can take up to 15 minutes to propagate.

The encrypted Worker secret `GITHUB_ACTIONS_TOKEN` must be a valid fine-grained token
for this repository with Actions read/write and Metadata read. Rotate it in production
before expiration. Keep the token out of Git and verify `github_auth` via `?check=1`.

If Cloudflare or its token is unavailable, use GitHub Actions → NW FloodWatch daily
production → Run workflow → main. First check whether production is already running.
A manual dispatch requests a full run. Confirm the date, model status and the PDF
afterwards. Do not infer low risk from missing probabilities.
