# Demo video: script and recording plan

**Status: not recorded.** It must be recorded on the Mac with real local models, after the
[first real-model checklist](mac-setup.md#12-first-real-model-checklist). Nothing in the repo shows a mock-up in its
place. Two cuts: a **3-4 minute** walk-through (linked from the README and the results post) and a **90-second**
cut for the top of the README (also exported as a GIF).

## Before recording

* `agentsdoc up`, `agentsdoc gateway`, `agentsdoc doctor` all OK; Ollama models pulled; MacBook plugged in and cool.
* A database with at least a week of nightly traffic (for the closing chart). If the history is short, say so on
  screen; do not generate a fake history.
* Terminal: large font (18 pt+), a plain prompt, 120 columns. Grafana in a browser window beside it, dark theme.
* Pick a Fixit task that fails under the fault on the real model **before** recording, by trying a few.
* Every on-screen number is real and from this session. If the run is on the sim backend for any shot, the
  terminal shows `[sim model]`; leave it visible and say it.

## Shot list (3-4 minutes)

| # | time | on screen | commands | say |
|---|---|---|---|---|
| 1 | 0:00-0:25 | Fixit gets a task and fails; the trace | `agentsdoc chaos start truncate_output --target fixit:run_tests --minutes 60`, `agentsdoc traffic run -n 12 -a fixit`, then Grafana -> a failed run -> its trace in Tempo | "Every step is traced: model calls, tool calls, tokens, cost. Here the test runner's output is cut short and the agent claims success anyway." |
| 2 | 0:25-0:55 | the incident appears and becomes eval cases | `agentsdoc detect`, `agentsdoc incidents`, `agentsdoc learn <incident>`, `agentsdoc confirm <case> <case>` | "Twelve failures, one incident. Its runs become test cases; I confirm them, and one goes to a hidden holdout set at random." |
| 3 | 0:55-1:45 | three fixes; two rejected with reasons | `agentsdoc investigate <incident>`, `agentsdoc gate <id>` x3 (pre-run, show results), `agentsdoc proposals` | "The investigator proposes three fixes. The gate rejects one for cost and one for gaming, and passes one. Here are the reasons." (If the real investigator does not produce a gaming fix, use `agentsdoc investigate --naughty` only on the sim backend and label it, or say plainly that none appeared.) |
| 4 | 1:45-2:20 | the good fix goes to a 5% canary, then rolls out | `agentsdoc approve <id> --reason "..."`, `agentsdoc release shadow`, `agentsdoc release tick`, `agentsdoc release status` (speed up the waiting) | "I approve it. It goes to 5% of runs, plus a shadow replay of recent tasks, and steps up when it is no worse." |
| 5 | 2:20-2:50 | a bad change rolled back on screen | start a release of a deliberately bad prompt (`docs/results/phase4-rollback.md`, "Recording the rollback on video"), `agentsdoc release tick` | "Now a bad change. The controller sees the canary failing more and rolls it back by itself, with the p-value." |
| 6 | 2:50-3:20 | kill the process mid-task; it resumes | `python -m examples.fixit.durable run bank-002 --workflow-id demo --pause-after-tools 3`, `kill -9`, `agentsdoc durable steps demo`, `agentsdoc durable resume` | "Kill it mid-task. On restart it carries on from the last finished step; nothing finished runs twice." |
| 7 | 3:20-3:45 | the weekly chart | Grafana: failures and cost per task over the weeks, labelled synthetic traffic | "Weeks of nightly traffic: failures and cost per task. This is generated traffic, and the chart says so." Only if the trend is real; otherwise show what it is. |

## 90-second cut

Shots 1 (10 s), 2 (10 s), 3 (25 s, verdicts only), 4 (15 s), 5 (20 s), 7 (10 s). No narration needed; captions
with the one-line "say" text.

## Recording and export (macOS, free tools)

* Record with the built-in screenshot tool (Shift-Cmd-5 -> record selected portion) or OBS Studio.
* Trim in QuickTime (Edit -> Trim) or iMovie.
* GIF for the README (`brew install ffmpeg`), under ~10 MB:

  ```bash
  ffmpeg -i demo-90s.mov -vf "fps=10,scale=1100:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" docs/media/demo-90s.gif
  ```

* Upload the long cut (YouTube unlisted or a GitHub release asset), then replace the "not recorded yet" block at
  the top of the README with the GIF and the link.
