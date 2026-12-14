# Nightly traffic schedule

The platform's dashboards and weekly charts need a long, steady history of runs, so the demo
agents get a mix of tasks every night from the traffic generator (`agentsdoc/traffic.py`).
Every run it starts is tagged `source=traffic`, so charts can show it as generated
traffic, never as real usage.

Run it by hand first:

```bash
agentsdoc traffic run --n 20                     # one batch, all available agents
agentsdoc traffic run --n 20 --agents fixit --seed 7
agentsdoc traffic run --loop --n 12 --interval 600 --hours 5   # what the schedule runs
```

Options: `--agents a,b` (default: every agent in the registry that imports),
`--concurrency` (worker threads, default 2), `--exclude-sets holdout,...` (default:
none), `--seed` (default: random, printed in the summary), `--loop` with `--interval`
seconds, and `--hours` or `--batches` to stop.

## macOS (launchd)

`com.agentsdoc.traffic.plist` starts at 02:00 every night.

```bash
mkdir -p logs
sed "s|__AGENTSDOC_HOME__|$PWD|g" deploy/schedule/com.agentsdoc.traffic.plist > ~/Library/LaunchAgents/com.agentsdoc.traffic.plist
launchctl load ~/Library/LaunchAgents/com.agentsdoc.traffic.plist
launchctl start com.agentsdoc.traffic     # optional: run once now to test
```

launchd runs a missed job when the Mac wakes. A sleeping MacBook does not run jobs, so
keep it on power with sleep disabled overnight (or use `pmset repeat wakeorpoweron`).
To remove the job, run `launchctl unload ~/Library/LaunchAgents/com.agentsdoc.traffic.plist`.

## The gateway (macOS launchd)

`agentsdoc up` starts only the Docker services (Postgres, OTel Collector, Tempo, Prometheus,
Grafana); it does **not** start the gateway. Agents that use `AGENTSDOC_GATEWAY_URL=http://localhost:8787`
need `agentsdoc gateway` running. `com.agentsdoc.gateway.plist` keeps it up: it starts at login
and launchd restarts it if it exits (`KeepAlive`).

```bash
mkdir -p logs
sed "s|__AGENTSDOC_HOME__|$PWD|g" deploy/schedule/com.agentsdoc.gateway.plist > ~/Library/LaunchAgents/com.agentsdoc.gateway.plist
launchctl load ~/Library/LaunchAgents/com.agentsdoc.gateway.plist
curl -s http://127.0.0.1:8787/metrics | head -3     # check it answers
```

Logs go to `logs/gateway.log` and `logs/gateway.err.log`. To stop it, run
`launchctl unload ~/Library/LaunchAgents/com.agentsdoc.gateway.plist`. On Linux, run
`agentsdoc gateway` under systemd or tmux instead.

## Linux / cron

Paste the two lines in `crontab.txt` into `crontab -e`, with `AGENTSDOC_HOME` set to your checkout.

## Notes

- Postgres, the gateway and Ollama must be up: `agentsdoc up` starts Postgres and the other
  Docker services, the gateway runs separately (`agentsdoc gateway`, or the launchd job above),
  and Ollama runs natively. On a laptop with 16 GB of RAM,
  keep `--concurrency` at 2. Local models are the bottleneck, not the generator.
- Output goes to `logs/traffic.log`: one summary per batch, with runs, pass rate and cost.
  If the backend is the sim test double, the summary says so.
