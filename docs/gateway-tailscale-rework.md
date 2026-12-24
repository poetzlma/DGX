# Gateway Tailscale rework

Status: **not started** (written 2026-12-24). Nothing on the route has been changed.

## Why

The Spark is going to move to another network as part of a homelab rework. The LiteLLM
gateway on cockroach reaches the Spark by its LAN address, so the route breaks the moment
the Spark leaves the LAN. The plan is to carry the gateway-to-Spark hop over Tailscale,
which works on either network and can be switched before the move.

## How it is wired today

```
LiteLLM (cockroach, 192.168.1.7, docker, host network)
  -> http://192.168.1.12:8079/v1   log-proxy on the Spark (listens on 0.0.0.0)
  -> :8080                         llama-swap on the Spark (listens on all interfaces)
  -> 127.0.0.1:8888                engine
```

- Plain HTTP over the LAN, no Tailscale in the path.
- The LAN address is hardcoded: `api_base: http://192.168.1.12:8079/v1` in `deployed.yaml`
  (this repo), merged by `litellm-merge.py` into `~/cockroach/infra/litellm-config.yaml`
  on cockroach (325 occurrences there).

## What was checked on 2026-12-24

- The Spark is on the tailnet, and log-proxy answers on the Spark's Tailscale address
  (`curl http://<spark-tailscale-ip>:8079/v1/models` returns 200 from the Spark itself).
- cockroach as a host is **not** on the tailnet. The only Tailscale there is the
  `rm-gateway-tailscale` container (project `~/rm-gateway`), which runs in userspace mode:
  no `tailscale0` interface on the host, no route to 100.x addresses.
- From the LiteLLM container, a request to the Spark's Tailscale address times out.
- From inside `rm-gateway-tailscale`, a Tailscale ping to the Spark answers in 1 ms, direct.
  So the tailnet path itself is fine; cockroach just is not a member.
- sudo on cockroach needs a password, so the agent cannot install Tailscale there.

## Steps

1. **Operator, on cockroach:** join the host to the tailnet.
   ```
   curl -fsSL https://tailscale.com/install.sh | sh
   sudo tailscale up
   ```
   Open the login link it prints. Rejected alternative: a second Tailscale container with
   kernel networking (no sudo needed, but it rewrites host routes and firewall rules from
   inside a container, next to cloudflared and the other services).
2. Verify from the LiteLLM container that the Spark's Tailscale address answers on `:8079`.
   LiteLLM uses the host network, so host routing is what counts.
3. In `deployed.yaml`, change every `192.168.1.12:8079` to the Spark's Tailscale address
   (`tailscale ip -4` on the Spark) or its MagicDNS name. Keep a `.bak-<date>` copy on
   cockroach as usual. Keep port 8079: pointing at 8080 silently drops all logging.
4. Re-merge and recreate the gateway on cockroach:
   `docker compose up -d --force-recreate litellm` (never `docker restart litellm`).
   Expect a few seconds of dropped requests.
5. Send a test completion through the public edge and confirm it shows up in the log-proxy
   per-request logs and has non-zero spend (`spend=0 and prompt_tokens>0` means pricing
   was lost in the merge).

## Also move off the LAN

- **Open ports on the Spark:** log-proxy (`:8079`) and llama-swap (`:8080`) listen on all
  interfaces with no login. On the new network, bind them to the Tailscale address or
  firewall them. llama-swap's listen address is in `/etc/systemd/system/llama-swap.service`
  (needs sudo on the Spark).
- **Agent SSH Spark -> cockroach** uses `192.168.1.7`. Works over Tailscale once cockroach
  has joined.
- **Weights copy-back** (`bin/copyback-launch.sh`) uses codeserver's LAN address
  `192.168.1.16`. codeserver is already on the tailnet.
- **Bench and probe scripts** in `bin/` hardcode `192.168.1.12` (for example
  `benchmark.py`, `bench-deep.py`, `bench-models.py`). Only matters when they are run from
  another machine.

## Risks

- If the two networks cannot connect directly, Tailscale falls back to its relays: more
  latency and capped throughput. Token streaming is fine; 100k-token prompts with images
  upload slower. Check with `tailscale ping <spark>` from cockroach after the move ("via
  DERP" means relayed).
- The gateway then depends on `tailscaled` running on both hosts. If it is down on either
  side, every route fails.

## Rollback

Restore the `.bak` copy of `deployed.yaml` (LAN address), re-merge, recreate LiteLLM. Only
works while the Spark is still on the old LAN.
