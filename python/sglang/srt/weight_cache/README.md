# Coordinating weight loads

## Motivation

If one rank maps cached weights while another starts a checkpoint load, the two
can enter different collectives and hang. A barrier at the end of loading cannot
prevent that split or tell a healthy rank which peer rejected a shard.

[Part C of the weight snapshot roadmap](https://github.com/sgl-project/sglang/issues/50943)
coordinates three decisions during startup.

| When | What every rank must establish |
| --- | --- |
| Before loading | The ranks agree on the load settings. Snapshot readers check the shared part of the load spec and select one publication before fetching weights. |
| After loading | All ranks finished loading and passed their checks. With startup overlap, readiness waits for the real weights to replace the capture sentinels. |
| Before publication | Every owner successfully exported its shard. A snapshot becomes visible only after all owners have staged their manifests. A cache daemon also waits for its peers to release their loading communicators before serving. |

## Failure and fallback

Each call to `sync_ranks` uses the load group's CPU barrier and one object gather.
The message contains a local error, a value that must agree, and an optional
per-rank payload. All participants receive the same rank-ordered report on a
disagreement. If a process never reaches the barrier, Gloo reports the missing
ranks to the group leader.

In IPC client mode, every rank must find the same daemon publication or every
rank must miss. Only a unanimous miss permits a disk load. Daemon mode requires
a hit. Protocol v3 clients use a read-only
lookup on every rank before fetching handles. The daemon checks the selected
snapshot version again on the fetch connection. Upgrade the engine and daemon
together and restart the daemon before attaching a v3 client.

A snapshot source can veto a raw fallback before any weight transfer. Once a
fetch starts, a failure stops the load. Errors inside a raw loader or NCCL
teardown propagate immediately because peers may already be waiting in those
operations. The coordinator adds no collectives to inference.
