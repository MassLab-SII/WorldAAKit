# Serving: Run Local Models as an API

Any registered model can be served on a GPU machine via `worldaakit serve`. On the evaluation side, simply add the `endpoint_url` model option—adapter authors do not need to write any serving code.

```bash
# GPU machine: load the model, prepare its environment, and listen on loopback
worldaakit serve --model wan2.2-ti2v-5b --port 8000

# Evaluation machine (e.g., forwarded to localhost:8000 over an SSH tunnel)
worldaakit run --model wan2.2-ti2v-5b --benchmark vbench2 \
  --model-option endpoint_url=http://127.0.0.1:8000
```

In a suite YAML, place it under the model's `options` as well:

```yaml
models:
  - id: wan2.2-ti2v-5b
    options:
      endpoint_url: http://127.0.0.1:8000
```

## Identity and Caching

On connection, the client fetches `/v1/info` from the server and requires both sides to share the **same adapter contract** and **matching result-affecting options** (paths are compared via logical `$WORLDAAKIT_DATA`/`$WORLDAAKIT_MODELS` paths). Otherwise, it refuses to run. Consequently, local and remote runs share the exact same cache identity: results generated locally are reused directly by a remote config, and vice versa. Options such as `endpoint_url`, `api_key_env`, `allow_http`, `request_timeout_seconds`, and `concurrency` are runtime options and do not affect identity.

Server-side model options are provided at launch:

```bash
worldaakit serve --model wan2.2-ti2v-5b --model-option gpus='[0,1,2,3]' --models-root /models
```

Runtime options like GPUs and environments only need to be set on the server, while result-affecting options (such as a non-default `checkpoint`) must be specified identically on both sides.

## Execution and Resume

- Remote models use the same async driver as closed-source APIs: submission intent is persisted beforehand, and accepted jobs continue polling after a client restart without duplicate submission. `concurrency` (default 8) controls in-flight jobs, while the server batches queued jobs for the model (`--batch-size`, default 8).
- The server deduplicates jobs by content: resubmitting an identical request returns the original job. Job records persist under `<output-dir>/.state/serve/` on the server. After a restart, completed jobs return immediately and unfinished ones resume.
- Input and output files are uploaded, downloaded, and verified by SHA-256. Downloaded artifacts are stored in the run directory so it stays just as self-contained as a local run.
- Stateful step-by-step models use synchronous `/v1/reset` and `/v1/invoke`, and one server instance serves one session at a time.

## Security

- By default, the server listens only on `127.0.0.1`. Binding to any other address requires `--api-key-env NAME` pointing to an environment variable holding the bearer token, and clients set the `api_key_env` model option to the same variable name.
- The server does not terminate TLS. Use an SSH tunnel or reverse proxy across machines. By default, clients only allow HTTPS or loopback addresses and require `allow_http: true` explicitly for plaintext HTTP elsewhere.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /v1/health` | Health check |
| `GET /v1/info` | Adapter contract and identity (`id`, non-runtime options) |
| `PUT /v1/files/{sha256}`, `GET`, `HEAD` | Content-addressed file storage |
| `POST /v1/jobs`, `GET /v1/jobs/{id}` | Submit and poll jobs |
| `POST /v1/reset`, `POST /v1/invoke` | Session reset and synchronous invocation for stateful endpoints |
| `POST /v1/sampling_state` | Snapshot or restore model sampling state (`{"restore": state or null}` → `{"state": ...}`) |

## Robotics Policies

`pi05` selects its policy backend by protocol. Specify `--protocol` on the server and connect from the evaluation side via `endpoint_url`: the official harness process talks to the evaluation-side model handle over `Model.serve()`'s local channel, and the handle forwards calls to the remote server with zero changes to harness code.

```bash
# Policy machine: serve the pi0.5 LIBERO policy on GPU 0
worldaakit serve --model pi05 --protocol robot.libero.osc_pose --model-option gpus=0 --model-option checkpoint=/models/pi05_libero \
  --host 0.0.0.0 --api-key-env WORLDAAKIT_SERVE_TOKEN

# Simulation machine
worldaakit suite run --config examples/libero/pi05_libero_unified.yaml   # add endpoint_url and api_key_env under model options
```

Policies with their own native servers (official SDKs, HTTP, or WebSocket servers) are started and connected by the model adapter in `start`, invoked in `predict`, and shut down in `close`. To `worldaakit serve` and official harnesses, they remain standard unified-call models.
