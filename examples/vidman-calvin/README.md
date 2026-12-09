# VidMan / CALVIN Examples (`vidman-calvin`)

`vidman-calvin` runs the pinned 1,000-chain CALVIN ABC→D closed-loop evaluation. For protocol specification, action space, and environment installation, see the [VidMan / CALVIN Handbook](../../docs/en/benchmarks/vidman-calvin.md) ([中文手册](../../docs/zh/benchmarks/vidman-calvin.md)).

## 1. Policy Adapter (`robot.calvin.rel_eef`)

From the repository root (Python 3.10+ for both control and simulation environments):

```bash
python -m pip install -e .
export CALVIN_PYTHON=/absolute/path/to/calvin/python
"$CALVIN_PYTHON" -m pip install -e .

export CALVIN_MODEL=your-registered-policy-id
export CALVIN_OUTPUT_ROOT="$PWD/outputs/vidman-calvin"
```

Replace `your-calvin-policy` in [vidman_calvin.yaml](vidman_calvin.yaml) with your registered model ID (see [Adding a Model](../../docs/en/adding-a-model.md)), then run:

```bash
worldaakit suite plan   --config examples/vidman-calvin/vidman_calvin.yaml --test
worldaakit suite setup  --config examples/vidman-calvin/vidman_calvin.yaml --test
worldaakit suite doctor --config examples/vidman-calvin/vidman_calvin.yaml --test
worldaakit suite run    --config examples/vidman-calvin/vidman_calvin.yaml --test --preflight
```

Remove `--test` (or `limit`) and keep `max_steps: 360` for the full 1,000-chain run (`success_rate_1`–`success_rate_5` and `average_length`).

## 2. Feedback VLM Controller (`vidman-calvin-feedback`)

[feedback.yaml](feedback.yaml) runs the closed-loop Responses API controller on task chains 0–4 (up to 60 model calls and 360 simulation steps per subtask):

```bash
export CALVIN_MODEL=calvin-feedback-responses
export CALVIN_API_URL=https://your-api-host/v1
export CALVIN_SERVED_MODEL=your-served-model-id
export CALVIN_API_KEY=your-api-key
export CALVIN_OUTPUT_ROOT="$PWD/outputs/calvin-feedback"

CONFIG=examples/vidman-calvin/feedback.yaml
worldaakit suite plan   --config "$CONFIG"
worldaakit suite setup  --config "$CONFIG"
worldaakit suite doctor --config "$CONFIG"
worldaakit suite run    --config "$CONFIG" --preflight
```

Remove `limit: 5` to run all 1,000 chains.
