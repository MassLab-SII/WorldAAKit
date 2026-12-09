# World-in-World Examples

World-in-World evaluates generative world models on four embodied tasks: **AR** (Active Recognition), **A-EQA** (Active Embodied QA), **IGNav** (Image-Goal Navigation), and **Manipulation**. For full dataset layout, environment setup, and option tables, see the [World-in-World Handbook](../../docs/en/benchmarks/world-in-world.md) ([中文手册](../../docs/zh/benchmarks/world-in-world.md)).

Model weights, Habitat/RLBench simulation environments, and external planner/detector/judge services must be prepared ahead of time; the example scripts do not download weights or launch external services.

## Common Environment Variables

Run all commands from the repository root. Prepare `WIW_DATA_ROOT` according to the [data layout guide](../../docs/en/benchmarks/world-in-world.md#wiw-data-layout) and export the variables matching your deployment:

```bash
export WIW_DATA_ROOT=/absolute/path/to/world-in-world/data
export WIW_COSMOS_CHECKPOINT=/absolute/path/to/Cosmos3-Super-Image2Video
export WIW_COSMOS_ENV=worldaakit-cosmos3
export WIW_HABITAT_ENV=worldaakit-world-in-world
export WIW_HABITAT_SOURCE_ROOT=/absolute/path/to/habitat-lab
export WIW_MANIP_ENV=worldaakit-world-in-world-manip
export WIW_MANIP_DATA_ROOT=/absolute/path/to/world-in-world-manip/data
export WIW_COPPELIASIM_ROOT=/absolute/path/to/CoppeliaSim
export WIW_MODEL_GPUS=1
export WIW_SIM_GPU=0
export WIW_VLLM_HOST=planner-host:8000
export WIW_SAM2_HOST=sam2-host:6001
export WIW_GROUNDING_SAM2_HOST=grounding-host:6002
export WIW_JUDGE_HOST=judge-host:8000
export WIW_OUTPUT_ROOT=/absolute/path/to/worldaakit-results
```

- `WIW_HABITAT_ENV` and `WIW_MANIP_ENV` point to native Python 3.9 solver environments; WorldAAKit does not need to be installed inside them.
- `WIW_HABITAT_SOURCE_ROOT` points to the Habitat-Lab checkout containing `habitat-lab/` and `habitat-baselines/` (added to the native solver's `PYTHONPATH`).
- Optionally set `WORLDAAKIT_PYTHON` to the control-environment Python executable (defaults to `python`).

## 1. Cosmos 3 Super I2V (AR / IGNav / A-EQA / Manipulation)

`run.sh` defaults to `plan` (no GPU or simulator launched). Inspect each task first, then advance through `setup`, `doctor`, and `run`:

```bash
bash examples/world-in-world/run.sh ar plan
bash examples/world-in-world/run.sh ignav plan
bash examples/world-in-world/run.sh aeqa plan
bash examples/world-in-world/run.sh manipulation plan

# Once environments, data, and external services are ready:
bash examples/world-in-world/run.sh ar setup
bash examples/world-in-world/run.sh ar doctor
bash examples/world-in-world/run.sh ar run
```

- The wrapper passes `--test` (4-episode subset per task; outputs are marked as diagnostic subsets, not full-split leaderboard scores). Remove `limit` / `--test` for full evaluation.
- A-EQA configs default to a local vLLM judge (`evaluator_service: vllm`); to use OpenAI GPT-4o scoring, configure `evaluator_service`, `evaluator_model`, and `evaluator_api_key_env`.
- Manipulation uses text-conditioned `vlm-igenex` (`PROMPT_CONDITIONED_PROXY`).

## 2. Matrix-Game 3.5 (AR / IGNav / A-EQA)

`matrix-{ar,ignav,aeqa}.yaml` pair `matrix-game-3.5-base` with `matrix-world-in-world-{ar,ignav,aeqa}` over the `generation.camera_to_video` protocol (85-frame camera conditioning, 25 steps, CFG 5.0, seed 3407):

```bash
export WIW_MATRIX_RUNTIME=/absolute/path/to/Matrix-Game-3.5/source
export WIW_MATRIX_CHECKPOINT=/absolute/path/to/first-person.safetensors
export WIW_MATRIX_WAN_DIR=/absolute/path/to/Wan2.2-TI2V-5B
export WIW_MATRIX_DA3_DIR=/absolute/path/to/DA3NESTED-GIANT-LARGE-1.1
export WIW_MATRIX_ENV=/absolute/path/to/matrix-python-environment

bash examples/world-in-world/matrix-run.sh ar plan
bash examples/world-in-world/matrix-run.sh ar setup
bash examples/world-in-world/matrix-run.sh ar doctor
bash examples/world-in-world/matrix-run.sh ar run
```

Replace `ar` with `ignav` or `aeqa` for the other tasks.

## 3. Wan2.2 TI2V-5B Official Backend (AR / IGNav / A-EQA)

`wan-{ar,ignav,aeqa}.yaml` bind `wan2.2-ti2v-5b-official/i2v` (81 frames, 832×480, 10 steps, guidance 6, shift 5, seed 42):

```bash
export WIW_WAN_CHECKPOINT=/absolute/path/to/Wan2.2-TI2V-5B
export WIW_WAN_ENV=/absolute/path/to/wan-python-environment

bash examples/world-in-world/wan-run.sh ar plan
bash examples/world-in-world/wan-run.sh ar setup
bash examples/world-in-world/wan-run.sh ar doctor
bash examples/world-in-world/wan-run.sh ar run
```

## 4. Wan2.2-I2V-A14B Single-Episode Smoke Configs

`wan-a14b-{ar,ignav,aeqa}-smoke.yaml` and `wan-a14b-manipulation.yaml` run 1 episode per task strictly to verify end-to-end pipeline wiring (`model adapter → bridge → official solver → official evaluator`):

```bash
export WIW_WAN_A14B_CHECKPOINT=/absolute/path/to/Wan2.2-I2V-A14B
export WIW_WAN_A14B_ENV=/absolute/path/to/wan-python-environment
export WIW_MODEL_GPUS_A14B=0,1,2,3
export WIW_SIM_GPU=4

bash examples/world-in-world/smoke-run.sh ar plan
bash examples/world-in-world/smoke-run.sh ar setup
bash examples/world-in-world/smoke-run.sh ar doctor
bash examples/world-in-world/smoke-run.sh ar run
```

## Checking Outputs

Inspect `$WIW_OUTPUT_ROOT/<run-name>/`:
- `plan.json`, `result.json`, `scorecard.json`, `events.jsonl`, `stages/`, and `evidence/`
- `world-in-world/` for generated videos, native episode traces, and `calls.jsonl`
