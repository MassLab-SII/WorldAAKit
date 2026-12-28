# Robotics and Embodied Evaluation

Robotics benchmarks preserve their official simulation harnesses: task batching, resets, success criteria, and score aggregation come from pinned upstream code, while WorldAAKit manages execution stages, model sessions, timeouts, retries, caching, resume, and import auditing.

## How Policies Connect to Harnesses

A policy and a benchmark share a single contract named after the environment. The model adapter converts native actions into environment commands, while the benchmark collects observations, executes actions, and computes scores. Before each task attempt, the model resets according to the contract. Native simulation processes can call policies running in isolated environments over a local channel via `Model.serve()`.

| Benchmark | Protocol | Model or Execution Mode |
|---|---|---|
| `libero` | `robot.libero.osc_pose`, `robot.libero.osc_pose_joints`, `chat` | OSC policies (π0.5, OpenWAM, VPP2, InternW0-Δ, Cosmos 3) or multi-image `chat` VLMs via the built-in measured-feedback scaffold |
| `robodojo` | `robot.robodojo.joint`, `robot.robodojo.eef`, `chat` | π0.5, OpenWAM, or tool-calling multimodal models scored on the same task success rate |
| `robotwin2` | `robot.robotwin.joint`, `robot.robotwin.eef` | π0.5 outputs 14-DoF joint commands, while OpenWAM outputs 16-DoF bimanual end-effector commands |
| `vidman-calvin` | `robot.calvin.rel_eef` | CALVIN relative end-effector actions |

Harness entry points live in `benchmarks/` (`libero.py`, `robotwin2.py`, `robodojo.py`), with clients, task manifests, and patches under `benchmarks/_backends/<name>/`. Policy entry points live in `models/` (`pi05.py`, `openwam.py`, `cosmos3_policy.py`, …), with inference code and servers under `models/_backends/<name>/`. Neither side imports the other. `worldaakit new model|benchmark <id> --harness` scaffolds a pair referencing the same named protocol.

## Running Evaluations

For a first run, prepare data and checkpoints following [Minimal Runnable Examples](#minimal-runnable-examples) below.
Full configuration templates live in [LIBERO](../../examples/libero/), [RoboTwin 2.0](../../examples/robotwin2/), and [RoboDojo](../../examples/robodojo/). After filling in checkpoints, assets, and runtime environments:

```bash
worldaakit suite plan   --config my-libero.yaml
worldaakit suite setup  --config my-libero.yaml      # Fetch pinned sources & patches, check envs, write lock
worldaakit suite doctor --config my-libero.yaml
worldaakit suite run    --config my-libero.yaml
```

LIBERO, RoboTwin 2.0, and RoboDojo take the first `limit` task batches in `tasks` order (official order by default). The `--test` flag caps the run at eight batches and respects smaller limits. Set `episodes` to control the number of episodes per batch.

For a LIBERO trial run, set `tasks: [libero_spatial/0]` and `episodes: 1` to run one episode of the first task. Task IDs use `<suite>/<0-based-index>`.

- Pinned sources are declared in `Runtime.sources` by each consuming plugin (URL, full commit SHA, submodules, and patches, which live alongside the plugin under `_backends/<name>/patches/` and are summarized in the [Built-in Catalog](catalog.md)). When both sides need the same repository, each declares it independently—different patch sets yield distinct checkouts. `setup` fetches and verifies them, and each run materializes its own source view from cache. Patches cover per-episode logging, exception cleanup, service identity verification, and compatibility fixes. Any change affecting physics behavior bumps the benchmark version while preserving historical results under the prior version. Observations, actions, success determination, and scoring adhere to their respective protocols. Local mirrors can accelerate fetches via `WORLDAAKIT_SOURCE_MIRRORS`, with contents still verified by commit SHA. The default source cache is `~/.cache/worldaakit`.
- Runtime environments use `environment: /envs/x/bin/python` to reference an existing interpreter (or environment directory / conda environment name). When `environment_file` is supplied, `setup` creates missing conda environments. `run` never installs dependencies. See each [Benchmark Handbook](benchmarks/README.md) for simulator and policy setup instructions.
- RoboTwin 2.0 accepts `curobo_overlay` pointing to a standalone cuRobo build directory matching the active PyTorch/CUDA version and GPU architecture (must contain `curobo/` and `build-manifest.json`). `setup` checks import origin so the base environment does not need to be overwritten.
- Datasets and checkpoints default to `$WORLDAAKIT_DATA` and `$WORLDAAKIT_MODELS` (LIBERO assets at `$WORLDAAKIT_DATA/libero-unified`), or can be set explicitly.
- Each task runs as a rollout unit on a lane: benchmark options `gpus` and `per_gpu` expand into GPU-pinned lanes (or specify `lanes: [{gpu: 0}, {gpu: 1}]` directly). Cosmos3 official clients do not support parallel slots.
- The runtime option `start_stagger_seconds` (default `0`) for official harnesses staggers native task launches across lanes in the same process so consecutive launches are separated by at least that many seconds. Waiting time does not count against task deadlines. When multiple lanes release simultaneously (e.g., after sharing a single model load), initializing multiple simulations in the same second can crash the entire node.
- RoboDojo runtime option `simulator_gpu_pool` (e.g., `"0,1,2,3"`): if a simulator on one GPU reports Vulkan `ERROR_DEVICE_LOST`, subsequent tasks scheduled for that GPU in the same process are redirected to the least-loaded healthy GPU in the pool, recording `simulator_gpu.json` in the attempt directory. This changes placement only—never tasks, episodes, seeds, or scoring. If no healthy GPU remains in the pool, tasks stay on the original GPU. Isolated Isaac configs (`isaac_isolation_root`) disable crash reporting so crashes do not stall 15+ minutes writing dumps.
- RoboDojo lane placement: each lane's `gpu` serves as both policy and simulator GPU when `colocate_policy_simulator: true`. When runtime option `simulator_gpu_offset: n` is set, the policy runs on `gpu` and the simulator runs on `gpu + n`. When neither is set, each lane uses its explicit `policy_gpu` and `simulator_gpu`. Model GPUs come from the lane's `model.gpus` (e.g., `"0,1"` for a two-GPU policy). This affects placement only.

## LIBERO Evaluation Profiles

`libero` uses one unified physics stack and evaluation profile, recorded in `metadata.evaluation_profile` of every result:

| Route | Default Seed | Default Settle Steps | Default Replan | Default Horizon | Configurable Options |
|---|---|---|---|---|---|
| `libero` (`robot.libero.osc_pose`, `robot.libero.osc_pose_joints`) | 0 | 5 (separate, zero action) | 5 | 600 | `seed`, `wait_steps`, `max_steps`, `replan_steps`, `episodes`, `tasks` |
| `libero` (`chat`, built-in measured-feedback scaffold) | 0 | 5 (separate, zero action) | — | 600 | `seed`, `wait_steps`, `max_steps`, `episodes`, `tasks`, `feedback_protocol`, `memory`, `max_calls`, `max_tokens`, `reasoning_effort`, `image_history_turns` |

Each task uses the first 50 official initial states, and the full protocol covers 10 tasks per suite across 4 suites for 2,000 episodes (LIBERO-10 subsets use `tasks: ["libero_10/0", ..., "libero_10/9"]`). Success rates are computed per task first, equally averaged within each suite, and averaged across all four suites only when all four suites are present. Both task coverage and episode coverage are reported. `protocol_complete` requires full coverage and canonical defaults, while `configured_complete` reports completion of custom hyperparameter runs.

Key implementation details:

- **OSC Policies (`robot.libero.osc_pose` / `robot.libero.osc_pose_joints`)**: The benchmark provides upright 256 px dual-camera frames, end-effector position and quaternion (`xyzw`), two finger joint positions, and the language instruction (plus 7 arm joint angles for `osc_pose_joints`). Model-specific preprocessing and action conversions stay on the model side (π0.5 pad-resizes and converts quaternions, while OpenWAM and Cosmos 3 convert native rot6d into 7-DoF OSC). For `cosmos3-nano-policy`, generate `binding.json` on CPU inside the model environment via `python -m worldaakit.models._backends.cosmos3_policy.libero.prepare --framework <cosmos-framework> --checkpoint <Hub snapshot> --vae <Wan2.2 VAE> --attention-root <flash-attn-3> --output <new-dir>`.
- **Chat Feedback Route (`chat`)**: Built directly into `libero` for any multi-image interleaved `chat` model (`hf-chat`, `openai-chat`, etc.). The benchmark runs the measured-feedback prompt, `{program, memory}` AST compiler (`A1` or strict `A`), episode-local memory, call budget, and non-learned OSC pose servo. Results record both the model identity and the scaffold configuration.

External OpenAI-compatible services should pass a real image+text generation check before evaluation. A successful `/v1/models` response does not guarantee lazy-compiled GPU kernels will work.
Add the model environment's `bin` directory to `PATH` when launching the server, and record server version, launch flags, and environment variables.
Optional FlashInfer all-reduce in vLLM 0.31.0 requires a working compiler toolchain. If the compiler mismatches CUDA headers, set `VLLM_ALLREDUCE_USE_FLASHINFER=0` in the server process and re-verify multimodal generation and task execution.
This is a model-server deployment setting and is never modified by the benchmark; record any server configuration differences alongside results.

### Unified LIBERO

The [unified entry config](../../examples/libero/libero_unified.yaml) evaluates all seven leaderboard policies sequentially within one suite using the same settings as each individual `<model>_libero_unified.yaml` (40 tasks × 50 episodes). Three entry points share the environment loop, declaring axis-angle chunks (5-step replan), column-6D chunks (16-step replan), and single-step column-6D actions (1-step replan). Model names are never used for dispatch inside the benchmark.
Action translation preserves native axis-angle commands, continuous 0–1 gripper mapping, sign inversion, and native clipping. Preprocessing stays on the model side.

Simulation is pinned to LIBERO `8f1084e3132a39270c3a13ebe37270a43ece2a01`, Python 3.10, robosuite 1.4.0, MuJoCo 2.3.7, NumPy 1.22.4, Torch 2.5.1, and SciPy 1.10.1, verified at startup. Each episode rebuilds the environment, executes 5 all-zero settle steps, and then up to 600 policy steps. Environment RNG is isolated from the policy, and only native success criteria are used.

Four runtime assets—`assets_manifest`, `runtime_freeze`, `egl_manifest`, and `libero_config`—are generated on CPU. First copy the GLVND userspace libraries into a dedicated directory (Ubuntu `libegl1`, `libglvnd0`, `libopengl0`, excluding NVIDIA driver libraries), then run the generator:

```bash
mkdir -p /runtime-assets/egl/lib && cd /runtime-assets/egl/lib
cp -P /usr/lib/x86_64-linux-gnu/lib{EGL.so.1,GLdispatch.so.0,OpenGL.so.0}* .
ln -s libEGL.so.1 libEGL.so && ln -s libGLdispatch.so.0 libGLdispatch.so && ln -s libOpenGL.so.0 libOpenGL.so
cd -
python -m worldaakit.benchmarks._backends.libero.prepare_unified --libero-root /datasets/LIBERO \
  --environment /envs/libero-unified/bin/python --egl-dir /runtime-assets/egl/lib --out /runtime-assets/libero-unified
```

The generator runs the benchmark's own runtime checks inside the simulation environment, writes `libero-assets.json`, `simulator-freeze.json`, `egl-manifest.json`, and `libero-config/config.yaml` into a new directory, and prints the four option values.
Generated files contain no timestamps, so identical inputs yield byte-identical files and stable result identities. The benchmark validates them with the exact same code.
The asset manifest records per-file SHA-256 digests and `stable_hash` under `libero_root/libero/libero/assets`, verified across the full tree on the first task. The freeze manifest lists all installed distributions visible without user site-packages, and the EGL manifest records every library and its hash in the directory.
Models must supply verified content identities: π0.5 and OpenWAM checkpoints require complete download receipts, and Cosmos3 uses verified bindings.

Every episode executes in an isolated, import-audited subprocess, sealing native results, traces, and provenance only after clean exit.
Resume reuses only contiguous verified prefixes and restores policy RNG via the public `sampling_state` interface: π0.5 uses native JAX keys, while fixed-per-query-seed policies preserve their own semantics. Exceptions propagate as errors—never converted to zero scores and never silently retried.
Results record the environment comparison key, action interface, and full profile.

### Self-Trained Cosmos3 Edge / Super

`cosmos3-edge-policy` and `cosmos3-super-policy` (release bindings `cosmos3-edge-selftrained-liberoall-iter5000-ema` and `cosmos3-super-selftrained-liberoall-iter5000-ema`) use their respective `net_ema` weights supervised-fine-tuned on LIBERO-all to `iter_000005000`.
These weights have not been published to the Hub. Running them requires the original training artifacts and verified bindings—base weights or community checkpoints cannot be substituted. The model consumes observations and outputs actions only, while horizons and success determination belong to the selected benchmark.

Beyond standard Cosmos3 assets, the binding must include training exit records, a checkpoint receipt (iteration 5000, weights `net_ema`), manifests for auxiliary assets such as tokenizers, and a framework source manifest pinned to `f44bc4775e748a7c61abc1c4a919c9449d1e5985`.
Startup verifies files, hashes, training exit code, and model configuration, and `framework_source` must point to the exact same checkout as the binding.
Edge loads in a single process with tensor-by-tensor EMA verification. Super's binding must record the verified `buffered-parallel-ema-read-v1` loader and two-process layout (DP shard 2, CP 2, DP replicate 1, CFG 1) without altering sampling or seeds.

Super launches two processes via the framework's `torchrun` model session, with every rank executing the same port request. The loader returns full EMA value verification records. Each rank preserves its raw record, and the aggregated record enters model identity while load timing is stored separately so it does not affect resume identity.

See [cosmos3_edge_selftrained_libero_unified.yaml](../../examples/libero/cosmos3_edge_selftrained_libero_unified.yaml) and [cosmos3_super_selftrained_libero_unified.yaml](../../examples/libero/cosmos3_super_selftrained_libero_unified.yaml) for full unified `libero` configurations (`replan_steps: 16`).

## RoboTwin and RoboDojo

| Benchmark | Full Scope | Aggregation |
|---|---|---|
| `robotwin2` | Sealed expert-feasible manifest, 50 × 100 episodes per setting | Per-task SR, then equal-weight mean |
| `robodojo` | 42 logical tasks, 54 execution items, 2,100 episodes | Aggregated per dimension across 5 dimensions, then equal-weight mean (`score` is a percentage and SR is 0–1) |

- **RoboTwin 2.0** runs OpenWAM's RoboTwin client (sealed manifest, per-step RNG domains, per-task step limits). The adapter layer forwards observations over the channel and translates end-effector outputs into RoboTwin's 16-DoF commands (6D rotation to `xyzw` quaternion). Prompt templates and state assembly stay on the model side (OpenWAM uses its training template and EEF20, while π0.5 uses raw instructions and joint vectors). The model resets at the start of each episode. Policies with restorable `policy_rng` (π0.5's `torch_rng_v1`) carry their sampling stream across episodes just like a per-task policy server, restoring via `sampling_state` on resume and retry.
- RoboTwin's `task_config` must be `demo_clean` or `demo_randomized`.
- **RoboDojo** requires Isaac Sim 5.1. After accepting the EULA, explicitly set `accept_isaac_eula: true`. Both profiles share tasks, simulation, recovery, and scoring:
  - **Action policies**: The simulation process runs RoboDojo's evaluation client and the benchmark-installed XPolicyLab deploy loop (line-for-line identical to the official OpenWAM and Pi_05 loops), replacing XPolicyLab's websocket client with the channel client so each `get_action_batch` is a unified call. The model runs the policy package's `Model` in its own session (receiving only its own deploy keys and `arx_x5` embodiment, never RoboDojo task keys). Endpoint constraint `batch` controls per-env vs. batched calls, and when `policy_rng` is restorable, the sampling stream persists across environment resets.
  - **Chat models (`chat`)**: Runs the pinned RoboProbe EEF scaffold (agent, tools, and planner verified byte-for-byte against a manifest) in the simulation process with one native environment, joint track, and double rendering before each sample (RoboDojo `e363e26`). Each completion issues a `CHAT` call to the lane model, and results record both model identity and scaffold identity. Visible reasoning fields are logged only and never enforced as an extra pass gate. Fields a reply lacks are never fabricated, with one exception: a reply with neither `content` nor tool calls (reasoning only) reaches the scaffold as an empty assistant message so its bounded repair applies, and the response record keeps the original reply and sets `empty_reply_normalized`. Tool parsing and success remain governed by the native scaffold, and an episode ends as soon as the native task publishes `success`. Provider settings on the model side (such as `chat_template_kwargs` inside `extra_body`, `request_profile`, `max_retries: 0`) are model options.
  Both profiles' `rigidhierarchy1` version removes duplicate `RigidBodyAPI` and `PhysxRigidBodyAPI` schemas from child prims before `RigidObject` creates the outer rigid body so child colliders belong to the outer body. This fix applies only to the single-rigid-body loader and leaves original asset files, collision geometry, transforms, and authored attributes intact. The articulation loader is unchanged.
  When comparing physics hierarchies, specify separate output directories so each set of scores corresponds cleanly to its simulation settings.
  Setting `isaac_isolation_root` gives each worker isolated Kit settings, logs, and shader/compile caches. Optional runtime asset `isaac_extension_cache` points to a pre-downloaded extension directory passed to Kit via `--ext-folder` for isolated simulations. Original extension versions must be preserved (pinned IsaacLab requires URDF importer 2.4.31), and the path must contain no whitespace.
  If GPUs cannot reach remote materials referenced by USD files, set `isaac_asset_mirror` to a JSON manifest: `{"files": {"relative/file.mdl": {"url": "https://original/asset.mdl", "sha256": "..."}}}`. Files are stored relative to the manifest directory and must include referenced textures. Byte hashes are verified at startup and redirected via [Omniverse URL aliases](https://docs.omniverse.nvidia.com/kit/docs/client_library/latest/docs/python.html#omni.client.set_alias) without altering USD files or material contents.
  `vulkan_compat` (see `scripts/isaac51-rtx-compat/`) affects the simulation process only.
  Setting `start_episode` slices each execution item into a round covering native layouts `[start_episode, start_episode + episodes)` with identical layout indices, layout files, ordering, and evaluation seeds as the full task. Slices past a task's native episode count (25/50) are truncated, and tasks with no remaining layouts are omitted from that round. For example, with `episodes: 10` and starts `0/10/20/…`, explicitly set `start_episode: 0` on the first round as well. Leaving it unset preserves full-task definitions, result identities, and caches.
  Before each native run, a per-run resume manifest is written (no completed episodes yet, out-of-range layouts marked abandoned) so native `SeedManager` queues only in-range layouts without modifying native source code. Whereas a full-task run substitutes spare layouts for natively excluded layouts (unstable, invalid, or PhysX-abandoned), a sliced round never pulls out-of-range layouts: excluded layouts have no result, are recorded in `native_excluded_layouts`, and print a summary line. Results accept only unique in-range layouts, and abnormal episodes are recorded individually as marked failures (`episode_id` `<task>/layout-<n>`) for each missing in-range layout.
  Sliced rounds do not support `batch_cache_dir` or `cuda700_failure_policy: score`. When merging rounds, concatenate `native/episode_results.jsonl` keyed by `(task, layout_id)` and re-aggregate by dimension. Duplicate layouts are rejected.

RoboProbe chat servers must also support `tools` and `tool_choice: auto`. A healthy `/v1/models` endpoint or text-only completion does not verify tool calling.
RoboProbe's `imitate_sorting_sequence` attaches observed demonstration frames to the initial planning request, which can reach 75 images in a single prompt.
Server capacity must accommodate demonstration frames, current views, and retained history images—for example, setting vLLM `--limit-mm-per-prompt '{"image":128,"video":0}'` and validating with a full-size request—without dropping demonstration frames or altering benchmark inputs by model name.
Select the tool-call parser matching the deployed checkpoint. For instance, the [official Qwen3.5 deployment guide](https://huggingface.co/Qwen/Qwen3.5-27B#vllm) requires vLLM flags `--enable-auto-tool-choice --tool-call-parser qwen3_coder` along with `--reasoning-parser qwen3`.
Before running simulation, send a standalone request containing images and tool definitions to confirm structured `tool_calls` are returned. Readiness probes are excluded from scoring.
Probes must also match actual sampling settings: succeeding at `temperature: 0` does not validate stochastic sampling kernels. Record the server's sampling backend, preserve original request parameters when adjusting backends, and do not claim bitwise output equivalence across implementations.
Context capacity must hold multi-turn history, image tokens, and the full output budget combined. Short-request probes do not validate long dialogues.
If deployment limits fall below the checkpoint's native context window, raise server capacity and replay failed requests rather than truncating benchmark history or shrinking output budgets.
All of these are model-server deployment settings—never benchmark options, and never gated on model names.

### Cosmos 3 Action Policies

`cosmos3-edge-policy`, `cosmos3-nano-policy`, and `cosmos3-super-policy` each represent one architecture implementing `robot.robodojo.joint` and `robot.robotwin.joint` on standard `robodojo` (joint track) and `robotwin2`, selecting backends according to the bound protocol:

| Model | RoboDojo | RoboTwin |
|---|---|---|
| Edge | FluxVLA, deterministic algorithms enabled, `torch_rng_v1` | `cosmos-framework` single-GPU, domain 11, `numpy_pcg64_v1` |
| Nano | FluxVLA (published FluxVLAEngine run dir or self-trained binding), `torch_rng_v1` | FluxVLA, embodiment 21, `torch_rng_v1` |
| Super | `cosmos-framework` 2-GPU FSDP, domain 31, `numpy_pcg64_v1` | `cosmos-framework` 2-GPU FSDP, domain 21, `numpy_pcg64_v1` |

On RoboDojo, each call returns a 32-step absolute joint action chunk per active environment (XPolicyLab joint layout, no clipping, no gripper flip). On RoboTwin, each call executes one step from a 32-step action chunk, discarding remaining steps on instruction change or episode reset, while carrying the sampling stream across episodes.
Checkpoints, configs, and normalization stats are options: FluxVLA takes `checkpoint`, `binding`, and `statistics`, while `cosmos-framework` takes `checkpoint` (distributed checkpoint directory), `binding` (`native-config.yaml` and `normalization.json`), `tokenizer`, and optional `checksums` for per-shard verification of 2-GPU BF16 weights. Sources are fetched at pinned revisions by `setup`: FluxVLA `cd9206a` with one patch (three registries import optional FlashAttention/custom-kernel policies only when installed), and `cosmos-framework` `f44bc47` unmodified. Use `flux_source` and `framework_source` to override them to local source trees.

#### Binding Contents on RoboDojo and RoboTwin

`binding` is a directory. These files come from the run that produced the checkpoint; this repository only reads them. (For LIBERO the binding is a prepared `binding.json`, see [Self-Trained Cosmos3 Edge / Super](#self-trained-cosmos3-edge-super).)

| Model and benchmark | Backend | `checkpoint` | `binding` | Other options |
|---|---|---|---|---|
| Edge and Nano on RoboDojo | FluxVLA | A state-dict file (`model.pt` or `.safetensors`), loaded strictly: every tensor comes from it | A released FluxVLA run directory, or a directory with `model-config.json` and `eval-config.json` | `statistics`: `dataset_statistics.json`, by default the run directory's, otherwise the one beside the checkpoint |
| Nano on RoboTwin | FluxVLA | A FluxVLA training checkpoint (`training.pt`); only its `model` entry is read | `model-config.json`, `dataset-config.json`, `normalization.json` | none |
| Edge on RoboTwin; Super on RoboTwin and RoboDojo | cosmos-framework | The distributed checkpoint directory | `native-config.yaml`, `normalization.json` | `tokenizer` (required), `checksums` (optional), `domain_id` |

- **Released FluxVLA run directory.** It needs no other file: the framework reads its `config.json` (the `inference_model` and `eval` sections, which must describe a 32-step, 14-D release) and its `tokenizer/`. The public `limxdynamics/FluxVLAEngine` Nano run used by [cosmos3_nano_robodojo_fluxvla.yaml](../../examples/robodojo/cosmos3_nano_robodojo_fluxvla.yaml) is one.
- **`model-config.json` and `eval-config.json`.** The inference model config and the `eval` section (`dataset.transforms` and `denormalize_action`) of the training run's `config.json`. Pretrained paths in the model config are ignored, so no base model is needed. Nothing rewrites the tokenizer transform here, so its `model_path` must already point at your tokenizer directory.
- **`dataset-config.json`.** The RoboTwin training dataset config. Only its `ProcessCosmos3Prompt` and `NormalizeStatesAndActions` transforms are read, and caption dropout is forced to 0.
- **`normalization.json`.** For RoboTwin the key `robotwin_all` holds the joint state and action statistics. For RoboDojo on cosmos-framework the key `robodojo_arx_x5` holds `action`, the quantile statistics.
- **`native-config.yaml`.** The cosmos-framework config the checkpoint was trained with, used as the inference config. EMA weights are not swapped in at load time, so export the weights you want evaluated into the checkpoint.
- **`tokenizer`.** The tokenizer directory the model was trained with.
- **`checksums`.** An optional integrity check of the two-GPU BF16 load, as JSON `{"checksums": {"net.<parameter>": {"rank_chunks": [[a, b], ...], "full": [a, b]}}}`. For each shard, `a` is the sum and `b` the position-weighted sum modulo 2^61 − 1 of the 16-bit patterns, with positions taken modulo 1,000,003 and offset by one; see `verify_weights` in `_backends/cosmos3_policy/world2.py`. A mismatch stops the load.

## Evidence and Resume

Each task executes as a stage, storing `manifest.json`, `service.json`, `policy_imports.json`, and `simulator_imports.json` (actual module origins imported by policy and simulator) in `tasks/<task>/<attempt>/`. Normalized outputs live in `native/episode_results.jsonl` and `native/summary.json`, while raw outputs are content-addressed artifacts. Missing or duplicate episodes, mismatched splits, or summary/detail discrepancies fail the task.

When `batch_cache_dir` is disabled on RoboDojo, a clean simulator exit also writes `simulator_exit.json` in the attempt directory recording return code, elapsed time, and stdout/stderr log paths. This receipt proves process exit only—native results are still validated independently, and historical tasks without a receipt are never backfilled.

- Succeeded tasks are reused per cache rules, and completion records for parallel slots are stored independently so retries re-run only unfinished tasks.
- RoboDojo, OpenWAM, and others support episode-level resume: with `episode_cache_dir` set, each completed prefix binds code, model service, protocol, import evidence, and RNG state, skipping only verified complete episodes on resume.
- The `robodojo` chat route cannot restore server sampling state and does not support `batch_cache_dir`. Resume keeps completed tasks and restarts unfinished ones.
- The three resume record types have distinct, non-interchangeable semantics: async API receipts (written before billable calls), per-sample/per-task completion records, and simulation + RNG episode checkpoints.

## Reliability Policy

- Execution failures and legitimate failed episodes are tracked separately. Check `result.json` and `scorecard.json` to confirm completion rather than relying on process or scheduler state alone.
- When a native RoboDojo entry point raises an uncaught exception, the framework saves the import audit and gives cleanup threads 30 seconds to exit. If they are still alive, it writes `simulator_imports.failed-exit.json` preserving the traceback and non-zero exit code. That record is not a valid episode, and how the failure is accounted is governed by [Abnormal Episodes Counted as Failure](#abnormal-episodes-counted-as-failure) below. When Isaac is loaded, the framework also preserves error status inside interpreter exit hooks so native shutdown routines cannot mask an abnormal exit as exit code 0.
- RoboDojo's `cuda700_failure_policy` defaults to `error`. When explicitly set to `score`, after bounded batch recovery is exhausted and the failed command's own log confirms CUDA 700, all verified native results are retained while remaining requested episodes are scored as failures (zero return) and kept in the denominator. Metrics include `cuda700_failed_tasks`, `cuda700_failed_episodes`, and `native_episodes`, and `protocol_complete` remains `false` when native episodes are missing. Only confirmed CUDA illegal address errors use this path, evaluated before the generic mechanism below. Other failures in the same run follow the generic mechanism.
- Upstream RoboDojo simulation can hang or crash on later layouts of `make_toast`, `make_toast_random`, and `store_laptop_and_headphones_random` (RoboDojo issue #10, PR #58), registered in `_backends/robodojo/known_issues.py`: selecting these tasks prints a startup notice and records `known_simulator_defects` in result metadata without altering scoring. `simulator_failure_classes` (currently supporting `vulkan_device_lost`) extends the CUDA 700 accounting model to additional crash classes when explicitly enabled, and `simulator_failure_tasks` scopes it (`known` by default for known-defect tasks, or `all` / an explicit task list). Records use `simulator_crash_as_failure_v1`, metrics report `accounted_failed_*` and `<class>_failed_*`, and completion prints `Simulator crash counted as failure: …`. When both evidences appear, CUDA 700 takes precedence. Enabled crash classes likewise take precedence over the generic mechanism below.
- First-step inference (including JIT/graph compilation) may be significantly slower. These events explain latency without relaxing total deadlines.
- π0.5 on RoboTwin provides isolated Inductor/Triton cache paths per policy process and can exclusively reuse compile caches when safe, without changing checkpoint compile mode, action chunking, preprocessing, or seeds.
- Run a short live evaluation on target nodes before full-scale runs and record actual drivers, runtimes, sources, and assets.

### Abnormal Episodes Counted as Failure

`robotwin2`, `libero` (chat feedback route), and both `robodojo` routes share a unified supervision mechanism (`harness/supervision.py`): every native execution unit reaches a definitive outcome within bounded attempts—either a native result, or an "abnormal" failure record if every attempt fails to yield a result (hang, crash, timeout, or model API surrender). Abnormality is determined strictly by process behavior, never by score. Legitimate failed rollouts are never retried or relabeled. Abnormal episodes count as failures in the denominator and evaluation continues.

| Option (all runtime-scoped, excluded from stage/checkpoint identity) | Default | Meaning |
|---|---|---|
| `abnormal_episodes` | `fail` | `raise` restores legacy behavior: fails the task and refuses to reuse recorded abnormal episodes |
| `abnormal_attempts` | `2` | Failure count before a unit is marked abnormal, accumulated across runs |
| `abnormal_streak_limit` | `3` | Consecutive unconfirmed abnormal episodes within a task that trigger a lane fault |
| `abnormal_warn_ratio` | `0.1` | Appends a reminder at run end if abnormal episode ratio exceeds this threshold, without aborting a run |

| Benchmark | Supervised Unit | After Marking Abnormal |
|---|---|---|
| `robotwin2` | Episode (`rollout_chunk_size: 1`) | Seals a marked failure record and the task continues |
| `libero` (chat feedback route) | Episode (one native command per episode) | Same, with the record omitting unproduced evidence such as step counts |
| `robodojo` (action policies) | Batch (when `batch_cache_dir` is set), otherwise whole task | Native queue cannot skip a batch: task terminates here, preserving verified native prefix and marking remaining episodes as failures |
| `robodojo` (chat) | Whole task (`batch_cache_dir` unsupported) | All episodes in the task are marked as failures |

- Attempt counts are stored in `stall-records/<unit>.jsonl` next to the episode store, so killed jobs resume counting without resetting.
- **Failure kinds**: `simulator_hang`, `simulator_crash`, `simulator_timeout`. `libero` (chat feedback route) and RoboDojo also classify `api_failure` (agent API client gives up, e.g., HTTP 422 `gateway_terminal_error` after gateway retries are exhausted) and `content_rejected` (provider moderation rejection, HTTP 400 `DataInspectionFailed`) when matching signatures appear at the tail of a failed command log, while `robotwin2` emits only the first three.
- **Lane fault protection**: Abnormal episodes are held in memory until the next native result in the same execution confirms the lane is healthy (or the task finishes). Reaching `abnormal_streak_limit` consecutive abnormal episodes not previously confirmed by an earlier run raises `LaneFault` without persisting any of them. Only if the same episodes fail again in a subsequent run are they persisted as failures. `api_failure` is never treated as "confirmed by an earlier run": during a gateway or model outage, every run stops with `LaneFault` instead of turning remaining episodes into zero scores. Because RoboDojo tasks terminate at the abnormal unit with no subsequent native result to wait for, the lane must have already completed a native batch/task in the current run or the unit must have failed in an earlier run. Otherwise, `LaneFault` is raised.
- **Non-episode failures are never counted and always propagate**: task deadline exhaustion (`DeadlineExhausted`), user cancellation, framework validation errors (identity, protocol, or sealed-record mismatch), and GPU memory exhaustion (`ResourcePressure`: `cannot create buffer` or `out of memory` in failure output). When multiple simulations share a GPU, immediately retrying on a saturated card typically fails again, so these failures are neither retried nor counted, leaving the outer runner to restart once VRAM frees up (`robotwin2` does not yet distinguish this class and counts it as `simulator_crash`).
- **Records**: Abnormal episode rows carry `failure_kind`, `accounting_policy: abnormal_episode_as_failure_v1`, and `native_observation: false`. The attempt directory stores `episode-NNN-accounted-failure.json` (or `abnormal-accounted-result.json` for RoboDojo) with kind, attempt count, error text, SHA-256-hashed failure log copy, and prior-run confirmation flag. No trajectories, layouts, or actions are fabricated.
- **Terminal output**: Prints one line on each event (`<task> episode <n>: <kind> (failed attempt i of n allowed)`, `abnormal episode scored as a failure: ...`) and immediately prints one line if a task errors on a lane. At completion, whenever abnormal episodes exist, stderr prints `Abnormal episodes counted as failure: tasks=…, episodes=… (<kind>=<count>…); native episodes=…; abnormal ratio=…` plus a `REMINDER` line if the ratio exceeds `abnormal_warn_ratio`, writes `<run_dir>/abnormal-episodes.json`, adds `native_episodes`, `abnormal_episodes`, and `abnormal_ratio` to metrics, sets `accounting_policy`, `abnormal_episodes`, `scoring_complete`, `protocol_complete: false`, and `claim_level: evaluation_with_accounted_failures` in metadata. When no abnormal episodes occur, results, metrics, and output are identical to prior behavior.
- **Resume and identity**: All four options are runtime-scoped, adapter `version` is unchanged, and episode store, batch cache, and `cases`/rollout stage identities remain unchanged. Previously sealed native episodes remain valid. Sealed abnormal episodes are reused just like native episodes on subsequent runs, whereas runs with `abnormal_episodes: raise` reject results containing abnormal episodes.
- `libero` OSC routes are not yet integrated into this mechanism and retain their strict behavior (execution failure fails the task).

## Remote Policies

Policies can run on a separate GPU host via `worldaakit serve --model <policy>`, with `endpoint_url` set in the model options on the evaluation side.
The harness still connects to `127.0.0.1`, and the import audit records `origin: remote`. See [Remote Model Serving](serving.md#robotics-policies) for details and constraints.

## VidMan / CALVIN

`vidman-calvin` implements the pinned official CALVIN ABC→D five-task chain closed-loop protocol, compatible with policies declaring CALVIN observation and action ports. For configuration, isolated environments, SR1–SR5, average chain length, and public OXE material limitations, see the [VidMan / CALVIN Guide](benchmarks/vidman-calvin.md).

## Minimal Runnable Examples

The three minimal examples below run a single task and single episode with public OpenWAM checkpoints on LIBERO, RoboTwin 2.0, and RoboDojo to verify setup. For the CALVIN Scene D example, see [examples/vidman-calvin/README.md](../../examples/vidman-calvin/README.md).

### Preparing Data and Checkpoints

Install the core package in the repository root, export root paths, and prepare simulation assets per the [Benchmark Guides](benchmarks/README.md):

```bash
python -m pip install -e .
python -m pip install -U huggingface_hub
export WORLDAAKIT_DATA="$(worldaakit paths data)"
export WORLDAAKIT_MODELS="$(worldaakit paths models)"
```

Download the public checkpoints as needed (keep full checkpoint directories including configs, normalization stats, and tokenizers):

```bash
hf download OpenWAM/OpenWAM-Alpha-Sim-LIBERO \
  --revision 110b07e4d5581c81520a77419cbb0e9371df231b \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-LIBERO"
hf download OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full \
  --revision 04b96af53eeeb111c64631f822efcbb82f4b186e \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full"
hf download OpenWAM/OpenWAM-Alpha-Sim-RoboDojo \
  --revision 2c1302294e3ba8319bbdb2c803b7a27de9292d03 \
  --local-dir "$WORLDAAKIT_MODELS/OpenWAM/OpenWAM-Alpha-Sim-RoboDojo"
```

When using episode-level resume (`episode_cache_dir`), run `python -m worldaakit.harness.download_receipt` once after downloading checkpoints to generate a download receipt (see [LIBERO Download Receipts](benchmarks/libero.md#download-receipts)).

### Isolated Runtime Environments

Install upstream dependencies in each isolated environment and run `python -m pip install -e /path/to/WorldAAKit` (or specify absolute interpreter paths via `options.environment` in YAML):

| Example | Model Environment | Benchmark Environment |
|---|---|---|
| LIBERO | `worldaakit-openwam` ([OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/tree/1204dde1b9e9c232131fc99a3f2c6b78330e7f64#installation)) | `worldaakit-libero-unified` ([LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01), MuJoCo, robosuite, EGL) |
| RoboTwin | `worldaakit-openwam` (same as above) | `worldaakit-robotwin2` ([RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4), SAPIEN, CuRobo) |
| RoboDojo | `worldaakit-openwam-robodojo` ([XPolicyLab](https://github.com/XPolicyLab/XPolicyLab/tree/4a9e3afd73b86a48c5db076f5cf9dbfbef1a180e) `policy/OpenWAM`) | `worldaakit-robodojo` ([RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921), Isaac Sim 5.1, IsaacLab, CuRobo) |

Pinned package lists for these and the other robotics environments are in [`environments/robotics`](../../environments/robotics/README.md).

### Running the Minimal Examples

```bash
bash examples/libero/run_libero_openwam.sh plan
bash examples/libero/run_libero_openwam.sh setup
bash examples/libero/run_libero_openwam.sh doctor
bash examples/libero/run_libero_openwam.sh run
# For RoboTwin and RoboDojo, use examples/robotwin2/run_robotwin_openwam.sh and examples/robodojo/run_robodojo_openwam.sh
```

For full reproduction configurations, see each benchmark guide: [LIBERO](benchmarks/libero.md#configurations), [RoboTwin 2.0](benchmarks/robotwin2.md#reproducing-reported-scores), and [RoboDojo](benchmarks/robodojo.md#reproducing-reported-scores).
