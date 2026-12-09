# Choosing Models and Benchmarks

## Integration Guides

For datasets, environments, checkpoints, and runnable examples, see the [Benchmark Guides](benchmarks/README.md). Each benchmark has its own page, with variants documented alongside it.

## Choosing by Track

First identify what is ultimately being scored, then inspect the model endpoint. **WorldAA** pairs four **task categories (T1–T4)**—which partition benchmarks by primary objective and I/O form—with eight **capability dimensions (C1–C8)** spanning visual quality, setting & control adherence, world state representation, temporal dynamics, physical reasoning & plausibility, causal & counterfactual reasoning, world state consistency, and goal achievement & downstream utility. For the complete catalog, per-benchmark data preparation, and run commands, see the [Benchmark Guides](benchmarks/README.md#browse-by-track).

![WorldAA task-and-capability taxonomy across T1–T4, C1–C8, and five model paradigms](../../assets/worldaa-taxonomy.png)

| WorldAA Task Category | Example Pairing |
|---|---|
| T1 World Understanding | PhysBench uses a visual question-answering model to reason over existing observations. |
| T2 World Generation & Prediction | PhyGround predicts future frames from an initial image and description to evaluate physical laws. WorldModelBench provides separate T2V and I2V protocols. |
| T3 Interactive World Response | RBench specifies robot manipulation instructions and WBench provides multi-turn control commands, both evaluating the generated scene response. World-in-World evaluates action consequences predicted by a model across four closed-loop tasks (recognition, QA, navigation, and manipulation), listed together as a single T3 benchmark. |
| T4 Action, Planning & Utility | RoboDojo, RoboTwin 2.0, and LIBERO score closed-loop execution success rates of embodied policies and tool-calling agents. |

For example, "a ball rolling down a ramp" can describe a T2 video generation prompt. Given the current scene and the instruction "push the cup to the right," evaluating the cup's visual response falls under T3. If the model must choose actions and physically push the cup to the target location, scoring execution success falls under T4.

For endpoints, versions, and default paths, see the [Built-in Catalog](catalog.md). Below is a summary of configurations grouped by model interface.

## Generative Benchmarks

| Benchmark | Input and Output | Scoring Dependencies | Starter Config |
|---|---|---|---|
| `worldmodelbench-t2v` / `-i2v` | Text / Initial frame + Text → Video | VILA-EWM judge | [worldmodelbench.yaml](../../examples/worldmodelbench/worldmodelbench_wan2.2-5b.yaml) |
| `phyground` | Initial frame + Text → Video | PhyJudge-9B judge | [phyground.yaml](../../examples/phyground/phyground_wan2.2-5b.yaml) |
| `physics-iq-verified` / `-original` | Initial frame + Text → Video | Official GT, masks, FFmpeg (no judge GPU required) | [Verified](../../examples/physics-iq-verified/physics-iq-verified.yaml) |
| `vbench2` | Text → Video | Official scoring models and detectors across 18 dimensions | [vbench2.yaml](../../examples/vbench2/vbench2_wan2.2-5b.yaml) |
| `rbench-i2v` | Initial frame + Manipulation text → Video | This integration handles generation and official export | [rbench-generation.yaml](../../examples/rbench/rbench-generation.yaml) |

For full sample counts, default judges, groupings, and units, see [Image & Video Generation](generation.md). The two Physics-IQ versions are reported separately.
VBench2 uses different sampling rules for standard dimensions vs. Diversity, so reports should state the actual number of generations per prompt. See the [VBench 2.0 Guide](benchmarks/vbench2.md).
Official RBench scoring is run through a separate scoring entry point. See its dedicated guide.

## Visual Understanding and Agents

Visual understanding and QA benchmarks such as `physbench` use the unified `chat` protocol: local VLMs use their respective adapters, and `openai-chat` connects to OpenAI-compatible services for benchmarks matching its declared protocol flags. See [Visual Understanding & QA](understanding.md) and the [PhysBench Guide](benchmarks/physbench.md) for compatible pairings and data preparation.

`robodojo-roboprobe` fixes the agent scaffold and compares chat model behavior under that scaffold. The agent system, tools, and budgets affect results and should be recorded alongside the model.

## Embodied Policies

LIBERO, RoboTwin, and RoboDojo use distinct observation and control conventions. Start with the [Robotics & Embodied Policies](robotics.md) pairing table, then check the port constraints of the specific model and benchmark. Verify action spaces, coordinate frames, rotation representations, gripper conventions, normalization, action chunking, and execution frequency.

Never pad dimensions, truncate actions, or guess units to force incompatible models to pair. Training-specific preprocessing belongs on the model side, while environment command translation belongs on the benchmark side.
Official protocol requirements—such as seeds, settle steps, task coverage, and replanning intervals—are documented in each dedicated guide.

## Pre-Run Verification

```bash
worldaakit catalog show --model MODEL_ID
worldaakit catalog show --benchmark BENCHMARK_ID
worldaakit plan --model MODEL_ID --benchmark BENCHMARK_ID
```

Replace `MODEL_ID` and `BENCHMARK_ID` with actual IDs from the catalog. Once configured for a real run, execute the corresponding `doctor` command.
See each benchmark's dedicated guide for hardware, environment, and official protocol details.
