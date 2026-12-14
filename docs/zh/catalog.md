# 内置模型与 Benchmark

由 `worldaakit catalog docs` 生成，请勿手改。`worldaakit catalog show --model/--benchmark ID` 显示单个模型或 benchmark 的说明与默认路径。

## 模型

| ID | 名称 | 实现的契约 |
|---|---|---|
| `calvin-feedback-responses` | CALVIN measured-feedback controller (Responses API) | robot.calvin.feedback |
| `claude-fable-5.2` | Claude Fable 5.2 | chat[frame_labels, image, interleaved, multi_image, usage, video] |
| `cosmos3-edge` | Cosmos3-Edge | chat[frame_labels, image, interleaved, multi_image, video]<br>generation.text_to_image<br>generation.text_to_video<br>generation.image_text_to_video |
| `cosmos3-edge-i2v-official` | Cosmos3 Edge Image2Video (official backend) | generation.image_text_to_video |
| `cosmos3-edge-policy` | Cosmos 3 Edge action policy | robot.libero.osc_pose<br>robot.robodojo.joint<br>robot.robotwin.joint |
| `cosmos3-nano` | Cosmos3-Nano | chat[frame_labels, image, interleaved, multi_image, video]<br>generation.text_to_image<br>generation.text_to_video<br>generation.image_text_to_video |
| `cosmos3-nano-i2v-official` | Cosmos3 Nano Image2Video (official backend) | generation.image_text_to_video |
| `cosmos3-nano-policy` | Cosmos 3 Nano action policy | robot.libero.osc_pose<br>robot.robodojo.joint<br>robot.robotwin.joint |
| `cosmos3-super` | Cosmos3-Super | chat[frame_labels, image, interleaved, multi_image, video]<br>generation.text_to_image<br>generation.text_to_video<br>generation.image_text_to_video |
| `cosmos3-super-i2v-official` | Cosmos3 Super Image2Video (official backend) | generation.image_text_to_video |
| `cosmos3-super-image2video` | Cosmos3-Super-Image2Video | generation.image_text_to_video |
| `cosmos3-super-policy` | Cosmos 3 Super action policy | robot.libero.osc_pose<br>robot.robodojo.joint<br>robot.robotwin.joint |
| `deepseek-v4.1-flash` | DeepSeek V4.1 Flash | chat[frame_labels, image, interleaved, multi_image, usage, video] |
| `gpt-6-astra` | GPT-6 Astra | chat[frame_labels, image, interleaved, multi_image, usage, video] |
| `hf-chat` | Hugging Face Local Chat | chat[frame_labels, image, interleaved, multi_image, video] |
| `hy-embodied-vlm-1.0-a3b` | hy-embodied-vlm-1.0-a3b | chat[frame_labels, image, interleaved, multi_image, video] |
| `internw0-delta` | InternW0-Delta | robot.libero.osc_pose_joints<br>robot.robotwin.joint<br>robot.robodojo.joint |
| `lingbot-world-v2-14b-causal-pretrain` | LingBot-World 2.0 14B Causal Pretrain | generation.image_text_to_video |
| `lingbot-world-v2-causal-fast` | LingBot World 2.0 14B causal-fast | generation.image_text_to_video<br>generation.camera_to_video |
| `matrix-game-3.5-base` | Matrix-Game 3.5 Base (first-person native) | generation.camera_to_video |
| `minimax-h3` | MiniMax-H3 Base | generation.text_to_video<br>generation.image_text_to_video |
| `minimax-h3-fl2va` | MiniMax H3 FL2VA (resident SGLang service) | generation.image_text_to_video |
| `mock` | Mock echo model | demo.echo |
| `muse-video` | Muse Video (compatible gateway) | generation.text_to_video<br>generation.image_text_to_video |
| `openai-chat` | OpenAI-compatible chat completions | chat[image, interleaved, multi_image, multi_turn, tools, usage, video]<br>service.openai_chat_completions |
| `openwam-alpha-libero` | OpenWAM-alpha LIBERO | robot.libero.osc_pose |
| `openwam-alpha-robodojo` | OpenWAM-alpha RoboDojo | robot.robodojo.eef |
| `openwam-alpha-robotwin` | OpenWAM-alpha RoboTwin | robot.robotwin.eef |
| `pi05` | π0.5 | robot.libero.osc_pose<br>robot.robotwin.joint<br>robot.robodojo.joint |
| `qwen3.5-9b` | Qwen3.5-9B | chat[frame_labels, image, interleaved, multi_image, video] |
| `qwen3.8-27b` | Qwen3.8-27B | chat[frame_labels, image, interleaved, multi_image, video] |
| `recorded-i2v` | Recorded I2V videos (no generation) | generation.image_text_to_video |
| `seedance2.5` | Doubao Seedance 2.5 | generation.text_to_video<br>generation.image_text_to_video |
| `vpp2` | VPP2 | robot.libero.osc_pose<br>robot.robotwin.joint<br>robot.robodojo.eef |
| `vpp2-stage1-49f` | VPP2 Stage-1 49-frame video prediction | generation.image_text_to_video |
| `wan2.2-i2v-a14b` | Wan2.2-I2V-A14B | generation.image_text_to_video |
| `wan2.2-i2v-a14b-official` | Wan2.2 I2V A14B (official backend) | generation.image_text_to_video |
| `wan2.2-t2v-a14b` | Wan2.2-T2V-A14B | generation.text_to_video |
| `wan2.2-ti2v-5b` | Wan2.2-TI2V-5B | generation.text_to_video<br>generation.image_text_to_video |
| `wan2.2-ti2v-5b-official` | Wan2.2-TI2V-5B (official backend) | generation.text_to_video<br>generation.image_text_to_video |

## Benchmark

同一官网条目可以有多个可运行 ID。分类和协议说明见[运行手册](benchmarks/README.md#按任务查找)。

| 分类 | 官网条目 | ID | 名称 | protocol |
|---|---|---|---|---|
| T1 | CLEVRER | `clevrer` | clevrer | chat[frame_labels, interleaved, video] |
| T1 | CV-Bench | `cv-bench` | cv-bench | chat[image, interleaved] |
| T1 | EmbSpatial-Bench | `embspatial-bench` | embspatial-bench | chat[image, interleaved] |
| T1 | MMSI-Bench | `mmsi-bench` | mmsi-bench | chat[image, interleaved, multi_image] |
| T1 | PIO（S1/S2 视觉定位） | `pio` | pio | chat[image, interleaved] |
| T1 | PhysBench | `physbench` | PhysBench | chat[frame_labels, image, interleaved, multi_image, video] |
| T1 | VLABench | `vlabench-static` | vlabench-static | chat[image, interleaved, multi_image] |
| T1 | VSI-Bench | `vsi-bench` | vsi-bench | chat[frame_labels, interleaved, video] |
| T1 | Video-MME-v2 | `video-mme-v2` | video-mme-v2 | chat[frame_labels, interleaved, video] |
| T2 | PhyGround | `phyground` | PhyGround | generation.image_text_to_video |
| T2 | Physics-IQ（I2V） | `physics-iq-original` | Physics-IQ Original | generation.image_text_to_video |
| T2 | Physics-IQ（I2V） | `physics-iq-verified` | Physics-IQ Verified | generation.image_text_to_video |
| T2 | VBench-2.0 t2v | `vbench2` | VBench2 all 18 dimensions | generation.text_to_video |
| T2 | WorldModelBench | `worldmodelbench-i2v` | WorldModelBench I2V | generation.image_text_to_video |
| T2 | WorldModelBench | `worldmodelbench-t2v` | WorldModelBench T2V | generation.text_to_video |
| T3 | DreamGen Bench | `dreamgenbench` | DreamGen Bench | generation.image_text_to_video |
| T3 | EWMBench | `ewmbench` | EWMBench | generation.image_text_to_video |
| T3 | RBench | `rbench-i2v` | RBench I2V generation | generation.image_text_to_video |
| T3 | RBench | `rbench-motion-local` | RBench official motion metrics | generation.image_text_to_video |
| T3 | RBench | `rbench-qwen-combined` | RBench official scores with penalized embodiment aggregation | generation.image_text_to_video |
| T3 | RBench | `rbench-qwen-local` | RBench official Qwen3-VL scores | generation.image_text_to_video |
| T3 | STEVO-Bench | `stevo-camera` | StEvo-Bench camera-conditioned | generation.camera_to_video |
| T3 | STEVO-Bench | `stevo-i2v` | StEvo-Bench I2V | generation.image_text_to_video |
| T3 | WBench | `wbench` | WBench | generation.image_text_to_video |
| T3 | World-in-World | `cosmos-world-in-world-aeqa` | World-in-World Active Embodied QA | generation.image_text_to_video |
| T3 | World-in-World | `cosmos-world-in-world-ar` | World-in-World Active Recognition | generation.image_text_to_video |
| T3 | World-in-World | `cosmos-world-in-world-ignav` | World-in-World Image-Goal Navigation | generation.image_text_to_video |
| T3 | World-in-World | `cosmos-world-in-world-manipulation` | World-in-World Manipulation (Cosmos3 prompt-conditioned proxy) | generation.image_text_to_video |
| T3 | World-in-World | `matrix-world-in-world-aeqa` | World-in-World A-EQA with Matrix 3.5 camera condition | generation.camera_to_video |
| T3 | World-in-World | `matrix-world-in-world-ar` | World-in-World AR with Matrix 3.5 camera condition | generation.camera_to_video |
| T3 | World-in-World | `matrix-world-in-world-ignav` | World-in-World IGNav with Matrix 3.5 camera condition | generation.camera_to_video |
| T3 | World-in-World | `matrix-world-in-world-manipulation` | World-in-World Manipulation with Matrix Game 3.5 prompt proxy | generation.camera_to_video |
| T3 | World-in-World | `wan-world-in-world-aeqa` | World-in-World Active Embodied QA | generation.image_text_to_video |
| T3 | World-in-World | `wan-world-in-world-ar` | World-in-World Active Recognition | generation.image_text_to_video |
| T3 | World-in-World | `wan-world-in-world-ignav` | World-in-World Image-Goal Navigation | generation.image_text_to_video |
| T3 | World-in-World | `wan-world-in-world-manipulation` | World-in-World Manipulation (Wan2.2 I2V-A14B prompt-conditioned proxy) | generation.image_text_to_video |
| T3 | World-in-World | `world-in-world-aeqa` | World-in-World Active Embodied QA | generation.image_text_to_video |
| T3 | World-in-World | `world-in-world-ar` | World-in-World Active Recognition | generation.image_text_to_video |
| T3 | World-in-World | `world-in-world-ignav` | World-in-World Image-Goal Navigation | generation.image_text_to_video |
| T3 | World-in-World | `world-in-world-manipulation` | World-in-World Robotic Manipulation | generation.image_text_to_video |
| T3 | WorldOlympiad | `worldolympiad` | WorldOlympiad | generation.worldolympiad.chunked_rollout |
| T4 | LIBERO | `libero` | LIBERO | robot.libero.osc_pose<br>robot.libero.osc_pose_joints<br>chat[image, interleaved, multi_image] |
| T4 | RoboDojo / Sim | `robodojo` | RoboDojo simulation | robot.robodojo.joint<br>robot.robodojo.eef<br>chat[image, interleaved, multi_image, multi_turn, tools, usage] |
| T4 | RoboTwin 2.0 | `robotwin2` | RoboTwin 2.0 (sealed native evaluation) | robot.robotwin.joint<br>robot.robotwin.eef |
| T4 | VidMan | `vidman-calvin` | VidMan CALVIN ABC→D (five-task chains) | robot.calvin.rel_eef |
| T4 | VidMan | `vidman-calvin-feedback` | CALVIN ABC→D (measured-feedback controller) | robot.calvin.feedback |
| 框架自检 | — | `mock` | Mock exact match | demo.echo |

## 数据与权重的默认位置

数据根目录使用 `$WORLDAAKIT_DATA`（或 `--data-root`），权重根目录使用 `$WORLDAAKIT_MODELS`（或 `--models-root`）。`$PACKAGE` 表示安装后的 `worldaakit` 包目录，仅用于文档展示。同名选项显式给出时优先。

| adapter | 选项 | 默认路径 |
|---|---|---|
| model `cosmos3-edge` | `checkpoint` | `$WORLDAAKIT_MODELS/nvidia/Cosmos3-Edge` |
| model `cosmos3-nano` | `checkpoint` | `$WORLDAAKIT_MODELS/nvidia/Cosmos3-Nano` |
| model `cosmos3-super` | `checkpoint` | `$WORLDAAKIT_MODELS/nvidia/Cosmos3-Super` |
| model `cosmos3-super-image2video` | `checkpoint` | `$WORLDAAKIT_MODELS/nvidia/Cosmos3-Super-Image2Video` |
| model `minimax-h3` | `checkpoint` | `$WORLDAAKIT_MODELS/MiniMaxAI/MiniMax-H3` |
| model `wan2.2-i2v-a14b` | `checkpoint` | `$WORLDAAKIT_MODELS/Wan-AI/Wan2.2-I2V-A14B-Diffusers` |
| model `wan2.2-t2v-a14b` | `checkpoint` | `$WORLDAAKIT_MODELS/Wan-AI/Wan2.2-T2V-A14B-Diffusers` |
| model `wan2.2-ti2v-5b` | `checkpoint` | `$WORLDAAKIT_MODELS/Wan-AI/Wan2.2-TI2V-5B-Diffusers` |
| model `wan2.2-ti2v-5b-official` | `checkpoint` | `$WORLDAAKIT_MODELS/Wan-AI/Wan2.2-TI2V-5B-Diffusers` |
| benchmark `clevrer` | `data` | `$WORLDAAKIT_DATA/clevrer` |
| benchmark `cosmos-world-in-world-aeqa` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `cosmos-world-in-world-ar` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `cosmos-world-in-world-ignav` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `cv-bench` | `data` | `$WORLDAAKIT_DATA/cv-bench` |
| benchmark `dreamgenbench` | `data` | `$WORLDAAKIT_DATA/eval-175` |
| benchmark `embspatial-bench` | `data` | `$WORLDAAKIT_DATA/embspatial-bench` |
| benchmark `ewmbench` | `data` | `$WORLDAAKIT_DATA/ewmbench/gt_dataset` |
| benchmark `ewmbench` | `dinov2` | `$WORLDAAKIT_MODELS/agibot-world/EWMBench-model/dinov2-EWMBench-v0.1.pth` |
| benchmark `ewmbench` | `clip_vit_b32` | `$WORLDAAKIT_MODELS/openai/ViT-B-32.pt` |
| benchmark `ewmbench` | `clip_vit_b16` | `$WORLDAAKIT_MODELS/openai/clip-vit-base-patch16` |
| benchmark `ewmbench` | `yolo_world` | `$WORLDAAKIT_MODELS/agibot-world/EWMBench-model/yoloworld-EWMBench-v0.1.pt` |
| benchmark `libero` | `libero_root` | `$WORLDAAKIT_DATA/libero-unified` |
| benchmark `matrix-world-in-world-aeqa` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `matrix-world-in-world-ar` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `matrix-world-in-world-ignav` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `mmsi-bench` | `data` | `$WORLDAAKIT_DATA/mmsi-bench` |
| benchmark `phyground` | `data` | `$WORLDAAKIT_DATA/phyground` |
| benchmark `physbench` | `data` | `$WORLDAAKIT_DATA/physbench` |
| benchmark `physics-iq-original` | `data` | `$WORLDAAKIT_DATA/physics-iq/physics-IQ-benchmark` |
| benchmark `physics-iq-verified` | `data` | `$WORLDAAKIT_DATA/physics-iq/physics-IQ-benchmark-verified` |
| benchmark `pio` | `data` | `$WORLDAAKIT_DATA/pio` |
| benchmark `rbench-i2v` | `data` | `$WORLDAAKIT_DATA/rbench` |
| benchmark `rbench-motion-local` | `data` | `$WORLDAAKIT_DATA/rbench` |
| benchmark `rbench-motion-local` | `checkpoints` | `$WORLDAAKIT_MODELS/rbench/checkpoints` |
| benchmark `rbench-qwen-combined` | `data` | `$WORLDAAKIT_DATA/rbench` |
| benchmark `rbench-qwen-combined` | `judge_model` | `$WORLDAAKIT_MODELS/Qwen/Qwen3-VL-235B-A22B-Instruct` |
| benchmark `rbench-qwen-local` | `data` | `$WORLDAAKIT_DATA/rbench` |
| benchmark `rbench-qwen-local` | `judge_model` | `$WORLDAAKIT_MODELS/Qwen/Qwen3-VL-235B-A22B-Instruct` |
| benchmark `robodojo` | `assets` | `$WORLDAAKIT_DATA/robodojo/Assets` |
| benchmark `robotwin2` | `assets` | `$WORLDAAKIT_DATA/robotwin/assets` |
| benchmark `stevo-camera` | `repo` | `$PACKAGE/benchmarks/_backends/stevo/_vendor` |
| benchmark `stevo-camera` | `camera_actions` | `$PACKAGE/benchmarks/_backends/stevo/camera_profiles` |
| benchmark `stevo-camera` | `camera_mapping` | `$PACKAGE/benchmarks/_backends/stevo/camera_profiles/historical.json` |
| benchmark `stevo-i2v` | `repo` | `$PACKAGE/benchmarks/_backends/stevo/_vendor` |
| benchmark `vbench2` | `data` | `$WORLDAAKIT_DATA/vbench2` |
| benchmark `vbench2` | `judge` | `$WORLDAAKIT_MODELS/lmms-lab/LLaVA-Video-7B-Qwen2` |
| benchmark `vbench2` | `vision_tower` | `$WORLDAAKIT_MODELS/google/siglip-so400m-patch14-384` |
| benchmark `vbench2` | `qwen` | `$WORLDAAKIT_MODELS/Qwen/Qwen2.5-7B-Instruct` |
| benchmark `vbench2` | `clip` | `$WORLDAAKIT_MODELS/openai/clip-vit-base-patch32` |
| benchmark `vbench2` | `cotracker_checkpoint` | `$WORLDAAKIT_MODELS/facebook/cotracker/cotracker2.pth` |
| benchmark `vbench2` | `vgg19_checkpoint` | `$WORLDAAKIT_MODELS/VBench2/vgg19-dcbb9e9d.pth` |
| benchmark `vbench2` | `arcface_checkpoint` | `$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models/Human_Identity/resnet18_110.pth` |
| benchmark `vbench2` | `retinaface_checkpoint` | `$WORLDAAKIT_MODELS/VBench2/retinaface/retinaface_resnet50.pth` |
| benchmark `vbench2` | `raft_checkpoint` | `$WORLDAAKIT_MODELS/VBench2/raft_model/models/raft-things.pth` |
| benchmark `vbench2` | `anatomy_data_root` | `$WORLDAAKIT_MODELS/VBench2/YOLO-World/data` |
| benchmark `vbench2` | `yolo_checkpoint` | `$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models/Human_Anatomy/YOLO-World/yolo_world_v2_xl_obj365v1_goldg_cc3mlite_pretrain-5daf1395.pth` |
| benchmark `vbench2` | `anatomy_human_checkpoint` | `$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models/Human_Anatomy/anomaly_detector/human.pth` |
| benchmark `vbench2` | `anatomy_face_checkpoint` | `$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models/Human_Anatomy/anomaly_detector/face.pth` |
| benchmark `vbench2` | `anatomy_hand_checkpoint` | `$WORLDAAKIT_MODELS/Vchitect/VBench-2.0_models/Human_Anatomy/anomaly_detector/hand.pth` |
| benchmark `vbench2` | `instance_adapter` | `$WORLDAAKIT_MODELS/VBench2/instance_anomaly_detector/model` |
| benchmark `vbench2` | `instance_model_root` | `$WORLDAAKIT_MODELS` |
| benchmark `video-mme-v2` | `data` | `$WORLDAAKIT_DATA/video-mme-v2` |
| benchmark `vlabench-static` | `data` | `$WORLDAAKIT_DATA/vlabench-static` |
| benchmark `vsi-bench` | `data` | `$WORLDAAKIT_DATA/vsi-bench` |
| benchmark `wan-world-in-world-aeqa` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `wan-world-in-world-ar` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `wan-world-in-world-ignav` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `wbench` | `data` | `$WORLDAAKIT_DATA/wbench` |
| benchmark `wbench` | `weights` | `$WORLDAAKIT_MODELS/meituan-longcat/WBench-weights` |
| benchmark `world-in-world-aeqa` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `world-in-world-ar` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `world-in-world-ignav` | `data` | `$WORLDAAKIT_DATA/world-in-world` |
| benchmark `worldmodelbench-i2v` | `data` | `$WORLDAAKIT_DATA/worldmodelbench` |
| benchmark `worldmodelbench-t2v` | `data` | `$WORLDAAKIT_DATA/worldmodelbench` |
| benchmark `worldolympiad` | `data` | `$WORLDAAKIT_DATA/worldolympiad/extracted` |
| benchmark `worldolympiad` | `sam3` | `$WORLDAAKIT_MODELS/facebook/sam3` |
| benchmark `worldolympiad` | `da3` | `$WORLDAAKIT_MODELS/depth-anything/DA3NESTED-GIANT-LARGE-1.1` |

## setup 自动拉取的固定源

由声明它的模型或 benchmark 拥有，补丁随插件分发。

| 名称 | 仓库 | revision | 补丁 | 声明者 |
|---|---|---|---|---|
| `calvin-vidman` | https://github.com/mees/calvin.git | `fa03f01f19c6` |  | vidman-calvin, vidman-calvin-feedback |
| `cosmos-framework` | https://github.com/NVIDIA/cosmos-framework.git | `f44bc4775e74` |  | cosmos3-edge-policy, cosmos3-super-policy |
| `dreamgenbench-source` | https://github.com/NVIDIA/GR00T-Dreams.git | `ec3881d44545` |  | dreamgenbench |
| `ewmbench-source` | https://github.com/AgibotTech/EWMBench.git | `3a5531c0e6b6` |  | ewmbench |
| `fluxvla` | https://github.com/FluxVLA/FluxVLA.git | `cd9206a0f7de` | fluxvla-optional-imports.patch | cosmos3-edge-policy, cosmos3-nano-policy |
| `internw0-delta-90801ba` | https://github.com/InternRobotics/InternW0-Delta.git | `90801baa3bdc` |  | internw0-delta |
| `lerobot-pi05` | https://github.com/huggingface/lerobot.git | `e0d50211ef23` |  | pi05 |
| `libero-unified` | https://github.com/Lifelong-Robot-Learning/LIBERO.git | `8f1084e3132a` | libero.patch | libero |
| `openpi` | https://github.com/Physical-Intelligence/openpi.git | `215abfb217db` |  | pi05 |
| `openwam` | https://github.com/OpenWAM-Official/OpenWAM.git | `1204dde1b9e9` |  | openwam-alpha-libero, openwam-alpha-robotwin |
| `openwam` | https://github.com/OpenWAM-Official/OpenWAM.git | `1204dde1b9e9` | openwam-robotwin.patch | robotwin2 |
| `revidgen` | https://github.com/DAGroup-PKU/ReVidgen.git | `b03df27f0376` |  | rbench-motion-local, rbench-qwen-combined, rbench-qwen-local |
| `robodojo` | https://github.com/RoboDojo-Benchmark/RoboDojo.git | `c3af1ac6ad73` | robodojo.patch, robodojo-managed-recovery.patch, rigid-hierarchy.patch | robodojo |
| `robotwin2` | https://github.com/RoboTwin-Platform/RoboTwin.git | `0aeea2d669c0` | robotwin2-deterministic-reset.patch | robotwin2 |
| `vidman-calvin-client` | https://github.com/jirufengyu/VidMan.git | `72c4231d3614` |  | vidman-calvin, vidman-calvin-feedback |
| `vpp2-ed39864` | https://github.com/roboterax/video-prediction-policy-2.git | `ed398648fac3` |  | vpp2 |
| `wbench-source` | https://github.com/meituan-longcat/WBench.git | `8c8ab6743e97` |  | wbench |
| `world-in-world` | https://github.com/ningxinhu52-maker/world-in-world.git | `9d01cb70b519` | world-in-world.patch | cosmos-world-in-world-aeqa, cosmos-world-in-world-ar, cosmos-world-in-world-ignav, cosmos-world-in-world-manipulation, matrix-world-in-world-aeqa, matrix-world-in-world-ar, matrix-world-in-world-ignav, matrix-world-in-world-manipulation, wan-world-in-world-aeqa, wan-world-in-world-ar, wan-world-in-world-ignav, wan-world-in-world-manipulation, world-in-world-aeqa, world-in-world-ar, world-in-world-ignav, world-in-world-manipulation |
| `worldolympiad-source` | https://github.com/alibaba-damo-academy/WorldOlympiad.git | `bb2e240918d1` |  | worldolympiad |
| `xpolicylab-4a9e3af` | https://github.com/XPolicyLab/XPolicyLab.git | `4a9e3afd73b8` |  | internw0-delta, openwam-alpha-robodojo, pi05, vpp2 |
| `xpolicylab-new-policies` | https://github.com/XPolicyLab/XPolicyLab.git | `5d0be1499634` |  | robodojo |
