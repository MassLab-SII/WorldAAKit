# 机器人仿真与策略环境

这里是我们已发布的机器人评测结果实际使用的仿真环境与策略环境的包清单，于 2026-11-24 从运行所用的解释器记录（已安装的全部发行包，不含用户 site-packages）。用它们重建环境，不必自己解析版本。

- 每个 `*.txt` 都可以直接 `pip install -r`。以 `# editable:` 或 `# local source:` 开头的注释行，是从源码安装的包：按注明的上游仓库、commit 和子目录安装。框架实际运行的源码版本由它自己的固定版本决定（`worldaakit setup`，见各 benchmark 手册），所以这些行只记录清单生成时装了什么。
- 标注 `local build` 的包（flash-attn、Transformer Engine、NATTEN 等）是针对该环境的 CUDA 与 torch 编译的，需要自行构建。
- `*-extras.txt` 是 `python_extras` 覆盖层：用 `pip install --target <目录> --no-deps -r <文件>` 安装，再把 `<目录>` 写进模型选项 `python_extras`，它排在 `PYTHONPATH` 前面。
- 清单都不含 WorldAAKit。按[模型与评审环境](../../docs/zh/environments.md)的说明把它装进每个环境。
- 环境名可以照抄默认名（最后一列），也可以用 `environment` 选项指向任意解释器。

| 环境 | 包清单 | 使用者 | 说明 | 默认环境名 |
|---|---|---|---|---|
| RoboDojo 仿真 | [robodojo-isaacsim51.txt](robodojo-isaacsim51.txt) | `robodojo`（两个 profile） | Python 3.11、Isaac Sim 5.1.0（pypi.nvidia.com）；IsaacLab 与 cuRobo 是 RoboDojo 子模块。需要支持 RTX 渲染和 Vulkan 的 GPU；R595 驱动另需 [`vulkan_compat`](../../scripts/isaac51-rtx-compat/)。 | `worldaakit-robodojo` |
| RoboTwin 仿真 | [robotwin2-sim.txt](robotwin2-sim.txt) | `robotwin2` | Python 3.11、SAPIEN 3.0.0b1、cuRobo；SAPIEN 需要 Vulkan。清单里另有 InternVLA-A-series 的包，来自一个共用环境，RoboTwin 不使用。 | `worldaakit-robotwin2` |
| 统一 LIBERO 仿真 | [libero-unified-sim.txt](libero-unified-sim.txt) | `libero` | Python 3.10、robosuite 1.4.0、MuJoCo 2.3.7、NumPy 1.22.4、torch 2.5.1 CPU、SciPy 1.10.1，启动时逐项检查；EGL 渲染；四项运行资产见[统一 LIBERO](../../docs/zh/robotics.md)。 | `worldaakit-libero-unified` |
| π0.5（OpenPI） | [openpi-pi05.txt](openpi-pi05.txt)；RoboDojo 另加 [xpolicylab-extras.txt](xpolicylab-extras.txt) | `pi05`（LIBERO、RoboDojo） | Python 3.11、JAX 0.5.3（CUDA 12 插件）、OpenPI `215abfb` | `worldaakit-openpi`、`worldaakit-pi05-robodojo` |
| OpenWAM 与 LeRobot π0.5 | [robot-policies.txt](robot-policies.txt)；RoboDojo 另加 [xpolicylab-extras.txt](xpolicylab-extras.txt) | `openwam-alpha-libero`、`openwam-alpha-robotwin`、`openwam-alpha-robodojo`；`pi05`（RoboTwin） | Python 3.12、torch 2.7.1+cu126、OpenWAM `1204dde`、LeRobot `e0d5021` | `worldaakit-openwam`、`worldaakit-openwam-robodojo`、`worldaakit-lerobot-pi05` |
| VPP2 | [vpp2.txt](vpp2.txt) + [vpp2-extras.txt](vpp2-extras.txt) | `vpp2`（LIBERO、RoboTwin、RoboDojo） | Python 3.10、torch 2.11.0+cu130、VPP2 `ed39864` | `worldaakit-vpp2` |
| InternW0-Δ | [internw0d.txt](internw0d.txt) + [internw0d-extras.txt](internw0d-extras.txt) | `internw0-delta`（LIBERO、RoboTwin） | Python 3.11、torch 2.10.0+cu128、InternW0-Delta `90801ba` | `worldaakit-internw0-delta` |
| InternW0-Δ RoboDojo | [internw0d-dojo.txt](internw0d-dojo.txt) + [internw0d-dojo-extras.txt](internw0d-dojo-extras.txt) | `internw0-delta`（RoboDojo） | Python 3.11、torch 2.10.0+cu128、XPolicyLab 的 InternW0-Δ runtime | `worldaakit-internw0-delta-robodojo` |
| Cosmos 3 FluxVLA | [cosmos3-fluxvla.txt](cosmos3-fluxvla.txt) | `cosmos3-nano-policy`（RoboDojo、RoboTwin）、`cosmos3-edge-policy`（RoboDojo） | Python 3.12、torch 2.10.0+cu128。FluxVLA `cd9206a` 由 `setup` 获取（或用 `flux_source` 指定）。 | `worldaakit-cosmos3-fluxvla` |
| cosmos-framework | [cosmos-framework-cu130.txt](cosmos-framework-cu130.txt) | `cosmos3-edge-policy`（RoboTwin）、`cosmos3-super-policy`（RoboTwin、RoboDojo） | Python 3.13、torch 2.10.0+cu130、cosmos-framework `f44bc47`。flash-attn、Transformer Engine、NATTEN 为本地构建。 | `worldaakit-cosmos3-framework` |
| Cosmos 3 LIBERO 策略 | [cosmos3-libero-policy.txt](cosmos3-libero-policy.txt) | `cosmos3-nano-policy`、`cosmos3-edge-policy`、`cosmos3-super-policy`（LIBERO） | Python 3.12、torch 2.10.0+cu128。flash-attn-3 覆盖层由 binding 记录。 | `worldaakit-cosmos3-libero` |

CUDA 13 构建（`+cu130`）需要 R580 及以上的驱动。LIBERO 用 EGL 离屏渲染，不需要显示器；RoboDojo 与 RoboTwin 依赖 Vulkan，GPU 驱动必须带图形组件。
