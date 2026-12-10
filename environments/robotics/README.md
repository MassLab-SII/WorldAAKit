# Robotics Simulation and Policy Environments

These are the package lists of the simulation and policy environments our reported robotics results ran in. They were recorded on 2026-11-24 from the interpreters of those runs (every installed distribution, user site-packages excluded). Use them to rebuild an environment instead of resolving versions yourself.

- Each `*.txt` is a `pip install -r` file. A comment line starting with `# editable:` or `# local source:` names a package that was installed from a source checkout: install it from the upstream repository, commit and subdirectory it names. The framework fetches the source revisions it runs from its own pins (`worldaakit setup`, see the benchmark guides), so these lines only record what was installed when the list was made.
- A package marked `local build` (flash-attn, Transformer Engine, NATTEN, and similar) was compiled against that environment's CUDA and torch. Build it yourself.
- `*-extras.txt` is a `python_extras` overlay. Install it with `pip install --target <dir> --no-deps -r <file>`, then pass `<dir>` as the model option `python_extras`; it is prepended to `PYTHONPATH`.
- None of the lists contains WorldAAKit. Install it into each environment as described in [Model & Judge Environments](../../docs/en/environments.md).
- Keep the default environment name (last column), or point the `environment` option at any interpreter.

| Environment | Package list | Used by | Notes | Default name |
|---|---|---|---|---|
| RoboDojo simulation | [robodojo-isaacsim51.txt](robodojo-isaacsim51.txt) | `robodojo` (both profiles) | Python 3.11, Isaac Sim 5.1.0 (from pypi.nvidia.com); IsaacLab and cuRobo are RoboDojo submodules. Needs an RTX-capable GPU with Vulkan; drivers R595 also need [`vulkan_compat`](../../scripts/isaac51-rtx-compat/). | `worldaakit-robodojo` |
| RoboTwin simulation | [robotwin2-sim.txt](robotwin2-sim.txt) | `robotwin2` | Python 3.11, SAPIEN 3.0.0b1, cuRobo. SAPIEN needs Vulkan. The list also holds InternVLA-A-series packages from a shared environment that RoboTwin does not use. | `worldaakit-robotwin2` |
| Unified LIBERO simulation | [libero-unified-sim.txt](libero-unified-sim.txt) | `libero` | Python 3.10, robosuite 1.4.0, MuJoCo 2.3.7, NumPy 1.22.4, torch 2.5.1 CPU, SciPy 1.10.1, each checked at startup. EGL rendering; the four runtime assets are described in [Unified LIBERO](../../docs/en/robotics.md#unified-libero). | `worldaakit-libero-unified` |
| π0.5 (OpenPI) | [openpi-pi05.txt](openpi-pi05.txt); on RoboDojo also [xpolicylab-extras.txt](xpolicylab-extras.txt) | `pi05` (LIBERO, RoboDojo) | Python 3.11, JAX 0.5.3 (CUDA 12 plugin), OpenPI `215abfb` | `worldaakit-openpi`, `worldaakit-pi05-robodojo` |
| OpenWAM and LeRobot π0.5 | [robot-policies.txt](robot-policies.txt); on RoboDojo also [xpolicylab-extras.txt](xpolicylab-extras.txt) | `openwam-alpha-libero`, `openwam-alpha-robotwin`, `openwam-alpha-robodojo`; `pi05` (RoboTwin) | Python 3.12, torch 2.7.1+cu126, OpenWAM `1204dde`, LeRobot `e0d5021` | `worldaakit-openwam`, `worldaakit-openwam-robodojo`, `worldaakit-lerobot-pi05` |
| VPP2 | [vpp2.txt](vpp2.txt) + [vpp2-extras.txt](vpp2-extras.txt) | `vpp2` (LIBERO, RoboTwin, RoboDojo) | Python 3.10, torch 2.11.0+cu130, VPP2 `ed39864` | `worldaakit-vpp2` |
| InternW0-Δ | [internw0d.txt](internw0d.txt) + [internw0d-extras.txt](internw0d-extras.txt) | `internw0-delta` (LIBERO, RoboTwin) | Python 3.11, torch 2.10.0+cu128, InternW0-Delta `90801ba` | `worldaakit-internw0-delta` |
| InternW0-Δ on RoboDojo | [internw0d-dojo.txt](internw0d-dojo.txt) + [internw0d-dojo-extras.txt](internw0d-dojo-extras.txt) | `internw0-delta` (RoboDojo) | Python 3.11, torch 2.10.0+cu128, the InternW0-Δ runtime of XPolicyLab | `worldaakit-internw0-delta-robodojo` |
| Cosmos 3 FluxVLA | [cosmos3-fluxvla.txt](cosmos3-fluxvla.txt) | `cosmos3-nano-policy` (RoboDojo, RoboTwin), `cosmos3-edge-policy` (RoboDojo) | Python 3.12, torch 2.10.0+cu128. FluxVLA `cd9206a` is fetched by `setup` (or set `flux_source`). | `worldaakit-cosmos3-fluxvla` |
| cosmos-framework | [cosmos-framework-cu130.txt](cosmos-framework-cu130.txt) | `cosmos3-edge-policy` (RoboTwin), `cosmos3-super-policy` (RoboTwin, RoboDojo) | Python 3.13, torch 2.10.0+cu130, cosmos-framework `f44bc47`. flash-attn, Transformer Engine and NATTEN are local builds. | `worldaakit-cosmos3-framework` |
| Cosmos 3 LIBERO policy | [cosmos3-libero-policy.txt](cosmos3-libero-policy.txt) | `cosmos3-nano-policy`, `cosmos3-edge-policy`, `cosmos3-super-policy` (LIBERO) | Python 3.12, torch 2.10.0+cu128. The flash-attn-3 overlay is recorded by the binding. | `worldaakit-cosmos3-libero` |

CUDA 13 builds (`+cu130`) need driver R580 or newer. LIBERO renders offscreen with EGL and needs no display. RoboDojo and RoboTwin need Vulkan, so the GPU driver must include its graphics components.
