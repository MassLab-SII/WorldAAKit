# 接入模型

一个模型入口是 `src/worldaakit/models/<name>.py`，其中声明的公开 adapter 类被自动发现。同一模型族的变体放在同一个入口里（例如 `cosmos3.py` 定义了 Nano、Super 和 Edge，而 `pi05.py` 声明了 1 个实现三份机器人契约的 ID）。入口之外的私有实现——推理代码、服务端、随包的上游源码、补丁与数据——放在
同名目录 `models/_backends/<name>/`，几个入口共用的基类与 API 工具在 `models/_shared/`。入口、backend 与依赖声明是
一个整体，删除它不影响其他插件。

模型只声明自己消费和产生什么——[协议与端口](concepts.md#数据契约)，以及每个值的语义——并完成原生接口与统一接口
之间的转换：加载权重、训练时的预处理与归一化、推理、输出转换都在模型侧。模型不导入 benchmark，不读 benchmark 的
文件与配置，不判断 benchmark 名称（`tests/core/test_layering.py` 检查这一点）。写完 adapter 后，它自动具备缓存、续跑、
分阶段运行，以及通过 `worldaakit serve` 远程调用的能力，不需要额外代码。

从骨架开始最快：

```bash
worldaakit new model my-image-model --protocol TEXT_TO_IMAGE    # 写入 models/my_image_model.py
worldaakit new model my-vlm --protocol chat                     # 单轮文本；按实际媒体和工具能力声明 flags
worldaakit new model my-policy --harness                        # 具身策略：端口语义 + predict
```

骨架按协议写好端口、选项、`Runtime` 与 `predict` 的输入输出，`--output PATH` 可以写到仓外的包里。

## 最小示例

```python
from worldaakit import ModelAdapter, Option
from worldaakit.protocols import TEXT_TO_IMAGE


class MyImageModel(ModelAdapter):
    id = "my-image-model"
    version = "org/my-image-model@<revision>"   # 影响结果的代码或权重变化时提升
    protocol = TEXT_TO_IMAGE                     # prompt → image
    options = {"checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/org/my-image-model")}

    def start(self, context):
        super().start(context)
        from my_backend import load               # 重依赖在 start 中导入
        self.pipeline = load(self.path("checkpoint"))

    def predict(self, request):
        output = self.context.output_path(request, "image.png")
        self.pipeline(request.inputs["prompt"].data).save(output)
        return {"image": output}
```

- `predict()` 返回输出名到值的映射：字符串、数字、字典成为 inline artifact，`Path` 成为文件 artifact。
  需要 timings、usage、provenance 时返回 `ArtifactBundle`。
- 原生批推理实现 `predict_many(requests)`，结果与请求一一对应。每完成一个样本可调用
  `self.context.record_prediction(request, result)`，中断后只重算未完成的样本。
- `close()` 释放资源。

## 实现多个契约

几份契约共用权重和推理管线时，可以在模型内按 endpoint 选择输入转换和产物编码。Cosmos3 的三条路线分别处理首帧、生成帧数和输出格式，共享同一个 Diffusers 实现。[Cosmos3 路线](../../src/worldaakit/models/_backends/cosmos3/routes.py)

普通模型写 `protocol = X`，多能力模型写 `protocols = (X, Y)`。框架在加载模型前设置 `self.bound_protocol`，可用于选择 backend 和 `runtime_for_run()` 的环境。需要为各能力提供独立参数时，也可写 `endpoints = {"t2v": X.endpoint(parameters=...), ...}`。

```python
from worldaakit import ModelAdapter
from worldaakit.protocols import GENERATION_IMAGE_TEXT_TO_VIDEO, GENERATION_TEXT_TO_VIDEO

class MyVideoModel(ModelAdapter):
    id = "my-video-model"
    protocols = (GENERATION_TEXT_TO_VIDEO, GENERATION_IMAGE_TEXT_TO_VIDEO)

    def predict(self, request):
        return {"video": self.pipeline.generate(request.inputs, request.parameters)}
```

相同架构的不同权重通过 `model.options.checkpoint` 选择。suite 中可用 `model.display_name` 给实验配置命名。自己的插件包可直接发布 `Protocol` 并让双方导入，生成脚手架时可用 `--protocol my_package.contracts:MY_PROTOCOL`。

相机生成模型可在 endpoint 的 `constraints` 中声明 `camera_frame_counts`。例如 `{"first": 13, "step": 16}` 接受 13、29、45 等帧数。使用固定轨迹长度的 Benchmark 通过 `inputs = CAMERA_TO_VIDEO.inputs_for_frames(帧数)` 声明输入。Planner 在加载模型前检查这两项，并在帧数不匹配时给出原因。

## 路径、选项与版本

- `options` 声明用户可配置的选项，未声明的选项会被拒绝。`Option(path=True, default="$WORLDAAKIT_MODELS/...")` 声明路径，
  `self.path("checkpoint")` 读取。其他选项用 `self.option("name")` 读取声明的默认值，显式同名选项优先。
  `MediaModel`、`LocalChatModel` 的 `version` 是 Hugging Face 仓库名时，`checkpoint` 的默认值自动为 `$WORLDAAKIT_MODELS/<org>/<name>`。
- 影响结果的选项构成缓存身份，只影响位置或速度的选项声明为 `Option(scope="runtime")`。GPU、环境、超时、
  并发、`endpoint_url` 等公共选项由框架统一声明，adapter 不必重复。
- `__init__` 只做选项的规范化与校验，不做 I/O。默认值属于代码，修改默认值时提升 `version`。
- 密钥永远不进选项或参数：选项只保存变量名（`api_key_env`），值从环境读取（CLI 启动时加载 `.env`）。

## 隔离环境与多卡

```python
from worldaakit import Runtime

runtime = Runtime(environment="my-model-env", imports=("torch", "my_backend"), assets=("{checkpoint}",), shard=True)
```

一个 `Runtime` 回答两件事：代码在哪个环境跑，那里需要什么。`environment` 是默认的 conda 环境名，用户用
同名选项换成别的环境名、环境目录或解释器路径。`imports`、`checks` 在目标解释器里检查。`assets` 引用路径选项
（`{checkpoint}`、`{checkpoint}/config.json`）。`sources` 是 `setup` 自动拉取的固定 commit 源，可在 `python_paths`、
`import_roots`、`variables`、`cwd` 中用 `{source:名字}` 引用。`binaries`、`secrets` 检查可执行文件与环境变量。
声明了环境后，`start → predict/predict_many → close` 在该环境的 worker 中执行，每个作业或分片初始化一次。
`gpus`、`gpus_per_replica`、`shard`、`launcher="torchrun"` 描述拓扑，GPU 由选项 `gpus`/`gpus_per_worker` 给出。
取决于选项的部分在 `runtime_for_run()` 里用 `dataclasses.replace` 补上。`requirements_for_run()` 与 `execution`
由框架派生，不要覆盖。目标环境需要 `pip install -e .` 安装本包（只装基础依赖）。Diffusers 类模型可继承
`models/_shared/media.py` 的 `MediaModel`，写 `runtime = replace(MediaModel.runtime, checks=...)` 并实现 `_load_generator`。

## 闭源 API

同步、廉价的接口直接在 `predict()` 中调用。付费或耗时的异步接口继承 `AsyncModelAdapter`，实现
`submit / poll / collect`，用共享的 HTTP 客户端：

```python
from dataclasses import replace

from worldaakit import Artifact, ArtifactBundle, AsyncModelAdapter, Operation, Request
from worldaakit.api.http import HttpClient
from worldaakit.protocols import TEXT_TO_VIDEO


class MyVideoAPI(AsyncModelAdapter):
    id = "my-video-api"
    version = "provider-model-2026-10"
    protocol = TEXT_TO_VIDEO

    def start(self, context):
        super().start(context)
        self.http = HttpClient(self.options.get("base_url", "https://api.example.com/v1"),
                               api_key_env=self.options.get("api_key_env", "MY_API_KEY"))

    def submit(self, request):
        task = self.http.json("POST", "/videos", {"prompt": request.inputs["prompt"].data})
        return Operation(task["id"], metadata={"request": request.to_dict()})

    def poll(self, operation):
        task = self.http.json("GET", f"/videos/{operation.id}")
        state = {"succeeded": "completed", "failed": "failed"}.get(task["status"], "running")
        return replace(operation, state=state, metadata={**operation.metadata, "url": task.get("url")})

    def collect(self, operation):
        request = Request.from_dict(operation.metadata["request"])
        video = self.http.download(operation.metadata["url"], self.context.output_path(request, "video.mp4"))
        return ArtifactBundle(request.case_id, {"video": Artifact.file("core.video", video)},
                              request_id=request.id)
```

`HttpClient` 校验 base URL（非回环地址要求 HTTPS）、不跟随重定向、从环境变量读取凭证、在错误中脱敏，
每次调用只尝试一次，是否重试由 adapter 按服务商规则决定。共享驱动负责：提交前持久化意图、保存回执、
并发与新任务预算（模型选项 `concurrency`、`submit_interval_seconds`、`max_new_tasks`）、恢复已接受的任务。
提交结果不明时绝不重提。

失败策略只有一个入口 `classify(error, *, options=None)`，它不能做 I/O 或构造模型：

```python
from worldaakit import Deferred, Excluded
from worldaakit.api.driver import GenerationRejected

@classmethod
def classify(cls, error, *, options=None):
    if isinstance(error, GenerationRejected) and error.code == "DOCUMENTED_MODERATION_CODE":
        return Excluded(error.code, str(error))          # 永久排除，可缩小评分分母
    if isinstance(error, (TimeoutError, ConnectionError)):
        return Deferred(str(error))                      # 留到下一轮
    return super().classify(error, options=options)      # 其余：致命，或按基类规则
```

`Excluded(permanent=False)` 表示随策略可重开的排除。未被模型认可的拒绝默认 `allow_scoring=False`，
不能擅自缩小分母。`validate_generation_request()` 可在任何付费请求之前检查整批输入。已有完整回执
协议的 adapter（如 Seedance）可设 `manages_submission_policy = True`，自行在每次 POST 前调用注入的
`submission_policy`。

## 对话与视觉理解

```python
from worldaakit import ModelAdapter
from worldaakit.protocols import CHAT

class MyVLM(ModelAdapter):
    id = "my-vlm"
    protocol = CHAT.flags("image", "multi_image", "interleaved")

    def predict(self, request):
        text = self.backend.answer(request.inputs["messages"].data, request.inputs.get("images", ()))
        return {"message": {"role": "assistant", "content": text}}
```

每个媒体 block 以 `image:0` 或 `video:0` 引用对应 Artifact 列表。保留消息顺序和工具调用 ID。基线聊天能力应能回答纯文本。模型扩展能力时要回放该形态的真实请求。

## 具身策略

```python
from worldaakit import ModelAdapter
from worldaakit.protocols import ROBOT_LIBERO_OSC_POSE

class MyPolicy(ModelAdapter):
    id = "my-libero-policy"
    protocol = ROBOT_LIBERO_OSC_POSE

    def reset(self, session_id):
        self.policy.reset()

    def predict(self, request):
        return {"actions": self.policy.osc_actions(request.inputs)}
```

在 adapter 内处理本机图像方向、训练用动作表示和夹爪编码。这里的 `actions` 是非空的七维命令序列。新环境可发布自己的具名契约，原有 adapter 通过实现它来参加评测。

## 有状态的逐步模型

多轮交互的 benchmark（`turns()`）每轮调用一次 `predict`，`request.turn` 从 0 计数（一次调用为 `None`）。端点声明 `stateful: True` 时必须实现
`reset(session_id)`，每个 episode 开始调用一次。

## 验证

```bash
worldaakit new model my-video-model --protocol TEXT_TO_VIDEO     # 骨架本身已可发现、可规划
worldaakit catalog show --model my-video-model
worldaakit plan --model my-video-model --benchmark vbench2
worldaakit doctor --model my-video-model --benchmark vbench2
worldaakit run --model my-video-model --benchmark vbench2 --benchmark-option limit=2
```

仓外包用 entry point 注册：

```toml
[project.entry-points."worldaakit.models"]
my-image-model = "my_package.model:MyImageModel"
```

异步模型需验证续跑时复用回执、不重复提交；隔离模型需验证在 worker 中能正常导入；发布结果前请在目标 GPU 或真实 API 上做端到端验证。
