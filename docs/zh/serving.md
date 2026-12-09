# 服务化：本地模型作为 API

任何已注册的模型都可以在 GPU 机器上用 `worldaakit serve` 提供服务，评测端只需给模型加上选项
`endpoint_url`。adapter 作者不需要写任何服务代码。

```bash
# GPU 机器：加载模型，准备它的环境，监听回环地址
worldaakit serve --model wan2.2-ti2v-5b --port 8000

# 评测机器（例如经 SSH 隧道转发到 localhost:8000）
worldaakit run --model wan2.2-ti2v-5b --benchmark vbench2 \
  --model-option endpoint_url=http://127.0.0.1:8000
```

suite 中同样写在模型选项里：

```yaml
models:
  - id: wan2.2-ti2v-5b
    options:
      endpoint_url: http://127.0.0.1:8000
```

## 身份与缓存

客户端连接时读取服务端的 `/v1/info`，要求两边是**同一份 adapter 契约**，且**影响结果的配置选项一致**
（路径按 `$WORLDAAKIT_DATA`/`$WORLDAAKIT_MODELS` 逻辑路径比较），否则拒绝运行。因此本地运行与远程运行的缓存身份相同：
本地跑过的结果，远程配置直接命中，反之亦然。`endpoint_url`、`api_key_env`、`allow_http`、
`request_timeout_seconds`、`concurrency` 等是运行期选项，不进入身份。

服务端的模型选项在启动时给出：

```bash
worldaakit serve --model wan2.2-ti2v-5b --model-option gpus='[0,1,2,3]' --models-root /models
```

GPU、环境等运行期选项只需在服务端设置，影响结果的选项（如 checkpoint 不用默认值时）两边都要写，
且必须一致。

## 执行与续跑

- 远程模型走与闭源 API 相同的异步驱动：提交前持久化意图，已接受的任务在客户端重启后继续轮询，
  不会重复提交。`concurrency`（默认 8）决定同时在途的任务数，服务端把排队的任务合并成批交给模型
  （`--batch-size`，默认 8）。
- 服务端按内容对任务去重：同一请求再次提交返回原任务。任务记录持久化在服务端
  `<output-dir>/.state/serve/`，重启后已完成的任务直接返回，未完成的继续执行。
- 输入与输出文件按 SHA-256 上传下载并校验，下载的产物进入本次运行目录，与本地运行一样自包含。
- 有状态的逐步模型使用同步的 `/v1/reset` 与 `/v1/invoke`，一个服务实例同一时间服务一个会话。

## 安全

- 默认只监听 `127.0.0.1`。监听其他地址必须用 `--api-key-env NAME` 指定持有 bearer token 的环境变量，
  客户端用模型选项 `api_key_env` 指向同名变量。
- 服务不带 TLS。跨机器使用 SSH 隧道或反向代理。客户端默认只允许 HTTPS 或回环地址，确需明文 HTTP
  时显式设 `allow_http: true`。

## 接口

| 接口 | 用途 |
|---|---|
| `GET /v1/health` | 健康检查 |
| `GET /v1/info` | adapter 契约与身份（id、去掉运行期选项的配置选项） |
| `PUT /v1/files/{sha256}`、`GET`、`HEAD` | 内容寻址文件 |
| `POST /v1/jobs`、`GET /v1/jobs/{id}` | 提交与查询任务 |
| `POST /v1/reset`、`POST /v1/invoke` | 有状态端点的会话与同步调用 |
| `POST /v1/sampling_state` | 快照或恢复模型的采样状态（`{"restore": state or null}` → `{"state": ...}`） |

## 机器人策略

`pi05` 按契约选择策略后端。服务端指定 `--protocol`，评测端通过模型选项 `endpoint_url` 连接，
官方 harness 进程经 `Model.serve()` 的本机通道调用评测端的模型句柄，句柄把调用转发到服务端，harness 代码不变。

```bash
# 策略机器：在 GPU 0 上提供 pi0.5 LIBERO 策略
worldaakit serve --model pi05 --protocol robot.libero.osc_pose --model-option gpus=0 --model-option checkpoint=/models/pi05_libero \
  --host 0.0.0.0 --api-key-env WORLDAAKIT_SERVE_TOKEN

# 仿真机器
worldaakit suite run --config examples/libero/pi05_libero_unified.yaml   # 模型选项加 endpoint_url 与 api_key_env
```

有自己原生服务的策略（官方 SDK、HTTP 或 WebSocket 服务器）由模型 adapter 在 `start` 中启动并连接、`predict` 中调用、
`close` 中关闭。对 `worldaakit serve` 和官方 harness 而言，它仍是一个统一调用的模型。
