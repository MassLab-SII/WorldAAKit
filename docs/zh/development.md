# 开发与文档维护

## 准备开发环境

在 `WorldAAKit/` 运行：

```bash
python -m pip install -e '.[dev,test,docs]'
```

开发环境用于轻量检查，模型或仿真测试的依赖仍在对应环境安装。接入流程分别见
[模型指南](adding-a-model.md)与[Benchmark 指南](adding-a-benchmark.md)。

## 目录与责任

| 目录 | 修改什么 |
|---|---|
| `src/worldaakit/models/` | 模型入口与能力声明 |
| `src/worldaakit/models/_backends/<name>/` | 模型私有加载、推理、原生服务与补丁 |
| `src/worldaakit/benchmarks/` | 数据、协议、评分与交互入口 |
| `src/worldaakit/benchmarks/_backends/<name>/` | 官方评分器/harness、客户端、任务列表与补丁 |
| `protocols/`、`contracts/` | 两侧共享的类型、端口和通用协议 |
| `harness/` | 无具体模型/Benchmark 名称的原生评测通用机制 |
| `api/` | 通用 HTTP、异步任务驱动、服务和模型通道 |
| `_engine/` | 框架内部计划、执行、缓存和 worker |
| `examples/` | 可运行的 suite 和脚本 |
| `docs/` | 使用、接入和参考文档 |

同侧插件入口不互相导入，模型与 Benchmark 互不导入，也不通过字符串路径引用对方。
共用实现放在相应 `_shared`，某个插件自己的依赖放在自己的 backend。
自动发现依靠公开 adapter 类与独立 ID，新增集成不需要在核心框架写分派条件。

## 新增集成的工作顺序

1. 核对模型原生 I/O 或 Benchmark 官方协议，确定通用 protocol 与必要端口语义。
2. 用 `worldaakit new` 生成骨架，在自己的入口/backend 完成实现。
3. 声明 options、Runtime、固定源码与资产。重依赖在运行方法里导入，目录发现保持轻量。
4. 加入小样本 fixture，验证兼容/不兼容配对、数据与私有答案边界、失败和恢复行为。
5. 提供 suite 示例与专题说明，重生成集成目录，再在目标环境验证真实链路。

模型检查预处理、参数映射、输出校验、状态与资源释放，Benchmark 检查 split、官方重复次数、分组、评分公式、
分母和覆盖率。API 还要验证已接受任务恢复，机器人还要验证观测、动作语义与官方 episode 协议。

## 自动生成目录

```bash
worldaakit catalog docs
PYTHONPATH=src:tests python -m pytest tests/core/test_docs.py tests/core/test_doc_examples.py
```

`docs/en/catalog.md` 与 `docs/zh/catalog.md` 由注册表生成，不手工编辑。新增/修改模型、Benchmark、路径或固定源后重新生成并检查 diff。
改变契约、选项或注册表条目后，同步使用 `WORLDAAKIT_UPDATE_GOLDEN=1` 刷新 `tests/core/test_golden.py` 快照。

## 执行相关检查

```bash
python -m pytest tests/core/test_layering.py tests/core/test_plugins.py
python -m pytest -ra
ruff check src tests
```

`pytest` 默认仅执行纯 CPU 门禁测试（`tests/core`、`tests/models`、`tests/benchmarks`）并启用 `--strict-markers`。需要可选重依赖的 CPU 集成测试（`integration`）、显式开启的 CUDA smoke 测试（`gpu`）以及依赖固定上游源码仓库的对照测试（`external`）位于 `tests/integration/`（用法见 `tests/integration/README.md`）。

按改动范围先跑相关测试，再执行全量默认测试与代码检查。提交 PR 时请在描述中写明实际验证范围（单元测试、小样本试跑或完整评测）。

## 预览和构建文档

本项目使用 MkDocs Material，配置在 `mkdocs.yml`。在仓库根目录安装 docs extra 后：

```bash
python -m pip install -e '.[docs]'
python -m mkdocs serve --dev-addr 127.0.0.1:8000
```

浏览器访问 `http://127.0.0.1:8000`。若该端口正被模型服务占用，改用其他端口。
docs extra 包含 Jieba，构建搜索索引时自动对中文分词，支持中文关键词检索。
保存 Markdown 会重新构建。修改 `examples/README_zh-CN.md` 或 `examples/README.md` 后，必要时重新启动预览。

生成静态产物并严格检查：

```bash
python -m mkdocs build --strict
```

输出在 `site/`，可交给静态站托管或 Read the Docs 的自定义构建任务。当前配置未绑定线上域名，也不会自动发布，
托管时设置实际 `site_url`。`site/` 已加入 gitignore，提交源文档、配置和必要工具即可。

构建引用 MkDocs 的[文件事件](https://www.mkdocs.org/dev-guide/plugins/#on_files)与
[hooks](https://www.mkdocs.org/user-guide/configuration/#hooks) 机制，`docs/_hooks.py` 将 `examples/README.md`、`examples/README_zh-CN.md` 与 `assets/` 映射成站内页面，避免维护重复文件。Markdown 中的本地相对链接保持仓库可读，构建时把源码、YAML
等仓外页面链接转成 GitHub 地址，对应分支为当前配置约定的 `main`。

## 文档修改检查

文档采用按语言分目录结构（`mkdocs-static-i18n` 的 `folder` 模式）：英文文档位于 `docs/en/`（默认语言），中文文档位于 `docs/zh/`，两者目录结构 1:1 镜像。新增或修改页面后，请同步更新中/英两份文档及 `mkdocs.yml` 的 `nav` 与 `nav_translations`，并为命令提供工作目录、输入和预期结果，保持命令行参数与当前实现一致。

```bash
PYTHONPATH=src:tests python -m pytest tests/core/test_docs.py tests/core/test_doc_examples.py
python -m mkdocs build --strict
```

文档测试检查集成表与仓库链接，并执行接入指南中的 Python 声明。严格构建检查站点导航、页面链接和锚点。
改动教程命令时，用 mock 或相应目标环境确认实际行为。
