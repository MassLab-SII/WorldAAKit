"""``worldaakit new``: a model or benchmark file to start from.

The file is generated from a shared call protocol, whose ports become the skeleton's inputs and
outputs; ``--harness`` gives an embodied pair instead: a policy (``robot.libero.osc_pose`` with shared
observation and action ports, ``predict``) or a ``HarnessBenchmark`` whose official client calls
the policy through ``api.channel``. Either pair plans with its counterpart. The file lands in ``models/<id>.py`` or ``benchmarks/<id>.py`` so the registry
discovers it, or at ``--output`` for a package of your own. It compiles, is discoverable and plans
against its counterparts; the ``TODO`` marks say what is left to write.
"""
from __future__ import annotations

from contextlib import ExitStack
import re
from pathlib import Path

from . import protocols
from .contracts import parse_ports

PROTOCOLS: dict[str, protocols.Protocol] = {
    name: value for name, value in vars(protocols).items()
    if isinstance(value, protocols.Protocol) and value.kind == "call"
}
FILES = {"core.video": "video.mp4", "core.image": "image.png"}
JUDGE_TEMPLATE = Path(__file__).resolve().parent / "benchmarks" / "_judge_template.py"


def _name_parts(identifier: str) -> list[str]:
    """Keep decimal versions distinct from integers in Python identifiers."""
    normalized = re.sub(r"(?<=\d)\.(?=\d)", "p", identifier)
    return re.findall(r"[0-9a-zA-Z]+", normalized)


def module_name(identifier: str) -> str:
    name = "_".join(_name_parts(identifier)).lower()
    if not name or name[0].isdigit():
        raise ValueError(f"cannot derive a module name from {identifier!r}")
    return name


def class_name(identifier: str) -> str:
    parts = _name_parts(identifier)
    # Separate the size from the version and optional suffix, e.g. Qwen3p8_27B_Instruct.
    for i in range(1, len(parts)):
        if parts[i - 1][-1].isdigit() and re.fullmatch(r"\d+[bm]", parts[i]):
            parts[i] = "_" + parts[i].upper() + ("_" if i + 1 < len(parts) else "")
    return "".join(part[0].upper() + part[1:] for part in parts)


def title(identifier: str) -> str:
    return " ".join(part[:1].upper() + part[1:] for part in re.split(r"[-_.]+", identifier) if part)


def _ports(protocol: protocols.Protocol):
    return parse_ports(protocol.inputs), parse_ports(protocol.outputs)


def _summary(protocol: protocols.Protocol) -> str:
    inputs, outputs = _ports(protocol)
    return f"{' + '.join(inputs)} -> {' + '.join(outputs)}"


def _access(name: str, port) -> str:
    member = "uri" if port.type_id in FILES else "data"
    if port.many:
        return f'[item.{member} for item in request.inputs.get("{name}", ())]'
    value = f'request.inputs["{name}"]'
    if port.type_id.startswith("control."):
        return f'{value}  # trajectory artifact: inline .data or a file .uri'
    value += f".{member}"
    return value if port.required else f'{value} if "{name}" in request.inputs else None'


def _row_inputs(ports) -> str:
    """Generate a plain dict for each row, resolving its media relative to the dataset."""
    fields, optional = [], []
    for name, port in ports.items():
        field = f'row["{name}"]'
        if port.type_id in FILES:
            value = f'[root / item for item in {field}]' if port.many else f'root / {field}'
        elif port.type_id.startswith("control."):
            value = f'root / {field} if isinstance({field}, str) else {field}'
        else:
            value = field
        if port.required:
            fields.append(f'                "{name}": {value},')
        else:
            optional.extend([f'            if row.get("{name}") is not None:',
                             f'                inputs["{name}"] = {value}'])
    return "\n".join(["            inputs = {", *fields, "            }", *optional])


def model_source(identifier: str, protocol: str, spec=None) -> str:
    spec = spec or PROTOCOLS[protocol]
    inputs, outputs = _ports(spec)
    cls, label = class_name(identifier), title(identifier)
    reads = "\n".join(f'        {name} = {_access(name, port)}' + ("" if port.required else "   # optional")
                      for name, port in inputs.items())
    produces, returns = [], []
    for name, port in outputs.items():
        if port.type_id in FILES:
            produces.append(f'        {name} = self.context.output_path(request, "{FILES[port.type_id]}")'
                            f'   # write the {port.type_id} here')
            returns.append(f'"{name}": {name}')
        elif port.required:
            produces.append(f'        {name} = ...   # inline {port.type_id}')
            returns.append(f'"{name}": {name}')
    declaration = ""
    if any(not port.required for port in outputs.values()):
        entries = [f'"{name}": {protocol}.outputs["{name}"]' for name, port in outputs.items() if port.required]
        declaration = f'    outputs = {{{", ".join(entries)}}}  # add optional outputs once implemented\n'
    return f'''"""{label}: a {spec.name} model ({_summary(spec)})."""
from __future__ import annotations

from worldaakit import ModelAdapter, Option, Runtime
from worldaakit.protocols import {protocol}


class {cls}(ModelAdapter):
    id = "{identifier}"
    name = "{label}"
    version = "{identifier}@<revision>"          # bump whenever code or weights can change results
    protocol = {protocol}  # {_summary(spec)}
{declaration}    options = {{"checkpoint": Option(path=True, default="$WORLDAAKIT_MODELS/org/{identifier}")}}
    # Where predict runs and what it needs there; without `runtime` it runs in the core process.
    runtime = Runtime(environment="worldaakit-core", imports=("torch",), assets=("{{checkpoint}}",))
    tags = ()

    def start(self, context):
        super().start(context)
        # TODO: load the weights from self.path("checkpoint"); heavy imports belong here.

    def predict(self, request):
{reads}
        parameters = request.parameters            # seed, steps, ...; see {protocol}.parameters
{chr(10).join(produces)}
        raise NotImplementedError("TODO: generate the outputs from the inputs and parameters")
        return {{{", ".join(returns)}}}
'''


def benchmark_source(identifier: str, protocol: str, *, judge: bool = False, standalone: bool = False,
                     spec=None) -> str:
    spec = spec or PROTOCOLS[protocol]
    inputs, outputs = _ports(spec)
    cls, label = class_name(identifier), title(identifier)
    chat = spec is protocols.CHAT
    output = next(iter(outputs))
    names = ["Option", "Runtime"] if judge else ["BenchmarkAdapter", "Option", "Runtime"]
    imports = [protocol]
    declaration, target = "", ""
    if len(outputs) > 1:
        required = ", ".join(f'"{name}": {protocol}.outputs["{name}"]' for name, port in outputs.items() if port.required)
        declaration = f"    outputs = {{{required}}}\n"
    parameters = '{"temperature": 0, "max_tokens": 16}' if chat else '{"seed": 42}'
    scoring = '        raise NotImplementedError("TODO: implement the benchmark metric")'
    if judge or chat:
        names.append("EvaluationResult")
        key = "rubric" if judge else "answer"
        declaration += f'    targets = {{"{key}": "core.text"}}  # private to evaluation\n'
        target = f', targets={{"{key}": row["{key}"]}}'
        metric = "pass_rate" if judge else "accuracy"
        decision = '''            reply = prediction.outputs["message"].data["content"].strip()
            correct = reply.casefold() == case.targets["answer"].data.strip().casefold()'''
        if judge:
            declaration += "    scorers = judge.SCORERS\n"
            decision = f'            reply, correct = judge.evaluate(self.judges["judge"], case, prediction.outputs["{output}"])'
        scoring = f'''        if not cases:
            raise ValueError("no cases to score")
        samples = []
        for case, prediction in zip(cases, predictions, strict=True):
            if prediction.case_id != case.id:
                raise ValueError(f"prediction does not match case {{case.id}}")
{decision}
            samples.append({{"case_id": case.id, "reply": reply, "correct": correct}})
        return EvaluationResult(metrics={{"{metric}": sum(s["correct"] for s in samples) / len(samples)}},
                                samples=tuple(samples))'''
    base = "ScoredBenchmark" if judge else "BenchmarkAdapter"
    needs_root = any(port.type_id in FILES or port.type_id.startswith("control.") for port in inputs.values())
    root = '        root = self.path("data")\n' if needs_root else ""
    judge_imports = "\n"
    if judge:
        name = module_name(identifier)
        judge_imports = "from worldaakit.benchmarks._shared.scoring import ScoredBenchmark\n"
        if not standalone:
            judge_imports += f"from ._backends.{name} import judge\n"
        else:
            judge_imports += f'''
if __package__:
    from ._backends.{name} import judge
else:
    # A standalone entry loaded by file path has no parent package.
    from importlib import import_module
    from pathlib import Path

    __path__ = [str(Path(__file__).parent)]
    judge = import_module("._backends.{name}.judge", __name__)
'''
    return f'''"""{label}: scores {spec.name} outputs ({_summary(spec)})."""
from __future__ import annotations

from worldaakit import {", ".join(names)}
from worldaakit.io import read_json
from worldaakit.protocols import {", ".join(imports)}
{judge_imports}

class {cls}({base}):
    id = "{identifier}"
    name = "{label}"
    version = "<data revision>+worldaakit1"       # bump whenever cases or scoring can change
    protocol = {protocol}  # {_summary(spec)}
{declaration}    options = {{"data": Option(path=True, default="$WORLDAAKIT_DATA/{identifier}")}}
    runtime = Runtime()                           # scoring in the core process; declare an environment for heavy scorers
    tags = ()

    def case_files(self):
        return {{"cases": self.path("data") / "cases.json"}}  # TODO: the official annotations

    def cases(self, context):
        del context
{root}        rows = read_json(self.case_files()["cases"])
        for row in rows[: self.options.get("limit")]:
{_row_inputs(inputs)}
            yield self.case(str(row["id"]), inputs=inputs{target}, parameters={parameters})

    def evaluate(self, cases, predictions, context):
{scoring}
'''


# The observation and action ports of a generated policy pair. The consumer of each value states
# what it relies on (the policy for observations, the harness for actions) and the producer states
# the same facts, so the pair plans together; replace the example conventions with the real ones.
def policy_source(identifier: str) -> str:
    cls, label = class_name(identifier), title(identifier)
    return f'''"""{label}: a policy an official evaluation harness calls step by step."""
from __future__ import annotations

from worldaakit import ModelAdapter, Option, Runtime
from worldaakit.protocols import ROBOT_LIBERO_OSC_POSE


class {cls}(ModelAdapter):
    id = "{identifier}"
    name = "{label}"
    version = "{identifier}@<revision>"          # bump whenever code or weights can change results
    protocol = ROBOT_LIBERO_OSC_POSE
    options = {{"checkpoint": Option(path=True)}}
    runtime = Runtime(environment="worldaakit-{identifier}", imports=("torch",),
                      assets=("{{checkpoint}}",))   # sources=({{"id": ..., "url": ..., "revision": ...}},)
    tags = ("control", "closed-loop")

    def start(self, context):
        super().start(context)
        raise NotImplementedError("TODO: load the checkpoint (in the model's own process)")

    def reset(self, session_id):
        pass                                         # TODO: drop per-episode memory, restart the RNG

    def predict(self, request):
        # TODO: preprocess as in training (resize, normalize, derive the model's state vector),
        # infer, and undo the training normalization of the actions.
        raise NotImplementedError("TODO")
        return {{"actions": [[0.0] * 7] * 8}}
'''


def harness_source(identifier: str) -> str:
    cls, label = class_name(identifier), title(identifier)
    return f'''"""{label}: an official evaluation harness, one task batch per case.

The harness runs its own client in its own process, and the client asks the lane's model for
actions through the framework's channel::

    from worldaakit.api.channel import connect
    with connect(url) as policy:   # url = service["url"], passed to the client
        actions = policy.invoke({{"image": frame, "state": state, "prompt": instruction}})["actions"]
"""
from __future__ import annotations

from pathlib import Path

from worldaakit import EvaluationResult, Option, Port, Runtime
from worldaakit.harness import HarnessBenchmark
from worldaakit.io import read_jsonl, write_json


from worldaakit.protocols import ROBOT_LIBERO_OSC_POSE


class {cls}(HarnessBenchmark):
    id = "{identifier}"
    name = "{label}"
    version = "<upstream commit>+worldaakit1"
    protocol = ROBOT_LIBERO_OSC_POSE
    options = {{"data": Option(path=True, default="$WORLDAAKIT_DATA/{identifier}")}}
    runtime = Runtime(environment="worldaakit-{identifier}", imports=(),
                      sources=())                 # the pinned harness source, fetched by `setup`

    def task_definitions(self):
        """Task id -> definition; `episodes` must be the exact official count."""
        return {{"task-0": {{"episodes": 10}}}}      # TODO: the official task list

    def materialize(self, context):
        """Prepare the harness workspace below context.work_dir and return it."""
        workspace = Path(context.work_dir) / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        return workspace

    def execute_task(self, case, service, workspace, attempt_dir, context, timeout_seconds):
        """Run the harness's own client for one task with service["url"]; write one JSON record
        per episode and return that file."""
        result = Path(attempt_dir) / "episodes.jsonl"
        raise NotImplementedError("TODO: context.command(audited_entry([client, '--policy', service['url'], ...], "
                                  "attempt_dir / 'simulator_imports.json'), runtime=self.runtime_id, python=True, "
                                  "cwd=workspace, timeout_seconds=timeout_seconds)")
        return result

    def validate_result(self, path, case):
        rows = read_jsonl(Path(path))
        if len(rows) != case.metadata["episodes"]:
            raise ValueError(f"{{case.id}}: expected {{case.metadata['episodes']}} episodes")
        if any(type(row.get("success")) is not bool for row in rows):
            raise ValueError(f"{{case.id}}: every episode needs a boolean success")

    def evaluate(self, cases, predictions, context):
        rows = [row for prediction in predictions for row in read_jsonl(Path(prediction.outputs["episodes"].uri))]
        success = sum(row["success"] for row in rows) / len(rows)
        write_json(context.run_dir / "native" / "summary.json", {{"success_rate": success}})
        total = sum(definition["episodes"] for definition in self.task_definitions().values())
        return EvaluationResult(metrics={{"success_rate": success}},
                                metadata=self.result_metadata(cases, len(rows), total))
'''


def _service_source(kind, identifier, module, symbol):
    cls = class_name(identifier)
    if kind == "model":
        base = "ModelAdapter"
        body = '    def service_spec(self):\n        return {"endpoint": self.option("base_url"), "served_model": self.option("model")}'
    else:
        base = "HarnessBenchmark"
        body = ('    def execute_task(self, case, service, workspace, attempt_dir, context, timeout_seconds):\n'
                '        raise NotImplementedError("Run the official client against the bound service")')
    package = "worldaakit" if kind == "model" else "worldaakit.harness"
    config = ('    options = {"base_url": Option(str, required=True), "model": Option(str, required=True)}\n'
              if kind == "model" else "")
    return (f"from {package} import {base}\n" + ("from worldaakit import Option\n" if config else "")
            + f"from {module} import {symbol}\n\n\nclass {cls}({base}):\n"
            + f'    id = "{identifier}"\n    protocol = {symbol}\n' + config + "\n" + body + "\n")


def render(kind: str, identifier: str, *, protocol: str | None = None, harness: bool = False,
           judge: bool = False, standalone: bool = False) -> str:
    if kind not in {"model", "benchmark"}:
        raise ValueError("kind must be model or benchmark")
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", identifier):
        raise ValueError(f"an adapter id is lowercase letters, digits, '.' and '-': {identifier!r}")
    if bool(protocol) == bool(harness):
        raise ValueError("give exactly one of a call protocol (" + ", ".join(PROTOCOLS) + ") or --harness")
    if judge and (kind != "benchmark" or harness):
        raise ValueError("--judge applies to a call benchmark")
    if protocol in ("service.openai_chat_completions", "SERVICE_OPENAI_CHAT_COMPLETIONS", "OPENAI_ENDPOINT"):
        protocol = "worldaakit.protocols:SERVICE_OPENAI_CHAT_COMPLETIONS"
    if protocol and ":" in protocol:
        from importlib import import_module

        module, symbol = protocol.split(":", 1)
        if not all(part.isidentifier() for part in module.split(".")) or not symbol.isidentifier():
            raise ValueError("external contracts use package.module:CONSTANT")
        spec = getattr(import_module(module), symbol)
        if not isinstance(spec, protocols.Protocol):
            raise ValueError(f"{protocol} is not a Protocol")
        if spec.kind == "service":
            if judge:
                raise ValueError("--judge applies to a call benchmark")
            return _service_source(kind, identifier, module, symbol)
        source = (model_source(identifier, symbol, spec) if kind == "model"
                  else benchmark_source(identifier, symbol, judge=judge, standalone=standalone, spec=spec))
        return source.replace(f"from worldaakit.protocols import {symbol}", f"from {module} import {symbol}")
    if protocol:
        protocol = next((key for key, p in PROTOCOLS.items() if p.name == protocol), protocol)
    if protocol and protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; choose one of " + ", ".join(PROTOCOLS))
    if harness:
        return (policy_source if kind == "model" else harness_source)(identifier)
    if kind == "model":
        return model_source(identifier, protocol)
    return benchmark_source(identifier, protocol, judge=judge, standalone=standalone)


def scaffold(kind: str, identifier: str, *, protocol: str | None = None, harness: bool = False,
             judge: bool = False, output: str | Path | None = None) -> Path:
    """Write the private judge before the discoverable entry and return the entry path."""
    package_dir = Path(__file__).resolve().parent / f"{kind}s"
    if output is not None:
        path = Path(output).expanduser()
        if path.is_dir():
            path = path / f"{module_name(identifier)}.py"
    else:
        path = package_dir / f"{module_name(identifier)}.py"
    source = render(kind, identifier, protocol=protocol, harness=harness, judge=judge,
                    standalone=judge and path.parent.resolve() != package_dir.resolve())
    files = {}
    if judge:
        backend = path.parent / "_backends" / module_name(identifier) / "judge.py"
        files[backend] = JUDGE_TEMPLATE.read_text(encoding="utf-8")
    files[path] = source
    for target in files:
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"{target} exists; choose another id or remove it first")
    with ExitStack() as rollback:
        for target, content in files.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8") as stream:
                rollback.callback(target.unlink, missing_ok=True)
                stream.write(content)
        rollback.pop_all()
    return path


__all__ = ["PROTOCOLS", "class_name", "module_name", "render", "scaffold"]
