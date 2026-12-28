"""Small helpers for exercising model parameter translation without weights."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

from worldaakit.contracts import Artifact, Request
from worldaakit.io import read_json, write_json


def as_request(row):
    if isinstance(row, Request):
        return row
    inputs = {key: Artifact(type_id=value.get("type_id", "core.image" if key == "image" else "core.text"),
                           data=value.get("data"), uri=value.get("uri"))
              for key, value in row.get("inputs", {}).items()}
    endpoint = row.get("endpoint", "i2v" if "image" in inputs else "t2v")
    return Request(id=row.get("id"), case_id=row.get("case_id", "case"), endpoint=endpoint,
                   inputs=inputs, parameters=row.get("parameters", {}),
                   outputs=tuple(row.get("outputs", ("image",) if endpoint == "t2i" else ("video",))))


def model_call(arguments, generate_batch):
    job = read_json(arguments[arguments.index("--job") + 1])
    payload = job["payload"]
    module, _, name = payload["adapter"].partition(":")
    model = getattr(import_module(module), name)(payload["options"])
    context = SimpleNamespace(
        **{key: Path(job["context"][key]) for key in ("run_dir", "work_dir")}, rank=0)
    requests = tuple(Request.from_dict(row) for row in payload["inputs"])
    model.start(context)
    try:
        # Existing fake exporters consume dictionaries; this is test data only.
        rows = [{**request.to_dict(), "output_path": str(model._output_path(model._batch_directory(), request))}
                for request in requests]
        with TemporaryDirectory() as directory:
            generate_batch({"model": {"id": model.id, "checkpoint": model.options["checkpoint"],
                                      "options": model.options},
                            "requests": rows, "responses": str(Path(directory) / "fake.json")})
        model._load_generator = lambda request: lambda request, output: None
        bundles = model.invoke_many(requests)
    finally:
        model.close()
    write_json(job["result"], {"protocol": job["protocol"], "call_id": job["call_id"],
                              "status": "completed", "value": [bundle.to_dict() for bundle in bundles]})


class FakeContext:
    def __init__(self, root: Path, callback):
        self.run_dir = root
        self.model_spec = SimpleNamespace(id="fixture-model")
        self.callback = callback
        self.commands = []
        self.progress = []

    def report_progress(self, completed, total=None, **kwargs):
        self.progress.append((completed, total, kwargs))

    def command(self, arguments, **kwargs):
        self.commands.append((arguments, kwargs))
        return self.callback(arguments, kwargs)

    def call(self, target, payload, **kwargs):
        self.commands.append((target, kwargs))
        return self.callback(payload, kwargs)
