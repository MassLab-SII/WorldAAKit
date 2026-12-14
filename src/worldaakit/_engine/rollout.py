"""Default episode scheduling; benchmarks retain interaction and scoring rules.

Episodes run on lanes. A lane owns one model instance (its own process when the model
is isolated) and one benchmark instance (its own process when the benchmark declares a
runtime). The ``lanes`` option is a count, or a list of ``{"gpu": ..., "model": {...}}``
mappings that pin each lane to a device and override runtime-scoped model options such
as a policy server address.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..contracts import ArtifactBundle, Case, Endpoint
from .cache import check_artifacts, completion_files, option_scopes, seal_artifacts
from .invocation import InvocationError, execution_spec, gpu_ids
from ..interaction import BoundModel
from ..io import read_json, stable_hash, write_json
from ..paths import active_roots
from .planner import Binding
from .sessions import BenchmarkSession, ModelSession
from .runtime import RuntimeCancelled


def _rollout(benchmark, case, model, context, *, records, previous, configuration):
    """One episode: the benchmark's own ``rollout`` or its ``turns`` driven with turn replay."""
    from ..adapter import BenchmarkAdapter
    from ..interaction import InteractionRunner

    if type(benchmark).rollout is not BenchmarkAdapter.rollout:
        return benchmark.rollout(case, model, context)
    return InteractionRunner(benchmark, model, context, records=records, previous=previous,
                             configuration=configuration).run(case)


def isolated_rollout(adapter, inputs, context):
    """Worker side of a lane whose benchmark runs in its own runtime."""
    endpoint = Endpoint.from_value(inputs["endpoint"], id=inputs["endpoint"]["id"])
    binding = Binding(**inputs["binding"])
    session = ModelSession.connect(inputs["session"], endpoint=endpoint, binding=binding,
                                   context=context, benchmark=adapter)
    session.session_id = inputs["session_id"]
    case = Case.from_dict(inputs["case"])
    context.parameters, context.endpoint = dict(inputs["parameters"]), endpoint
    model = BoundModel(session, endpoint=endpoint, binding=binding, benchmark_spec=adapter.run_spec(),
                       case=case, parameters=inputs["parameters"])
    result = _rollout(adapter, case, model, context, records=Path(inputs["records"]),
                      previous=[Path(item) for item in inputs["previous"]],
                      configuration=inputs.get("configuration", ""))
    adapter.validate_prediction(result)
    return result.to_dict()


def lane_specs(benchmark, model):
    """The lanes to run: ``lanes`` as a count or as per-lane ``{"gpu", "model"}`` mappings."""
    value = benchmark.options.get("lanes", 1)
    if type(value) is int:
        if value < 1:
            raise ValueError("rollout lanes must be a positive integer")
        return [{} for _ in range(value)]
    if not isinstance(value, list) or not value or not all(isinstance(item, dict) for item in value):
        raise ValueError("lanes must be a positive integer or a list of {gpu, model} mappings")
    scopes = option_scopes(type(model))
    for item in value:
        if set(item) - {"gpu", "model"}:
            raise ValueError("a lane mapping may only set gpu and model")
        overrides = item.get("model", {})
        if not isinstance(overrides, dict):
            raise ValueError("lane model overrides must be a mapping")
        fixed = sorted(key for key in overrides if scopes.get(key) != "runtime")
        if fixed:
            raise ValueError("a lane may override runtime options of the model only, not " + ", ".join(fixed))
    return value


def lane_cases(cases, specs, pending):
    """The cases each lane runs. Lane j takes ``cases[j::count]``; when a resumed run has only
    some cases left (``pending``), those are dealt first to lanes on different GPUs so they do not
    queue on the few lanes that happened to keep them. Each lane keeps its share, and every case
    runs or is reused exactly as before."""
    count = min(len(specs), len(cases))
    shares = [list(cases[index::count]) for index in range(count)]
    if count < 2 or not pending or len(pending) == len(cases):
        return shares
    by_gpu = {}
    for index in range(count):
        by_gpu.setdefault(str(specs[index].get("gpu", index)), []).append(index)
    order = [lanes[rank] for rank in range(max(map(len, by_gpu.values())))
             for lanes in by_gpu.values() if rank < len(lanes)]
    todo = [case for case in cases if case.id in pending]
    rest = [case for case in cases if case.id not in pending]
    lanes = [[] for _ in range(count)]
    while todo:
        for index in order:
            if todo and len(lanes[index]) < len(shares[index]):
                lanes[index].append(todo.pop(0))
    for index in range(count):
        while len(lanes[index]) < len(shares[index]):
            lanes[index].append(rest.pop(0))
    return lanes


def _lane_models(model, specs):
    """Reserve explicit pins first, then give each automatic lane one replica."""
    overrides = [lane.get("model", {}) for lane in specs]
    reserved = {gpu for opts in overrides if opts.get("gpus") is not None for gpu in gpu_ids(opts["gpus"])}
    spec = execution_spec(model, "predict")
    devices = gpu_ids(spec.gpus) if spec is not None and spec.gpus is not None else ()
    available = [gpu for gpu in devices if gpu not in reserved]
    workers = []
    for opts in overrides:
        options = model.lane_options(opts)
        if devices and "gpus" not in opts:
            size = options.get("gpus_per_worker", spec.gpus_per_replica) if spec.shard else len(devices)
            if type(size) is not int or size < 1:
                raise ValueError("gpus_per_worker must be a positive integer")
            if len(available) < size:
                raise ValueError("rollout lanes exceed the configured model GPU replicas")
            options["gpus"] = ",".join(available[:size])
            del available[:size]
        workers.append(type(model)(options))
    return workers


def run_rollouts(context, benchmark, model, cases, endpoint, binding, parameters, *, previous=(),
                 configuration=""):
    specs = lane_specs(benchmark, model)
    count = min(len(specs), len(cases))
    if not count:
        return ()
    workers = _lane_models(model, specs[:count])
    root = Path(context.run_dir) / "rollouts" / benchmark.id
    previous = tuple(Path(item) for item in previous)
    benchmark_spec = benchmark.run_spec()

    def completion(case):
        return root / "completed" / f"{stable_hash(case.id)}.json"

    reuse = getattr(context, "reuse_results", True)
    available = completion_files(directory / "completed" for directory in (root, *previous)) if reuse else {}

    def recorded(case):
        return case.id in available

    shares = lane_cases(cases, specs, {case.id for case in cases if not recorded(case)})

    def lane(index):
        lane_spec = specs[index]
        lane_context = context.child(root / f"lane-{index:02d}")
        lane_context.parameters, lane_context.endpoint = dict(parameters), endpoint
        # A lane copy derives its own single lane from its device.
        lane_benchmark = type(benchmark)({**{key: value for key, value in benchmark.options.items() if key != "lanes"},
                                          **({"gpu": lane_spec["gpu"]} if "gpu" in lane_spec else {})})
        implementation = workers[index]
        implementation.bound_protocol = lane_benchmark.bound_protocol = binding.protocol
        lane_context.protocol = binding.protocol
        rollout_spec = execution_spec(lane_benchmark, "rollout")
        if rollout_spec is not None and (rollout_spec.shard or rollout_spec.launcher != "python"):
            raise ValueError("generic rollout uses one environment process per lane")
        session = environment = None
        results, errors = [], []
        assigned = shares[index]
        try:
            for case in assigned:
                path = completion(case)
                cached = False
                for candidate in available.get(case.id, ()):
                    try:
                        row = read_json(candidate)
                        check_artifacts(row)
                        result = ArtifactBundle.from_dict(row)
                        benchmark.validate_prediction(result)
                        if result.case_id != case.id:
                            raise ValueError("episode completion identity mismatch")
                        results.append(result)
                        write_json(path, row)
                        cached = True
                        break
                    except (OSError, TypeError, ValueError):
                        pass
                if cached:
                    context.report_progress(len(results), len(assigned), source=f"lane-{index}", unit="episodes")
                    continue
                try:
                    if session is None:
                        session = ModelSession(implementation, lane_context, endpoint=endpoint,
                            binding=binding, benchmark=benchmark, force_process=rollout_spec is not None)
                    session_id = f"lane-{index}:{case.id}"
                    session.reset(session_id)
                    if rollout_spec is None:
                        handle = BoundModel(session, endpoint=endpoint, binding=binding,
                                            benchmark_spec=benchmark_spec, case=case, parameters=parameters)
                        result = _rollout(lane_benchmark, case, handle, lane_context, records=root / "turns",
                                          previous=[directory / "turns" for directory in previous],
                                          configuration=configuration)
                    else:
                        if environment is None:
                            environment = BenchmarkSession(lane_benchmark, lane_context, spec=rollout_spec)
                        result = ArtifactBundle.from_dict(environment.rollout({
                            "case": case.to_dict(), "session": session.descriptor,
                            "session_id": session_id, "endpoint": endpoint.to_dict(),
                            "binding": binding.to_dict(), "parameters": parameters,
                            "work_dir": str(lane_context.work_dir), "records": str(root / "turns"),
                            "previous": [str(directory / "turns") for directory in previous],
                            "configuration": configuration,
                        }))
                    if result.case_id != case.id:
                        raise ValueError("rollout returned an unexpected case ID")
                    benchmark.validate_prediction(result)
                    row = result.to_dict()
                    check_artifacts(row, allow_remote=True)
                    seal_artifacts(row)
                    write_json(path, row)
                    results.append(ArtifactBundle.from_dict(row))
                    context.report_progress(len(results), len(assigned), source=f"lane-{index}", unit="episodes")
                except RuntimeCancelled:
                    for active in (environment, session):
                        if active is not None:
                            active.close(abort=True)
                    environment = session = None
                    raise
                except Exception as error:
                    errors.append(error)
                    # Say it now: the stage raises its lanes' errors only when all of them have ended.
                    report = getattr(context, "log", None)
                    if callable(report):
                        report(f"rollout lane {index}: {case.id} failed ({type(error).__name__}: {str(error)[:300]}); "
                               "the lane goes on with its next case, the stage reports the failure when it ends")
                    for active in (environment, session):
                        if active is not None:
                            active.close(abort=True)
                    environment = session = None
        finally:
            try:
                if environment is not None:
                    environment.close()
            finally:
                if session is not None:
                    session.close()
        return results, errors

    with ThreadPoolExecutor(max_workers=count, initializer=active_roots.set, initargs=(benchmark._path_roots,)) as pool:
        completed = tuple(pool.map(lane, range(count)))
    results = {bundle.case_id: bundle for group, _ in completed for bundle in group}
    errors = [error for _, failures in completed for error in failures]
    ordered = tuple(results[case.id] for case in cases if case.id in results)
    if errors:
        raise InvocationError("; ".join(str(error) for error in errors), predictions=ordered) from errors[0]
    return ordered
