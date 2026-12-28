from worldaakit.contracts import Artifact, ArtifactBundle


def predictions(cases, root, *, content=b"video"):
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for case in cases:
        path = root / f"{case.id}.mp4"
        path.write_bytes(content + case.id.encode())
        out.append(ArtifactBundle(request_id="r-" + case.id, case_id=case.id,
                                  outputs={"video": Artifact.file("core.video", path)}, provenance={"model": "m"}))
    return out


def options(bench, **extra):
    return {"data": str(bench.data), "export_name": "Model-1.0", **extra}


def judged(bench, **extra):
    return options(bench, judge_model=str(bench.root / "judge"), **extra)
