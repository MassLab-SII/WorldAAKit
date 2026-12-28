"""The chat route runs the reference RoboProbe controller inside the simulator."""
import hashlib
import json
import shutil
from pathlib import Path

from worldaakit.harness.benchmark import gpu_ids
from worldaakit.io import digest_file
from worldaakit.options import Option
from worldaakit.protocols import CHAT
from . import HERE as ROBOPROBE, agent as _roboprobe


class RoboProbeRoute:
    contract = CHAT.flags("image", "multi_image", "interleaved", "multi_turn", "tools", "usage")
    options = {
        'roboprobe_source': Option(path=True, description="the RoboProbe reference checkout at REFERENCE_COMMIT"),
        'roboprobe_manifest': Option(path=True, description="sha256 of every reference file the scaffold runs"),
        'diagnostic_programs': Option(path=True),
        'execution_profile': Option(str, default="reference", choices=_roboprobe.EXECUTION_PROFILES),
    }
    default_action_type = "joint"
    REFERENCE_COMMIT = "52300752080325086095854e01977a8cf281b684"
    PACKAGE = "MassWorld_RoboProbe"
    CONTROLLER = ("agent.py", "tracking.py", "diagnostics.py")

    def __init__(self, options=None):
        super().__init__(options)
        if self.option("execution_profile") == "diagnostic_half_step" and not self.options.get("diagnostic_programs"):
            raise ValueError("execution_profile diagnostic_half_step requires diagnostic_programs")

    def task_definitions(self):
        if self.options.get("action_type", "joint") != "joint" or self.options.get("num_envs", 1) != 1:
            raise ValueError("the RoboProbe scaffold executes joint actions in one native environment")
        return super().task_definitions()

    def num_envs(self):
        return 1

    def required_gpus(self):
        return 1  # the chat model is an API; only the simulator needs a GPU

    def model_gpu(self):
        return gpu_ids([self.options.get("simulator_gpu", 1)])[0]

    def render_fix(self, context):
        return True

    def scaffold(self):
        """What identifies the scaffold: the verified reference files and this harness's driver."""
        return {"reference_commit": self.REFERENCE_COMMIT,
                "reference_manifest_sha256": digest_file(self.path("roboprobe_manifest")),
                "execution_profile": self.options.get("execution_profile", "reference"),
                "driver": {name: digest_file(ROBOPROBE / name) for name in self.CONTROLLER},
                "diagnostic_programs_sha256": digest_file(self.path("diagnostic_programs"))
                if self.options.get("diagnostic_programs") else None}

    def install_policy(self, case, service, context, root):
        """The byte-verified RoboProbe packages and utils, and a package running them with the
        lane's chat model."""
        self.clear_packages(root)
        reference = self.path("roboprobe_source").resolve()
        expected = json.loads(self.path("roboprobe_manifest").read_text())
        for relative, digest in expected.items():
            if hashlib.sha256((reference / relative).read_bytes()).hexdigest() != digest:
                raise ValueError("pinned RoboProbe source changed: " + relative)
        for name in ("RoboDojo_Agent_L3_Inspect", "RoboDojo_Agent_L3_Inspect_EEF"):
            shutil.copytree(reference / "policy" / name, root / "policy" / name)
        for name in ("live_frames.py", "openai_responses.py", "model_template.py"):
            shutil.copy2(reference / "utils" / name, root / "utils" / name)
        shutil.copy2(reference / "LICENSE", root / "ROBOPROBE_LICENSE")
        (root / "roboprobe-source-proof.json").write_text(json.dumps({"commit": self.REFERENCE_COMMIT,
                                                                      "files": expected}, indent=2))
        package = root / "policy" / self.PACKAGE
        package.mkdir()
        (package / "__init__.py").write_text("")
        shutil.copy2(reference / "policy/RoboDojo_Agent_L3_Inspect_EEF/deploy.yml", package / "deploy.yml")
        # The reference agent runs with the task's evaluation seed.
        self.write_deploy(case, package / "deploy.yml", policy_name=self.PACKAGE, eval_batch=False,
                          seed=case.metadata["seed"])
        (package / "scaffold.json").write_text(json.dumps({
            "policy": service["url"], "model": service["model"]["id"],
            "trace_dir": str(Path(context.work_dir) / "roboprobe-traces"),
            "diagnostic_programs": str(self.path("diagnostic_programs")) if self.options.get("diagnostic_programs") else None,
            "execution_profile": self.options.get("execution_profile", "reference")}, indent=2))
        module = _roboprobe.__name__
        (package / "deploy.py").write_text(
            "from pathlib import Path\n"
            f"from {module} import eval_one_episode as _run\n"
            "_SCAFFOLD = str(Path(__file__).with_name('scaffold.json'))\n"
            "def eval_one_episode(TASK_ENV,model_client):\n    return _run(TASK_ENV,model_client,_SCAFFOLD)\n"
            "def eval_one_episode_batch(TASK_ENV,model_client):\n    return eval_one_episode(TASK_ENV,model_client)\n")
        return self.PACKAGE

    def policy_record(self, service, context):
        return {"policy": service["model"], "scaffold": self.scaffold()}

    def recovery_lane(self, service, context, name):
        # A fresh controller does not restore the external chat service's sampling state.
        # The reference requests have no per-call seed; keep their parameters unchanged.
        raise ValueError("RoboProbe does not expose recoverable chat sampling state; batch_cache_dir is unsupported")
