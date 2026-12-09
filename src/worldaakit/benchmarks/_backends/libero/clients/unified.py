"""One independently audited unified LIBERO episode, served through public ports."""
import argparse
import json
import math
from collections import deque
from pathlib import Path

from worldaakit.api.channel import connect
from worldaakit.harness.audit import checkpoint
from worldaakit.harness.episodes import digest
from worldaakit.io import digest_file, stable_hash, write_json

from .. import unified as protocol


def sampling_state(policy, restore=None):
    mode = policy.endpoint.get("constraints", {}).get("policy_rng")
    if mode == "per_call_seed":
        return {"mode": mode}
    if not mode:
        return {"mode": "unavailable"}
    return policy.sampling_state(restore)


class Actions:
    """Execute canonical OSC actions until the benchmark's next replanning step."""

    def __init__(self, policy, interface, replan):
        self.policy, self.interface, self.replan = policy, interface, replan
        self.queue, self.queries = deque(), []
        self.steps = 0

    def __call__(self, observation, prompt):
        import numpy as np

        if not self.queue:
            inputs = {
                "image": observation["agentview_image"][::-1, ::-1],
                "wrist_image": observation["robot0_eye_in_hand_image"][::-1, ::-1],
                "eef_pos": observation["robot0_eef_pos"].tolist(),
                "eef_quat": observation["robot0_eef_quat"].tolist(),
                "gripper_qpos": observation["robot0_gripper_qpos"].tolist(),
                "prompt": prompt,
            }
            if "joint_pos" in self.policy.info["inputs"]:  # the arm joint angles, for a policy that reads them
                inputs["joint_pos"] = observation["robot0_joint_pos"].tolist()
            actions = np.asarray(self.policy.invoke(inputs)["actions"])
            if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError("expected a nonempty chunk of 7D OSC actions")
            native = actions[:self.replan].tolist()
            self.queue.extend(native)
            self.queries.append({
                "policy_step": self.steps, "actions": actions.tolist(),
                "actions_sha256": digest(actions.tolist()), "native_actions_sha256": digest(native),
                "native_actions": native, "policy": self.policy.provenance,
                "observation_sha256": stable_hash({key: protocol.array_hash(observation[key])
                    for key in sorted(observation) if key.endswith("_image") or key.startswith("robot0_")}),
            })
        self.steps += 1
        return self.queue.popleft()


def validate_manifest(manifest, task, count, *, root_seed=None):
    body = {key: value for key, value in manifest.items() if key != "sha256"}
    if (manifest.get("sha256") != stable_hash(body) or manifest.get("task") != task
            or len(manifest.get("states", [])) != count
            or manifest.get("seeds") != [protocol.episode_seed(task, i, root_seed=root_seed) for i in range(count)]
            or not manifest.get("bddl_sha256")):
        raise ValueError("unified LIBERO initial-state population changed")


def parse_result(value, *, task, definition, interface, identity=None):
    source = "checkpoint" if isinstance(value, dict) else str(value)
    value = value if isinstance(value, dict) else json.loads(Path(value).read_text())
    count, start = definition["episodes"], definition.get("episode_start", 0)
    total = definition.get("total_episodes", count)
    wait_steps = definition.get("num_steps_wait", protocol.SETTINGS["num_steps_wait"])
    max_steps = definition.get("max_steps", protocol.SETTINGS["max_steps"])
    root_seed = definition.get("seed", protocol.SETTINGS["seed"])
    expected_protocol = protocol.effective_settings({
        "seed": root_seed,
        "episodes": total,
        "num_steps_wait": wait_steps,
        "max_steps": max_steps,
    })
    expected = {key: data for key, data in definition.items() if key not in ("episodes", "episode_start", "total_episodes")}
    actual = {key: data for key, data in value["definition"].items() if key != "episodes"}
    if (value.get("task") != task or expected != actual or value.get("protocol") != expected_protocol
            or value.get("interface") != interface or value["definition"]["episodes"] != total):
        raise ValueError("unified LIBERO task or protocol changed")
    declared = value["identity"]
    if identity is not None and declared != identity:
        raise ValueError("unified LIBERO source, assets, runtime or model identity changed")
    required = ("policy", "source_revision", "simulator_source", "assets_sha256", "worker_sha256", "runtime_freeze_sha256")
    if any(not declared.get(key) for key in required):
        raise ValueError("unified LIBERO lacks verified source/model identity")
    runtime = value["runtime"]
    if (runtime["python"][:2] != protocol.SETTINGS["python"] or runtime["packages"] != protocol.SETTINGS["packages"]
            or runtime.get("action_packages") != protocol.ACTION_PACKAGES):
        raise ValueError("unified LIBERO physics runtime differs")
    manifest = value["manifest"]
    validate_manifest(manifest, task, total, root_seed=root_seed)
    if len(value["records"]) != count:
        raise ValueError("unified LIBERO episode coverage differs")
    rows, previous = [], None
    replan = definition["replan_steps"]
    for index, record in enumerate(value["records"], start):
        if (type(record.get("episode_index")) is not int or record["episode_index"] != index
                or record.get("initial_state_sha256") != manifest["states"][index]
                or record.get("seed") != manifest["seeds"][index]):
            raise ValueError("unified LIBERO episode index, state or seed changed")
        protocol.validate_episode(record, wait_steps=wait_steps, max_steps=max_steps)
        for name in ("rng_before", "rng_after"):
            if not record.get(name) or record[name + "_sha256"] != digest(record[name]):
                raise ValueError("unified LIBERO policy sampling state changed")
        if previous is not None and previous != record["rng_before_sha256"]:
            raise ValueError("unified LIBERO policy RNG sequence is discontinuous")
        previous = record["rng_after_sha256"]
        trace = [json.loads(line) for line in Path(record["trace"]).read_text().splitlines()][wait_steps:]
        queries = record["queries"]
        begin = 0
        for query in queries:
            policy = query["policy"]
            if (query["policy_step"] != begin or query["observation_sha256"] != trace[begin]["observation_sha256"]
                    or policy.get("model") != declared["policy"]["id"]
                    or not query["actions"]):
                raise ValueError("unified LIBERO query source differs")
            native = query["native_actions"]
            width = 7
            if (query["actions_sha256"] != digest(query["actions"])
                    or query["native_actions_sha256"] != digest(native) or native != query["actions"][:replan]
                    or any(len(action) != width or any(type(x) not in (int, float) or not math.isfinite(x) for x in action)
                           for action in query["actions"])):
                raise ValueError("unified LIBERO action answer or projection changed")
            used = trace[begin:begin + len(native)]
            if [row["action"] for row in used] != native[:len(used)]:
                raise ValueError("unified LIBERO executed actions differ from policy answer")
            begin += len(used)
        if begin != len(trace):
            raise ValueError("unified LIBERO query coverage differs")
        rows.append({"task": task, "suite": definition["suite"], "task_name": definition["task_name"],
                     "episode_id": f"{task}/{index}", "init_state_index": index, "seed": record["seed"],
                     "success": record["success"], "policy_steps": record["policy_steps"],
                     "env_steps": record["env_steps"], "manifest_sha256": manifest["sha256"], "source": source})
    successes = sum(row["success"] for row in rows)
    if (type(value.get("successes")) is not int or value["successes"] != successes
            or value.get("success_rate") != successes / count):
        raise ValueError("unified LIBERO aggregate disagrees with native episodes")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--episode", type=int)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    definition = request["definition"]
    wait_steps = definition.get("num_steps_wait", protocol.SETTINGS["num_steps_wait"])
    max_steps = definition.get("max_steps", protocol.SETTINGS["max_steps"])
    root_seed = definition.get("seed", protocol.SETTINGS["seed"])
    out = Path(request["output"])
    checkpoint("client_start")
    runtime = protocol.check_runtime()
    from libero.libero import benchmark, get_libero_path

    suite = benchmark.get_benchmark_dict()[definition["suite"]]()
    task = suite.get_task(definition["task_index"])
    states = suite.get_task_init_states(definition["task_index"])[:definition["episodes"]]
    if task.name != definition["task_name"] or len(states) != definition["episodes"]:
        raise ValueError("official LIBERO task/state population differs")
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    manifest = {
        "task": request["task"],
        "states": [protocol.array_hash(state) for state in states],
        "bddl_sha256": digest_file(bddl),
        "seeds": [protocol.episode_seed(request["task"], i, root_seed=root_seed) for i in range(len(states))],
    }
    manifest["sha256"] = stable_hash(manifest)
    if args.episode is None:
        write_json(out / "manifest.json", manifest)
        return
    if manifest != json.loads((out / "manifest.json").read_text()):
        raise ValueError("official initial states changed after manifest preparation")
    index = args.episode
    if not 0 <= index < len(states):
        raise ValueError("episode index outside declared population")
    seed = manifest["seeds"][index]
    from libero.libero.envs import OffScreenRenderEnv

    with connect(request["policy"]) as policy:
        if policy.model != request["identity"]["policy"]:
            raise ValueError("policy channel identity changed")
        if policy.endpoint.get("constraints", {}).get("policy_rng") in (None, "per_call_seed"):
            policy.reset(f"{request['task']}/{index}")
        before = sampling_state(policy)
        actions = Actions(policy, request["interface"], definition["replan_steps"])
        horizon = max(1000, wait_steps + max_steps + 50)
        env = protocol.EnvironmentRNG(seed).call(
            OffScreenRenderEnv,
            bddl_file_name=str(bddl),
            camera_names=protocol.SETTINGS["cameras"],
            camera_heights=256,
            camera_widths=256,
            camera_depths=False,
            control_freq=20,
            horizon=horizon,
        )
        try:
            if env.env.control_freq != 20 or env.env.robots[0].controller.name != "OSC_POSE":
                raise ValueError("LIBERO control contract differs")
            record = protocol.run_episode(
                env,
                actions,
                states[index],
                str(task.language),
                seed,
                out / f"trace-{index:03d}.jsonl",
                wait_steps=wait_steps,
                max_steps=max_steps,
            )
        finally:
            env.close()
        after = sampling_state(policy)
    record.update(
        episode_index=index,
        seed=seed,
        initial_state_sha256=manifest["states"][index],
        rng_before=before,
        rng_after=after,
        rng_before_sha256=digest(before),
        rng_after_sha256=digest(after),
        queries=actions.queries,
    )
    value = {
        "task": request["task"],
        "definition": definition,
        "protocol": protocol.effective_settings(definition),
        "interface": request["interface"],
        "identity": request["identity"],
        "manifest": manifest,
        "runtime": runtime,
        "records": [record],
        "successes": int(record["success"]),
        "success_rate": float(record["success"]),
    }
    parse_result(
        value,
        task=request["task"],
        interface=request["interface"],
        identity=request["identity"],
        definition={**definition, "episodes": 1, "total_episodes": definition["episodes"], "episode_start": index},
    )
    checkpoint("episode_complete")
    write_json(out / f"episode-{index:03d}.json", value)


if __name__ == "__main__":
    main()
