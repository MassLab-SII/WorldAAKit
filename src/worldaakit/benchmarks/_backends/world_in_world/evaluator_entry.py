"""Run the pinned World-in-World evaluator inside the solver's working tree.

Executed with the World-in-World runtime's Python and the materialized source as the
working directory. It constructs ``downstream.evaluator.Evaluator`` directly so that AR
scores every episode the solver ran (the pinned CLI defaults to its ``Hard`` subset)
and so the A-EQA scorer key comes from an environment variable, never the command line.
This file imports nothing from worldaakit.
"""

import argparse
import os
import sys

DATASET_ARGS = {"AR": None, "IGNav": "144", "AEQA": "184"}
OPENAI = "https://api.openai.com/v1"
BLIND_RESULTS = ("subtrees/open-eqa/data/results/AEQA_blind/"
                 "open-eqa-184-Qwen--Qwen2.5-VL-72B-Instruct-AWQ-1234.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(DATASET_ARGS))
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--dataset-args", help="override the pinned dataset scope")
    parser.add_argument("--service", default="openai", choices=("openai", "vllm", "sglang"))
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--host", default="localhost:8000")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    args = parser.parse_args(argv)

    key, base_url = "XXXXX", OPENAI
    if args.task == "AEQA":
        if args.service == "openai":
            key = os.environ.get(args.api_key_env, "")
            if not key:
                raise SystemExit(f"A-EQA scoring with the openai service needs the key in ${args.api_key_env}")
        else:
            base_url = f"http://{args.host}/v1"

    sys.path.insert(0, os.getcwd())
    from downstream.evaluator import Evaluator

    Evaluator(
        scorer_args={"openai_key": key, "openai_model": args.model,
                     "openai_base_url": base_url, "diff_retry_setting": False},
        saver_args={"parallel_ith": None, "parallel_total": None,
                    "exp_id": args.exp_id, "task": args.task},
        dataset_args=args.dataset_args if args.dataset_args is not None else DATASET_ARGS[args.task],
        blind_result_path=BLIND_RESULTS if args.task == "AEQA" else "",
    ).run()


if __name__ == "__main__":
    main()
