"""Frozen public baselines and protocol identifiers."""

CODE_COMMIT = "28fc3bcfbd4d162594c8e4bad866b694d9b035aa"
DATASET_REVISION = "31ca5db7bc5ccfc3033a1075efc7858e783c6203"
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
PAPER_ID = "arXiv:2604.05015v1"

SAMPLER_VERSION = "official-inner-points-v1"

PROTOCOL_NOSUB = "qwen25_7b_64f_nosub_official"
PROTOCOL_CONCAT = "qwen25_7b_64f_concat_official"
PROTOCOL_INTERLEAVE = "qwen25_7b_64f_interleave_standalone"

FULL_SELECTION = "full3200"
CANARY_SELECTION = "canary_v16_q64"
PILOT_SELECTION = "pilot_v80_q320"

PAPER_ANCHORS = {
    PROTOCOL_CONCAT: {
        "non_lin": 14.4,
        "L1": 20.0,
        "L2": 13.0,
        "L3": 12.1,
        "consistency": 13.7,
        "coherence": 15.6,
        "avg_acc": 30.9,
    },
    PROTOCOL_NOSUB: {
        "non_lin": 10.3,
        "L1": 14.7,
        "L2": 9.3,
        "L3": 8.4,
        "consistency": 11.1,
        "coherence": 8.8,
        "avg_acc": 25.3,
    },
}

