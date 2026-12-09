"""Map published V3 config names to names read by the bundled HF implementation.

The original checkpoint and its code stay unchanged. Assertions inspect tensor
shapes before setting aliases; strict model loading must still have no missing
or mismatched reasoner weights.
"""
import json
from safetensors import safe_open
from transformers import AutoConfig


def load_config(weights):
    raw=json.loads((weights/'config.json').read_text())
    mapping={'moe_intermediate_size':'expert_hidden_dim','moe_topk':'num_experts_per_tok','moe_layer_num_skipped':'first_k_dense_replace','num_shared_expert':'num_shared_experts','use_qk_norm':'qk_norm'}
    aliases={target:raw[source] for target,source in mapping.items()}
    index=json.loads((weights/'model.safetensors.index.json').read_text())['weight_map']
    shape_checks={}
    for key,expected in {
        'model.layers.1.mlp.experts.0.gate_proj.weight':[raw['expert_hidden_dim'],raw['hidden_size']],
        'model.layers.0.mlp.gate_proj.weight':[raw['intermediate_size'],raw['hidden_size']],
        'model.layers.1.mlp.router.gate.weight':[raw['num_experts'],raw['hidden_size']],
        'model.layers.0.self_attn.q_norm.weight':[raw['head_dim']],
    }.items():
        with safe_open(weights/index[key],framework='pt',device='cpu') as f:
            shape=f.get_slice(key).get_shape()
        assert shape==expected,(key,shape,expected)
        shape_checks[key]=shape
    cfg=AutoConfig.from_pretrained(weights,trust_remote_code=True,local_files_only=True,**aliases)
    # This composite config delegates normal setattr to text_config, while its
    # loader reads the outer _name_or_path. Set the outer metadata explicitly.
    object.__setattr__(cfg,'_name_or_path',str(weights.resolve()))
    # The bundled forward reads this flag, but neither the released JSON nor
    # the configuration class defines it. Keep the loaded BF16 output head.
    cfg.enable_lm_head_fp32=False
    key_mapping={r'\.mlp\.router\.gate\.':'.mlp.gate.wg.',r'\.self_attn\.q_norm\.':'.self_attn.query_layernorm.',r'\.self_attn\.k_norm\.':'.self_attn.key_layernorm.'}
    return cfg,{'aliases':aliases,'source_fields':mapping,'verified_weight_shapes':shape_checks,'key_mapping':key_mapping,'runtime_defaults':{'enable_lm_head_fp32':False},'checkpoint_modified':False}
