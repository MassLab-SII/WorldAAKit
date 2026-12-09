# VBench2 source at fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490; see THIRD-PARTY-NOTICES.md.
# Changes: offline assets, batched Gram features and explicit variable-length frame alignment.
import torch
from torchvision.models import vgg19
from torch import nn
from .utils import get_frames
from .utils import load_dimension_info
from tqdm import tqdm


class VGG(nn.Module):
    def __init__(self, checkpoint):
        super(VGG, self).__init__()
        from ._models import local_file
        model = vgg19(weights=None)
        model.load_state_dict(torch.load(local_file(checkpoint, 'VGG19 checkpoint'), map_location='cpu', weights_only=True))
        self.features = model.features.eval()

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in {0, 5, 10, 19, 28, 30}:
                # Store Gram matrices instead of full style activations. This
                # preserves the official loss while bounding 20-video memory.
                feature = x.detach().cpu()
                features.append(feature if i == 30 else gram_matrix(feature))
        return features

def gram_matrix(tensor):
    batch_size, channels, height, width = tensor.shape
    features = tensor.view(batch_size, channels, -1)
    gram = torch.bmm(features, features.transpose(1,2))  
    gram = gram / (channels * height * width)
    return gram

def content_loss(content, target_content):
    return torch.mean(torch.abs(content - target_content))

def style_loss(style, target_style):
    return torch.mean(torch.abs(style - target_style))

def align_temporal_features(style_features, content_features):
    """Uniformly sample unequal sequences to the shortest video in the group.

    Equal-length groups retain every frame and the original pairwise metric.
    This extends the upstream scorer, which assumes identical frame counts.
    """
    counts = [feature.shape[0] for feature in content_features]
    frames = min(counts)
    if frames < 1:
        raise ValueError('Diversity requires at least one decoded frame per video')
    if len(set(counts)) == 1:
        return style_features, content_features, None
    styles, contents = [], []
    for style, content, count in zip(style_features, content_features, counts):
        if count == frames:
            styles.append(style)
            contents.append(content)
            continue
        indices = torch.linspace(0, count - 1, frames).round().long()
        styles.append([feature.index_select(0, indices) for feature in style])
        contents.append(content.index_select(0, indices))
    return styles, contents, {
        'method': 'uniform_to_shortest',
        'target_frames': frames,
        'original_frame_counts': counts,
    }

def evaluate(style_features, content_features):
    content_diversity = 0
    style_diversity = 0
    len_seed = len(content_features)
    for i in range(len_seed):
        for j in range(i+1, len_seed):
            content_diversity += content_loss(content_features[i], content_features[j])
            for k in range(5):
                style_diversity += style_loss(style_features[i][k], style_features[j][k])
    content_diversity/=(0.5*len_seed*(len_seed-1))
    style_diversity/=(2.5*len_seed*(len_seed-1))
    diversity=(content_diversity+1000*style_diversity)/2
    return content_diversity, 1000*style_diversity, diversity / 17.712 # Empirical maximum

def Diversity(prompt_dict_ls, model, device):
    final_score=0
    processed_json=[]
    for prompt_dict in tqdm(prompt_dict_ls):
        video_paths = prompt_dict['video_list']
        if len(video_paths) < 2:
            raise ValueError('Diversity requires at least two videos per prompt')
        style_features=[]
        content_features=[]
        for video_path in video_paths:
            frames=get_frames(video_path)
            frames=torch.cat(frames, dim=0)
            with torch.no_grad():
                batches = [model(batch.to(device)) for batch in frames.split(8)]
                features = [torch.cat(layer) for layer in zip(*batches)]
            style=features[:5] 
            content=features[5]
            style_features.append(style)
            content_features.append(content)
            del style, content, frames, batches, features
            torch.cuda.empty_cache()

        style_features, content_features, alignment = align_temporal_features(style_features, content_features)
        content_diversity, style_diversity, diversity=evaluate(style_features, content_features)
        diversity = torch.clamp(diversity, min=0, max=1)
        new_item={
                'video_path':video_paths[0],
                'video_results':diversity.tolist()
            }
        if alignment is not None:
            new_item['temporal_alignment'] = {
                **alignment,
                'video_paths': video_paths,
            }
        processed_json.append(new_item)
        final_score+=diversity
    return final_score/len(prompt_dict_ls), processed_json

def compute_diversity(json_dir, device, submodules_dict, **kwargs):
    _, prompt_dict_ls = load_dimension_info(json_dir, dimension='diversity', lang='en')
    model = VGG(submodules_dict.get('vgg19_checkpoint')).to(device)
    
    all_results, video_results = Diversity(prompt_dict_ls, model, device)
    all_results = sum([d['video_results'] for d in video_results]) / len(video_results)
    return all_results, video_results
