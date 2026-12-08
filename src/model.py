"""Explicit evidence API. Model parameter names remain checkpoint-compatible."""
import importlib.util
from pathlib import Path
import numpy as np
import torch
from breastreason.bilateral_selection.modeling import RelevanceHead, gathered
from breastreason.bilateral_selection.selectors import token_grid
from .matching import Matcher, TargetFusion
from .selection import select


def attach(model, config, stage='sft'):
    """Add paper modules to an ORIGINAL Qwen model, not a historical initializer."""
    config.validate()
    if any(hasattr(model, key) for key in ('evidence', 'target_fusion', 'lesion_relevance', 'target_aux')):
        raise ValueError('Refusing double initialization or historical auxiliary architecture')
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith('visual.'))
    # This standalone historical utility has no trainer imports/global patches.
    path = Path(__file__).resolve().parents[3]/'scripts/diagnosis_lora_adapter.py'
    spec = importlib.util.spec_from_file_location('_besr_legacy_lora', path)
    lora = importlib.util.module_from_spec(spec); spec.loader.exec_module(lora)
    lora.inject(model, dict(r=config.lora_rank, lora_alpha=config.lora_alpha,
                           lora_dropout=config.lora_dropout, bias='none',
                           target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))
    device = next(model.parameters()).device; dimension = model.config.hidden_size
    model.add_module('evidence', Matcher(dimension, config.projection_dimension).to(device))
    model.add_module('target_fusion', TargetFusion(dimension, config.enhancement_hidden).to(device))
    model.add_module('lesion_relevance', RelevanceHead(dimension).to(device))
    return set_stage(model, stage)


def set_stage(model, stage):
    if stage not in ('sft', 'grpo', 'inference'):
        raise ValueError(stage)
    inventory = []
    for name, parameter in model.named_parameters():
        adapter = name.startswith('model.layers.') and name.endswith(('.lora_A', '.lora_B'))
        visual = name.startswith(('visual.', 'evidence.', 'target_fusion.', 'lesion_relevance.'))
        trainable = stage != 'inference' and (adapter or stage == 'sft' and visual)
        parameter.requires_grad_(trainable)
        if not trainable:
            parameter.grad = None
        inventory.append(dict(name=name, shape=list(parameter.shape), count=parameter.numel(), trainable=trainable))
    if stage != 'sft':
        model.eval()  # no stochastic dropout during rollouts/reward probes
    return inventory


def encode_pair(model, inputs):
    """Same weights, independent image passes; no thumbnails or crop branch."""
    grids = inputs['image_grid_thw']
    if len(grids) != 2:
        raise ValueError('A same-projection target/reference pair is required')
    values = inputs['pixel_values']; offset = 0; features = []
    for grid in grids:
        count = int(grid.prod())
        features.append(model.visual(values[offset:offset+count].to(model.visual.dtype), grid_thw=grid[None]))
        offset += count
    if offset != len(values):
        raise ValueError('Pixel patch count disagrees with original image grids')
    return torch.cat(features), token_grid(grids.detach().cpu().tolist())


def enhance(model, raw, grid, chest_edges, config):
    with torch.autocast(raw.device.type, enabled=False):
        match = model.evidence(raw.float(), grid, chest_edges, config)
        target = model.target_fusion(raw, match)
    mixed = torch.cat((target, raw[match['reference']]), 0)
    return mixed, match


def evidence(model, raw, grid, chest_edges, config):
    """Called once per input; no annotation or answer argument exists."""
    mixed, match = enhance(model, raw, grid, chest_edges, config)
    nt = len(match['target'])
    scores = model.lesion_relevance(mixed[:nt])
    probabilities = match['probabilities'].coalesce().detach().cpu()
    xy = probabilities.indices().numpy(); p = probabilities.values().numpy()
    edges = [(int(t), int(r)+nt, float(value)) for t, r, value in zip(xy[0], xy[1], p)]
    selected, report = select(scores.detach().float().cpu().numpy(), grid, edges,
                              match['confidence'].detach().cpu().numpy(), config)
    report.update(encoder_visual_tokens=len(raw), reference_encoded=True,
                  reference_decoder_tokens=report['per_image'][1],
                  contextualized_features=True, original_positions=True)
    return mixed, scores, selected, report, match


def fixed_prefix(model, inputs, mixed, selected):
    prefix, _, layout = gathered(model, inputs, mixed, selected)
    prefix = {key: value.detach() for key, value in prefix.items()}
    if layout['decoder_sequence_tokens'] != layout['original_sequence_tokens']-len(mixed)+len(selected):
        raise ValueError('Decoder did not receive the physically shortened sequence')
    return prefix, layout


def load_adapter_checked(model, path, *, allow_legacy_auxiliary=False):
    """Strict shape/key checks; legacy auxiliary heads require explicit consent.

    This transfers compatible weights, NOT certification of the old training
    recipe or paper result. Stage must be SFT when loading an SFT adapter.
    """
    payload = torch.load(path, map_location='cpu', weights_only=True)
    state = payload['state_dict']; expected = {n:p for n,p in model.named_parameters() if p.requires_grad}
    extra = set(state)-set(expected); missing = set(expected)-set(state)
    allowed = allow_legacy_auxiliary and all(n.startswith('target_aux.') for n in extra)
    if missing or extra and not allowed:
        raise ValueError(f'Checkpoint key mismatch; missing={sorted(missing)}, extra={sorted(extra)}')
    for name, p in expected.items():
        if state[name].shape != p.shape:
            raise ValueError('Checkpoint shape mismatch: '+name)
    with torch.no_grad():
        for name, p in expected.items():
            p.copy_(state[name].to(p))
    return dict(metadata=payload.get('metadata'), ignored_legacy_auxiliary_keys=sorted(extra),
                paper_recipe_certified=False)
