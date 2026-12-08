"""Side-effect-free training building blocks; no historical monkey-patched runners."""
import torch
from .decoder import answer_loss, completion_logps
from .losses import localization_loss, group_advantages, grpo_loss
from .model import encode_pair, evidence
from .rewards import base_reward, attribute_prefix, probe, combine


def sft_objective(model, inputs, chest_edges, groups, region_counts, config):
    """Only paper Eq.10: no historical auxiliary classifier/coverage penalty."""
    raw, grid = encode_pair(model, inputs)
    mixed, scores, selected, selection, _ = evidence(model, raw, grid, chest_edges, config)
    answer, terms, layout = answer_loss(model, inputs, mixed, selected, groups, config)
    location = localization_loss(scores, region_counts)
    total = answer+config.localization_weight*location
    return total, dict(answer=answer, localization=location, fields=terms, selection=selection, layout=layout)


def optimizer(model, config, stage, *, betas, eps, grpo_weight_decay):
    """Undocumented optimizer settings must come from a recorded runtime binding."""
    if stage not in ('sft', 'grpo'):
        raise ValueError(stage)
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=config.sft_lr if stage == 'sft' else config.grpo_lr,
                             weight_decay=config.weight_decay if stage == 'sft' else grpo_weight_decay,
                             betas=betas, eps=eps)


@torch.no_grad()
def candidate_rewards(model, tokenizer, paired, controls, layout, candidates, truth,
                      labels, lesion_types, vocabulary, config, *, attribute_equal):
    """Same rollout policy, same controls, per-candidate generated prefixes.

    Call before ANY optimizer update. Model is in eval mode and scores detach.
    No shared case bonus is inserted into group normalization.
    """
    model.eval()
    if len(candidates) != config.group_size:
        raise ValueError('Expected the configured rollout group')
    versions = [p._version for p in model.parameters()]
    results = []
    for candidate in candidates:
        base = base_reward(candidate['raw'], truth, labels, lesion_types, config,
                           truncated=candidate['truncated'], attribute_equal=attribute_equal)
        scores = None; control_scores = []
        if config.lambda_bilateral and controls and base['valid']:
            text = attribute_prefix(candidate['raw'], labels, lesion_types, vocabulary)
            scores = probe(model, paired, layout, tokenizer, text, labels)
            control_scores = [probe(model, c, layout, tokenizer, text, labels) for c in controls]
        results.append(combine(base, scores, control_scores, labels.index(truth['diagnosis']), config))
    if versions != [p._version for p in model.parameters()]:
        raise ValueError('Policy changed during candidate reward scoring')
    return results


def group_objective(model, paired, layout, candidates, rewards, reference_logps, config, *, epsilon, correction):
    """Frozen SFT-reference scores must be supplied for each sampled completion."""
    if len(candidates) != config.group_size or len(rewards) != len(candidates) or len(reference_logps) != len(candidates):
        raise ValueError('GRPO group mismatch')
    if any(p.requires_grad for n, p in model.named_parameters()
           if not (n.startswith('model.layers.') and n.endswith(('.lora_A', '.lora_B')))):
        raise ValueError('GRPO may train decoder LoRA only')
    advantages = group_advantages([r['reward'] for r in rewards], epsilon=epsilon, correction=correction)
    losses = []
    for candidate, reward, reference, advantage in zip(candidates, rewards, reference_logps, advantages):
        lp = completion_logps(model, paired, layout, candidate['tokens'])
        losses.append(grpo_loss(lp, candidate['old_logp'], reference, advantage, config))
    return torch.stack(losses).mean(), advantages
