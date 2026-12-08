"""Candidate-specific Eqs. 11-13/S9-S10, never a phrase or explanation reward."""
import json
import math
import torch

ATTRIBUTES = ('shape', 'margin', 'morphology', 'distribution')


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON field')
        result[key] = value
    return result


def parse(raw, labels, lesion_types):
    try:
        value = json.loads(raw, object_pairs_hook=unique_object)
        if not isinstance(value, dict) or value.get('diagnosis') not in labels or value.get('lesion_type') not in lesion_types:
            raise ValueError('Missing or invalid diagnosis/type')
        if set(value)-{'diagnosis', 'lesion_type', 'explanation', *ATTRIBUTES}:
            raise ValueError('Unexpected field')
        if any(not isinstance(v, str) or not v.strip() for v in value.values()):
            raise ValueError('Expected nonempty string values')
        return value, None
    except (ValueError, TypeError) as exc:
        return None, str(exc)


def base_reward(raw, truth, labels, lesion_types, config, *, truncated=False, attribute_equal):
    """truth is supplied only here, never to the selector or prefix builder."""
    value, error = parse(raw, labels, lesion_types)
    valid = error is None and not truncated
    type_correct = float(valid and value['lesion_type'] == truth['lesion_type'])
    diagnosis_correct = float(valid and value['diagnosis'] == truth['diagnosis'])
    attrs = {key: float(bool(type_correct) and attribute_equal(value.get(key), target))
             for key, target in truth.items() if key in ATTRIBUTES and target is not None}
    denominator = config.reward_diagnosis+config.reward_type
    score = config.reward_diagnosis*diagnosis_correct+config.reward_type*type_correct
    if attrs:
        score += config.reward_attribute*sum(attrs.values())/len(attrs)
        denominator += config.reward_attribute
    return dict(reward=score/denominator if valid else 0.0, valid=valid,
                diagnosis_correct=diagnosis_correct, type_correct=type_correct,
                attribute_correct=attrs, error=error, truncated=truncated)


def attribute_prefix(raw, labels, lesion_types, vocabulary):
    """Generated recognized attribute values before diagnosis; no explanation/GT."""
    value, error = parse(raw, labels, lesion_types)
    if error:
        raise ValueError(error)
    before = {}
    for key, item in value.items():
        if key == 'diagnosis':
            break
        if key in ATTRIBUTES and item in vocabulary.get(key, ()):
            before[key] = item
    ordered = {key: before[key] for key in ATTRIBUTES if key in before}
    prefix = json.dumps(ordered, separators=(',', ':'))[:-1]
    return prefix+(',' if ordered else '')+'"diagnosis":"'


def label_support(label_token_logps):
    if len(label_token_logps) != 2 or any(v.ndim != 1 or not len(v) for v in label_token_logps):
        raise ValueError('Two nonempty diagnosis label-token sequences required')
    return torch.stack([value.float().mean() for value in label_token_logps]).log_softmax(0)


def combine(base, paired, controls, truth_index, config):
    if config.lambda_bilateral == 0:
        return dict(base)  # exact baseline reward contract
    result = dict(base, base_reward=base['reward'], bilateral_bonus=0.0,
                  paired_support=paired, control_support=controls, delta=None, clipped=False)
    if paired is None or not controls:
        return result
    numbers = list(paired)+[v for row in controls for v in row]
    if len(paired) != 2 or any(len(row) != 2 for row in controls) or not all(math.isfinite(v) for v in numbers):
        raise ValueError('Finite two-label support scores required')
    delta = paired[truth_index]-sum(row[truth_index] for row in controls)/len(controls)
    bonus = min(max(delta, 0), config.bonus_cap) if base['valid'] and base['diagnosis_correct'] else 0.0
    result.update(delta=delta, bilateral_bonus=bonus, clipped=bool(bonus and delta > config.bonus_cap),
                  reward=base['reward']+config.lambda_bilateral*bonus)
    return result


@torch.no_grad()
def probe(model, prefix, layout, tokenizer, text, labels):
    """Teacher-force only label tokens, with identical separately tokenized prefix.

    Returns detached normalized support, not calibrated clinical probability.
    Call for B and all controls BEFORE any update to the rollout policy.
    """
    if any(module.training for module in model.modules()):
        raise ValueError('Support probing requires eval mode/dropout disabled')
    from .decoder import completion_logps
    left = tokenizer.encode(text, add_special_tokens=False)
    result = []
    for label in labels:
        right = tokenizer.encode(label, add_special_tokens=False)
        if not right or tokenizer.decode(right, skip_special_tokens=False) != label:
            raise ValueError('Label tokenization does not round-trip')
        tokens = torch.tensor(left+right, device=prefix['inputs_embeds'].device)
        result.append(completion_logps(model, prefix, layout, tokens)[len(left):])
    return label_support(result).detach().cpu().tolist()
