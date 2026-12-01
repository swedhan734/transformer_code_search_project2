"""Binary Hit@5 reward and supplementary ranking metrics."""
from .evaluation import precision_at_k, recall_at_k, reciprocal_rank


def score_ranking(ranked, relevant, k=5):
    if k < 1 or not relevant:
        raise ValueError('Positive k and nonempty relevance labels required')
    if len(ranked) != len(set(ranked)):
        raise ValueError('Duplicate retrieved IDs are not allowed')
    top = ranked[:k]
    relevant = set(relevant)
    return {'reward': int(bool(relevant.intersection(top))),
            'hit1': int(bool(top and top[0] in relevant)),
            'precision': precision_at_k(top, relevant, k),
            'recall': recall_at_k(top, relevant, k),
            'mrr': reciprocal_rank(top, relevant)}


def identifier_shortcut(query, documents):
    """Deliberately bad policy: match copied function names and nothing else."""
    import re
    tokens = set(re.findall(r'\b[a-zA-Z_][a-zA-Z_0-9]*\b', query.lower()))
    return [d['file_path']+'::'+d['qualified_name'] for d in documents
            if d['name'].lower() in tokens]
