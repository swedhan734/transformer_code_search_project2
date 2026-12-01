"""Project 2 extension of the original search engine; no changes to the encoder."""
from pathlib import Path
import re
import numpy as np
from .search import search_functions
from .learner import LinUCB

# Exactly the seven Project 1 evaluated weights, including its default 0.75.
WEIGHTS = np.array([0., .70, .75, .80, .85, .90, 1.])
FEATURES = ('bias', 'length', 'identifier', 'code_punctuation', 'digits')
MODEL = 'all-MiniLM-L6-v2'
POLICY_PATH = Path(__file__).resolve().parents[1] / 'rl_results/transformer/policy.npz'


def query_context(query):
    """Only observable query features: no target IDs or relevance labels."""
    words = re.findall(r'\w+', query)
    return np.array([
        1., min(len(words) / 15., 1.),
        float(bool(re.search(r'\w_\w|[a-z][A-Z]', query))),
        sum(c in '_().[]{}=:`' for c in query) / max(1, len(query)),
        float(any(c.isdigit() for c in query)),
    ])


def save_policy(path, learner, backend, model=MODEL):
    np.savez_compressed(path, A=learner.A, b=learner.b, alpha=learner.alpha,
                        weights=WEIGHTS, features=np.array(FEATURES),
                        backend=backend, model=model)


def load_policy(path=POLICY_PATH, require_transformer=True):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data['weights'], WEIGHTS) or tuple(data['features']) != FEATURES:
            raise ValueError('Policy schema does not match this application; retrain it.')
        if require_transformer and (str(data['backend']) != 'transformer' or str(data['model']) != MODEL):
            raise ValueError('Use a freshly trained MiniLM policy, not diagnostic or legacy replay results.')
        learner = LinUCB(len(WEIGHTS), len(FEATURES), float(data['alpha']))
        if data['A'].shape != learner.A.shape or data['b'].shape != learner.b.shape:
            raise ValueError('Policy dimensions do not match.')
        learner.A, learner.b = data['A'].copy(), data['b'].copy()
    return learner


def adaptive_search(query, documents, embeddings, model, learner, **kwargs):
    """Frozen inference: the app does not learn from unlabelled searches."""
    arm = learner.choose(query_context(query), explore=False)
    weight = float(WEIGHTS[arm])
    mode = 'lexical' if weight == 0 else 'semantic' if weight == 1 else 'hybrid'
    results = search_functions(query, documents, embeddings, model,
                               semantic_weight=weight, lexical_weight=1-weight,
                               search_mode=mode, **kwargs)
    return results, weight
