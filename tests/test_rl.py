import json
from pathlib import Path
import numpy as np
import pytest
from code_search.adaptive import (WEIGHTS, FEATURES, query_context, adaptive_search,
                                  save_policy, load_policy)
from code_search.learner import LinUCB
from code_search.reward import score_ranking, identifier_shortcut
from code_search.search import search_functions, prepare_scores, rank_prepared
from run_rl_evaluation import train_policy, legacy_table

ROOT = Path(__file__).resolve().parents[1]


def test_reward_boundary_and_duplicate_guard():
    assert score_ranking(list('abcde'), {'e'})['reward'] == 1
    assert score_ranking(list('abcdef'), {'f'})['reward'] == 0
    assert score_ranking(list('abcde'), {'e'})['mrr'] == .2
    assert score_ranking([], {'a'})['reward'] == 0
    assert score_ranking(['a','b'], {'a','b'})['recall'] == 1
    with pytest.raises(ValueError):
        score_ranking(['a','a'], {'a'})


def test_linucb_updates_only_selected_arm():
    p = LinUCB(3, 2)
    A, b = p.A.copy(), p.b.copy()
    x = np.array([1., .5])
    p.update(1, x, 1)
    np.testing.assert_allclose(p.A[1], A[1]+np.outer(x,x))
    np.testing.assert_allclose(p.b[1], b[1]+x)
    np.testing.assert_array_equal(p.A[[0,2]], A[[0,2]])
    np.testing.assert_array_equal(p.b[[0,2]], b[[0,2]])


def test_contextual_learning_on_known_toy_environment():
    # Unit test, not empirical code-search results.
    p = LinUCB(2, 2, alpha=.7)
    for _ in range(150):
        for i,x in enumerate(np.eye(2)):
            a = p.choose(x)
            p.update(a, x, int(a==i))
    assert [p.choose(x, explore=False) for x in np.eye(2)] == [0,1]


def test_training_reproducibility_and_test_reward_isolation():
    rng = np.random.default_rng(0)
    x = rng.random((16,len(FEATURES)))
    rewards = rng.integers(2, size=(16,len(WEIGHTS)))
    p, t = train_policy(x,rewards,np.arange(10),11)
    rewards[10:] = 1-rewards[10:]
    other, t2 = train_policy(x,rewards,np.arange(10),11)
    assert t == t2
    np.testing.assert_array_equal(p.A,other.A)
    np.testing.assert_array_equal(p.b,other.b)
    before = p.A.copy(), p.b.copy()
    for row in x[10:]: p.choose(row,explore=False)
    np.testing.assert_array_equal(before[0],p.A)
    np.testing.assert_array_equal(before[1],p.b)


def test_dataset_split_and_identifier_attack():
    corpus = json.loads((ROOT/'benchmark/corpus.json').read_text())
    queries = json.loads((ROOT/'benchmark/queries.json').read_text())
    train = {q['relevant_id'] for q in queries if q['split']=='train'}
    test = {q['relevant_id'] for q in queries if q['split']=='test'}
    assert not train & test
    assert len(train)==48 and len(test)==24 and len(queries)==216
    assert len({q['id'] for q in queries})==len(queries)
    docs = [{'file_path':c['id']+'.py','qualified_name':c['name'],'name':c['name']} for c in corpus]
    names = {c['id']:c['name'] for c in corpus}
    for q in queries:
        target = q['relevant_id']+'.py::'+names[q['relevant_id']]
        matches = identifier_shortcut(q['query'],docs)
        assert (target in matches) == (q['group']=='identifier')
    assert len(query_context('find the binary_search function'))==len(FEATURES)
    assert query_context('binary_search')[2] == 1
    assert query_context('find an element')[2] == 0


def test_policy_roundtrip_and_backend_gate(tmp_path):
    p = LinUCB(len(WEIGHTS),len(FEATURES)); p.update(3,query_context('search'),1)
    path = tmp_path/'policy.npz'
    save_policy(path,p,'lsa')
    with pytest.raises(ValueError,match='MiniLM'): load_policy(path)
    np.testing.assert_array_equal(load_policy(path,False).b,p.b)
    # Serialization/schema only: no claim of real Transformer inference.
    save_policy(path,p,'transformer')
    np.testing.assert_array_equal(load_policy(path).A,p.A)


def test_cached_fusion_matches_original_interface_and_adaptive_filter():
    class Model:
        def encode(self,texts,**kwargs): return np.array([[1.,0.]])
    docs = [dict(name=n,qualified_name=n,signature=n+'()',docstring='',source='def '+n+'(): pass',file_path=n+'.py',symbol_type='function') for n in ['foo','bar']]
    vectors=np.eye(2); model=Model(); query='foo'
    semantic, lexical=prepare_scores(query,docs,vectors,model)
    for w in WEIGHTS:
        mode='lexical' if w==0 else 'semantic' if w==1 else 'hybrid'
        expected=search_functions(query,docs,vectors,model,semantic_weight=w,lexical_weight=1-w,search_mode=mode)
        actual=rank_prepared(query,docs,semantic if w!=0 else np.zeros(2),lexical if w!=1 else np.zeros(2),semantic_weight=w,lexical_weight=1-w,search_mode=mode)
        assert expected==actual
    p=LinUCB(len(WEIGHTS),len(FEATURES)); p.update(2,query_context(query),1)
    results,w=adaptive_search(query,docs,vectors,model,p,file_filter='bar.py')
    assert w==.75 and len(results)==1 and results[0]['document']['name']=='bar'


def test_legacy_replay_uses_all_supplied_actions():
    queries,table,_=legacy_table()
    assert len(queries)==10 and len(table)==70
    assert all(r['reward']==1 for r in table)
