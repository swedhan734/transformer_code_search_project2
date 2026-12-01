"""Offline Project 2 evaluation. Run from the repository root.

Default: real MiniLM retrieval using the original Project 1 parser and ranking.
LSA: explicitly labelled non-Transformer diagnostic. Legacy: replay the supplied
Project 1 Transformer rankings (retrospective, not an independent benchmark).
"""
import argparse
import csv
import json
from pathlib import Path
import tempfile
from collections import Counter
import numpy as np
from code_search.adaptive import WEIGHTS, FEATURES, MODEL, query_context, save_policy
from code_search.learner import LinUCB
from code_search.parser import extract_python_functions
from code_search.indexer import build_index
from code_search.search import prepare_scores, rank_prepared, tokenize
from code_search.reward import score_ranking, identifier_shortcut

ROOT = Path(__file__).resolve().parent
SEEDS = (11, 22, 33, 44, 55)
ALPHA = .5
POLICIES = ('LinUCB', 'Best fixed', 'Cheapest (BM25)', 'Semantic only', 'Random', 'Project 1 (75/25)')
METRICS = ('reward', 'hit1', 'precision', 'recall', 'mrr')


def doc_id(d):
    return d['file_path'] + '::' + d['qualified_name']


def write_csv(path, rows):
    if not rows:
        path.unlink(missing_ok=True)
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def materialize_corpus(destination):
    """Write static code for parsing only. Never execute benchmark code."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((ROOT/'benchmark/corpus.json').read_text())
    for row in corpus:
        (destination/(row['id']+'.py')).write_text(row['code']+'\n', encoding='utf-8')
    return corpus


class DiagnosticEncoder:
    """TF-IDF/SVD fallback for testing the pipeline; not MiniLM."""
    def __init__(self, documents):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None,
                                          lowercase=False, sublinear_tf=True, ngram_range=(1, 2))
        matrix = self.vectorizer.fit_transform([d['search_text'] for d in documents])
        self.svd = TruncatedSVD(n_components=min(24, matrix.shape[0]-1, matrix.shape[1]-1),
                                random_state=0).fit(matrix)

    def encode(self, texts, **kwargs):
        from sklearn.preprocessing import normalize
        return normalize(self.svd.transform(self.vectorizer.transform(texts)))


def make_row(q, arm, ranked):
    return {**q, 'relevant_ids': json.dumps(q['relevant_ids']), 'arm': arm,
            'semantic_weight': float(WEIGHTS[arm]), 'lexical_weight': float(1-WEIGHTS[arm]),
            'top5_ids': json.dumps(ranked[:5]), **score_ranking(ranked, q['relevant_ids']),
            **dict(zip(FEATURES, query_context(q['query'])))}


def fresh_table(backend):
    with tempfile.TemporaryDirectory() as tmp:
        corpus = materialize_corpus(tmp)
        docs = sorted(extract_python_functions(Path(tmp)), key=doc_id)
    mapping = {c['id']: c['id']+'.py::'+c['name'] for c in corpus}
    assert set(mapping.values()) == {doc_id(d) for d in docs}, 'Corpus/parser mismatch'
    raw = json.loads((ROOT/'benchmark/queries.json').read_text())
    queries = [{**{k:v for k,v in q.items() if k!='relevant_id'},
                'relevant_ids':[mapping[q['relevant_id']]]} for q in raw]
    if backend == 'transformer':
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL, device='cpu')
    else:
        model = DiagnosticEncoder(docs)
    vectors = build_index(docs, model)
    table = []
    for q in queries:
        semantic, lexical = prepare_scores(q['query'], docs, vectors, model)
        for a, w in enumerate(WEIGHTS):
            mode = 'lexical' if w == 0 else 'semantic' if w == 1 else 'hybrid'
            ranked = rank_prepared(q['query'], docs, semantic, lexical, top_k=5,
                                   semantic_weight=w, lexical_weight=1-w, search_mode=mode)
            table.append(make_row(q, a, [doc_id(r['document']) for r in ranked]))
    return queries, table, docs


def legacy_table():
    """Reuse supplied top-five lists, not invented scores or new model inference."""
    data = json.loads((ROOT/'evaluation_results/evaluation_results.json').read_text())
    assert data['k'] == 5
    details = data['details']
    by_weight = {round(d['semantic_weight'], 2): {q['query']:q for q in d['queries']}
                 for d in details.values()}
    raw = json.loads((ROOT/'evaluation_queries.json').read_text())['queries']
    # Fixed retrospective split; original Project 1 already evaluated all 10.
    test_indices = {2, 5, 8}
    queries, table = [], []
    for i, q in enumerate(raw):
        row = {'id':f'legacy-{i:02}', 'query':q['query'], 'group':'legacy',
               'split':'test' if i in test_indices else 'train', 'relevant_ids':q['relevant_ids']}
        queries.append(row)
        for a,w in enumerate(WEIGHTS):
            entry = by_weight[round(float(w),2)][q['query']]
            assert set(entry['relevant_ids']) == set(q['relevant_ids'])
            table.append(make_row(row,a,entry['retrieved_ids']))
    return queries, table, []


def train_policy(x, rewards, indices, seed, alpha=ALPHA):
    learner = LinUCB(len(WEIGHTS), x.shape[1], alpha, seed)
    trace = []
    for step,i in enumerate(np.random.default_rng(seed).permutation(indices), 1):
        a = learner.choose(x[i], explore=True)
        reward = float(rewards[i,a])
        learner.update(a, x[i], reward)  # only the selected action is observed
        trace.append({'seed':seed,'step':step,'query_index':int(i),'arm':a,'reward':reward})
    return learner, trace


def mean_metrics(rows):
    return {m:float(np.mean([r[m] for r in rows])) for m in METRICS}


def evaluate(backend='transformer', output=None, seeds=SEEDS, alpha=ALPHA):
    if len(set(seeds)) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError('At least three distinct seeds required')
    out = Path(output) if output else ROOT/'rl_results'/backend
    out.mkdir(parents=True, exist_ok=True)
    queries, table, docs = legacy_table() if backend=='legacy' else fresh_table(backend)
    x = np.array([query_context(q['query']) for q in queries])
    rewards = np.array([r['reward'] for r in table]).reshape(len(queries), len(WEIGHTS))
    train = np.array([i for i,q in enumerate(queries) if q['split']=='train'])
    test = np.array([i for i,q in enumerate(queries) if q['split']=='test'])
    if backend != 'legacy':
        assert not ({v for i in train for v in queries[i]['relevant_ids']} &
                    {v for i in test for v in queries[i]['relevant_ids']})
    assert not set(train)&set(test)
    best = int(np.argmax(rewards[train].mean(axis=0)))  # ties: cheaper/lower weight
    fixed75 = int(np.where(WEIGHTS==.75)[0][0])
    logs, traces, per_seed, counts, groups = [], [], [], [], []
    first_policy = None
    for seed in seeds:
        learner, trace = train_policy(x,rewards,train,seed,alpha)
        if first_policy is None:
            first_policy = learner  # predetermined deployment seed; no test-based selection
        traces.extend(trace)
        before = (learner.A.copy(), learner.b.copy())
        rng = np.random.default_rng(seed+20000)
        order = np.random.default_rng(seed+10000).permutation(test)
        by_policy = {p:[] for p in POLICIES}
        for step,i in enumerate(order,1):
            actions = [learner.choose(x[i], explore=False), best, 0, len(WEIGHTS)-1,
                       int(rng.integers(len(WEIGHTS))), fixed75]
            for policy,a in zip(POLICIES,actions):
                row = {**table[int(i)*len(WEIGHTS)+a], 'policy':policy,'seed':seed,'step':step}
                by_policy[policy].append(row)
                logs.append(row)
        assert np.array_equal(before[0],learner.A) and np.array_equal(before[1],learner.b)
        for policy,rows in by_policy.items():
            per_seed.append({'seed':seed,'policy':policy,'n':len(rows),**mean_metrics(rows)})
            c = Counter(r['arm'] for r in rows)
            counts.extend({'seed':seed,'policy':policy,'arm':a,'semantic_weight':float(w),'count':c[a]}
                          for a,w in enumerate(WEIGHTS))
            for group in sorted({r['group'] for r in rows}):
                subset = [r for r in rows if r['group']==group]
                groups.append({'seed':seed,'policy':policy,'group':group,'n':len(subset),**mean_metrics(subset)})
    summary = []
    for policy in POLICIES:
        part = [r for r in per_seed if r['policy']==policy]
        row = {'policy':policy}
        for m in METRICS:
            row[m+'_mean'] = float(np.mean([r[m] for r in part]))
            row[m+'_std'] = float(np.std([r[m] for r in part],ddof=1))
        summary.append(row)
    for name,rows in [('reward_table',table),('training_trace',traces),('heldout_log',logs),
                      ('per_seed',per_seed),('summary',summary),('action_counts',counts),('subgroups',groups)]:
        write_csv(out/(name+'.csv'),rows)
    first = [r for r in logs if r['policy']=='LinUCB' and r['seed']==seeds[0]]
    write_csv(out/'failure_examples.csv',[r for r in first if r['reward']==0])
    # Review both successes and failures. The group must actually inspect these.
    ordered = sorted(first,key=lambda r:(-r['reward'],-r['mrr'],r['id']))
    selected = ordered[:min(10,len(ordered))]
    selected += [r for r in reversed(ordered) if r['id'] not in {s['id'] for s in selected}][:20-len(selected)]
    write_csv(out/'manual_review_queue.csv',[{**r,'human_review':'PENDING'} for r in selected])
    guard = []
    if docs:
        for i in test:
            q = queries[i]
            ranked = identifier_shortcut(q['query'],docs)
            guard.append({**q,'relevant_ids':json.dumps(q['relevant_ids']),**score_ranking(ranked,q['relevant_ids'])})
        write_csv(out/'identifier_attack.csv',guard)
        guard_summary = {g:mean_metrics([r for r in guard if r['group']==g])['reward']
                         for g in ('identifier','paraphrase')}
        assert guard_summary['identifier']==1 and guard_summary['paraphrase']==0, 'Identifier leakage guard failed'
    else:
        guard_summary = None
    metadata = {'backend':backend,'model':MODEL if backend=='transformer' else
                'Project 1 saved MiniLM rankings (not rerun)' if backend=='legacy' else 'TF-IDF + SVD (not Transformer)',
                'seeds':list(seeds),'alpha':alpha,'weights':WEIGHTS.tolist(),'features':list(FEATURES),
                'train_queries':len(train),'heldout_queries':len(test),'corpus_functions':len(docs) or None,
                'best_fixed_weight':float(WEIGHTS[best]),'training_arm_hit5':rewards[train].mean(axis=0).tolist(),
                'identifier_attack_hit5':guard_summary,'deployment_seed':seeds[0],
                'limitations':'Legacy is retrospective and previously evaluated; fresh benchmark is AI-assisted, single-target, small; no real users; seeds share the same test set.',
                'summary':summary}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    save_policy(out/'policy.npz',first_policy,backend)
    make_plots(out,logs,traces,summary,counts,groups,seeds,backend)
    print(f'\nBackend: {backend}; train={len(train)}, held-out={len(test)}; best fixed weight={WEIGHTS[best]:.2f}')
    for row in summary:
        print(f"{row['policy']:22s} Hit@5 {row['reward_mean']:.3f} ± {row['reward_std']:.3f}; MRR@5 {row['mrr_mean']:.3f}")
    print(f'Files written to {out}')
    return metadata


def make_plots(out,logs,traces,summary,counts,groups,seeds,backend):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    label = {'transformer':'MiniLM','lsa':'LSA diagnostic (not Transformer)','legacy':'Project 1 saved rankings (retrospective)'}[backend]
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/name,dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for p in POLICIES:
        runs=np.array([[r['reward'] for r in logs if r['policy']==p and r['seed']==s] for s in seeds])
        steps=np.arange(1,runs.shape[1]+1); curves=np.cumsum(runs,axis=1)/steps
        ax.plot(steps,curves.mean(axis=0),label=p)
    ax.set(title=f'Held-out reward curve — {label}',xlabel='Held-out requests (frozen)',ylabel='Running Hit@5',ylim=(0,1.05)); ax.legend(fontsize=8,ncol=2); ax.grid(alpha=.2); save(fig,'reward_curve.png')
    fig,ax=plt.subplots(figsize=(9,5)); ax.bar([r['policy'] for r in summary],[r['reward_mean'] for r in summary],yerr=[r['reward_std'] for r in summary],capsize=4); ax.tick_params(axis='x',rotation=20); ax.set(title=f'Hit@5 mean ± SD — {label}',ylabel='Mean Hit@5',ylim=(0,1.1)); save(fig,'comparison.png')
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar([str(w) for w in WEIGHTS],[sum(r['count'] for r in counts if r['policy']=='LinUCB' and r['arm']==a) for a in range(len(WEIGHTS))]); ax.set(title=f'LinUCB held-out action counts — {label}',xlabel='Semantic weight',ylabel='Selections across seeds'); save(fig,'action_counts.png')
    fig,ax=plt.subplots(figsize=(8,4)); runs=np.array([[r['reward'] for r in traces if r['seed']==s] for s in seeds]); steps=np.arange(1,runs.shape[1]+1); ax.plot(steps,(np.cumsum(runs,axis=1)/steps).mean(axis=0)); ax.set(title=f'LinUCB training reward — {label}',xlabel='Training requests',ylabel='Running Hit@5',ylim=(0,1.05)); save(fig,'training_curve.png')
    if backend!='legacy':
        fig,ax=plt.subplots(figsize=(9,5)); positions=np.arange(len(POLICIES));
        for j,g in enumerate(('identifier','paraphrase')):
            ax.bar(positions+(j-.5)*.35,[np.mean([r['reward'] for r in groups if r['policy']==p and r['group']==g]) for p in POLICIES],width=.35,label=g)
        ax.set_xticks(positions,POLICIES,rotation=20); ax.set(title=f'Identifier vs paraphrase — {label}',ylabel='Hit@5',ylim=(0,1.05)); ax.legend(); save(fig,'subgroup_comparison.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=['transformer','lsa','legacy'],default='transformer')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--export-demo',type=Path,help='Write the benchmark Python files instead of evaluating')
    args=parser.parse_args()
    if args.export_demo:
        materialize_corpus(args.export_demo)
        print('Demo corpus exported to',args.export_demo)
    else:
        evaluate(args.backend,args.output)
