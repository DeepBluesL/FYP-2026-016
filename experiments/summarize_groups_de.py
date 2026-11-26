"""Verify and summarize D/E route-paired experiments."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from experiments.paired_rules import write_csv


def interval(values):
    values=np.asarray(values,dtype=float)
    return np.quantile(np.random.default_rng(42).choice(values,(10000,len(values))).mean(1),[.025,.975])


def metrics(items):
    acquired=[int(r['acquisition']) for r in items if r['acquisition']]
    return dict(test_routes=len({r['seed'] for r in items}),episodes=len(items),
        task_success=mean(int(r['success']) for r in items),
        sensing_success=mean(int(r['collected']) for r in items),
        completion=mean(int(r['completion']) for r in items),
        acquisition_when_collected=mean(acquired) if acquired else '')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('group',choices=['d','e']);args=parser.parse_args()
    root=Path('results/group_'+args.group)
    rows=list(csv.DictReader((root/'routes.csv').open()))
    assert len(rows)==(8400 if args.group=='d' else 10800)
    grouped=defaultdict(list);seen=set();hashes={}
    for r in rows:
        condition=r['predictor']+'_'+r['controller'] if args.group=='d' else r['case']
        key=(condition,r['delay'],r['train_seed'],r['seed'])
        assert key not in seen;seen.add(key)
        assert r['delay'] in ['6','8','12']
        assert 0<int(r['completion'])<=150
        assert int(r['success']) or int(r['completion'])==150
        grouped[condition,r['delay']].append(r)
        if args.group=='d':
            assert r['oracle']=='False'
            assert r['point']==('disk' if r['predictor']=='direction_lstm' else 'native')
            if r['predictor']=='linear': assert not r['predictor_sha256']
            else:
                path=Path('outputs/group_b')/f'{r["predictor"]}_{r["train_seed"]}.pt'
                if str(path) not in hashes: hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                assert r['predictor_sha256']==hashes[str(path)]
        else:
            tag=f'{r["case"]}_d{r["delay"]}_s{r["train_seed"]}'
            path=Path('outputs/group_e')/tag/'best_model.pt'
            if str(path) not in hashes:
                hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                model=torch.load(path.parent/'model.pt',weights_only=True)
                assert model['environment_steps']==600000 and model['run_metadata']['run_complete']
                metadata=json.loads((root/(tag+'_metadata.json')).read_text())
                assert metadata['hidden_sizes']==[128]*3 and metadata['activation']=='leaky_relu'
                assert not metadata['uses_true_future']
            assert r['checkpoint_sha256']==hashes[str(path)]
    if args.group=='e':
        training=[]
        for metadata_path in sorted(root.glob('E*_metadata.json')):
            meta=json.loads(metadata_path.read_text())
            tag=metadata_path.name.removesuffix('_metadata.json')
            model_folder=Path('outputs/group_e')/tag
            validations=list(csv.DictReader((model_folder/'eval.csv').open()))
            assert [int(r['environment_steps']) for r in validations]==list(range(10000,600001,10000))
            scores=[float(r['success_rate']) for r in validations]
            train_rows=list(csv.DictReader((model_folder/'training.csv').open()))
            assert int(train_rows[-1]['environment_steps'])==600000
            timing=json.loads((model_folder/'timing.json').read_text())
            training.append(dict(case=meta['case'],delay=meta['delay'],train_seed=meta['train_seed'],
                environment_steps=600000,episodes=len(train_rows),
                selected_environment_steps=meta['selected_environment_steps'],
                training_seconds=timing['training_seconds'],base_dimension=meta['base_dimension'],
                network_input_dimension=meta['network_input_dimension'],
                parameter_count=meta['parameter_counts']['online'],
                budget_mean_validation_success=mean(scores),
                early_validation_success_100k=mean(scores[:10]),
                late_validation_success_100k=mean(scores[-10:]),
                final_validation_success=scores[-1]))
        assert len(training)==54
        write_csv(root/'training_summary.csv',training)
        learning=[]
        for case in ['E1','E2','E3','E4','E5','E3_h3']:
            for delay in [6,8,12]:
                items=[r for r in training if r['case']==case and r['delay']==delay]
                fields=['budget_mean_validation_success','early_validation_success_100k',
                        'late_validation_success_100k','final_validation_success','training_seconds']
                learning.append(dict(case=case,delay=delay,**{key:mean(r[key] for r in items) for key in fields}))
        write_csv(root/'learning_summary.csv',learning)
    summaries=[];seed_summaries=[]
    for (condition,delay),items in grouped.items():
        expected={''} if condition.startswith('linear_') else {'0','1','2'}
        assert {r['train_seed'] for r in items}==expected
        for seed in expected:
            selected=[r for r in items if r['train_seed']==seed]
            assert {int(r['seed']) for r in selected}==set(range(3000000,3000200))
            assert len(selected)==200
            seed_summaries.append(dict(condition=condition,delay=delay,train_seed=seed,**metrics(selected)))
        summaries.append(dict(condition=condition,delay=delay,training_seeds=0 if expected=={''} else 3,**metrics(items)))
    if args.group=='e':
        for d in ['6','8','12']:
            baseline=list(csv.DictReader((Path('results/group_c')/f'linear_None_d{d}.csv').open()))
            grouped['E0',d]=baseline
            summaries.append(dict(condition='E0',delay=d,training_seeds=0,**metrics(baseline)))
        comparisons=[('E2','E1'),('E3','E2'),('E4','E3'),('E5','E4'),('E3_h3','E3')]+[(case,'E0') for case in ['E1','E2','E3','E4','E5','E3_h3']]
    else:
        comparisons=[(p+'_meet',p+'_step') for p in ['linear','lstm','direction_lstm']]
    paired=[];paired_summary=[]
    for model,reference in comparisons:
        for delay in ['6','8','12']:
            refs={(r['train_seed'],r['seed']):r for r in grouped[reference,delay]}
            by_route=defaultdict(list);successes=[];sensing=[]
            for row in grouped[model,delay]:
                baseline=refs['' if reference=='E0' else row['train_seed'],row['seed']]
                delta=int(row['completion'])-int(baseline['completion'])
                success=int(row['success'])-int(baseline['success'])
                collected=int(row['collected'])-int(baseline['collected'])
                by_route[row['seed']].append(delta);successes.append(success);sensing.append(collected)
                paired.append(dict(condition=model,reference=reference,delay=delay,train_seed=row['train_seed'],seed=row['seed'],completion_delta=delta,success_delta=success,sensing_delta=collected))
            values=[mean(v) for v in by_route.values()];ci=interval(values)
            paired_summary.append(dict(condition=model,reference=reference,delay=delay,completion_delta=mean(values),
                success_delta=mean(successes),sensing_delta=mean(sensing),ci_low=ci[0],ci_high=ci[1]))
    write_csv(root/'summary.csv',summaries);write_csv(root/'seed_summary.csv',seed_summaries)
    write_csv(root/'paired_routes.csv',paired);write_csv(root/'paired_summary.csv',paired_summary)
    (root/'verification.json').write_text(json.dumps(dict(rows=len(rows),conditions=len(grouped),hashes=hashes,
        unique_route_keys=True,routes_per_seed=200,uses_true_future=False),indent=2))

if __name__=='__main__':main()
