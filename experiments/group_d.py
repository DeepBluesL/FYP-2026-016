"""D: paired step pursuit and rendezvous using one shared forecast per frame."""
import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import time
import torch
from experiments.group_b import replace_output
from experiments.paired_rules import environment, route, write_csv
from uav_demo.agent import restore_predictor
from uav_demo.linear_prediction import LinearPredictor


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    root=Path('outputs/group_d_smoke' if args.smoke else 'results/group_d')
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    count=1 if args.smoke else 200
    seeds=[0] if args.smoke else [0,1,2]
    protocol=dict(environments=[asdict(environment(d)) for d in [6,8,12]],predictors=['linear','lstm','direction_lstm'],
        train_seeds=seeds,test_seeds=list(range(3000000,3000000+count)),forecast_horizons=list(range(35)),
        rule_target_horizon=1,samples=2000,sampling_seed=0,probabilistic_point='disk',uses_true_future=False,
        checkpoints='outputs/group_b',planner=dict(horizon=30,wait_margin=3,expiry_slack=3))
    protocol=json.loads(json.dumps(protocol))
    target=root/'protocol.json'
    if target.exists(): assert json.loads(target.read_text())==protocol
    target.write_text(json.dumps(protocol,indent=2))
    all_rows=[]
    for name in protocol['predictors']:
        for seed in ([None] if name=='linear' else seeds):
            tag=f'{name}_{seed}'
            path=Path('outputs/group_b')/(tag+'.pt')
            digest=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ''
            model=LinearPredictor() if name=='linear' else restore_predictor(torch.load(path,weights_only=True),'cuda')
            point='disk' if name=='direction_lstm' else 'native'
            for delay in [6,8,12]:
                reference=list(csv.DictReader((Path('results/group_c')/f'{tag}_d{delay}.csv').open()))
                reference={int(r['seed']):r for r in reference}
                output=root/f'{tag}_d{delay}.csv'
                rows=list(csv.DictReader(output.open())) if output.exists() else []
                done={int(r['seed']) for r in rows}
                assert len(rows)==2*len(done)
                assert all(r['predictor_sha256']==digest for r in rows)
                start=time.perf_counter()
                for i in range(count):
                    test_seed=3000000+i
                    if test_seed in done: continue
                    replay=[] if i==0 else None
                    fresh=route(environment(delay),model,name,test_seed,[('step',point),('meet',point)],replay)
                    step=next(r for r in fresh if r['controller']=='step')
                    old=reference[test_seed]
                    assert old['predictor_sha256']==digest
                    for key in ['success','collected','completion','acquisition']:
                        assert str(step[key] if step[key] is not None else '')==old[key],(tag,delay,test_seed,key)
                    for key in ['mean_error','radius_hit']:
                        assert abs(float(step[key])-float(old[key]))<1e-10,(tag,delay,test_seed,key)
                    for row in fresh: row.update(train_seed=seed,predictor_sha256=digest)
                    rows.extend(fresh)
                    temp=output.with_suffix('.tmp');write_csv(temp,rows);replace_output(temp,output)
                    if replay is not None: (root/f'{tag}_d{delay}_replay.json').write_text(json.dumps(replay,default=int))
                    if i%20==0 or i==count-1:
                        print(f'{tag} d={delay} routes={i+1}/{count} seconds={time.perf_counter()-start:.1f}',flush=True)
                all_rows.extend(rows)
    write_csv(root/'routes.csv',all_rows)

if __name__=='__main__': main()
