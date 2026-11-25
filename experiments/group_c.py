"""Group C evaluates all existing predictors with the same step pursuit."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import torch

from experiments.group_b import replace_output
from experiments.paired_rules import environment, route, write_csv
from uav_demo.agent import restore_predictor
from uav_demo.goal_inference import GoalFilterPredictor
from uav_demo.oracle_prediction import OraclePredictor
from uav_demo.prediction_data import split_route_seeds
from uav_demo.sequence_prediction import fit_sequence_predictor
from uav_demo.var_prediction import VARPredictor

METHODS=("direct","linear","var","rnn","lstm","gru","tcn","direction_lstm","goal_filter","oracle")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    root=Path("outputs/group_c_smoke/results" if args.smoke else "results/group_c")
    models=Path("outputs/group_c_smoke/models" if args.smoke else "outputs/group_c")
    root.mkdir(parents=True,exist_ok=True)
    models.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    count,epochs,seeds=(1,1,[0]) if args.smoke else (200,50,[0,1,2])
    groups=split_route_seeds(10 if args.smoke else 1000,start_seed=100000,split_seed=42)
    protocol=dict(environments=[asdict(environment(d)) for d in (6,8,12)],
        methods=list(METHODS),prediction_groups=groups,seeds=seeds,epochs=epochs,
        test_seeds=list(range(3000000,3000000+count)),samples=2000,sampling_seed=0,
        hidden_size=128,head_size=64,learning_rate=0.001,batch_size=32,device="cuda",
        rule_horizon=1,controller="step",probabilistic_point="disk",var_lags=4,
        tcn_blocks=4,tcn_kernel_size=3,oracle_separate=True,goal_filter_training_uses_goal_labels=True)
    protocol=json.loads(json.dumps(protocol))
    for folder in (root,models):
        path=folder/"protocol.json"
        if path.exists() and json.loads(path.read_text())!=protocol:
            raise ValueError("Existing output has a different protocol")
        path.write_text(json.dumps(protocol,indent=2))
    all_rows=[]
    for name in METHODS:
        neural=name in ("rnn","lstm","gru","tcn","direction_lstm")
        fitted=name in ("var","goal_filter")
        for seed in (seeds if neural else [0] if fitted else [None]):
            tag=f"{name}_{seed}"
            if name in ("linear","lstm","direction_lstm") and not args.smoke:
                source=Path("results/group_b")
                previous=json.loads((source/"protocol.json").read_text())
                for key in ("prediction_groups","seeds","epochs","test_seeds","samples","sampling_seed",
                            "hidden_size","head_size","learning_rate","batch_size","device","environments"):
                    assert previous[key]==protocol[key],key
                checkpoint=Path("outputs/group_b")/f"{tag}.pt"
                digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest() if neural else ""
                for delay in (6,8,12):
                    with (source/f"{tag}_d{delay}.csv").open() as stream:
                        rows=[r for r in csv.DictReader(stream) if r["point"]!="mode"]
                    assert len(rows)==count and all(r["predictor_sha256"]==digest for r in rows)
                    write_csv(root/f"{tag}_d{delay}.csv",rows)
                    all_rows.extend(rows)
                if neural:
                    m=json.loads((source/f"{tag}_training.json").read_text())
                    m["reused_from"]="results/group_b"
                    (root/f"{tag}_training.json").write_text(json.dumps(m,indent=2))
                continue
            checkpoint=models/f"{tag}.pt"
            if name=="direct":
                model=None
            elif name=="oracle":
                model=OraclePredictor()
            elif name=="linear":
                from uav_demo.linear_prediction import LinearPredictor
                model=LinearPredictor()
            elif checkpoint.exists():
                model=restore_predictor(torch.load(checkpoint,weights_only=True),"cuda")
            else:
                start=time.perf_counter()
                if name=="var":
                    model,metrics=VARPredictor.fit(environment(6),groups,lags=4)
                elif name=="goal_filter":
                    model,metrics=GoalFilterPredictor.fit(environment(6),groups,samples=2000)
                elif name=="direction_lstm":
                    from uav_demo.direction_prediction import DirectionPredictor
                    model,metrics=DirectionPredictor.fit(environment(6),groups,epochs=epochs,seed=seed,
                        device="cuda",hidden_size=128,head_size=64,samples=2000)
                else:
                    model,metrics=fit_sequence_predictor(environment(6),groups,model_type=name,epochs=epochs,
                        seed=seed,device="cuda",hidden_size=128,head_size=64)
                metrics["training_seconds"]=time.perf_counter()-start
                if neural:
                    metrics["parameter_count"]=sum(p.numel() for p in model.parameters())
                temporary=checkpoint.with_suffix(".tmp")
                torch.save(model.export_state(),temporary)
                replace_output(temporary,checkpoint)
                (root/f"{tag}_training.json").write_text(json.dumps(metrics,indent=2))
            digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint.exists() else ""
            for delay in (6,8,12):
                path=root/f"{tag}_d{delay}.csv"
                rows=[]
                if path.exists():
                    with path.open() as stream:
                        rows=list(csv.DictReader(stream))
                completed={int(r["seed"]) for r in rows}
                start=time.perf_counter()
                point="disk" if name in ("direction_lstm","goal_filter") else "native"
                for i in range(count):
                    if 3000000+i in completed:
                        continue
                    replay=[] if i==0 else None
                    fresh=route(environment(delay),model,name,3000000+i,[("step",point)],replay)
                    for row in fresh:
                        row.update(train_seed=seed,predictor_sha256=digest)
                    rows.extend(fresh)
                    temporary=path.with_suffix(".tmp")
                    write_csv(temporary,rows)
                    replace_output(temporary,path)
                    if replay is not None:
                        (root/f"{tag}_d{delay}_replay.json").write_text(json.dumps(replay,default=int))
                    if i%20==0 or i==count-1:
                        print(f"{tag} d={delay} routes={i+1}/{count} seconds={time.perf_counter()-start:.1f}",flush=True)
                all_rows.extend(rows)
    write_csv(root/"routes.csv",all_rows)


if __name__=="__main__":
    main()
