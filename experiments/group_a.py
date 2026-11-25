"""Group A changes the direction classifier while keeping disk pursuit fixed."""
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
from uav_demo.direction_networks import DIRECTION_NETWORKS
from uav_demo.agent import restore_predictor
from uav_demo.prediction_data import split_route_seeds


def matched_widths():
    target=sum(p.numel() for p in DIRECTION_NETWORKS["direction_lstm"]().parameters())
    widths={"direction_lstm":128}
    for name in ("direction_rnn","direction_gru","direction_tcn"):
        counts={}
        for width in range(8,300):
            model=DIRECTION_NETWORKS[name](hidden_size=width)
            counts[width]=sum(p.numel() for p in model.parameters())
        widths[name]=min(counts,key=lambda w:abs(counts[w]-target))
    return widths


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    output=Path("outputs/group_a_smoke/results" if args.smoke else "results/group_a")
    models=Path("outputs/group_a_smoke/models" if args.smoke else "outputs/group_a")
    output.mkdir(parents=True,exist_ok=True)
    models.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    widths=matched_widths()
    routes,epochs,seeds=(1,1,[0]) if args.smoke else (200,50,[0,1,2])
    groups=split_route_seeds(10 if args.smoke else 1000,start_seed=100000,split_seed=42)
    protocol=dict(environments=[asdict(environment(d)) for d in (6,8,12)],training_groups=groups,
        widths=widths,head_size=64,epochs=epochs,seeds=seeds,test_seeds=list(range(3000000,3000000+routes)),
        samples=2000,sample_seed=0,point="disk",rule_horizon=1,controller="step",
        input_features=["x/49","y/49","dx","dy"],learning_rate=0.001,batch_size=32,
        selection="best validation log likelihood",uses_true_future=False,device="cuda",
        tcn=dict(blocks=4,kernel=3,receptive_field=61))
    protocol=json.loads(json.dumps(protocol))
    for folder in (output,models):
        path=folder/"protocol.json"
        if path.exists() and json.loads(path.read_text())!=protocol:
            raise ValueError("Existing output uses a different protocol")
        path.write_text(json.dumps(protocol,indent=2))
    all_rows=[]
    names=list(widths)
    for name in names:
        cls=DIRECTION_NETWORKS[name]
        for seed in seeds:
            tag=f"{name}_{seed}"
            checkpoint=models/f"{tag}.pt"
            if name=="direction_lstm" and not args.smoke:
                source=Path("results/group_b/protocol.json")
                old=json.loads(source.read_text())
                assert old["prediction_groups"]==groups and old["seeds"]==seeds
                assert old["epochs"]==epochs and old["samples"]==2000
                assert old["hidden_size"]==128 and old["head_size"]==64
                assert old["environments"]==protocol["environments"]
                assert old["test_seeds"]==protocol["test_seeds"]
                assert old["sampling_seed"]==protocol["sample_seed"]
                assert old["batch_size"]==protocol["batch_size"]
                assert old["learning_rate"]==protocol["learning_rate"]
                checkpoint=Path("outputs/group_b")/f"{tag}.pt"
                digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                for delay in (6,8,12):
                    with (source.parent/f"{tag}_d{delay}.csv").open() as stream:
                        rows=[r for r in csv.DictReader(stream) if r["point"]=="disk"]
                    assert len(rows)==routes and all(r["predictor_sha256"]==digest for r in rows)
                    write_csv(output/f"{tag}_d{delay}.csv",rows)
                    all_rows.extend(rows)
                metrics=json.loads((source.parent/f"{tag}_training.json").read_text())
                metrics["reused_from"]="results/group_b"
                (output/f"{tag}_training.json").write_text(json.dumps(metrics,indent=2))
                continue
            if checkpoint.exists():
                model=restore_predictor(torch.load(checkpoint,weights_only=True),"cuda")
            else:
                start=time.perf_counter()
                model,metrics=cls.fit(environment(6),groups,epochs=epochs,seed=seed,device="cuda",
                                      hidden_size=widths[name],head_size=64,samples=2000)
                metrics.update(training_seconds=time.perf_counter()-start,
                               parameter_count=sum(p.numel() for p in model.parameters()))
                temporary=checkpoint.with_suffix(".tmp")
                torch.save(model.export_state(),temporary)
                replace_output(temporary,checkpoint)
                (output/f"{tag}_training.json").write_text(json.dumps(metrics,indent=2))
            digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            for delay in (6,8,12):
                dest=output/f"{tag}_d{delay}.csv"
                rows=[]
                if dest.exists():
                    with dest.open() as stream:
                        rows=list(csv.DictReader(stream))
                completed={int(r["seed"]) for r in rows}
                start=time.perf_counter()
                for i in range(routes):
                    if 3000000+i in completed:
                        continue
                    replay=[] if i==0 else None
                    new=route(environment(delay),model,name,3000000+i,[("step","disk")],replay)
                    for row in new:
                        row.update(train_seed=seed,predictor_sha256=digest)
                    rows.extend(new)
                    temporary=dest.with_suffix(".tmp")
                    write_csv(temporary,rows)
                    replace_output(temporary,dest)
                    if replay is not None:
                        (output/f"{tag}_d{delay}_replay.json").write_text(json.dumps(replay,default=int))
                    if i%20==0 or i==routes-1:
                        print(f"{tag} d={delay} routes={i+1}/{routes} seconds={time.perf_counter()-start:.1f}",flush=True)
                all_rows.extend(rows)
    write_csv(output/"routes.csv",all_rows)


if __name__=="__main__":
    main()
