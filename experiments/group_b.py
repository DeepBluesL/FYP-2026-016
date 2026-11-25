"""Group B: matched linear, coordinate LSTM and sampled direction LSTM."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import torch

from experiments.paired_rules import environment, route, write_csv
from uav_demo.agent import restore_predictor
from uav_demo.direction_prediction import DirectionPredictor
from uav_demo.linear_prediction import LinearPredictor
from uav_demo.prediction_data import split_route_seeds
from uav_demo.sequence_prediction import fit_sequence_predictor


def replace_output(temporary, destination):
    for attempt in range(10):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--routes", type=int, default=200)
    parser.add_argument("--training-routes", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=Path("results/group_b"))
    parser.add_argument("--models", type=Path, default=Path("outputs/group_b"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    args.models.mkdir(parents=True, exist_ok=True)
    groups = split_route_seeds(args.training_routes, start_seed=100000, split_seed=42)
    protocol = dict(environments=[asdict(environment(d)) for d in (6,8,12)],
        seeds=args.seeds, epochs=args.epochs, prediction_groups=groups,
        test_seeds=list(range(3000000,3000000+args.routes)), samples=args.samples,
        hidden_size=128, head_size=64, batch_size=32, learning_rate=0.001,
        sampling_seed=0, device="cuda", selection="best validation", uses_true_future=False,
        controller="step", rule_horizon=1, mode_disk_share_samples=True)
    protocol=json.loads(json.dumps(protocol))
    model_protocol_file=args.models/"protocol.json"
    if model_protocol_file.exists() and json.loads(model_protocol_file.read_text())!=protocol:
        raise ValueError("Existing models use a different protocol")
    if not model_protocol_file.exists():
        model_protocol_file.write_text(json.dumps(protocol,indent=2))
    protocol_file=args.output/"protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text())!=protocol:
        raise ValueError("Existing output uses a different protocol")
    protocol_file.write_text(json.dumps(protocol,indent=2))
    all_rows=[]
    for name in ("linear","lstm","direction_lstm"):
        for seed in ([None] if name=="linear" else args.seeds):
            tag=f"{name}_{seed}"
            checkpoint=args.models/f"{tag}.pt"
            start=time.perf_counter()
            if name=="linear":
                model=LinearPredictor()
            elif checkpoint.exists():
                model=restore_predictor(torch.load(checkpoint,weights_only=True),"cuda")
            else:
                options=dict(epochs=args.epochs,seed=seed,device="cuda",hidden_size=128,head_size=64)
                if name=="lstm":
                    model,metrics=fit_sequence_predictor(environment(6),groups,model_type="lstm",**options)
                else:
                    model,metrics=DirectionPredictor.fit(environment(6),groups,samples=args.samples,**options)
                metrics["training_seconds"]=time.perf_counter()-start
                metrics["parameter_count"]=sum(p.numel() for p in model.parameters())
                temporary=checkpoint.with_suffix(".tmp")
                torch.save(model.export_state(),temporary)
                replace_output(temporary, checkpoint)
                (args.output/f"{tag}_training.json").write_text(json.dumps(metrics,indent=2))
            digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint.exists() else ""
            for delay in (6,8,12):
                dest=args.output/f"{tag}_d{delay}.csv"
                existing=[]
                if dest.exists():
                    with dest.open(newline="", encoding="utf8") as stream:
                        existing=list(csv.DictReader(stream))
                completed={int(r["seed"]) for r in existing}
                methods=[("step","mode"),("step","disk")] if name=="direction_lstm" else [("step","native")]
                start=time.perf_counter()
                for i in range(args.routes):
                    test_seed=3000000+i
                    if test_seed in completed:
                        continue
                    replay=[] if i==0 else None
                    results=route(environment(delay),model,name,test_seed,methods,replay)
                    for row in results:
                        row.update(train_seed=seed,predictor_sha256=digest)
                    existing.extend(results)
                    temporary=dest.with_suffix(".tmp")
                    write_csv(temporary,existing)
                    replace_output(temporary, dest)
                    if replay is not None:
                        (args.output/f"{tag}_d{delay}_replay.json").write_text(json.dumps(replay,default=int))
                    if i%20==0 or i==args.routes-1:
                        print(f"{tag} d={delay} routes={i+1}/{args.routes} seconds={time.perf_counter()-start:.1f}",flush=True)
                all_rows.extend(existing)
    write_csv(args.output/"routes.csv",all_rows)


if __name__=="__main__":
    main()
