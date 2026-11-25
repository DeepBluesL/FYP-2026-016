"""Aggregate Group A and compute route-paired differences from LSTM."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import numpy as np
from experiments.paired_rules import write_csv

ROOT=Path("results/group_a")


def main():
    with (ROOT/"routes.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==7200
    groups=defaultdict(list)
    reference={}
    seen=set()
    for row in rows:
        key=(row["predictor"],row["train_seed"],row["delay"],row["seed"])
        assert key not in seen
        seen.add(key)
        groups[row["predictor"],row["delay"]].append(row)
        if row["predictor"]=="direction_lstm":
            reference[row["train_seed"],row["delay"],row["seed"]]=row
    summaries,pairs,summary_pairs=[],[],[]
    for (model,delay),items in groups.items():
        assert len(items)==600
        assert {int(r["seed"]) for r in items}==set(range(3000000,3000200))
        acquired=[int(r["acquisition"]) for r in items if r["acquisition"]]
        summaries.append(dict(model=model,delay=delay,training_seeds=3,test_routes=200,
            task_success=mean(int(r["success"]) for r in items),
            sensing_success=mean(int(r["collected"]) for r in items),
            completion=mean(int(r["completion"]) for r in items),
            acquisition_when_collected=mean(acquired) if acquired else "",
            mean_error=mean(float(r["mean_error"]) for r in items),
            radius_hit=mean(float(r["radius_hit"]) for r in items)))
        if model=="direction_lstm":
            continue
        route_differences=defaultdict(list)
        seed_differences=defaultdict(list)
        for row in items:
            base=reference[row["train_seed"],delay,row["seed"]]
            difference=int(row["completion"])-int(base["completion"])
            route_differences[row["seed"]].append(difference)
            seed_differences[row["train_seed"]].append(difference)
            pairs.append(dict(model=model,reference="direction_lstm",delay=delay,
                train_seed=row["train_seed"],seed=row["seed"],completion_delta=difference,
                success_delta=int(row["success"])-int(base["success"])))
        values=np.array([mean(x) for x in route_differences.values()])
        ci=np.quantile(np.random.default_rng(42).choice(values,(10000,len(values))).mean(1),[.025,.975])
        summary_pairs.append(dict(model=model,delay=delay,completion_delta=values.mean(),
            ci_low=ci[0],ci_high=ci[1],
            seed_0_delta=mean(seed_differences["0"]),seed_1_delta=mean(seed_differences["1"]),
            seed_2_delta=mean(seed_differences["2"])))
    write_csv(ROOT/"summary.csv",summaries)
    write_csv(ROOT/"paired_routes.csv",pairs)
    write_csv(ROOT/"paired_summary.csv",summary_pairs)
    metrics=[]
    for p in sorted(ROOT.glob("*training.json")):
        m=json.loads(p.read_text())
        metrics.append(dict(model=m["model_type"],seed=m["seed"],best_epoch=m["best_epoch"],
            parameters=m["parameter_count"],training_seconds=m["training_seconds"],
            validation_log_likelihood=m["best_validation_log_likelihood"]))
    write_csv(ROOT/"training_summary.csv",metrics)


if __name__=="__main__":
    main()
