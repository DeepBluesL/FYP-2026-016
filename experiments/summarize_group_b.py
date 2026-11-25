"""Summarize Group B, pairing each learned seed with the same routes."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import numpy as np
from experiments.paired_rules import write_csv

ROOT=Path("results/group_b")


def main():
    with (ROOT/"routes.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    grouped=defaultdict(list)
    indexed={}
    for row in rows:
        method=row["predictor"]+"_"+row["point"]
        seed=row["train_seed"]
        grouped[int(row["delay"]),method].append(row)
        key=(row["delay"],method,seed,row["seed"])
        assert key not in indexed
        indexed[key]=row
    summary=[]
    for (delay,method),items in grouped.items():
        acquired=[int(r["acquisition"]) for r in items if r["acquisition"]]
        summary.append(dict(delay=delay,method=method,
            training_seeds=len({r["train_seed"] for r in items if r["train_seed"]}),
            routes=len({r["seed"] for r in items}),
            task_success=mean(int(r["success"]) for r in items),
            sensing_success=mean(int(r["collected"]) for r in items),
            completion=mean(int(r["completion"]) for r in items),
            acquisition_when_collected=mean(acquired) if acquired else "",
            mean_error=mean(float(r["mean_error"]) for r in items),
            radius_hit=mean(float(r["radius_hit"]) for r in items)))
    pairs=[]
    comparisons=[("lstm_native","linear_native"),("direction_lstm_mode","lstm_native"),
                 ("direction_lstm_disk","direction_lstm_mode"),("direction_lstm_disk","linear_native")]
    for delay in ("6","8","12"):
        for method,reference in comparisons:
            for row in grouped[int(delay),method]:
                baseline=indexed[delay,reference,"" if reference=="linear_native" else row["train_seed"],row["seed"]]
                pairs.append(dict(delay=delay,method=method,reference=reference,
                    train_seed=row["train_seed"],seed=row["seed"],
                    completion_delta=int(row["completion"])-int(baseline["completion"]),
                    success_delta=int(row["success"])-int(baseline["success"]),
                    sensing_delta=int(row["collected"])-int(baseline["collected"])))
    aggregate=defaultdict(list)
    for row in pairs:
        aggregate[row["delay"],row["method"],row["reference"]].append(row)
    differences=[]
    for (delay,method,reference),items in aggregate.items():
        route_means=defaultdict(list)
        for row in items:
            route_means[row["seed"]].append(row["completion_delta"])
        values=np.array([mean(v) for v in route_means.values()])
        ci=np.quantile(np.random.default_rng(42).choice(values,(10000,len(values))).mean(axis=1),[.025,.975])
        differences.append(dict(delay=delay,method=method,reference=reference,
            completion_delta=mean(r["completion_delta"] for r in items),
            success_delta=mean(r["success_delta"] for r in items),
            sensing_delta=mean(r["sensing_delta"] for r in items),
            route_bootstrap_low=ci[0],route_bootstrap_high=ci[1]))
    write_csv(ROOT/"summary.csv",summary)
    write_csv(ROOT/"paired_routes.csv",pairs)
    write_csv(ROOT/"paired_summary.csv",differences)


if __name__=="__main__":
    main()
