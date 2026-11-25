"""Group C paired comparisons against the common linear baseline."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import numpy as np

from experiments.paired_rules import write_csv

ROOT=Path("results/group_c")
NEURAL={"rnn","lstm","gru","tcn","direction_lstm"}


def main():
    with (ROOT/"routes.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==12000
    grouped=defaultdict(list)
    linear={}
    seen=set()
    hashes={}
    expected={"direct","linear","var","rnn","lstm","gru","tcn","direction_lstm","goal_filter","oracle"}
    assert {r["predictor"] for r in rows}==expected
    assert {int(r["delay"]) for r in rows}=={6,8,12}
    for row in rows:
        key=row["predictor"],row["train_seed"],row["delay"],row["seed"]
        assert key not in seen
        seen.add(key)
        model=row["predictor"]
        assert row["controller"]=="step"
        assert row["point"]==("disk" if model in {"direction_lstm","goal_filter"} else "native")
        assert (row["oracle"]=="True")== (model=="oracle")
        assert 0 < int(row["completion"]) <= 150
        assert int(row["success"]) or int(row["completion"])==150
        if model in NEURAL or model in {"var","goal_filter"}:
            tag=f'{model}_{row["train_seed"]}'
            if tag not in hashes:
                folder="group_b" if model in {"lstm","direction_lstm"} else "group_c"
                hashes[tag]=hashlib.sha256((Path("outputs")/folder/(tag+".pt")).read_bytes()).hexdigest()
            assert row["predictor_sha256"]==hashes[tag]
        else:
            assert not row["predictor_sha256"]
        if model=="oracle":
            assert float(row["mean_error"])==0 and float(row["radius_hit"])==1
        grouped[row["predictor"],row["delay"]].append(row)
        if row["predictor"]=="linear":
            linear[row["delay"],row["seed"]]=row
    summaries,pairs,comparisons=[],[],[]
    for (model,delay),items in grouped.items():
        assert len(items)==(600 if model in NEURAL else 200)
        assert {int(r["seed"]) for r in items}==set(range(3000000,3000200))
        expected_seeds={"0","1","2"} if model in NEURAL else {"0"} if model in {"var","goal_filter"} else {""}
        assert {r["train_seed"] for r in items}==expected_seeds
        for seed in expected_seeds:
            assert sum(r["train_seed"]==seed for r in items)==200
        collected=[int(r["acquisition"]) for r in items if r["acquisition"]]
        summaries.append(dict(model=model,delay=delay,initialization_seeds=3 if model in NEURAL else 0,
            fitted_models=3 if model in NEURAL else int(model in ("var","goal_filter")),
            test_routes=200,oracle=model=="oracle",
            task_success=mean(int(r["success"]) for r in items),
            sensing_success=mean(int(r["collected"]) for r in items),
            completion=mean(int(r["completion"]) for r in items),
            acquisition_when_collected=mean(collected) if collected else "",
            mean_error=mean(float(r["mean_error"]) for r in items),
            radius_hit=mean(float(r["radius_hit"]) for r in items)))
        if model=="linear":
            continue
        route_differences=defaultdict(list)
        successes=[]
        for row in items:
            baseline=linear[delay,row["seed"]]
            delta=int(row["completion"])-int(baseline["completion"])
            success=int(row["success"])-int(baseline["success"])
            successes.append(success)
            route_differences[row["seed"]].append(delta)
            pairs.append(dict(model=model,reference="linear",delay=delay,train_seed=row["train_seed"],
                seed=row["seed"],oracle=model=="oracle",completion_delta=delta,success_delta=success,
                sensing_delta=int(row["collected"])-int(baseline["collected"])))
        values=np.array([mean(v) for v in route_differences.values()])
        ci=np.quantile(np.random.default_rng(42).choice(values,(10000,len(values))).mean(1),[.025,.975])
        comparisons.append(dict(model=model,delay=delay,oracle=model=="oracle",
            completion_delta=values.mean(),success_delta=mean(successes),ci_low=ci[0],ci_high=ci[1]))
    (ROOT/"verification.json").write_text(json.dumps(dict(total_rows=len(rows),unique_conditions=len(grouped),
        routes_per_condition=200,checkpoint_sha256=hashes,oracle_error_zero=True,
        controller="step",delays=[6,8,12],neural_seeds=[0,1,2]),indent=2))
    write_csv(ROOT/"summary.csv",summaries)
    write_csv(ROOT/"paired_routes.csv",pairs)
    write_csv(ROOT/"paired_summary.csv",comparisons)
    extra=[]
    for delay in ("6","8","12"):
        goal={r["seed"]:r for r in grouped["goal_filter",delay]}
        differences=defaultdict(list)
        for row in grouped["direction_lstm",delay]:
            differences[row["seed"]].append(int(goal[row["seed"]]["completion"])-int(row["completion"]))
        values=np.array([mean(v) for v in differences.values()])
        ci=np.quantile(np.random.default_rng(42).choice(values,(10000,len(values))).mean(1),[.025,.975])
        extra.append(dict(model="goal_filter",reference="direction_lstm",delay=delay,
            completion_delta=values.mean(),ci_low=ci[0],ci_high=ci[1]))
    write_csv(ROOT/"goal_vs_direction.csv",extra)
    metrics=[]
    for path in sorted(ROOT.glob("*_training.json")):
        m=json.loads(path.read_text())
        metrics.append(dict(model=m["model_type"],seed=m.get("seed",""),
            parameters=m.get("parameter_count",""),best_epoch=m.get("best_epoch",""),
            training_seconds=m.get("training_seconds",""),reused_from=m.get("reused_from","")))
    write_csv(ROOT/"training_summary.csv",metrics)


if __name__=="__main__":
    main()
