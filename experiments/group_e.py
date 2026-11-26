"""E: DQN input/prior ablations; fixed environment-step budget and validation selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import csv
import numpy as np
import torch
from deploy.policy import Policy
from evaluate import check_test_seeds, evaluate_episode
from experiments.paired_rules import environment, write_csv
from train import train
from uav_demo.config import TrainConfig
from uav_demo.environment import GridWorldEnv
from uav_demo.linear_prediction import LinearPredictor
from uav_demo.observation import DEFAULT_OBSERVATION_FEATURES

CASES=('E1','E2','E3','E4','E5','E3_h3')

def configuration(case,seed,smoke):
    predicted=case!='E1'
    rule_input=case in ('E3','E4','E3_h3')
    return TrainConfig(algorithm='dqn',seed=seed,total_steps=512 if smoke else 600000,
        rollout_steps=256 if smoke else 1000,eval_every_steps=256 if smoke else 10000,
        eval_episodes=2 if smoke else 50,test_episodes=2 if smoke else 200,
        use_motion_prediction=predicted,prediction_model_type='linear',
        rule_source='predictor' if predicted else 'linear',rule_prior=0.1 if case in ('E4','E5') else 0.0,
        observation_features=DEFAULT_OBSERVATION_FEATURES+(('rule_action',) if rule_input else ()),
        prediction_steps=(4,8,12) if case=='E3_h3' else (1,),
        hidden_sizes=(128,128,128),activation='leaky_relu',device='cpu',prediction_device='cpu',
        epsilon_decay_steps=60000,learning_starts=64 if smoke else 1000,log_every=100)


def run_job(case,delay,seed,smoke):
    root=Path('outputs/group_e_smoke/results' if smoke else 'results/group_e')
    models=Path('outputs/group_e_smoke/models' if smoke else 'outputs/group_e')
    tag=f'{case}_d{delay}_s{seed}'
    folder=models/tag
    folder.mkdir(parents=True,exist_ok=True);root.mkdir(parents=True,exist_ok=True)
    cfg=configuration(case,seed,smoke);env_cfg=environment(delay)
    contract=json.loads(json.dumps(dict(environment=asdict(env_cfg),training=asdict(cfg))))
    path=folder/'contract.json'
    if path.exists(): assert json.loads(path.read_text())==contract
    path.write_text(json.dumps(contract,indent=2))
    complete=folder/'model.pt'
    start=time.perf_counter()
    if complete.exists():
        saved=torch.load(complete,weights_only=True)
        if not saved.get('run_metadata',{}).get('run_complete'):
            raise RuntimeError(f'Interrupted training at {folder}; checkpoint has no replay/optimizer resume state')
        assert saved['environment_steps']==cfg.total_steps
    else:
        if (folder/'training.csv').exists():
            raise RuntimeError(f'Incomplete training at {folder}; preserve it before a fresh run')
        train(env_cfg,cfg,folder,motion_predictor=LinearPredictor() if cfg.use_motion_prediction else None)
        (folder/'timing.json').write_text(json.dumps(dict(training_seconds=time.perf_counter()-start)))
    checkpoint=folder/'best_model.pt'
    policy=Policy(checkpoint);agent=policy.agent
    assert agent.config.hidden_sizes==(128,128,128) or list(agent.config.hidden_sizes)==[128,128,128]
    assert agent.config.activation=='leaky_relu'
    assert not agent.config.network_uses_true_future
    check_test_seeds(agent,cfg.test_seed,cfg.test_episodes)
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    rows=[]
    env=GridWorldEnv(env_cfg)
    for i in range(cfg.test_episodes):
        result=evaluate_episode(agent,env,cfg.test_seed+i)
        rows.append(dict(case=case,delay=delay,train_seed=seed,seed=result['seed'],
            success=int(result['success']),collected=int(result['sensing_complete']),
            acquisition=result['sensing_complete_step'],completion=result['steps'] if result['success'] else env_cfg.max_steps,
            checkpoint_sha256=digest))
    write_csv(root/(tag+'.csv'),rows)
    # Deployment interface replay must agree with the evaluation agent at every step.
    replay=[];obs,_=env.reset(seed=cfg.test_seed)
    while True:
        mask=env.valid_action_mask()
        action=policy.act(obs)
        assert action==agent.choose_action(obs,mask=mask)
        np.testing.assert_array_equal(policy.valid_mask(obs),mask)
        features=agent._features(obs)
        assert features.size==agent.network_input_size
        replay.append(dict(time=obs['time'],uav=obs['uav_pos'],action=action,
            rule_action=agent.rule_action(obs),features=features.tolist()))
        obs,_,term,trunc,info=env.step(action)
        if term or trunc: break
    (root/(tag+'_replay.json')).write_text(json.dumps(replay,default=int))
    metadata=dict(case=case,delay=delay,train_seed=seed,environment=asdict(env_cfg),
        config=asdict(agent.config),metadata=agent.run_metadata,base_features=list(cfg.observation_features),
        base_dimension=agent.observation_size,network_input_dimension=agent.network_input_size,
        rule_target_horizon=1,network_horizons=list(cfg.prediction_steps) if cfg.use_motion_prediction else [],
        rule_source=cfg.rule_source,rule_prior=cfg.rule_prior,hidden_sizes=list(cfg.hidden_sizes),
        activation=agent.config.activation,uses_true_future=False,checkpoint_sha256=digest,
        trained_environment_steps=cfg.total_steps,selected_environment_steps=agent.environment_steps,
        separate_prior_action=agent._separate_rule,parameter_counts=agent.parameter_counts())
    (root/(tag+'_metadata.json')).write_text(json.dumps(metadata,indent=2))
    print(f'FINISHED {tag}: {len(rows)} test routes',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--job',nargs=3,metavar=('CASE','DELAY','SEED'))
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.job:
        case,delay,seed=args.job
        assert case in CASES
        run_job(case,int(delay),int(seed),args.smoke)
        return
    root=Path('outputs/group_e_smoke/results' if args.smoke else 'results/group_e')
    models=Path('outputs/group_e_smoke/models' if args.smoke else 'outputs/group_e')
    root.mkdir(parents=True,exist_ok=True);models.mkdir(parents=True,exist_ok=True)
    jobs=[(case,delay,seed) for delay in [6,8,12] for seed in ([0] if args.smoke else [0,1,2]) for case in CASES]
    protocol=dict(cases=list(CASES),delays=[6,8,12],train_seeds=[0] if args.smoke else [0,1,2],
        test_routes=2 if args.smoke else 200,total_steps=512 if args.smoke else 600000,
        selected_by='validation only',pure_rule_reference='results/group_c/linear_None_d*.csv',
        configs={case:asdict(configuration(case,0,args.smoke)) for case in CASES})
    protocol=json.loads(json.dumps(protocol));path=root/'protocol.json'
    if path.exists(): assert json.loads(path.read_text())==protocol
    path.write_text(json.dumps(protocol,indent=2))
    def launch(job):
        case,delay,seed=job;tag=f'{case}_d{delay}_s{seed}'
        print(f'START {tag}',flush=True)
        command=[sys.executable,'-u','-m','experiments.group_e','--job',case,str(delay),str(seed)]
        if args.smoke: command.append('--smoke')
        with (models/(tag+'.log')).open('a',encoding='utf8') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(f'DONE {tag}',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(launch,jobs))
    rows=[]
    for case,delay,seed in jobs:
        rows.extend(csv.DictReader((root/f'{case}_d{delay}_s{seed}.csv').open()))
    write_csv(root/'routes.csv',rows)
    print(f'ALL FINISHED {len(rows)} test episodes',flush=True)

if __name__=='__main__':main()
