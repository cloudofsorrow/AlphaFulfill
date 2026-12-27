"""Clipped PPO on Basic with integer actions and the same pooled GNN as HDPO."""
import copy, hashlib, json, sys, time
from pathlib import Path
import torch
from torch import nn
from static.src.scenarios.jasin_sinha import Instance
from static.src.base_algorithm.hdpo_fc.diffsim import make_episode_batch
from static.src.base_algorithm.hdpo_fc.model_gnn import HDPOGNN, build_period_features

ROOT = Path(__file__).resolve().parent
B, W, T, E = 100, 20, 10000, 20
FIELDS = 'q_idx j_idx valid item_ids row_valid order_len lam_q_t lam_j_t basket_t'.split()
INPUTS = ('fc_feats', 'item_feats', 'edge_feats', 'row_valid', 'feasible')
GAMMA, LAMBDA, CLIP, ENTROPY, PASSES = .99, .95, .2, .01, 3

def distribution(actor, inputs):
    fc, items, edges, rows, mask = inputs
    logits = actor(fc, items, edges, rows)
    # Keep logits below the mask sentinel, even under an extreme shared offset.
    bounded = 10. * torch.tanh(logits / 10.)
    return bounded.masked_fill(~mask, -1e9).log_softmax(-1), (logits.square()*mask).mean()

def logprob(lp, action, rows):
    return (lp.gather(-1, action[...,None]).squeeze(-1)*rows).sum(-1)

def value_input(f, valid):
    fc = f['fc_feats']
    stock = fc[:,1:,:-13]
    return torch.cat((fc[:,0,-10:], stock.mean(-1), (stock>0).float().mean(-1),
                      f['edge_feats'].mean((1,2)),valid.float()[:,None]),dim=1)

def transition(state, f, action, valid):
    # One assignment per ordered SKU. Pay one box fee per warehouse used.
    active = valid[:,None] & f['row_valid']
    x = torch.zeros_like(f['c_pair']).scatter_(2, action[...,None],1.)*active[...,None]
    cost = (x*f['c_pair']).sum((1,2)) + ((x.sum(1)>0)*f['b_pair']).sum(1)
    delta = torch.zeros_like(state).scatter_add_(2,f['item_ids'][:,None].expand_as(x.transpose(1,2)),x.transpose(1,2))
    state[:,1:].sub_(delta[:,1:])
    return cost

def train(seed):
    start=time.monotonic()
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=True
    paths=[Path(f'static/data/instances/basic_20/basic_{n:03d}') for n in range(1,21)]
    insts=[Instance.load(p) for p in paths]
    assert all(i.T==T and i.n_facilities==5 for i in insts)
    assert all(len(set(order))==len(order) for i in insts for order in i.order_types)
    out=ROOT/f'seed{seed}'
    out.mkdir(exist_ok=True)
    config=dict(algorithm='PPO',seed=seed,hidden=128,depth=2,mp_rounds=2,pool_stock=True,
        cost_normalization='common',batch=B,window=W,epochs=E,horizon=T,lr=.0001,optimizer='Adam',
        gamma=GAMMA,gae_lambda=LAMBDA,clip=CLIP,entropy=ENTROPY,passes=PASSES,grad_clip=1.,logit_limit=10.,logit_penalty=1e-4,
        reward='(12 * arrival - actual cost) / 10',tf32=True,torch_version=str(torch.__version__),
        instances={p.name:{n:hashlib.sha256((p/n).read_bytes()).hexdigest()
                       for n in ('meta.json','arrays.npz')} for p in paths})
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    def batch(epoch):
        seeds=[1000000+seed*10000+epoch*B+i for i in range(B)]
        return make_episode_batch(insts*(B//20),arrival_seeds=seeds,device='cuda').batch
    full=batch(0)
    fixed=copy.copy(full)
    fixed.period_offset=torch.zeros((),device='cuda')
    for k in FIELDS:
        setattr(fixed,k,getattr(full,k)[:,:W+1].contiguous())
    state=full.S0.clone()
    scale=torch.tensor([max(i.c.max(),i.b.max()) for i in insts]*(B//20),dtype=torch.float32,device='cuda')
    actor=HDPOGNN(33,11,hidden=128,depth=2,mp_rounds=2,pool_stock=True).cuda()
    critic=nn.Sequential(nn.Linear(23,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1)).cuda()
    opt=torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=config['lr'],fused=True)

    @torch.no_grad()
    def collect():
        obs,actions,oldlog,costs,features=[],[],[],[],[]
        for t in range(W+1):
            f=build_period_features(fixed,state,t,min_stock=1.-1e-6)
            valid=fixed.valid[:,t]
            features.append(value_input(f,valid))
            if t==W: break
            inp=tuple(f[k] for k in INPUTS)
            lp,_=distribution(actor,inp)
            # Gumbel-max sampling, independently per item.
            a=(lp-torch.empty_like(lp).exponential_().clamp_min_(1e-20).log()).argmax(-1)
            costs.append(transition(state,f,a,valid)*scale)
            obs.append(inp)
            actions.append(a)
            oldlog.append(logprob(lp,a,f['row_valid']))
        x=torch.stack(features)
        v=critic(x).squeeze(-1)
        v[-1].mul_(fixed.period_offset+W<T)
        cost=torch.stack(costs)
        valid=fixed.valid[:,:W].T
        reward=(12*valid.float()-cost)/10
        delta=reward+GAMMA*v[1:]-v[:-1]
        adv=delta.clone()
        for t in reversed(range(W-1)):
            adv[t].add_(adv[t+1],alpha=GAMMA*LAMBDA)
        target=adv+v[:-1]
        avg=(adv*valid).sum()/valid.sum()
        adv=(adv-avg)*valid
        adv=adv/((adv.square().sum()/valid.sum()).sqrt()+1e-8)
        return (tuple(torch.cat(c) for c in zip(*obs)), torch.cat(actions), torch.cat(oldlog),
                valid.reshape(-1),adv.flatten(),x[:-1].flatten(0,1),target.flatten(),cost.mean(1).sum())

    def update(data):
        inp,a,old,valid,adv,x,target,_=data
        opt.zero_grad(set_to_none=True)
        lp,penalty=distribution(actor,inp)
        ratio=(logprob(lp,a,inp[3])-old).exp()
        clipped=ratio.clamp(1-CLIP,1+CLIP)
        entropy=-(lp.exp()*lp).sum(-1).mul(inp[3]).sum(-1)
        ent=(entropy*valid).sum()/valid.sum()
        pi=-torch.minimum(ratio*adv,clipped*adv).sum()/valid.sum()-ENTROPY*ent
        vf=(critic(x).squeeze(-1)-target).square().mean()
        (pi+.5*vf+1e-4*penalty).backward()
        ag=nn.utils.clip_grad_norm_(actor.parameters(),1.)
        cg=nn.utils.clip_grad_norm_(critic.parameters(),1.)
        return torch.stack((pi.detach(),vf.detach(),ent.detach(),ag,cg,data[-1]))

    for _ in range(3):
        state.copy_(full.S0)
        update(collect())
    rollout,learn=torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
    with torch.cuda.graph(rollout,stream=torch.cuda.current_stream()):
        data=collect()
    with torch.cuda.graph(learn,stream=torch.cuda.current_stream()):
        metrics=update(data)
    step=0
    for epoch in range(E):
        if epoch: full=batch(epoch)
        state.copy_(full.S0)
        total=0.
        for t in range(0,T,W):
            fixed.period_offset.fill_(t)
            for k in FIELDS:
                src=getattr(full,k)
                dst=getattr(fixed,k)
                if t+W<T: dst.copy_(src[:,t:t+W+1])
                else: dst[:,:W].copy_(src[:,t:t+W])
            rollout.replay()
            for _ in range(PASSES):
                learn.replay()
                if not bool(torch.isfinite(metrics).all()): raise FloatingPointError(metrics)
                opt.step()
            step+=1
            total+=float(metrics[-1])
            if step in (1,10) or step%100==0:
                print(json.dumps(dict(epoch=epoch+1,rollouts=step,periods=step*B*W,
                     metrics=metrics.tolist(),episode_cost_to_date=total,
                     elapsed_s=round(time.monotonic()-start,3))),flush=True)
        assert state[:,1:].min()>=0
        ckpt=dict(config,model_state_dict=actor.state_dict(),epoch=epoch+1,steps=step*PASSES)
        torch.save(ckpt,out/'saving.pt')
        (out/'saving.pt').replace(out/f'epoch{epoch+1:02d}.pt')
        torch.save(dict(critic=critic.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1),
                   out/'latest_training_state.pt')

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        train(int(sys.argv[1]))
