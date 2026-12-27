"""Full Basic episodes with CUDA graph replay of one truncated HDPO window."""
import copy, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from static.src.scenarios.jasin_sinha import Instance
from static.src.base_algorithm.hdpo_fc.diffsim import make_episode_batch
from static.src.base_algorithm.hdpo_fc.model_gnn import HDPOGNN
ROOT = Path(__file__).resolve().parent
B, W, T, E = 100, 20, 10000, 20
FIELDS = 'q_idx j_idx valid item_ids row_valid order_len lam_q_t lam_j_t basket_t'.split()

def train(seed):
    start = time.monotonic()
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    paths = [Path(f'static/data/instances/basic_20/basic_{n:03d}') for n in range(1,21)]
    instances = [Instance.load(path) for path in paths]
    out = ROOT/f'seed{seed}'
    out.mkdir(exist_ok=True)
    config = dict(seed=seed, hidden=128, depth=2, mp_rounds=2, pool_stock=True,
        cost_normalization='common', batch=B, window=W, epochs=E, horizon=T,
        tau=[.5,.05], tau_anneal_updates=5000, lr=.0003, grad_clip=1., optimizer='Adam', tf32=True,
        torch_version=str(torch.__version__), device=torch.cuda.get_device_name(),
        instances={path.name:{n:hashlib.sha256((path/n).read_bytes()).hexdigest()
                       for n in ('meta.json','arrays.npz')} for path in paths})
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    assert all(inst.T==T for inst in instances)
    def batch(epoch):
        seeds=[1000000+seed*10000+epoch*B+i for i in range(B)]
        return make_episode_batch(instances*(B//20),arrival_seeds=seeds,device='cuda')
    sim=batch(0)
    full=copy.copy(sim.batch)
    fixed=sim.batch
    fixed.period_offset=torch.zeros((),device='cuda')
    for k in FIELDS:
        setattr(fixed,k,getattr(full,k)[:,:W].contiguous())
    state=sim.S.clone()
    tau=torch.tensor(.5,device='cuda')
    net=HDPOGNN(33,11,hidden=128,depth=2,mp_rounds=2,pool_stock=True).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=config['lr'],fused=True)
    def segment():
        sim.S=state
        opt.zero_grad(set_to_none=True)
        loss=sim.run(net,0,W,tau).mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        state.copy_(sim.S.detach())
        return loss.detach(),norm
    for _ in range(3):
        state.copy_(full.S0)
        segment()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        loss,norm=segment()
    print('captured',time.monotonic()-start,torch.cuda.memory_allocated()/1e9)
    step=0
    for epoch in range(E):
        if epoch: full=batch(epoch).batch
        state.copy_(full.S0)
        cost=0
        for t in range(0,T,W):
            ftau=.5-.45*min(step,4999)/4999
            tau.fill_(ftau)
            fixed.period_offset.fill_(t)
            for k in FIELDS:
                getattr(fixed,k).copy_(getattr(full,k)[:,t:t+W])
            graph.replay()
            loss_val,grad=float(loss),float(norm)
            if not np.isfinite([loss_val,grad]).all():
                raise FloatingPointError((epoch,t,loss_val,grad))
            opt.step()
            cost+=loss_val
            step+=1
            if step in (1,10) or step%100==0:
                print(json.dumps(dict(epoch=epoch+1,steps=step,periods=step*B*W,
                     tau=ftau,grad_norm=grad,window_loss=loss_val,episode_cost_to_date=cost,
                     elapsed_s=round(time.monotonic()-start,3))),flush=True)
        ckpt = dict(config,model_state_dict=net.state_dict(),epoch=epoch+1,steps=step)
        torch.save(ckpt,out/'saving.pt')
        (out/'saving.pt').replace(out/f'epoch{epoch+1:02d}.pt')

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        train(int(sys.argv[1]))
