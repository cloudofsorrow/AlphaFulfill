"""Replay the same integer decisions in PPO and the main-table simulator."""
from train import *
from static.src.base_algorithm.jasin_sinha.simulator import simulate
import numpy as np

def check():
    torch.manual_seed(208)
    paths=[Path(f'static/data/instances/basic_20/basic_{i:03d}') for i in [1,7,20]]
    cases=[Instance.load(path) for path in paths]
    sim=make_episode_batch(cases, arrival_seeds=[111]*len(cases))
    eb,state=sim.batch,sim.S
    scale=torch.tensor([max(inst.b.max(),inst.c.max()) for inst in cases])
    stored=[]
    costs=[]
    for t in range(T):
        f=build_period_features(eb,state,t,min_stock=1.-1e-6)
        # Exercise split orders, stockouts, fallback, no arrivals and padding.
        raw=torch.rand(f['feasible'].shape)
        raw[:,:,0]-=.5
        action=raw.masked_fill(~f['feasible'],-1e9).argmax(-1)
        stored.append((action.numpy(),state.numpy().copy()))
        costs.append((transition(state,f,action,eb.valid[:,t])*scale).numpy())
    assert state[:,1:].min()>=0
    out={}
    for n,inst in enumerate(cases):
        def dispatch(q,j,S,rng,t):
            a,before=stored[t]
            assert np.array_equal(S,before[n])
            return {sku:int(a[n,k]) for k,sku in enumerate(inst.order_types[q])}
        ref=simulate(inst,dispatch,pass_period=True,arrival_seed=111,record_trace=True)
        np.testing.assert_allclose(np.array(costs)[:,n],ref.per_period_cost,atol=1e-5,rtol=1e-6)
        assert np.array_equal(ref.final_inventory,state[n].numpy())
        out[paths[n].name]=dict(orders=ref.n_arrivals,split_orders=ref.n_split_orders,
            max_cost_error=float(np.max(np.abs(np.array(costs)[:,n]-ref.per_period_cost))))
    print(json.dumps(out,indent=2))
if __name__=='__main__':check()
