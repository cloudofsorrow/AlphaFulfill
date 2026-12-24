import numpy as np
K=inst.n_facilities
subsets=np.array([[bool(m & (1<<k)) for k in range(K)] for m in range(1,1<<K)])
box=subsets @ inst.b
items_list=[np.array(x,dtype=int) for x in inst.order_types]
def dispatch(q,j,S,rng,artifact,t,T):
    items=items_list[q]
    costs=np.where(S[:,items]>0,inst.c[:,items,j],1e12)
    values=np.where(subsets[:,:,None],costs[None,:,:],1e12)
    choice=values.argmin(axis=1)
    score=values.min(axis=1).sum(axis=1)+box[:,j]
    best=choice[score.argmin()]
    return dict(zip(items,best))
