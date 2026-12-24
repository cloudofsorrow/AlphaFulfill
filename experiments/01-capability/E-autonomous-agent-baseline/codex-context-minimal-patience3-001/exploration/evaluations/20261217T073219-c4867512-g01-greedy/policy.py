import numpy as np
_cache = {}
def dispatch(q, j, S, rng, artifact, t, T):
    items = np.array(inst.order_types[q])
    key = (q,j)
    if key not in _cache:
        masks = np.array([[bool(m & (1<<k)) for k in range(inst.n_facilities)] for m in range(1,1<<inst.n_facilities)])
        _cache[key] = (masks, masks @ inst.b[:,j])
    masks, fixed = _cache[key]
    costs = inst.c[:,items,j].copy()
    costs[S[:,items]<1] = np.inf
    vals = np.where(masks[:,:,None],costs[None,:,:],np.inf)
    best = np.argmin(np.min(vals,axis=1).sum(axis=1)+fixed)
    assign = np.argmin(vals[best],axis=0)
    return dict(zip(items.tolist(),assign.tolist()))
