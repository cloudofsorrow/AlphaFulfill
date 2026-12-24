import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
INTERVAL=100
GAIN=0.0
ROUNDS=5
_last=-100000
_state=None
_cache={}
_allocs=[]
_mix={}
_credits={}
DETERMINISTIC=True

def setup():
    global _state
    K,I,J=inst.n_facilities,inst.n_items,inst.n_regions
    masks=np.array([[bool(m&(1<<k)) for k in range(K)] for m in range(1,1<<K)])
    rows=[]; cols=[]; values=[]; eq=[]; costs=[]; seen=set(); groups=[]
    for q,its in enumerate(inst.order_types):
        items=np.array(its)
        for j in range(J):
            groups.append((q,j,items,inst.c[:,items,j],masks@inst.b[:,j]))
    _state=[masks,rows,cols,values,eq,costs,seen,groups]
    for row,(q,j,items,c,f) in enumerate(groups):
        for k in range(K):
            add(row,items,np.full(len(items),k),j)

def add(row,items,ks,j):
    masks,rr,cc,vv,eq,cost,seen,groups=_state
    key=(row,tuple(ks))
    if key in seen: return False
    seen.add(key); col=len(cost); eq.append(row); _allocs.append(np.array(ks))
    for i,k in zip(items,ks):
        if k: rr.append((k-1)*inst.n_items+i); cc.append(col); vv.append(1.)
    cost.append(inst.c[ks,items,j].sum()+inst.b[np.unique(ks),j].sum())
    return True

def planning(S,left):
    if _state is None: setup()
    masks,rr,cc,vv,eq,cost,seen,groups=_state
    K,I=inst.n_facilities,inst.n_items
    for iteration in range(ROUNDS):
        n=len(cost)
        A=coo_matrix((vv,(rr,cc)),shape=((K-1)*I,n)).tocsr()
        E=coo_matrix((np.ones(n),(eq,np.arange(n))),shape=(len(groups),n)).tocsr()
        res=linprog(cost,A_ub=A,b_ub=np.maximum(0.,S[1:].ravel()-(-0.1)*np.sqrt(S[1:].ravel())*min(1.,left/500.))/max(1,left),A_eq=E,b_eq=inst.lam.ravel(),method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9,'ipm_optimality_tolerance':1e-10})
        prices=np.zeros((K,I))
        if not res.success: return prices
        prices[1:]=-res.ineqlin.marginals.reshape(K-1,I)
        if iteration==ROUNDS-1: break
        added=0
        for row,(q,j,items,c,fixed) in enumerate(groups):
            v=c+prices[:,items]
            v[S[:,items]<1]=np.inf
            vals=np.where(masks[:,:,None],v[None,:,:],np.inf)
            scores=vals.min(axis=1).sum(axis=1)+fixed
            for best in np.argsort(scores)[:3]:
                if scores[best] < res.eqlin.marginals[row]-1e-7:
                    added+=add(row,items,vals[best].argmin(axis=0),j)
        if not added: break
    _mix.clear()
    active={}
    for idx in np.flatnonzero(res.x>1e-10):
        row=eq[idx]
        if row not in active: active[row]=[]
        active[row].append(idx)
    for row,indices in active.items():
        indices=np.array(indices)
        weights=res.x[indices]; weights=weights/weights.sum()
        _mix[row]=(indices,weights)
    return prices

def dispatch(q,j,S,rng,artifact,t,T):
    global _last,_prices,_stock
    row=q*inst.n_regions+j
    depleted=False
    if row in _mix and t-_last>=25:
        requested=np.array(inst.order_types[q])
        depleted=any(np.any(S[_allocs[idx],requested]<1) for idx in _mix[row][0])
    if depleted or t-_last>=max(25,min(500,(T-t)//10)):
        _prices=planning(S,T-t); _last=t; _stock=S.copy()
    items=np.array(inst.order_types[q]); masks=_state[0]
    row=q*inst.n_regions+j
    if row in _mix:
        indices,weights=_mix[row]
        if DETERMINISTIC:
            for idx,w in zip(indices,weights): _credits[int(idx)]=_credits.get(int(idx),0.)+w
            idx=int(max(indices,key=lambda i: _credits.get(int(i),0.)+0.5*stock_balance(i,items,S,_stock,(T-t)/(T-_last))))
            _credits[idx]-=1.
        else:
            idx=int(rng.choice(indices,p=weights))
        ks=_allocs[idx]
        if np.all(S[ks,items]>=1): return dict(zip(items.tolist(),ks.tolist()))
    if (q,j) not in _cache: _cache[q,j]=masks@inst.b[:,j]
    price=_prices[:,items].copy()
    target=_stock[1:,items]*(T-t)/(T-_last)
    price[1:]+=GAIN*(target-S[1:,items])/np.sqrt(target+1)
    costs=inst.c[:,items,j]+price
    costs[S[:,items]<1]=np.inf
    vals=np.where(masks[:,:,None],costs[None,:,:],np.inf)
    best=np.argmin(vals.min(axis=1).sum(axis=1)+_cache[q,j])
    return dict(zip(items.tolist(),vals[best].argmin(axis=0).tolist()))

def stock_balance(idx,items,S,stock,ratio):
    ks=_allocs[int(idx)]
    real=ks>0; k=ks[real]; it=items[real]
    target=stock[k,it]*ratio
    return np.sum((S[k,it]-target)/np.sqrt(target+1.))
