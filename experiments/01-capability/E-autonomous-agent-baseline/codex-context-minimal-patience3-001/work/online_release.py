import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
INTERVAL=100000
GAIN=0.75
ROUNDS=15
_last=-100000
_state=None
_stock=None
_cache={}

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
    seen.add(key); col=len(cost); eq.append(row)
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
        res=linprog(cost,A_ub=A,b_ub=S[1:].ravel()/max(1,left),A_eq=E,b_eq=inst.lam.ravel(),method='highs')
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
            best=np.argmin(scores)
            if scores[best] < res.eqlin.marginals[row]-1e-7:
                added+=add(row,items,vals[best].argmin(axis=0),j)
        if not added: break
    return prices

def dispatch(q,j,S,rng,artifact,t,T):
    global _last,_prices,_stock,_prev_t
    if t-_last>=INTERVAL:
        _prices=planning(S,T-t); _last=t
    elif _stock is not None:
        expected=np.maximum(0.,_stock[1:]-(-0.5)*np.sqrt(_stock[1:])*min(1.,(T-t)/500.))*(t-_prev_t)/max(T-_prev_t,1)
        delta=_stock[1:]-S[1:]-expected
        _prices[1:]=np.maximum(0.,_prices[1:]+GAIN*delta/np.sqrt(S[1:]+10.))
    _stock=S.copy(); _prev_t=t
    items=np.array(inst.order_types[q]); masks=_state[0]
    if (q,j) not in _cache: _cache[q,j]=masks@inst.b[:,j]
    price=_prices[:,items].copy()
    costs=inst.c[:,items,j]+price
    costs[S[:,items]<1]=np.inf
    vals=np.where(masks[:,:,None],costs[None,:,:],np.inf)
    best=np.argmin(vals.min(axis=1).sum(axis=1)+_cache[q,j])
    return dict(zip(items.tolist(),vals[best].argmin(axis=0).tolist()))
