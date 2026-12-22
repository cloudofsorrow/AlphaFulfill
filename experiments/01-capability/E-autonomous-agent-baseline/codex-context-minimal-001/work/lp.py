import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
_cache = {}
_plan = None
_last = -100000
INTERVAL = 500
GAIN = 0.0

def planning(S, left):
    global _plan
    K,I,J = inst.n_facilities,inst.n_items,inst.n_regions
    if _plan is None:
        rr=[]; cc=[]; vv=[]; er=[]; ec=[]; cost=[]; dem=[]
        col=0
        for q, items in enumerate(inst.order_types):
            for j in range(J):
                row=q*J+j; dem.append(inst.lam[q,j])
                for k in range(K):
                    er.append(row); ec.append(col)
                    if k:
                        for i in items:
                            rr.append((k-1)*I+i); cc.append(col); vv.append(1.)
                    cost.append(inst.b[k,j]+inst.c[k,list(items),j].sum()); col+=1
        A=coo_matrix((vv,(rr,cc)),shape=((K-1)*I,col)).tocsr()
        E=coo_matrix((np.ones(len(er)),(er,ec)),shape=(len(dem),col)).tocsr()
        _plan=(np.array(cost), A, E, np.array(dem))
    cost,A,E,dem=_plan
    res=linprog(cost,A_ub=A,b_ub=S[1:].ravel()/max(left,1),A_eq=E,b_eq=dem,method='highs')
    prices=np.zeros((K,I))
    if res.success: prices[1:]=-res.ineqlin.marginals.reshape(K-1,I)
    return prices

def dispatch(q, j, S, rng, artifact, t, T):
    global _last, _prices, _stock
    if t-_last>=INTERVAL:
        _prices=planning(S,T-t); _last=t; _stock=S.copy()
    items=np.array(inst.order_types[q]); key=(q,j)
    if key not in _cache:
        masks=np.array([[bool(m & (1<<k)) for k in range(inst.n_facilities)] for m in range(1,1<<inst.n_facilities)])
        _cache[key]=(masks,masks@inst.b[:,j])
    masks,fixed=_cache[key]
    price=_prices[:,items].copy()
    if GAIN:
        target=_stock[1:,items]*(T-t)/(T-_last)
        price[1:]+=GAIN*(target-S[1:,items])/np.sqrt(target+1)
    costs=inst.c[:,items,j]+price
    costs[S[:,items]<1]=np.inf
    vals=np.where(masks[:,:,None],costs[None,:,:],np.inf)
    best=np.argmin(np.min(vals,axis=1).sum(axis=1)+fixed)
    assign=np.argmin(vals[best],axis=0)
    return dict(zip(items.tolist(),assign.tolist()))
