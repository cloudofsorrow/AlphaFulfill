import numpy as np
K=inst.n_facilities
subsets=np.array([[bool(m & (1<<k)) for k in range(K)] for m in range(1,1<<K)])
box=subsets @ inst.b
items_list=[np.array(x,dtype=int) for x in inst.order_types]
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
I=inst.n_items
ar=[]; ac=[]; av=[]; er=[]; ec=[]; ev=[]; objective=[]; demands=[]
row=(K-1)*I
for q,items in enumerate(inst.order_types):
    for j in range(inst.n_regions):
        if inst.lam[q,j]<=0: continue
        ys=[]
        for k in range(K):
            ys.append(len(objective)); objective.append(inst.b[k,j])
        for i in items:
            eq=len(demands); demands.append(inst.lam[q,j])
            for k in range(K):
                col=len(objective); objective.append(inst.c[k,i,j])
                er.append(eq); ec.append(col); ev.append(1.)
                if k:
                    ar.append((k-1)*I+i); ac.append(col); av.append(1.)
                ar.extend([row,row]); ac.extend([col,ys[k]]); av.extend([1.,-1.]); row+=1
A=coo_matrix((av,(ar,ac)),shape=(row,len(objective))).tocsr()
E=coo_matrix((ev,(er,ec)),shape=(len(demands),len(objective))).tocsr()
demands=np.array(demands)
prices=np.zeros((K,I))
last=-100000
reference=inst.S.copy()
rate=np.zeros((K,I))
def update(S,remaining):
    global prices,reference,rate
    accumulated=np.zeros((K-1,I)); consumption=np.zeros((K-1,I)); count=0
    for shock in [-0.75,0.75]:
        rhs=np.zeros(row)
        rhs[:(K-1)*I]=np.maximum(0,S[1:]+shock*np.sqrt(S[1:])).ravel()
        result=linprog(objective,A_ub=A,b_ub=rhs,A_eq=E,b_eq=demands*remaining,bounds=(0,None),method='highs')
        if result.success:
            accumulated-=result.ineqlin.marginals[:(K-1)*I].reshape(K-1,I)
            consumption+=(A[:(K-1)*I]@result.x).reshape(K-1,I)
            count+=1
    if count:
        prices[1:]=accumulated/count
        rate[1:]=consumption/(count*max(remaining,1))
        reference=S.copy()

def dispatch(q,j,S,rng,artifact,t,T):
    global last
    if t-last>=max(25,min(500,(T-t)//10)):
        update(S,T-t)
        last=t
    penalty=prices.copy()
    if 0.25:
        target=reference[1:]-rate[1:]*(t-last)
        penalty[1:]+=0.25*(target-S[1:])/np.sqrt(1+target.clip(0))
        penalty=penalty.clip(0)
    penalty*=min(1.0,(T-t)/100.0)
    items=items_list[q]
    costs=np.where(S[:,items]>0,inst.c[:,items,j]+penalty[:,items],1e12)
    values=np.where(subsets[:,:,None],costs[None,:,:],1e12)
    choice=values.argmin(axis=1)
    score=values.min(axis=1).sum(axis=1)+box[:,j]
    best=choice[score.argmin()]
    return dict(zip(items,best))
