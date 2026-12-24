# Generated self-contained online fulfillment policy.
CONFIG = {'feedback': 0.25, 'shocks': [-1.299038105676658, 0.0, 1.299038105676658, 0.0], 'weights': [0.08333333333333333, 0.3333333333333333, 0.08333333333333333, 0.49999999999999994], 'max_interval': 250, 'divisor': 20, 'horizon_offset': 0, 'capacity_bias': 0.0, 'price_scale': 1.0, 'variance': 'demand', 'shock_pattern': 'common', 'terminal_fade': 25, 'sparse': True}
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
                if k and inst.S[k,i]<=0: continue
                col=len(objective); objective.append(inst.c[k,i,j])
                er.append(eq); ec.append(col); ev.append(1.)
                if k:
                    ar.append((k-1)*I+i); ac.append(col); av.append(1.)
                ar.extend([row,row]); ac.extend([col,ys[k]]); av.extend([1.,-1.]); row+=1
A=coo_matrix((av,(ar,ac)),shape=(row,len(objective))).tocsr()
E=coo_matrix((ev,(er,ec)),shape=(len(demands),len(objective))).tocsr()
demands=np.array(demands)
item_probability=np.zeros(I)
for order_index, order_items in enumerate(items_list):
    item_probability[order_items]+=inst.lam[order_index].sum()
prices=np.zeros((K,I))
last=-100000
reference=inst.S.copy()
rate=np.zeros((K,I))
def update(S,remaining):
    global prices,reference,rate
    accumulated=np.zeros((K-1,I)); consumption=np.zeros((K-1,I)); count=0
    for scenario, (shock, weight) in enumerate(zip(CONFIG['shocks'], CONFIG['weights'])):
        rhs=np.zeros(row)
        variance=S[1:]
        if CONFIG['variance']=='binomial':
            variance=S[1:] * (1-np.minimum(S[1:]/max(remaining,1),1))
        elif CONFIG['variance']=='demand':
            variance=np.minimum(S[1:], remaining * item_probability[None,:] * (1-item_probability[None,:]))
        pattern=1.0
        if CONFIG['shock_pattern']=='facility':
            pattern=np.where(np.arange(K-1)[:,None] % 2 == 0,1.0,-1.0)
        elif CONFIG['shock_pattern']=='mixed' and scenario>=2:
            pattern=np.where(np.arange(K-1)[:,None] % 2 == 0,1.0,-1.0)
        rhs[:(K-1)*I]=np.maximum(0,S[1:]+CONFIG['capacity_bias']+shock*pattern*np.sqrt(variance)).ravel()
        result=linprog(objective,A_ub=A,b_ub=rhs,A_eq=E,b_eq=demands*remaining,bounds=(0,None),method='highs')
        if result.success:
            accumulated-=weight*result.ineqlin.marginals[:(K-1)*I].reshape(K-1,I)
            consumption+=weight*(A[:(K-1)*I]@result.x).reshape(K-1,I)
            count+=weight
    if count:
        prices[1:]=CONFIG['price_scale']*accumulated/count
        rate[1:]=consumption/(count*max(remaining,1))
        reference=S.copy()

def dispatch(q,j,S,rng,artifact,t,T):
    global last
    if t-last>=max(1,min(CONFIG['max_interval'],(T-t)//CONFIG['divisor'])):
        update(S,max(0,T-t-CONFIG['horizon_offset']))
        last=t
    penalty=prices.copy()
    if CONFIG['feedback']:
        target=reference[1:]-rate[1:]*(t-last)
        penalty[1:]+=CONFIG['feedback']*(target-S[1:])/np.sqrt(1+target.clip(0))
        penalty=penalty.clip(0)
    if CONFIG['terminal_fade']:
        penalty*=min(1.0,max(0,T-t-1)/CONFIG['terminal_fade'])
    items=items_list[q]
    costs=np.where(S[:,items]>0,inst.c[:,items,j]+penalty[:,items],1e12)
    values=np.where(subsets[:,:,None],costs[None,:,:],1e12)
    choice=values.argmin(axis=1)
    score=values.min(axis=1).sum(axis=1)+box[:,j]
    best=choice[score.argmin()]
    return dict(zip(items,best))
