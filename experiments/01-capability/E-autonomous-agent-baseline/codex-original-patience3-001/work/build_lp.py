from pathlib import Path
base=Path('work/greedy.py').read_text()
init='''from scipy.optimize import linprog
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
    rhs=np.zeros(row); rhs[:(K-1)*I]=S[1:].ravel()
    result=linprog(objective,A_ub=A,b_ub=rhs,A_eq=E,b_eq=demands*remaining,bounds=(0,None),method='highs')
    if result.success:
        prices[1:]=-result.ineqlin.marginals[:(K-1)*I].reshape(K-1,I)
        used=(A[:(K-1)*I]@result.x).reshape(K-1,I)
        rate[1:]=used/max(remaining,1)
        reference=S.copy()
'''
for name,interval,feedback in [('dual_static',100000,0),('dual_dynamic',500,2.0)]:
 code=base.replace('def dispatch',init+'\ndef dispatch')
 code=code.replace('    items=items_list[q]','''    global last
    if t-last>=INTERVAL:
        update(S,T-t)
        last=t
    penalty=prices.copy()
    if FEEDBACK:
        target=reference[1:]-rate[1:]*(t-last)
        penalty[1:]+=FEEDBACK*(target-S[1:])/np.sqrt(1+target.clip(0))
        penalty=penalty.clip(0)
    items=items_list[q]''').replace('inst.c[:,items,j],','inst.c[:,items,j]+penalty[:,items],')
 code=code.replace('INTERVAL',str(interval)).replace('FEEDBACK',str(feedback))
 Path('work/'+name+'.py').write_text(code)
