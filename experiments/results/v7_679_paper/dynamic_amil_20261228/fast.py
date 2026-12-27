"""Equivalent sparse Amil LP assembly and native magician schedule for paired replay."""
import ctypes as ct
import time
from pathlib import Path
import numpy as np
from scipy.sparse import csc_matrix
import coptpy as cp
from static.src.base_algorithm.amil_makhdoumi_wei import method_lp as lp, policies, magician
from static.src.base_algorithm import benchmark

native=ct.CDLL(str(Path(__file__).with_name('schedule.so'))).schedule
native.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_void_p,ct.c_void_p]
native.restype=ct.c_int

def schedule(horizon,capacity,break_probability,gamma):
    thresholds=np.empty(horizon,dtype='int32')
    boundary=np.empty(horizon,dtype='float64')
    rc=native(horizon,capacity,min(1.,max(0.,break_probability)),min(1.,max(0.,gamma)),
              thresholds.ctypes.data,boundary.ctypes.data)
    if rc: raise MemoryError
    return magician.MagicianSchedule(thresholds,boundary)

# Coefficients depend on the base network, baskets and availability mask.
# RHS and solution are always rebuilt, including at reprocessing boundaries.
cache={}
env=None
def matrix(inst):
    J=inst.n_regions
    Q=inst.n_order_types
    resources=[(k,i) for k in range(1,inst.n_facilities) for i in range(inst.n_items) if inst.S[k,i]>0]
    index={pair:Q*J+i for i,pair in enumerate(resources)}
    methods=[]
    rows,cols,objs=[],[],[]
    offset=0
    for q,items in enumerate(inst.order_types):
        ms=lp.enumerate_methods(inst,q)
        methods.append(ms)
        m=len(ms)
        fs=np.array([[dict(method).get(i,0) for i in items] for method in ms])
        costs=np.zeros((m,J))
        for l,i in enumerate(items):
            costs+=inst.c[fs[:,l],i,:]
        boxes=np.zeros_like(costs)
        for k in range(inst.n_facilities):
            boxes[np.any(fs==k,axis=1)] += inst.b[k,:]
        objs.append((costs+boxes).T.ravel())
        cc=offset+np.arange(m*J).reshape(J,m)
        rows.append(np.repeat(q*J+np.arange(J),m))
        cols.append(cc.ravel())
        for l,i in enumerate(items):
            for k in range(1,inst.n_facilities):
                if (k,i) in index:
                    cs=cc[:,fs[:,l]==k].ravel()
                    cols.append(cs)
                    rows.append(np.full(len(cs),index[k,i]))
        offset+=J*m
    rows,cols=np.concatenate(rows),np.concatenate(cols)
    A=csc_matrix((np.ones(len(rows)),(rows,cols)),shape=(Q*J+len(resources),offset))
    return methods,resources,np.concatenate(objs),A

def solve(inst,output_flag=0,threads=1):
    global env
    t=time.perf_counter()
    key=(tuple(inst.order_types),inst.c.tobytes(),inst.b.tobytes(),(inst.S>0).tobytes())
    if key not in cache:
        if len(cache)>=12: cache.pop(next(iter(cache)))
        cache[key]=matrix(inst)
    ms,res,c,A=cache[key]
    demand=inst.T*inst.lam
    lhs=np.r_[demand.ravel(),np.full(len(res),-cp.COPT.INFINITY)]
    rhs=np.r_[demand.ravel(),[inst.S[k,i] for k,i in res]]
    if env is None: env=cp.Envr()
    model=env.createModel('amil_dynamic')
    model.setParam('Logging',0)
    model.setParam('Threads',threads)
    model.loadMatrix(c,A,lhs,rhs,np.zeros(len(c)),np.full(len(c),cp.COPT.INFINITY))
    model.solve()
    if model.status!=cp.COPT.OPTIMAL:raise RuntimeError(model.status)
    sol=np.asarray(model.getValues(),dtype=float)
    sol[np.abs(sol)<1e-12]=0.
    x,probs={},{}
    mu=np.zeros_like(inst.S,dtype=float)
    pos=0
    for q,methods in enumerate(ms):
        m=len(methods)
        for j in range(inst.n_regions):
            vs=sol[pos:pos+m]
            pos+=m
            x[q,j]=vs
            if demand[q,j]>1e-12:
                p=np.maximum(vs/demand[q,j],0.)
                p/=p.sum()
            else:
                p=np.zeros(m)
                p[0]=1.
            probs[q,j]=p
            for idx in np.flatnonzero(vs>1e-12):
                for i,k in methods[idx]:
                    mu[k,i]+=vs[idx]/inst.T
    return lp.MethodLPSolution(inst,ms,x,probs,mu,model.objval,time.perf_counter()-t,'optimal')

def install():
    policies.build_schedule=schedule
    benchmark.solve_method_lp=solve
