"""Produce complete self-contained candidates; only the generated file is submitted."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = dict(feedback=0.25, shocks=[-0.75, 0.75], weights=[1.0, 1.0],
               max_interval=250, divisor=20, horizon_offset=0, capacity_bias=0.0,
               price_scale=1.0, variance='stock', shock_pattern='common',
               terminal_fade=0, sparse=True)


def config_from(code):
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == 'CONFIG' for x in node.targets):
            return ast.literal_eval(node.value)
    config = DEFAULT.copy()
    if 'if 0.0:' in code:
        config['feedback'] = 0.0
    elif 'if 0.5:' in code:
        config['feedback'] = 0.5
    return config


def build(config):
    c = DEFAULT.copy()
    c.update(config)
    code = (ROOT / 'work/terminal_fast.py').read_text()
    if c['sparse']:
        code = code.replace('            for k in range(K):\n                col=',
                            '            for k in range(K):\n                if k and inst.S[k,i]<=0: continue\n                col=')
    code = code.replace('for shock in [-0.75,0.75]:',
                        "for scenario, (shock, weight) in enumerate(zip(CONFIG['shocks'], CONFIG['weights'])):")
    code = code.replace('rhs[:(K-1)*I]=np.maximum(0,S[1:]+shock*np.sqrt(S[1:])).ravel()', '''variance=S[1:]
        if CONFIG['variance']=='binomial':
            variance=S[1:] * (1-np.minimum(S[1:]/max(remaining,1),1))
        elif CONFIG['variance']=='demand':
            variance=np.minimum(S[1:], remaining * item_probability[None,:] * (1-item_probability[None,:]))
        pattern=1.0
        if CONFIG['shock_pattern']=='facility':
            pattern=np.where(np.arange(K-1)[:,None] % 2 == 0,1.0,-1.0)
        elif CONFIG['shock_pattern']=='mixed' and scenario>=2:
            pattern=np.where(np.arange(K-1)[:,None] % 2 == 0,1.0,-1.0)
        rhs[:(K-1)*I]=np.maximum(0,S[1:]+CONFIG['capacity_bias']+shock*pattern*np.sqrt(variance)).ravel()''')
    code = code.replace('accumulated-=result.ineqlin', 'accumulated-=weight*result.ineqlin')
    code = code.replace('consumption+=(A[:(K-1)*I]@result.x)', 'consumption+=weight*(A[:(K-1)*I]@result.x)')
    code = code.replace('count+=1', 'count+=weight')
    code = code.replace('prices[1:]=accumulated/count', "prices[1:]=CONFIG['price_scale']*accumulated/count")
    code = code.replace('max(1,min(250,(T-t)//20))', "max(1,min(CONFIG['max_interval'],(T-t)//CONFIG['divisor']))")
    code = code.replace('update(S,T-t)', "update(S,max(0,T-t-CONFIG['horizon_offset']))")
    code = code.replace('if 0.25:', "if CONFIG['feedback']:")
    code = code.replace('+=0.25*', "+=CONFIG['feedback']*")
    code = code.replace('    items=items_list[q]', "    if CONFIG['terminal_fade']:\n        penalty*=min(1.0,max(0,T-t-1)/CONFIG['terminal_fade'])\n    items=items_list[q]")
    code = code.replace('prices=np.zeros((K,I))', '''item_probability=np.zeros(I)
for order_index, order_items in enumerate(items_list):
    item_probability[order_items]+=inst.lam[order_index].sum()
prices=np.zeros((K,I))''')
    return '# Generated self-contained online fulfillment policy.\nCONFIG = ' + repr(c) + '\n' + code
