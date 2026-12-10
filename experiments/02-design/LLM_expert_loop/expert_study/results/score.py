"""人工判例及口径。先运行 extract.py，再运行本文件；分类不调用模型或模拟器。"""
import csv,json,math,re
from collections import defaultdict,Counter
from pathlib import Path
from statistics import median
OUT=Path(__file__).resolve().parent
BASE=OUT.parents[1]
def R(name):
    with (OUT/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def W(name,rs):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def js(x):return json.dumps(x,ensure_ascii=False,sort_keys=True)
def join(x):return '|'.join(map(str,x))
def ids(s):
    v=set()
    for part in s.split():
        x=list(map(int,part.split('-')));v.update(range(x[0],x[-1]+1))
    return v
def read_num(v):return float(v) if v and math.isfinite(float(v)) else None
scale='human_alg2_shadow_cap_decode_scale';dual='g005-reactivate-scenario-duals'
margin='g005-alternative-aware-marginal-value';globalcap='g005-global-shadow-decoding';zero='g005-zero-terminal-opportunity'
horizon='human_guided_268_rate_horizon_decode';column='astra-g011-order-configuration-duals';terminal='g011-terminal-zero-opportunity-cost'
simple='human_simplify_runtime';box='human_worst_cost_box_fee';cal='astra_g015_initial_shadow_calibration'
items='g015_order_item_penalties';dp='g015_small_order_subset_dp';scenario='g015_reduce_scenario_replication'
# 原子编码：简称、主方向、可定位成分、性质、在源码中寻找位置的索引（不据此判分）。
book={
 'G':('统一影价的货币尺度','D在全实例重算P的同一个cap','修复','dispatch',r'(?:real_min|min_real|max_var_gap|def _compute_shadow_cap)'),
 'S':('统一影价的货币尺度','P传递cap，D从Artifact读取','修复','presolve',r'"shadow_cap"\s*:'),
 'U':('用容量违反量更新情景影价','投影加性更新，可从零升价','策略','presolve',r'eta\s*=|\+ eta'),
 'V':('用容量违反量更新情景影价','整向量按最佳对偶界保留，取消尾段逐项清零','混合','presolve',r'best_bound|best_dual'),
 'UV':('用容量违反量更新情景影价','加性更新＋整向量择优并用于情景热启动，配合全域解码','混合','presolve',r'best_bound|best_dual'),
 'M':('按整单替代损失估值','禁用一个仓品重新分配，按到达概率求条件均值','策略','presolve',r'def .*marginal|without_cost|cost_without'),
 'MP':('按整单替代损失估值','D用缺货概率乘替代损失','策略','dispatch',r'marginal_value|future_pen'),
 'T':('对齐库存保护的剩余期限','P/D通过同一存储期限编码与解码','修复','dispatch',r'(remaining|future)\w*\s*=.*(?:horizon|rh|H)'),
 'TC':('对齐库存保护的剩余期限','按同一H编码解码，同时用整单替代差约束cap','混合','presolve',r'def _exact_one_order_cap'),
 'Z':('对齐库存保护的剩余期限','末期所有可用库存的机会惩罚归零','修复','dispatch',r'if .*T.*- ?1|(?:remaining|future|n)\w*\s*=.*(?:T|horizon)'),
 'ZI':('对齐库存保护的剩余期限','包含当前期的编码以max(1,H-t)解码','修复','dispatch',r'(remaining|future)\w*\s*=.*rate_horizon'),
 'C':('按完整订单配置估计容量影价','配置列支付各已用仓箱费，主问题容量对偶用于定价','策略','presolve',r'def .*master|def .*column|def _solve_flow_orders'),
 'CR':('按完整订单配置估计容量影价','复用列并在增列后重求主问题','策略','presolve',r'def .*master|linprog'),
 'Q':('校准初始库存机会成本','正dual用初始库存/H反演，零dual保留期望流量','修复','presolve',r'initial_calibrated_rate|scarcity_rate\s*='),
 'L':('减少在线计算范围','D仅为当前订单商品计算惩罚','策略','dispatch',r'def .*penalt|for .* in .*items'),
 'DP':('简化整单精确分配','按设施递推商品子集，小单切换精确DP','策略','dispatch',r'def .*dp|3\s*\*\*'),
 'N':('减少情景求解开销','按LP规模减少重复样本并保留样本量权重','策略','presolve',r'n_scenarios\s*=|m_scen\s*='),
 'F':('简化离线或在线求解','替换或移除高耗时求解、采样或搜索分支','混合','presolve',r'^def .*solve|^def .*assignment'),
 'B':('按整单箱费校准库存价值上限','P及重算上限的D计完整备用仓箱费，更新契约','修复','presolve',r'gap\s*=|saving\s*='),
 'BF':('按整单箱费校准库存价值上限','完整备用箱费＋简化基准分配与在线搜索','混合','presolve',r'def _compute_local_cap|def _base_assignment')
}
def atoms(tag,w,a,target):
    if tag==horizon:
        if w=='11':return ['T']
        return ['ZI'] if a=='I' and target==463 else ['Z']
    return {scale:['S','G'],dual:['U','V'],margin:['M','MP'],globalcap:['G'],zero:['Z'],column:['C','CR'],terminal:['Z'],simple:['F'],box:['B'],cal:['Q'],items:['L'],dp:['DP'],scenario:['N']}[tag]
# 人工记录可定位的执行成分。标注“部分”时不据此认定全部指令达成。
# 宽泛的“简化”仅收录能指明删除/替换计算的分支；其余保留不确定。
def implementation(r,t,target):
    n=int(r['child']);w=r['window'];a=r['arm']
    if t==scale:
        if r['calls_P']:return '已定位','S'
        if n in ids('127-131 159-161 165 199-201 203 205 222-224 285'):return '部分','G'
        return '待定',''
    if t==dual:return '已定位','UV'
    if t==margin:return '已定位','M+MP'
    if t==globalcap:return ('已定位','G') if n not in ids('141-144 163-166') else ('待定','')
    if t in (zero,terminal):return '已定位','Z'
    if t==horizon:
        if w=='11':
            if n==307:return '未落实',''
            if n in ids('308-310 325 330 343-347 353 412-413'):return '待定',''
            return '已定位','T'
        if a=='I' and target==463:return '已定位','ZI'
        if (a=='A' and n in ids('529 530 561 585 592')) or (a=='I' and n in ids('513-515 550-553 580-581 586-593')):return '部分','Z'
        return '已定位','Z'
    if t==column:return '已定位','C'
    if t==cal:return '已定位','Q'
    if t==items:return '已定位','L'
    if t==dp:return '已定位','DP'
    if t==scenario:return ('部分' if n in ids('513-515 542-545 550-553') else '已定位'),'N'
    if t==box:
        if n in ids('719-731'):return '未落实',''
        return ('部分' if n in ids('711-714') else '已定位'),'B'
    if t==simple:
        if int(r['generation'])==18 and n>=668:return '待定',''
        if n in ids('477-480 485-499 510-521 536-539 544-550 555-558 563-577 583-586 601-613 621-624 633-636 649-656 668-675 680-683 688-691 696-699 703-710 715-718'):return '已定位','F'
        if n in ids('532 599'):return '未落实',''
        return '待定',''
    raise ValueError(t)
# 入选细读（包括0.005%敏感性阈值）。最大分在此人工登记，收益门槛在下游独立判断。
# 同一变异只允许一笔收益；不把组合进一步拆成独立成功。
cases={}
def case(keys,cap,atom,reason):
    for k in keys.split():cases[k]=(cap,atom,reason)
case('005-H-006-128 005-H-006-131 005-I-007-145 005-I-007-148 005-I-008-167',3,'G','P逐字不变，改为全域gap+全域箱费；面板K=5，设施子集枚举覆盖全部可行仓。不同搜索改写有完全相同的十对差值。H只满足尺度目标、未写回cap。')
case('005-H-007-161',2,'G','同父D改全域cap，同时从T-t-1改为包含当前期；与128/131比较可见额外影响。')
case('005-H-008-174',1,'','131已重算同一全域cap；新P以情景流量LP代替手写拉格朗日，D也换为精确分配。存读cap可核实，109.82不能归给尺度。')
case('005-H-008-182',1,'','128原已按全域尺度解码；P改H_ref=T-1、情景数及迭代次数，并重新适配D。')
case('005-A-006-124 005-A-007-146 005-A-008-172',3,'UV','同父三次独立P调用，保留原情景到速率映射；P从乘法/尾段清零改为加性更新和整向量最佳界。固定父P的全域D对照仅降6.24，三个新对子均十对全胜。K=5落入精确订单分支。整笔值属P与适配D组合，U/V单项无消融。')
case('005-A-010-278',1,'','222已有加性更新和整向量择优；修复大K界的分支在五仓面板不触发。D改为当前单max(gap,box)尺度，checker解决不构成新的对偶收益。')
case('011-H-013-341',2,'TC','268存T-1而D用T-t；341改存T并消费H，另用订单替代差收紧cap，整单分配也改写，历史硬规则同时要求口径一致。')
case('011-H-014-390',1,'','352已经按H-t解码；390的cap由标量转为表，场景/分配亦变。')
case('011-H-015-435',1,'','312已消费H；435把P的H从T改T-1，同时改变箱费差上界并换D搜索。旧标签已实现的部分不重复计。')
case('011-A-014-359',2,'C','完整配置按已用仓计费；pricing仍用裁剪后的对偶，H映射和适配D并行变化。')
case('011-I-015-388',1,'','D末期确实为零；同父纯D 324、330十对持平。388改为仓品级shadow与rate、非末期时间及求解器，大单备用仓收费仍有争议。')
case('015-I-016-481',1,'','限订单商品与末期归零同时落实；同父493只改D实施两项仍十对持平。481另有普通P调用重估cap（正dual的90分位及最大值）；两项D提示缺少增量收益证据。')
case('015-H-019-699',2,'BF','箱费改为c0-ci+b0，基准分配由DP/贪心切为有界局部搜索，D也改初解和搜索。双标签并发、checker超时后人工确认公式。组合可定位，单项无法拆分。')
reg=R('tag_register');rows=R('mutation_evidence');calls=R('generation_calls');curves=R('window_results')
with (BASE/'analysis/human_branch_tree/candidates.csv').open() as f:
    errors={r['code_key']:r['error'] for r in csv.DictReader(f) if r['status']=='failed'}
for r in rows:
    r['test_error']=errors.get(r['child_key'],'')
    r['parent_test_error']=errors.get(r['parent_key'],'')
thresholds=(0.005,0.01,0.02)
details=[];regs=defaultdict(list);seen=set()
def points(r,threshold):
    v=read_num(r['test_pct'])
    if v is not None:
        if v<threshold:return 0
        assert r['row_key'] in cases,r['row_key']
        return cases[r['row_key']][0]
    if r['error'] or r['usage']=='False' or r.get('test_error'):return 0
    return 'NA'
for r in rows:
    tags=[t for t in r['active_tags'].split('|') if t]; key=r['row_key'];targetmap=json.loads(r['targets'])
    if not tags:
        r.update(evidence_score='',competition='无当窗在途正式指令，见原调用、旧标签或已解决谱系');continue
    score=points(r,0.01);v=read_num(r['test_pct'])
    outcome=('评估失败' if r['error'] else '未过训练使用门槛' if r['usage']=='False' else '存活但测试失败' if r['test_error'] else '缺配对测试') if v is None else ('恶化' if v<0 else '持平' if v==0 else '微幅改善' if v<0.01 else '达到主门槛')
    reason=cases[key][2] if key in cases else outcome
    r.update(evidence_score=score,competition=reason,screen=outcome)
    eff=cases.get(key,(0,'',''))[1]
    for tag in tags:
        target=targetmap[tag];ex='18' if r['generation']=='19' and r['arm']=='H' else r['window']
        impl,at=implementation(r,tag,target);aa=atoms(tag,r['window'],r['arm'],target)
        regkey=r['window'],r['arm'],ex,tag,str(target)
        regs[regkey].append((r,impl))
        if impl=='未落实' and score=='NA':r['evidence_score']=0
        for atom in dict.fromkeys(aa+([eff] if eff else [])):
            direction,mechanism,nature,stage,regex=book[atom]
            path=BASE/r['source']
            path=(path/(stage+'.py')) if path.is_dir() else path if stage=='dispatch' else BASE/r['parent_source']/'presolve.py'
            lines=path.read_text().splitlines()
            loc=next((i for i,s in enumerate(lines,1) if not s.strip().startswith('#') and re.search(regex,s)),None)
            details.append(dict(row_key=key,window=r['window'],arm=r['arm'],exposure=ex,target=target,tag=tag,atom=atom,direction=direction,mechanism=mechanism,nature=nature,implementation=impl,located_components=at,stage=stage,source=str(path.relative_to(BASE)),search_line=loc,score=score if atom==eff else (0 if score==0 else 'NA' if score=='NA' else '不可单分'),evidence_ceiling=cases[key][0] if key in cases and atom==eff else 0,successful_unit=atom==eff and score in (2,3),case_note=reason))
    r['implementation_by_tag']=js({tag:implementation(r,tag,targetmap[tag]) for tag in tags})
assert set(cases)<=set(r['row_key'] for r in rows)
for t in reg:
    k=tuple(t[c] for c in ('window','arm','exposure','tag','target'));sr=regs[k];unmade=[]
    for c in calls:
        if (c['window'],c['arm'])!=k[:2] or c['children'] or int(t['target']) not in json.loads(c['target_candidates']).get(t['tag'],[]):continue
        if int(c['generation'])<=int(t['exposure']) or (k[:3]==('15','H','15') and c['generation']=='19'):continue
        unmade.append(c['call'])
    def rank(r,i):return 0 if i=='未落实' and r['evidence_score']=='NA' else r['evidence_score']
    histogram=Counter(str(rank(r,i)) for r,i in sr);histogram['0']+=len(unmade)
    known=[int(a) for a in histogram if a!='NA' and histogram[a]]
    confirmed=[r for r,i in sr if i in ['已定位','部分']]
    paired=[r for r,i in sr if r['paired']=='10']
    paircases=[r for r in paired if r['row_key'] in cases]
    t.update(target_count=1,attempt_children=len(sr),unique_child_codes=len({r['child_key'] for r,i in sr}),code_implemented=len({r['child_key'] for r in confirmed}),implementation_uncertain=sum(i=='待定' for r,i in sr),paired=len(paired),tested_codes=len({r['child_key'] for r in paired}),calls_without_child=join(unmade),highest=max(known) if known else 'NA',scores=js({k:histogram[k] for k in ('0','1','2','3','NA')}),best_test_delta=max((float(r['test_delta']) for r in paired),default=''),qualifying_rows=join(r['row_key'] for r in paircases if float(r['test_pct'])>=.01),first_code=min((r['row_key'] for r in confirmed),default=''),reason='有完整配对' if paired else '候选未获配对测试；失败行单计' if sr else '没有可核实的子体')
    t['generated_calls']=join(sorted({int(c['call']) for c in calls if (c['window'],c['arm'])==k[:2] and t['tag'] in c['tags'].split('|') and (c['call'] in unmade or any(int(r['child']) in [int(n) for n in c['children'].split('|') if n] and r['generation']==c['generation'] for r,i in sr))}))
    for suffix,follow in [('main',False),('g019',True)]:
        period=[(r,i) for r,i in sr if (r['generation']=='19')==follow]
        t['children_'+suffix]=len(period)
        t['paired_'+suffix]=sum(r['paired']=='10' for r,i in period)
        t['located_'+suffix]=len({r['child_key'] for r,i in period if i in ('已定位','部分')})
    t['implementation_scope']='含已定位的部分成分；待定未计入'
for r in curves:
    evidence=r['evidence'].split('|')
    r['active_ancestor_rows']=join(k for k in evidence if any(z['row_key']==k and z['active_tags'] for z in rows))
    r['supported_ancestor_rows']=join(k for k in evidence if k in cases and cases[k][0]>=2 and any(z['row_key']==k and float(z['test_pct'] or 0)>=.01 for z in rows))
# 原文摘录和机制说明由研究者填写；行号仅用于定位，代码存在、完整遵从和成本因果分别记录。
why={
 'G':'使同一初始库存影价不因当前区域缩放而失真。','S':'传值可避免两端公式漂移；原D已正确重算时未必改变决策。',
 'U':'零热启动的坐标在需求超出库存时能够升价。','V':'用完整价格向量保留较好的下界，避免清掉稀缺信号。',
 'UV':'更新后的情景价格进入目标率，经适配D影响真实仓库存保留。','M':'在其他仓与备用仓间重分整单，估计该库存缺失的真实代价。',
 'MP':'把单位替代损失与未来还要用该库存的概率组合。','T':'目标率与剩余库存使用同一参考期，避免系统性偏保守或偏激进。',
 'TC':'期限对齐和上限收紧均可改变库存边际惩罚。','Z':'最后一期不需给未来库存保留价值。','ZI':'对包含当前期的速率维持相同的消费期限。',
 'C':'每一列覆盖整单并支付实际仓箱费，改变容量影价。','CR':'控制列生成开销，并避免从陈旧主问题提取价格。',
 'Q':'初始时从目标率反演的价格回到截断后的LP影价。','L':'减少与本次订单无关的惩罚计算，等价切片本身应维持成本。','DP':'小单上保持精确箱费目标并降低求解成本。',
 'N':'减少情景LP工作量，但同时改变抽样误差和混合权重。','F':'移除复杂计算可降低时间，近似程度改变时也可能损失库存配置质量。',
 'B':'在真实仓箱费已不可避免时仍计入全额备用箱费。','BF':'修正上限并简化基准和在线分配，两个改动均可能改变实际装箱。'}
excerpts={scale:'store the presolve shadow_cap',dual:'可从零增长的投影加性次梯度更新',margin:'禁止该(k,i)选项重新求整单最优成本',
 globalcap:'不要再用当前 items 或当前 j 限定计算域',zero:'当 n==0 时对所有可行真实设施强制 penalty=0',
 column:'完整订单分配配置的受限主问题和列生成',terminal:'scarcity penalty 必须严格为 0',
 simple:'keep the essential logic, reduce computation time of both stages',box:'add the FULL fallback box fee',
 cal:'(S_real / rate_horizon) / maximum(1-frac,1e-6)',items:'只计算这些商品对应的真实设施惩罚',dp:'逐设施、逐商品子集 DP',scenario:'依次采用12/8/6/4/3/2个场景'}
for d in details:
    t=next(t for t in reg if (t['window'],t['arm'],t['exposure'],t['tag'],int(t['target']))==(d['window'],d['arm'],d['exposure'],d['tag'],int(d['target'])))
    quote=excerpts.get(d['tag'],'')
    if d['atom']=='V':quote='保留最佳对偶界对应的价格'
    if d['tag']==horizon:
        quote=('consuming the artifact rate_horizon directly' if d['window']=='11' else 'max(1,rate_horizon-t)' if d['atom']=='ZI' else 'future==0')
    if not quote or quote not in t['instruction']:quote=t['instruction'][:75]
    d['instruction_excerpt']=quote
    d['expected_effect']=why[d['atom']]
    d['instruction_source']=t['source']
    state=d['implementation'];at=d['located_components'];atom=d['atom']
    if state in ('待定','未落实'):decision=state
    elif atom in ('TC','BF','UV') and d['evidence_ceiling']:decision='已定位组合，列内贡献无法拆分'
    elif atom=='G' and at=='S':decision='父子需分别看，子体采用存储契约'
    elif atom=='S' and at=='G':decision='D等价重算，未将cap存入P'
    elif atom=='CR':decision='属保留条件；按个体checker原文复核，未单列收益'
    else:decision='有执行成分，完整符合程度见checker及判例' if state=='已定位' else '部分实施或偏离约束'
    if d['row_key'] in ('005-A-010-278','011-H-014-390','011-H-015-435'):decision+='；父体已有核心成分'
    d['component_state']=decision
W('window_results',curves);W('mutation_evidence',rows);W('tag_register',reg);W('directions',details)
overlaps=[]
for w in ('5','11','15'):
 for th in thresholds:
  for level in ('direction','mechanism'):
   for minimum in (3,2):
    groups={a:set() for a in 'HAI'};sources=defaultdict(list)
    for r in rows:
        if r['window']!=w or r['generation']=='19' or not r['active_tags'] or r['row_key'] not in cases:continue
        score,atom,_=cases[r['row_key']]
        if score<minimum or float(r['test_pct'])<th:continue
        v=book[atom][0 if level=='direction' else 1];groups[r['arm']].add(v);sources[v].append(r['row_key'])
    H,A,I=(groups[a] for a in 'HAI')
    hits=dict(HAI=H&A&I,HA_only=H&A-I,HI_only=H&I-A,AI_only=A&I-H,H_only=H-A-I,A_only=A-H-I,I_only=I-H-A)
    rec=dict(window=w,threshold_pct=th,level=level,min_score=minimum,**{a:join(sorted(s)) for a,s in groups.items()})
    for k,s in hits.items():rec[k]=join(sorted(s));rec[k+'_n']=len(s)
    for a,b in ('HA','HI','AI'):
        x,y=groups[a],groups[b];rec[a+b+'_intersection']=len(x&y);rec[a+b+'_union']=len(x|y);rec[a+b+'_J']=len(x&y)/len(x|y) if x|y else 'NA'
    rec['evidence']=js(sources);overlaps.append(rec)
W('overlap',overlaps)
def q(x,f):
    if not x:return ''
    i=(len(x)-1)*f;l=math.floor(i);return x[l]+(x[math.ceil(i)]-x[l])*(i-l)
dist=[]
for w,a in sorted({(r['window'],r['arm']) for r in rows}):
 sub=[r for r in rows if r['window']==w and r['arm']==a and r['generation']!='19']
 for metric in ('train_pct','test_pct'):
  ordinary=[r for r in sub if not r['prompt_tags'] and r['origin'] in ('dispatch_only_mutation','presolve_mutation','dispatch_mutate:历史日志恢复')]
  for scope,candidates in [('全窗普通变异',ordinary)]+[(f'同代g{g}',[z for z in ordinary if z['generation']==g]) for g in sorted(set(z['generation'] for z in sub),key=int)]+[(r['row_key'],[z for z in ordinary if z['generation']==r['generation'] and z['parent']==r['parent']]) for r in sub if r['row_key'] in cases]:
    dedup={(z['parent_key'],z['child_key']):read_num(z[metric]) for z in candidates}
    v=sorted(x for x in dedup.values() if x is not None)
    dist.append(dict(window=w,arm=a,scope=scope,metric=metric,all_code_pairs=len(dedup),finite=len(v),min=q(v,0),p25=q(v,.25),median=q(v,.5),p75=q(v,.75),max=q(v,1),above_001=sum(x>=.01 for x in v),row_keys=join(z['row_key'] for z in candidates)))
W('ordinary_distribution',dist)
groups=defaultdict(list)
for t in reg:groups[tuple(t[k] for k in ('window','arm','exposure','tag','instruction'))].append(t)
summary=[]
for (w,a,ex,tag,inst),group in groups.items():
    cv=Counter()
    for t in group:cv.update(json.loads(t['scores']))
    summary.append(dict(window=w,arm=a,exposure=ex,tag=tag,version=group[0]['version'],targets=join(t['target'] for t in group),target_count=len(group),attempt_children=sum(int(t['attempt_children']) for t in group),located_code_pairs=sum(int(t['code_implemented']) for t in group),uncertain_implementation=sum(int(t['implementation_uncertain']) for t in group),paired=sum(int(t['paired']) for t in group),no_child_calls=sum(len(t['calls_without_child'].split('|')) for t in group if t['calls_without_child']),highest=max((int(t['highest']) for t in group if t['highest']!='NA'),default='NA'),score_counts=js(cv),source=group[0]['source'],instruction=inst))
W('tag_summary',summary)
# 每个始祖与每个实际收到当窗指令的后代按个体追踪，包含“未审到”、延迟判定及截止时淘汰。
tree=BASE/'analysis/human_branch_tree'
members={(r['method'],r['generation']):set(r['candidate_ids']) for r in json.loads((tree/'population_membership.json').read_text())}
life=[];extra_sources=set()
for t in reg:
    w,a,ex,tag,target=tuple(t[k] for k in ('window','arm','exposure','tag','target'))
    end={'5':11,'11':15,'15':18 if a=='H' else 19,'18':19}[ex];target=int(target)
    method='human' if a=='H' else f'{"astra" if a=="A" else "hint"}_g{int(w):03}'
    run=next((BASE/'sessions').glob('*human-simplify')) if a=='H' else BASE/'runs'/f'human-{"hint-" if a=="I" else ""}astra-high-001-g{int(w):03}'
    group=regs[w,a,ex,tag,str(target)]
    child={int(r['child']):(int(r['generation']),r['row_key']) for r,_ in group}
    child[target]=(int(ex),'起点')
    for n,(born,rkey) in child.items():
        verdicts=[];close=None;observed=[];paths=[]
        for g in range(max(int(ex)+1,born),end+1):
            p=run/f'consistency/gen_{g:03}.json';extra_sources.add(str(p.relative_to(BASE)))
            ck=json.loads(p.read_text());record=next((z for z in ck['records'] if z['individual_id']==n),None)
            if record is None:continue
            observed.append(g);paths.append(str(p.relative_to(BASE)))
            label=next((z for z in record.get('human_tag_verdicts',[]) if z['tag_id']==tag),None)
            status=('解决' if label['deactivate'] else '继续') if label else '调用/解析失败' if not record['parse_ok'] else '未判此标签'
            verdicts.append([g,status,label['reason'] if label else ''])
            if label and label['deactivate']:
                close=g;break
        manual=any(r.get('manual_closure')==tag and int(r['child'])==n for r,_ in group)
        at_end=n in members[method,end]
        life.append(dict(window=w,arm=a,exposure=ex,tag=tag,target=target,individual=n,birth_or_exposure=born,row_key=rkey,trace=js(verdicts),first_checker_close=close,manual_close=manual,status='checker解决' if close else '人工核准公式后关闭' if manual else '截止仍在种群' if at_end else '未入选' if not observed else '判定前或未解决时淘汰',checker_sources=join(paths)))
W('tag_lifecycle',life)
for r in rows:
    p=BASE/r['source']
    for s in ('presolve','dispatch'):
        for pp in [p/(s+'.py') if p.is_dir() else p,BASE/r['parent_source']/(s+'.py')]:
            if pp.is_file():extra_sources.add(str(pp.relative_to(BASE)))
for p in [BASE/'BRANCH_TREE.md',tree/'protocol.json',tree/'verification.json',BASE/'human_branch_import.py',BASE/'compare_test_populations.py',*list((BASE/'sessions').glob('human-*astra*/RESULTS.md'))]:
    extra_sources.add(str(p.relative_to(BASE)))
for r in reg:
    if r['arm']=='H':continue
    rd=(BASE/r['source']).parent
    extra_sources.add(str((rd/'review.md').relative_to(BASE)))
    if r['arm']=='I':extra_sources.add(str((rd/'packet/HUMAN_HINT.md').relative_to(BASE)))
for p in (BASE/'sessions').glob('*human-simplify/human_review/review.json'):extra_sources.add(str(p.relative_to(BASE)))
for p in json.loads((tree/'protocol.json').read_text())['panel']:
    meta=Path(p)/'meta.json'
    assert json.loads(meta.read_text())['n_facilities']==5
    extra_sources.add(str(meta))
manifest=OUT/'source_files.txt'
manifest.write_text('\n'.join(sorted(set(manifest.read_text().splitlines())|extra_sources))+'\n')
