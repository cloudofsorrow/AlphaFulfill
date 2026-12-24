"""Continue sequential generations until TASK.md's patience rule is satisfied."""
import json
from pathlib import Path
from experiment import ROOT, append, incumbent, prepare, records, run, selected_code
from policy_factory import build, config_from


def proposals(g, c):
    if g == 9:
        return ('Refine capacity smoothing under the faster schedule, and remove permanently zero-inventory flow columns (an equivalent LP reduction).',
                [('width_half', dict(shocks=[-0.5, 0.5]), 'Smoothing width 0.5 sqrt(stock).'),
                 ('width_one', dict(shocks=[-1.0, 1.0]), 'Smoothing width 1.0 sqrt(stock).')])
    if g == 10:
        return ('Conditional on the current order, only T-t-1 future periods remain; test eliminating the extra expected period.',
                [('future_horizon', dict(horizon_offset=1), 'Use max(0,T-t-1) in expected future demand; last-period opportunity cost vanishes.')])
    if g == 11:
        return ('A unit is indivisible; a half-unit capacity shift may better approximate its finite marginal value than a derivative.',
                [('midpoint_reserve', dict(capacity_bias=-0.5), 'Subtract half a unit before capacity smoothing.'),
                 ('midpoint_release', dict(capacity_bias=0.5), 'Add half a unit before capacity smoothing, testing the opposite bias.')])
    if g == 12:
        width=max(abs(x) for x in c['shocks'])
        return ('Two simultaneous capacity shocks may poorly integrate nonsmooth LP prices; test more quadrature points and cross-facility variation.',
                [('three_point', dict(shocks=[-width*1.7320508075688772,0.0,width*1.7320508075688772], weights=[1/6,2/3,1/6], shock_pattern='common'), 'Three-point quadrature with the same nominal variance.'),
                 ('mixed_shocks', dict(shocks=[-width,width,-width,width], weights=[0.25]*4, shock_pattern='mixed'), 'Average common and alternating-facility shocks.')])
    if g == 13:
        return ('Remaining consumption is bounded by the arrival process; compare binomial variance corrections to sqrt(stock) smoothing.',
                [('binomial_variance', dict(variance='binomial'), 'Variance proxy S*(1-min(S/remaining,1)).'),
                 ('demand_variance', dict(variance='demand'), 'Cap stock variance by remaining item-demand Bernoulli variance.')])
    if g == 14:
        return ('The relaxed LP may systematically overprice or underprice discrete inventory; test a small global calibration.',
                [('prices_low', dict(price_scale=0.98), 'Multiply inventory dual prices by 0.98.'),
                 ('prices_high', dict(price_scale=1.02), 'Multiply inventory dual prices by 1.02.')])
    if g == 15:
        return ('Revisit update frequency after smoothing and conditional-horizon changes; finish this mandatory batch before starting patience.',
                [('updates_faster', dict(max_interval=125, divisor=30), 'Update at max(1,min(125,remaining//30)).'),
                 ('updates_slower', dict(max_interval=500, divisor=10), 'Update at max(1,min(500,remaining//10)).')])
    cycle=(g-16)//8
    phase=(g-16)%8
    factor=0.5**cycle
    if phase == 0:
        return ('Test whether a short terminal price taper releases inventory that fluid opportunity costs still reserve.',
                [('fade_short', dict(terminal_fade=max(1,int(25*factor))), 'Taper penalties over the final short window.'),
                 ('fade_long', dict(terminal_fade=max(2,int(75*factor))), 'Taper penalties over the final longer window.')])
    if phase == 1:
        width=max(abs(x) for x in c['shocks'])
        return ('Test substitution between facilities under differential capacity shocks.',
                [('facility_shocks', dict(shocks=[-width,width],weights=[0.5,0.5],shock_pattern='facility'), 'Use opposite shocks at alternating facilities.'),
                 ('mixed_shocks', dict(shocks=[-width,width,-width,width],weights=[0.25]*4,shock_pattern='mixed'), 'Combine common and differential capacity shocks.')])
    if phase == 2:
        return ('Test giving additional weight to the unperturbed inventory state in the smoothed marginal values.',
                [('center_quarter', dict(shocks=c['shocks']+[0.0],weights=[w*0.75 for w in c['weights']]+[sum(c['weights'])*0.25]), 'Blend 25% unperturbed LP prices into the current smoothing rule.'),
                 ('center_half', dict(shocks=c['shocks']+[0.0],weights=[w*0.5 for w in c['weights']]+[sum(c['weights'])*0.5]), 'Blend 50% unperturbed LP prices into the current smoothing rule.')])
    if phase == 3:
        step=0.1*factor
        return ('Check whether stock-deviation feedback remains useful after the structural changes.',
                [('feedback_down', dict(feedback=max(0.0,c['feedback']-step)), 'Reduce feedback locally.'),
                 ('feedback_up', dict(feedback=c['feedback']+step), 'Increase feedback locally.')])
    if phase == 4:
        return ('Refine smoothing width around the current best policy.',
                [('width_down', dict(shocks=[x*(1-0.2*factor) for x in c['shocks']]), 'Narrow the current shock distribution.'),
                 ('width_up', dict(shocks=[x*(1+0.2*factor) for x in c['shocks']]), 'Widen the current shock distribution.')])
    if phase == 5:
        return ('Refine the finite-unit inventory correction around the incumbent.',
                [('bias_down', dict(capacity_bias=c['capacity_bias']-0.25*factor), 'Decrease the capacity shift.'),
                 ('bias_up', dict(capacity_bias=c['capacity_bias']+0.25*factor), 'Increase the capacity shift.')])
    if phase == 6:
        return ('Test local sensitivity to dual-price calibration.',
                [('scale_down', dict(price_scale=c['price_scale']*(1-0.01*factor)), 'Reduce dual-price scale locally.'),
                 ('scale_up', dict(price_scale=c['price_scale']*(1+0.01*factor)), 'Increase dual-price scale locally.')])
    return ('Check update-schedule sensitivity around the incumbent.',
            [('cadence_down', dict(divisor=max(1,int(c['divisor']*(1-0.2*factor)))), 'Resolve less frequently near the horizon.'),
             ('cadence_up', dict(divisor=int(c['divisor']*(1+0.2*factor))+1), 'Resolve more frequently near the horizon.')])


def main():
    while True:
        rs=records()
        assert all(r['status'] != 'running' for r in rs)
        last=max(int(r['label'].split('-')[0][1:]) for r in rs)
        previous_manifest=ROOT / f'exploration/g{last:02}_batch.json'
        if previous_manifest.exists() and json.loads(previous_manifest.read_text()).get('stop'):
            print('Stopping condition satisfied after generation',last,flush=True)
            return
        g=last+1
        config=config_from(selected_code())
        motivation, changes=proposals(g,config)
        existing={(ROOT/'exploration/evaluations'/r['evaluation_id']/'policy.py').read_text() for r in rs}
        candidates=[]
        for name,patch,description in changes:
            cc=config.copy();cc.update(patch)
            code=build(cc)
            if code not in existing:
                candidates.append((name,code,description+' Other settings inherited from the overall incumbent.'))
        if not candidates:
            # Still explore a new local smoothing scale; never rerun a saved policy.
            cc=config.copy();cc['shocks']=[x*1.01 for x in cc['shocks']]
            candidates=[('width_local',build(cc),'Increase incumbent smoothing width by 1%; proposed exact duplicates were skipped.')]
        prepare(g,motivation,candidates)
        run(g)
        manifest=json.loads((ROOT/f'exploration/g{g:02}_batch.json').read_text())
        append(f"- Observation: {'This batch improves the incumbent; carry its configuration forward.' if manifest['improved'] else 'This batch does not improve the incumbent; retain the prior configuration.'} "
               + ('Next action: finalize the best saved successful full-panel result; the stopping rule is met.\n' if manifest['stop'] else 'Next action: continue with the next completed-batch comparison.\n'))


if __name__ == '__main__':
    main()
