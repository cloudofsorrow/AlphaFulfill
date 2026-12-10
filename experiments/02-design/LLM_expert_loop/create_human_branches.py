#!/usr/bin/env python3
"""Initialize independent pre-review Human branches; never launch APIs."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

from formal_loop_decision import HERE, FormalSession, DEFAULT_PROMPT_VERSION
from expert_loop_unrestricted import atomic_json, read_json
from human_branch_import import historical_data
from compare_test_populations import HUMAN


def create_branches(base, source, prefix, generations, *, dry_run=False, initial_human_hint=False):
    if not generations or len(set(generations)) != len(generations):
        raise ValueError('provide unique branch generations')
    session_type = FormalSession
    if initial_human_hint:
        from formal_loop_human_hint import FormalSession as HintSession
        session_type = HintSession
    sessions = [session_type(f'{prefix}-g{g:03d}', base=base) for g in generations]
    for session in sessions:
        if any(path.exists() for path in (session.workspace, session.run, session.control)):
            raise FileExistsError(f'will not overwrite an existing experiment: {session.id}')
    # Validate every branch before creating the first one. No API/evaluation.
    for generation in generations:
        historical_data(source, generation)
    result = []
    for generation, session in zip(generations, sessions):
        plan = read_json(HERE / 'templates/formal_human_decision.json')
        plan.update(branch_generation=generation, name=f'Human g{generation:03d} → Astra-high v3',
                    historical_source=str(Path(source).resolve()))
        if initial_human_hint:
            from formal_loop_human_hint import hint_spec
            plan['initial_human_hint'] = hint_spec(generation)
            plan['name'] += ' + initial human idea'
        if not dry_run:
            with tempfile.TemporaryDirectory(prefix='human-branch-plan-') as directory:
                template = Path(directory) / 'plan.json'
                atomic_json(template, plan)
                session.import_human(source, generation, template)
            (session.workspace / '启动prompt.txt').write_text(
                '你担任本目录的 Astra-high Expert。先读 AGENTS.md、RUNBOOK.md、expert_prompt.md 和 EXPERT_GUIDE.md。'
                '现授权按本目录冻结计划，从当前专家审核开始，提交决策后自主启动并完成后续演化。\n')
        result.append(dict(session=session.id, path=str(session.workspace), generation=generation,
            reviews=[g for g in plan['review_generations'] if g >= generation], target=19,
            initialized=not dry_run, prompt_version=DEFAULT_PROMPT_VERSION,
            initial_human_hint=initial_human_hint))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=HERE)
    parser.add_argument('--source-run', type=Path, default=HUMAN)
    parser.add_argument('--prefix', help='Unique prefix; defaults depend on the selected treatment')
    parser.add_argument('--initial-human-hint', action='store_true',
        help='Provide the corresponding human macro-idea at the first review only')
    parser.add_argument('--generations', nargs='+', type=int, choices=(5,11,15), default=[5,11,15])
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    prefix = args.prefix or ('human-hint-astra-high-001' if args.initial_human_hint else 'human-astra-high-001')
    import json
    print(json.dumps(create_branches(args.base, args.source_run, prefix, args.generations,
        dry_run=args.dry_run, initial_human_hint=args.initial_human_hint), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
