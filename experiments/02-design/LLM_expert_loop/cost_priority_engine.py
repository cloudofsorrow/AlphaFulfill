"""V7 variant: active expert guidance gets reproducible, rotating mutation slots.

No changes to evaluation, survivor selection, API budget, or offspring counts.
Scheduling stamps are inherited in review_metadata and saved in checkpoints.
"""
from __future__ import annotations

from static.src.evolve_v7.eoh.evolution import BoundedChannelEoHEngine
from static.src.utils.human_tags import active_tags


class CostPriorityEngine(BoundedChannelEoHEngine):
    def _active_tagged_parents(self, population_snapshot):
        tagged = super()._active_tagged_parents(population_snapshot)
        if not tagged:
            return tagged
        # Least-recently scheduled first. Offspring inherit the stamp, so a
        # successful lineage cannot reset its priority simply by getting a new ID.
        ranked = sorted(tagged, key=lambda ind: (
            ind.review_metadata.get('expert_last_scheduled_generation', -1),
            0 if active_tags(ind.human_tags) else 1,
            -ind.fitness, ind.id))
        remaining = self._remaining_api_budget()
        d_slots = min(self.cfg.dispatch_offspring, remaining)
        p_slots = min(self.cfg.presolve_offspring,
                      max(0, remaining - d_slots) // (1 + self.cfg.dispatch_adapt_batch_size))
        slots = max(p_slots, d_slots)
        # Avoid spending the entire mandatory prefix on dispatch siblings with
        # identical P code. Fill remaining capacity with the next queued parents.
        chosen, seen = [], set()
        for ind in ranked:
            if len(chosen) >= slots:
                break
            digest = self._presolve_digest(ind.presolve_code)
            if digest not in seen:
                chosen.append(ind)
                seen.add(digest)
        chosen_ids = {ind.id for ind in chosen}
        for ind in ranked:
            if len(chosen) >= slots:
                break
            if ind.id not in chosen_ids:
                chosen.append(ind)
                chosen_ids.add(ind.id)
        ordered = chosen + [ind for ind in ranked if ind.id not in chosen_ids]
        for ind in chosen:
            ind.review_metadata['expert_last_scheduled_generation'] = self.iteration
            self._save_individual(ind)
        if self.events:
            self.events.append('expert_priority_slots', iteration=self.iteration,
                policy='least_recent_then_expert_then_cost_with_presolve_diversity',
                presolve_parent_ids=[i.id for i in chosen[:p_slots]],
                dispatch_parent_ids=[i.id for i in chosen[:d_slots]],
                waiting_parent_ids=[i.id for i in ordered[len(chosen):]],
                api_budget_unchanged=True)
        return ordered
