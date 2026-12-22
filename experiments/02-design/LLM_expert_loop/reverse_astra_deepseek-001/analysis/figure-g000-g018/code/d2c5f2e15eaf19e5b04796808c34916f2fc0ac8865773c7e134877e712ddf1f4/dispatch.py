# DISPATCH_STRATEGY: Decode the artifact's joint continuation envelopes and
# evaluate complete within-group consumption vectors. Minimize current item
# costs, per-order used-facility box fees, and exact joint continuation losses
# using facility-subset optimization or bounded mask search and route refinement.
# Invalid artifact records contribute no continuation value; no extra scarcity
# or horizon multiplier is applied.

def _cie_blocks(items, rows, fees, S, data, h):
    K, I = S.shape
    models = []
    covered = set()

    valid_header = (
        isinstance(data, dict)
        and isinstance(data.get("schema"), str)
        and data["schema"] == "coupled_inventory_envelopes_v2"
    )
    if valid_header:
        B = data.get("noise_pairs")
        groups = data.get("groups")
        valid_header = (
            isinstance(B, (int, np.integer))
            and not isinstance(B, bool)
            and 1 <= B <= 64
            and isinstance(groups, (tuple, list))
            and len(groups) <= I
        )

    if valid_header and h > 0:
        B = int(B)
        occupied_items = set()
        for record in groups:
            if not isinstance(record, (tuple, list)) or len(record) != 5:
                continue
            keys, pu, mu_unit, nu, blob = record
            if (
                not isinstance(keys, (tuple, list))
                or not keys
                or len(keys) > 2 * K
                or not isinstance(blob, (bytes, bytearray))
                or len(blob) > 262144
            ):
                continue

            canonical = []
            good = True
            for key in keys:
                if not isinstance(key, (tuple, list)) or len(key) != 2:
                    good = False
                    break
                k, i = key
                if (
                    not isinstance(k, (int, np.integer))
                    or not isinstance(i, (int, np.integer))
                    or not (0 < k < K and 0 <= i < I)
                ):
                    good = False
                    break
                canonical.append((int(k), int(i)))
            if not good or len(set(canonical)) != len(canonical):
                continue

            group_items = {i for k, i in canonical}
            positions = tuple(a for a, i in enumerate(items) if i in group_items)
            if not positions or group_items & occupied_items:
                continue
            # The fixed presolve produces singleton groups and disjoint pairs.
            if len(group_items) > 2 or (
                len(group_items) == 2 and len(canonical) > 18
            ):
                continue

            try:
                pu, mu_unit, nu = float(pu), float(mu_unit), float(nu)
            except (TypeError, ValueError, OverflowError):
                continue
            if not all(0.0 < u < float("inf") for u in (pu, mu_unit, nu)):
                continue

            R = len(canonical)
            stride = 2 * (R + 1 + B)
            if not blob or len(blob) % stride:
                continue
            F = len(blob) // stride
            if F > 256:
                continue

            stock = np.asarray(
                [float(S[k, i]) for k, i in canonical], dtype=float
            )
            if not np.all(np.isfinite(stock)) or np.any(stock < 0.0):
                continue

            words = np.frombuffer(blob, dtype="<u2").reshape(F, R + 1 + B)
            words = words.astype(float)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                pi = words[:, :R] * pu
                mean = h * (words[:, R] * mu_unit)
                shock = (h ** 0.5) * (
                    (words[:, R + 1:] - 32768.0) * nu
                )
                intercepts = np.empty((F, 2 * B), dtype=float)
                intercepts[:, 0::2] = np.maximum(
                    0.0, mean[:, None] + shock
                )
                intercepts[:, 1::2] = np.maximum(
                    0.0, mean[:, None] - shock
                )
                raw_mean = intercepts.mean(axis=1)
                scale = np.divide(
                    mean, raw_mean,
                    out=np.zeros_like(mean),
                    where=raw_mean > 0.0,
                )
                intercepts *= scale[:, None]
                scores = pi.dot(stock)[:, None] + intercepts

            if not np.all(np.isfinite(pi)) or not np.all(np.isfinite(scores)):
                continue

            baseline = scores.min(axis=0)
            resource_map = {key: r for r, key in enumerate(canonical)}
            patterns = [()]
            for a in positions:
                choices = {-1}
                for k in rows[a]:
                    r = resource_map.get((k, items[a]), -1)
                    choices.add(r)
                patterns = [
                    prefix + (r,)
                    for prefix in patterns
                    for r in sorted(choices)
                ]

            losses = {}
            tolerance = 1e-9 * max(1.0, abs(float(baseline.mean())))
            good = True
            for start in range(0, len(patterns), 32):
                batch = patterns[start:start + 32]
                with np.errstate(over="ignore", invalid="ignore"):
                    deductions = np.zeros((len(batch), F), dtype=float)
                    for a, pattern in enumerate(batch):
                        for r in pattern:
                            if r >= 0:
                                deductions[a] += pi[:, r]
                    after = (
                        scores[None, :, :] - deductions[:, :, None]
                    ).min(axis=1)
                    values = (baseline[None, :] - after).mean(axis=1)

                if (
                    not np.all(np.isfinite(values))
                    or np.any(values < -tolerance)
                ):
                    good = False
                    break
                for pattern, value in zip(batch, values):
                    # Nonnegative slopes imply nonnegative losses; only
                    # negative floating-point roundoff is clipped.
                    losses[pattern] = max(0.0, float(value))
            if not good:
                continue

            models.append((positions, resource_map, losses))
            covered.update(positions)
            occupied_items.update(group_items)

    for a in range(len(items)):
        if a not in covered:
            models.append(((a,), {}, None))

    nonnegative_fees = all(fee >= 0.0 for fee in fees)
    blocks = []
    for positions, resource_map, losses in models:
        options = [tuple(sorted(rows[a])) for a in positions]

        if len(positions) == 1:
            plans = [(k,) for k in options[0]]
        else:
            if len(options[0]) * len(options[1]) > 4096:
                reduced = []
                for z, a in enumerate(positions):
                    ranked = []
                    for k in options[z]:
                        pattern = [-1] * len(positions)
                        pattern[z] = resource_map.get((k, items[a]), -1)
                        loss = losses[tuple(pattern)] if losses is not None else 0.0
                        ranked.append((rows[a][k] + loss, k))
                    keep = {k for _, k in sorted(ranked)[:32]}
                    keep.update(
                        k for _, k in sorted(
                            ranked, key=lambda entry: (
                                entry[0] + fees[entry[1]], entry[1]
                            )
                        )[:16]
                    )
                    keep.update(
                        k for k in options[z]
                        if (k, items[a]) in resource_map
                    )
                    keep.add(0)
                    reduced.append(tuple(sorted(keep)))
                plans = [
                    (k, other) for k in reduced[0] for other in reduced[1]
                ]
                # Retain every feasible single-box route even when cross
                # products of a very large facility set are restricted.
                plans.extend(
                    (k, k) for k in set(options[0]) & set(options[1])
                )
            else:
                plans = [(k, other) for k in options[0] for other in options[1]]

        by_mask = {}
        for plan in plans:
            value = sum(rows[a][k] for a, k in zip(positions, plan))
            if losses is not None:
                pattern = tuple(
                    resource_map.get((k, items[a]), -1)
                    for a, k in zip(positions, plan)
                )
                value += losses[pattern]
            mask = 0
            for k in plan:
                mask |= 1 << k
            previous = by_mask.get(mask)
            candidate = (value, mask, plan)
            if previous is None or candidate < previous:
                by_mask[mask] = candidate

        configurations = []
        for mask, candidate in by_mask.items():
            if nonnegative_fees and mask & (mask - 1):
                bit = mask & -mask
                other = mask ^ bit
                left = by_mask.get(bit)
                right = by_mask.get(other)
                if (
                    (left is not None and left[0] <= candidate[0])
                    or (right is not None and right[0] <= candidate[0])
                ):
                    continue
            configurations.append(candidate)
        configurations.sort()
        blocks.append((positions, configurations))

    blocks.sort(key=lambda block: (len(block[1]), -len(block[0]), block[0]))
    return blocks


def _cie_score(picks, blocks, bitfees):
    value = 0.0
    used = 0
    for index, (_, configurations) in zip(picks, blocks):
        configuration = configurations[index]
        value += configuration[0]
        used |= configuration[1]
    remaining = used
    while remaining:
        bit = remaining & -remaining
        value += bitfees[bit]
        remaining ^= bit
    return value, used


def _cie_exact(blocks, bitfees):
    bits = sorted(bitfees)
    U = len(bits)
    count = sum(len(configurations) for _, configurations in blocks)
    if (
        U > 14
        or (1 << U) * count > 3000000
        or any(fee < 0.0 for fee in bitfees.values())
    ):
        return None

    size = 1 << U
    masks = np.arange(size, dtype=np.int64)
    compressed = {bit: 1 << a for a, bit in enumerate(bits)}
    totals = np.zeros(size, dtype=float)
    for bit in bits:
        totals[(masks & compressed[bit]) != 0] += bitfees[bit]

    choices = []
    for _, configurations in blocks:
        values = np.full(size, float("inf"), dtype=float)
        selected = np.full(size, -1, dtype=np.int32)
        # Sorted local costs make the first contained configuration optimal
        # for that allowed facility set.
        for index, (value, mask, plan) in enumerate(configurations):
            compact = 0
            remaining = mask
            while remaining:
                bit = remaining & -remaining
                compact |= compressed[bit]
                remaining ^= bit
            take = ((masks & compact) == compact) & (selected < 0)
            values[take] = value
            selected[take] = index
        totals += values
        choices.append(selected)

    best = int(np.argmin(totals))
    # With nonnegative fees, enumeration of allowed facility sets is exact:
    # an optimal route's used set is among the enumerated subsets.
    return tuple(int(selected[best]) for selected in choices)


def _cie_beam(blocks, partfee, bitfees, incumbent):
    upper = _cie_score(incumbent, blocks, bitfees)[0]
    negative_fees = sum(min(0.0, fee) for fee in bitfees.values())
    suffix = [0.0] * (len(blocks) + 1)
    for a in range(len(blocks) - 1, -1, -1):
        suffix[a] = suffix[a + 1] + blocks[a][1][0][0]

    total_options = sum(len(configurations) for _, configurations in blocks)
    width = max(1, min(4096, 100000 // max(1, total_options)))
    states = {0: (0.0, ())}
    tolerance = 1e-10 * max(1.0, abs(upper))

    for a, (_, configurations) in enumerate(blocks):
        following = {}
        lower_remainder = suffix[a + 1] + negative_fees
        for used, (value, prefix) in states.items():
            unused = ~used
            for index, (local, mask, plan) in enumerate(configurations):
                candidate = value + local + partfee[mask & unused]
                if candidate + lower_remainder > upper + tolerance:
                    continue
                new_mask = used | mask
                old = following.get(new_mask)
                if old is None or candidate < old[0]:
                    following[new_mask] = (candidate, prefix + (index,))
        if not following:
            return incumbent
        if len(following) > width:
            keep = sorted(
                following,
                key=lambda mask: (following[mask][0], mask),
            )[:width]
            following = {mask: following[mask] for mask in keep}
        states = following

    value, picks = min(states.values(), key=lambda entry: (entry[0], entry[1]))
    return picks if value < upper else incumbent


def _cie_refine(blocks, picks, partfee, bitfees, targets, budget):
    picks = list(picks)
    tested = set()
    for _ in range(4):
        # A block move changes the entire modeled group's current-order
        # consumption at once, using its precomputed joint finite difference.
        for _ in range(4):
            changed = False
            for a, (_, configurations) in enumerate(blocks):
                if budget < len(configurations):
                    return tuple(picks)
                budget -= len(configurations)
                other_used = 0
                for d, index in enumerate(picks):
                    if d != a:
                        other_used |= blocks[d][1][index][1]
                old = picks[a]
                best = old
                best_value = (
                    configurations[old][0]
                    + partfee[configurations[old][1] & ~other_used]
                )
                for index, (value, mask, plan) in enumerate(configurations):
                    candidate = value + partfee[mask & ~other_used]
                    if candidate < best_value - 1e-10:
                        best, best_value = index, candidate
                if best != old:
                    picks[a] = best
                    changed = True
            if not changed:
                break

        current_value, used = _cie_score(picks, blocks, bitfees)
        used_bits = []
        remaining = used
        while remaining:
            bit = remaining & -remaining
            used_bits.append(bit)
            remaining ^= bit
        unopened = [bit for bit in targets if not used & bit]

        neighborhoods = [used]
        neighborhoods.extend(used | bit for bit in unopened)
        neighborhoods.extend(used & ~bit for bit in used_bits)
        neighborhoods.extend(
            (used & ~closed) | opened
            for closed in used_bits
            for opened in unopened
        )

        best_picks = tuple(picks)
        best_value = current_value
        for allowed in neighborhoods:
            if allowed in tested:
                continue
            tested.add(allowed)
            trial = []
            feasible = True
            for _, configurations in blocks:
                chosen = -1
                for index, (value, mask, plan) in enumerate(configurations):
                    if budget <= 0:
                        return best_picks
                    budget -= 1
                    if not mask & ~allowed:
                        chosen = index
                        break
                if chosen < 0:
                    feasible = False
                    break
                trial.append(chosen)
            if feasible:
                candidate = _cie_score(trial, blocks, bitfees)[0]
                if candidate < best_value - 1e-10:
                    best_value = candidate
                    best_picks = tuple(trial)

        if best_value >= current_value - 1e-10:
            return tuple(picks)
        picks = list(best_picks)
    return tuple(picks)


def dispatch(q, j, S, rng, artifact, t, T):
    try:
        data = artifact_data(artifact, default=None)
    except (AttributeError, TypeError, ValueError):
        # This branch is only for an invalid artifact wrapper.
        data = None

    items = tuple(int(i) for i in inst.order_types[q])
    if not items:
        return {}

    K = int(inst.n_facilities)
    fees = [float(inst.b[k, j]) for k in range(K)]
    rows = []
    for i in items:
        row = {0: float(inst.c[0, i, j])}
        for k in range(1, K):
            if S[k, i] >= 1:
                row[k] = float(inst.c[k, i, j])
        rows.append(row)

    h = max(0, int(T) - int(t) - 1)
    blocks = _cie_blocks(items, rows, fees, S, data, h)

    used_mask = 0
    for _, configurations in blocks:
        for value, mask, plan in configurations:
            used_mask |= mask
    bitfees = {
        1 << k: fees[k] for k in range(K) if used_mask & (1 << k)
    }
    partfee = {0: 0.0}
    partfee.update(bitfees)
    for _, configurations in blocks:
        for value, mask, plan in configurations:
            if mask not in partfee:
                remaining = mask
                total = 0.0
                while remaining:
                    bit = remaining & -remaining
                    total += bitfees[bit]
                    remaining ^= bit
                partfee[mask] = total

    if len(blocks) == 1:
        picks = (
            min(
                range(len(blocks[0][1])),
                key=lambda index: (
                    blocks[0][1][index][0]
                    + partfee[blocks[0][1][index][1]]
                ),
            ),
        )
    else:
        picks = _cie_exact(blocks, bitfees)

    if picks is None:
        seeds = {tuple(0 for _ in blocks)}
        boxed = tuple(
            min(
                range(len(configurations)),
                key=lambda index: (
                    configurations[index][0]
                    + partfee[configurations[index][1]]
                ),
            )
            for _, configurations in blocks
        )
        seeds.add(boxed)

        for ordering in (
            range(len(blocks)),
            range(len(blocks) - 1, -1, -1),
        ):
            proposal = [0] * len(blocks)
            used = 0
            for a in ordering:
                configurations = blocks[a][1]
                index = min(
                    range(len(configurations)),
                    key=lambda index: (
                        configurations[index][0]
                        + partfee[configurations[index][1] & ~used]
                    ),
                )
                proposal[a] = index
                used |= configurations[index][1]
            seeds.add(tuple(proposal))

        potential = {bit: 0.0 for bit in bitfees}
        for a, (_, configurations) in enumerate(blocks):
            baseline = (
                configurations[boxed[a]][0]
                + partfee[configurations[boxed[a]][1]]
            )
            improvements = {}
            for value, mask, plan in configurations:
                remaining = mask
                while remaining:
                    bit = remaining & -remaining
                    delta = value + partfee[mask] - bitfees[bit] - baseline
                    if delta < improvements.get(bit, 0.0):
                        improvements[bit] = delta
                    remaining ^= bit
            for bit, delta in improvements.items():
                potential[bit] += delta

        targets = sorted(
            bitfees, key=lambda bit: (bitfees[bit] + potential[bit], bit)
        )[:32]
        if 1 in bitfees and 1 not in targets:
            targets.append(1)

        # Anchoring only generates proposals for THIS order. Every complete
        # proposal below is scored with all actually used box fees restored.
        for anchor in targets:
            seeds.add(tuple(
                min(
                    range(len(configurations)),
                    key=lambda index: (
                        configurations[index][0]
                        + partfee[configurations[index][1] & ~anchor]
                    ),
                )
                for _, configurations in blocks
            ))

        ranked = sorted(
            (_cie_score(seed, blocks, bitfees)[0], seed)
            for seed in seeds
        )
        incumbent = ranked[0][1]
        beam = _cie_beam(blocks, partfee, bitfees, incumbent)
        seeds.add(beam)
        ranked = sorted(
            (_cie_score(seed, blocks, bitfees)[0], seed)
            for seed in seeds
        )

        best_value, picks = ranked[0]
        for _, seed in ranked[:2]:
            refined = _cie_refine(
                blocks, seed, partfee, bitfees, targets, 25000
            )
            value = _cie_score(refined, blocks, bitfees)[0]
            if value < best_value:
                best_value, picks = value, refined

    allocation = {}
    for index, (positions, configurations) in zip(picks, blocks):
        plan = configurations[index][2]
        for a, k in zip(positions, plan):
            allocation[items[a]] = int(k)
    return allocation