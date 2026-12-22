#include <math.h>
#include <stdint.h>

/* DP over assigned items. Adding a warehouse assigns a nonempty subset of
   the remaining items and charges (once) its box cost. Equal scores prefer
   the smaller warehouse bit mask, the order used by the frozen policy. */
uint32_t codex_route(const double *cost, const double *box, unsigned warehouses, unsigned items) {
    const unsigned size = 1U << items, all = size - 1;
    long double best[128], next[128], part[128];
    uint32_t masks[128] = {0}, next_masks[128];
    for (unsigned s = 0; s < size; ++s) best[s] = s == 0 ? 0 : INFINITY;
    for (unsigned k = 0; k < warehouses; ++k) {
        unsigned available = 0;
        const double *row = cost + k * items;
        for (unsigned i = 0; i < items; ++i) {
            if (row[i] < 1e12) available |= 1U << i;
        }
        if (!available) continue;
        part[0] = 0;
        for (unsigned s = 1; s < size; ++s) {
            unsigned i = __builtin_ctz(s);
            part[s] = part[s & (s - 1)] + row[i];
        }
        for (unsigned s = 0; s < size; ++s) {
            next[s] = best[s];
            next_masks[s] = masks[s];
        }
        for (unsigned assigned = 0; assigned < size; ++assigned) {
            if (!isfinite(best[assigned])) continue;
            unsigned unused = available & (all ^ assigned);
            uint32_t opened = masks[assigned] | (1U << k);
            for (unsigned take = unused; take; take = (take - 1) & unused) {
                unsigned joined = assigned | take;
                long double value = best[assigned] + box[k] + part[take];
                if (value < next[joined] - 1e-12L ||
                    (fabsl(value - next[joined]) <= 1e-12L && opened < next_masks[joined])) {
                    next[joined] = value;
                    next_masks[joined] = opened;
                }
            }
        }
        for (unsigned s = 0; s < size; ++s) {
            best[s] = next[s];
            masks[s] = next_masks[s];
        }
    }
    return masks[all];
}
