# Instance: `regions_30_set_070`

**Generated**: 2026-06-05T14:33:44.101797
**Seed**: 70

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 30 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 26 |
| Horizon T | 10000 |
| Base T | 100 |
| Theta | 100 |

## Generation Strategies

| Strategy | Value |
|----------|-------|
| City selection | random |
| Order size | fixed |
| Lambda | fixed |
| Inventory | poisson |
| Arrival rate | 0.9 |
| p_stock | 0.5 |
| CSL | 0.9 |
| Max order size | 7 |

## Cities Used

New Orleans, Virginia Beach, Reno, Milwaukee, Wichita, Atlanta, Fresno, Louisville, Buffalo, Chicago, Gilbert, Stockton, Lincoln, Tucson, Toledo, Anaheim, Tulsa, Richmond, Bakersfield, Irving, Aurora, Houston, Fremont, Columbus, El Paso, Raleigh, San Jose, Santa Ana, Fort Wayne, Riverside

## Facilities

Fresno, Fort Wayne, Irving, El Paso

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
