# Instance: `regions_30_set_093`

**Generated**: 2026-06-05T14:33:44.295330
**Seed**: 93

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

Long Beach, Baltimore, Pittsburgh, St. Paul, Gilbert, Riverside, Los Angeles, Richmond, Minneapolis, Newark, Fremont, Fort Worth, Buffalo, San Antonio, Seattle, Louisville, Milwaukee, Winston-Salem, Anaheim, North Las Vegas, St. Louis, Oklahoma City, Austin, Chesapeake, New York, Scottsdale, Chandler, Irvine, Greensboro, Raleigh

## Facilities

Newark, Los Angeles, Milwaukee, Austin

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
