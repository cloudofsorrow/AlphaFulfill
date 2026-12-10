# Instance: `regions_30_set_025`

**Generated**: 2026-06-05T14:33:43.713053
**Seed**: 25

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

Anaheim, Las Vegas, Fresno, Toledo, Chula Vista, San Antonio, Glendale, Chesapeake, Henderson, Lexington-Fayette, New York, Greensboro, Raleigh, Tampa, Tulsa, Richmond, Corpus Christi, Newark, St. Louis, Madison, Durham, Baltimore, San Bernardino, San Francisco, Fremont, Denver, Irvine, Chandler, Nashville, Riverside

## Facilities

Newark, San Bernardino, San Antonio, Lexington-Fayette

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
