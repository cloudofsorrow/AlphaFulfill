# Instance: `regions_30_set_032`

**Generated**: 2026-06-05T14:33:43.775447
**Seed**: 32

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

Glendale, Pittsburgh, San Francisco, Richmond, Louisville, Boston, Wichita, Henderson, Oakland, Durham, Colorado Springs, Oklahoma City, Chicago, Lexington-Fayette, Corpus Christi, Atlanta, Tucson, Dallas, San Diego, St. Petersburg, Santa Ana, Winston-Salem, St. Louis, Orlando, Los Angeles, Charlotte, North Las Vegas, Denver, Fresno, Jacksonville

## Facilities

Charlotte, Los Angeles, Oklahoma City, Chicago

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
