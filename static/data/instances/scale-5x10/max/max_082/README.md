# Instance: `max_082`

**Generated**: 2026-12-14T14:28:00.681325
**Seed**: 82

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 200 |
| Regions (|J|) | 40 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 600 |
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

Jersey City, Fresno, Corpus Christi, Chicago, Santa Ana, Henderson, Anaheim, Orlando, Portland, Colorado Springs, Atlanta, Charlotte, Omaha, Jacksonville, Long Beach, Boston, Arlington, Durham, Tucson, Virginia Beach, St. Paul, Garland, San Antonio, Irving, El Paso, Wichita, Cleveland, San Francisco, Chesapeake, Gilbert, Boise City, Washington, Sacramento, Stockton, Toledo, Aurora, Glendale, Columbus, New Orleans, Oakland

## Facilities

Fresno, Chicago, Arlington, Durham

## Files

- `arrays.npz` — serialized arrays (lam, S, costs, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
