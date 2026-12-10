# Instance: `regions_30_set_061`

**Generated**: 2026-06-05T14:33:44.025221
**Seed**: 61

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

Winston-Salem, Los Angeles, Santa Ana, San Jose, Albuquerque, Portland, Richmond, Las Vegas, Hialeah, St. Paul, Irving, Buffalo, Nashville, Chicago, Pittsburgh, Detroit, Lubbock, Mesa, Irvine, Arlington, San Francisco, Columbus, Fresno, San Antonio, Tampa, Dallas, Boise City, Baltimore, Houston, Tucson

## Facilities

Winston-Salem, Fresno, Arlington, Chicago

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
