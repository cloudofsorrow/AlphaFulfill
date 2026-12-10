# Instance: `regions_30_set_075`

**Generated**: 2026-06-05T14:33:44.143709
**Seed**: 75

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

Kansas City, San Diego, San Antonio, Minneapolis, St. Louis, Anaheim, Washington, Mesa, Aurora, Henderson, Chicago, Winston-Salem, Greensboro, Reno, Birmingham, Arlington, Madison, Chesapeake, Portland, Charlotte, Nashville, Tucson, Lincoln, Tulsa, Denver, San Francisco, El Paso, Irvine, Bakersfield, Cleveland

## Facilities

Bakersfield, Greensboro, Arlington, Chicago

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
