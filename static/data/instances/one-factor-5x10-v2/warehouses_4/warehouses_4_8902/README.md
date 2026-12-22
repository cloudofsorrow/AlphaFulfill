# Instance: `warehouses_4_8902`

**Generated**: 2026-12-14T16:36:58.405582
**Seed**: 8902

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 40 |
| Facilities (|K|) | 5 (incl. fictitious) |
| Order types (|Q|) | 26 |
| Horizon T | 10000 |
| Base T | 100 |
| Theta | 100 |

## Generation Strategies

| Strategy | Value |
|----------|-------|
| City selection | random |
| Order size | fixed-size-strata |
| Lambda | fixed |
| Inventory | poisson |
| Arrival rate | 0.9 |
| p_stock | 0.5 |
| CSL | 0.9 |
| Max order size | 7 |

## Cities Used

Fort Worth, Minneapolis, Colorado Springs, Dallas, Los Angeles, Raleigh, Tulsa, Detroit, San Antonio, Chicago, Boston, Corpus Christi, Fresno, Tucson, Irvine, New York, El Paso, Indianapolis, Milwaukee, Tampa, Long Beach, Louisville, Sacramento, Reno, Anaheim, Lubbock, Madison, Garland, Durham, Chula Vista, Cincinnati, Chandler, Gilbert, Washington, Scottsdale, Kansas City, Newark, Jacksonville, North Las Vegas, Seattle

## Facilities

Los Angeles, Newark, Fort Worth, Indianapolis

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
