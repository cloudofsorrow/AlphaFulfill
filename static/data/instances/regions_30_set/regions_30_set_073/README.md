# Instance: `regions_30_set_073`

**Generated**: 2026-06-05T14:33:44.126804
**Seed**: 73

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

Arlington, Columbus, Sacramento, Buffalo, Gilbert, Long Beach, Henderson, St. Petersburg, Durham, San Jose, Philadelphia, Memphis, Chicago, Lubbock, Anaheim, Reno, Albuquerque, Newark, Nashville, Chula Vista, Las Vegas, Tucson, San Antonio, Baltimore, Lexington-Fayette, Riverside, Garland, Detroit, Minneapolis, Hialeah

## Facilities

Chicago, Riverside, Baltimore, Lubbock

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
