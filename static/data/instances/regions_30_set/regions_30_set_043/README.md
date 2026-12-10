# Instance: `regions_30_set_043`

**Generated**: 2026-06-05T14:33:43.864554
**Seed**: 43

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

Seattle, Chicago, Charlotte, Washington, Riverside, Baton Rouge, Lincoln, Santa Ana, Indianapolis, Norfolk, San Jose, Virginia Beach, Glendale, New York, Chesapeake, San Francisco, Phoenix, Los Angeles, Fremont, Irvine, Oakland, Jacksonville, Laredo, North Las Vegas, Mesa, Irving, Richmond, St. Louis, St. Paul, Tulsa

## Facilities

Oakland, Washington, St. Louis, Riverside

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
