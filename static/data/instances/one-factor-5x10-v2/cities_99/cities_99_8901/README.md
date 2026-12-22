# Instance: `cities_99_8901`

**Generated**: 2026-12-14T16:36:57.745927
**Seed**: 8901

## Dimensions

| Parameter | Value |
|-----------|-------|
| Items (|I|) | 20 |
| Regions (|J|) | 99 |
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

Baton Rouge, Kansas City, Columbus, Lexington-Fayette, Wichita, Fort Worth, Cincinnati, San Bernardino, Minneapolis, Winston-Salem, Omaha, Portland, Birmingham, Bakersfield, Fresno, Detroit, Corpus Christi, Lubbock, Louisville, Cleveland, Arlington, Colorado Springs, Albuquerque, Las Vegas, Sacramento, Tucson, San Jose, Seattle, Chicago, Plano, Baltimore, Chandler, Houston, Austin, Laredo, San Francisco, Scottsdale, Richmond, Milwaukee, Chula Vista, Hialeah, San Antonio, Phoenix, Raleigh, Lincoln, Anaheim, Norfolk, Irving, Miami, Denver, Los Angeles, San Diego, Newark, St. Paul, Irvine, Oakland, Garland, Greensboro, Atlanta, Mesa, Aurora, Jacksonville, Glendale, Riverside, Pittsburgh, Boise City, Santa Ana, Indianapolis, El Paso, Fort Wayne, Durham, Long Beach, North Las Vegas, Dallas, Philadelphia, St. Louis, New York, Tulsa, Tampa, New Orleans, Chesapeake, Nashville, Henderson, Memphis, St. Petersburg, Charlotte, Orlando, Reno, Oklahoma City, Jersey City, Washington, Stockton, Toledo, Madison, Boston, Buffalo, Virginia Beach, Gilbert, Fremont

## Facilities

Fort Worth, Columbus, San Bernardino, Kansas City

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
