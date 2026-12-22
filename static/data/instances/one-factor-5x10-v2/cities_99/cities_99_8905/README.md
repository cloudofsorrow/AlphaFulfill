# Instance: `cities_99_8905`

**Generated**: 2026-12-14T16:36:57.834640
**Seed**: 8905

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

Pittsburgh, Lexington-Fayette, Lubbock, Miami, Houston, Virginia Beach, Glendale, Boise City, Kansas City, Colorado Springs, Greensboro, St. Paul, Louisville, Chula Vista, Lincoln, Portland, Indianapolis, Omaha, Minneapolis, Laredo, Tucson, New York, Nashville, Scottsdale, Aurora, Corpus Christi, Madison, Birmingham, Las Vegas, Newark, Milwaukee, Tulsa, Atlanta, Memphis, Phoenix, Norfolk, St. Louis, Charlotte, San Antonio, New Orleans, Jacksonville, Hialeah, Toledo, Orlando, Durham, Baltimore, Boston, Cincinnati, Irvine, Baton Rouge, Mesa, El Paso, Raleigh, Fort Worth, Plano, Buffalo, Wichita, Denver, Chicago, Henderson, Arlington, Fremont, San Jose, Oakland, Seattle, Winston-Salem, Chandler, Garland, Columbus, Chesapeake, Fresno, Stockton, San Diego, St. Petersburg, Tampa, Philadelphia, Irving, Reno, Oklahoma City, Los Angeles, Austin, Fort Wayne, San Bernardino, Gilbert, Long Beach, Jersey City, Cleveland, Richmond, Riverside, Albuquerque, Dallas, San Francisco, Anaheim, Sacramento, Bakersfield, Detroit, Santa Ana, North Las Vegas, Washington

## Facilities

Houston, Pittsburgh, Colorado Springs, Miami

## Files

- `arrays.npz` — serialized numpy arrays (lam, S, c, b, d, region_pop)
- `meta.json` — full metadata including order_types and provenance
- `README.md` — this file
