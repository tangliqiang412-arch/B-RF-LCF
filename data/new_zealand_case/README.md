# New Zealand benchmark input

The processed modeling table is expected locally at
`environmental_samples.parquet`, but it is not redistributed in this public
repository. It contains 13,021 rows and the following fields:

- `species_name`: `nz01`-`nz52` occurrence identifiers or `pseudo1` background.
- `label`: 1 for occurrence and 0 for background.
- `x`, `y`: New Zealand Map Grid coordinates (EPSG:27200).
- `Longitude`, `Latitude`: transformed WGS84 coordinates (EPSG:4326).
- `bio1.tif`-`bio19.tif`: extracted WorldClim 2 bioclimatic covariates.

The occurrence records derive from the NCEAS species distribution modeling
benchmark described by Elith et al. (2006), *Ecography*, 29, 129-151. The
environmental covariates derive from WorldClim 2 as described by Fick and
Hijmans (2017), *International Journal of Climatology*, 37, 4302-4315.

Users should obtain the source occurrence data and WorldClim 2.1 covariates
from their authoritative providers, follow the applicable terms, and reproduce
the extraction at the documented coordinates. The archived v1.1.0 research
objects, processing lineage, configurations, and checksums are available at
https://doi.org/10.5281/zenodo.22078796. The identifiers `nz01`-`nz52` are
retained from the benchmark and no taxonomic labels are inferred by the code.

The expected preprocessing includes coordinate transformation, invalid-cell
removal, 1-km occurrence thinning, generation of the shared background pool,
and raster-value extraction. Model-specific background sampling and spatial
fold assignment occur at run time.
