# New Zealand benchmark table

`environmental_samples.parquet` is the processed modeling table used by the
B-RF-LCF experiments. It contains 13,021 rows and the following fields:

- `species_name`: `nz01`-`nz52` occurrence identifiers or `pseudo1` background.
- `label`: 1 for occurrence and 0 for background.
- `x`, `y`: New Zealand Map Grid coordinates (EPSG:27200).
- `Longitude`, `Latitude`: transformed WGS84 coordinates (EPSG:4326).
- `bio1.tif`-`bio19.tif`: extracted WorldClim 2 bioclimatic covariates.

The occurrence records derive from the NCEAS species distribution modeling
benchmark described by Elith et al. (2006), *Ecography*, 29, 129-151. The
environmental covariates derive from WorldClim 2 as described by Fick and
Hijmans (2017), *International Journal of Climatology*, 37, 4302-4315.

The table is a derived research artifact rather than a replacement for the
source datasets. Users must cite the original data publications and follow
their applicable terms. The bundled identifiers are retained from the benchmark
and no taxonomic labels are inferred by the code.

Processing represented in the table includes coordinate transformation,
invalid-cell removal, 1-km occurrence thinning, generation of the shared
background pool, and raster-value extraction. Model-specific background
sampling and spatial fold assignment occur at run time.
