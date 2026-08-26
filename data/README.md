# QuakeLiq data setup

QuakeLiq does not redistribute the large third-party rasters. Place the files below under `data/` using the exact paths shown. Source data remain subject to their original licenses and citation requirements.

## 1. Reference grid (not a predictor)

Required file:

```text
reference_grid/dtm_slope_merit.dem_m_250m_s0..0cm_2018_v1.0.tif
```

Source: Amatulli (2019), [Geomorpho90m](https://doi.org/10.1594/PANGAEA.899135), CC BY 4.0. Use the global 250 m WGS84 slope layer. QuakeLiq uses its alignment and valid-land mask only; slope values do not enter the model.

## 2. LPI surrogate coefficients

Required files for each region:

```text
lpi/Africa/LPI_A_Africa.tif
lpi/Africa/LPI_B_Africa.tif
lpi/Asia/LPI_A_Asia.tif
lpi/Asia/LPI_B_Asia.tif
lpi/Australia/LPI_A_Australia.tif
lpi/Australia/LPI_B_Australia.tif
lpi/Europe/LPI_A_Europe.tif
lpi/Europe/LPI_B_Europe.tif
lpi/North-America/LPI_A_North-America.tif
lpi/North-America/LPI_B_North-America.tif
lpi/Oceania/LPI_A_Oceania.tif
lpi/Oceania/LPI_B_Oceania.tif
lpi/South-America/LPI_A_South-America.tif
lpi/South-America/LPI_B_South-America.tif
```

Source: Sanger, Geyin, and Maurer (2024), [global LPI/LPIISH/LSN map products](https://doi.org/10.17603/ds2-c0z7-hc12). Download the global LPI model `A` and `B` rasters (~90 m, WGS84); variance, LPIISH, and LSN rasters are not used.

## 3. Groundwater-table depth

Required files:

```text
groundwater_table_depth/AFRICA_WTD_annualmean.tif
groundwater_table_depth/EURASIA_WTD_annualmean.tif
groundwater_table_depth/NAMERICA_WTD_annualmean.tif
groundwater_table_depth/OCEANIA_WTD_annualmean.tif
groundwater_table_depth/SAMERICA_WTD_annualmean.tif
```

Source: Fan, Li, and Miguez-Macho (2013), [Global Patterns of Groundwater Table Depth](https://doi.org/10.1126/science.1229881). Obtain the regional annual-mean WTD files from the dataset referenced by the paper. Export each region to a single-band WGS84 GeoTIFF, convert positive depth below ground to negative values (`GWTD = -WTD`), and preserve missing cells as NoData. QuakeLiq caps values below -20 m during predictor preparation.

## 4. Land cover

Required file:

```text
landcover/PROBAV_LC100_global_v3.0.1_2019-nrt_Discrete-Classification-map_EPSG-4326.tif
```

Source: [Copernicus Global Land Service, Land Cover 100 m Collection 3](https://land.copernicus.eu/en/products/global-dynamic-land-cover/copernicus-global-land-service-land-cover-100m-collection-3-epoch-2015-2019-globe), DOI `10.2909/c6377c6e-76cc-4d03-8330-628a03693042`. Use the global 2019 discrete-classification layer in EPSG:4326; mosaic official tiles if necessary.

## 5. Persistent surface water

No initial files are required. QuakeLiq downloads the necessary JRC Global Surface Water seasonality v1.4 tiles at runtime and caches them in:

```text
seasonality/tiles/
```

Source: Pekel et al. (2016), [JRC Global Surface Water data access](https://global-surface-water.appspot.com/download). Persistent water is defined as water detected in at least 10 months of the year.

## 6. USGS ShakeMap

PGA and PGV are downloaded for the requested event at runtime from the [USGS Earthquake Hazards Program](https://earthquake.usgs.gov/). They are cached under each run's `ShakeMap/` directory.
