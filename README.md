# 🌍 PyClimaExplorer

Interactive climate data visualization dashboard built for **TECHNEX '26** at IIT (BHU).

## Features

- 🗺 **Spatial Heatmap** — global distribution of any climate variable for any time slice
- 📈 **Time-Series Plot** — variable trend at a user-selected lat/lon location with rolling mean
- 📊 **Distribution Histogram** — statistical spread of values across the dataset
- 🆚 **Comparison Mode** — side-by-side annual mean maps for any two years
- 🗺 **Story Mode** — guided tour highlighting key climate anomalies

## Quickstart

```bash
pip install streamlit xarray plotly pandas numpy netCDF4
streamlit run app.py
```

## Using Real NetCDF Data (ERA5 / CESM)

Replace the `generate_synthetic_dataset()` function with:

```python
import xarray as xr

@st.cache_data
def load_real_data(filepath: str):
    ds = xr.open_dataset(filepath)
    return ds
```

Then call it as `ds = load_real_data("your_era5_file.nc")`.

### Where to get sample data
- **ERA5 Reanalysis**: https://cds.climate.copernicus.eu (free account required)
- **NOAA NCEI**: https://www.ncdc.noaa.gov/cdo-web/
- **NASA EARTHDATA**: https://earthdata.nasa.gov/

## Tech Stack

| Layer | Library |
|---|---|
| Web UI | Streamlit |
| Data | Xarray, NumPy, Pandas |
| Visualization | Plotly |
| Data Format | NetCDF4 (.nc) |

## Team
Built at TECHNEX '26 Hackathon — 24-hour sprint.
